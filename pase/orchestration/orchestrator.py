#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
# Author : Nicolas De Cock (nicolas.decock1@gmail.com)
# This file is part of the PASE software, and is distributed under the MIT license.

"""
Orchestrator: execute a validated workflow step by step.

run() contract:
  1. Optionally validate the SharedState payload.
  2. Validate the workflow (ProcessRegistry.validate_workflow) -> sorted process list.
  3. Build a WorkflowScheduler with the sorted list.
  4. Execute the plan tick by tick:
       a. Set SharedState time to current tick.
       b. For each process scheduled at this tick:
            - Resolve inputs from SharedState (aggregate from history when needed).
            - Call process.run(inputs).
            - Validate that outputs match exactly the declared output keys.
            - Write outputs to SharedState state and append to history.
  5. Advance SharedState time to t_start + duration_s after the last tick.

Input resolution for aggregated inputs:
  When an IOField declares an aggregation, the orchestrator reads from the
  category's history and keeps only the last (consumer_period / producer_period)
  values before aggregating. This window matches one consumer period exactly.

Warm-up of cumulative aggregations (sum/integral):
  A cumulative aggregation under-counts on an incomplete window, which happens at
  the start of the run before a full window of producer history exists. A
  cumulative quantity has no valid value over a partial window, so a process with
  a *required* cumulative input is skipped for those early ticks (its run() is not
  called). An *optional* cumulative input instead degrades to its declared
  default.

  To keep every history series the same length and index-aligned across variables
  of the same frequency, a skipped output still appends 0 to its *history* (a zero
  array for grids). It does NOT write to *state*, so self-referencing reset logic
  that tests ``value is None`` keeps working. This leading 0 is a warm-up
  sentinel: it marks "no valid value yet" and, being the additive identity,
  contributes nothing to a downstream sum/integral. Consumers and post-processing
  should treat the warm-up window (the leading zeros) as not-yet-valid rather than
  as a real measurement.

External inputs (source='external' or key in external_inputs) are read
directly from state; no aggregation is attempted.
"""

import numpy as np
from numbers import Integral

from pase.shared_state import (SharedState, validate_shared_state,
                               unit_conversion_factor, effective_unit)
from pase.processes.spec import frequency_period_s
from pase.orchestration.aggregations import AggregationRegistry
from pase.orchestration.scheduler import WorkflowScheduler


# Returned by input resolution to signal that a process must be skipped for the
# current tick: a required cumulative aggregation (sum/integral) only has a
# partial window because no full window of producer history exists yet at
# simulation start. A cumulative quantity has no valid value before its first
# complete window, so run() is not called; the orchestrator instead appends a 0
# warm-up sentinel to the process outputs' history to keep series index-aligned
# (see the module docstring and _apply_skip_padding).
_SKIP_TICK = object()


class Orchestrator:
    """Execute a validated workflow on a SharedState payload.

    registry      : ProcessRegistry used to validate the workflow.
    agg_registry  : AggregationRegistry; defaults to a new instance with
                    built-in functions ('last', 'mean', 'sum', 'max', 'min',
                    'integral').
    """

    def __init__(self, registry, agg_registry=None):
        self._registry    = registry
        self._agg_registry = agg_registry or AggregationRegistry()

    def run(
        self,
        shared_state,
        processes,
        duration_s,
        *,
        required_outputs=None,
        external_inputs=None,
        explicit_order=None,
        validate=False,
        validate_units=False,
    ):
        """Execute processes over a time window and return the updated SharedState data.

        shared_state   : SharedState instance (wraps the payload dict).
        processes      : list of ProcessSpec to execute.
        duration_s     : simulation duration in seconds (must be a positive integer).
        required_outputs: optional list of output keys that must be produced.
        external_inputs: set of input keys provided from outside (bypass dependency check).
        explicit_order : optional list of process_ids for intra-tick ordering (from YAML).
        validate       : if True, validate the SharedState before running.
        validate_units : if True (and validate=True), also validate unit strings.

        Raises ValueError if ``duration_s`` is not a positive integer (or not a
        multiple of the base dt_s), a grid IOField lacks its grid_key in
        meta.grids, a process violates its output contract (missing/extra keys,
        wrong kind, None on a non-optional output, cell-count mismatch), or an
        output targets an undeclared category. Any exception raised inside a
        process run() is wrapped in a RuntimeError (original via __cause__).
        """

        if not isinstance(duration_s, Integral) or duration_s <= 0:
            raise ValueError("'duration_s' must be a positive integer")

        data = shared_state.raw()

        # 1. Optional SharedState validation.
        if validate:
            validate_shared_state(data, validate_units=validate_units)

        # 2. Validate workflow -> execution-ordered list. explicit_order is passed
        #    through so a *total* order switches validation to manual mode (the
        #    modeller owns the order; same-tick feedback and read-modify-write are
        #    allowed). See ProcessRegistry.validate_workflow.
        sorted_processes = self._registry.validate_workflow(
            processes,
            required_outputs=required_outputs,
            external_inputs=external_inputs,
            explicit_order=explicit_order,
        )

        # 3. Pre-run check: every grid IOField must have its grid_key in meta.grids.
        grids = data.get('meta', {}).get('grids', {})
        for p in sorted_processes:
            for field in list(p.inputs) + list(p.outputs):
                if field.kind == 'grid' and field.grid_key not in grids:
                    raise ValueError(
                        f"Process '{p.id}': field '{field.key}' declares "
                        f"grid_key='{field.grid_key}' but this key is absent from "
                        f"meta.grids. Inject it via the 'grids' parameter."
                    )

        # 4. Build scheduler.
        base_dt_s = data['time']['dt_s']
        if duration_s % base_dt_s != 0:
            raise ValueError(
                f"'duration_s' ({duration_s}) must be a multiple of base "
                f"'dt_s' ({base_dt_s})"
            )
        scheduler = WorkflowScheduler(
            sorted_processes, base_dt_s, explicit_order=explicit_order
        )

        # Build lookup tables used during execution.
        id_to_spec     = {p.id: p for p in sorted_processes}
        output_index   = {f.key: p for p in sorted_processes for f in p.outputs}
        ext_inputs_set = set(external_inputs or [])

        # Pre-run check: a grid input must declare the same grid_key as its
        # producer's matching output. A mismatch would let element-wise spatial
        # operations silently mix cells from geographically distinct surfaces
        # (the producer-side shape check at write time cannot catch it, since the
        # array is validated against the producer's own grid_key).
        self._validate_grid_keys(sorted_processes, output_index, ext_inputs_set)

        scale_index    = self._build_scale_index(
            sorted_processes, output_index, ext_inputs_set
        )

        # 5. Execute plan.
        t_start_s = shared_state.get_time_s()
        t_stop_s  = t_start_s + duration_s
        plan      = scheduler.build_plan(t_start_s, t_stop_s)

        prev_t = None
        history_lengths = {}
        for t_s, process_id in plan:
            if t_s != prev_t:
                shared_state.set_time_s(t_s)
                prev_t = t_s
                # Snapshot the length of every history list at the start of the
                # tick. Aggregation windows are anchored to this snapshot so they
                # do not depend on whether a co-tick producer has already appended
                # its value (deterministic, tick-aligned windows).
                history_lengths = {
                    cat: {var: len(vals) for var, vals in block['history'].items()}
                    for cat, block in data.items()
                    if isinstance(block, dict) and 'history' in block
                }

            spec   = id_to_spec[process_id]
            inputs = self._resolve_inputs(
                spec, data, history_lengths, output_index, ext_inputs_set, scale_index
            )
            if inputs is _SKIP_TICK:
                # A required cumulative input has only a partial window at this tick
                # (simulation start): do not run the process. Append a 0 warm-up
                # sentinel to its history so series stay index-aligned across
                # same-frequency variables (state is left untouched).
                self._apply_skip_padding(spec, data)
                continue

            try:
                outputs = spec.run(inputs)
            except Exception as exc:
                # Always raise a plain RuntimeError so the chaining works for any
                # original exception type: re-instantiating type(exc) with a
                # single string would itself fail for exceptions whose __init__
                # does not accept one message argument, masking the real error.
                # The original exception remains available via __cause__ (from exc).
                raise RuntimeError(
                    f"Process '{process_id}' failed at t={t_s}s: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

            if not isinstance(outputs, dict):
                raise ValueError(
                    f"Process '{process_id}' run() must return a dict, "
                    f"got {type(outputs).__name__}"
                )

            # Validate output contract: exactly the declared keys must be returned.
            declared = {f.key for f in spec.outputs}
            returned = set(outputs.keys())
            if returned != declared:
                missing = declared - returned
                extra   = returned - declared
                parts   = []
                if missing:
                    parts.append(f"missing keys: {', '.join(sorted(missing))}")
                if extra:
                    parts.append(f"extra keys: {', '.join(sorted(extra))}")
                raise ValueError(
                    f"Process '{process_id}' output contract violated: {'; '.join(parts)}"
                )

            self._apply_outputs(spec, outputs, data, history_lengths)

        # 6. Advance time to end of simulation window.
        shared_state.set_time_s(t_stop_s)

        return data

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _read_state(self, data, category, variable):
        """Read the current state value of ``category.variable`` (None if absent)."""
        return data.get(category, {}).get('state', {}).get(variable)

    def _aggregate_window(self, history, history_lengths, category, variable, window):
        """Return the slice of producer values for one consumer window.

        Anchored on the ``history_lengths`` snapshot taken at the start of the tick,
        so it is independent of intra-tick execution order (a co-tick producer
        append does not slide the boundary). Note: ``history[-0:]`` would silently
        return the *whole* history, hence the explicit first-tick branch.
        """
        snap = history_lengths.get(category, {}).get(variable, len(history))
        if snap >= window:
            return history[snap - window:snap]
        if snap > 0:
            return history[:snap]
        # First tick: nothing existed before it; use the value(s) produced so far
        # to avoid an empty window.
        return history[-window:] if len(history) >= window else history

    def _resolve_aggregated(self, spec, inp, data, history_lengths, output_index,
                            category, variable):
        """Resolve one aggregated input to a single value (see _resolve_inputs).

        Returns the aggregated value, the current state value when no history
        exists yet, or the ``_SKIP_TICK`` sentinel when a required cumulative
        aggregation only has a partial window at simulation start.
        """
        history = (
            data.get(category, {})
                .get('history', {})
                .get(variable, [])
        )
        if not history:
            # No history yet: fall back to current state.
            return self._read_state(data, category, variable)

        producer = output_index.get(inp.key)
        if not producer:
            # No declared producer but history exists: aggregate all of it.
            return self._agg_registry.apply(inp.aggregation, history)

        consumer_period = frequency_period_s(spec.frequency)
        producer_period = frequency_period_s(producer.frequency)
        window          = consumer_period // producer_period
        if window == 0:
            # Consumer finer than producer: rejected by validate_workflow, so
            # unreachable through the public API. Stay defensive — read the current
            # state value rather than aggregating a misaligned window.
            return self._read_state(data, category, variable)

        recent = self._aggregate_window(
            history, history_lengths, category, variable, window
        )
        # Incomplete first window: a cumulative aggregation (sum/integral) would
        # only see part of the window and under-count the total. This happens at
        # the start of the run, before a full window of producer history exists. A
        # cumulative quantity has no valid value over a partial window, so signal
        # the caller to skip this process for this tick rather than emit an
        # under-counted output. Intensive aggregations (mean/last/max/min) are
        # unaffected and reduce whatever is available.
        if len(recent) < window and self._agg_registry.is_cumulative(inp.aggregation):
            return _SKIP_TICK
        return self._agg_registry.apply(
            inp.aggregation, recent, period_s=producer_period
        )

    def _validate_grid_keys(self, processes, output_index, ext_inputs_set):
        """Raise if any grid input declares a grid_key different from its producer.

        Only producer-fed grid inputs are checked: external inputs (key in
        ext_inputs_set or source='external') carry no producer to compare against.
        Equality is required even when both grids hold the same number of cells,
        because identical cell counts on distinct surfaces still corrupt
        element-wise spatial computations.
        """
        for p in processes:
            for inp in p.inputs:
                if inp.kind != 'grid':
                    continue
                if inp.source == 'external' or inp.key in ext_inputs_set:
                    continue
                producer = output_index.get(inp.key)
                if producer is None:
                    continue
                prod_out = next(
                    (f for f in producer.outputs
                     if f.key == inp.key and f.kind == 'grid'),
                    None,
                )
                if prod_out is not None and prod_out.grid_key != inp.grid_key:
                    raise ValueError(
                        f"Process '{p.id}' declares input '{inp.key}' with "
                        f"grid_key='{inp.grid_key}', but its producer "
                        f"'{producer.id}' declares that output with "
                        f"grid_key='{prod_out.grid_key}'. Grid keys must match "
                        f"so spatial inputs are not mismapped across grids."
                    )

    def _build_scale_index(self, processes, output_index, ext_inputs_set):
        """Precompute multiplicative unit-conversion factors per consumer input.

        Returns ``{(consumer_id, target_name): factor}`` for producer->consumer
        edges whose units differ by a non-unit multiplicative scaling (e.g. a
        producer in kg/m^2 feeding a consumer declaring g/m^2 -> factor 1000).
        Computed once per run. Affine conversions are already rejected by
        validate_workflow, so this only sees pure scalings.
        """
        scale_index = {}
        for p in processes:
            for inp in p.inputs:
                if inp.source in ('external', 'time') or inp.key in ext_inputs_set:
                    continue
                producer = output_index.get(inp.key)
                if producer is None or producer is p:
                    continue
                prod_out = next((f for f in producer.outputs if f.key == inp.key), None)
                if prod_out is None:
                    continue
                eff = effective_unit(prod_out.unit, inp.aggregation)
                if eff == inp.unit:
                    continue
                try:
                    factor = unit_conversion_factor(eff, inp.unit)
                except ValueError:
                    # Already reported by validate_workflow; stay defensive.
                    continue
                if factor != 1.0:
                    scale_index[(p.id, inp.alias or inp.key)] = factor
        return scale_index

    @staticmethod
    def _apply_scale(value, factor):
        """Apply a multiplicative unit-conversion factor, leaving non-numeric
        values (None, strings) untouched. Works on scalars and numpy arrays."""
        if value is None or isinstance(value, str):
            return value
        return value * factor

    def _resolve_inputs(self, spec, data, history_lengths, output_index, ext_inputs_set,
                        scale_index):
        """Build the inputs dict for one process execution.

        For inputs with aggregation: read from history and aggregate one consumer
        window of producer values (N = consumer_period / producer_period), anchored
        on the ``history_lengths`` snapshot so the window is independent of
        intra-tick execution order. Period-aware aggregations (e.g. 'integral')
        additionally receive the producer period in seconds. For all other inputs:
        read current state value.

        An IOField may declare an ``alias``: the resolved value is then stored in
        the inputs dict under the alias instead of the raw key. This lets a single
        producer variable feed a process through several aggregations at once
        (e.g. temperature mean/max/min).

        Returns the resolved inputs dict, or the ``_SKIP_TICK`` sentinel when a
        required cumulative input has only a partial window (the caller then skips
        the process for this tick).
        """
        inputs = {}

        for inp in spec.inputs:
            target = inp.alias or inp.key

            # source='time': read directly from SharedState['time'] — no producer needed.
            if inp.source == 'time':
                _, var = inp.key.split('.', 1)
                inputs[target] = data['time'].get(var)
                continue

            category, variable = inp.key.split('.', 1)

            # Optional input with no producer: skip resolution and use default value.
            if inp.optional and inp.key not in output_index and inp.key not in ext_inputs_set:
                inputs[target] = inp.default
                continue

            if inp.aggregation and inp.key not in ext_inputs_set and inp.source != 'external':
                value = self._resolve_aggregated(
                    spec, inp, data, history_lengths, output_index, category, variable
                )
                if value is _SKIP_TICK:
                    # Partial cumulative window. An optional input degrades to its
                    # default (the producer value is treated as not yet available);
                    # a required one forces the whole process to skip this tick.
                    if inp.optional:
                        inputs[target] = inp.default
                        continue
                    return _SKIP_TICK
            else:
                value = self._read_state(data, category, variable)

            # Convert the producer value into the consumer's declared unit when
            # they differ by a multiplicative scaling (precomputed once per run).
            factor = scale_index.get((spec.id, target))
            if factor is not None:
                value = self._apply_scale(value, factor)

            inputs[target] = value

        return inputs

    def _apply_skip_padding(self, spec, data):
        """Append a 0 warm-up sentinel to each output's history for a skipped tick.

        Called when a process is skipped because a required cumulative input has
        only a partial window. Padding the *history* keeps every series the same
        length and index-aligned across same-frequency variables, so downstream
        post-processing that pairs series by position is not shifted. State is
        deliberately left untouched: a self-referencing reset that tests
        ``value is None`` must still see "not yet produced" during warm-up.

        The pad is 0 for scalar outputs and a zero array (matching the declared
        grid) for grid outputs — 0 being the additive identity, it contributes
        nothing to a downstream sum/integral.
        """
        for field in spec.outputs:
            category, variable = field.key.split('.', 1)
            # Undeclared category: do not create it here — let the proper error
            # surface when the process actually runs (see _apply_outputs).
            if category not in data:
                continue
            if field.kind == 'grid':
                mesh = data.get('meta', {}).get('grids', {}).get(field.grid_key)
                try:
                    pad = np.zeros(len(mesh.get_sourcepoints()))
                except (AttributeError, TypeError):
                    pad = 0.0  # mesh shape unavailable; fall back to a scalar zero
            else:
                pad = 0.0
            (
                data[category]
                    .setdefault('history', {})
                    .setdefault(variable, [])
                    .append(pad)
            )

    def _apply_outputs(self, spec, outputs, data, history_lengths):
        """Write process outputs to SharedState state and history.

        history_lengths is the per-variable history length captured at the start
        of the current tick. It lets a second writer of the same key within one
        tick (a read-modify-write, or two producers under a manual explicit_order)
        overwrite this tick's history entry instead of appending a second one, so
        every series stays one-entry-per-tick and index-aligned across
        same-frequency variables — the invariant the aggregation windows and
        warm-up padding rely on. State always reflects the latest write.
        """
        for field in spec.outputs:
            value    = outputs[field.key]
            category, variable = field.key.split('.', 1)

            # A non-optional output must produce a value. Rejecting None here
            # surfaces the error at the producer, instead of letting it flow into
            # state/history and trip an aggregation many ticks later.
            if value is None and not field.optional:
                raise ValueError(
                    f"Process '{spec.id}': output '{field.key}' returned None — "
                    f"a non-optional output must produce a value"
                )

            # Runtime kind validation.
            if field.kind == 'grid' and not isinstance(value, np.ndarray):
                raise ValueError(
                    f"Process '{spec.id}': output '{field.key}' declared kind='grid' "
                    f"but returned {type(value).__name__} (expected np.ndarray)"
                )
            if field.kind == 'scalar' and isinstance(value, np.ndarray) and value.ndim > 0:
                raise ValueError(
                    f"Process '{spec.id}': output '{field.key}' declared kind='scalar' "
                    f"but returned a numpy array with ndim={value.ndim}"
                )
            # Grid outputs must be at least 1-dimensional (a 0-d array is almost
            # always a bug: e.g. a scalar accidentally wrapped, or a reduction
            # that collapsed the cell axis). Catch it explicitly instead of
            # letting it surface as an obscure shape error later.
            if field.kind == 'grid' and isinstance(value, np.ndarray) and value.ndim == 0:
                raise ValueError(
                    f"Process '{spec.id}': output '{field.key}' declared "
                    f"kind='grid' but returned a 0-dimensional array"
                )
            # Grid shape validation: check cell count matches the declared mesh.
            if field.kind == 'grid' and isinstance(value, np.ndarray):
                mesh = data.get('meta', {}).get('grids', {}).get(field.grid_key)
                if mesh is not None:
                    try:
                        n_expected = len(mesh.get_sourcepoints())
                        if value.shape[0] != n_expected:
                            raise ValueError(
                                f"Process '{spec.id}': output '{field.key}' has "
                                f"{value.shape[0]} cells but mesh '{field.grid_key}' "
                                f"has {n_expected} source points"
                            )
                    except (AttributeError, TypeError):
                        pass  # mesh does not support get_sourcepoints — skip shape check

            # Write to current state.
            # The category must have been declared in simulation.categories and
            # built by build_shared_state — implicit creation is not allowed.
            if category not in data:
                raise ValueError(
                    f"Process '{spec.id}': output '{field.key}' targets undeclared "
                    f"category '{category}'. Add '{category}' to simulation.categories."
                )
            # Grid outputs: store independent copies in state and history. A
            # producer may return a view sharing memory with upstream data (e.g.
            # an irradiance lookup); a downstream in-place mutation must not be
            # able to corrupt that source, the current state, or the history
            # record. Scalars are immutable, so no copy is needed.
            if isinstance(value, np.ndarray):
                state_value   = value.copy()
                history_value = value.copy()
            else:
                state_value = history_value = value

            data[category].setdefault('state', {})[variable] = state_value

            # History holds one value per tick per variable. If this variable was
            # already written earlier in the same tick (a read-modify-write, or a
            # second producer under a manual explicit_order), overwrite that
            # tick's entry with the end-of-tick value rather than appending a
            # second one; otherwise append.
            hist = data[category].setdefault('history', {}).setdefault(variable, [])
            written_this_tick = len(hist) > history_lengths.get(category, {}).get(variable, 0)
            if written_this_tick:
                hist[-1] = history_value
            else:
                hist.append(history_value)
