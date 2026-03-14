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
  If history is shorter than expected (e.g. first run), all available values
  are used.

External inputs (source='external' or key in external_inputs) are read
directly from state; no aggregation is attempted.
"""

import numpy as np

from pase.sharestate import SharedState, validate_shared_state
from pase.orchestration.aggregations import AggregationRegistry
from pase.orchestration.scheduler import WorkflowScheduler, frequency_to_seconds


class Orchestrator:
    """Execute a validated workflow on a SharedState payload.

    registry      : ProcessRegistry used to validate the workflow.
    agg_registry  : AggregationRegistry; defaults to a new instance with
                    built-in functions ('last', 'mean', 'sum').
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
        """

        if not isinstance(duration_s, int) or duration_s <= 0:
            raise ValueError("'duration_s' must be a positive integer")

        data = shared_state.raw()

        # 1. Optional SharedState validation.
        if validate:
            validate_shared_state(data, validate_units=validate_units)

        # 2. Validate workflow -> topologically sorted list.
        sorted_processes = self._registry.validate_workflow(
            processes,
            required_outputs=required_outputs,
            external_inputs=external_inputs,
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
        scheduler = WorkflowScheduler(
            sorted_processes, base_dt_s, explicit_order=explicit_order
        )

        # Build lookup tables used during execution.
        id_to_spec     = {p.id: p for p in sorted_processes}
        output_index   = {f.key: p for p in sorted_processes for f in p.outputs}
        ext_inputs_set = set(external_inputs or [])

        # 4. Execute plan.
        t_start_s = shared_state.get_time_s()
        t_stop_s  = t_start_s + duration_s
        plan      = scheduler.build_plan(t_start_s, t_stop_s)

        prev_t = None
        for t_s, process_id in plan:
            if t_s != prev_t:
                shared_state.set_time_s(t_s)
                prev_t = t_s

            spec   = id_to_spec[process_id]
            inputs = self._resolve_inputs(
                spec, data, scheduler, output_index, ext_inputs_set
            )

            outputs = spec.run(inputs)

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

            self._apply_outputs(spec, outputs, data)

        # 5. Advance time to end of simulation window.
        shared_state.set_time_s(t_stop_s)

        return data

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _resolve_inputs(self, spec, data, scheduler, output_index, ext_inputs_set):
        """Build the inputs dict for one process execution.

        For inputs with aggregation: read from history and aggregate the last
        N values where N = consumer_period / producer_period (window alignment).
        For all other inputs: read current state value.
        """
        inputs = {}

        for inp in spec.inputs:
            # source='time': read directly from SharedState['time'] — no producer needed.
            if inp.source == 'time':
                _, var = inp.key.split('.', 1)
                inputs[inp.key] = data['time'].get(var)
                continue

            category, variable = inp.key.split('.', 1)

            # Optional input with no producer: skip resolution and use default value.
            if inp.optional and inp.key not in output_index and inp.key not in ext_inputs_set:
                inputs[inp.key] = inp.default
                continue

            if inp.aggregation and inp.key not in ext_inputs_set and inp.source != 'external':
                # Aggregate from history using the last consumer-window of values.
                history = (
                    data.get(category, {})
                        .get('history', {})
                        .get(variable, [])
                )
                if history:
                    producer = output_index.get(inp.key)
                    if producer:
                        consumer_period  = frequency_to_seconds(spec.frequency)
                        producer_period  = frequency_to_seconds(producer.frequency)
                        window           = consumer_period // producer_period
                        if window == 0:
                            # Consumer finer than producer: aggregation is a
                            # configuration error caught at validation time.
                            # Fall back to current state to fail safely at runtime.
                            value = (
                                data.get(category, {})
                                    .get('state', {})
                                    .get(variable)
                            )
                            continue
                        recent = history[-window:] if len(history) >= window else history
                    else:
                        recent = history
                    value = self._agg_registry.apply(inp.aggregation, recent)
                else:
                    # No history yet: fall back to current state.
                    value = (
                        data.get(category, {})
                            .get('state', {})
                            .get(variable)
                    )
            else:
                value = (
                    data.get(category, {})
                        .get('state', {})
                        .get(variable)
                )

            inputs[inp.key] = value

        return inputs

    def _apply_outputs(self, spec, outputs, data):
        """Write process outputs to SharedState state and history."""
        for field in spec.outputs:
            value    = outputs[field.key]
            category, variable = field.key.split('.', 1)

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
            data[category].setdefault('state', {})[variable] = value

            # Append to history (list of values in production order).
            (
                data[category]
                    .setdefault('history', {})
                    .setdefault(variable, [])
                    .append(value)
            )
