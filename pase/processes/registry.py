#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
# Author : Nicolas De Cock (nicolas.decock1@gmail.com)
# This file is part of the PASE software, and is distributed under the MIT license.

"""
ProcessRegistry: register, select, and validate a set of process specs.

validate_workflow(...) returns the processes sorted in topological (execution) order.
It collects all errors before raising, so the full list of problems is reported at once.
"""

import warnings

from pint.errors import PintError

from pase.processes.spec import ProcessSpec, frequency_period_s, is_total_order
from pase.orchestration.aggregations import CUMULATIVE_AGGREGATIONS
from pase.shared_state import (DIMENSIONLESS_UNITS, _unit_registry,
                               format_error_list, unit_conversion_factor,
                               effective_unit)


class ProcessRegistry:
    """Registry of ProcessSpec objects.

    Processes are stored in insertion order (Python dict, 3.7+).
    """

    def __init__(self):
        self._specs = {}  # id -> ProcessSpec

    def register(self, spec):
        """Register a single ProcessSpec.

        Raises TypeError if ``spec`` is not a ProcessSpec, or ValueError if its
        id is already registered.
        """
        if not isinstance(spec, ProcessSpec):
            raise TypeError("'spec' must be a ProcessSpec instance")
        if spec.id in self._specs:
            raise ValueError(f"Process '{spec.id}' is already registered")
        self._specs[spec.id] = spec

    def register_many(self, specs):
        """Register multiple ProcessSpec objects in order."""
        for spec in specs:
            self.register(spec)

    def get(self, process_id):
        """Return a registered ProcessSpec by id.

        Raises KeyError if ``process_id`` is not registered.
        """
        if process_id not in self._specs:
            raise KeyError(f"Unknown process '{process_id}'")
        return self._specs[process_id]

    def list_ids(self):
        """Return registered process ids in insertion order."""
        return list(self._specs.keys())

    def select(self, ids):
        """Return ProcessSpec objects for the given ids, in the order given."""
        return [self.get(pid) for pid in ids]

    def validate_workflow(self, processes, required_outputs=None, external_inputs=None,
                          explicit_order=None):
        """Validate a set of processes and return them in execution order.

        Raises ValueError with all collected errors if the workflow is invalid.

        processes       : list of ProcessSpec to validate together.
        required_outputs: list of output keys that must be produced by the workflow.
        external_inputs : set of input keys provided from outside the workflow
                          (e.g. weather data). These bypass dependency validation.
        explicit_order  : optional list of process_ids giving the intra-tick
                          execution order (read from the scenario YAML).

        Two ordering modes:
          - Inferred (default, or a *partial* explicit_order): the execution order
            is derived by a topological sort of the data dependencies, which also
            detects cycles, and a key may have only one producer. This is the safe
            mode for descending (acyclic) graphs.
          - Manual (a *total* explicit_order listing every process): the modeller
            states the full order, so the socle executes it literally and does not
            police it — same-tick feedback edges and a key written by several
            processes (sequential read-modify-write) are allowed. The order is
            taken from explicit_order; no topological sort or cycle detection is
            run. All the non-ordering checks below (dependency existence, unit,
            kind, grid, frequency/aggregation) still apply in both modes.
        """

        external_inputs = set(external_inputs or [])
        required_outputs = list(required_outputs or [])
        explicit_order = list(explicit_order or [])
        # Manual mode: every process is listed in explicit_order, so its order is
        # fully determined and the modeller owns it (mirrors the hand-written
        # sequence of a monolithic model). Ordering checks are then relaxed.
        manual_order = is_total_order((p.id for p in processes), explicit_order)
        errors = []

        # --- uniqueness of process ids ---
        seen_ids = set()
        for p in processes:
            if p.id in seen_ids:
                errors.append(f"Duplicate process id '{p.id}'")
            seen_ids.add(p.id)

        # --- explicit ordering dependencies (ProcessSpec.requires) ---
        # 'requires' lists process ids that must run before this one (used for
        # scientific-validity ordering beyond pure data dependencies). Each target
        # must exist in the workflow; the ordering itself is enforced in the
        # topological sort below. An empty 'requires' imposes no constraint.
        for p in processes:
            for target_id in p.requires:
                if target_id not in seen_ids:
                    errors.append(
                        f"Process '{p.id}' requires '{target_id}' "
                        f"which is not in the workflow"
                    )

        # --- build output index: output key -> process id ---
        # In manual mode a key may legitimately have several writers (a later
        # process reads the current value and writes it back — sequential
        # read-modify-write, e.g. a cut/grazing step mutating biomass after the
        # growth step). The first writer is kept as the representative producer
        # for the downstream unit/kind/frequency checks; the writers of one key
        # are expected to agree on its unit and kind.
        output_index = {}
        for p in processes:
            for field in p.outputs:
                if field.key in output_index:
                    if not manual_order:
                        errors.append(
                            f"Output key '{field.key}' produced by both "
                            f"'{output_index[field.key]}' and '{p.id}'"
                        )
                else:
                    output_index[field.key] = p.id

        # --- dependency, frequency, unit, and kind checks ---
        for p in processes:
            for inp in p.inputs:
                # external inputs, source='external', and source='time' bypass dependency validation
                if inp.source in ('external', 'time') or inp.key in external_inputs:
                    continue

                if inp.key not in output_index:
                    if inp.optional:
                        warnings.warn(
                            f"Process '{p.id}': optional input '{inp.key}' has no "
                            f"producer — default value {inp.default!r} will be used",
                            UserWarning,
                            stacklevel=2,
                        )
                        continue
                    errors.append(
                        f"Process '{p.id}': input '{inp.key}' is not produced by any "
                        f"process and not listed in external_inputs"
                    )
                    continue

                producer_id = output_index[inp.key]

                # a process consuming its own previous output is not a cycle
                # (it reads its state from the previous timestep)
                if producer_id == p.id:
                    continue

                producer = next(q for q in processes if q.id == producer_id)
                producer_output = next(f for f in producer.outputs if f.key == inp.key)

                # frequency compatibility (finer = shorter period)
                prod_s = frequency_period_s(producer.frequency)
                cons_s = frequency_period_s(p.frequency)
                if prod_s < cons_s:
                    # producer finer than consumer: aggregation required on the input
                    if not inp.aggregation:
                        errors.append(
                            f"Process '{p.id}': input '{inp.key}' produced at "
                            f"'{producer.frequency}' but consumed at '{p.frequency}' "
                            f"— 'aggregation' is required on the input field"
                        )
                    else:
                        # The aggregation window is window = consumer_period //
                        # producer_period (integer). If the consumer period is not an
                        # integer multiple of the producer period, the window is
                        # truncated, dropping the fractional tail every window. The
                        # only built-in pair affected is weekly -> monthly (30 d =
                        # 4.28 weeks -> window 4). For *cumulative* aggregations
                        # (sum/integral) this is a silent magnitude under-count -> hard
                        # error. For *intensive* ones (mean/last/max/min) the window is
                        # merely slightly short -> the value stays approximately right,
                        # so warn instead of blocking.
                        if cons_s % prod_s != 0:
                            detail = (
                                f"input '{inp.key}' aggregates a '{producer.frequency}' "
                                f"producer into a '{p.frequency}' consumer, but "
                                f"'{p.frequency}' ({cons_s}s) is not an integer multiple "
                                f"of '{producer.frequency}' ({prod_s}s) — the aggregation "
                                f"window is truncated to {cons_s // prod_s}"
                            )
                            if inp.aggregation in CUMULATIVE_AGGREGATIONS:
                                errors.append(
                                    f"Process '{p.id}': {detail}, which silently "
                                    f"under-counts a cumulative aggregation "
                                    f"('{inp.aggregation}'). Use divisible frequencies."
                                )
                            else:
                                warnings.warn(
                                    f"Process '{p.id}': {detail}; '{inp.aggregation}' is "
                                    f"intensive so the value stays approximate, but the "
                                    f"window does not cover the full consumer period.",
                                    UserWarning,
                                    stacklevel=2,
                                )
                elif prod_s > cons_s and inp.aggregation:
                    # consumer finer than producer: aggregation makes no sense here.
                    # The consumer reads the last state value; declaring aggregation
                    # would cause window = consumer_period // producer_period = 0,
                    # leading to silently incorrect behaviour.
                    errors.append(
                        f"Process '{p.id}': input '{inp.key}' declares "
                        f"aggregation='{inp.aggregation}' but producer '{producer_id}' "
                        f"runs at '{producer.frequency}' (slower than consumer "
                        f"'{p.frequency}') — aggregation is only valid when the "
                        f"producer is finer than the consumer"
                    )
                # prod_rank > cons_rank without aggregation: consumer finer than
                # producer is allowed; reads the last state value at each tick.

                # unit compatibility. effective_unit() applies the aggregation's
                # dimensional transform ('integral' multiplies the producer's
                # per-time rate by the producer period: W/m^2 -> J/m^2); it is
                # the single authority shared with the orchestrator's runtime
                # scaling so the two never diverge.
                effective_producer_unit = effective_unit(
                    producer_output.unit, inp.aggregation
                )
                integrated = " (integrated over time)" if inp.aggregation == 'integral' else ""
                if not _units_compatible(effective_producer_unit, inp.unit):
                    errors.append(
                        f"Process '{p.id}': input '{inp.key}' expects unit '{inp.unit}' "
                        f"but producer '{producer_id}' declares "
                        f"'{producer_output.unit}'{integrated}"
                    )
                elif effective_producer_unit != inp.unit:
                    # Dimensionally compatible but different units: a multiplicative
                    # scaling is applied at runtime. Reject conversions that are not a
                    # simple scaling (affine/offset units like degC<->K are out of
                    # scope for now — see unit_conversion_factor).
                    try:
                        unit_conversion_factor(effective_producer_unit, inp.unit)
                    except ValueError as exc:
                        errors.append(
                            f"Process '{p.id}': input '{inp.key}' needs converting "
                            f"producer unit '{producer_output.unit}'{integrated} to "
                            f"'{inp.unit}', which is not a simple multiplicative "
                            f"scaling ({exc})"
                        )

                # kind consistency
                if producer_output.kind != inp.kind:
                    errors.append(
                        f"Process '{p.id}': input '{inp.key}' declares kind='{inp.kind}' "
                        f"but producer '{producer_id}' declares kind='{producer_output.kind}'"
                    )
                elif inp.kind == 'grid' and producer_output.grid_key != inp.grid_key:
                    errors.append(
                        f"Process '{p.id}': input '{inp.key}' expects "
                        f"grid_key='{inp.grid_key}' but producer '{producer_id}' "
                        f"declares grid_key='{producer_output.grid_key}'"
                    )

        # --- required outputs ---
        for key in required_outputs:
            if key not in output_index:
                errors.append(f"Required output '{key}' is not produced by any process")

        if errors:
            raise ValueError(format_error_list("Workflow validation failed", errors))

        # --- manual mode: order is taken verbatim from explicit_order ---
        # The modeller listed every process, so the order is fully specified.
        # Skip the topological sort (and its cycle detection): same-tick feedback
        # loops are allowed here and would otherwise be rejected as cycles. The
        # scheduler re-applies the same explicit_order, so the two stay consistent.
        if manual_order:
            rank = {pid: i for i, pid in enumerate(explicit_order)}
            return sorted(processes, key=lambda p: rank[p.id])

        # --- topological sort (also detects cycles) ---
        # edges[id] = set of process ids that must run before id
        freq_period = {p.id: frequency_period_s(p.frequency) for p in processes}
        edges = {p.id: set() for p in processes}
        for p in processes:
            for inp in p.inputs:
                if inp.source in ('external', 'time') or inp.key in external_inputs:
                    continue
                if inp.key not in output_index:
                    continue
                producer_id = output_index[inp.key]
                if producer_id == p.id:  # exclude self-dependencies
                    continue
                # Cross-frequency aggregated reads: the producer runs at a finer
                # frequency than the consumer and an aggregation is declared.
                # The consumer reads from the producer's *history* (past values),
                # so there is no same-tick ordering constraint.  Excluding this
                # edge prevents spurious cycle detection between models that are
                # legitimately coupled across different timescales.
                if inp.aggregation and freq_period[producer_id] < freq_period[p.id]:
                    continue
                edges[p.id].add(producer_id)

        # Explicit ordering constraints declared via ProcessSpec.requires:
        # a process listing another in 'requires' must run after it. An empty
        # 'requires' imposes no constraint (the model is compatible with any
        # ordering). Targets were checked for existence above; a cycle introduced
        # here is reported by the topological sort below.
        for p in processes:
            for target_id in p.requires:
                if target_id == p.id:  # a self-requirement is meaningless
                    continue
                edges[p.id].add(target_id)

        try:
            sorted_ids = _topological_sort(list(edges.keys()), edges)
        except ValueError as exc:
            raise ValueError(format_error_list("Workflow validation failed", [str(exc)])) from exc

        id_to_spec = {p.id: p for p in processes}
        return [id_to_spec[pid] for pid in sorted_ids]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _units_compatible(unit_producer, unit_consumer):
    """Return True if two unit strings are dimensionally compatible."""
    # shortcut: exact same string
    if unit_producer == unit_consumer:
        return True
    # both dimensionless
    if unit_producer in DIMENSIONLESS_UNITS and unit_consumer in DIMENSIONLESS_UNITS:
        return True
    # use pint for dimensional compatibility
    try:
        q1 = _unit_registry.parse_expression(unit_producer)
        q2 = _unit_registry.parse_expression(unit_consumer)
        return q1.dimensionality == q2.dimensionality
    except PintError:
        return False


def _topological_sort(process_ids, edges):
    """Return process ids sorted so that each dependency runs before its consumer.

    Raises ValueError if a cycle is detected.
    edges: dict {id -> set of ids that must run before id}
    """

    visited = set()
    in_stack = set()
    order = []

    def visit(node):
        if node in in_stack:
            raise ValueError(f"cycle detected involving process '{node}'")
        if node in visited:
            return
        in_stack.add(node)
        for dep in sorted(edges.get(node, set())):  # sorted for determinism
            visit(dep)
        in_stack.remove(node)
        visited.add(node)
        order.append(node)

    for pid in sorted(process_ids):  # sorted for determinism
        visit(pid)

    # order is post-order: dependencies are appended before their consumers
    return order