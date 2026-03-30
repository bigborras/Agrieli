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

from pase.processes.spec import ProcessSpec, FREQUENCY_RANK
from pase.sharestate import DIMENSIONLESS_UNITS, _unit_registry


class ProcessRegistry:
    """Registry of ProcessSpec objects.

    Processes are stored in insertion order (Python dict, 3.7+).
    """

    def __init__(self):
        self._specs = {}  # id -> ProcessSpec

    def register(self, spec):
        """Register a single ProcessSpec. Raises if id is already taken."""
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
        """Return a registered ProcessSpec by id."""
        if process_id not in self._specs:
            raise KeyError(f"Unknown process '{process_id}'")
        return self._specs[process_id]

    def list_ids(self):
        """Return registered process ids in insertion order."""
        return list(self._specs.keys())

    def select(self, ids):
        """Return ProcessSpec objects for the given ids, in the order given."""
        return [self.get(pid) for pid in ids]

    def validate_workflow(self, processes, required_outputs=None, external_inputs=None):
        """Validate a set of processes and return them in topological (execution) order.

        Raises ValueError with all collected errors if the workflow is invalid.

        processes       : list of ProcessSpec to validate together.
        required_outputs: list of output keys that must be produced by the workflow.
        external_inputs : set of input keys provided from outside the workflow
                          (e.g. weather data). These bypass dependency validation.
        """

        external_inputs = set(external_inputs or [])
        required_outputs = list(required_outputs or [])
        errors = []

        # --- uniqueness of process ids ---
        seen_ids = set()
        for p in processes:
            if p.id in seen_ids:
                errors.append(f"Duplicate process id '{p.id}'")
            seen_ids.add(p.id)

        # --- calibration / scientific-validity constraints ---
        for p in processes:
            for target_id in p.requires:
                if target_id not in seen_ids:
                    errors.append(
                        f"Process '{p.id}' requires '{target_id}' "
                        f"which is not in the workflow"
                    )

        # --- build output index: output key -> process id ---
        output_index = {}
        for p in processes:
            for field in p.outputs:
                if field.key in output_index:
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

                # frequency compatibility
                prod_rank = FREQUENCY_RANK[producer.frequency]
                cons_rank = FREQUENCY_RANK[p.frequency]
                if prod_rank < cons_rank:
                    # producer finer than consumer: aggregation required on the input
                    if not inp.aggregation:
                        errors.append(
                            f"Process '{p.id}': input '{inp.key}' produced at "
                            f"'{producer.frequency}' but consumed at '{p.frequency}' "
                            f"— 'aggregation' is required on the input field"
                        )
                elif prod_rank > cons_rank and inp.aggregation:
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

                # unit compatibility
                if not _units_compatible(producer_output.unit, inp.unit):
                    errors.append(
                        f"Process '{p.id}': input '{inp.key}' expects unit '{inp.unit}' "
                        f"but producer '{producer_id}' declares '{producer_output.unit}'"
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
            bullet_list = '\n'.join(f'  - {e}' for e in errors)
            raise ValueError(
                f"Workflow validation failed ({len(errors)} error(s)):\n{bullet_list}"
            )

        # --- topological sort (also detects cycles) ---
        # edges[id] = set of process ids that must run before id
        freq_rank = {p.id: FREQUENCY_RANK[p.frequency] for p in processes}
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
                if inp.aggregation and freq_rank[producer_id] < freq_rank[p.id]:
                    continue
                edges[p.id].add(producer_id)

        try:
            sorted_ids = _topological_sort(list(edges.keys()), edges)
        except ValueError as exc:
            raise ValueError(f"Workflow validation failed (1 error(s)):\n  - {exc}") from exc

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