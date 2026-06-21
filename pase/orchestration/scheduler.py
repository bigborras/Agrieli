#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
# Author : Nicolas De Cock (nicolas.decock1@gmail.com)
# This file is part of the PASE software, and is distributed under the MIT license.

"""
WorkflowScheduler: deterministic execution plan for a validated workflow.

A plan is a list of (t_s, process_id) tuples covering the interval
[t_start_s, t_stop_s). Within each tick, processes are ordered by:
  1. explicit_order (when provided), then
  2. topological order (as given by ProcessRegistry.validate_workflow).

A warning is emitted for processes not listed in explicit_order.

Convention: monthly = 30 days = 2 592 000 s.
"""

import warnings
from numbers import Integral

from pase.processes.spec import frequency_period_s, is_total_order


class WorkflowScheduler:
    """Build a deterministic execution plan for a validated workflow.

    processes     : list of ProcessSpec, already in topological order
                    (as returned by ProcessRegistry.validate_workflow).
    base_dt_s     : base simulation timestep in seconds; every process period
                    must be an exact multiple of base_dt_s.
    explicit_order: optional list of process_ids; defines the preferred
                    execution order among independent processes (read from YAML).
                    A warning is emitted for processes not listed here.
    """

    def __init__(self, processes, base_dt_s, *, explicit_order=None):
        if not isinstance(base_dt_s, Integral) or base_dt_s <= 0:
            raise ValueError("'base_dt_s' must be a positive integer")

        self.processes  = processes
        self.base_dt_s  = base_dt_s
        self.explicit_order = list(explicit_order or [])

        # Validate that every process period is a multiple of base_dt_s.
        self._periods = {}
        for p in processes:
            period_s = frequency_period_s(p.frequency)
            if period_s % base_dt_s != 0:
                raise ValueError(
                    f"Process '{p.id}' period ({period_s} s) is not a multiple "
                    f"of base_dt_s ({base_dt_s} s)"
                )
            self._periods[p.id] = period_s

        # Build the ordered list of process_ids for intra-tick scheduling.
        self._exec_order = self._build_exec_order()

    def _build_exec_order(self):
        """Return process_ids in execution order.

        If explicit_order is provided, it acts as a primary sort key.
        Processes not listed keep their relative topological position
        (stable sort). A warning is emitted for unlisted processes.

        Two modes, matching ProcessRegistry.validate_workflow:
          - Partial explicit_order (some processes unlisted): the same-frequency
            inversion guard below runs, so a consumer placed before its producer
            at the same tick is rejected (it would silently read a stale input).
          - Total explicit_order (every process listed): the modeller owns the
            full order. The guard is skipped, allowing deliberate same-tick
            feedback (a process reading a value its producer updates later in the
            same tick reads the previous tick's value — the monolithic-loop
            semantics).
        """
        if not self.explicit_order:
            return [p.id for p in self.processes]

        # --- Validate explicit_order entries: no unknowns, no duplicates ---
        known_ids = {p.id for p in self.processes}
        seen_in_order = set()
        for pid in self.explicit_order:
            if pid not in known_ids:
                raise ValueError(
                    f"explicit_order references unknown process '{pid}'. "
                    f"Known processes: {', '.join(sorted(known_ids))}"
                )
            if pid in seen_in_order:
                raise ValueError(
                    f"explicit_order contains duplicate entry '{pid}'"
                )
            seen_in_order.add(pid)

        explicit_rank = {pid: i for i, pid in enumerate(self.explicit_order)}
        n = len(self.processes)

        # Total order = every process is listed. In that case the order is fully
        # specified by the modeller, so the inversion guard is not run (deliberate
        # feedback is allowed); see the method docstring.
        is_total = is_total_order(known_ids, self.explicit_order)

        # --- Guard: detect same-frequency dependency inversions (partial only) ---
        # Build a lookup from output key to producer id.
        output_to_producer = {
            f.key: p.id
            for p in self.processes
            for f in p.outputs
        }
        if not is_total:
            for p in self.processes:
                if p.id not in explicit_rank:
                    continue
                for inp in p.inputs:
                    # Skip cross-frequency reads (aggregated history) and
                    # external / time sources — they have no same-tick constraint.
                    if inp.source in ('external', 'time') or inp.aggregation:
                        continue
                    producer_id = output_to_producer.get(inp.key)
                    if not producer_id or producer_id == p.id:
                        continue
                    producer = next(q for q in self.processes if q.id == producer_id)
                    if producer.frequency != p.frequency:
                        continue  # different frequencies: no same-tick constraint
                    if producer_id not in explicit_rank:
                        # Producer not listed → sorted after all listed processes.
                        # Consumer is listed → will always fire first. Violation.
                        raise ValueError(
                            f"explicit_order lists '{p.id}' but not its dependency "
                            f"'{producer_id}' — '{p.id}' would fire before "
                            f"'{producer_id}' at the same tick ('{p.frequency}'). "
                            f"Add '{producer_id}' before '{p.id}' in explicit_order."
                        )
                    if explicit_rank[producer_id] >= explicit_rank[p.id]:
                        raise ValueError(
                            f"explicit_order places '{p.id}' before its dependency "
                            f"'{producer_id}' — both run at '{p.frequency}' and would "
                            f"fire at the same tick. Move '{producer_id}' before "
                            f"'{p.id}' in explicit_order."
                        )

        missing = [p.id for p in self.processes if p.id not in explicit_rank]
        if missing:
            warnings.warn(
                f"Processes not listed in explicit_order will fall back to "
                f"topological order: {', '.join(missing)}",
                stacklevel=3,
            )

        # Stable sort: listed processes get their explicit rank;
        # unlisted processes get rank n + their topological position.
        indexed = list(enumerate(self.processes))
        indexed.sort(key=lambda x: explicit_rank.get(x[1].id, n + x[0]))
        return [p.id for _, p in indexed]

    def build_plan(self, t_start_s, t_stop_s):
        """Return a list of (t_s, process_id) for the interval [t_start_s, t_stop_s).

        At each tick t, a process fires if (t - t_start_s) is a multiple of
        its period. The order within a tick follows self._exec_order.
        """
        if not isinstance(t_start_s, int) or not isinstance(t_stop_s, int):
            raise ValueError("'t_start_s' and 't_stop_s' must be integers")
        if t_stop_s <= t_start_s:
            raise ValueError("'t_stop_s' must be greater than 't_start_s'")

        plan = []
        t = t_start_s
        while t < t_stop_s:
            elapsed = t - t_start_s
            for pid in self._exec_order:
                if elapsed % self._periods[pid] == 0:
                    plan.append((t, pid))
            t += self.base_dt_s
        return plan
