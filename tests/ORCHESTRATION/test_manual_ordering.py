#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
# Author : Nicolas De Cock (nicolas.decock1@gmail.com)
# This file is part of the PASE software, and is distributed under the MIT license.

"""
Manual (total explicit_order) ordering mode.

When the scenario lists every process in explicit_order, the modeller owns the
execution order: the socle executes it verbatim and stops policing it. This
unlocks two patterns a monolithic model relies on but the inferred (topological)
mode forbids:
  - same-tick feedback between two processes (would be a cycle), and
  - a key written by several processes in sequence (read-modify-write).

The inferred mode (no / partial explicit_order) must keep rejecting both.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from pase.processes.spec import IOField, ProcessSpec
from pase.processes.registry import ProcessRegistry
from pase.orchestration.orchestrator import Orchestrator
from pase.shared_state import build_shared_state, SharedState


# ---------------------------------------------------------------------------
# Helpers — a two-process feedback loop with a read-modify-write on climate.acc
# ---------------------------------------------------------------------------

def _grow_spec():
    """climate.grow: reads its own acc + a flag from cut (same-tick feedback)."""
    return ProcessSpec(
        process_id='climate.grow',
        frequency='daily',
        inputs=[IOField('climate.acc', '-'), IOField('management.cut_flag', '-')],
        outputs=[IOField('climate.acc', '-')],
        run=lambda i: {'climate.acc': (i['climate.acc'] or 0.0) + 1.0},
    )


def _cut_spec():
    """management.cut: reads climate.acc (feedback) and writes it back (RMW)."""
    return ProcessSpec(
        process_id='management.cut',
        frequency='daily',
        inputs=[IOField('climate.acc', '-')],
        outputs=[IOField('climate.acc', '-'), IOField('management.cut_flag', '-')],
        run=lambda i: {'climate.acc': (i['climate.acc'] or 0.0) * 0.5,
                       'management.cut_flag': 1.0},
    )


def _state():
    data = build_shared_state(
        'manual', datetime(2026, 3, 1, tzinfo=timezone.utc),
        dt_s=86400, categories=['climate', 'management'],
    )
    data['climate']['state']['acc'] = 10.0
    return data


# ---------------------------------------------------------------------------
# Inferred mode (default) keeps policing
# ---------------------------------------------------------------------------

def test_inferred_mode_rejects_feedback_and_dual_writer() -> None:
    """Without a total explicit_order the cross-process feedback / dual writer
    is rejected (cycle or 'produced by both')."""
    reg = ProcessRegistry()
    specs = [_grow_spec(), _cut_spec()]
    with pytest.raises(ValueError):
        reg.validate_workflow(specs)


def test_partial_explicit_order_stays_inferred() -> None:
    """A partial explicit_order (not every process listed) does not switch to
    manual mode, so the workflow is still rejected."""
    reg = ProcessRegistry()
    specs = [_grow_spec(), _cut_spec()]
    with pytest.raises(ValueError):
        reg.validate_workflow(specs, explicit_order=['climate.grow'])


# ---------------------------------------------------------------------------
# Manual mode (total explicit_order) relaxes ordering checks
# ---------------------------------------------------------------------------

def test_total_explicit_order_allows_feedback_and_dual_writer() -> None:
    """A total explicit_order accepts the feedback loop and the read-modify-write
    and returns the processes in the given order."""
    reg = ProcessRegistry()
    specs = [_grow_spec(), _cut_spec()]
    ordered = reg.validate_workflow(
        specs, explicit_order=['climate.grow', 'management.cut'],
    )
    assert [s.id for s in ordered] == ['climate.grow', 'management.cut']


def test_manual_mode_runs_with_sequential_semantics() -> None:
    """End-to-end: each day grow does acc += 1, then cut does acc *= 0.5.
    History keeps one end-of-tick value per day, and the day-over-day feedback
    (today reads yesterday's end value) proves the literal sequential order."""
    reg = ProcessRegistry()
    specs = [_grow_spec(), _cut_spec()]
    reg.register_many(specs)
    out = Orchestrator(reg).run(
        SharedState(_state()), specs, duration_s=86400 * 2,
        explicit_order=['climate.grow', 'management.cut'],
    )
    # Day 1: 10+1=11 (grow), 11*0.5=5.5 (cut) -> end 5.5.
    # Day 2: 5.5+1=6.5 (grow), 6.5*0.5=3.25 (cut) -> end 3.25.
    assert out['climate']['history']['acc'] == [5.5, 3.25]


def test_manual_mode_history_is_one_entry_per_tick() -> None:
    """A read-modify-write key (two writers per tick) keeps a single history
    entry per tick, index-aligned with a single-writer companion variable."""
    reg = ProcessRegistry()
    specs = [_grow_spec(), _cut_spec()]
    reg.register_many(specs)
    out = Orchestrator(reg).run(
        SharedState(_state()), specs, duration_s=86400 * 3,
        explicit_order=['climate.grow', 'management.cut'],
    )
    # climate.acc has two writers/tick; management.cut_flag has one. Both must
    # have exactly one entry per daily tick (3), not two for the dual-written key.
    assert len(out['climate']['history']['acc']) == 3
    assert len(out['management']['history']['cut_flag']) == 3


def test_manual_mode_other_order_changes_result() -> None:
    """Reversing the explicit order changes the outcome — order is load-bearing
    and taken verbatim (cut before grow: acc *= 0.5 then += 1)."""
    reg = ProcessRegistry()
    specs = [_grow_spec(), _cut_spec()]
    reg.register_many(specs)
    out = Orchestrator(reg).run(
        SharedState(_state()), specs, duration_s=86400,
        explicit_order=['management.cut', 'climate.grow'],
    )
    # Day 1: 10*0.5=5.0 (cut), 5.0+1=6.0 (grow) -> one end-of-tick entry.
    assert out['climate']['history']['acc'] == [6.0]
