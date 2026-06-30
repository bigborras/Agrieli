#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
# Author : Nicolas De Cock (nicolas.decock1@gmail.com)
# This file is part of the PASE software, and is distributed under the MIT license.

"""
Energy-conservation properties of the orchestration socle (not of any model).

The "models" here are throwaway stubs that inject a known rate; what is under
test is the socle's period-aware integral aggregation and its time windows.

Two orthogonal invariants:

Test 1 - invariance to the producer time step.
    A piecewise-constant rate (one value per 30-day block) is integrated by a
    fixed monthly consumer. The per-window integral must be identical whatever
    the producer sampling resolution (daily / hourly / quarter_hourly), because
    integral = sum(values) * producer_period. This guards the historical bug
    where the sum was multiplied by the base time step instead of the producer
    period.

Test 2 - scaling with the consumer window + total conservation.
    A single hourly producer at constant rate feeds three parallel consumers
    (daily / weekly / monthly). Each full window must integrate to rate * its own
    period, and over a 210-day span (= lcm(7, 30) days, so all windows tile it
    exactly) the total energy must be identical across the three windowings.

Note on warm-up: a cumulative consumer is skipped on its first, partial window
and the socle appends a 0 sentinel to keep history index-aligned. So every
series starts with a leading 0; the 0 is the additive identity and does not
affect the totals.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from pase.processes.spec import IOField
from pase.processes.model import BaseProcessModel
from pase.processes.registry import ProcessRegistry
from pase.shared_state import SharedState
from pase.orchestration.orchestrator import Orchestrator

HOUR  = 3600
DAY   = 86_400
WEEK  = 604_800
MONTH = 2_592_000          # 30 days, socle convention

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_ss(dt_s, *categories):
    data = {
        'meta': {'scenario_id': 'energy', 'time_base': 'UTC', 'units': {}, 'grids': {}},
        'time': {'t0': T0, 't': 0, 'dt_s': dt_s},
    }
    for cat in categories:
        data[cat] = {'state': {}, 'history': {}, 'units': {}}
    return SharedState(data)


def _registry(*specs):
    reg = ProcessRegistry()
    reg.register_many(list(specs))
    return reg


# ---------------------------------------------------------------------------
# Stub injectors (deliberately trivial: the socle is what is being tested)
# ---------------------------------------------------------------------------

RATES = [10.0, 25.0, 7.0]          # rate (W) held constant within each 30-day block


class StepRateSource(BaseProcessModel):
    """Emit a rate that is constant within each 30-day block (Test 1)."""

    process_id = 'climate.flux'

    def __init__(self, frequency):
        self.frequency = frequency          # the "time step" knob

    def inputs(self):
        return [IOField('time.t', 's', source='time')]

    def outputs(self):
        return [IOField('climate.flux_w', 'W')]

    def run(self, inputs):
        block = min(int(inputs['time.t'] // MONTH), len(RATES) - 1)
        return {'climate.flux_w': RATES[block]}


class ConstantRateSource(BaseProcessModel):
    """Emit a constant rate at the hourly frequency (Test 2)."""

    process_id = 'climate.flux'
    frequency  = 'hourly'

    def __init__(self, rate):
        self._rate = rate

    def inputs(self):
        return []

    def outputs(self):
        return [IOField('climate.flux_w', 'W')]

    def run(self, inputs):
        return {'climate.flux_w': self._rate}


class Integrator(BaseProcessModel):
    """Integrate the shared flux over the consumer window (rate -> energy)."""

    def __init__(self, process_id, frequency, out_key, in_key='climate.flux_w'):
        self.process_id = process_id
        self.frequency  = frequency
        self._out = out_key
        self._in  = in_key

    def inputs(self):
        return [IOField(self._in, 'J', aggregation='integral')]

    def outputs(self):
        return [IOField(self._out, 'J')]

    def run(self, inputs):
        return {self._out: inputs[self._in]}


# ---------------------------------------------------------------------------
# Test 1 - invariance to the producer time step
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('producer_freq, base_dt', [
    ('daily',          DAY),
    ('hourly',         HOUR),
    ('quarter_hourly', 900),
])
def test_monthly_integral_invariant_to_producer_timestep(producer_freq, base_dt):
    """The monthly integral of a piecewise rate does not depend on sampling.

    Whatever the producer fires at (daily/hourly/quarter_hourly), each full
    monthly window integrates the active block rate over exactly 30 days. The
    expected series is the same constant for all three resolutions, which proves
    the invariance and the analytic value at once. The leading 0 is the warm-up
    sentinel (consumer skipped on its first, partial window).
    """
    producer = StepRateSource(producer_freq).build_spec()
    consumer = Integrator('crop.cumulated', 'monthly', 'crop.energy_j').build_spec()
    ss = _build_ss(base_dt, 'climate', 'crop')

    data = Orchestrator(_registry(producer, consumer)).run(
        ss, [producer, consumer], duration_s=4 * MONTH,
    )

    assert data['crop']['history']['energy_j'] == pytest.approx(
        [0.0, RATES[0] * MONTH, RATES[1] * MONTH, RATES[2] * MONTH]
    )


# ---------------------------------------------------------------------------
# Test 2 - scaling with the consumer window + total conservation
# ---------------------------------------------------------------------------

def test_integral_scales_with_consumer_window_and_conserves_total():
    """One producer, three windows: each scales correctly and the total is conserved.

    A constant hourly rate feeds daily, weekly and monthly integrators in
    parallel. Each full window integrates to rate * its own period. Over 210 days
    (= lcm(7, 30) days) the daily, weekly and monthly windows all tile [0, 210d)
    exactly, so the summed energy is identical across the three windowings.
    """
    rate = 300.0
    # 211 days so the t=210d tick (a multiple of day, week and month) is included:
    # every consumer's coverage then ends exactly at 210 days.
    duration = 211 * DAY

    producer = ConstantRateSource(rate).build_spec()
    daily    = Integrator('crop.daily',   'daily',   'crop.daily_j').build_spec()
    weekly   = Integrator('crop.weekly',  'weekly',  'crop.weekly_j').build_spec()
    monthly  = Integrator('crop.monthly', 'monthly', 'crop.monthly_j').build_spec()
    specs    = [producer, daily, weekly, monthly]
    ss = _build_ss(HOUR, 'climate', 'crop')

    h = Orchestrator(_registry(*specs)).run(ss, specs, duration_s=duration)['crop']['history']

    # Leading warm-up sentinel on every cumulative series.
    assert h['daily_j'][0] == 0.0
    assert h['weekly_j'][0] == 0.0
    assert h['monthly_j'][0] == 0.0

    # Each full window scales with its own consumer period.
    assert all(v == pytest.approx(rate * DAY)   for v in h['daily_j'][1:])
    assert all(v == pytest.approx(rate * WEEK)  for v in h['weekly_j'][1:])
    assert all(v == pytest.approx(rate * MONTH) for v in h['monthly_j'][1:])

    # Total energy conserved across the three windowings (0 sentinel adds nothing).
    total = rate * 210 * DAY
    assert sum(h['daily_j'])   == pytest.approx(total)
    assert sum(h['weekly_j'])  == pytest.approx(total)
    assert sum(h['monthly_j']) == pytest.approx(total)
