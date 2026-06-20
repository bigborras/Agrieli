from __future__ import annotations

import warnings
from datetime import datetime, timezone

import numpy as np
import pytest

from pase.processes.spec import IOField, ProcessSpec
from pase.processes.registry import ProcessRegistry
from pase.shared_state import SharedState
from pase.orchestration.orchestrator import Orchestrator

T0   = datetime(2026, 1, 1, tzinfo=timezone.utc)
DT_S = 3600  # hourly base tick


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_ss(*categories):
    """Build a SharedState declaring the given categories.

    Bypasses build_shared_state to avoid the grid requirement for crop/soil,
    which is not relevant for orchestrator unit tests.
    """
    data = {
        'meta': {'scenario_id': 'test', 'time_base': 'UTC', 'units': {}, 'grids': {}},
        'time': {'t0': T0, 't': 0, 'dt_s': DT_S},
    }
    for cat in categories:
        data[cat] = {'state': {}, 'history': {}, 'units': {}}
    return SharedState(data)


def _make_spec(process_id, frequency, inputs, outputs, run):
    return ProcessSpec(process_id=process_id, frequency=frequency,
                       inputs=inputs, outputs=outputs, run=run)


def _out(key, unit='-'):
    return IOField(key, unit)


def _inp(key, unit='-', aggregation=None, source='shared_state'):
    return IOField(key, unit, aggregation=aggregation, source=source)


def _make_registry(*specs):
    reg = ProcessRegistry()
    reg.register_many(list(specs))
    return reg


# ---------------------------------------------------------------------------
# Basic execution
# ---------------------------------------------------------------------------

def test_orchestrator_writes_to_state() -> None:
    """A process output is written into shared_state[category]['state']."""
    outs = [_out('climate.temp', 'degC')]
    spec = _make_spec('climate.forcing', 'hourly', [], outs,
                      lambda i: {'climate.temp': 20.0})
    reg  = _make_registry(spec)
    data = Orchestrator(reg).run(_build_ss('climate'), [spec], duration_s=DT_S)
    assert data['climate']['state']['temp'] == 20.0


def test_orchestrator_appends_to_history() -> None:
    """A process output is appended to shared_state[category]['history']."""
    outs = [_out('climate.temp', 'degC')]
    spec = _make_spec('climate.forcing', 'hourly', [], outs,
                      lambda i: {'climate.temp': 20.0})
    reg  = _make_registry(spec)
    data = Orchestrator(reg).run(_build_ss('climate'), [spec], duration_s=DT_S)
    assert data['climate']['history']['temp'] == [20.0]


def test_orchestrator_history_accumulates_across_ticks() -> None:
    """History grows one entry per tick; values reflect the per-tick output."""
    outs = [_out('climate.temp', 'degC')]
    tick = [0]
    def run(inputs):
        tick[0] += 1
        return {'climate.temp': float(tick[0])}
    spec = _make_spec('climate.forcing', 'hourly', [], outs, run)
    reg  = _make_registry(spec)
    data = Orchestrator(reg).run(_build_ss('climate'), [spec], duration_s=3 * DT_S)
    assert data['climate']['history']['temp'] == [1.0, 2.0, 3.0]


def test_orchestrator_advances_time_to_t_stop() -> None:
    """The orchestrator advances time up to t_stop = t_start + duration_s."""
    outs = [_out('climate.temp', 'degC')]
    spec = _make_spec('climate.forcing', 'hourly', [], outs,
                      lambda i: {'climate.temp': 0.0})
    reg = _make_registry(spec)
    ss  = _build_ss('climate')
    Orchestrator(reg).run(ss, [spec], duration_s=2 * DT_S)
    assert ss.get_time_s() == 2 * DT_S


# ---------------------------------------------------------------------------
# Output contract validation
# ---------------------------------------------------------------------------

def test_orchestrator_raises_on_missing_output_key() -> None:
    """A process omitting a declared output key raises ValueError at run time."""
    outs = [_out('climate.temp', 'degC'), _out('climate.radiation', 'W/m^2')]
    spec = _make_spec('climate.forcing', 'hourly', [], outs,
                      lambda i: {'climate.temp': 20.0})  # radiation missing
    reg = _make_registry(spec)
    with pytest.raises(ValueError, match='missing keys'):
        Orchestrator(reg).run(_build_ss('climate'), [spec], duration_s=DT_S)


def test_orchestrator_raises_on_extra_output_key() -> None:
    """A process returning an undeclared key raises ValueError at run time."""
    outs = [_out('climate.temp', 'degC')]
    spec = _make_spec('climate.forcing', 'hourly', [], outs,
                      lambda i: {'climate.temp': 20.0, 'climate.extra': 1.0})
    reg = _make_registry(spec)
    with pytest.raises(ValueError, match='extra keys'):
        Orchestrator(reg).run(_build_ss('climate'), [spec], duration_s=DT_S)


# ---------------------------------------------------------------------------
# Multi-process and dependency
# ---------------------------------------------------------------------------

def test_orchestrator_passes_input_from_previous_output() -> None:
    """A later process in the chain receives the earlier process's output as input."""
    outs1 = [_out('climate.temp', 'degC')]
    s1 = _make_spec('climate.forcing', 'hourly', [], outs1,
                    lambda i: {'climate.temp': 25.0})

    received = {}
    outs2 = [_out('management.action', '-')]
    def run2(inputs):
        received['temp'] = inputs['climate.temp']
        return {'management.action': 0.0}
    s2 = _make_spec('management.consumer', 'hourly',
                    [_inp('climate.temp', 'degC')], outs2, run2)

    reg = _make_registry(s1, s2)
    Orchestrator(reg).run(_build_ss('climate', 'management'), [s1, s2], duration_s=DT_S)
    assert received['temp'] == 25.0


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def test_orchestrator_aggregates_history_for_coarser_consumer() -> None:
    """Hourly climate → daily plant, aggregation='mean'."""
    outs1 = [_out('climate.radiation', 'W/m^2')]
    s1 = _make_spec('climate.forcing', 'hourly', [], outs1,
                    lambda i: {'climate.radiation': 300.0})

    received = {}
    outs2 = [_out('crop.biomass', 'kg/m^2')]
    def run2(inputs):
        received['rad'] = inputs['climate.radiation']
        return {'crop.biomass': 0.0}
    s2 = _make_spec('crop.growth', 'daily',
                    [_inp('climate.radiation', 'W/m^2', aggregation='mean')],
                    outs2, run2)

    ss  = _build_ss('climate', 'crop')
    reg = _make_registry(s1, s2)
    # Run 1 day: climate fires 24 times (hourly), crop fires once (daily)
    Orchestrator(reg).run(ss, [s1, s2], duration_s=86400)
    assert received['rad'] == pytest.approx(300.0)


def test_orchestrator_consumer_finer_reads_last_state() -> None:
    """Daily plant → hourly animal (no aggregation, reads last state value)."""
    outs1 = [_out('crop.biomass', 'kg/m^2')]
    s1 = _make_spec('crop.growth', 'daily', [], outs1,
                    lambda i: {'crop.biomass': 1.5})

    received = {}
    outs2 = [_out('animal.weight', 'kg')]
    def run2(inputs):
        received['biomass'] = inputs['crop.biomass']
        return {'animal.weight': 500.0}
    s2 = _make_spec('animal.herd', 'hourly',
                    [_inp('crop.biomass', 'kg/m^2')],
                    outs2, run2)

    ss  = _build_ss('crop', 'animal')
    reg = _make_registry(s1, s2)
    Orchestrator(reg).run(ss, [s1, s2], duration_s=86400)
    # Animal ran after crop updated state — should read 1.5
    assert received['biomass'] == pytest.approx(1.5)


# ---------------------------------------------------------------------------
# Auto-reference (state from previous tick)
# ---------------------------------------------------------------------------

def test_orchestrator_self_reference_uses_previous_output() -> None:
    """Process accumulates its own output across daily ticks."""
    outs = [_out('soil.water', 'mm')]
    def run(inputs):
        prev = inputs['soil.water'] or 0.0
        return {'soil.water': prev + 10.0}
    spec = _make_spec('soil.balance', 'daily',
                      [_inp('soil.water', 'mm')], outs, run)

    ss  = _build_ss('soil')
    reg = _make_registry(spec)
    data = Orchestrator(reg).run(ss, [spec], duration_s=3 * 86400)
    assert data['soil']['state']['water'] == pytest.approx(30.0)
    assert data['soil']['history']['water'] == pytest.approx([10.0, 20.0, 30.0])


# ---------------------------------------------------------------------------
# Period-aware aggregation (integral)
# ---------------------------------------------------------------------------

def _build_ss_with_base(dt_s, *categories):
    """SharedState with an explicit base timestep (for cross-period tests)."""
    data = {
        'meta': {'scenario_id': 'test', 'time_base': 'UTC', 'units': {}, 'grids': {}},
        'time': {'t0': T0, 't': 0, 'dt_s': dt_s},
    }
    for cat in categories:
        data[cat] = {'state': {}, 'history': {}, 'units': {}}
    return SharedState(data)


def test_orchestrator_integral_uses_producer_period_not_base_step() -> None:
    """'integral' integrates over the producer period, independently of dt_s.

    Base step 900 s, producer hourly (3600 s), daily consumer. The integral of a
    constant 100-unit rate over a full day must be 24 * 100 * 3600 (the producer
    period), not 24 * 100 * 900 (the base step).
    """
    outs1 = [_out('climate.rate', 'W/m^2')]
    s1 = _make_spec('climate.forcing', 'hourly', [], outs1,
                    lambda i: {'climate.rate': 100.0})

    received = {}
    outs2 = [_out('crop.energy', 'J/m^2')]
    def run2(inputs):
        received['e'] = inputs['climate.rate']
        return {'crop.energy': 0.0}
    s2 = _make_spec('crop.growth', 'daily',
                    [IOField('climate.rate', 'J/m^2', aggregation='integral')],
                    outs2, run2)

    ss  = _build_ss_with_base(900, 'climate', 'crop')
    reg = _make_registry(s1, s2)
    # Two days so the consumer's second daily tick reads a full 24-value window.
    Orchestrator(reg).run(ss, [s1, s2], duration_s=2 * 86400)
    assert received['e'] == pytest.approx(24 * 100.0 * 3600)


# ---------------------------------------------------------------------------
# Alias: one producer key consumed through several aggregations
# ---------------------------------------------------------------------------

def test_orchestrator_alias_routes_multiple_aggregations_of_same_key() -> None:
    """A single producer variable feeds a process through mean and max at once."""
    cycle = [10.0, 30.0, 20.0]
    tick = [0]
    def run1(i):
        v = cycle[tick[0] % len(cycle)]
        tick[0] += 1
        return {'climate.temperature_c': v}
    s1 = _make_spec('climate.forcing', 'hourly', [],
                    [_out('climate.temperature_c', 'degC')], run1)

    received = {}
    def run2(inputs):
        received['mean'] = inputs['climate.tmean']
        received['max']  = inputs['climate.tmax']
        return {'crop.x': 0.0}
    s2 = _make_spec('crop.growth', 'daily', [
        IOField('climate.temperature_c', 'degC', aggregation='mean', alias='climate.tmean'),
        IOField('climate.temperature_c', 'degC', aggregation='max',  alias='climate.tmax'),
    ], [_out('crop.x', '-')], run2)

    ss  = _build_ss('climate', 'crop')  # base 3600 s
    reg = _make_registry(s1, s2)
    Orchestrator(reg).run(ss, [s1, s2], duration_s=2 * 86400)
    # Any 24 consecutive values of the period-3 cycle hold 8 of each.
    assert received['mean'] == pytest.approx(20.0)
    assert received['max'] == pytest.approx(30.0)


# ---------------------------------------------------------------------------
# Partial first window
# ---------------------------------------------------------------------------

def test_orchestrator_skips_process_on_partial_first_window_for_cumulative() -> None:
    """A cumulative consumer is skipped while its first window is incomplete.

    The daily consumer integrates an hourly producer. Over a single day it can
    only fire at t=0, where no full day of producer history exists yet: run() is
    not called. A 0 warm-up sentinel is appended to history (to keep series
    index-aligned), but state is left unset.
    """
    s1 = _make_spec('climate.forcing', 'hourly', [],
                    [_out('climate.rate', 'W/m^2')],
                    lambda i: {'climate.rate': 100.0})
    s2 = _make_spec('crop.growth', 'daily',
                    [IOField('climate.rate', 'J/m^2', aggregation='integral')],
                    [_out('crop.energy', 'J/m^2')],
                    lambda i: {'crop.energy': 0.0})
    ss  = _build_ss('climate', 'crop')
    reg = _make_registry(s1, s2)
    data = Orchestrator(reg).run(ss, [s1, s2], duration_s=86400)
    # Skipped at t=0: history gets a 0 warm-up sentinel, state stays unset.
    assert data['crop']['history']['energy'] == [0.0]
    assert 'energy' not in data['crop']['state']


def test_orchestrator_pads_then_runs_cumulative_consumer_at_first_full_window() -> None:
    """Warm-up is padded with 0; the first real value is the first full window.

    Over two days the daily consumer is skipped at t=0 (partial -> 0 sentinel) and
    runs at the second day's tick, integrating the full first day:
    24 h x 100 W/m^2 x 3600 s. History stays index-aligned: [0, full].
    """
    s1 = _make_spec('climate.forcing', 'hourly', [],
                    [_out('climate.rate', 'W/m^2')],
                    lambda i: {'climate.rate': 100.0})
    s2 = _make_spec('crop.growth', 'daily',
                    [IOField('climate.rate', 'J/m^2', aggregation='integral')],
                    [_out('crop.energy', 'J/m^2')],
                    lambda i: {'crop.energy': i['climate.rate']})
    ss  = _build_ss('climate', 'crop')
    reg = _make_registry(s1, s2)
    data = Orchestrator(reg).run(ss, [s1, s2], duration_s=2 * 86400)
    assert data['crop']['history']['energy'] == [0.0, pytest.approx(24 * 100.0 * 3600)]


def test_orchestrator_no_warning_for_intensive_aggregation_partial_window() -> None:
    """An intensive aggregation (mean) does not warn on a partial first window."""
    s1 = _make_spec('climate.forcing', 'hourly', [],
                    [_out('climate.rate', 'W/m^2')],
                    lambda i: {'climate.rate': 100.0})
    s2 = _make_spec('crop.growth', 'daily',
                    [_inp('climate.rate', 'W/m^2', aggregation='mean')],
                    [_out('crop.energy', 'W/m^2')],
                    lambda i: {'crop.energy': 0.0})
    ss  = _build_ss('climate', 'crop')
    reg = _make_registry(s1, s2)
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        Orchestrator(reg).run(ss, [s1, s2], duration_s=86400)


# ---------------------------------------------------------------------------
# Aggregation window determinism (independent of intra-tick order)
# ---------------------------------------------------------------------------

def test_orchestrator_aggregation_window_independent_of_intratick_order() -> None:
    """The window is anchored at tick start, so intra-tick order does not shift it.

    A finer producer emits an increasing counter (0, 1, 2, ...). The daily
    consumer sums one day of producer values. At the day-2 tick the window must
    cover the *preceding* day (values 0..23 → 276), whether the producer runs
    before or after the consumer at that co-tick.
    """
    def run_with_order(explicit_order):
        captured = []
        counter = [0]
        def run1(_inputs):
            v = counter[0]
            counter[0] += 1
            return {'climate.rate': float(v)}
        s1 = _make_spec('climate.forcing', 'hourly', [],
                        [_out('climate.rate', 'W/m^2')], run1)
        def run2(inputs):
            captured.append(inputs['climate.rate'])
            return {'crop.energy': 0.0}
        s2 = _make_spec('crop.growth', 'daily',
                        [_inp('climate.rate', 'W/m^2', aggregation='sum')],
                        [_out('crop.energy', 'W/m^2')], run2)
        ss  = _build_ss('climate', 'crop')
        reg = _make_registry(s1, s2)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            Orchestrator(reg).run(ss, [s1, s2], duration_s=2 * 86400,
                                  explicit_order=explicit_order)
        return captured[-1]  # day-2 consumer (t = 86400)

    producer_first = run_with_order(['climate.forcing', 'crop.growth'])
    consumer_first = run_with_order(['crop.growth', 'climate.forcing'])
    assert producer_first == consumer_first == pytest.approx(276.0)


# ---------------------------------------------------------------------------
# Output guards: None rejection and grid copy-on-write
# ---------------------------------------------------------------------------

def test_orchestrator_rejects_none_for_non_optional_output() -> None:
    """A non-optional output returning None fails at the producer, not later."""
    spec = _make_spec('climate.forcing', 'hourly', [],
                      [_out('climate.temp', 'degC')],
                      lambda i: {'climate.temp': None})
    reg = _make_registry(spec)
    with pytest.raises(ValueError, match='returned None'):
        Orchestrator(reg).run(_build_ss('climate'), [spec], duration_s=DT_S)


class _StubMesh:
    """Minimal mesh exposing get_sourcepoints() for grid shape validation."""
    def __init__(self, n):
        self._n = n

    def get_sourcepoints(self):
        return np.zeros(self._n)


def test_orchestrator_grid_output_history_is_isolated_from_state() -> None:
    """Grid outputs are copied into state and history; mutating the state grid
    in place must not corrupt the history record."""
    out  = IOField('crop.field', 'kg/m^2', kind='grid', grid_key='crop')
    spec = _make_spec('crop.growth', 'daily', [], [out],
                      lambda i: {'crop.field': np.array([1.0, 2.0, 3.0])})
    data = {
        'meta': {'scenario_id': 't', 'time_base': 'UTC', 'units': {},
                 'grids': {'crop': _StubMesh(3)}},
        'time': {'t0': T0, 't': 0, 'dt_s': 86400},
        'crop': {'state': {}, 'history': {}, 'units': {}},
    }
    ss  = SharedState(data)
    reg = _make_registry(spec)
    result = Orchestrator(reg).run(ss, [spec], duration_s=86400)

    # Mutate the current state grid in place.
    result['crop']['state']['field'][0] = 999.0
    # The history snapshot must be unchanged.
    assert result['crop']['history']['field'][0][0] == 1.0


# ---------------------------------------------------------------------------
# Grid key consistency validation
# ---------------------------------------------------------------------------

def test_orchestrator_raises_on_grid_key_mismatch() -> None:
    """A grid input must declare the same grid_key as its producer's output."""
    out = IOField('climate.irradiance', 'W/m^2', kind='grid', grid_key='large')
    s1  = _make_spec('climate.irradiance', 'daily', [], [out],
                     lambda i: {'climate.irradiance': np.ones(100)})
    s2  = _make_spec('crop.growth', 'daily',
                     [IOField('climate.irradiance', 'W/m^2',
                              kind='grid', grid_key='small')],
                     [_out('crop.biomass', 'kg/m^2')],
                     lambda i: {'crop.biomass': 0.0})
    data = {
        'meta': {'scenario_id': 't', 'time_base': 'UTC', 'units': {},
                 'grids': {'large': _StubMesh(100), 'small': _StubMesh(80)}},
        'time': {'t0': T0, 't': 0, 'dt_s': 86400},
        'climate': {'state': {}, 'history': {}, 'units': {}},
        'crop': {'state': {}, 'history': {}, 'units': {}},
    }
    reg = _make_registry(s1, s2)
    with pytest.raises(ValueError, match='grid_key'):
        Orchestrator(reg).run(SharedState(data), [s1, s2], duration_s=86400)


def test_orchestrator_allows_matching_grid_key() -> None:
    """When producer and consumer share a grid_key, execution succeeds."""
    out = IOField('climate.irradiance', 'W/m^2', kind='grid', grid_key='crop')
    s1  = _make_spec('climate.irradiance', 'daily', [], [out],
                     lambda i: {'climate.irradiance': np.ones(50)})
    s2  = _make_spec('crop.growth', 'daily',
                     [IOField('climate.irradiance', 'W/m^2',
                              kind='grid', grid_key='crop')],
                     [_out('crop.biomass', 'kg/m^2')],
                     lambda i: {'crop.biomass': 0.0})
    data = {
        'meta': {'scenario_id': 't', 'time_base': 'UTC', 'units': {},
                 'grids': {'crop': _StubMesh(50)}},
        'time': {'t0': T0, 't': 0, 'dt_s': 86400},
        'climate': {'state': {}, 'history': {}, 'units': {}},
        'crop': {'state': {}, 'history': {}, 'units': {}},
    }
    reg = _make_registry(s1, s2)
    result = Orchestrator(reg).run(SharedState(data), [s1, s2], duration_s=86400)
    assert result['climate']['state']['irradiance'].shape == (50,)


def test_orchestrator_grid_key_check_skips_external_inputs() -> None:
    """External grid inputs carry no producer and bypass the grid_key check."""
    inp = IOField('climate.irradiance', 'W/m^2', kind='grid',
                  grid_key='other', source='external')
    s   = _make_spec('crop.growth', 'daily', [inp],
                     [_out('crop.biomass', 'kg/m^2')],
                     lambda i: {'crop.biomass': 0.0})
    data = {
        'meta': {'scenario_id': 't', 'time_base': 'UTC', 'units': {},
                 'grids': {'other': _StubMesh(50)}},
        'time': {'t0': T0, 't': 0, 'dt_s': 86400},
        'climate': {'state': {'irradiance': np.ones(50)}, 'history': {}, 'units': {}},
        'crop': {'state': {}, 'history': {}, 'units': {}},
    }
    reg = _make_registry(s)
    result = Orchestrator(reg).run(
        SharedState(data), [s], duration_s=86400,
        external_inputs={'climate.irradiance'},
    )
    assert 'crop' in result


def test_optional_aggregated_input_without_producer_uses_default() -> None:
    """An optional input that also declares aggregation falls back to its default
    when no producer exists (e.g. an optional hourly irrigation, summed to daily,
    in a scenario that has no irrigation process)."""
    received = {}
    irr = IOField('management.irrigation_mm', 'mm', aggregation='sum',
                  optional=True, default=0.0)

    def run(inputs):
        received['value'] = inputs['management.irrigation_mm']
        return {'soil.water_mm': inputs['management.irrigation_mm']}

    spec = _make_spec('soil.bucket', 'daily', [irr],
                      [_out('soil.water_mm', 'mm')], run)
    reg  = _make_registry(spec)
    data = Orchestrator(reg).run(_build_ss('soil', 'management'), [spec],
                                 duration_s=DT_S * 24)
    assert received['value'] == 0.0
    assert data['soil']['state']['water_mm'] == 0.0
