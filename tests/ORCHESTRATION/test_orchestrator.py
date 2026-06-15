from __future__ import annotations

from datetime import datetime, timezone

import pytest

from pase.processes.spec import IOField, ProcessSpec
from pase.processes.registry import ProcessRegistry
from pase.sharestate import SharedState
from pase.orchestration.orchestrator import Orchestrator

# Test intent map (short descriptions):
# - test_orchestrator_writes_to_state: verifies outputs are written to current state.
# - test_orchestrator_appends_to_history: verifies outputs are appended to history.
# - test_orchestrator_history_accumulates_across_ticks: verifies history order over multiple ticks.
# - test_orchestrator_advances_time_to_t_stop: verifies simulation time advances to stop time.
# - test_orchestrator_raises_on_missing_output_key: verifies missing declared output keys are rejected.
# - test_orchestrator_raises_on_extra_output_key: verifies undeclared extra output keys are rejected.
# - test_orchestrator_passes_input_from_previous_output: verifies producer output is routed to consumer input.
# - test_orchestrator_aggregates_history_for_coarser_consumer: verifies aggregation for finer->coarser dependencies.
# - test_orchestrator_consumer_finer_reads_last_state: verifies finer consumer reads latest slower producer state.
# - test_orchestrator_self_reference_uses_previous_output: verifies self-referential accumulation across ticks.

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
        data[cat] = {'static': {}, 'state': {}, 'history': {}, 'units': {}}
    return SharedState(data)


def _make_spec(process_id, frequency, inputs, outputs, run):
    return ProcessSpec(process_id=process_id, frequency=frequency,
                       inputs=inputs, outputs=outputs, run=run)


def _out(key, unit='-'):
    return IOField(key, unit)


def _inp(key, unit='-', aggregation=None, source='sharestate'):
    return IOField(key, unit, aggregation=aggregation, source=source)


def _make_registry(*specs):
    reg = ProcessRegistry()
    reg.register_many(list(specs))
    return reg


# ---------------------------------------------------------------------------
# Basic execution
# ---------------------------------------------------------------------------

def test_orchestrator_writes_to_state() -> None:
    outs = [_out('climate.temp', 'degC')]
    spec = _make_spec('climate.forcing', 'hourly', [], outs,
                      lambda i: {'climate.temp': 20.0})
    reg  = _make_registry(spec)
    data = Orchestrator(reg).run(_build_ss('climate'), [spec], duration_s=DT_S)
    assert data['climate']['state']['temp'] == 20.0


def test_orchestrator_appends_to_history() -> None:
    outs = [_out('climate.temp', 'degC')]
    spec = _make_spec('climate.forcing', 'hourly', [], outs,
                      lambda i: {'climate.temp': 20.0})
    reg  = _make_registry(spec)
    data = Orchestrator(reg).run(_build_ss('climate'), [spec], duration_s=DT_S)
    assert data['climate']['history']['temp'] == [20.0]


def test_orchestrator_history_accumulates_across_ticks() -> None:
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
    outs = [_out('climate.temp', 'degC'), _out('climate.radiation', 'W/m^2')]
    spec = _make_spec('climate.forcing', 'hourly', [], outs,
                      lambda i: {'climate.temp': 20.0})  # radiation missing
    reg = _make_registry(spec)
    with pytest.raises(ValueError, match='missing keys'):
        Orchestrator(reg).run(_build_ss('climate'), [spec], duration_s=DT_S)


def test_orchestrator_raises_on_extra_output_key() -> None:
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
