from __future__ import annotations

import warnings

import pytest

from pase.processes.spec import IOField, ProcessSpec
from pase.orchestration.scheduler import WorkflowScheduler, frequency_to_seconds


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_spec(process_id, frequency):
    cat, var = process_id.split('.')
    out = IOField(f'{cat}.{var}', '-')
    return ProcessSpec(
        process_id=process_id,
        frequency=frequency,
        inputs=[],
        outputs=[out],
        run=lambda i: {out.key: 0.0},
    )


# ---------------------------------------------------------------------------
# frequency_to_seconds
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('freq, expected_s', [
    ('quarter_hourly', 900),
    ('hourly', 3600),
    ('daily', 86400),
    ('weekly', 604800),
    ('monthly', 2592000),
])
def test_frequency_to_seconds(freq, expected_s) -> None:
    """frequency_to_seconds maps each named frequency to its correct second count."""
    assert frequency_to_seconds(freq) == expected_s


def test_frequency_to_seconds_unknown_raises() -> None:
    """An unrecognised frequency name raises ValueError."""
    with pytest.raises(ValueError, match='Unknown frequency'):
        frequency_to_seconds('yearly')


# ---------------------------------------------------------------------------
# WorkflowScheduler — construction
# ---------------------------------------------------------------------------

def test_scheduler_rejects_non_positive_base_dt_s() -> None:
    """A base_dt_s ≤ 0 raises ValueError at construction."""
    with pytest.raises(ValueError, match='base_dt_s'):
        WorkflowScheduler([], base_dt_s=0)


def test_scheduler_rejects_base_dt_s_not_dividing_period() -> None:
    """base_dt_s must evenly divide every process period; non-divisors raise ValueError."""
    spec = _make_spec('crop.growth', 'daily')  # period = 86400 s
    with pytest.raises(ValueError, match='multiple'):
        WorkflowScheduler([spec], base_dt_s=7000)  # 86400 % 7000 != 0


# ---------------------------------------------------------------------------
# WorkflowScheduler — build_plan
# ---------------------------------------------------------------------------

def test_build_plan_all_processes_fire_at_first_tick() -> None:
    """All processes fire at t=0 regardless of frequency."""
    s1 = _make_spec('climate.forcing', 'hourly')
    s2 = _make_spec('crop.growth', 'daily')
    sched = WorkflowScheduler([s1, s2], base_dt_s=3600)
    plan = sched.build_plan(0, 3600)
    pids_at_0 = [pid for t, pid in plan if t == 0]
    assert 'climate.forcing' in pids_at_0
    assert 'crop.growth' in pids_at_0


def test_build_plan_daily_process_fires_once_per_day() -> None:
    """A daily process appears exactly once in a one-day plan."""
    spec = _make_spec('crop.growth', 'daily')
    sched = WorkflowScheduler([spec], base_dt_s=3600)
    plan = sched.build_plan(0, 86400)
    assert len(plan) == 1
    assert plan[0] == (0, 'crop.growth')


def test_build_plan_hourly_process_fires_24_times_per_day() -> None:
    """An hourly process appears exactly 24 times in a one-day plan."""
    spec = _make_spec('climate.forcing', 'hourly')
    sched = WorkflowScheduler([spec], base_dt_s=3600)
    plan = sched.build_plan(0, 86400)
    assert len(plan) == 24
    assert all(pid == 'climate.forcing' for _, pid in plan)


def test_build_plan_multi_days_hourly_and_daily() -> None:
    """Sur deux jours, l'hourly se déclenche 48 fois et le daily 2 fois (t=0 et t=86400)."""
    s_hourly = _make_spec('climate.forcing', 'hourly')
    s_daily  = _make_spec('crop.growth', 'daily')
    sched = WorkflowScheduler([s_hourly, s_daily], base_dt_s=3600)
    plan = sched.build_plan(0, 172800)  # 2 jours

    assert len(plan) == 50
    times_hourly = [t for t, pid in plan if pid == 'climate.forcing']
    assert len(times_hourly) == 48
    times_daily = [t for t, pid in plan if pid == 'crop.growth']
    assert times_daily == [0, 86400]
    times = [t for t, _ in plan]
    assert times == sorted(times)


def test_build_plan_ticks_are_in_order() -> None:
    """build_plan() returns (time, pid) pairs sorted in non-decreasing time order."""
    spec = _make_spec('climate.forcing', 'hourly')
    sched = WorkflowScheduler([spec], base_dt_s=3600)
    plan = sched.build_plan(0, 4 * 3600)
    times = [t for t, _ in plan]
    assert times == sorted(times)


def test_build_plan_empty_interval_raises() -> None:
    """A zero-length interval raises ValueError."""
    spec = _make_spec('crop.growth', 'daily')
    sched = WorkflowScheduler([spec], base_dt_s=86400)
    with pytest.raises(ValueError):
        sched.build_plan(0, 0)


def test_build_plan_t_stop_less_than_t_start_raises() -> None:
    """t_stop < t_start raises ValueError."""
    spec = _make_spec('crop.growth', 'daily')
    sched = WorkflowScheduler([spec], base_dt_s=86400)
    with pytest.raises(ValueError):
        sched.build_plan(86400, 0)


# ---------------------------------------------------------------------------
# WorkflowScheduler — explicit_order
# ---------------------------------------------------------------------------

def test_explicit_order_changes_intra_tick_order() -> None:
    """explicit_order controls the intra-tick execution sequence."""
    s1 = _make_spec('crop.growth', 'daily')
    s2 = _make_spec('soil.water', 'daily')
    # natural order: plant first (alphabetical from topo sort)
    sched = WorkflowScheduler([s1, s2], base_dt_s=86400,
                               explicit_order=['soil.water', 'crop.growth'])
    plan = sched.build_plan(0, 86400)
    pids = [pid for _, pid in plan]
    assert pids.index('soil.water') < pids.index('crop.growth')


def test_missing_explicit_order_emits_warning() -> None:
    """A process absent from explicit_order triggers a UserWarning."""
    s1 = _make_spec('crop.growth', 'daily')
    s2 = _make_spec('soil.water', 'daily')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        WorkflowScheduler([s1, s2], base_dt_s=86400,
                          explicit_order=['soil.water'])  # crop.growth missing
    assert any('crop.growth' in str(warning.message) for warning in w)


def test_no_explicit_order_no_warning() -> None:
    """No explicit_order with a single process emits no warning."""
    spec = _make_spec('crop.growth', 'daily')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        WorkflowScheduler([spec], base_dt_s=86400)
    assert len(w) == 0
