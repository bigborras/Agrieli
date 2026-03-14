from __future__ import annotations

import warnings

import pytest

from pase.processes.spec import IOField, ProcessSpec
from pase.orchestration.scheduler import WorkflowScheduler, frequency_to_seconds

# Test intent map (short descriptions):
# - test_frequency_to_seconds_quarter_hourly: checks quarter-hourly period conversion.
# - test_frequency_to_seconds_hourly: checks hourly period conversion.
# - test_frequency_to_seconds_daily: checks daily period conversion.
# - test_frequency_to_seconds_weekly: checks weekly period conversion.
# - test_frequency_to_seconds_monthly: checks monthly period conversion.
# - test_frequency_to_seconds_unknown_raises: checks unknown frequency rejection.
# - test_scheduler_rejects_non_positive_base_dt_s: checks base timestep validation.
# - test_scheduler_rejects_base_dt_s_not_dividing_period: checks divisibility constraint by process period.
# - test_build_plan_all_processes_fire_at_first_tick: checks all eligible processes fire at initial tick.
# - test_build_plan_daily_process_fires_once_per_day: checks daily firing count over one day.
# - test_build_plan_hourly_process_fires_24_times_per_day: checks hourly firing count over one day.
# - test_build_plan_ticks_are_in_order: checks plan ticks are sorted chronologically.
# - test_build_plan_empty_interval_raises: checks rejection of zero-length interval.
# - test_build_plan_t_stop_less_than_t_start_raises: checks rejection when stop <= start.
# - test_explicit_order_changes_intra_tick_order: checks explicit order overrides default intra-tick order.
# - test_missing_explicit_order_emits_warning: checks warning for processes omitted from explicit order.
# - test_no_explicit_order_no_warning: checks no warning is emitted when explicit order is absent.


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

def test_frequency_to_seconds_quarter_hourly() -> None:
    assert frequency_to_seconds('quarter_hourly') == 900


def test_frequency_to_seconds_hourly() -> None:
    assert frequency_to_seconds('hourly') == 3600


def test_frequency_to_seconds_daily() -> None:
    assert frequency_to_seconds('daily') == 86400


def test_frequency_to_seconds_weekly() -> None:
    assert frequency_to_seconds('weekly') == 604800


def test_frequency_to_seconds_monthly() -> None:
    assert frequency_to_seconds('monthly') == 2592000


def test_frequency_to_seconds_unknown_raises() -> None:
    with pytest.raises(ValueError, match='Unknown frequency'):
        frequency_to_seconds('yearly')


# ---------------------------------------------------------------------------
# WorkflowScheduler — construction
# ---------------------------------------------------------------------------

def test_scheduler_rejects_non_positive_base_dt_s() -> None:
    with pytest.raises(ValueError, match='base_dt_s'):
        WorkflowScheduler([], base_dt_s=0)


def test_scheduler_rejects_base_dt_s_not_dividing_period() -> None:
    spec = _make_spec('crop.growth', 'daily')  # period = 86400 s
    with pytest.raises(ValueError, match='multiple'):
        WorkflowScheduler([spec], base_dt_s=7000)  # 86400 % 7000 != 0


# ---------------------------------------------------------------------------
# WorkflowScheduler — build_plan
# ---------------------------------------------------------------------------

def test_build_plan_all_processes_fire_at_first_tick() -> None:
    s1 = _make_spec('climate.forcing', 'hourly')
    s2 = _make_spec('crop.growth', 'daily')
    sched = WorkflowScheduler([s1, s2], base_dt_s=3600)
    plan = sched.build_plan(0, 3600)
    pids_at_0 = [pid for t, pid in plan if t == 0]
    assert 'climate.forcing' in pids_at_0
    assert 'crop.growth' in pids_at_0


def test_build_plan_daily_process_fires_once_per_day() -> None:
    spec = _make_spec('crop.growth', 'daily')
    sched = WorkflowScheduler([spec], base_dt_s=3600)
    plan = sched.build_plan(0, 86400)
    assert len(plan) == 1
    assert plan[0] == (0, 'crop.growth')


def test_build_plan_hourly_process_fires_24_times_per_day() -> None:
    spec = _make_spec('climate.forcing', 'hourly')
    sched = WorkflowScheduler([spec], base_dt_s=3600)
    plan = sched.build_plan(0, 86400)
    assert len(plan) == 24
    assert all(pid == 'climate.forcing' for _, pid in plan)


def test_build_plan_ticks_are_in_order() -> None:
    spec = _make_spec('climate.forcing', 'hourly')
    sched = WorkflowScheduler([spec], base_dt_s=3600)
    plan = sched.build_plan(0, 4 * 3600)
    times = [t for t, _ in plan]
    assert times == sorted(times)


def test_build_plan_empty_interval_raises() -> None:
    spec = _make_spec('crop.growth', 'daily')
    sched = WorkflowScheduler([spec], base_dt_s=86400)
    with pytest.raises(ValueError):
        sched.build_plan(0, 0)


def test_build_plan_t_stop_less_than_t_start_raises() -> None:
    spec = _make_spec('crop.growth', 'daily')
    sched = WorkflowScheduler([spec], base_dt_s=86400)
    with pytest.raises(ValueError):
        sched.build_plan(86400, 0)


# ---------------------------------------------------------------------------
# WorkflowScheduler — explicit_order
# ---------------------------------------------------------------------------

def test_explicit_order_changes_intra_tick_order() -> None:
    s1 = _make_spec('crop.growth', 'daily')
    s2 = _make_spec('soil.water', 'daily')
    # natural order: plant first (alphabetical from topo sort)
    sched = WorkflowScheduler([s1, s2], base_dt_s=86400,
                               explicit_order=['soil.water', 'crop.growth'])
    plan = sched.build_plan(0, 86400)
    pids = [pid for _, pid in plan]
    assert pids.index('soil.water') < pids.index('crop.growth')


def test_missing_explicit_order_emits_warning() -> None:
    s1 = _make_spec('crop.growth', 'daily')
    s2 = _make_spec('soil.water', 'daily')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        WorkflowScheduler([s1, s2], base_dt_s=86400,
                          explicit_order=['soil.water'])  # crop.growth missing
    assert any('crop.growth' in str(warning.message) for warning in w)


def test_no_explicit_order_no_warning() -> None:
    spec = _make_spec('crop.growth', 'daily')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        WorkflowScheduler([spec], base_dt_s=86400)
    assert len(w) == 0
