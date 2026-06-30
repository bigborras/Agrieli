from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from pase.ENVIRONMENT.mesh import Mesh
from pase.shared_state import SharedState, build_shared_state, validate_shared_state


def _crop_mesh() -> Mesh:
    return Mesh()


def _soil_mesh() -> Mesh:
    return Mesh()


def test_build_shared_state_minimal() -> None:
    """build_shared_state with only scenario_id and t0 creates meta and time sections."""
    shared_state = build_shared_state(
        scenario_id="demo",
        t0=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    assert sorted(shared_state.keys()) == ["meta", "time"]
    assert shared_state["meta"]["time_base"] == "UTC"


def test_build_shared_state_plant_and_soil_with_distinct_grids() -> None:
    """build_shared_state with crop and soil categories passes validate_shared_state."""
    shared_state = build_shared_state(
        scenario_id="demo",
        t0=datetime(2026, 1, 1, tzinfo=timezone.utc),
        categories=["crop", "soil"],
        grids={"crop": _crop_mesh(), "soil": _soil_mesh()},
        category_templates={
            "crop": {"state": {}},
            "soil": {"state": {"water_mm": np.array([120.0, 95.0])}},
        },
    )

    validate_shared_state(shared_state, validate_units=False)


def test_build_shared_state_reports_build_context_on_invalid_inputs() -> None:
    """build_shared_state wraps downstream ValueError with a build-context message."""
    # animal requires state.animals (a dict); omitting it makes the payload
    # invalid, and build_shared_state must wrap the error with build context.
    with pytest.raises(ValueError, match="build_shared_state received invalid inputs"):
        build_shared_state(
            scenario_id="demo",
            t0=datetime(2026, 1, 1, tzinfo=timezone.utc),
            categories=["animal"],
        )


def test_validate_shared_state_rejects_missing_soil_grid() -> None:
    """A category present in categories but absent from grids raises ValueError."""
    with pytest.raises(ValueError, match="meta.grids.soil"):
        build_shared_state(
            scenario_id="demo",
            t0=datetime(2026, 1, 1, tzinfo=timezone.utc),
            categories=["crop", "soil"],
            grids={"crop": _crop_mesh()},
            category_templates={
                "crop": {"state": {}}
            },
        )


def test_validate_shared_state_rejects_non_mesh_grid_object() -> None:
    """A grid value that is not a Mesh instance raises ValueError."""
    with pytest.raises(ValueError, match="Mesh"):
        build_shared_state(
            scenario_id="demo",
            t0=datetime(2026, 1, 1, tzinfo=timezone.utc),
            categories=["crop"],
            grids={"crop": {"id": "not-a-mesh"}},
            category_templates={
                "crop": {"state": {}}
            },
        )


def test_validate_shared_state_rejects_non_utc_t0() -> None:
    """A t0 with a non-UTC timezone raises ValueError."""
    shared_state = {
        "meta": {
            "scenario_id": "demo",
            "time_base": "UTC",
            "units": {},
            "grids": {},
        },
        "time": {
            "t0": datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=1))),
            "t": 0,
            "dt_s": 3600,
        },
    }

    with pytest.raises(ValueError, match="must be in UTC"):
        validate_shared_state(shared_state, validate_units=False)


def test_validate_shared_state_accepts_vector_and_scalar_values() -> None:
    """validate_shared_state accepts both numpy arrays and scalar state values."""
    shared_state = {
        "meta": {
            "scenario_id": "demo",
            "time_base": "UTC",
            "units": {},
            "grids": {
                "crop": _crop_mesh(),
            },
        },
        "time": {
            "t0": datetime(2026, 1, 1, tzinfo=timezone.utc),
            "t": 0,
            "dt_s": 3600,
        },
        "crop": {
            "state": {
                "lai": np.array([0.2, 0.5, 0.9]),
                "stress": 0.1,
            },
            "history": {},
            "units": {"lai": "-", "stress": "-"},
        },
    }

    validate_shared_state(shared_state, validate_units=False)


def test_validate_shared_state_accepts_mesh_instances_in_grids() -> None:
    """validate_shared_state passes when grids contains Mesh instances."""
    shared_state = build_shared_state(
        scenario_id="demo",
        t0=datetime(2026, 1, 1, tzinfo=timezone.utc),
        categories=["crop", "soil"],
        grids={"crop": _crop_mesh(), "soil": _soil_mesh()},
        category_templates={
            "crop": {"state": {}},
        },
    )

    validate_shared_state(shared_state, validate_units=False)


def test_validate_shared_state_accepts_free_grid_keys() -> None:
    """Any grid key (not only 'crop'/'soil') is accepted by the validator."""
    # Any grid key is accepted (not just 'crop'/'soil') — allows 'pv', 'structure', etc.
    shared_state = {
        "meta": {
            "scenario_id": "demo",
            "time_base": "UTC",
            "units": {},
            "grids": {
                "weather": _crop_mesh(),
            },
        },
        "time": {
            "t0": datetime(2026, 1, 1, tzinfo=timezone.utc),
            "t": 0,
            "dt_s": 3600,
        },
    }

    validate_shared_state(shared_state, validate_units=False)  # must not raise


def test_validate_shared_state_requires_animals_mapping() -> None:
    """The 'animal' category requires animal.state.animals to be a mapping."""
    shared_state = {
        "meta": {
            "scenario_id": "demo",
            "time_base": "UTC",
            "units": {},
            "grids": {},
        },
        "time": {
            "t0": datetime(2026, 1, 1, tzinfo=timezone.utc),
            "t": 0,
            "dt_s": 3600,
        },
        "animal": {
            "state": {},
            "history": {},
            "units": {},
        },
    }

    with pytest.raises(ValueError, match="animal.state.animals"):
        validate_shared_state(shared_state, validate_units=False)


def test_validate_shared_state_units_check_is_optional() -> None:
    """validate_units=False skips unit syntax checks; True enforces them."""
    shared_state = {
        "meta": {
            "scenario_id": "demo",
            "time_base": "UTC",
            "units": {},
            "grids": {
                "crop": _crop_mesh(),
            },
        },
        "time": {
            "t0": datetime(2026, 1, 1, tzinfo=timezone.utc),
            "t": 0,
            "dt_s": 3600,
        },
        "crop": {
            "state": {
            },
            "history": {},
            "units": {"lai": "kg_bad_unit"},
        },
    }

    validate_shared_state(shared_state, validate_units=False)
    with pytest.raises(ValueError, match="invalid unit"):
        validate_shared_state(shared_state, validate_units=True)


def test_build_shared_state_skips_unit_syntax_check() -> None:
    """build_shared_state does not validate unit strings; validate_shared_state does."""
    shared_state = build_shared_state(
        scenario_id="demo",
        t0=datetime(2026, 1, 1, tzinfo=timezone.utc),
        categories=["crop"],
        grids={"crop": _crop_mesh()},
        category_templates={
            "crop": {
                "state": {},
                "units": {"lai": "kg_bad_unit"},
            }
        },
    )

    with pytest.raises(ValueError, match="invalid unit"):
        validate_shared_state(shared_state, validate_units=True)


def test_validate_shared_state_accepts_pint_expression_units() -> None:
    """Valid Pint unit strings such as 'kg/m^2' and 'm/s' pass validation."""
    shared_state = {
        "meta": {
            "scenario_id": "demo",
            "time_base": "UTC",
            "units": {},
            "grids": {
                "crop": _crop_mesh(),
            },
        },
        "time": {
            "t0": datetime(2026, 1, 1, tzinfo=timezone.utc),
            "t": 0,
            "dt_s": 3600,
        },
        "crop": {
            "state": {
            },
            "history": {},
            "units": {
                "biomass": "kg/m^2",
                "wind_speed": "m/s",   # Pint notation: 'm s-1' is not accepted
            },
        },
    }

    validate_shared_state(shared_state, validate_units=True)


def test_sharedstate_init_validates_when_requested() -> None:
    """SharedState(validate=True) triggers structural validation at construction."""
    # SharedState(validate=False) by default; pass validate=True to trigger validation
    with pytest.raises(ValueError, match="shared_state.meta"):
        SharedState({}, validate=True)


def test_sharedstate_get_state_rejects_unknown_category() -> None:
    """get_state() with an unknown category raises ValueError."""
    shared_state = build_shared_state(
        scenario_id="demo",
        t0=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    state = SharedState(shared_state)
    with pytest.raises(ValueError, match="must be one of"):
        state.get_state("typo", "x")


def test_sharedstate_set_time_s_enforces_non_negative_int() -> None:
    """set_time_s() rejects negative values and non-integer types."""
    shared_state = build_shared_state(
        scenario_id="demo",
        t0=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    state = SharedState(shared_state)
    with pytest.raises(ValueError, match="non-negative integer"):
        state.set_time_s(-1)
    with pytest.raises(ValueError, match="non-negative integer"):
        state.set_time_s(1.5)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Category registry
# ---------------------------------------------------------------------------

def _register_temp_category(name):
    """Register a category and return a callable that removes it again."""
    from pase.shared_state import register_category, _CATEGORY_NAMES
    register_category(name)
    return lambda: _CATEGORY_NAMES.remove(name) if name in _CATEGORY_NAMES else None


def test_register_category_makes_it_usable() -> None:
    """A registered category can be declared and written through SharedState."""
    from pase.shared_state import is_valid_category, category_names

    cleanup = _register_temp_category("equipment")
    try:
        assert is_valid_category("equipment")
        assert "equipment" in category_names()
        shared_state = build_shared_state(
            scenario_id="demo",
            t0=datetime(2026, 1, 1, tzinfo=timezone.utc),
            categories=["equipment"],
        )
        state = SharedState(shared_state)
        state.set_state("equipment", "power_kw", 12.0)
        assert state.get_state("equipment", "power_kw") == 12.0
    finally:
        cleanup()
    assert "equipment" not in category_names()


def test_register_category_rejects_duplicate_and_empty() -> None:
    """Re-registering a name or passing an empty name raises ValueError."""
    from pase.shared_state import register_category

    with pytest.raises(ValueError, match="already registered"):
        register_category("crop")
    with pytest.raises(ValueError, match="non-empty string"):
        register_category("")


# ---------------------------------------------------------------------------
# effective_unit (single authority for the aggregation dimensional transform)
# ---------------------------------------------------------------------------

def test_effective_unit_integral_appends_second() -> None:
    """'integral' turns a per-time rate into rate * second (W/m^2 -> J/m^2)."""
    from pase.shared_state import effective_unit, unit_conversion_factor

    eff = effective_unit("W/m^2", "integral")
    assert eff == "(W/m^2) * second"
    # the resulting unit is dimensionally an energy flux density (J/m^2)
    assert unit_conversion_factor(eff, "J/m^2") == 1.0


def test_effective_unit_other_aggregations_preserve_unit() -> None:
    """Any aggregation other than 'integral' leaves the producer unit unchanged."""
    from pase.shared_state import effective_unit

    for agg in (None, "last", "mean", "sum", "max", "min"):
        assert effective_unit("kg/m^2", agg) == "kg/m^2"


# ---------------------------------------------------------------------------
# Calendar fields derived from the simulation clock
# time.datetime / time.month / time.day_of_year are computed once per tick from
# t0 + t and exposed to processes via IOField(source='time').
# ---------------------------------------------------------------------------

_CAL_T0 = datetime(2026, 3, 1, tzinfo=timezone.utc)  # 2026 not leap; Mar 1 = doy 60


def test_derive_calendar_fields_values() -> None:
    """derive_calendar_fields maps t0 + t_s to month / day_of_year / datetime."""
    from pase.shared_state import derive_calendar_fields

    fields = derive_calendar_fields(_CAL_T0, 0)
    assert (fields["month"], fields["day_of_year"], fields["datetime"]) == (3, 60, _CAL_T0)
    later = derive_calendar_fields(_CAL_T0, 86400 * 40)  # +40 days -> 10 April
    assert (later["month"], later["day_of_year"]) == (4, 100)


def test_derive_calendar_fields_invalid_t0_returns_empty() -> None:
    """A non-datetime t0 yields no calendar fields (payload invalid upstream)."""
    from pase.shared_state import derive_calendar_fields

    assert derive_calendar_fields(None, 0) == {}


def test_build_shared_state_populates_calendar() -> None:
    """build_shared_state seeds the calendar fields for the initial instant."""
    data = build_shared_state("cal", _CAL_T0, dt_s=86400, categories=["climate"])
    assert (data["time"]["month"], data["time"]["day_of_year"], data["time"]["datetime"]) == (3, 60, _CAL_T0)


def test_set_time_s_refreshes_calendar() -> None:
    """set_time_s recomputes the calendar fields for the new instant."""
    data = build_shared_state("cal", _CAL_T0, dt_s=86400, categories=["climate"])
    SharedState(data).set_time_s(86400 * 40)
    assert (data["time"]["month"], data["time"]["day_of_year"]) == (4, 100)


def test_process_reads_calendar_during_run() -> None:
    """A process reading source='time' calendar keys sees the current instant."""
    from pase.processes.spec import IOField, ProcessSpec
    from pase.processes.registry import ProcessRegistry
    from pase.orchestration.orchestrator import Orchestrator

    spec = ProcessSpec(
        process_id="climate.cal",
        frequency="daily",
        inputs=[IOField("time.day_of_year", "-", source="time")],
        outputs=[IOField("climate.doy", "-")],
        run=lambda i: {"climate.doy": float(i["time.day_of_year"])},
    )
    reg = ProcessRegistry()
    reg.register(spec)
    data = build_shared_state("cal", _CAL_T0, dt_s=86400, categories=["climate"])
    out = Orchestrator(reg).run(SharedState(data), [spec], duration_s=86400 * 3)
    # Mar 1, 2, 3 -> day-of-year 60, 61, 62
    assert out["climate"]["history"]["doy"] == [60.0, 61.0, 62.0]
