from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from pase.ENVIRONMENT.mesh import Mesh
from pase.sharestate import SharedState, build_shared_state, validate_shared_state

# Test intent map (short descriptions):
# - test_build_shared_state_minimal: checks minimal payload construction.
# - test_build_shared_state_plant_and_soil_with_distinct_grids: checks valid crop+soil build with distinct meshes.
# - test_build_shared_state_reports_build_context_on_invalid_inputs: checks build wrapper context on validation errors.
# - test_validate_shared_state_rejects_missing_soil_grid: checks required soil grid validation.
# - test_validate_shared_state_rejects_non_mesh_grid_object: checks grid object type validation.
# - test_validate_shared_state_rejects_non_utc_t0: checks UTC requirement for t0.
# - test_validate_shared_state_accepts_vector_and_scalar_values: checks mixed scalar/vector state acceptance.
# - test_validate_shared_state_accepts_mesh_instances_in_grids: checks mesh instance acceptance.
# - test_validate_shared_state_accepts_free_grid_keys: checks free-form grid keys acceptance.
# - test_validate_shared_state_requires_animals_mapping: checks required animal state mapping.
# - test_validate_shared_state_units_check_is_optional: checks optional unit syntax validation behavior.
# - test_build_shared_state_skips_unit_syntax_check: checks build does not enforce unit syntax by default.
# - test_validate_shared_state_accepts_pint_expression_units: checks valid Pint unit expressions.
# - test_sharedstate_init_validates_when_requested: checks optional constructor-time validation.
# - test_sharedstate_get_state_rejects_unknown_category: checks category guard in getter.
# - test_sharedstate_set_time_s_enforces_non_negative_int: checks time setter type/range guard.


def _crop_mesh() -> Mesh:
    return Mesh()


def _soil_mesh() -> Mesh:
    return Mesh()


def test_build_shared_state_minimal() -> None:
    shared_state = build_shared_state(
        scenario_id="demo",
        t0=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    assert sorted(shared_state.keys()) == ["meta", "time"]
    assert shared_state["meta"]["time_base"] == "UTC"


def test_build_shared_state_plant_and_soil_with_distinct_grids() -> None:
    shared_state = build_shared_state(
        scenario_id="demo",
        t0=datetime(2026, 1, 1, tzinfo=timezone.utc),
        categories=["crop", "soil"],
        grids={"crop": _crop_mesh(), "soil": _soil_mesh()},
        category_templates={
            "crop": {"state": {"start": datetime(2026, 3, 15, tzinfo=timezone.utc)}},
            "soil": {"state": {"water_mm": np.array([120.0, 95.0])}},
        },
    )

    validate_shared_state(shared_state, validate_units=False)


def test_build_shared_state_reports_build_context_on_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="build_shared_state received invalid inputs"):
        build_shared_state(
            scenario_id="demo",
            t0=datetime(2026, 1, 1, tzinfo=timezone.utc),
            categories=["crop"],
            grids={"crop": _crop_mesh()},
        )


def test_validate_shared_state_rejects_missing_soil_grid() -> None:
    with pytest.raises(ValueError, match="meta.grids.soil"):
        build_shared_state(
            scenario_id="demo",
            t0=datetime(2026, 1, 1, tzinfo=timezone.utc),
            categories=["crop", "soil"],
            grids={"crop": _crop_mesh()},
            category_templates={
                "crop": {"state": {"start": datetime(2026, 3, 15, tzinfo=timezone.utc)}}
            },
        )


def test_validate_shared_state_rejects_non_mesh_grid_object() -> None:
    with pytest.raises(ValueError, match="Mesh"):
        build_shared_state(
            scenario_id="demo",
            t0=datetime(2026, 1, 1, tzinfo=timezone.utc),
            categories=["crop"],
            grids={"crop": {"id": "not-a-mesh"}},
            category_templates={
                "crop": {"state": {"start": datetime(2026, 3, 15, tzinfo=timezone.utc)}}
            },
        )


def test_validate_shared_state_rejects_non_utc_t0() -> None:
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
            "static": {"crop_name": "wheat"},
            "state": {
                "start": datetime(2026, 3, 15, tzinfo=timezone.utc),
                "lai": np.array([0.2, 0.5, 0.9]),
                "stress": 0.1,
            },
            "history": {},
            "units": {"lai": "-", "stress": "-"},
        },
    }

    validate_shared_state(shared_state, validate_units=False)


def test_validate_shared_state_accepts_mesh_instances_in_grids() -> None:
    shared_state = build_shared_state(
        scenario_id="demo",
        t0=datetime(2026, 1, 1, tzinfo=timezone.utc),
        categories=["crop", "soil"],
        grids={"crop": _crop_mesh(), "soil": _soil_mesh()},
        category_templates={
            "crop": {"state": {"start": datetime(2026, 3, 15, tzinfo=timezone.utc)}},
        },
    )

    validate_shared_state(shared_state, validate_units=False)


def test_validate_shared_state_accepts_free_grid_keys() -> None:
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
            "static": {},
            "state": {},
            "history": {},
            "units": {},
        },
    }

    with pytest.raises(ValueError, match="animal.state.animals"):
        validate_shared_state(shared_state, validate_units=False)


def test_validate_shared_state_units_check_is_optional() -> None:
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
            "static": {},
            "state": {
                "start": datetime(2026, 3, 15, tzinfo=timezone.utc),
            },
            "history": {},
            "units": {"lai": "kg_bad_unit"},
        },
    }

    validate_shared_state(shared_state, validate_units=False)
    with pytest.raises(ValueError, match="invalid unit"):
        validate_shared_state(shared_state, validate_units=True)


def test_build_shared_state_skips_unit_syntax_check() -> None:
    shared_state = build_shared_state(
        scenario_id="demo",
        t0=datetime(2026, 1, 1, tzinfo=timezone.utc),
        categories=["crop"],
        grids={"crop": _crop_mesh()},
        category_templates={
            "crop": {
                "state": {"start": datetime(2026, 3, 15, tzinfo=timezone.utc)},
                "units": {"lai": "kg_bad_unit"},
            }
        },
    )

    with pytest.raises(ValueError, match="invalid unit"):
        validate_shared_state(shared_state, validate_units=True)


def test_validate_shared_state_accepts_pint_expression_units() -> None:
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
            "static": {},
            "state": {
                "start": datetime(2026, 3, 15, tzinfo=timezone.utc),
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
    # SharedState(validate=False) by default; pass validate=True to trigger validation
    with pytest.raises(ValueError, match="shared_state.meta"):
        SharedState({}, validate=True)


def test_sharedstate_get_state_rejects_unknown_category() -> None:
    shared_state = build_shared_state(
        scenario_id="demo",
        t0=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    state = SharedState(shared_state)
    with pytest.raises(ValueError, match="must be one of"):
        state.get_state("typo", "x")


def test_sharedstate_set_time_s_enforces_non_negative_int() -> None:
    shared_state = build_shared_state(
        scenario_id="demo",
        t0=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    state = SharedState(shared_state)
    with pytest.raises(ValueError, match="non-negative integer"):
        state.set_time_s(-1)
    with pytest.raises(ValueError, match="non-negative integer"):
        state.set_time_s(1.5)  # type: ignore[arg-type]
