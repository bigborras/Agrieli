from __future__ import annotations

import pytest

from pase.processes.spec import ProcessSpec
from pase.processes.registry import ProcessRegistry
from pase.processes.toy import (
    ClimateForcingModel,
    ManagementEventsModel,
    RotationManagementModel,
    GrazingManagementModel,
    SoilWaterBalanceModel,
    SoilNitrogenModel,
    CropStressModel,
    CropGrowthModel,
    AnimalHerdModel,
    build_toy_models,
    build_toy_specs,
)


# ---------------------------------------------------------------------------
# build_toy_specs / build_toy_models
# ---------------------------------------------------------------------------

def test_build_toy_specs_returns_nine_valid_specs() -> None:
    """build_toy_specs returns exactly 9 ProcessSpec instances."""
    specs = build_toy_specs()
    assert len(specs) == 9
    assert all(isinstance(s, ProcessSpec) for s in specs)


def test_build_toy_specs_covers_all_categories() -> None:
    """The 9 toy specs span all five canonical categories."""
    specs = build_toy_specs()
    prefixes = {s.id.split('.')[0] for s in specs}
    assert prefixes >= {'climate', 'management', 'soil', 'crop', 'animal'}


def test_build_toy_models_length() -> None:
    """build_toy_models returns exactly 9 model instances."""
    assert len(build_toy_models()) == 9


def test_crop_only_workflow_validates_without_animal() -> None:
    """A crop workflow without AnimalHerdModel validates: CropGrowthModel's
    animal-consumption input is optional (defaults to 0.0)."""
    specs = [s for s in build_toy_specs() if s.id != 'animal.herd']
    reg = ProcessRegistry()
    reg.register_many(specs)
    # Must not raise: the missing animal producer is tolerated (optional input).
    reg.validate_workflow(specs, required_outputs=['crop.biomass_kg_m2'],
                          external_inputs=set())


def test_process_parameters_override_constructor() -> None:
    """Custom params passed to build_toy_models propagate to the model's run output."""
    models = build_toy_models({'climate.forcing': {'temperature_c': 28.0}})
    climate = next(m for m in models if m.process_id == 'climate.forcing')
    result = climate.run({})
    assert result['climate.temperature_c'] == 28.0


def test_build_toy_specs_with_custom_params_produces_valid_specs() -> None:
    """build_toy_specs with custom params still returns valid ProcessSpec instances."""
    specs = build_toy_specs({
        'soil.water_balance':  {'capacity_mm': 200.0},
        'animal.herd':         {'grazing_rate': 0.002},
    })
    assert all(isinstance(s, ProcessSpec) for s in specs)


# ---------------------------------------------------------------------------
# ClimateForcingModel
# ---------------------------------------------------------------------------

def test_climate_forcing_returns_declared_outputs() -> None:
    """run() returns exactly the three keys declared in the spec."""
    m = ClimateForcingModel()
    result = m.run({})
    assert set(result.keys()) == {
        'climate.temperature_c', 'climate.radiation_w_m2', 'climate.precip_mm'
    }


def test_climate_forcing_uses_parameters() -> None:
    """Constructor params set the constant values returned by run()."""
    m = ClimateForcingModel(temperature_c=22.0, radiation_w_m2=500.0, precip_mm_per_day=96.0)
    result = m.run({})
    assert result['climate.temperature_c'] == 22.0
    assert result['climate.radiation_w_m2'] == 500.0
    # 96 mm/day spread over 96 quarter-hourly steps → 1.0 mm/step
    assert result['climate.precip_mm'] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# ManagementEventsModel
# ---------------------------------------------------------------------------

def test_management_events_returns_declared_outputs() -> None:
    """run() returns exactly the two keys declared in the spec."""
    m = ManagementEventsModel()
    result = m.run({})
    assert set(result.keys()) == {
        'management.irrigation_mm', 'management.fertilizer_kg_ha'
    }


def test_management_events_uses_parameters() -> None:
    """Constructor params set the constant values returned by run()."""
    m = ManagementEventsModel(irrigation_mm=8.0, fertilizer_kg_ha=5.0)
    result = m.run({})
    assert result['management.irrigation_mm'] == 8.0
    assert result['management.fertilizer_kg_ha'] == 5.0


# ---------------------------------------------------------------------------
# RotationManagementModel
# ---------------------------------------------------------------------------

_SCHEDULE = [
    {'start_s': 0,      'rue': 1.5, 'specific_lai': 0.02,
     'optimal_water_mm': 80.0, 'optimal_n_kg_ha': 20.0},
    {'start_s': 259200, 'rue': 1.2, 'specific_lai': 0.018,
     'optimal_water_mm': 60.0, 'optimal_n_kg_ha': 15.0},
]


def test_rotation_returns_declared_outputs() -> None:
    """run() returns exactly the six keys declared in the spec."""
    m = RotationManagementModel()
    result = m.run({'time.t': 0})
    assert set(result.keys()) == {
        'crop.rue', 'crop.specific_lai',
        'crop.optimal_water_mm', 'crop.optimal_n_kg_ha',
        'crop.changed', 'crop.initial_biomass_kg_m2',
    }


def test_rotation_returns_first_crop_at_t0() -> None:
    """At t=0 the first schedule entry is active and crop.changed is 1."""
    m = RotationManagementModel(_SCHEDULE)
    result = m.run({'time.t': 0})
    assert result['crop.rue'] == 1.5
    assert result['crop.changed'] == 1   # always 1 at t=0


def test_rotation_returns_second_crop_after_start_s() -> None:
    """At the second entry's start_s the rotation fires and crop.changed is 1."""
    m = RotationManagementModel(_SCHEDULE)
    result = m.run({'time.t': 259200})          # exactly at rotation day
    assert result['crop.rue'] == 1.2
    assert result['crop.changed'] == 1    # new crop this tick


def test_rotation_no_change_mid_crop() -> None:
    """Between two transitions crop.changed is 0 and the current entry's params hold."""
    m = RotationManagementModel(_SCHEDULE)
    result = m.run({'time.t': 86400})           # day 1 — still first crop
    assert result['crop.rue'] == 1.5
    assert result['crop.changed'] == 0


def test_rotation_single_crop_never_changes() -> None:
    """With a single crop entry, crop.changed is 1 only at t=0 and 0 thereafter."""
    m = RotationManagementModel()              # default: single crop
    assert m.run({'time.t': 0})['crop.changed'] == 1
    assert m.run({'time.t': 86400})['crop.changed'] == 0
    assert m.run({'time.t': 604800})['crop.changed'] == 0


def test_rotation_emits_per_crop_initial_biomass() -> None:
    """Each crop carries its own initial biomass (single source for the growth reset)."""
    schedule = [
        {'start_s': 0,      'rue': 1.5, 'specific_lai': 0.02,
         'optimal_water_mm': 80.0, 'optimal_n_kg_ha': 20.0,
         'initial_biomass_kg_m2': 0.1},
        {'start_s': 259200, 'rue': 1.2, 'specific_lai': 0.018,
         'optimal_water_mm': 60.0, 'optimal_n_kg_ha': 15.0,
         'initial_biomass_kg_m2': 0.5},
    ]
    m = RotationManagementModel(schedule)
    assert m.run({'time.t': 0})['crop.initial_biomass_kg_m2'] == 0.1
    assert m.run({'time.t': 259200})['crop.initial_biomass_kg_m2'] == 0.5


def test_rotation_initial_biomass_defaults_to_zero_when_omitted() -> None:
    """crop.initial_biomass_kg_m2 defaults to 0.0 when the schedule entry omits it."""
    m = RotationManagementModel([
        {'start_s': 0, 'rue': 1.5, 'specific_lai': 0.02,
         'optimal_water_mm': 80.0, 'optimal_n_kg_ha': 20.0},
    ])
    assert m.run({'time.t': 0})['crop.initial_biomass_kg_m2'] == 0.0


# ---------------------------------------------------------------------------
# GrazingManagementModel
# ---------------------------------------------------------------------------

_GRAZING = [
    {'start_s': 86400, 'stop_s': 432000, 'n_heads': 10},
]


def test_grazing_returns_declared_outputs() -> None:
    """run() returns exactly the one key declared in the spec."""
    m = GrazingManagementModel()
    result = m.run({'time.t': 0})
    assert set(result.keys()) == {'management.active_n_heads'}


def test_grazing_zero_before_period() -> None:
    """active_n_heads is 0 before the first period start_s."""
    m = GrazingManagementModel(_GRAZING)
    assert m.run({'time.t': 0})['management.active_n_heads'] == 0


def test_grazing_active_during_period() -> None:
    """active_n_heads equals n_heads while time is within [start_s, stop_s)."""
    m = GrazingManagementModel(_GRAZING)
    assert m.run({'time.t': 86400})['management.active_n_heads'] == 10
    assert m.run({'time.t': 259200})['management.active_n_heads'] == 10


def test_grazing_zero_after_period() -> None:
    """active_n_heads is 0 at and after stop_s."""
    m = GrazingManagementModel(_GRAZING)
    assert m.run({'time.t': 432000})['management.active_n_heads'] == 0


def test_grazing_sums_overlapping_periods() -> None:
    """Overlapping periods contribute additively to active_n_heads."""
    schedule = [
        {'start_s': 0, 'stop_s': 200000, 'n_heads': 5},
        {'start_s': 0, 'stop_s': 200000, 'n_heads': 3},
    ]
    m = GrazingManagementModel(schedule)
    assert m.run({'time.t': 100000})['management.active_n_heads'] == 8


def test_grazing_indefinite_period() -> None:
    """A period with stop_s=None stays active indefinitely."""
    m = GrazingManagementModel([{'start_s': 0, 'stop_s': None, 'n_heads': 5}])
    assert m.run({'time.t': 9999999})['management.active_n_heads'] == 5


def test_grazing_empty_schedule() -> None:
    """An empty schedule always returns 0 active heads."""
    m = GrazingManagementModel()
    assert m.run({'time.t': 0})['management.active_n_heads'] == 0


# ---------------------------------------------------------------------------
# SoilWaterBalanceModel
# ---------------------------------------------------------------------------

def test_soil_water_balance_first_tick_uses_initial_mm() -> None:
    """First tick reads initial_mm when soil.water_mm input is None."""
    m = SoilWaterBalanceModel(capacity_mm=100.0, et_coeff=0.05,
                               drainage_coeff=0.0, initial_mm=80.0)
    result = m.run({'climate.precip_mm': 0.0,
                    'management.irrigation_mm': 0.0,
                    'soil.water_mm': None})
    # water = 80 - 80*0.05 = 76
    assert result['soil.water_mm'] == pytest.approx(76.0)
    assert result['soil.runoff_mm'] == 0.0
    assert result['soil.drainage_mm'] == pytest.approx(0.0)


def test_soil_water_balance_runoff_when_over_capacity() -> None:
    """Water above capacity is routed to runoff; soil.water_mm is capped at capacity."""
    m = SoilWaterBalanceModel(capacity_mm=100.0, et_coeff=0.0,
                               drainage_coeff=0.0, initial_mm=50.0)
    result = m.run({'climate.precip_mm': 80.0,
                    'management.irrigation_mm': 0.0,
                    'soil.water_mm': 50.0})
    assert result['soil.runoff_mm'] == pytest.approx(30.0)
    assert result['soil.water_mm'] == pytest.approx(100.0)


def test_soil_water_balance_water_does_not_go_negative() -> None:
    """ET cannot drive soil.water_mm below 0."""
    m = SoilWaterBalanceModel(capacity_mm=100.0, et_coeff=1.0,
                               drainage_coeff=0.0, initial_mm=5.0)
    result = m.run({'climate.precip_mm': 0.0,
                    'management.irrigation_mm': 0.0,
                    'soil.water_mm': 5.0})
    assert result['soil.water_mm'] >= 0.0


# ---------------------------------------------------------------------------
# SoilNitrogenModel
# ---------------------------------------------------------------------------

def test_soil_nitrogen_first_tick_uses_initial() -> None:
    """First tick reads initial_kg_ha when soil.n_available_kg_ha input is None."""
    m = SoilNitrogenModel(uptake_coeff=0.1, initial_kg_ha=20.0)
    result = m.run({'management.fertilizer_kg_ha': 0.0,
                    'soil.n_available_kg_ha': None})
    assert result['soil.n_available_kg_ha'] == pytest.approx(18.0)


def test_soil_nitrogen_increases_with_fertilizer() -> None:
    """Fertilizer application adds to soil nitrogen stock."""
    m = SoilNitrogenModel(uptake_coeff=0.0, initial_kg_ha=10.0)
    result = m.run({'management.fertilizer_kg_ha': 5.0,
                    'soil.n_available_kg_ha': 10.0})
    assert result['soil.n_available_kg_ha'] == pytest.approx(15.0)


def test_soil_nitrogen_does_not_go_negative() -> None:
    """Uptake cannot drive soil.n_available_kg_ha below 0."""
    m = SoilNitrogenModel(uptake_coeff=1.0, initial_kg_ha=1.0)
    result = m.run({'management.fertilizer_kg_ha': 0.0,
                    'soil.n_available_kg_ha': 1.0})
    assert result['soil.n_available_kg_ha'] >= 0.0


# ---------------------------------------------------------------------------
# CropStressModel
# ---------------------------------------------------------------------------

def test_crop_stress_no_stress_at_optimal() -> None:
    """When soil resources exactly meet crop optima, both stress values are 0."""
    m = CropStressModel()
    result = m.run({'soil.water_mm': 60.0, 'soil.n_available_kg_ha': 15.0,
                    'crop.optimal_water_mm': 60.0,
                    'crop.optimal_n_kg_ha': 15.0})
    assert result['crop.water_stress'] == pytest.approx(0.0)
    assert result['crop.n_stress'] == pytest.approx(0.0)


def test_crop_stress_full_stress_at_zero() -> None:
    """With zero soil resources, both water and nitrogen stress equal 1."""
    m = CropStressModel()
    result = m.run({'soil.water_mm': 0.0, 'soil.n_available_kg_ha': 0.0,
                    'crop.optimal_water_mm': 60.0,
                    'crop.optimal_n_kg_ha': 15.0})
    assert result['crop.water_stress'] == pytest.approx(1.0)
    assert result['crop.n_stress'] == pytest.approx(1.0)


def test_crop_stress_bounded_between_0_and_1() -> None:
    """Resources above optimal do not produce negative stress (clamped at 0)."""
    m = CropStressModel()
    # Above optimal: stress should be clamped at 0, not negative
    result = m.run({'soil.water_mm': 200.0, 'soil.n_available_kg_ha': 200.0,
                    'crop.optimal_water_mm': 60.0,
                    'crop.optimal_n_kg_ha': 15.0})
    assert result['crop.water_stress'] == pytest.approx(0.0)
    assert result['crop.n_stress'] == pytest.approx(0.0)


def test_crop_stress_optimal_thresholds_from_inputs() -> None:
    """Stress values change when optimal thresholds change (crop rotation)."""
    m = CropStressModel()
    base_inputs = {'soil.water_mm': 30.0, 'soil.n_available_kg_ha': 10.0}

    r_high = m.run({**base_inputs,
                    'crop.optimal_water_mm': 60.0,
                    'crop.optimal_n_kg_ha': 20.0})
    r_low  = m.run({**base_inputs,
                    'crop.optimal_water_mm': 30.0,
                    'crop.optimal_n_kg_ha': 10.0})

    assert r_high['crop.water_stress'] > r_low['crop.water_stress']


# ---------------------------------------------------------------------------
# CropGrowthModel
# ---------------------------------------------------------------------------

_GROWTH_INPUTS = {
    # Radiation arrives already integrated over the day (J/m²) via the
    # period-aware aggregation='integral' at the socle. The model no longer reads
    # time.dt_s. 7200 W/m² summed × 3600 s = 25.92 MJ/m².
    'climate.radiation_w_m2':          25_920_000.0,
    'crop.water_stress':              0.0,
    'crop.n_stress':                  0.0,
    'crop.biomass_kg_m2':             None,
    'crop.rue':                  1.5,
    'crop.specific_lai':         0.02,
    'crop.changed':              1,
    'crop.initial_biomass_kg_m2':     0.0,   # reset target, produced by the rotation
    'animal.biomass_consumed_kg_m2':   None,
}


def test_crop_growth_first_tick_uses_initial_biomass() -> None:
    """First tick produces positive biomass and LAI from the initial state."""
    m = CropGrowthModel()
    result = m.run(_GROWTH_INPUTS)
    assert result['crop.biomass_kg_m2'] > 0.0
    assert result['crop.lai'] > 0.0


def test_crop_growth_accumulates_across_days() -> None:
    """Biomass grows on successive ticks when no reset occurs."""
    m = CropGrowthModel()
    inputs = dict(_GROWTH_INPUTS)
    b1 = m.run(inputs)['crop.biomass_kg_m2']
    inputs['crop.biomass_kg_m2'] = b1
    inputs['crop.changed']  = 0
    b2 = m.run(inputs)['crop.biomass_kg_m2']
    assert b2 > b1


def test_crop_growth_zero_with_full_stress() -> None:
    """Full stress (water=1, N=1) halts biomass growth."""
    m = CropGrowthModel()
    inputs = {**_GROWTH_INPUTS,
              'crop.water_stress': 1.0,
              'crop.n_stress':     1.0,
              'crop.biomass_kg_m2': 0.0,
              'crop.changed':  0}
    result = m.run(inputs)
    assert result['crop.biomass_kg_m2'] == pytest.approx(0.0)


def test_crop_growth_resets_on_crop_changed() -> None:
    """A crop change resets biomass to the crop's initial value; no change accumulates."""
    m = CropGrowthModel()
    # Day 1: new crop (changed=1) grows from the crop's initial biomass (0).
    b1 = m.run({**_GROWTH_INPUTS, 'crop.changed': 1})['crop.biomass_kg_m2']
    assert b1 > 0.0
    # Day 2 without a crop change: biomass accumulates on top of b1.
    b_accum = m.run({**_GROWTH_INPUTS,
                     'crop.biomass_kg_m2': b1,
                     'crop.changed': 0})['crop.biomass_kg_m2']
    assert b_accum > b1
    # Day 2 with a crop change: biomass resets to the initial value, ignoring b1.
    b_reset = m.run({**_GROWTH_INPUTS,
                     'crop.biomass_kg_m2': b1,
                     'crop.changed': 1})['crop.biomass_kg_m2']
    assert b_reset < b_accum             # reset, not accumulated
    assert b_reset == pytest.approx(b1)  # same as a fresh first day


def test_crop_growth_resets_to_rotation_initial_biomass() -> None:
    """On reset the biomass starts from the rotation-provided value, not a constant."""
    m = CropGrowthModel()
    out = m.run({**_GROWTH_INPUTS,
                 'crop.changed': 1,
                 'crop.biomass_kg_m2': 9.9,          # would-be carryover, ignored on reset
                 'crop.initial_biomass_kg_m2': 2.0})
    # Starts from 2.0 then grows one daily step → strictly above 2.0, well below 9.9.
    assert 2.0 < out['crop.biomass_kg_m2'] < 9.9


def test_crop_growth_uses_crop_rue_from_inputs() -> None:
    """Different RUE values produce different growth rates."""
    m = CropGrowthModel()
    base = {**_GROWTH_INPUTS, 'crop.biomass_kg_m2': 0.0, 'crop.changed': 0}
    b_high = m.run({**base, 'crop.rue': 2.0})['crop.biomass_kg_m2']
    b_low  = m.run({**base, 'crop.rue': 1.0})['crop.biomass_kg_m2']
    assert b_high > b_low


# ---------------------------------------------------------------------------
# AnimalHerdModel
# ---------------------------------------------------------------------------

def test_animal_herd_returns_declared_outputs() -> None:
    """run() returns exactly the three keys declared in the spec."""
    m = AnimalHerdModel()
    result = m.run({'crop.biomass_kg_m2': 1.0, 'management.active_n_heads': 10})
    assert set(result.keys()) == {
        'animal.weight_kg', 'animal.excretion_kg_ha', 'animal.biomass_consumed_kg_m2'
    }


def test_animal_herd_excretion_positive_when_biomass_available() -> None:
    """Herd produces positive excretion when biomass is available."""
    m = AnimalHerdModel(grazing_rate=0.001, excretion_coeff=0.3)
    result = m.run({'crop.biomass_kg_m2': 2.0, 'management.active_n_heads': 10})
    assert result['animal.excretion_kg_ha'] > 0.0


def test_animal_herd_zero_excretion_with_no_biomass() -> None:
    """Excretion is 0 when no crop biomass is available to consume."""
    m = AnimalHerdModel()
    result = m.run({'crop.biomass_kg_m2': 0.0, 'management.active_n_heads': 10})
    assert result['animal.excretion_kg_ha'] == 0.0


def test_animal_herd_all_zero_when_no_animals() -> None:
    """All herd outputs are 0 when active_n_heads is 0."""
    m = AnimalHerdModel()
    result = m.run({'crop.biomass_kg_m2': 2.0, 'management.active_n_heads': 0})
    assert result['animal.weight_kg'] == 0.0
    assert result['animal.excretion_kg_ha'] == 0.0
    assert result['animal.biomass_consumed_kg_m2'] == 0.0


def test_animal_herd_weight_scales_with_n_heads() -> None:
    """Total herd weight scales linearly with the number of animals."""
    m = AnimalHerdModel()
    r5  = m.run({'crop.biomass_kg_m2': 1.0, 'management.active_n_heads': 5})
    r10 = m.run({'crop.biomass_kg_m2': 1.0, 'management.active_n_heads': 10})
    assert r10['animal.weight_kg'] == 2 * r5['animal.weight_kg']


def test_animal_herd_returns_consumed_biomass() -> None:
    """Consumed biomass equals biomass * grazing_rate * n_heads."""
    m = AnimalHerdModel(grazing_rate=0.001)
    result = m.run({'crop.biomass_kg_m2': 2.0, 'management.active_n_heads': 10})
    expected = 2.0 * 0.001 * 10
    assert result['animal.biomass_consumed_kg_m2'] == pytest.approx(expected)


def test_crop_growth_subtracts_animal_consumption() -> None:
    """Biomass consumed by animals the previous day reduces next-day starting biomass."""
    m = CropGrowthModel()
    # Day 1: no consumption
    b1 = m.run({**_GROWTH_INPUTS, 'crop.changed': 1,
                'animal.biomass_consumed_kg_m2': None})['crop.biomass_kg_m2']
    # Day 2: with previous-day consumption vs without
    base = {**_GROWTH_INPUTS, 'crop.biomass_kg_m2': b1, 'crop.changed': 0}
    b_no_graze  = m.run({**base, 'animal.biomass_consumed_kg_m2': 0.0})['crop.biomass_kg_m2']
    b_with_graze = m.run({**base, 'animal.biomass_consumed_kg_m2': b1 * 0.1})['crop.biomass_kg_m2']
    assert b_with_graze < b_no_graze
