from __future__ import annotations

import pytest

from pase.processes.spec import ProcessSpec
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

# Test intent map (short descriptions):
# - test_build_toy_specs_returns_nine_valid_specs: checks toy spec builder returns expected count and type.
# - test_build_toy_specs_covers_all_categories: checks toy specs cover all core categories.
# - test_build_toy_models_length: checks toy model builder count.
# - test_process_parameters_override_constructor: checks per-process parameter override wiring.
# - test_build_toy_specs_with_custom_params_produces_valid_specs: checks custom params still build valid specs.
# - test_climate_forcing_returns_declared_outputs: checks climate forcing output contract keys.
# - test_climate_forcing_uses_parameters: checks climate forcing parameter usage.
# - test_management_events_returns_declared_outputs: checks management events output contract keys.
# - test_management_events_uses_parameters: checks management events parameter usage.
# - test_rotation_returns_declared_outputs: checks rotation model output contract keys.
# - test_rotation_returns_first_crop_at_t0: checks first crop activation at simulation start.
# - test_rotation_returns_second_crop_after_start_s: checks crop switch at configured start time.
# - test_rotation_no_change_mid_crop: checks no crop switch within same crop period.
# - test_rotation_single_crop_never_changes: checks default single-crop behavior over time.
# - test_grazing_returns_declared_outputs: checks grazing model output contract key.
# - test_grazing_zero_before_period: checks no active heads before grazing starts.
# - test_grazing_active_during_period: checks active heads during grazing window.
# - test_grazing_zero_after_period: checks active heads reset after grazing ends.
# - test_grazing_sums_overlapping_periods: checks overlapping grazing periods are cumulative.
# - test_grazing_indefinite_period: checks open-ended grazing periods remain active.
# - test_grazing_empty_schedule: checks empty grazing schedule returns zero heads.
# - test_soil_water_balance_first_tick_uses_initial_mm: checks first-step initialization and outputs.
# - test_soil_water_balance_runoff_when_over_capacity: checks runoff behavior above capacity.
# - test_soil_water_balance_water_does_not_go_negative: checks non-negative water constraint.
# - test_soil_nitrogen_first_tick_uses_initial: checks nitrogen first-step initialization.
# - test_soil_nitrogen_increases_with_fertilizer: checks fertilizer increases mineral nitrogen.
# - test_soil_nitrogen_does_not_go_negative: checks non-negative nitrogen constraint.
# - test_crop_stress_no_stress_at_optimal: checks stress is zero at optimal thresholds.
# - test_crop_stress_full_stress_at_zero: checks stress is one at zero resources.
# - test_crop_stress_bounded_between_0_and_1: checks stress clamping to [0, 1].
# - test_crop_stress_optimal_thresholds_from_inputs: checks stress responds to changing optimal thresholds.
# - test_crop_growth_first_tick_uses_initial_biomass: checks first-step growth initialization.
# - test_crop_growth_accumulates_across_days: checks biomass accumulation across days.
# - test_crop_growth_zero_with_full_stress: checks zero growth under full stress.
# - test_crop_growth_resets_on_crop_changed: checks biomass reset on crop change signal.
# - test_crop_growth_uses_crop_rue_from_inputs: checks growth sensitivity to RUE input.
# - test_animal_herd_returns_declared_outputs: checks herd model output contract keys.
# - test_animal_herd_excretion_positive_when_biomass_available: checks positive excretion when grazing is possible.
# - test_animal_herd_zero_excretion_with_no_biomass: checks zero excretion when biomass is unavailable.
# - test_animal_herd_zero_when_no_animals: checks zero herd outputs with no active animals.
# - test_animal_herd_weight_scales_with_n_heads: checks herd weight scaling with head count.
# - test_animal_herd_returns_consumed_biomass: checks consumed biomass computation.
# - test_animal_herd_consumed_zero_when_no_animals: checks consumed biomass is zero without animals.
# - test_crop_growth_subtracts_animal_consumption: checks animal consumption feedback reduces next-day crop biomass.


# ---------------------------------------------------------------------------
# build_toy_specs / build_toy_models
# ---------------------------------------------------------------------------

def test_build_toy_specs_returns_nine_valid_specs() -> None:
    specs = build_toy_specs()
    assert len(specs) == 9
    assert all(isinstance(s, ProcessSpec) for s in specs)


def test_build_toy_specs_covers_all_categories() -> None:
    specs = build_toy_specs()
    prefixes = {s.id.split('.')[0] for s in specs}
    assert prefixes >= {'climate', 'management', 'soil', 'crop', 'animal'}


def test_build_toy_models_length() -> None:
    assert len(build_toy_models()) == 9


def test_process_parameters_override_constructor() -> None:
    models = build_toy_models({'climate.forcing': {'temperature_c': 28.0}})
    climate = next(m for m in models if m.process_id == 'climate.forcing')
    result = climate.run({})
    assert result['climate.temperature_c'] == 28.0


def test_build_toy_specs_with_custom_params_produces_valid_specs() -> None:
    specs = build_toy_specs({
        'soil.water_balance':  {'capacity_mm': 200.0},
        'animal.herd':         {'grazing_rate': 0.002},
    })
    assert all(isinstance(s, ProcessSpec) for s in specs)


# ---------------------------------------------------------------------------
# ClimateForcingModel
# ---------------------------------------------------------------------------

def test_climate_forcing_returns_declared_outputs() -> None:
    m = ClimateForcingModel()
    result = m.run({})
    assert set(result.keys()) == {
        'climate.temperature_c', 'climate.radiation_w_m2', 'climate.precip_mm'
    }


def test_climate_forcing_uses_parameters() -> None:
    m = ClimateForcingModel(temperature_c=22.0, radiation_w_m2=500.0, precip_mm=1.0)
    result = m.run({})
    assert result['climate.temperature_c'] == 22.0
    assert result['climate.radiation_w_m2'] == 500.0
    assert result['climate.precip_mm'] == 1.0


# ---------------------------------------------------------------------------
# ManagementEventsModel
# ---------------------------------------------------------------------------

def test_management_events_returns_declared_outputs() -> None:
    m = ManagementEventsModel()
    result = m.run({})
    assert set(result.keys()) == {
        'management.irrigation_mm', 'management.fertilizer_kg_ha'
    }


def test_management_events_uses_parameters() -> None:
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
    m = RotationManagementModel()
    result = m.run({'time.t': 0})
    assert set(result.keys()) == {
        'crop.rue', 'crop.specific_lai',
        'crop.optimal_water_mm', 'crop.optimal_n_kg_ha',
        'crop.changed',
    }


def test_rotation_returns_first_crop_at_t0() -> None:
    m = RotationManagementModel(_SCHEDULE)
    result = m.run({'time.t': 0})
    assert result['crop.rue'] == 1.5
    assert result['crop.changed'] == 1   # always 1 at t=0


def test_rotation_returns_second_crop_after_start_s() -> None:
    m = RotationManagementModel(_SCHEDULE)
    result = m.run({'time.t': 259200})          # exactly at rotation day
    assert result['crop.rue'] == 1.2
    assert result['crop.changed'] == 1    # new crop this tick


def test_rotation_no_change_mid_crop() -> None:
    m = RotationManagementModel(_SCHEDULE)
    result = m.run({'time.t': 86400})           # day 1 — still first crop
    assert result['crop.rue'] == 1.5
    assert result['crop.changed'] == 0


def test_rotation_single_crop_never_changes() -> None:
    m = RotationManagementModel()              # default: single crop
    assert m.run({'time.t': 0})['crop.changed'] == 1
    assert m.run({'time.t': 86400})['crop.changed'] == 0
    assert m.run({'time.t': 604800})['crop.changed'] == 0


# ---------------------------------------------------------------------------
# GrazingManagementModel
# ---------------------------------------------------------------------------

_GRAZING = [
    {'start_s': 86400, 'stop_s': 432000, 'n_heads': 10},
]


def test_grazing_returns_declared_outputs() -> None:
    m = GrazingManagementModel()
    result = m.run({'time.t': 0})
    assert set(result.keys()) == {'management.active_n_heads'}


def test_grazing_zero_before_period() -> None:
    m = GrazingManagementModel(_GRAZING)
    assert m.run({'time.t': 0})['management.active_n_heads'] == 0


def test_grazing_active_during_period() -> None:
    m = GrazingManagementModel(_GRAZING)
    assert m.run({'time.t': 86400})['management.active_n_heads'] == 10
    assert m.run({'time.t': 259200})['management.active_n_heads'] == 10


def test_grazing_zero_after_period() -> None:
    m = GrazingManagementModel(_GRAZING)
    assert m.run({'time.t': 432000})['management.active_n_heads'] == 0


def test_grazing_sums_overlapping_periods() -> None:
    schedule = [
        {'start_s': 0, 'stop_s': 200000, 'n_heads': 5},
        {'start_s': 0, 'stop_s': 200000, 'n_heads': 3},
    ]
    m = GrazingManagementModel(schedule)
    assert m.run({'time.t': 100000})['management.active_n_heads'] == 8


def test_grazing_indefinite_period() -> None:
    m = GrazingManagementModel([{'start_s': 0, 'stop_s': None, 'n_heads': 5}])
    assert m.run({'time.t': 9999999})['management.active_n_heads'] == 5


def test_grazing_empty_schedule() -> None:
    m = GrazingManagementModel()
    assert m.run({'time.t': 0})['management.active_n_heads'] == 0


# ---------------------------------------------------------------------------
# SoilWaterBalanceModel
# ---------------------------------------------------------------------------

def test_soil_water_balance_first_tick_uses_initial_mm() -> None:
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
    m = SoilWaterBalanceModel(capacity_mm=100.0, et_coeff=0.0,
                               drainage_coeff=0.0, initial_mm=50.0)
    result = m.run({'climate.precip_mm': 80.0,
                    'management.irrigation_mm': 0.0,
                    'soil.water_mm': 50.0})
    assert result['soil.runoff_mm'] == pytest.approx(30.0)
    assert result['soil.water_mm'] == pytest.approx(100.0)


def test_soil_water_balance_water_does_not_go_negative() -> None:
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
    m = SoilNitrogenModel(uptake_coeff=0.1, initial_kg_ha=20.0)
    result = m.run({'management.fertilizer_kg_ha': 0.0,
                    'soil.n_available_kg_ha': None})
    assert result['soil.n_available_kg_ha'] == pytest.approx(18.0)


def test_soil_nitrogen_increases_with_fertilizer() -> None:
    m = SoilNitrogenModel(uptake_coeff=0.0, initial_kg_ha=10.0)
    result = m.run({'management.fertilizer_kg_ha': 5.0,
                    'soil.n_available_kg_ha': 10.0})
    assert result['soil.n_available_kg_ha'] == pytest.approx(15.0)


def test_soil_nitrogen_does_not_go_negative() -> None:
    m = SoilNitrogenModel(uptake_coeff=1.0, initial_kg_ha=1.0)
    result = m.run({'management.fertilizer_kg_ha': 0.0,
                    'soil.n_available_kg_ha': 1.0})
    assert result['soil.n_available_kg_ha'] >= 0.0


# ---------------------------------------------------------------------------
# CropStressModel
# ---------------------------------------------------------------------------

def test_crop_stress_no_stress_at_optimal() -> None:
    m = CropStressModel()
    result = m.run({'soil.water_mm': 60.0, 'soil.n_available_kg_ha': 15.0,
                    'crop.optimal_water_mm': 60.0,
                    'crop.optimal_n_kg_ha': 15.0})
    assert result['crop.water_stress'] == pytest.approx(0.0)
    assert result['crop.n_stress'] == pytest.approx(0.0)


def test_crop_stress_full_stress_at_zero() -> None:
    m = CropStressModel()
    result = m.run({'soil.water_mm': 0.0, 'soil.n_available_kg_ha': 0.0,
                    'crop.optimal_water_mm': 60.0,
                    'crop.optimal_n_kg_ha': 15.0})
    assert result['crop.water_stress'] == pytest.approx(1.0)
    assert result['crop.n_stress'] == pytest.approx(1.0)


def test_crop_stress_bounded_between_0_and_1() -> None:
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
    'climate.radiation_w_m2':          7200.0,   # sum of 24 hourly ticks at mean 300 W/m²
    'time.dt_s':                       3600,      # producer period: 3600 s (hourly)
    'crop.water_stress':              0.0,
    'crop.n_stress':                  0.0,
    'crop.biomass_kg_m2':             None,
    'crop.rue':                  1.5,
    'crop.specific_lai':         0.02,
    'crop.changed':              1,
    'animal.biomass_consumed_kg_m2':   None,
}


def test_crop_growth_first_tick_uses_initial_biomass() -> None:
    m = CropGrowthModel(initial_biomass=0.0)
    result = m.run(_GROWTH_INPUTS)
    assert result['crop.biomass_kg_m2'] > 0.0
    assert result['crop.lai'] > 0.0


def test_crop_growth_accumulates_across_days() -> None:
    m = CropGrowthModel(initial_biomass=0.0)
    inputs = dict(_GROWTH_INPUTS)
    b1 = m.run(inputs)['crop.biomass_kg_m2']
    inputs['crop.biomass_kg_m2'] = b1
    inputs['crop.changed']  = 0
    b2 = m.run(inputs)['crop.biomass_kg_m2']
    assert b2 > b1


def test_crop_growth_zero_with_full_stress() -> None:
    m = CropGrowthModel(initial_biomass=0.0)
    inputs = {**_GROWTH_INPUTS,
              'crop.water_stress': 1.0,
              'crop.n_stress':     1.0,
              'crop.biomass_kg_m2': 0.0,
              'crop.changed':  0}
    result = m.run(inputs)
    assert result['crop.biomass_kg_m2'] == pytest.approx(0.0)


def test_crop_growth_resets_on_crop_changed() -> None:
    m = CropGrowthModel(initial_biomass=0.0)
    # accumulate some biomass
    inputs = dict(_GROWTH_INPUTS)
    b1 = m.run(inputs)['crop.biomass_kg_m2']
    assert b1 > 0.0
    # trigger reset on next rotation
    inputs['crop.biomass_kg_m2'] = b1
    inputs['crop.changed']  = 1   # new crop
    b_reset = m.run(inputs)['crop.biomass_kg_m2']
    # starts from initial_biomass=0 again, grows one step → should be < b1 accumulated
    assert b_reset < b1 * 2   # not accumulated from b1


def test_crop_growth_uses_crop_rue_from_inputs() -> None:
    """Different RUE values produce different growth rates."""
    m = CropGrowthModel(initial_biomass=0.0)
    base = {**_GROWTH_INPUTS, 'crop.biomass_kg_m2': 0.0, 'crop.changed': 0}
    b_high = m.run({**base, 'crop.rue': 2.0})['crop.biomass_kg_m2']
    b_low  = m.run({**base, 'crop.rue': 1.0})['crop.biomass_kg_m2']
    assert b_high > b_low


# ---------------------------------------------------------------------------
# AnimalHerdModel
# ---------------------------------------------------------------------------

def test_animal_herd_returns_declared_outputs() -> None:
    m = AnimalHerdModel()
    result = m.run({'crop.biomass_kg_m2': 1.0, 'management.active_n_heads': 10})
    assert set(result.keys()) == {
        'animal.weight_kg', 'animal.excretion_kg_ha', 'animal.biomass_consumed_kg_m2'
    }


def test_animal_herd_excretion_positive_when_biomass_available() -> None:
    m = AnimalHerdModel(grazing_rate=0.001, excretion_coeff=0.3)
    result = m.run({'crop.biomass_kg_m2': 2.0, 'management.active_n_heads': 10})
    assert result['animal.excretion_kg_ha'] > 0.0


def test_animal_herd_zero_excretion_with_no_biomass() -> None:
    m = AnimalHerdModel()
    result = m.run({'crop.biomass_kg_m2': 0.0, 'management.active_n_heads': 10})
    assert result['animal.excretion_kg_ha'] == 0.0


def test_animal_herd_zero_when_no_animals() -> None:
    m = AnimalHerdModel()
    result = m.run({'crop.biomass_kg_m2': 2.0, 'management.active_n_heads': 0})
    assert result['animal.weight_kg'] == 0.0
    assert result['animal.excretion_kg_ha'] == 0.0


def test_animal_herd_weight_scales_with_n_heads() -> None:
    m = AnimalHerdModel()
    r5  = m.run({'crop.biomass_kg_m2': 1.0, 'management.active_n_heads': 5})
    r10 = m.run({'crop.biomass_kg_m2': 1.0, 'management.active_n_heads': 10})
    assert r10['animal.weight_kg'] == 2 * r5['animal.weight_kg']


def test_animal_herd_returns_consumed_biomass() -> None:
    m = AnimalHerdModel(grazing_rate=0.001)
    result = m.run({'crop.biomass_kg_m2': 2.0, 'management.active_n_heads': 10})
    expected = 2.0 * 0.001 * 10
    assert result['animal.biomass_consumed_kg_m2'] == pytest.approx(expected)


def test_animal_herd_consumed_zero_when_no_animals() -> None:
    m = AnimalHerdModel()
    result = m.run({'crop.biomass_kg_m2': 2.0, 'management.active_n_heads': 0})
    assert result['animal.biomass_consumed_kg_m2'] == 0.0


def test_crop_growth_subtracts_animal_consumption() -> None:
    """Biomass consumed by animals the previous day reduces next-day starting biomass."""
    m = CropGrowthModel(initial_biomass=0.0)
    # Day 1: no consumption
    b1 = m.run({**_GROWTH_INPUTS, 'crop.changed': 1,
                'animal.biomass_consumed_kg_m2': None})['crop.biomass_kg_m2']
    # Day 2: with previous-day consumption vs without
    base = {**_GROWTH_INPUTS, 'crop.biomass_kg_m2': b1, 'crop.changed': 0}
    b_no_graze  = m.run({**base, 'animal.biomass_consumed_kg_m2': 0.0})['crop.biomass_kg_m2']
    b_with_graze = m.run({**base, 'animal.biomass_consumed_kg_m2': b1 * 0.1})['crop.biomass_kg_m2']
    assert b_with_graze < b_no_graze
