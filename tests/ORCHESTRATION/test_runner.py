from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from pase.ENVIRONMENT.mesh import Mesh
from pase.processes.toy import ClimateForcingModel
from pase.orchestration.runner import (
    load_pipeline_config,
    run_pipeline,
    _resolve_impl,
    _resolve_process_parameters,
    _resolve_dt_s,
)

# Minimal single-process scenario (climate only — no grids required).
_CLIMATE_ONLY = """\
simulation:
  scenario_id: climate_only
  time:
    t0: "2026-01-01T00:00:00Z"
  duration_s: 900
  categories:
    - climate
  initial_state: {}
processes:
  - id: climate.forcing
    impl: pase.processes.toy:ClimateForcingModel
workflow:
  explicit_order: []
  required_outputs: []
  external_inputs: []
process_parameters: {}
"""

# Absolute path to the demo YAML, independent of pytest working directory
DEMO_YAML = str(Path(__file__).parent.parent.parent / 'INPUTS' / 'SCENARIOS' / 'modular_demo.yaml')


def _demo_grids():
    M = Mesh()
    return {'crop': M, 'soil': M}


# ---------------------------------------------------------------------------
# load_pipeline_config
# ---------------------------------------------------------------------------

def test_load_pipeline_config_returns_dict(tmp_path) -> None:
    """load_pipeline_config parses a YAML file into a dict."""
    p = tmp_path / 'test.yaml'
    p.write_text('simulation:\n  scenario_id: test\n')
    cfg = load_pipeline_config(str(p))
    assert isinstance(cfg, dict)
    assert cfg['simulation']['scenario_id'] == 'test'


# ---------------------------------------------------------------------------
# dt_s derivation
# ---------------------------------------------------------------------------

class _FreqStub:
    def __init__(self, frequency):
        self.frequency = frequency


def test_resolve_dt_s_derives_gcd_of_periods() -> None:
    """dt_s is the gcd of the process periods (it is always derived)."""
    # quarter_hourly=900 -> 900 ; weekly=604800 & monthly=2592000 -> gcd=86400
    assert _resolve_dt_s([_FreqStub('quarter_hourly')], 'x') == 900
    assert _resolve_dt_s([_FreqStub('hourly'), _FreqStub('daily')], 'x') == 3600
    assert _resolve_dt_s([_FreqStub('weekly'), _FreqStub('monthly')], 'x') == 86400


def test_resolve_dt_s_no_process_raises() -> None:
    """Deriving dt_s with no process is an error."""
    with pytest.raises(ValueError, match='no process'):
        _resolve_dt_s([], 'x')


def test_run_pipeline_rejects_dt_s_in_yaml(tmp_path) -> None:
    """dt_s is a derived quantity, not configurable: declaring it is rejected."""
    yaml_text = (
        "simulation:\n"
        "  scenario_id: with_dt\n"
        "  time:\n"
        "    t0: \"2026-01-01T00:00:00Z\"\n"
        "    dt_s: 900\n"
        "  duration_s: 900\n"
        "  categories:\n    - climate\n"
        "processes:\n"
        "  - id: climate.forcing\n"
        "    impl: pase.processes.toy:ClimateForcingModel\n"
        "process_parameters: {}\n"
    )
    p = tmp_path / 'with_dt.yaml'
    p.write_text(yaml_text)
    with pytest.raises(ValueError, match='dt_s'):
        run_pipeline(str(p))


def test_run_pipeline_derives_dt_s_when_omitted(tmp_path) -> None:
    """A scenario without simulation.time.dt_s runs, deriving dt_s from frequencies."""
    yaml_text = (
        "simulation:\n"
        "  scenario_id: no_dt\n"
        "  time:\n"
        "    t0: \"2026-01-01T00:00:00Z\"\n"   # no dt_s
        "  duration_s: 1800\n"                  # multiple of derived 900
        "  categories:\n    - climate\n"
        "processes:\n"
        "  - id: climate.forcing\n"
        "    impl: pase.processes.toy:ClimateForcingModel\n"
        "process_parameters: {}\n"
    )
    p = tmp_path / 'no_dt.yaml'
    p.write_text(yaml_text)
    result = run_pipeline(str(p))           # must not raise (dt_s derived to 900)
    assert 'climate' in result['final_state']


# ---------------------------------------------------------------------------
# run_pipeline — structure
# ---------------------------------------------------------------------------

def test_run_pipeline_returns_expected_keys() -> None:
    """run_pipeline returns a dict with 'summary', 'final_state', and 'history' keys."""
    result = run_pipeline(DEMO_YAML, grids=_demo_grids())
    assert 'summary' in result
    assert 'final_state' in result
    assert 'history' in result


def test_run_pipeline_summary_fields() -> None:
    """The 'summary' dict contains scenario_id and duration_s from the YAML."""
    result = run_pipeline(DEMO_YAML, grids=_demo_grids())
    assert result['summary']['scenario_id'] == 'modular_demo_v1'
    assert result['summary']['duration_s'] == 7776000


# ---------------------------------------------------------------------------
# run_pipeline — physical coherence
# ---------------------------------------------------------------------------

def test_run_pipeline_crop_biomass_increases() -> None:
    """Crop biomass at end of simulation is positive."""
    result = run_pipeline(DEMO_YAML, grids=_demo_grids())
    assert result['final_state']['crop']['biomass_kg_m2'] > 0.0


def test_run_pipeline_soil_water_in_physical_bounds() -> None:
    """Final soil water content is within physically plausible bounds [0, 300) mm."""
    result = run_pipeline(DEMO_YAML, grids=_demo_grids())
    water = result['final_state']['soil']['water_mm']
    assert 0.0 < water < 300.0


def test_run_pipeline_animal_excretion_produced() -> None:
    """During the grazing window excretion appears in history; final excretion >= 0."""
    # Grazing active J30–J60 in the 90-day scenario: excretion must be > 0
    result = run_pipeline(DEMO_YAML, grids=_demo_grids())
    assert result['final_state']['animal']['excretion_kg_ha'] >= 0.0
    # At least one history entry must be positive (during the grazing window)
    assert any(v > 0 for v in result['history']['animal.excretion_kg_ha'])


def test_run_pipeline_animal_absent_after_grazing_period() -> None:
    """After the grazing period ends, excretion and weight are 0 in the final state."""
    # Day 90 is after the grazing stop (J60): herd has left, excretion = 0
    result = run_pipeline(DEMO_YAML, grids=_demo_grids())
    assert result['final_state']['animal']['excretion_kg_ha'] == 0.0
    assert result['final_state']['animal']['weight_kg'] == 0.0


def test_run_pipeline_crop_rotation_occurs() -> None:
    """crop.changed is 1 at t=0 and at least once more (rotation day)."""
    # crop.changed = 1 at t=0 (start) and at day 45 (rotation to crop 2)
    result = run_pipeline(DEMO_YAML, grids=_demo_grids())
    changed_history = result['history']['crop.changed']
    assert changed_history[0] == 1          # first tick always changed
    assert any(v == 1 for v in changed_history[1:])  # rotation on day 3


def test_run_pipeline_history_has_entries() -> None:
    """History arrays for crop.biomass_kg_m2 and soil.water_mm contain entries."""
    result = run_pipeline(DEMO_YAML, grids=_demo_grids())
    assert len(result['history']['crop.biomass_kg_m2']) > 0
    assert len(result['history']['soil.water_mm']) > 0


# ---------------------------------------------------------------------------
# run_pipeline — output file
# ---------------------------------------------------------------------------

def test_run_pipeline_writes_valid_json(tmp_path) -> None:
    """When output_path is given, a valid JSON file with the result is written."""
    output = str(tmp_path / 'result.json')
    run_pipeline(DEMO_YAML, grids=_demo_grids(), output_path=output)
    data = json.loads(Path(output).read_text())
    assert 'final_state' in data
    assert 'history' in data


def test_run_pipeline_creates_output_directory(tmp_path) -> None:
    """run_pipeline creates missing output directories before writing."""
    output = str(tmp_path / 'subdir' / 'result.json')
    run_pipeline(DEMO_YAML, grids=_demo_grids(), output_path=output)
    assert Path(output).exists()


# ---------------------------------------------------------------------------
# run_pipeline — error handling
# ---------------------------------------------------------------------------

def test_run_pipeline_unknown_process_raises(tmp_path) -> None:
    """A YAML listing an unknown process id raises ValueError."""
    p = tmp_path / 'bad.yaml'
    p.write_text("""\
simulation:
  scenario_id: test
  time:
    t0: "2026-01-01T00:00:00Z"
  duration_s: 86400
  categories: []
  initial_state: {}
processes:
  - unknown.process
workflow:
  explicit_order: []
  required_outputs: []
  external_inputs: []
process_parameters: {}
""")
    with pytest.raises(ValueError, match='unknown.process'):
        run_pipeline(str(p), grids={})


# ---------------------------------------------------------------------------
# Implementation resolution (impl key) and model_provider injection
# ---------------------------------------------------------------------------

def test_run_pipeline_resolves_impl_when_no_provider(tmp_path) -> None:
    """Each process is built from its YAML 'impl' when no provider is given."""
    p = tmp_path / 'scn.yaml'
    p.write_text(_CLIMATE_ONLY)
    result = run_pipeline(str(p), grids={})
    assert result['final_state']['climate']['temperature_c'] == 20.0  # toy default


def test_run_pipeline_model_provider_overrides_impl(tmp_path) -> None:
    """A model_provider instance takes precedence over the YAML 'impl'."""
    p = tmp_path / 'scn.yaml'
    p.write_text(_CLIMATE_ONLY)
    provider = {'climate.forcing': ClimateForcingModel(temperature_c=42.0)}
    result = run_pipeline(str(p), grids={}, model_provider=provider)
    assert result['final_state']['climate']['temperature_c'] == 42.0


def test_run_pipeline_raises_without_impl_or_provider(tmp_path) -> None:
    """A process with neither 'impl' nor a provider entry is a configuration error."""
    p = tmp_path / 'scn.yaml'
    p.write_text(_CLIMATE_ONLY.replace(
        "  - id: climate.forcing\n    impl: pase.processes.toy:ClimateForcingModel",
        "  - climate.forcing",
    ))
    with pytest.raises(ValueError, match="No implementation for process 'climate.forcing'"):
        run_pipeline(str(p), grids={})


def test_resolve_impl_accepts_colon_and_dotted_forms() -> None:
    """_resolve_impl handles both 'module:Class' and 'module.Class' notation."""
    assert _resolve_impl('pase.processes.toy:ClimateForcingModel') is ClimateForcingModel
    assert _resolve_impl('pase.processes.toy.ClimateForcingModel') is ClimateForcingModel


def test_resolve_impl_missing_class_raises() -> None:
    """_resolve_impl raises ValueError when the class does not exist in the module."""
    with pytest.raises(ValueError, match='not found'):
        _resolve_impl('pase.processes.toy:NoSuchModel')


def test_resolve_impl_missing_module_raises() -> None:
    """_resolve_impl raises ValueError when the module cannot be imported."""
    with pytest.raises(ValueError, match='[ Cc]annot import'):
        _resolve_impl('pase.does_not_exist:Foo')


# ---------------------------------------------------------------------------
# process_parameters per-model file references
# ---------------------------------------------------------------------------

def test_run_pipeline_process_parameters_file_reference(tmp_path) -> None:
    """A model whose params are a string path reads them from that file."""
    (tmp_path / 'frag.yaml').write_text("climate.forcing:\n  temperature_c: 33.0\n")
    scenario = _CLIMATE_ONLY.replace(
        "process_parameters: {}",
        "process_parameters:\n  climate.forcing: frag.yaml",
    )
    p = tmp_path / 'scn.yaml'
    p.write_text(scenario)
    result = run_pipeline(str(p), grids={})
    assert result['final_state']['climate']['temperature_c'] == 33.0


def test_resolve_process_parameters_inline_unchanged(tmp_path) -> None:
    """Inline mappings are returned as-is."""
    out = _resolve_process_parameters(
        {'climate.forcing': {'temperature_c': 1.0}}, tmp_path
    )
    assert out == {'climate.forcing': {'temperature_c': 1.0}}


def test_resolve_process_parameters_grouped_file(tmp_path) -> None:
    """Several models may reference one file; each reads its own process_id key."""
    (tmp_path / 'block.yaml').write_text(
        "soil.water:\n  field_capacity_mm: 120\n"
        "crop.phenology:\n  gdd_base: 5\n"
    )
    out = _resolve_process_parameters(
        {'soil.water': 'block.yaml', 'crop.phenology': 'block.yaml'}, tmp_path
    )
    assert out == {
        'soil.water': {'field_capacity_mm': 120},
        'crop.phenology': {'gdd_base': 5},
    }


def test_resolve_process_parameters_missing_file_raises(tmp_path) -> None:
    """A reference to a missing file raises ValueError."""
    with pytest.raises(ValueError, match='not found'):
        _resolve_process_parameters({'climate.forcing': 'nope.yaml'}, tmp_path)


def test_resolve_process_parameters_missing_key_in_file_raises(tmp_path) -> None:
    """Referencing a file that lacks the model's own key raises ValueError."""
    (tmp_path / 'f.yaml').write_text("soil.water:\n  field_capacity_mm: 1\n")
    with pytest.raises(ValueError, match="has no 'climate.forcing' entry"):
        _resolve_process_parameters({'climate.forcing': 'f.yaml'}, tmp_path)


def test_resolve_process_parameters_legacy_includes_raises(tmp_path) -> None:
    """The removed 'includes' key raises a clear migration error."""
    with pytest.raises(ValueError, match='no longer supported'):
        _resolve_process_parameters({'includes': ['frag.yaml']}, tmp_path)


def test_split_params_example_matches_inline_demo() -> None:
    """The split-params example resolves to the same parameters as modular_demo."""
    scenarios = Path(__file__).parent.parent.parent / 'INPUTS' / 'SCENARIOS'
    inline = load_pipeline_config(str(scenarios / 'modular_demo.yaml'))['process_parameters']
    split = load_pipeline_config(str(scenarios / 'modular_demo_split_params.yaml'))['process_parameters']
    assert _resolve_process_parameters(split, scenarios) == inline


# ---------------------------------------------------------------------------
# Spatial scenario
# ---------------------------------------------------------------------------

SPATIAL_YAML = str(
    Path(__file__).parent.parent.parent / 'INPUTS' / 'SCENARIOS' / 'modular_demo_spatial.yaml'
)


def test_spatial_scenario_fails_clearly_without_provider() -> None:
    """The spatial scenario supplies climate.irradiance / crop.growth via a Python
    model_provider (no YAML 'impl'); run without it and the runner stops with a
    clear, actionable error rather than a confusing failure later."""
    with pytest.raises(ValueError, match='climate.irradiance'):
        run_pipeline(SPATIAL_YAML, grids=_demo_grids())


# ---------------------------------------------------------------------------
# Start-time phase warning
# ---------------------------------------------------------------------------

_DAILY_AT_0600 = """\
simulation:
  scenario_id: t0_phase
  time:
    t0: "2026-01-01T06:00:00Z"
  duration_s: 86400
  categories:
    - management
  initial_state: {}
processes:
  - id: management.events
    impl: pase.processes.toy:ManagementEventsModel
workflow:
  explicit_order: []
  required_outputs: []
  external_inputs: []
process_parameters: {}
"""


def test_run_pipeline_warns_when_t0_not_midnight_with_daily(tmp_path) -> None:
    """A t0 not at midnight with a daily process triggers a UserWarning."""
    p = tmp_path / 'scn.yaml'
    p.write_text(_DAILY_AT_0600)
    with pytest.warns(UserWarning, match='not at midnight'):
        run_pipeline(str(p), grids={})


def test_run_pipeline_no_phase_warning_at_midnight(tmp_path) -> None:
    """No phase warning is emitted when t0 is at midnight."""
    p = tmp_path / 'scn.yaml'
    p.write_text(_DAILY_AT_0600.replace('T06:00:00Z', 'T00:00:00Z'))
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        run_pipeline(str(p), grids={})
