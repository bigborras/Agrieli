from __future__ import annotations

import json
from pathlib import Path

import pytest

from pase.ENVIRONMENT.mesh import Mesh
from pase.orchestration.runner import load_pipeline_config, run_pipeline

# Test intent map (short descriptions):
# - test_load_pipeline_config_returns_dict: checks YAML loading returns a dictionary.
# - test_run_pipeline_returns_expected_keys: checks top-level result structure.
# - test_run_pipeline_summary_fields: checks summary values from scenario config.
# - test_run_pipeline_crop_biomass_increases: checks crop biomass stays physically positive.
# - test_run_pipeline_soil_water_in_physical_bounds: checks soil water remains within plausible bounds.
# - test_run_pipeline_animal_excretion_produced: checks grazing window yields positive excretion at least once.
# - test_run_pipeline_animal_absent_after_grazing_period: checks herd outputs reset to zero after grazing stops.
# - test_run_pipeline_crop_rotation_occurs: checks crop change signal occurs at start and at rotation.
# - test_run_pipeline_history_has_entries: checks key histories are populated.
# - test_run_pipeline_writes_valid_json: checks output file JSON serialization.
# - test_run_pipeline_creates_output_directory: checks output directory auto-creation.
# - test_run_pipeline_unknown_process_raises: checks unknown process id is rejected.

# Absolute path to the demo YAML, independent of pytest working directory
DEMO_YAML = str(Path(__file__).parent.parent.parent / 'INPUTS' / 'SCENARIOS' / 'modular_demo.yaml')


def _demo_grids():
    M = Mesh()
    return {'crop': M, 'soil': M}


# ---------------------------------------------------------------------------
# load_pipeline_config
# ---------------------------------------------------------------------------

def test_load_pipeline_config_returns_dict(tmp_path) -> None:
    p = tmp_path / 'test.yaml'
    p.write_text('simulation:\n  scenario_id: test\n')
    cfg = load_pipeline_config(str(p))
    assert isinstance(cfg, dict)
    assert cfg['simulation']['scenario_id'] == 'test'


# ---------------------------------------------------------------------------
# run_pipeline — structure
# ---------------------------------------------------------------------------

def test_run_pipeline_returns_expected_keys() -> None:
    result = run_pipeline(DEMO_YAML, grids=_demo_grids())
    assert 'summary' in result
    assert 'final_state' in result
    assert 'history' in result


def test_run_pipeline_summary_fields() -> None:
    result = run_pipeline(DEMO_YAML, grids=_demo_grids())
    assert result['summary']['scenario_id'] == 'modular_demo_v1'
    assert result['summary']['duration_s'] == 7776000


# ---------------------------------------------------------------------------
# run_pipeline — physical coherence
# ---------------------------------------------------------------------------

def test_run_pipeline_crop_biomass_increases() -> None:
    result = run_pipeline(DEMO_YAML, grids=_demo_grids())
    assert result['final_state']['crop']['biomass_kg_m2'] > 0.0


def test_run_pipeline_soil_water_in_physical_bounds() -> None:
    result = run_pipeline(DEMO_YAML, grids=_demo_grids())
    water = result['final_state']['soil']['water_mm']
    assert 0.0 < water < 300.0


def test_run_pipeline_animal_excretion_produced() -> None:
    # Grazing active J30–J60 in the 90-day scenario: excretion must be > 0
    result = run_pipeline(DEMO_YAML, grids=_demo_grids())
    assert result['final_state']['animal']['excretion_kg_ha'] >= 0.0
    # At least one history entry must be positive (during the grazing window)
    assert any(v > 0 for v in result['history']['animal.excretion_kg_ha'])


def test_run_pipeline_animal_absent_after_grazing_period() -> None:
    # Day 90 is after the grazing stop (J60): herd has left, excretion = 0
    result = run_pipeline(DEMO_YAML, grids=_demo_grids())
    assert result['final_state']['animal']['excretion_kg_ha'] == 0.0
    assert result['final_state']['animal']['weight_kg'] == 0.0


def test_run_pipeline_crop_rotation_occurs() -> None:
    # crop.changed = 1 at t=0 (start) and at day 45 (rotation to crop 2)
    result = run_pipeline(DEMO_YAML, grids=_demo_grids())
    changed_history = result['history']['crop.changed']
    assert changed_history[0] == 1          # first tick always changed
    assert any(v == 1 for v in changed_history[1:])  # rotation on day 3


def test_run_pipeline_history_has_entries() -> None:
    result = run_pipeline(DEMO_YAML, grids=_demo_grids())
    assert len(result['history']['crop.biomass_kg_m2']) > 0
    assert len(result['history']['soil.water_mm']) > 0


# ---------------------------------------------------------------------------
# run_pipeline — output file
# ---------------------------------------------------------------------------

def test_run_pipeline_writes_valid_json(tmp_path) -> None:
    output = str(tmp_path / 'result.json')
    run_pipeline(DEMO_YAML, grids=_demo_grids(), output_path=output)
    data = json.loads(Path(output).read_text())
    assert 'final_state' in data
    assert 'history' in data


def test_run_pipeline_creates_output_directory(tmp_path) -> None:
    output = str(tmp_path / 'subdir' / 'result.json')
    run_pipeline(DEMO_YAML, grids=_demo_grids(), output_path=output)
    assert Path(output).exists()


# ---------------------------------------------------------------------------
# run_pipeline — error handling
# ---------------------------------------------------------------------------

def test_run_pipeline_unknown_process_raises(tmp_path) -> None:
    p = tmp_path / 'bad.yaml'
    p.write_text("""\
simulation:
  scenario_id: test
  time:
    t0: "2026-01-01T00:00:00Z"
    dt_s: 86400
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
