"""Tests for PipelineExporter and the generic OutputsManager variant setup."""

import io
import json
from datetime import datetime, timezone

import numpy as np
import pytest

from pase.DATA_MANAGEMENT.OUTPUT.outputs_manager import OutputsManager
from pase.orchestration.exporter import PipelineExporter


def _make_om(tmp_path, monkeypatch):
    """An OutputsManager rooted under tmp_path (no writes into the repo)."""
    monkeypatch.setattr(OutputsManager, 'set_pase_root', lambda self: tmp_path)
    return OutputsManager('demo', 2026, 2026)


def _sample_result():
    return {
        'summary': {
            'scenario_id': 'demo',
            't0':          datetime(2026, 1, 1, tzinfo=timezone.utc),
            'duration_s':  86400,
        },
        'final_state': {'crop': {'biomass_kg_m2': 0.45}},
        'history': {
            'crop.biomass_kg_m2': [0.1, 0.2, np.float64(0.3)],
            'crop.lai_grid':      [np.array([[1.0, 2.0]]), np.array([[1.5, 2.5]])],
        },
    }


def _results_dir(variant_root):
    return variant_root / OutputsManager.SUBDIRS['results']


# --------------------------------------------------------------------------- #
# OutputsManager.setup_variant_from_inputs (generic core)
# --------------------------------------------------------------------------- #
def test_setup_variant_from_inputs_creates_layout(tmp_path, monkeypatch):
    om = _make_om(tmp_path, monkeypatch)
    root = om.setup_variant_from_inputs({'a': 1, 'b': 2})

    assert root == om.variant_root
    for sub in OutputsManager.SUBDIRS.values():
        assert (root / sub).is_dir()
    assert (root / OutputsManager.SUBDIRS['inputs'] / 'input_hash.txt').exists()
    assert om.variant in om.registry


def test_setup_variant_from_inputs_dedup(tmp_path, monkeypatch):
    om = _make_om(tmp_path, monkeypatch)
    first = om.setup_variant_from_inputs({'a': 1})
    again = om.setup_variant_from_inputs({'a': 1})        # identical hash
    other = om.setup_variant_from_inputs({'a': 2})        # different hash

    assert again == first                                 # reused
    assert other != first                                 # new variant


# --------------------------------------------------------------------------- #
# PipelineExporter
# --------------------------------------------------------------------------- #
def test_export_writes_result_files(tmp_path, monkeypatch):
    om = _make_om(tmp_path, monkeypatch)
    cfg = {'simulation': {'scenario_id': 'demo'}, 'workflow': {}}

    root = PipelineExporter(om).export(_sample_result(), scenario_config=cfg)
    results = _results_dir(root)

    summary = json.loads((results / 'summary.json').read_text())
    assert summary['scenario_id'] == 'demo'
    assert summary['t0'] == '2026-01-01T00:00:00+00:00'   # datetime serialized

    final_state = json.loads((results / 'final_state.json').read_text())
    assert final_state['crop']['biomass_kg_m2'] == 0.45

    # Resolved scenario stored for traceability.
    stored_cfg = json.loads(
        (root / OutputsManager.SUBDIRS['inputs'] / 'scenario_config.json').read_text()
    )
    assert stored_cfg == cfg


def test_export_splits_scalar_and_grid_history(tmp_path, monkeypatch):
    om = _make_om(tmp_path, monkeypatch)
    root = PipelineExporter(om).export(_sample_result())
    results = _results_dir(root)

    scalars = json.loads((results / 'history_scalars.json').read_text())
    assert scalars['crop.biomass_kg_m2'] == [0.1, 0.2, 0.3]   # numpy scalar coerced
    assert 'crop.lai_grid' not in scalars                     # grid routed away

    grid = np.load(io.BytesIO((results / 'history_crop.lai_grid.npy').read_bytes()))
    assert grid.shape == (2, 1, 2)
    np.testing.assert_allclose(grid[1], [[1.5, 2.5]])


def test_export_without_config_uses_summary_fingerprint(tmp_path, monkeypatch):
    om = _make_om(tmp_path, monkeypatch)
    root = PipelineExporter(om).export(_sample_result())   # no scenario_config

    assert (_results_dir(root) / 'summary.json').exists()
    # No scenario_config provided -> nothing stored under inputs beyond the hash.
    assert not (root / OutputsManager.SUBDIRS['inputs'] / 'scenario_config.json').exists()


def test_export_explicit_variant_name(tmp_path, monkeypatch):
    om = _make_om(tmp_path, monkeypatch)
    root = PipelineExporter(om).export(_sample_result(), variant='run_A')

    assert root.name == 'run_A'
    assert om.variant == 'run_A'
