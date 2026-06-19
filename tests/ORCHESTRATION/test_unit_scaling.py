"""Multiplicative unit scaling between producer and consumer fields.

Covers the helper (pase.shared_state.unit_conversion_factor), the affine-unit
rejection at validation, and end-to-end scaling through the orchestrator.
"""

from __future__ import annotations

import warnings
from datetime import datetime, timezone

import numpy as np
import pytest

from pase.processes.spec import IOField, ProcessSpec
from pase.processes.registry import ProcessRegistry
from pase.shared_state import SharedState, unit_conversion_factor
from pase.orchestration.orchestrator import Orchestrator

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _build_ss(dt_s, *categories):
    data = {
        'meta': {'scenario_id': 'test', 'time_base': 'UTC', 'units': {}, 'grids': {}},
        'time': {'t0': T0, 't': 0, 'dt_s': dt_s},
    }
    for cat in categories:
        data[cat] = {'state': {}, 'history': {}, 'units': {}}
    return SharedState(data)


def _registry(*specs):
    reg = ProcessRegistry()
    reg.register_many(list(specs))
    return reg


# --------------------------------------------------------------------------- #
# unit_conversion_factor
# --------------------------------------------------------------------------- #
def test_factor_multiplicative():
    assert unit_conversion_factor('kg/m^2', 'g/m^2') == 1000.0
    assert unit_conversion_factor('mm', 'm') == pytest.approx(0.001)
    assert unit_conversion_factor('(W/m^2) * second', 'MJ/m^2') == pytest.approx(1e-6)


def test_factor_identity_and_dimensionless():
    assert unit_conversion_factor('kg', 'kg') == 1.0
    assert unit_conversion_factor('-', '1') == 1.0


def test_factor_rejects_affine():
    with pytest.raises(ValueError, match='affine'):
        unit_conversion_factor('degC', 'kelvin')


def test_factor_rejects_incompatible():
    with pytest.raises(ValueError):
        unit_conversion_factor('kg', 'm')


# --------------------------------------------------------------------------- #
# _apply_scale (numeric-only)
# --------------------------------------------------------------------------- #
def test_apply_scale_array_and_passthrough():
    np.testing.assert_allclose(
        Orchestrator._apply_scale(np.array([1.0, 2.0]), 1000.0), [1000.0, 2000.0]
    )
    assert Orchestrator._apply_scale(None, 1000.0) is None
    assert Orchestrator._apply_scale('crop_A', 1000.0) == 'crop_A'


# --------------------------------------------------------------------------- #
# End-to-end through the orchestrator
# --------------------------------------------------------------------------- #
def test_scaling_applied_between_producer_and_consumer():
    received = []
    producer = ProcessSpec(
        process_id='soil.src', frequency='hourly', inputs=[],
        outputs=[IOField('soil.mass', 'kg/m^2')],
        run=lambda i: {'soil.mass': 0.5},
    )
    consumer = ProcessSpec(
        process_id='crop.sink', frequency='hourly',
        inputs=[IOField('soil.mass', 'g/m^2')],        # different unit -> x1000
        outputs=[IOField('crop.seen', 'g/m^2')],
        run=lambda i: received.append(i['soil.mass']) or {'crop.seen': i['soil.mass']},
    )
    Orchestrator(_registry(producer, consumer)).run(
        _build_ss(3600, 'soil', 'crop'), [producer, consumer], duration_s=3600,
    )
    assert received == [500.0]


def test_no_scaling_when_units_match():
    received = []
    producer = ProcessSpec(
        process_id='soil.src', frequency='hourly', inputs=[],
        outputs=[IOField('soil.mass', 'kg/m^2')],
        run=lambda i: {'soil.mass': 0.5},
    )
    consumer = ProcessSpec(
        process_id='crop.sink', frequency='hourly',
        inputs=[IOField('soil.mass', 'kg/m^2')],       # same unit -> unchanged
        outputs=[IOField('crop.seen', 'kg/m^2')],
        run=lambda i: received.append(i['soil.mass']) or {'crop.seen': i['soil.mass']},
    )
    Orchestrator(_registry(producer, consumer)).run(
        _build_ss(3600, 'soil', 'crop'), [producer, consumer], duration_s=3600,
    )
    assert received == [0.5]


def test_scaling_combines_with_integral():
    received = []
    producer = ProcessSpec(
        process_id='climate.rate', frequency='quarter_hourly', inputs=[],
        outputs=[IOField('climate.flux', 'W/m^2')],
        run=lambda i: {'climate.flux': 2.0},
    )
    consumer = ProcessSpec(
        process_id='crop.energy', frequency='daily',
        inputs=[IOField('climate.flux', 'MJ/m^2', aggregation='integral')],
        outputs=[IOField('crop.acc', 'MJ/m^2')],
        run=lambda i: received.append(i['climate.flux']) or {'crop.acc': i['climate.flux']},
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')                # first-tick partial window
        Orchestrator(_registry(producer, consumer)).run(
            _build_ss(900, 'climate', 'crop'),
            [producer, consumer], duration_s=2 * 86400,
        )
    # Full-window day: 96 samples * 2 W/m^2 * 900 s = 172800 J/m^2 = 0.1728 MJ/m^2.
    assert received[-1] == pytest.approx(0.1728)


def test_validate_workflow_rejects_affine_edge():
    producer = ProcessSpec(
        process_id='climate.src', frequency='hourly', inputs=[],
        outputs=[IOField('climate.temp', 'degC')], run=lambda i: {'climate.temp': 20.0},
    )
    consumer = ProcessSpec(
        process_id='crop.use', frequency='hourly',
        inputs=[IOField('climate.temp', 'kelvin')],    # affine -> rejected
        outputs=[IOField('crop.x', '-')], run=lambda i: {'crop.x': 1.0},
    )
    with pytest.raises(ValueError, match='multiplicative'):
        _registry(producer, consumer).validate_workflow(
            [producer, consumer], required_outputs=[], external_inputs=set(),
        )
