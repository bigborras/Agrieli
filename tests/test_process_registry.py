from __future__ import annotations

import pytest

from pase.processes.spec import IOField, ProcessSpec
from pase.processes.registry import ProcessRegistry

# Test intent map (short descriptions):
# - test_register_and_get: checks single registration and retrieval by id.
# - test_register_duplicate_raises: checks duplicate process id rejection at registration.
# - test_get_unknown_raises: checks unknown id retrieval error.
# - test_list_ids_preserves_insertion_order: checks registration order preservation.
# - test_select_returns_specs_in_requested_order: checks selection order follows requested ids.
# - test_validate_workflow_nominal_returns_sorted_list: checks valid workflow topological output order.
# - test_validate_workflow_self_reference_is_not_a_cycle: checks self-dependency is allowed.
# - test_validate_workflow_detects_duplicate_process_id: checks duplicate ids in workflow validation.
# - test_validate_workflow_detects_missing_input: checks missing producer detection.
# - test_validate_workflow_detects_cycle: checks cycle detection in dependencies.
# - test_validate_workflow_detects_missing_required_output: checks required output presence validation.
# - test_validate_workflow_requires_aggregation_when_producer_finer: checks aggregation requirement for finer producer.
# - test_validate_workflow_accepts_aggregation_when_producer_finer: checks valid finer->coarser aggregation path.
# - test_validate_workflow_allows_consumer_finer_than_producer: checks finer consumer can read last slower producer value.
# - test_validate_workflow_accepts_dimensionally_compatible_units: checks unit dimensional compatibility acceptance.
# - test_validate_workflow_rejects_dimensionally_incompatible_units: checks unit dimensional mismatch rejection.
# - test_validate_workflow_source_external_bypasses_dependency: checks source='external' bypasses producer requirement.
# - test_validate_workflow_external_inputs_set_bypasses_dependency: checks external_inputs bypasses producer requirement.
# - test_validate_workflow_collects_multiple_errors_before_raising: checks multi-error reporting in one exception.
# - test_validate_workflow_requires_satisfied: checks no error when required process is present.
# - test_validate_workflow_requires_missing: checks error when required process is absent.
# - test_validate_workflow_requires_multiple_missing: checks all missing requirements reported at once.


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _out(key, unit='kg'):
    return IOField(key, unit)


def _inp(key, unit='kg', aggregation=None, source='sharestate'):
    return IOField(key, unit, aggregation=aggregation, source=source)


def _make_spec(process_id, frequency='daily', inputs=None, outputs=None):
    cat = process_id.split('.')[0]
    var = process_id.split('.')[1]
    outs = outputs or [_out(f'{cat}.{var}_out')]
    return ProcessSpec(
        process_id=process_id,
        frequency=frequency,
        inputs=inputs or [],
        outputs=outs,
        run=lambda i: {f.key: 0.0 for f in outs},
    )


# ---------------------------------------------------------------------------
# CRUD
# ---------------------------------------------------------------------------

def test_register_and_get() -> None:
    reg = ProcessRegistry()
    spec = _make_spec('crop.growth')
    reg.register(spec)
    assert reg.get('crop.growth') is spec


def test_register_duplicate_raises() -> None:
    reg = ProcessRegistry()
    reg.register(_make_spec('crop.growth'))
    with pytest.raises(ValueError, match='already registered'):
        reg.register(_make_spec('crop.growth'))


def test_get_unknown_raises() -> None:
    reg = ProcessRegistry()
    with pytest.raises(KeyError, match='Unknown process'):
        reg.get('plant.unknown')


def test_list_ids_preserves_insertion_order() -> None:
    reg = ProcessRegistry()
    reg.register(_make_spec('climate.forcing'))
    reg.register(_make_spec('crop.growth'))
    reg.register(_make_spec('soil.water'))
    assert reg.list_ids() == ['climate.forcing', 'crop.growth', 'soil.water']


def test_select_returns_specs_in_requested_order() -> None:
    reg = ProcessRegistry()
    s1 = _make_spec('climate.forcing')
    s2 = _make_spec('crop.growth')
    reg.register_many([s1, s2])
    assert reg.select(['crop.growth', 'climate.forcing']) == [s2, s1]


# ---------------------------------------------------------------------------
# validate_workflow — nominal
# ---------------------------------------------------------------------------

def test_validate_workflow_nominal_returns_sorted_list() -> None:
    s_climate = _make_spec('climate.forcing',
                           outputs=[_out('climate.radiation', 'W/m^2')])
    s_plant = _make_spec('crop.growth',
                         inputs=[_inp('climate.radiation', 'W/m^2')],
                         outputs=[_out('crop.biomass', 'kg/m^2')])
    reg = ProcessRegistry()
    reg.register_many([s_climate, s_plant])
    ordered = reg.validate_workflow([s_climate, s_plant],
                                    required_outputs=['crop.biomass'])
    assert [s.id for s in ordered] == ['climate.forcing', 'crop.growth']


def test_validate_workflow_self_reference_is_not_a_cycle() -> None:
    outs = [_out('crop.biomass', 'kg/m^2')]
    spec = ProcessSpec('crop.growth', 'daily',
                       inputs=[_inp('crop.biomass', 'kg/m^2')],
                       outputs=outs,
                       run=lambda i: {'crop.biomass': 0.0})
    reg = ProcessRegistry()
    reg.validate_workflow([spec])  # must not raise


# ---------------------------------------------------------------------------
# validate_workflow — errors
# ---------------------------------------------------------------------------

def test_validate_workflow_detects_duplicate_process_id() -> None:
    reg = ProcessRegistry()
    with pytest.raises(ValueError, match='Duplicate process id'):
        reg.validate_workflow([_make_spec('crop.growth'), _make_spec('crop.growth')])


def test_validate_workflow_detects_missing_input() -> None:
    spec = _make_spec('crop.growth', inputs=[_inp('climate.radiation', 'W/m^2')])
    reg = ProcessRegistry()
    with pytest.raises(ValueError, match='not produced'):
        reg.validate_workflow([spec])


def test_validate_workflow_detects_cycle() -> None:
    s1 = ProcessSpec('crop.growth', 'daily',
                     inputs=[_inp('soil.water', 'mm')],
                     outputs=[_out('crop.biomass', 'kg/m^2')],
                     run=lambda i: {'crop.biomass': 0.0})
    s2 = ProcessSpec('soil.water_balance', 'daily',
                     inputs=[_inp('crop.biomass', 'kg/m^2')],
                     outputs=[_out('soil.water', 'mm')],
                     run=lambda i: {'soil.water': 0.0})
    reg = ProcessRegistry()
    with pytest.raises(ValueError, match='[Cc]ycle'):
        reg.validate_workflow([s1, s2])


def test_validate_workflow_detects_missing_required_output() -> None:
    reg = ProcessRegistry()
    with pytest.raises(ValueError, match='Required output'):
        reg.validate_workflow([_make_spec('crop.growth')],
                              required_outputs=['plant.missing'])


# ---------------------------------------------------------------------------
# validate_workflow — frequency rules
# ---------------------------------------------------------------------------

def test_validate_workflow_requires_aggregation_when_producer_finer() -> None:
    s1 = _make_spec('climate.forcing', frequency='hourly',
                    outputs=[_out('climate.radiation', 'W/m^2')])
    s2 = _make_spec('crop.growth', frequency='daily',
                    # no aggregation declared — should fail
                    inputs=[_inp('climate.radiation', 'W/m^2')],
                    outputs=[_out('crop.biomass', 'kg/m^2')])
    reg = ProcessRegistry()
    with pytest.raises(ValueError, match='aggregation'):
        reg.validate_workflow([s1, s2])


def test_validate_workflow_accepts_aggregation_when_producer_finer() -> None:
    s1 = _make_spec('climate.forcing', frequency='hourly',
                    outputs=[_out('climate.radiation', 'W/m^2')])
    s2 = _make_spec('crop.growth', frequency='daily',
                    inputs=[_inp('climate.radiation', 'W/m^2', aggregation='mean')],
                    outputs=[_out('crop.biomass', 'kg/m^2')])
    reg = ProcessRegistry()
    reg.validate_workflow([s1, s2])  # must not raise


def test_validate_workflow_allows_consumer_finer_than_producer() -> None:
    s1 = _make_spec('crop.growth', frequency='daily',
                    outputs=[_out('crop.biomass', 'kg/m^2')])
    s2 = _make_spec('animal.herd', frequency='hourly',
                    inputs=[_inp('crop.biomass', 'kg/m^2')],
                    outputs=[_out('animal.weight', 'kg')])
    reg = ProcessRegistry()
    reg.validate_workflow([s1, s2])  # must not raise


# ---------------------------------------------------------------------------
# validate_workflow — unit rules
# ---------------------------------------------------------------------------

def test_validate_workflow_accepts_dimensionally_compatible_units() -> None:
    s1 = _make_spec('climate.forcing', outputs=[_out('climate.radiation', 'W/m^2')])
    # J/(s*m^2) is dimensionally identical to W/m^2
    s2 = _make_spec('crop.growth',
                    inputs=[_inp('climate.radiation', 'J/(s*m^2)')],
                    outputs=[_out('crop.biomass', 'kg/m^2')])
    reg = ProcessRegistry()
    reg.validate_workflow([s1, s2])  # must not raise


def test_validate_workflow_rejects_dimensionally_incompatible_units() -> None:
    s1 = _make_spec('climate.forcing', outputs=[_out('climate.radiation', 'W/m^2')])
    s2 = _make_spec('crop.growth',
                    inputs=[_inp('climate.radiation', 'kg')],  # wrong dimension
                    outputs=[_out('crop.biomass', 'kg/m^2')])
    reg = ProcessRegistry()
    with pytest.raises(ValueError, match='unit'):
        reg.validate_workflow([s1, s2])


# ---------------------------------------------------------------------------
# validate_workflow — external inputs
# ---------------------------------------------------------------------------

def test_validate_workflow_source_external_bypasses_dependency() -> None:
    spec = _make_spec('crop.growth',
                      inputs=[_inp('climate.radiation', 'W/m^2', source='external')])
    reg = ProcessRegistry()
    reg.validate_workflow([spec])  # must not raise


def test_validate_workflow_external_inputs_set_bypasses_dependency() -> None:
    spec = _make_spec('crop.growth',
                      inputs=[_inp('climate.radiation', 'W/m^2')])
    reg = ProcessRegistry()
    reg.validate_workflow([spec],
                          external_inputs={'climate.radiation'})  # must not raise


def test_validate_workflow_collects_multiple_errors_before_raising() -> None:
    s = _make_spec('crop.growth',
                   inputs=[_inp('climate.radiation', 'W/m^2'),
                           _inp('soil.water', 'mm')],
                   outputs=[_out('crop.biomass', 'kg/m^2')])
    reg = ProcessRegistry()
    with pytest.raises(ValueError) as exc:
        reg.validate_workflow([s], required_outputs=['animal.weight'])
    msg = str(exc.value)
    assert msg.count('  -') >= 3  # at least 3 errors collected


# ---------------------------------------------------------------------------
# validate_workflow — requires constraints
# ---------------------------------------------------------------------------

def test_validate_workflow_requires_satisfied() -> None:
    s_et = ProcessSpec('et_penman', 'daily',
                       inputs=[],
                       outputs=[_out('crop.et_mm', 'mm')],
                       run=lambda i: {'crop.et_mm': 0.0},
                       requires=['lintul_biomass'])
    s_lintul = _make_spec('crop.growth',
                          outputs=[_out('crop.biomass', 'kg/m^2')])
    # rename lintul_biomass to match the requires target
    s_lintul = ProcessSpec('lintul_biomass', 'daily',
                           inputs=[],
                           outputs=[_out('crop.biomass', 'kg/m^2')],
                           run=lambda i: {'crop.biomass': 0.0})
    reg = ProcessRegistry()
    reg.validate_workflow([s_et, s_lintul])  # must not raise


def test_validate_workflow_requires_missing() -> None:
    s_et = ProcessSpec('et_penman', 'daily',
                       inputs=[],
                       outputs=[_out('crop.et_mm', 'mm')],
                       run=lambda i: {'crop.et_mm': 0.0},
                       requires=['lintul_biomass'])
    reg = ProcessRegistry()
    with pytest.raises(ValueError, match="requires 'lintul_biomass'"):
        reg.validate_workflow([s_et])


def test_validate_workflow_requires_multiple_missing() -> None:
    s = ProcessSpec('crop.reporter', 'daily',
                    inputs=[],
                    outputs=[_out('crop.report', '-')],
                    run=lambda i: {'crop.report': 0.0},
                    requires=['lintul_biomass', 'et_penman'])
    reg = ProcessRegistry()
    with pytest.raises(ValueError) as exc:
        reg.validate_workflow([s])
    msg = str(exc.value)
    assert 'lintul_biomass' in msg
    assert 'et_penman' in msg
