from __future__ import annotations

import pytest

from pase.processes.spec import IOField, ProcessSpec
from pase.processes.registry import ProcessRegistry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _out(key, unit='kg'):
    return IOField(key, unit)


def _inp(key, unit='kg', aggregation=None, source='shared_state'):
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
    """register() stores a spec; get() retrieves it by process_id."""
    reg = ProcessRegistry()
    spec = _make_spec('crop.growth')
    reg.register(spec)
    assert reg.get('crop.growth') is spec


def test_register_duplicate_raises() -> None:
    """Registering a process_id a second time raises ValueError."""
    reg = ProcessRegistry()
    reg.register(_make_spec('crop.growth'))
    with pytest.raises(ValueError, match='already registered'):
        reg.register(_make_spec('crop.growth'))


def test_get_unknown_raises() -> None:
    """get() with an unknown process_id raises KeyError."""
    reg = ProcessRegistry()
    with pytest.raises(KeyError, match='Unknown process'):
        reg.get('plant.unknown')


def test_list_ids_preserves_insertion_order() -> None:
    """list_ids() returns process ids in insertion order."""
    reg = ProcessRegistry()
    reg.register(_make_spec('climate.forcing'))
    reg.register(_make_spec('crop.growth'))
    reg.register(_make_spec('soil.water'))
    assert reg.list_ids() == ['climate.forcing', 'crop.growth', 'soil.water']


def test_select_returns_specs_in_requested_order() -> None:
    """select() returns specs in the explicitly requested order, not insertion order."""
    reg = ProcessRegistry()
    s1 = _make_spec('climate.forcing')
    s2 = _make_spec('crop.growth')
    reg.register_many([s1, s2])
    assert reg.select(['crop.growth', 'climate.forcing']) == [s2, s1]


# ---------------------------------------------------------------------------
# validate_workflow — nominal
# ---------------------------------------------------------------------------

def test_validate_workflow_nominal_returns_sorted_list() -> None:
    """validate_workflow() returns specs in topological (dependency) order."""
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
    """A process reading its own previous output is not treated as a cycle."""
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
    """Duplicate process ids in the workflow list raise ValueError."""
    reg = ProcessRegistry()
    with pytest.raises(ValueError, match='Duplicate process id'):
        reg.validate_workflow([_make_spec('crop.growth'), _make_spec('crop.growth')])


def test_validate_workflow_detects_missing_input() -> None:
    """An input with no producing process and no external declaration raises ValueError."""
    spec = _make_spec('crop.growth', inputs=[_inp('climate.radiation', 'W/m^2')])
    reg = ProcessRegistry()
    with pytest.raises(ValueError, match='not produced'):
        reg.validate_workflow([spec])


def test_validate_workflow_detects_cycle() -> None:
    """A mutual dependency between two processes raises ValueError."""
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
    """A required_output not produced by any process raises ValueError."""
    reg = ProcessRegistry()
    with pytest.raises(ValueError, match='Required output'):
        reg.validate_workflow([_make_spec('crop.growth')],
                              required_outputs=['plant.missing'])


# ---------------------------------------------------------------------------
# validate_workflow — frequency rules
# ---------------------------------------------------------------------------

def test_validate_workflow_requires_aggregation_when_producer_finer() -> None:
    """A coarser consumer must declare aggregation= on inputs from a finer producer."""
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
    """A coarser consumer with aggregation= declared passes workflow validation."""
    s1 = _make_spec('climate.forcing', frequency='hourly',
                    outputs=[_out('climate.radiation', 'W/m^2')])
    s2 = _make_spec('crop.growth', frequency='daily',
                    inputs=[_inp('climate.radiation', 'W/m^2', aggregation='mean')],
                    outputs=[_out('crop.biomass', 'kg/m^2')])
    reg = ProcessRegistry()
    reg.validate_workflow([s1, s2])  # must not raise


def test_validate_workflow_rejects_non_divisible_aggregation_pair() -> None:
    """weekly -> monthly aggregation is rejected: 30 d is not a whole number of
    weeks, so the integer window (4) would silently drop the fractional tail."""
    s1 = _make_spec('management.idx', frequency='weekly',
                    outputs=[_out('management.idx_w', 'kg')])
    s2 = _make_spec('crop.month', frequency='monthly',
                    inputs=[_inp('management.idx_w', 'kg', aggregation='sum')],
                    outputs=[_out('crop.m_out', 'kg')])
    reg = ProcessRegistry()
    with pytest.raises(ValueError, match='integer multiple'):
        reg.validate_workflow([s1, s2])


def test_validate_workflow_warns_but_accepts_non_divisible_intensive_aggregation() -> None:
    """weekly -> monthly with an *intensive* aggregation (mean) is not rejected:
    the window is slightly short but the value stays approximate. It warns."""
    s1 = _make_spec('management.idx', frequency='weekly',
                    outputs=[_out('management.idx_w', 'kg')])
    s2 = _make_spec('crop.month', frequency='monthly',
                    inputs=[_inp('management.idx_w', 'kg', aggregation='mean')],
                    outputs=[_out('crop.m_out', 'kg')])
    reg = ProcessRegistry()
    with pytest.warns(UserWarning, match='intensive'):
        reg.validate_workflow([s1, s2])  # must not raise


def test_validate_workflow_accepts_divisible_aggregation_pair() -> None:
    """daily -> monthly aggregation is fine: 30 d is a whole number of days."""
    s1 = _make_spec('climate.forcing', frequency='daily',
                    outputs=[_out('climate.et0', 'mm')])
    s2 = _make_spec('crop.month', frequency='monthly',
                    inputs=[_inp('climate.et0', 'mm', aggregation='sum')],
                    outputs=[_out('crop.m_out', 'mm')])
    reg = ProcessRegistry()
    reg.validate_workflow([s1, s2])  # must not raise


def test_validate_workflow_allows_consumer_finer_than_producer() -> None:
    """A finer consumer reading a coarser producer requires no aggregation."""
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
    """Producer and consumer units that are dimensionally equivalent pass validation."""
    s1 = _make_spec('climate.forcing', outputs=[_out('climate.radiation', 'W/m^2')])
    # J/(s*m^2) is dimensionally identical to W/m^2
    s2 = _make_spec('crop.growth',
                    inputs=[_inp('climate.radiation', 'J/(s*m^2)')],
                    outputs=[_out('crop.biomass', 'kg/m^2')])
    reg = ProcessRegistry()
    reg.validate_workflow([s1, s2])  # must not raise


def test_validate_workflow_rejects_dimensionally_incompatible_units() -> None:
    """Producer and consumer units with incompatible dimensions raise ValueError."""
    s1 = _make_spec('climate.forcing', outputs=[_out('climate.radiation', 'W/m^2')])
    s2 = _make_spec('crop.growth',
                    inputs=[_inp('climate.radiation', 'kg')],  # wrong dimension
                    outputs=[_out('crop.biomass', 'kg/m^2')])
    reg = ProcessRegistry()
    with pytest.raises(ValueError, match='unit'):
        reg.validate_workflow([s1, s2])


def test_validate_workflow_accepts_integral_changing_dimension() -> None:
    """'integral' changes the consumer unit by multiplying by time, e.g. W/m^2 → J/m^2."""
    # 'integral' integrates a rate over time, so the consumer unit equals
    # producer_unit * second: W/m^2 integrated over a day is J/m^2.
    s1 = _make_spec('climate.forcing', frequency='hourly',
                    outputs=[_out('climate.radiation', 'W/m^2')])
    s2 = _make_spec('crop.growth', frequency='daily',
                    inputs=[_inp('climate.radiation', 'J/m^2', aggregation='integral')],
                    outputs=[_out('crop.biomass', 'kg/m^2')])
    reg = ProcessRegistry()
    reg.validate_workflow([s1, s2])  # must not raise


def test_validate_workflow_rejects_integral_without_time_dimension() -> None:
    """With aggregation='integral' the consumer unit must carry the extra time dimension."""
    # With 'integral' the consumer must carry the extra time dimension; declaring
    # the producer's own W/m^2 unit is therefore a mismatch.
    s1 = _make_spec('climate.forcing', frequency='hourly',
                    outputs=[_out('climate.radiation', 'W/m^2')])
    s2 = _make_spec('crop.growth', frequency='daily',
                    inputs=[_inp('climate.radiation', 'W/m^2', aggregation='integral')],
                    outputs=[_out('crop.biomass', 'kg/m^2')])
    reg = ProcessRegistry()
    with pytest.raises(ValueError, match='unit'):
        reg.validate_workflow([s1, s2])


# ---------------------------------------------------------------------------
# validate_workflow — external inputs
# ---------------------------------------------------------------------------

def test_validate_workflow_source_external_bypasses_dependency() -> None:
    """An input with source='external' is not required to be produced by another process."""
    spec = _make_spec('crop.growth',
                      inputs=[_inp('climate.radiation', 'W/m^2', source='external')])
    reg = ProcessRegistry()
    reg.validate_workflow([spec])  # must not raise


def test_validate_workflow_external_inputs_set_bypasses_dependency() -> None:
    """A key listed in external_inputs is not required to be produced by another process."""
    spec = _make_spec('crop.growth',
                      inputs=[_inp('climate.radiation', 'W/m^2')])
    reg = ProcessRegistry()
    reg.validate_workflow([spec],
                          external_inputs={'climate.radiation'})  # must not raise


def test_validate_workflow_collects_multiple_errors_before_raising() -> None:
    """Validation accumulates all errors and reports them together rather than stopping at the first."""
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
    """A process whose requires= dependency is present in the workflow passes validation."""
    s_et = ProcessSpec('et_penman', 'daily',
                       inputs=[],
                       outputs=[_out('crop.et_mm', 'mm')],
                       run=lambda i: {'crop.et_mm': 0.0},
                       requires=['lintul_biomass'])
    s_lintul = ProcessSpec('lintul_biomass', 'daily',
                           inputs=[],
                           outputs=[_out('crop.biomass', 'kg/m^2')],
                           run=lambda i: {'crop.biomass': 0.0})
    reg = ProcessRegistry()
    reg.validate_workflow([s_et, s_lintul])  # must not raise


def test_validate_workflow_requires_missing() -> None:
    """A process whose requires= dependency is absent raises ValueError."""
    s_et = ProcessSpec('et_penman', 'daily',
                       inputs=[],
                       outputs=[_out('crop.et_mm', 'mm')],
                       run=lambda i: {'crop.et_mm': 0.0},
                       requires=['lintul_biomass'])
    reg = ProcessRegistry()
    with pytest.raises(ValueError, match="requires 'lintul_biomass'"):
        reg.validate_workflow([s_et])


def test_validate_workflow_requires_multiple_missing() -> None:
    """All missing requires= dependencies are reported in the same error."""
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


def test_validate_workflow_requires_enforces_ordering() -> None:
    """requires= orders a process after its dependency even without a data link."""
    # No shared I/O between the two: without 'requires', the topological sort
    # would order them alphabetically (et_penman before lintul_biomass).
    s_et = ProcessSpec('et_penman', 'daily',
                       inputs=[],
                       outputs=[_out('crop.et_mm', 'mm')],
                       run=lambda i: {'crop.et_mm': 0.0},
                       requires=['lintul_biomass'])
    s_lintul = ProcessSpec('lintul_biomass', 'daily',
                           inputs=[],
                           outputs=[_out('crop.biomass', 'kg/m^2')],
                           run=lambda i: {'crop.biomass': 0.0})
    reg = ProcessRegistry()
    ordered = [s.id for s in reg.validate_workflow([s_et, s_lintul])]
    assert ordered.index('lintul_biomass') < ordered.index('et_penman')


def test_validate_workflow_requires_cycle_raises() -> None:
    """Two processes that require each other form a cycle and raise ValueError."""
    s_a = ProcessSpec('crop.a', 'daily',
                      inputs=[],
                      outputs=[_out('crop.a_out', '-')],
                      run=lambda i: {'crop.a_out': 0.0},
                      requires=['crop.b'])
    s_b = ProcessSpec('crop.b', 'daily',
                      inputs=[],
                      outputs=[_out('crop.b_out', '-')],
                      run=lambda i: {'crop.b_out': 0.0},
                      requires=['crop.a'])
    reg = ProcessRegistry()
    with pytest.raises(ValueError, match='cycle'):
        reg.validate_workflow([s_a, s_b])
