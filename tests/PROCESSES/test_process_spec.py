from __future__ import annotations

import pytest

from pase.processes.spec import IOField, ProcessSpec, FREQUENCY_TO_SECONDS, VALID_FREQUENCIES

# Test intent map (short descriptions):
# - test_iofield_defaults: checks default IOField attributes.
# - test_iofield_with_aggregation: checks aggregation attribute storage.
# - test_iofield_external_source: checks external source storage.
# - test_iofield_rejects_key_without_dot: checks namespaced key validation.
# - test_iofield_rejects_empty_key: checks empty key rejection.
# - test_iofield_rejects_unknown_source: checks source value validation.
# - test_iofield_rejects_empty_aggregation_string: checks aggregation string validation.
# - test_processspec_stores_fields: checks ProcessSpec stores constructor values.
# - test_processspec_metadata: checks metadata propagation.
# - test_processspec_repr: checks repr contains id and frequency.
# - test_processspec_rejects_invalid_frequency: checks frequency validation.
# - test_processspec_rejects_empty_process_id: checks process id validation.
# - test_processspec_rejects_non_callable_run: checks run callable validation.
# - test_processspec_rejects_empty_outputs: checks outputs non-empty validation.
# - test_processspec_rejects_output_without_canonical_prefix: checks output key namespace validation.
# - test_processspec_rejects_duplicate_output_keys: checks duplicate output key detection.
# - test_processspec_collects_all_errors_before_raising: checks multi-error aggregation in validation.
# - test_frequency_to_seconds_covers_all_valid_frequencies: checks mapping completeness for valid frequencies.
# - test_frequency_rank_order: checks expected fine-to-coarse frequency rank ordering.
# - test_processspec_description_stored: checks description is stored when provided.
# - test_processspec_description_default_empty: checks default description is an empty string.
# - test_processspec_rejects_non_string_description: checks description type validation.
# - test_processspec_requires_stored: checks requires list is stored.
# - test_processspec_requires_default_empty: checks default requires is an empty list.
# - test_processspec_rejects_requires_not_a_list: checks requires type validation.
# - test_processspec_rejects_requires_with_empty_string: checks requires element validation.


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _simple_output():
    return [IOField('crop.biomass', 'kg/m^2')]


def _simple_run(outputs):
    return lambda inputs: {f.key: 0.0 for f in outputs}


def _make_spec(**overrides):
    outputs = overrides.pop('outputs', _simple_output())
    defaults = dict(
        process_id='crop.growth',
        frequency='daily',
        inputs=[],
        outputs=outputs,
        run=_simple_run(outputs),
    )
    defaults.update(overrides)
    return ProcessSpec(**defaults)


# ---------------------------------------------------------------------------
# IOField
# ---------------------------------------------------------------------------

def test_iofield_defaults() -> None:
    f = IOField('climate.radiation', 'W/m^2')
    assert f.key == 'climate.radiation'
    assert f.unit == 'W/m^2'
    assert f.source == 'sharestate'
    assert f.aggregation is None


def test_iofield_with_aggregation() -> None:
    f = IOField('climate.precip_mm', 'mm', aggregation='sum')
    assert f.aggregation == 'sum'


def test_iofield_external_source() -> None:
    f = IOField('climate.radiation', 'W/m^2', source='external')
    assert f.source == 'external'


def test_iofield_rejects_key_without_dot() -> None:
    with pytest.raises(ValueError, match='namespaced'):
        IOField('climateradiation', 'W/m^2')


def test_iofield_rejects_empty_key() -> None:
    with pytest.raises(ValueError, match='namespaced'):
        IOField('', 'W/m^2')


def test_iofield_rejects_unknown_source() -> None:
    with pytest.raises(ValueError, match='source'):
        IOField('climate.radiation', 'W/m^2', source='unknown')


def test_iofield_rejects_empty_aggregation_string() -> None:
    with pytest.raises(ValueError, match='aggregation'):
        IOField('climate.radiation', 'W/m^2', aggregation='')


# ---------------------------------------------------------------------------
# ProcessSpec
# ---------------------------------------------------------------------------

def test_processspec_stores_fields() -> None:
    spec = _make_spec()
    assert spec.id == 'crop.growth'
    assert spec.frequency == 'daily'
    assert spec.inputs == []
    assert len(spec.outputs) == 1
    assert spec.metadata == {}


def test_processspec_metadata() -> None:
    spec = _make_spec(metadata={'version': '1.0'})
    assert spec.metadata['version'] == '1.0'


def test_processspec_repr() -> None:
    spec = _make_spec()
    assert 'crop.growth' in repr(spec)
    assert 'daily' in repr(spec)


def test_processspec_rejects_invalid_frequency() -> None:
    with pytest.raises(ValueError, match='frequency'):
        _make_spec(frequency='minutely')


def test_processspec_rejects_empty_process_id() -> None:
    with pytest.raises(ValueError, match='process_id'):
        _make_spec(process_id='')


def test_processspec_rejects_non_callable_run() -> None:
    with pytest.raises(ValueError, match='callable'):
        _make_spec(run='not_a_function')


def test_processspec_rejects_empty_outputs() -> None:
    with pytest.raises(ValueError, match='outputs'):
        _make_spec(outputs=[])


def test_processspec_rejects_output_without_canonical_prefix() -> None:
    with pytest.raises(ValueError, match='canonical category'):
        _make_spec(outputs=[IOField('unknown.var', 'kg')])


def test_processspec_rejects_duplicate_output_keys() -> None:
    with pytest.raises(ValueError, match='[Dd]uplicate'):
        _make_spec(outputs=[
            IOField('crop.biomass', 'kg/m^2'),
            IOField('crop.biomass', 'kg/m^2'),
        ])


def test_processspec_collects_all_errors_before_raising() -> None:
    with pytest.raises(ValueError) as exc:
        ProcessSpec(
            process_id='',
            frequency='bad_freq',
            inputs='not_a_list',
            outputs=[],
            run='not_callable',
        )
    msg = str(exc.value)
    # multiple errors collected: process_id, frequency, inputs, outputs, run
    assert 'error' in msg
    assert msg.count('  -') >= 3


# ---------------------------------------------------------------------------
# FREQUENCY_TO_SECONDS consistency
# ---------------------------------------------------------------------------

def test_frequency_to_seconds_covers_all_valid_frequencies() -> None:
    for freq in VALID_FREQUENCIES:
        assert freq in FREQUENCY_TO_SECONDS
        assert FREQUENCY_TO_SECONDS[freq] > 0


def test_frequency_rank_order() -> None:
    from pase.processes.spec import FREQUENCY_RANK
    assert FREQUENCY_RANK['quarter_hourly'] < FREQUENCY_RANK['hourly']
    assert FREQUENCY_RANK['hourly'] < FREQUENCY_RANK['daily']
    assert FREQUENCY_RANK['daily'] < FREQUENCY_RANK['weekly']
    assert FREQUENCY_RANK['weekly'] < FREQUENCY_RANK['monthly']


# ---------------------------------------------------------------------------
# ProcessSpec — description and requires
# ---------------------------------------------------------------------------

def test_processspec_description_stored() -> None:
    spec = _make_spec(description="Biomass growth via LINTUL-3")
    assert spec.description == "Biomass growth via LINTUL-3"


def test_processspec_description_default_empty() -> None:
    spec = _make_spec()
    assert spec.description == ""


def test_processspec_rejects_non_string_description() -> None:
    with pytest.raises(ValueError, match='description'):
        _make_spec(description=42)


def test_processspec_requires_stored() -> None:
    spec = _make_spec(requires=['et_penman'])
    assert spec.requires == ['et_penman']


def test_processspec_requires_default_empty() -> None:
    spec = _make_spec()
    assert spec.requires == []


def test_processspec_rejects_requires_not_a_list() -> None:
    with pytest.raises(ValueError, match='requires'):
        _make_spec(requires='et_penman')


def test_processspec_rejects_requires_with_empty_string() -> None:
    with pytest.raises(ValueError, match='requires'):
        _make_spec(requires=[''])
