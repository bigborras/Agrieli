from __future__ import annotations

import pytest

from pase.processes.spec import (IOField, ProcessSpec, frequency_period_s,
                                 valid_frequencies)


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
    """IOField defaults: source='shared_state', aggregation=None."""
    f = IOField('climate.radiation', 'W/m^2')
    assert f.key == 'climate.radiation'
    assert f.unit == 'W/m^2'
    assert f.source == 'shared_state'
    assert f.aggregation is None


def test_iofield_with_aggregation() -> None:
    """IOField stores the aggregation string when provided."""
    f = IOField('climate.precip_mm', 'mm', aggregation='sum')
    assert f.aggregation == 'sum'


def test_iofield_external_source() -> None:
    """IOField stores source='external' when explicitly set."""
    f = IOField('climate.radiation', 'W/m^2', source='external')
    assert f.source == 'external'


def test_iofield_allows_optional_with_aggregation() -> None:
    """optional and aggregation can be combined (e.g. an optional aggregated input)."""
    f = IOField('management.irrigation_mm', 'mm', aggregation='sum',
                optional=True, default=0.0)
    assert f.optional is True
    assert f.aggregation == 'sum'
    assert f.default == 0.0


def test_iofield_rejects_key_without_dot() -> None:
    """An IOField key without a namespace dot raises ValueError."""
    with pytest.raises(ValueError, match='namespaced'):
        IOField('climateradiation', 'W/m^2')


def test_iofield_rejects_empty_key() -> None:
    """An empty IOField key raises ValueError."""
    with pytest.raises(ValueError, match='namespaced'):
        IOField('', 'W/m^2')


def test_iofield_rejects_unknown_source() -> None:
    """An unrecognised source string raises ValueError."""
    with pytest.raises(ValueError, match='source'):
        IOField('climate.radiation', 'W/m^2', source='unknown')


def test_iofield_rejects_empty_aggregation_string() -> None:
    """An empty aggregation string raises ValueError."""
    with pytest.raises(ValueError, match='aggregation'):
        IOField('climate.radiation', 'W/m^2', aggregation='')


# ---------------------------------------------------------------------------
# ProcessSpec
# ---------------------------------------------------------------------------

def test_processspec_stores_fields() -> None:
    """ProcessSpec stores all constructor fields and defaults metadata to {}."""
    spec = _make_spec()
    assert spec.id == 'crop.growth'
    assert spec.frequency == 'daily'
    assert spec.inputs == []
    assert len(spec.outputs) == 1
    assert spec.metadata == {}


def test_processspec_metadata() -> None:
    """ProcessSpec stores arbitrary metadata passed at construction."""
    spec = _make_spec(metadata={'version': '1.0'})
    assert spec.metadata['version'] == '1.0'


def test_processspec_repr() -> None:
    """repr(ProcessSpec) contains the process_id and frequency."""
    spec = _make_spec()
    assert 'crop.growth' in repr(spec)
    assert 'daily' in repr(spec)


def test_processspec_rejects_invalid_frequency() -> None:
    """An unrecognised frequency string raises ValueError."""
    with pytest.raises(ValueError, match='frequency'):
        _make_spec(frequency='minutely')


def test_processspec_rejects_empty_process_id() -> None:
    """An empty process_id raises ValueError."""
    with pytest.raises(ValueError, match='process_id'):
        _make_spec(process_id='')


def test_processspec_rejects_non_callable_run() -> None:
    """A non-callable run argument raises ValueError."""
    with pytest.raises(ValueError, match='callable'):
        _make_spec(run='not_a_function')


def test_processspec_rejects_empty_outputs() -> None:
    """An empty outputs list raises ValueError."""
    with pytest.raises(ValueError, match='outputs'):
        _make_spec(outputs=[])


def test_processspec_rejects_output_without_canonical_prefix() -> None:
    """An output key whose prefix is not a canonical category raises ValueError."""
    with pytest.raises(ValueError, match='canonical category'):
        _make_spec(outputs=[IOField('unknown.var', 'kg')])


def test_processspec_rejects_duplicate_output_keys() -> None:
    """Duplicate keys in the outputs list raise ValueError."""
    with pytest.raises(ValueError, match='[Dd]uplicate'):
        _make_spec(outputs=[
            IOField('crop.biomass', 'kg/m^2'),
            IOField('crop.biomass', 'kg/m^2'),
        ])


def test_processspec_collects_all_errors_before_raising() -> None:
    """ProcessSpec collects all validation errors and reports them together."""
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
# Frequency registry
# ---------------------------------------------------------------------------

def test_frequency_period_positive_for_every_valid_frequency() -> None:
    """Every registered frequency has a positive period in seconds."""
    for freq in valid_frequencies():
        assert frequency_period_s(freq) > 0


def test_valid_frequencies_ordered_finest_to_coarsest() -> None:
    """valid_frequencies() is ordered by increasing period (finest first)."""
    periods = [frequency_period_s(f) for f in valid_frequencies()]
    assert periods == sorted(periods)
    assert valid_frequencies()[0] == 'quarter_hourly'
    assert valid_frequencies()[-1] == 'monthly'


def test_frequency_period_s_unknown_raises() -> None:
    """An unknown frequency name raises ValueError listing the valid names."""
    with pytest.raises(ValueError, match='Unknown frequency'):
        frequency_period_s('yearly')


def _register_temp_frequency(name, period_s):
    """Register a frequency and return a callable that removes it again."""
    from pase.processes.spec import register_frequency, _FREQUENCY_TO_SECONDS
    register_frequency(name, period_s)
    return lambda: _FREQUENCY_TO_SECONDS.pop(name, None)


def test_register_frequency_makes_it_usable() -> None:
    """A registered frequency is valid, has its period, and ranks by period."""
    cleanup = _register_temp_frequency('decadal', 864000)  # 10 days
    try:
        assert frequency_period_s('decadal') == 864000
        # ranks between weekly (604800) and monthly (2592000)
        order = list(valid_frequencies())
        assert order.index('weekly') < order.index('decadal') < order.index('monthly')
        # a ProcessSpec can now declare it without error
        spec = ProcessSpec('soil.slow', 'decadal', [],
                           [IOField('soil.x', '-')], lambda i: {'soil.x': 0.0})
        assert spec.frequency == 'decadal'
    finally:
        cleanup()
    assert 'decadal' not in valid_frequencies()


def test_register_frequency_rejects_duplicate_and_invalid_period() -> None:
    """Re-registering a name or passing a non-positive period raises ValueError."""
    from pase.processes.spec import register_frequency
    with pytest.raises(ValueError, match='already registered'):
        register_frequency('daily', 86400)
    with pytest.raises(ValueError, match='positive integer'):
        register_frequency('bad_freq', 0)


# ---------------------------------------------------------------------------
# ProcessSpec — description and requires
# ---------------------------------------------------------------------------

def test_processspec_description_stored() -> None:
    """ProcessSpec stores the description string passed at construction."""
    spec = _make_spec(description="Biomass growth via LINTUL-3")
    assert spec.description == "Biomass growth via LINTUL-3"


def test_processspec_description_default_empty() -> None:
    """ProcessSpec.description defaults to an empty string."""
    spec = _make_spec()
    assert spec.description == ""


def test_processspec_rejects_non_string_description() -> None:
    """A non-string description raises ValueError."""
    with pytest.raises(ValueError, match='description'):
        _make_spec(description=42)


def test_processspec_requires_stored() -> None:
    """ProcessSpec stores the requires list passed at construction."""
    spec = _make_spec(requires=['et_penman'])
    assert spec.requires == ['et_penman']


def test_processspec_requires_default_empty() -> None:
    """ProcessSpec.requires defaults to an empty list."""
    spec = _make_spec()
    assert spec.requires == []


def test_processspec_rejects_requires_not_a_list() -> None:
    """A non-list requires argument raises ValueError."""
    with pytest.raises(ValueError, match='requires'):
        _make_spec(requires='et_penman')


def test_processspec_rejects_requires_with_empty_string() -> None:
    """An empty string inside the requires list raises ValueError."""
    with pytest.raises(ValueError, match='requires'):
        _make_spec(requires=[''])


# ---------------------------------------------------------------------------
# IOField — alias
# ---------------------------------------------------------------------------

def test_iofield_alias_defaults_to_none() -> None:
    """IOField.alias defaults to None."""
    assert IOField('climate.temperature_c', 'degC').alias is None


def test_iofield_stores_alias() -> None:
    """IOField stores the alias string when provided."""
    f = IOField('climate.temperature_c', 'degC', aggregation='mean', alias='climate.tmean')
    assert f.alias == 'climate.tmean'


def test_iofield_rejects_empty_alias() -> None:
    """An empty alias string raises ValueError."""
    with pytest.raises(ValueError, match='alias'):
        IOField('climate.temperature_c', 'degC', alias='')


# ---------------------------------------------------------------------------
# ProcessSpec — duplicate input identifiers
# ---------------------------------------------------------------------------

def test_processspec_rejects_duplicate_input_keys() -> None:
    """Two inputs with the same key (and no alias) raise ValueError."""
    with pytest.raises(ValueError, match='[Dd]uplicate input'):
        _make_spec(inputs=[
            IOField('climate.temperature_c', 'degC'),
            IOField('climate.temperature_c', 'degC'),
        ])


def test_processspec_allows_same_key_with_distinct_aliases() -> None:
    """The same input key is allowed twice when each occurrence has a distinct alias."""
    spec = _make_spec(inputs=[
        IOField('climate.temperature_c', 'degC', aggregation='mean', alias='climate.tmean'),
        IOField('climate.temperature_c', 'degC', aggregation='max',  alias='climate.tmax'),
    ])
    assert len(spec.inputs) == 2


def test_processspec_rejects_duplicate_aliases() -> None:
    """Two inputs with distinct keys but the same alias raise ValueError."""
    with pytest.raises(ValueError, match='[Dd]uplicate input'):
        _make_spec(inputs=[
            IOField('climate.temperature_c', 'degC', aggregation='mean', alias='climate.t'),
            IOField('climate.radiation_w_m2', 'W/m^2', aggregation='mean', alias='climate.t'),
        ])


# ---------------------------------------------------------------------------
# IOField — kind / grid_key / source
# ---------------------------------------------------------------------------

def test_iofield_grid_requires_grid_key() -> None:
    """kind='grid' without grid_key raises ValueError."""
    with pytest.raises(ValueError, match='grid_key'):
        IOField('crop.biomass', 'kg/m^2', kind='grid')


def test_iofield_scalar_rejects_grid_key() -> None:
    """kind='scalar' with a grid_key raises ValueError."""
    with pytest.raises(ValueError, match='grid_key'):
        IOField('crop.biomass', 'kg/m^2', kind='scalar', grid_key='crop')


def test_iofield_rejects_invalid_kind() -> None:
    """An unrecognised kind value raises ValueError."""
    with pytest.raises(ValueError, match='kind'):
        IOField('crop.biomass', 'kg/m^2', kind='matrix')


def test_iofield_grid_with_grid_key_is_stored() -> None:
    """IOField stores kind='grid' and grid_key when both are provided."""
    f = IOField('crop.biomass', 'kg/m^2', kind='grid', grid_key='crop')
    assert f.kind == 'grid'
    assert f.grid_key == 'crop'


def test_iofield_optional_and_default_are_stored() -> None:
    """IOField stores optional=True and the default value."""
    f = IOField('crop.x', '-', optional=True, default=1.5)
    assert f.optional is True
    assert f.default == 1.5


def test_iofield_source_time_is_stored() -> None:
    """IOField stores source='time'."""
    f = IOField('time.t', 's', source='time')
    assert f.source == 'time'
