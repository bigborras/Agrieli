#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
# Author : Nicolas De Cock (nicolas.decock1@gmail.com)
# This file is part of the PASE software, and is distributed under the MIT license.

"""
Process specification: IOField and ProcessSpec.

IOField describes one input or output variable of a process.
ProcessSpec is the executable contract of a process.

run(inputs) convention:
  - inputs : dict {key: value} containing only the resolved values for declared inputs.
  - returns: dict {key: value} with exactly the keys declared in outputs.
  The orchestrator validates the correspondence before writing to SharedState.
"""

import re
from numbers import Integral

from pase.shared_state import is_valid_category, category_names, format_error_list


_ID_RE = re.compile(r'^[A-Za-z][A-Za-z0-9_.-]*$')

# Period in seconds for each registered frequency (monthly = 30 days by
# convention). This mapping is the single source of truth for frequencies: the
# set of valid names is its keys, and the ordering ("rank") used to tell a finer
# frequency from a coarser one is derived from the values — a shorter period is
# finer. Integrators add a frequency at import time with register_frequency();
# do not mutate this dict directly.
_FREQUENCY_TO_SECONDS = {
    'quarter_hourly':   900,
    'hourly':          3600,
    'daily':          86400,
    'weekly':        604800,
    'monthly':      2592000,
}


def register_frequency(name, period_s):
    """Register a new execution frequency usable as ProcessSpec.frequency.

    name     : frequency identifier (e.g. 'decadal').
    period_s : period in seconds (positive integer). It also defines the
               ordering: a shorter period is treated as a finer frequency.
    Raises ValueError if the name is already registered or period_s is invalid.
    """
    if name in _FREQUENCY_TO_SECONDS:
        raise ValueError(f"Frequency '{name}' is already registered")
    if not isinstance(period_s, Integral) or period_s <= 0:
        raise ValueError(
            f"Frequency '{name}': period_s must be a positive integer, "
            f"got {period_s!r}"
        )
    _FREQUENCY_TO_SECONDS[name] = int(period_s)


def is_valid_frequency(name):
    """True if ``name`` is a registered frequency."""
    return name in _FREQUENCY_TO_SECONDS


def valid_frequencies():
    """Registered frequency names, ordered from finest to coarsest."""
    return tuple(sorted(_FREQUENCY_TO_SECONDS, key=_FREQUENCY_TO_SECONDS.get))


def frequency_period_s(name):
    """Period in seconds for a registered frequency.

    Raises ValueError (listing the valid names) if ``name`` is unknown.
    """
    try:
        return _FREQUENCY_TO_SECONDS[name]
    except KeyError:
        raise ValueError(
            f"Unknown frequency '{name}'. Valid values: {list(valid_frequencies())}"
        ) from None


def is_total_order(process_ids, explicit_order):
    """True if ``explicit_order`` lists every id in ``process_ids``.

    A total explicit order means the modeller fully specifies the intra-tick
    sequence, switching both the registry and the scheduler to manual ordering:
    the topological sort / cycle detection and the same-frequency inversion guard
    are relaxed, and the order is executed verbatim. Single source of truth for
    that predicate, shared by ProcessRegistry.validate_workflow and
    WorkflowScheduler so the two never disagree.
    """
    explicit = set(explicit_order or [])
    return bool(explicit) and set(process_ids) <= explicit


VALID_SOURCES = ('shared_state', 'external', 'time')

# 'scalar': a single numeric/string value (int, float, str, None, numpy scalar).
# 'grid'  : a numpy ndarray spatially aligned on a named Mesh grid (e.g. 'crop', 'soil').
#           grid_key must reference a key in meta.grids.
VALID_KINDS = ('scalar', 'grid')


class IOField:
    """One input or output variable of a process.

    key        : namespaced variable key, e.g. 'climate.radiation'.
    unit       : unit string, e.g. 'W/m^2' or '-' for dimensionless.
    source     : 'shared_state' (default), 'external', or 'time'.
                 'external' bypasses dependency validation in the registry
                 (use for data injected from outside the workflow, e.g. weather).
                 'time' reads directly from SharedState['time']; no producer is
                 required. Available keys: 'time.t', 'time.t0', 'time.dt_s', and
                 the calendar fields derived from the clock each tick —
                 'time.datetime', 'time.month', 'time.day_of_year'.
    aggregation: how to reduce a higher-frequency producer value before consumption.
                 Only relevant for inputs; ignored on outputs.
                 Examples: 'last', 'mean', 'sum'.
    kind       : 'scalar' (default) or 'grid'.
                 'scalar' — a single numeric or string value.
                 'grid'   — a numpy ndarray aligned on the grid named by grid_key.
    grid_key   : required when kind='grid'; names the Mesh in meta.grids (e.g. 'crop').
                 Must be None when kind='scalar'.
    optional   : if True, no producer is required for this input; the orchestrator
                 then falls back to 'default'. Defaults to False.
    default    : value used when 'optional' is True and no producer is present
                 (also used for an optional cumulative input whose window is still
                 partial). Defaults to None.
    alias      : optional input-only name under which the resolved value is exposed
                 to run(). When set, run() reads inputs[alias] instead of
                 inputs[key]. This lets one producer variable feed a process
                 through several aggregations at once — declare the same key
                 several times with distinct aggregations and aliases, e.g.
                 ('climate.temperature_c', aggregation='mean', alias='climate.tmean')
                 and (..., aggregation='max', alias='climate.tmax').

    Raises ValueError for an invalid key/unit/source/aggregation/kind, a grid_key
    inconsistent with kind, an invalid alias, or a source='time' key not starting
    with 'time.'.
    """

    def __init__(self, key, unit, source='shared_state', aggregation=None,
                 kind='scalar', grid_key=None, optional=False, default=None,
                 alias=None):
        if not isinstance(key, str) or '.' not in key or not key:
            raise ValueError(
                f"'key' must be a namespaced string like 'category.variable', got '{key}'"
            )
        if not isinstance(unit, str):
            raise ValueError("'unit' must be a string")
        if source not in VALID_SOURCES:
            raise ValueError(f"'source' must be one of {VALID_SOURCES}, got '{source}'")
        if aggregation is not None and (not isinstance(aggregation, str) or not aggregation):
            raise ValueError("'aggregation' must be a non-empty string or None")
        if kind not in VALID_KINDS:
            raise ValueError(f"'kind' must be one of {VALID_KINDS}, got '{kind}'")
        if kind == 'grid' and not grid_key:
            raise ValueError("'grid_key' is required when kind='grid'")
        if kind == 'scalar' and grid_key is not None:
            raise ValueError("'grid_key' must be None when kind='scalar'")
        if alias is not None and (not isinstance(alias, str) or not alias):
            raise ValueError("'alias' must be a non-empty string or None")
        # source='time' requires a key starting with 'time.'
        if source == 'time' and not key.startswith('time.'):
            raise ValueError("source='time' requires key starting with 'time.'")
        # Note: 'optional' and 'aggregation' may be combined. When no producer
        # exists, the orchestrator uses 'default'; when a producer exists, the
        # input is aggregated normally (e.g. an optional hourly irrigation summed
        # to a daily consumer).

        self.key = key
        self.unit = unit
        self.source = source
        self.aggregation = aggregation  # relevant for inputs only
        self.kind = kind
        self.grid_key = grid_key
        self.optional = optional  # if True, no producer is required; falls back to default
        self.default = default    # value used when optional and no producer is present
        self.alias = alias        # input-only: name exposed to run()


class ProcessSpec:
    """Executable contract of a process.

    process_id: unique identifier (stored as self.id).
    frequency : execution frequency, one of the registered frequencies
                (see valid_frequencies() / register_frequency()).
    inputs    : list of IOField — variables the process reads from SharedState.
    outputs   : list of IOField — variables the process writes to SharedState.
                Each output key must start with a canonical category prefix
                (e.g. 'crop.biomass_kg_m2').
    run       : callable(inputs: dict) -> dict.
    description: free-text description string (defaults to "").
    requires  : optional list of process_ids that must run before this one
                (scientific-validity ordering beyond pure data dependencies).
    metadata  : free dict for documentation, version, assumptions, etc.

    Raises ValueError (collecting all problems at once) for an invalid process_id,
    frequency, inputs, outputs, run, description, requires or metadata.
    """

    def __init__(self, process_id, frequency, inputs, outputs, run,
                 description="", requires=None, metadata=None):
        errors = []

        if not isinstance(process_id, str) or not process_id:
            errors.append("'process_id' must be a non-empty string")
        elif not _ID_RE.match(process_id):
            errors.append("'process_id' must match [A-Za-z][A-Za-z0-9_.-]*")

        if not is_valid_frequency(frequency):
            errors.append(
                f"'frequency' must be one of {valid_frequencies()}, got '{frequency}'"
            )

        if not isinstance(inputs, list) or any(not isinstance(f, IOField) for f in inputs):
            errors.append("'inputs' must be a list of IOField instances")
        else:
            # No duplicate effective input identifiers. The identifier is the
            # alias when set, otherwise the key. Two fields may therefore share a
            # key only if they disambiguate via distinct aliases (one producer
            # variable consumed through several aggregations).
            seen_inputs = set()
            for f in inputs:
                ident = f.alias or f.key
                if ident in seen_inputs:
                    errors.append(
                        f"Duplicate input identifier '{ident}' in process "
                        f"'{process_id}' — use a distinct 'alias' when reading the "
                        f"same key several times"
                    )
                seen_inputs.add(ident)

        if not isinstance(outputs, list) or not outputs:
            errors.append("'outputs' must be a non-empty list of IOField instances")
        elif any(not isinstance(f, IOField) for f in outputs):
            errors.append("'outputs' must contain only IOField instances")
        else:
            # output keys must be namespaced under a canonical category
            for field in outputs:
                prefix = field.key.split('.')[0]
                if not is_valid_category(prefix):
                    errors.append(
                        f"Output key '{field.key}' must start with a canonical category "
                        f"({', '.join(category_names())})"
                    )
                # outputs must not declare aggregation or alias (input-only)
                if field.aggregation is not None:
                    errors.append(f"Output '{field.key}' must not declare 'aggregation'")
                if field.alias is not None:
                    errors.append(f"Output '{field.key}' must not declare 'alias'")
            # no duplicate output keys within one process
            output_keys = [f.key for f in outputs]
            if len(output_keys) != len(set(output_keys)):
                errors.append(f"Duplicate output keys in process '{process_id}'")

        if not callable(run):
            errors.append("'run' must be callable")

        if not isinstance(description, str):
            errors.append("'description' must be a string")

        if requires is not None:
            if not isinstance(requires, list):
                errors.append("'requires' must be a list of process_id strings or None")
            elif any(not isinstance(r, str) or not r for r in requires):
                errors.append("'requires' must contain only non-empty strings")

        # metadata must be dict or None
        if metadata is not None and not isinstance(metadata, dict):
            errors.append("'metadata' must be a dict or None")

        if errors:
            raise ValueError(format_error_list("Invalid ProcessSpec", errors))

        self.id          = process_id
        self.frequency   = frequency
        self.inputs      = inputs
        self.outputs     = outputs
        self.run         = run
        self.description = description
        self.requires    = requires or []
        self.metadata    = metadata or {}

    def __repr__(self):
        return f"ProcessSpec(id='{self.id}', frequency='{self.frequency}')"