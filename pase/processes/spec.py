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

from pase.sharestate import CATEGORY_NAMES


VALID_FREQUENCIES = ('quarter_hourly', 'hourly', 'daily', 'weekly', 'monthly')

# Rank used to compare frequencies (lower = finer resolution)
FREQUENCY_RANK = {
    'quarter_hourly': 0,
    'hourly':         1,
    'daily':          2,
    'weekly':         3,
    'monthly':        4,
}

# Period in seconds for each frequency (monthly = 30 days, MVP convention)
FREQUENCY_TO_SECONDS = {
    'quarter_hourly':   900,
    'hourly':          3600,
    'daily':          86400,
    'weekly':        604800,
    'monthly':      2592000,
}

VALID_SOURCES = ('sharestate', 'external', 'time')

# 'scalar': a single numeric/string value (int, float, str, None, numpy scalar).
# 'grid'  : a numpy ndarray spatially aligned on a named Mesh grid (e.g. 'crop', 'soil').
#           grid_key must reference a key in meta.grids.
VALID_KINDS = ('scalar', 'grid')


class IOField:
    """One input or output variable of a process.

    key        : namespaced variable key, e.g. 'climate.radiation'.
    unit       : unit string, e.g. 'W/m^2' or '-' for dimensionless.
    source     : 'sharestate' (default), 'external', or 'time'.
                 'external' bypasses dependency validation in the registry
                 (use for data injected from outside the workflow, e.g. weather).
                 'time' reads directly from SharedState['time'] (e.g. 'time.t',
                 'time.t0', 'time.dt_s'); no producer is required.
    aggregation: how to reduce a higher-frequency producer value before consumption.
                 Only relevant for inputs; ignored on outputs.
                 Examples: 'last', 'mean', 'sum'.
    kind       : 'scalar' (default) or 'grid'.
                 'scalar' — a single numeric or string value.
                 'grid'   — a numpy ndarray aligned on the grid named by grid_key.
    grid_key   : required when kind='grid'; names the Mesh in meta.grids (e.g. 'crop').
                 Must be None when kind='scalar'.
    """

    def __init__(self, key, unit, source='sharestate', aggregation=None,
                 kind='scalar', grid_key=None, optional=False, default=None):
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

        self.key = key
        self.unit = unit
        self.source = source
        self.aggregation = aggregation  # relevant for inputs only
        self.kind = kind
        self.grid_key = grid_key
        self.optional = optional  # if True, no producer is required; falls back to default
        self.default = default    # value used when optional and no producer is present


class ProcessSpec:
    """Executable contract of a process.

    process_id: unique identifier (stored as self.id).
    frequency : execution frequency, one of VALID_FREQUENCIES.
    inputs    : list of IOField — variables the process reads from SharedState.
    outputs   : list of IOField — variables the process writes to SharedState.
                Each output key must start with a canonical category prefix
                (e.g. 'crop.biomass_kg_m2').
    run       : callable(inputs: dict) -> dict.
    metadata  : free dict for documentation, version, assumptions, etc.
    """

    def __init__(self, process_id, frequency, inputs, outputs, run,
                 description="", requires=None, metadata=None):
        errors = []

        if not isinstance(process_id, str) or not process_id:
            errors.append("'process_id' must be a non-empty string")

        if frequency not in VALID_FREQUENCIES:
            errors.append(f"'frequency' must be one of {VALID_FREQUENCIES}, got '{frequency}'")

        if not isinstance(inputs, list) or any(not isinstance(f, IOField) for f in inputs):
            errors.append("'inputs' must be a list of IOField instances")

        if not isinstance(outputs, list) or not outputs:
            errors.append("'outputs' must be a non-empty list of IOField instances")
        elif any(not isinstance(f, IOField) for f in outputs):
            errors.append("'outputs' must contain only IOField instances")
        else:
            # output keys must be namespaced under a canonical category
            for field in outputs:
                prefix = field.key.split('.')[0]
                if prefix not in CATEGORY_NAMES:
                    errors.append(
                        f"Output key '{field.key}' must start with a canonical category "
                        f"({', '.join(CATEGORY_NAMES)})"
                    )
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

        if errors:
            bullet_list = '\n'.join(f'  - {e}' for e in errors)
            raise ValueError(f"Invalid ProcessSpec ({len(errors)} error(s)):\n{bullet_list}")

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