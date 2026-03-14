#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
# Author : Nicolas De Cock (nicolas.decock1@gmail.com)
# This file is part of the PASE software, and is distributed under the MIT license.

"""
SharedState helpers for the modular crop model.

This module exposes a strict internal API:
- build_shared_state(...) builds a canonical payload from normalized inputs.
- validate_shared_state(...) validates structure and lifecycle contract.
- SharedState provides lightweight runtime access helpers.

Design contract (SharedState):
- Inputs are assumed normalized upstream; this module enforces a strict contract.
- Categories are closed: climate, soil, crop, management, animal.
- Each category follows the canonical structure: static / state / history / units.
- Grids are stored in meta.grids as a dict of Mesh references (not copies).
  Two keys are constrained by the categories they serve:
    - 'crop': 2D ground Mesh for crop variables (required when crop category exists).
    - 'soil' : Mesh for soil variables, same 2D object in the simple case, distinct 3D
               object when soil depth layers are modelled (required when soil exists).
  Any other key (e.g. 'pv', 'structure') is accepted as a free grid reference,
  allowing process modules to register and retrieve their own Mesh by name.
  Storing references avoids duplicating objects that already exist in the caller's scope.
- Unit validation via pint is available but disabled by default (MVP).
- Detailed business validations (start <= stop, event coherence) are deferred upstream.
"""

from datetime import datetime, timedelta

from pint import UnitRegistry
from pint.errors import PintError

from pase.ENVIRONMENT.mesh import Mesh


CATEGORY_NAMES = ('climate', 'soil', 'crop', 'management', 'animal')
DIMENSIONLESS_UNITS = ('', '-', '1')

_unit_registry = UnitRegistry()


# ---------------------------------------------------------------------------
# Unit validation helper
# ---------------------------------------------------------------------------

def _check_units_map(units, scope):
    """Validate all unit strings in one mapping using Pint."""
    for variable_name, unit in units.items():
        if unit in DIMENSIONLESS_UNITS:
            continue
        try:
            _unit_registry.parse_expression(unit)
        except PintError as exc:
            raise ValueError(
                f"'{scope}.{variable_name}' has invalid unit '{unit}': {exc}"
            ) from exc


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_shared_state(
    scenario_id,
    t0,
    dt_s=3600,
    *,
    t=0,
    categories=(),
    grids=None,
    meta_units=None,
    category_templates=None,
):
    """Build a canonical SharedState payload from normalized inputs.

    Returns a plain dict suitable for runtime mutation via SharedState.
    Unit validation is intentionally skipped here; call validate_shared_state
    with validate_units=True explicitly when needed.

    grids: dict of Mesh references, e.g. {'crop': M} or {'crop': M, 'soil': M}.
           In the simple 2D case, the same Mesh object can be passed for both keys.
    """

    # --- Validate and deduplicate category names ---
    selected = []
    seen = set()
    for name in categories:
        if not isinstance(name, str):
            raise TypeError("'categories' must contain only strings")
        if name not in CATEGORY_NAMES:
            raise ValueError(f"Unknown category '{name}' in 'categories'")
        if name in seen:
            continue  # duplicates silently ignored
        selected.append(name)
        seen.add(name)

    # --- Validate category templates ---
    templates = {}
    if category_templates is not None:
        for key, value in category_templates.items():
            if key not in CATEGORY_NAMES:
                raise ValueError(f"Invalid category key '{key}' in 'category_templates'")
            if not isinstance(value, dict):
                raise ValueError(f"'category_templates[{key!r}]' must be a dict")
            templates[key] = value

    unknown = set(templates) - set(selected)
    if unknown:
        raise ValueError(
            f"Templates provided for unselected categories: {', '.join(sorted(unknown))}"
        )

    # --- Assemble payload ---
    payload = {
        'meta': {
            'scenario_id': scenario_id,
            'time_base': 'UTC',
            'units': dict(meta_units) if meta_units else {},
            'grids': dict(grids) if grids else {},
        },
        'time': {'t0': t0, 't': t, 'dt_s': dt_s},
    }

    for name in selected:
        template = templates.get(name) or {}
        # Use dict() to shallow-copy each section so mutations during simulation
        # do not propagate back into the caller's category_templates objects.
        payload[name] = {
            'static':  dict(template.get('static',  {})),
            'state':   dict(template.get('state',   {})),
            'history': dict(template.get('history', {})),
            'units':   dict(template.get('units',   {})),
        }

    # --- Validate the assembled payload before returning ---
    try:
        validate_shared_state(payload)
    except ValueError as exc:
        raise ValueError(f"build_shared_state received invalid inputs: {exc}") from exc

    return payload


def validate_shared_state(shared_state, *, validate_units=False):
    """Validate a SharedState mapping and raise ValueError if invalid.

    All errors are collected before raising, so the full list of problems
    is reported at once (useful for debugging during integration).
    Unit validation is disabled by default; pass validate_units=True explicitly.
    """

    if not isinstance(shared_state, dict):
        raise ValueError("'shared_state' must be a dict")

    # Guards: meta and time are prerequisites for every other check.
    if 'meta' not in shared_state:
        raise ValueError("'shared_state.meta' is required")
    if 'time' not in shared_state:
        raise ValueError("'shared_state.time' is required")

    errors = []
    meta = shared_state['meta']
    time = shared_state['time']

    # Type guards: meta and time must be dicts before any .get() call.
    if not isinstance(meta, dict):
        errors.append("'shared_state.meta' must be a dict")
        meta = {}   # use empty dict so remaining checks can accumulate errors
    if not isinstance(time, dict):
        errors.append("'shared_state.time' must be a dict")
        time = {}

    # --- top-level keys must be known ---
    allowed_keys = {'meta', 'time'} | set(CATEGORY_NAMES)
    unknown_keys = set(shared_state.keys()) - allowed_keys
    if unknown_keys:
        errors.append(f"unknown top-level keys: {', '.join(sorted(unknown_keys))}")

    # --- meta ---
    if not isinstance(meta.get('scenario_id'), str) or not meta['scenario_id']:
        errors.append("'meta.scenario_id' must be a non-empty string")
    if meta.get('time_base') != 'UTC':
        errors.append("'meta.time_base' must be 'UTC'")

    # --- time ---
    t0 = time.get('t0')
    if not isinstance(t0, datetime):
        errors.append("'time.t0' must be a datetime")
    elif t0.tzinfo is None or t0.utcoffset() != timedelta(0):
        # elif: utcoffset() would fail if t0 is not a datetime
        errors.append("'time.t0' must be in UTC")
    if not isinstance(time.get('t'), int) or time['t'] < 0:
        errors.append("'time.t' must be a non-negative integer")
    if not isinstance(time.get('dt_s'), int) or time['dt_s'] <= 0:
        errors.append("'time.dt_s' must be a positive integer")

    # --- grids ---
    # 'crop' and 'soil' are constrained keys (required by their respective categories).
    # Any other key (e.g. 'pv', 'structure') is accepted as a free grid reference,
    # allowing process modules to register and look up their own Mesh by name.
    grids = meta.get('grids', {})
    if not isinstance(grids, dict):
        errors.append("'meta.grids' must be a dict")
    else:
        for grid_key, grid_obj in grids.items():
            if not isinstance(grid_obj, Mesh):
                errors.append(f"'meta.grids.{grid_key}' must be a Mesh instance")
        if 'crop' in shared_state and 'crop' not in grids:
            errors.append("'meta.grids.crop' is required when crop category exists")
        # in the simple 2D case, the same Mesh as crop can be passed for soil
        if 'soil' in shared_state and 'soil' not in grids:
            errors.append("'meta.grids.soil' is required when soil category exists")

    # --- category blocks must be dicts ---
    for cat in CATEGORY_NAMES:
        if cat in shared_state and not isinstance(shared_state[cat], dict):
            errors.append(f"'shared_state.{cat}' must be a dict")

    # --- crop lifecycle: start date is mandatory ---
    if 'crop' in shared_state and isinstance(shared_state['crop'], dict):
        if 'start' not in shared_state['crop'].get('state', {}):
            errors.append("'crop.state.start' is required")

    # --- animal lifecycle: animals dict is mandatory ---
    if 'animal' in shared_state and isinstance(shared_state['animal'], dict):
        if not isinstance(shared_state['animal'].get('state', {}).get('animals'), dict):
            errors.append("'animal.state.animals' is required and must be a dict")

    # --- optional unit validation via pint ---
    if validate_units:
        all_unit_scopes = [('meta.units', meta.get('units', {}))]
        for name in CATEGORY_NAMES:
            if name in shared_state:
                all_unit_scopes.append((f'{name}.units', shared_state[name].get('units', {})))
        for scope, units in all_unit_scopes:
            try:
                _check_units_map(units, scope)
            except ValueError as exc:
                errors.append(str(exc))

    if errors:
        bullet_list = '\n'.join(f'  - {e}' for e in errors)
        raise ValueError(f"SharedState validation failed ({len(errors)} error(s)):\n{bullet_list}")


# ---------------------------------------------------------------------------
# Runtime accessor
# ---------------------------------------------------------------------------

class SharedState:
    """Mutable runtime accessor around a SharedState dictionary.

    Validation is disabled by default: the dict is assumed to have been
    produced by build_shared_state and is valid by construction.
    Pass validate=True only when wrapping an externally-sourced dict.
    """

    def __init__(self, data, *, validate=False, validate_units=False):
        if not isinstance(data, dict):
            raise TypeError("'data' must be a dict")
        self._data = data
        if validate:
            validate_shared_state(self._data, validate_units=validate_units)

    def raw(self):
        """Return the underlying mutable dictionary."""
        return self._data

    def get_time_s(self):
        """Return current simulation time in seconds (time.t)."""
        return self._data['time']['t']

    def set_time_s(self, t_s):
        """Set current simulation time in seconds (time.t)."""
        if not isinstance(t_s, int) or t_s < 0:
            raise ValueError("'t_s' must be a non-negative integer")
        self._data['time']['t'] = t_s

    def get_state(self, category, key, default=None):
        """Read one value from shared_state[category]['state'][key]."""
        if category not in CATEGORY_NAMES:
            raise ValueError(f"'category' must be one of {CATEGORY_NAMES}")
        if not key:
            raise ValueError("'key' must be a non-empty string")
        block = self._data.get(category)
        if not isinstance(block, dict):
            return default
        return block.get('state', {}).get(key, default)

    def set_state(self, category, key, value):
        """Write one value to shared_state[category]['state'][key].

        The category must already be present in the payload (i.e. declared via
        build_shared_state). Implicit creation is not allowed so that the
        canonical structure (static/state/history/units) is always enforced.
        """
        if category not in CATEGORY_NAMES:
            raise ValueError(f"'category' must be one of {CATEGORY_NAMES}")
        if not key:
            raise ValueError("'key' must be a non-empty string")
        if category not in self._data:
            raise ValueError(
                f"Category '{category}' is not declared in this SharedState. "
                f"Add it via build_shared_state(categories=[..., '{category}', ...])."
            )
        self._data[category]['state'][key] = value