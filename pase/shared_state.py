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
- Each category follows the canonical structure: state / history / units.
- Grids are stored in meta.grids as a dict of Mesh references (not copies).
  Two keys are constrained by the categories they serve:
    - 'crop': 2D ground Mesh for crop variables (required when crop category exists).
    - 'soil' : Mesh for soil variables, same 2D object in the simple case, distinct 3D
               object when soil depth layers are modelled (required when soil exists).
  Any other key (e.g. 'pv', 'structure') is accepted as a free grid reference,
  allowing process modules to register and retrieve their own Mesh by name.
  Storing references avoids duplicating objects that already exist in the caller's scope.
- Unit validation via pint is available but disabled by default.
- Detailed business validations (start <= stop, event coherence) are deferred upstream.
"""

from datetime import datetime, timedelta
from numbers import Integral

from pint import UnitRegistry
from pint.errors import OffsetUnitCalculusError, PintError

from pase.ENVIRONMENT.mesh import Mesh


# Registered simulation categories (domain namespaces). This list is the single
# source of truth; insertion order is preserved so payload blocks are built
# deterministically. Integrators add a domain at import time with
# register_category(); do not mutate this list directly.
_CATEGORY_NAMES = ['climate', 'soil', 'crop', 'management', 'animal']
DIMENSIONLESS_UNITS = ('', '-', '1')


def register_category(name):
    """Register a new simulation category (domain namespace).

    name : category identifier used as the prefix of variable keys
           (e.g. 'equipment' -> 'equipment.power_kw') and as a top-level block
           in the SharedState payload.
    Raises ValueError if the name is not a non-empty string or already registered.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("category name must be a non-empty string")
    if name in _CATEGORY_NAMES:
        raise ValueError(f"Category '{name}' is already registered")
    _CATEGORY_NAMES.append(name)


def is_valid_category(name):
    """True if ``name`` is a registered category."""
    return name in _CATEGORY_NAMES


def category_names():
    """Registered category names, in registration order."""
    return tuple(_CATEGORY_NAMES)

_unit_registry = UnitRegistry()


def format_error_list(header, errors):
    """Format a list of error strings as a single multi-line message:
    '<header> (<N> error(s)):' followed by one '  - <error>' line per entry.
    """
    bullet_list = '\n'.join(f'  - {e}' for e in errors)
    return f"{header} ({len(errors)} error(s)):\n{bullet_list}"


# ---------------------------------------------------------------------------
# Calendar fields derived from the simulation clock
# ---------------------------------------------------------------------------

def derive_calendar_fields(t0, t_s):
    """Return calendar values for the current instant ``t0 + t_s`` seconds.

    A process reads only elapsed time (time.t/t0/dt_s); models that reason on
    the calendar (annual reset of a temperature sum, monthly crop coefficient,
    cut/fertilisation dates) would otherwise have to rebuild the date in every
    run(). These derived fields are computed once per tick by the clock and
    exposed via IOField(source='time'):

      time.datetime    : timezone-aware datetime of the current instant.
      time.month       : calendar month (1-12).
      time.day_of_year : day of year (1-366).

    Returns an empty dict when ``t0`` is not a datetime (the payload is then
    invalid and validate_shared_state raises the proper error).
    """
    if not isinstance(t0, datetime):
        return {}
    current = t0 + timedelta(seconds=int(t_s))
    return {
        'datetime':    current,
        'month':       current.month,
        'day_of_year': current.timetuple().tm_yday,
    }


# ---------------------------------------------------------------------------
# Unit conversion helper
# ---------------------------------------------------------------------------

def effective_unit(producer_unit, aggregation):
    """Return the producer unit as seen by the consumer after ``aggregation``.

    'integral' is the one built-in aggregation that changes the dimension: it
    multiplies the producer's per-time rate by the producer period (seconds), so
    the effective unit is ``producer_unit * second`` (e.g. 'W/m^2' integrated ->
    '(W/m^2) * second' = 'J/m^2'). Every other aggregation preserves the
    producer dimension. This is the single authority on that transform, shared by
    workflow validation (registry) and the runtime scaling (orchestrator), so the
    two never diverge.
    """
    if aggregation == 'integral':
        return f"({producer_unit}) * second"
    return producer_unit


def unit_conversion_factor(from_unit, to_unit):
    """Return the multiplicative factor converting a magnitude from ``from_unit``
    to ``to_unit`` (``value_to = value_from * factor``).

    Returns ``1.0`` when the units are identical or both dimensionless. Works on
    scalars and numpy arrays at the call site (a plain multiplication).

    Raises ``ValueError`` for **affine / offset** conversions (e.g. degC <-> K),
    which cannot be expressed as a single multiplicative scaling and are out of
    scope for now, and for dimensionally incompatible units. Dimensional
    compatibility is checked upstream by ``validate_workflow``; this helper is
    the authority on whether a *multiplicative* conversion exists.
    """
    if from_unit == to_unit:
        return 1.0
    if from_unit in DIMENSIONLESS_UNITS and to_unit in DIMENSIONLESS_UNITS:
        return 1.0
    try:
        zero = _unit_registry.Quantity(0.0, from_unit).to(to_unit).magnitude
        one  = _unit_registry.Quantity(1.0, from_unit).to(to_unit).magnitude
    except OffsetUnitCalculusError as exc:
        raise ValueError(f"offset unit cannot be used multiplicatively: {exc}")
    except PintError as exc:
        raise ValueError(str(exc))
    offset = zero
    scale  = one - zero
    if abs(offset) > 1e-12:
        raise ValueError(
            f"conversion from '{from_unit}' to '{to_unit}' is affine "
            f"(offset {offset}); only multiplicative scalings are supported"
        )
    return scale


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

    scenario_id        : scenario identifier, stored under meta.
    t0                 : simulation start datetime (UTC).
    dt_s               : base timestep in seconds (default 3600).
    t                  : initial elapsed time in seconds from t0 (default 0).
    categories         : category names to include as top-level blocks; each must
                         be registered (duplicates ignored, unknown ones raise).
    grids              : dict of Mesh references, e.g. {'crop': M} or
                         {'crop': M, 'soil': M}. In the simple 2D case, the same
                         Mesh object can be passed for both keys.
    meta_units         : optional global unit declarations, stored under meta.units.
    category_templates : optional {category: {state/history/units: {...}}} seed
                         values for the matching block. Each section is shallow-
                         copied, so runtime mutations do not reach the caller's dict.

    Raises ValueError for an unknown category, or a template targeting a category
    absent from `categories`; TypeError if `categories` holds a non-string.
    """

    # --- Validate and deduplicate category names ---
    selected = []
    seen = set()
    for name in categories:
        if not isinstance(name, str):
            raise TypeError("'categories' must contain only strings")
        if not is_valid_category(name):
            raise ValueError(f"Unknown category '{name}' in 'categories'")
        if name in seen:
            continue  # duplicates silently ignored
        selected.append(name)
        seen.add(name)

    # --- Validate category templates ---
    templates = {}
    if category_templates is not None:
        for key, value in category_templates.items():
            if not is_valid_category(key):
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
        'time': {'t0': t0, 't': t, 'dt_s': dt_s,
                 **derive_calendar_fields(t0, t)},
    }

    for name in selected:
        template = templates.get(name) or {}
        # Use dict() to shallow-copy each section so mutations during simulation
        # do not propagate back into the caller's category_templates objects.
        payload[name] = {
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
    allowed_keys = {'meta', 'time'} | set(category_names())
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
    if not isinstance(time.get('t'), Integral) or time['t'] < 0:
        errors.append("'time.t' must be a non-negative integer")
    if not isinstance(time.get('dt_s'), Integral) or time['dt_s'] <= 0:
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
    for cat in category_names():
        if cat in shared_state and not isinstance(shared_state[cat], dict):
            errors.append(f"'shared_state.{cat}' must be a dict")

    # --- animal lifecycle: animals dict is mandatory ---
    if 'animal' in shared_state and isinstance(shared_state['animal'], dict):
        if not isinstance(shared_state['animal'].get('state', {}).get('animals'), dict):
            errors.append("'animal.state.animals' is required and must be a dict")

    # --- optional unit validation via pint ---
    if validate_units:
        all_unit_scopes = [('meta.units', meta.get('units', {}))]
        for name in category_names():
            if name in shared_state:
                all_unit_scopes.append((f'{name}.units', shared_state[name].get('units', {})))
        for scope, units in all_unit_scopes:
            try:
                _check_units_map(units, scope)
            except ValueError as exc:
                errors.append(str(exc))

    if errors:
        raise ValueError(format_error_list("SharedState validation failed", errors))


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
        """Wrap a SharedState payload dict for runtime access.

        data           : SharedState mapping (kept by reference, mutated in place).
        validate       : if True, validate ``data`` before use (off by default;
                         the payload is assumed valid by construction).
        validate_units : forwarded to validate_shared_state when ``validate`` is True.

        Raises TypeError if ``data`` is not a dict.
        """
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
        """Set current simulation time in seconds (time.t).

        Raises ValueError if ``t_s`` is not a non-negative integer.
        """
        if not isinstance(t_s, Integral) or t_s < 0:
            raise ValueError("'t_s' must be a non-negative integer")
        time = self._data['time']
        time['t'] = t_s
        # Refresh the calendar fields derived from the clock so processes reading
        # IOField(source='time') (time.month, time.day_of_year, time.datetime)
        # see the current instant. Computed here, once per tick advance.
        time.update(derive_calendar_fields(time.get('t0'), t_s))

    def get_state(self, category, key, default=None):
        """Read one value from shared_state[category]['state'][key].

        Returns ``default`` (None unless overridden) when the category block is
        missing or the key is unset. Raises ValueError if ``category`` is not a
        registered category or ``key`` is empty.
        """
        if not is_valid_category(category):
            raise ValueError(f"'category' must be one of {category_names()}")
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
        canonical structure (state/history/units) is always enforced.

        Raises ValueError if ``category`` is not registered or not declared in
        this SharedState, or if ``key`` is empty.
        """
        if not is_valid_category(category):
            raise ValueError(f"'category' must be one of {category_names()}")
        if not key:
            raise ValueError("'key' must be a non-empty string")
        if category not in self._data:
            raise ValueError(
                f"Category '{category}' is not declared in this SharedState. "
                f"Add it via build_shared_state(categories=[..., '{category}', ...])."
            )
        self._data[category]['state'][key] = value