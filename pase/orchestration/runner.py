#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
# Author : Nicolas De Cock (nicolas.decock1@gmail.com)
# This file is part of the PASE software, and is distributed under the MIT license.

"""
Pipeline runner: YAML config → SharedState → orchestration → JSON report.

Main entry points:
    load_pipeline_config(path)         — load raw YAML as dict.
    run_pipeline(config_path, grids)   — full pipeline, returns result dict.

Grids are NOT defined in the YAML: they are built by the caller (using the
existing Mesh tools) and injected via the `grids` parameter.

YAML structure expected:
    simulation:
        scenario_id, time (t0 only — the base step is derived from process
        frequencies), duration_s, categories, initial_state
    processes:
        list of process_ids (str) or {id: process_id_str} mappings
        (the 'frequency' key is not used — frequency is defined by the model class)
    workflow:
        explicit_order, required_outputs, external_inputs
    process_parameters:
        {process_id: {param: value}}
"""

import importlib
import json
import warnings
from datetime import datetime, timezone
from functools import reduce
from math import gcd
from pathlib import Path

import yaml

from pase.shared_state import build_shared_state, SharedState, category_names
from pase.processes.spec import frequency_period_s
from pase.processes.registry import ProcessRegistry
from pase.orchestration.orchestrator import Orchestrator


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_pipeline_config(path):
    """Load and return a pipeline YAML config as a plain dict."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Scenario file not found: '{path}'. Expected a YAML scenario."
        )
    return yaml.safe_load(p.read_text(encoding='utf-8'))


# Known scenario schema. Unknown keys are almost always typos
# (e.g. 'process_parametres', 'duration' instead of 'duration_s') which would
# otherwise be silently ignored — the model would fall back to its defaults and
# the run would "succeed" with a wrong result. We reject them explicitly.
_ALLOWED_TOP_LEVEL    = {'simulation', 'processes', 'workflow', 'process_parameters'}
_ALLOWED_SIMULATION   = {'scenario_id', 'time', 'duration_s', 'categories', 'initial_state'}
_ALLOWED_TIME         = {'t0'}
_ALLOWED_WORKFLOW     = {'required_outputs', 'external_inputs', 'explicit_order'}
_ALLOWED_PROCESS_ENTRY = {'id', 'impl'}


def _unknown_keys_error(mapping, allowed, scope, config_path):
    """Return an error string if 'mapping' carries keys outside 'allowed', else None."""
    if not isinstance(mapping, dict):
        return None
    unknown = set(mapping) - allowed
    if not unknown:
        return None
    return (
        f"Unknown key(s) in {scope} of scenario '{config_path}': "
        f"{', '.join(sorted(map(str, unknown)))}. "
        f"Allowed: {', '.join(sorted(allowed))}. (Likely a typo.)"
    )


def _validate_config_schema(config, config_path):
    """Reject unknown keys in the scenario schema so typos fail loudly, not silently.

    Only fixed-schema sections are checked: 'process_parameters' (free process ids)
    and each process entry's params are intentionally not whitelisted.
    """
    if not isinstance(config, dict):
        raise ValueError(
            f"Scenario '{config_path}' must be a YAML mapping, got "
            f"{type(config).__name__}."
        )
    sim = config.get('simulation')
    workflow = config.get('workflow')
    checks = [
        (config,                 _ALLOWED_TOP_LEVEL,  'top level'),
        (sim,                    _ALLOWED_SIMULATION, "'simulation'"),
        (sim.get('time') if isinstance(sim, dict) else None,
                                 _ALLOWED_TIME,       "'simulation.time'"),
        (workflow,               _ALLOWED_WORKFLOW,   "'workflow'"),
    ]
    errors = [e for mapping, allowed, scope in checks
              if (e := _unknown_keys_error(mapping, allowed, scope, config_path))]
    for i, entry in enumerate(config.get('processes', []) or []):
        e = _unknown_keys_error(entry, _ALLOWED_PROCESS_ENTRY, f'processes[{i}]', config_path)
        if e:
            errors.append(e)
    if errors:
        raise ValueError('\n'.join(errors))


def run_pipeline(config_path, grids=None, output_path=None, model_provider=None):
    """Run the full modular pipeline from a YAML config file.

    config_path   : path to the scenario YAML.
    grids         : dict of Mesh references {'crop': M, 'soil': M, ...}.
                    Required when 'crop' or 'soil' categories are declared.
    output_path   : optional path to write the JSON report.
    model_provider: optional dict {process_id: BaseProcessModel instance}.
                    When absent, each process must declare an 'impl' in its YAML
                    entry; there is no implicit fallback.

    Returns the result dict (summary + final_state + history). Writes the JSON
    report to ``output_path`` when provided.

    Raises KeyError if a required simulation section/key is missing (simulation,
    simulation.time, simulation.time.t0, simulation.duration_s), ValueError on a
    schema error, an invalid duration_s type, a process with no resolvable
    implementation, or any error from workflow validation / SharedState
    construction, and TypeError if a process constructor receives an unsupported
    parameter name.
    """
    config = load_pipeline_config(config_path)
    _validate_config_schema(config, config_path)

    try:
        sim          = config['simulation']
    except KeyError:
        raise KeyError(
            f"Scenario '{config_path}' is missing the top-level 'simulation' "
            f"section. Expected keys: scenario_id, time, duration_s, categories."
        )
    proc_entries = config.get('processes', [])
    workflow_cfg = config.get('workflow', {})
    proc_params  = _resolve_process_parameters(
        config.get('process_parameters', {}), Path(config_path).parent
    )

    # 1. Parse simulation time
    time_cfg = sim.get('time')
    if not isinstance(time_cfg, dict):
        raise KeyError(
            f"simulation.time is missing or not a mapping in '{config_path}'. "
            f"Expected key: t0 (the base step is derived from process frequencies)."
        )
    if 't0' not in time_cfg:
        raise KeyError(
            f"simulation.time.t0 is missing in '{config_path}'. "
            f"Expected an ISO-8601 UTC datetime string (e.g. '2020-01-01T00:00:00Z')."
        )
    if 'duration_s' not in sim:
        raise KeyError(
            f"simulation.duration_s is missing in '{config_path}'. "
            f"Expected the simulation duration in seconds."
        )
    t0 = _parse_datetime(time_cfg['t0'])

    # Validate duration_s type before coercing (e.g. a typo like '3600s' or 3600.0
    # would otherwise raise a confusing error or silently truncate).
    duration_raw = sim['duration_s']
    if not isinstance(duration_raw, int) or isinstance(duration_raw, bool):
        raise ValueError(
            f"simulation.duration_s must be an integer, got "
            f"{type(duration_raw).__name__} ({duration_raw!r})"
        )
    duration_s = duration_raw

    # 2. Build category templates from initial_state (parse datetime strings).
    #    `or {}` also covers an empty `initial_state:` block (parsed as None).
    category_templates = _build_category_templates(sim.get('initial_state') or {})

    # 3. Resolve process ids and build models/specs (needed before dt_s, which is
    #    derived from the process frequencies).
    proc_ids = [_entry_id(e) for e in proc_entries]

    #    Build models, one per process, by priority:
    #      a. a live instance passed in model_provider (e.g. weather/spatial models),
    #      b. otherwise the class named by the entry's 'impl', built with its params.
    #    There is no implicit fallback: a process with neither is a configuration error.
    provider = model_provider or {}
    models = {}
    for entry in proc_entries:
        pid = _entry_id(entry)
        if pid in provider:
            models[pid] = provider[pid]
            continue
        impl = _entry_impl(entry)
        if impl:
            model_cls   = _resolve_impl(impl)
            params      = proc_params.get(pid, {})
            try:
                models[pid] = model_cls(**params)
            except TypeError as exc:
                # Surface a typo'd or unsupported parameter name with the
                # process id and the offending constructor signature.
                raise TypeError(
                    f"Cannot build model for process '{pid}' "
                    f"({model_cls.__module__}.{model_cls.__name__}) with parameters "
                    f"{dict(params)}: {exc}. Check 'process_parameters.{pid}' "
                    f"in the scenario for a typo'd or unsupported key."
                ) from exc
            continue
        raise ValueError(
            f"No implementation for process '{pid}': declare 'impl' in its YAML "
            f"entry (e.g. 'pase.processes.toy:ClimateForcingModel') or supply it "
            f"via model_provider"
        )

    specs = [models[pid].build_spec() for pid in proc_ids]

    # 4. Resolve the base timestep dt_s. It is a DERIVED quantity, not a free
    #    parameter: the gcd of all process periods (the largest step that aligns
    #    every process onto the clock grid).
    dt_s = _resolve_dt_s(specs, config_path)

    # 5. Build SharedState
    data = build_shared_state(
        scenario_id        = sim['scenario_id'],
        t0                 = t0,
        dt_s               = dt_s,
        categories         = sim.get('categories', []),
        grids              = grids or {},
        category_templates = category_templates,
    )
    ss = SharedState(data)

    # Warn if the start time is not calendar midnight while daily-or-coarser
    # processes are scheduled: their phase is anchored on t0, so they would fire
    # at t0's time of day each period rather than at calendar midnight.
    if t0.hour or t0.minute or t0.second or t0.microsecond:
        coarse = [s.id for s in specs if s.frequency in ('daily', 'weekly', 'monthly')]
        if coarse:
            warnings.warn(
                f"Simulation start t0={t0.isoformat()} is not at midnight, but "
                f"{len(coarse)} process(es) run daily or coarser "
                f"({', '.join(sorted(coarse))}); their ticks are anchored on t0, "
                f"so they fire at t0's time of day, not calendar midnight.",
                UserWarning,
                stacklevel=2,
            )

    # 6. Register workflow
    registry = ProcessRegistry()
    registry.register_many(specs)

    # 7. Execute
    orchestrator = Orchestrator(registry)
    data = orchestrator.run(
        ss,
        specs,
        duration_s      = duration_s,
        required_outputs = workflow_cfg.get('required_outputs') or [],
        external_inputs  = set(workflow_cfg.get('external_inputs') or []),
        explicit_order   = workflow_cfg.get('explicit_order') or [],
    )

    # 8. Build and optionally write report
    result = _build_report(data, sim)

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(result, indent=2, default=_json_default),
            encoding='utf-8',
        )

    return result


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _entry_id(entry):
    """Return the process id from a YAML process entry (str or dict)."""
    if isinstance(entry, str):
        return entry
    if isinstance(entry, dict) and 'id' in entry:
        return entry['id']
    raise ValueError(f"Invalid process entry in YAML: {entry!r}")


def _resolve_dt_s(specs, config_path):
    """Return the base timestep in seconds.

    dt_s is a derived quantity, not a free parameter: it is the gcd of all
    process periods — the largest step that divides every process frequency, so
    each process fires exactly on the clock grid (and the loop runs no finer than
    needed). It is not configurable from the YAML.
    """
    periods = [frequency_period_s(s.frequency) for s in specs]
    if not periods:
        raise ValueError(
            f"Cannot derive the base timestep in '{config_path}': no process "
            f"is declared. Declare at least one process."
        )
    return reduce(gcd, periods)


def _entry_impl(entry):
    """Return the 'impl' class reference of a process entry, or None.

    Only dict entries can carry an 'impl' (a plain string entry is id-only).
    """
    if isinstance(entry, dict):
        return entry.get('impl')
    return None


def _resolve_impl(impl):
    """Import and return the model class named by 'module:Class' or 'module.Class'.

    Examples: 'pase.processes.toy:CropGrowthModel', 'pkg.mod.MyModel'.
    Raises ValueError with context on a malformed reference, a missing module,
    or a missing class.
    """
    if not isinstance(impl, str) or not impl:
        raise ValueError(f"'impl' must be a non-empty string, got {impl!r}")
    if ':' in impl:
        module_name, _, class_name = impl.partition(':')
    else:
        module_name, _, class_name = impl.rpartition('.')
    if not module_name or not class_name:
        raise ValueError(
            f"Invalid 'impl' reference '{impl}' (expected 'module:Class' "
            f"or 'module.Class')"
        )
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ValueError(
            f"Cannot import module '{module_name}' for impl '{impl}': {exc}"
        ) from exc
    try:
        return getattr(module, class_name)
    except AttributeError as exc:
        raise ValueError(
            f"Class '{class_name}' not found in module '{module_name}' "
            f"for impl '{impl}'"
        ) from exc


def _resolve_process_parameters(proc_params, base_dir):
    """Resolve per-model parameter references into a flat {process_id: params} dict.

    Each process_parameters entry is keyed by process_id and is either:
      - an inline mapping of parameters, used as-is; or
      - a string: the path to a YAML file (resolved relative to the scenario,
        absolute paths used as-is) that holds this model's parameters under its
        own process_id key. Several models may point to the same file (grouping):
        each reads its own key.

    Because every model is referenced exactly once, a parameter has a single
    source — no silent override is possible. References are resolved one level
    deep only (a referenced file is not itself re-routed).
    """
    if not isinstance(proc_params, dict):
        return proc_params or {}

    file_cache = {}

    def _load_reference(ref):
        ref_path = Path(ref)
        if not ref_path.is_absolute():
            ref_path = Path(base_dir) / ref
        cache_key = str(ref_path)
        if cache_key not in file_cache:
            if not ref_path.exists():
                raise ValueError(
                    f"process_parameters reference '{ref}' not found "
                    f"(resolved to '{ref_path}')"
                )
            loaded = yaml.safe_load(ref_path.read_text(encoding='utf-8')) or {}
            if not isinstance(loaded, dict):
                raise ValueError(
                    f"process_parameters reference '{ref}' must be a mapping of "
                    f"process_id -> parameters"
                )
            file_cache[cache_key] = loaded
        return file_cache[cache_key]

    resolved = {}
    for pid, value in proc_params.items():
        if isinstance(value, dict):
            resolved[pid] = value
        elif isinstance(value, str):
            fragment = _load_reference(value)
            if pid not in fragment:
                raise ValueError(
                    f"process_parameters: '{pid}' references '{value}', but that "
                    f"file has no '{pid}' entry "
                    f"(keys: {', '.join(sorted(map(str, fragment))) or 'none'})"
                )
            params = fragment[pid]
            if not isinstance(params, dict):
                raise ValueError(
                    f"process_parameters: '{pid}' in '{value}' must be a mapping "
                    f"of parameters, got {type(params).__name__}"
                )
            resolved[pid] = params
        else:
            raise ValueError(
                f"process_parameters: entry '{pid}' must be an inline mapping or "
                f"a string path to a YAML file, got {type(value).__name__}"
            )

    return resolved


def _parse_datetime(value):
    """Parse an ISO-8601 value into a timezone-aware datetime.

    A datetime instance is returned unchanged when already timezone-aware, or
    stamped with UTC when naive. A string has a trailing 'Z' normalised to
    '+00:00' and is parsed with datetime.fromisoformat, so a string carrying an
    explicit offset keeps that offset. Raises ValueError on an unparseable string.
    """
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value
    # Handle 'Z' suffix and '+00:00'
    s = str(value).replace('Z', '+00:00')
    return datetime.fromisoformat(s)


def _build_category_templates(initial_state):
    """Convert the YAML initial_state block to category_templates for build_shared_state.

    Datetime strings in state values are automatically parsed.
    """
    templates = {}
    for cat, sections in initial_state.items():
        templates[cat] = {}
        for section, values in sections.items():
            parsed = {}
            for k, v in values.items():
                if isinstance(v, str) and ('T' in v or 'Z' in v):
                    try:
                        parsed[k] = _parse_datetime(v)
                    except (ValueError, TypeError):
                        parsed[k] = v
                else:
                    parsed[k] = v
            templates[cat][section] = parsed
    return templates


def _build_report(data, sim_config):
    """Build a serializable result dict from the final SharedState data."""

    # Final state: one dict per category with scalar values from state
    final_state = {}
    for cat in category_names():
        if cat in data:
            state = data[cat].get('state', {})
            if state:
                final_state[cat] = {
                    k: v for k, v in state.items()
                    if not isinstance(v, (dict, list))
                }

    # History: flatten as {category.variable: [values]}
    history = {}
    for cat in category_names():
        if cat in data:
            for var, values in data[cat].get('history', {}).items():
                history[f'{cat}.{var}'] = values

    return {
        'summary': {
            'scenario_id': sim_config['scenario_id'],
            't0':          sim_config['time']['t0'],
            'duration_s':  sim_config['duration_s'],
        },
        'final_state': final_state,
        'history':     history,
    }


def _json_default(obj):
    """JSON serializer for types not handled by the standard encoder."""
    if isinstance(obj, datetime):
        return obj.isoformat()
    if hasattr(obj, 'tolist'):      # numpy arrays
        return obj.tolist()
    if hasattr(obj, '__float__'):   # numpy scalars
        return float(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")
