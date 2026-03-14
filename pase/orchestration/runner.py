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
        scenario_id, time (t0, dt_s), duration_s,
        categories, initial_state
    processes:
        list of process_ids (str) or {id: process_id_str} mappings
        (the 'frequency' key is not used — frequency is defined by the model class)
    workflow:
        explicit_order, required_outputs, external_inputs
    process_parameters:
        {process_id: {param: value}}
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from pase.sharestate import build_shared_state, SharedState, CATEGORY_NAMES
from pase.processes.registry import ProcessRegistry
from pase.orchestration.orchestrator import Orchestrator


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_pipeline_config(path):
    """Load and return a pipeline YAML config as a plain dict."""
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def run_pipeline(config_path, grids=None, output_path=None, model_provider=None):
    """Run the full modular pipeline from a YAML config file.

    config_path   : path to the scenario YAML.
    grids         : dict of Mesh references {'crop': M, 'soil': M, ...}.
                    Required when 'crop' or 'soil' categories are declared.
    output_path   : optional path to write the JSON report.
    model_provider: optional dict {process_id: BaseProcessModel instance}.
                    Defaults to the standard toy models (build_toy_models).

    Returns the result dict (summary + final_state + history).
    """
    config = load_pipeline_config(config_path)

    sim          = config['simulation']
    proc_entries = config.get('processes', [])
    workflow_cfg = config.get('workflow', {})
    proc_params  = config.get('process_parameters', {})

    # 1. Parse simulation time
    t0   = _parse_datetime(sim['time']['t0'])
    dt_s = int(sim['time']['dt_s'])
    duration_s = int(sim['duration_s'])

    # 2. Build category templates from initial_state (parse datetime strings)
    category_templates = _build_category_templates(sim.get('initial_state', {}))

    # 3. Build SharedState
    data = build_shared_state(
        scenario_id        = sim['scenario_id'],
        t0                 = t0,
        dt_s               = dt_s,
        categories         = sim.get('categories', []),
        grids              = grids or {},
        category_templates = category_templates,
    )
    ss = SharedState(data)

    # 4. Resolve process ids from entries (str or {id, frequency} mappings)
    proc_ids = [_entry_id(e) for e in proc_entries]

    # 5. Build models
    if model_provider is None:
        from pase.processes.toy import build_toy_models
        all_models = {m.process_id: m for m in build_toy_models(proc_params)}
    else:
        all_models = model_provider

    missing = [pid for pid in proc_ids if pid not in all_models]
    if missing:
        raise ValueError(
            f"No model found for process id(s): {', '.join(missing)}"
        )

    # 6. Build ProcessSpec list in declared order
    specs = [all_models[pid].build_spec() for pid in proc_ids]

    # 7. Register workflow
    registry = ProcessRegistry()
    registry.register_many(specs)

    # 8. Execute
    orchestrator = Orchestrator(registry)
    data = orchestrator.run(
        ss,
        specs,
        duration_s      = duration_s,
        required_outputs = workflow_cfg.get('required_outputs') or [],
        external_inputs  = set(workflow_cfg.get('external_inputs') or []),
        explicit_order   = workflow_cfg.get('explicit_order') or [],
    )

    # 9. Build and optionally write report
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


def _parse_datetime(value):
    """Parse an ISO-8601 UTC datetime string to a timezone-aware datetime."""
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
    for cat in CATEGORY_NAMES:
        if cat in data:
            state = data[cat].get('state', {})
            if state:
                final_state[cat] = {
                    k: v for k, v in state.items()
                    if not isinstance(v, (dict, list))
                }

    # History: flatten as {category.variable: [values]}
    history = {}
    for cat in CATEGORY_NAMES:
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
