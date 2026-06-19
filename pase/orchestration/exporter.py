"""Export a modular pipeline report to the project OutputsManager.

``run_pipeline`` returns a plain ``{summary, final_state, history}`` dict and
stays free of any storage concern. ``PipelineExporter`` is the opt-in bridge
that persists such a report into an :class:`OutputsManager` variant, reusing the
same hash-based variant deduplication as the rest of PASE.

The runner is *not* aware of this module: the dependency points one way
(exporter -> runner), so the orchestration core remains pure.
"""

import io
import json

import numpy as np

from pase.orchestration.runner import _json_default


class PipelineExporter:
    """Persist a ``run_pipeline()`` report into an :class:`OutputsManager` variant."""

    # Keys into OutputsManager.SUBDIRS.
    RESULTS = 'results'
    INPUTS = 'inputs'

    def __init__(self, outputs_manager):
        self._om = outputs_manager

    def export(self, result, *, scenario_config=None, variant=None):
        """Write one pipeline report into a reused-or-new variant.

        result          : dict returned by ``run_pipeline``
                          (``{summary, final_state, history}``).
        scenario_config : resolved scenario dict. Used as the variant input
                          fingerprint (its hash selects/creates the variant) and
                          stored for traceability. If ``None``, a minimal
                          fingerprint is derived from ``summary``.
        variant         : optional explicit variant name (else hash-based).

        Returns the variant root :class:`~pathlib.Path`.
        """
        summary = result.get('summary', {})

        self._om.setup_variant_from_inputs(
            self._fingerprint(summary, scenario_config), variant=variant
        )

        # Traceability: store the resolved scenario alongside its hash.
        if scenario_config is not None:
            self._save_json(self.INPUTS, 'scenario_config.json', scenario_config)

        self._save_json(self.RESULTS, 'summary.json', summary)
        self._save_json(self.RESULTS, 'final_state.json', result.get('final_state', {}))

        scalar_history, grid_history = self._split_history(result.get('history', {}))
        self._save_json(self.RESULTS, 'history_scalars.json', scalar_history)
        for key, values in grid_history.items():
            self._save_npy(self.RESULTS, f'history_{key}.npy', values)

        return self._om.variant_root

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    @staticmethod
    def _fingerprint(summary, scenario_config):
        """Build a JSON-native inputs dict for variant hashing."""
        if scenario_config is not None:
            return _jsonable(scenario_config)
        return _jsonable({
            'scenario_id': summary.get('scenario_id'),
            't0':          summary.get('t0'),
            'duration_s':  summary.get('duration_s'),
        })

    @staticmethod
    def _split_history(history):
        """Partition history series into scalar (JSON) and grid (.npy) ones."""
        scalars, grids = {}, {}
        for key, values in history.items():
            (grids if _is_grid_series(values) else scalars)[key] = values
        return scalars, grids

    def _save_json(self, sub, name, data):
        # OutputsManager.save_json has no custom encoder, so numpy scalars and
        # datetimes would fail. Encode here with the runner's serializer and
        # write through the bytes API instead.
        blob = json.dumps(data, indent=2, default=_json_default).encode('utf-8')
        self._om.save_bytes(sub, name, blob)

    def _save_npy(self, sub, name, values):
        buf = io.BytesIO()
        np.save(buf, np.asarray(values))
        self._om.save_bytes(sub, name, buf.getvalue())


def _is_grid_series(values):
    """True if a history series holds array (grid) values rather than scalars."""
    if not isinstance(values, (list, tuple)):
        return False
    for v in values:
        if v is None:
            continue
        return isinstance(v, np.ndarray) or getattr(v, 'ndim', 0) >= 1
    return False


def _jsonable(obj):
    """Recursively coerce a config tree to JSON-native types (for hashing)."""
    return json.loads(json.dumps(obj, default=_json_default))
