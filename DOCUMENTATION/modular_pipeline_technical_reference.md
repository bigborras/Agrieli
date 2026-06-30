# Technical reference — PASE modular pipeline

## Implementation status

| Area | Content | State |
|---|---|---|
| SharedState | `SharedState` — shared data contract | ✅ Implemented |
| Process spec | `ProcessSpec` / `IOField` / `ProcessRegistry` | ✅ Implemented |
| Orchestration | Orchestration / scheduling | ✅ Implemented |
| Toy models | Demonstration toy processes | ✅ Implemented |
| Runner | YAML scenario + full runner | ✅ Implemented |
| Tests | End-to-end integration tests | ✅ Implemented |
| Spatial | Packaged weather/irradiance adapters + spatial crop model | ✅ Implemented |

---

## SharedState (`pase/shared_state.py`)

### Role

`SharedState` is the data contract shared between the orchestrator and the processes. It performs no business conversion: it validates a canonical structure and exposes simple accessors to read and modify it during execution.

### Canonical structure

```python
{
    'meta': {
        'scenario_id': 'scenario_name',     # non-empty str
        'time_base':   'UTC',               # always UTC
        'units':       {},                  # global units (optional)
        'grids':       {},                  # dict of Mesh (see below)
    },
    'time': {
        't0':   datetime(2026, 1, 1, tzinfo=timezone.utc),  # UTC datetime
        't':    0,      # int >= 0, seconds elapsed since t0
        'dt_s': 3600,   # int > 0,  base step in seconds
        # calendar fields derived from t0 + t, refreshed every tick:
        'datetime':    datetime(2026, 1, 1, tzinfo=timezone.utc),  # current instant
        'month':       1,    # calendar month (1-12)
        'day_of_year': 1,    # day of year (1-366)
    },
    # optional categories, only those needed by the simulation:
    'climate':    {'state': {}, 'history': {}, 'units': {}},
    'soil':       {'state': {}, 'history': {}, 'units': {}},
    'crop':       {'state': {}, 'history': {}, 'units': {}},
    'management': {'state': {}, 'history': {}, 'units': {}},
    'animal':     {'state': {}, 'history': {}, 'units': {}},
}
```

Each category follows the same convention:
- `state`   : last computed state (current instant)
- `history` : time series of produced values (populated by the orchestrator)
- `units`   : units declared for this category's variables

The calendar fields (`datetime`, `month`, `day_of_year`) are derived by the clock from `t0 + t` at construction and on every `set_time_s` (the helper is `derive_calendar_fields`). Processes read them through `IOField(source='time')` as `time.datetime`, `time.month`, `time.day_of_year` (alongside `time.t`, `time.t0`, `time.dt_s`).

### Grids (`meta.grids`)

Grids are stored in `meta.grids` as a dict of **references** to existing `Mesh` objects (no copies, no serialization).

Two keys have constrained semantics:
- `'crop'` : 2D ground grid for crop variables — **required** when the `crop` category is present
- `'soil'` : grid for soil variables — **required** when the `soil` category is present. In the simple case (2D soil), the same `Mesh` as `crop` may be passed. In the future case (3D soil with depth), a distinct `Mesh` may be supplied.

Any other key (e.g. `'pv'`, `'structure'`) is accepted freely as a reference grid for the processes that need it (e.g. photovoltaic production).

```python
# simple case: shared 2D crop/soil grid
grids = {'crop': M, 'soil': M}

# case with an extra PV grid
grids = {'crop': M_ground, 'soil': M_ground, 'pv': M_panels}

# future case: distinct 3D soil
grids = {'crop': M_2d, 'soil': M_3d, 'pv': M_panels}
```

### Public API

**`build_shared_state(...)`**

Builds a canonical payload from normalized inputs. Unit validation is deliberately disabled at construction (call `validate_shared_state` with `validate_units=True` when needed).

```python
ss = build_shared_state(
    scenario_id = 'siguesol_2026',
    t0          = datetime(2026, 1, 1, tzinfo=timezone.utc),
    dt_s        = 900,
    categories  = ['climate', 'crop', 'soil'],
    grids       = {'crop': M, 'soil': M},
    category_templates = {
        'crop': {
            'state': {'start': datetime(2026, 3, 15, tzinfo=timezone.utc)},
            'units': {'biomass_kg_m2': 'kg/m^2'},
        },
    },
)
```

**`validate_shared_state(shared_state, *, validate_units=False)`**

Validates an existing payload. Raises `ValueError` with the full list of errors.

**`SharedState(data, *, validate=False, validate_units=False)`**

Runtime accessor over the dict. Validation is disabled by default.

```python
state = SharedState(ss)

state.get_time_s()                        # -> int
state.set_time_s(3600)                    # also refreshes the calendar fields
state.get_state('crop', 'biomass_kg_m2')  # -> value or None
state.set_state('crop', 'biomass_kg_m2', 0.45)
state.raw()                               # -> underlying mutable dict
```

---

## Process specification and registry (`pase/processes/`)

### `IOField` and `ProcessSpec` (`spec.py`)

`IOField` describes one input or output variable of a process. `ProcessSpec` is the executable contract of a process.

```python
from pase.processes.spec import IOField, ProcessSpec

spec = ProcessSpec(
    process_id = 'crop.growth',
    frequency  = 'daily',
    inputs     = [
        IOField('climate.radiation_w_m2', 'W/m^2', aggregation='mean'),
        IOField('crop.biomass_kg_m2',     'kg/m^2'),
    ],
    outputs    = [
        IOField('crop.biomass_kg_m2', 'kg/m^2'),
        IOField('crop.lai',           'm^2/m^2'),
    ],
    run = my_run_function,
)
```

Frequency registry in `spec.py` (single source = the name → period mapping). It is an **open registry**; the rank (fine vs coarse) is **derived** from the period (a shorter period = a finer frequency), so there is no separate rank table to keep in sync. API:
- `register_frequency(name, period_s)` : registers a frequency (positive integer period); raises if the name already exists or the period is invalid.
- `frequency_period_s(name)` : period in seconds (raises for an unknown name).
- `valid_frequencies()` : registered names, sorted from finest to coarsest.
- `is_valid_frequency(name)` : boolean.
- `is_total_order(process_ids, explicit_order)` : True when `explicit_order` lists every process id — the predicate that switches the registry and the scheduler to manual ordering (see Orchestration below).

Frequencies shipped as standard: `quarter_hourly` (900 s), `hourly` (3600 s), `daily` (86400 s), `weekly` (604800 s), `monthly` (2592000 s = 30 d, MVP convention).

Category registry in `shared_state.py` (same principle, single source `_CATEGORY_NAMES`, insertion order preserved): `register_category(name)`, `category_names()`, `is_valid_category(name)`. Standard categories: `climate`, `soil`, `crop`, `management`, `animal`.

### `BaseProcessModel` (`model.py`)

Abstract class to structure a process implementation. Provides `build_spec()`, which produces a ready-to-register `ProcessSpec`. A model instance is created once and reused every tick, so attributes on `self` provide per-process private state across ticks (outside the SharedState contract) — see the class docstring.

```python
from pase.processes.model import BaseProcessModel

class CropGrowth(BaseProcessModel):
    process_id = 'crop.growth'
    frequency  = 'daily'

    def inputs(self):  return [...]
    def outputs(self): return [...]
    def run(self, inputs): return {...}

spec = CropGrowth().build_spec()
```

### `ProcessRegistry` (`registry.py`)

Registry + workflow validation. `validate_workflow` returns the list in execution order, ready for the scheduler.

```python
from pase.processes.registry import ProcessRegistry

registry = ProcessRegistry()
registry.register_many(specs)

sorted_specs = registry.validate_workflow(
    processes        = specs,
    required_outputs = ['crop.biomass_kg_m2'],
    external_inputs  = {'climate.radiation_w_m2'},
    explicit_order   = None,   # a *total* order switches to manual mode (see below)
)
```

Validations performed: id uniqueness, I/O dependencies, frequency compatibility, unit compatibility (via pint), required outputs, and — in inferred mode — single producer per key and cycle detection. When `explicit_order` lists **every** process (a total order), the workflow switches to **manual mode**: the topological sort and cycle detection are skipped, and a key may be produced by several processes (read-modify- write). The unit/dimension/kind/grid/frequency checks apply in both modes.

Unit conversion (restricted): if a producer and a consumer declare same-dimension but different units, a **multiplicative factor** is precomputed (`shared_state.unit_conversion_factor`) and applied to the value in the orchestrator (scalars and grids). The dimensional transform of `integral` (rate `× second`, e.g. `W/m^2` → `J/m^2`) is centralized in `shared_state.effective_unit(unit, aggregation)` — a **single source** shared by validation (`registry`) and runtime scaling (`orchestrator`), so they never diverge. **Affine / offset** conversions (`°C`↔`K`) are **rejected at validation** — out of scope for the minimal version.

**Frequency rule**:
- producer finer than consumer → `aggregation` required on the input.
- consumer finer than producer → allowed; the consumer reads the last available value in `state` (e.g. hourly animal ← daily biomass).

---

## Orchestration (`pase/orchestration/`)

### `AggregationRegistry` (`aggregations.py`)

Built-in functions: `last`, `mean`, `sum`, `max`, `min`, `integral`. `integral` is *period-aware* (multiplies the sum by the producer period). Extensible via `register(name, func, *, period_aware=False, cumulative=False)` (`cumulative=True` marks a sum-like reduction subject to warm-up).

### `WorkflowScheduler` (`scheduler.py`)

Builds the execution plan `[(t_s, process_id), ...]` from the ordered list and the base step. Governs the intra-tick order via `explicit_order` (read from the scenario YAML). Two modes, mirroring `validate_workflow`:
- **inferred** (no / partial `explicit_order`): a same-frequency inversion guard rejects a consumer placed before its producer at the same tick;
- **manual** (total `explicit_order`, every process listed): the order is executed verbatim and the inversion guard is disabled, so deliberate same-tick feedback is allowed.

### `Orchestrator` (`orchestrator.py`)

Runs the plan tick by tick on a `SharedState`.

```python
from pase.orchestration.orchestrator import Orchestrator

orchestrator = Orchestrator(registry)
data = orchestrator.run(
    shared_state   = SharedState(ss),
    processes      = specs,
    duration_s     = 86400 * 7,     # 7 days
    explicit_order = ['climate.forcing', 'management.events',
                      'soil.water_balance', 'soil.nitrogen',
                      'crop.stress', 'crop.growth', 'animal.herd'],
)
```

For each tick:
1. Resolve inputs from `state` (or aggregate from `history`).
2. Call `spec.run(inputs)`.
3. Validate the output contract (exactly the declared keys).
4. Write to `state` and `history`.

**History — one value per tick per variable.** When a key is written more than once in a tick (read-modify-write, or two producers in manual mode), the later write overwrites that tick's history entry instead of appending a second one, so series stay index-aligned across same-frequency variables. `state` always reflects the latest write.

**Warm-up of cumulative aggregations.** If a **required** cumulative aggregated input (`sum`/`integral`) does not yet have a full window (simulation start), the process is **skipped** for that tick (no `run()` call) and a **warm-up 0** is appended to its outputs' history — to keep series **index-aligned** across same-frequency variables — **without** writing `state` (so a self-reference's `None` guard keeps working). An **optional** cumulative input falls back to its `default`. `0` being the additive identity of `sum`/`integral`, it does not bias any downstream cumulative. Details in the `orchestrator.py` docstring (section "Warm-up of cumulative aggregations").

---

## Toy processes (`pase/processes/toy.py`)

Nine demonstration models covering the 5 categories:

| Process | Frequency | Description |
|---|---|---|
| `ClimateForcingModel` | `quarter_hourly` | Constant, configurable climate values |
| `ManagementEventsModel` | `daily` | Daily irrigation and fertilization |
| `RotationManagementModel` | `daily` | Crop rotation |
| `GrazingManagementModel` | `daily` | Grazing management |
| `SoilWaterBalanceModel` | `daily` | Bucket water balance |
| `SoilNitrogenModel` | `daily` | Mineral nitrogen balance |
| `CropStressModel` | `daily` | Water and nitrogen stress indices |
| `CropGrowthModel` | `daily` | Biomass accumulation (RUE) |
| `AnimalHerdModel` | `hourly` | Grazing and excretion |

```python
from pase.processes.toy import build_toy_specs

specs = build_toy_specs({
    'climate.forcing':    {'temperature_c': 22.0, 'radiation_w_m2': 400.0},
    'soil.water_balance': {'capacity_mm': 150.0},
})
```

---

## Spatial and weather components

Packaged components used by agrivoltaic / real-weather scenarios (all declarable like any other process; the spatial ones that need precomputed data are supplied via `model_provider`).

- **`WeatherDataModel` / `build_model_provider`** (`pase/processes/weather_adapter.py`) — drive the climate category from real weather data instead of constant forcing; `build_model_provider(...)` assembles a `{process_id: instance}` provider for `run_pipeline`. Used by `example_weather_adapter.py`.
- **`IrradianceMapModel`** (`pase/processes/irradiance_adapter.py`) — serves a precomputed per-cell irradiance map at each tick as `climate.irradiance_grid` (`kind='grid'`). Lookups are built with `build_daily_lookup` / `build_hourly_lookup`.
- **`PanelArray` + `build_panel_irradiance_model`** (same module) — describe a PV array by named geometry parameters (tilt, azimuth, rows, pitch, size, density) and run the ray-tracing precomputation into a ready-to-use `IrradianceMapModel`, so comparing layouts is a parameter sweep. The ground mesh and weather data are injected by the caller.
- **`SpatialCropGrowthModel`** (`pase/processes/spatial_crop.py`) — a drop-in `crop.growth` reading `climate.irradiance_grid` (grid) instead of scalar radiation; PV shading lowers the spatial mean and hence growth. Declarable via `impl: pase.processes.spatial_crop:SpatialCropGrowthModel`.

See `INPUTS/SCENARIOS/modular_demo_spatial.yaml` and `example_weather_adapter.py`.

---

## Runner (`pase/orchestration/runner.py`)

`run_pipeline(config_path, grids=None, output_path=None, model_provider=None)` reads a YAML scenario, builds the `SharedState`, derives the base step `dt_s` (gcd of the frequencies), instantiates the processes (the `impl` field in `module:Class` or `module.Class` form), runs the orchestrator and returns a `{summary, final_state, history}` report. The JSON report is written to disk only when `output_path` is supplied. See the demo scenarios `INPUTS/SCENARIOS/modular_demo.yaml` and `modular_demo_split_params.yaml` (+ `INPUTS/SCENARIOS/params/`), and the runnable `example_modular_demo.py`.

---

## Tests

- Unit tests: `SharedState`, `ProcessSpec`, `ProcessRegistry`
- Unit tests: toy processes, aggregations, scheduler
- Integration tests: full end-to-end chain via `runner.py`
- Manual-ordering tests: `tests/ORCHESTRATION/test_manual_ordering.py` — same-tick feedback, read-modify-write, one-entry-per-tick history.
- Energy-conservation tests (the socle, not the models): `tests/ORCHESTRATION/test_energy_conservation.py` — integral invariance to the producer step, scaling per consumer window, total conservation over 210 days (lcm of the day/week/month windows).

---

## Note — `history` memory management (out of current scope)

On long simulations, each category's `history` sections can grow large. As forward-looking anticipation:

**Envisaged approach**: two complementary mechanisms, configurable from the YAML.

1. **Sliding window**: keep only the last `N` time steps in RAM.
2. **Periodic offload**: flush `history` to a file at defined intervals, building on the existing `OutputsManager` (`pase/DATA_MANAGEMENT/OUTPUT/`). The opt-in bridge `PipelineExporter` (`pase/orchestration/exporter.py`) already covers the results side of this.

**Recommended format**: HDF5 for spatial time series (native numpy, compressed, hierarchical); JSON for events and metadata.
