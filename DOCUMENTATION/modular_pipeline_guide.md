# Developer guide — PASE modular pipeline

## Scope

This guide describes the architecture and conventions of the PASE modular pipeline (the modular crop-model core). It is for developers who want to:
- understand the execution flow,
- add a new process,
- configure and run a scenario.

---

## Overview

```
Scenario YAML
      │
      ▼
build_shared_state(...)   ← grids injected by the calling script
      │
      ▼
ProcessRegistry.validate_workflow(...)
      │  (execution-ordered process list)
      ▼
WorkflowScheduler.build_plan(...)
      │  (plan [(t_s, process_id), ...])
      ▼
Orchestrator.run(...)
      │  tick by tick: resolve inputs → run → write state+history
      ▼
Final SharedState  →  JSON report (runner.py)
```

`validate_workflow`, `WorkflowScheduler` and `build_plan` are **internal steps of `Orchestrator.run`**: `run_pipeline` (or `Orchestrator.run`) performs the whole chain for you — you do not call those three separately. The diagram shows the logical sequence, not an API you orchestrate by hand.

---

## Components and files

| Component | File | Role |
|---|---|---|
| `SharedState` | `pase/shared_state.py` | Shared data contract |
| `IOField` / `ProcessSpec` | `pase/processes/spec.py` | A process's contract |
| `BaseProcessModel` | `pase/processes/model.py` | Base class to implement a process |
| `ProcessRegistry` | `pase/processes/registry.py` | Registry + workflow validation |
| `AggregationRegistry` | `pase/orchestration/aggregations.py` | Multi-frequency aggregation functions |
| `WorkflowScheduler` | `pase/orchestration/scheduler.py` | Temporal execution plan |
| `Orchestrator` | `pase/orchestration/orchestrator.py` | Tick-by-tick execution |
| `run_pipeline` | `pase/orchestration/runner.py` | YAML → JSON runner |
| Toy processes | `pase/processes/toy.py` | 9 demonstration models |
| `SpatialCropGrowthModel` | `pase/processes/spatial_crop.py` | Crop growth driven by a spatial irradiance grid |
| `IrradianceMapModel`, `PanelArray`, `build_panel_irradiance_model` | `pase/processes/irradiance_adapter.py` | Spatial PV irradiance: serve a precomputed shading map; build it from panel geometry |

---

## 1. SharedState

Canonical structure:

```python
{
    'meta': {
        'scenario_id': 'my_scenario',
        'time_base':   'UTC',
        'units':       {},
        'grids':       {'crop': M, 'soil': M},  # dict of Mesh
    },
    'time': {'t0': datetime(..., tzinfo=utc), 't': 0, 'dt_s': 900},
    # optional categories:
    'climate':    {'state': {}, 'history': {}, 'units': {}},
    'soil':       {'state': {}, 'history': {}, 'units': {}},
    'crop':       {'state': {}, 'history': {}, 'units': {}},
    'management': {'state': {}, 'history': {}, 'units': {}},
    'animal':     {'state': {}, 'history': {}, 'units': {}},
}
```

The clock block also carries the calendar fields derived from `t0 + t` (`datetime`, `month`, `day_of_year`) — see `source='time'` below.

Construction:

```python
from pase.shared_state import build_shared_state, SharedState

data = build_shared_state(
    scenario_id = 'my_scenario',
    t0          = datetime(2026, 1, 1, tzinfo=timezone.utc),
    dt_s        = 900,
    categories  = ['climate', 'soil', 'crop'],
    grids       = {'crop': M, 'soil': M},
    category_templates = {
        'crop': {'state': {'start': datetime(2026, 3, 1, tzinfo=timezone.utc)}},
    },
)
ss = SharedState(data)
```

Important rules (enforced by `validate_shared_state`):
- `meta.grids['crop']` is required when the `crop` category is present.
- `meta.grids['soil']` is required when the `soil` category is present.
- `animal.state.animals` (a dict) is required when the `animal` category is present.

Model-specific initial state values (e.g. a growth model's crop calendar) are provided through `category_templates` or the process parameters; they are not part of the `SharedState` contract.

---

## 2. Implementing a new process

Subclass `BaseProcessModel` and call `build_spec()`:

```python
from pase.processes.spec import IOField
from pase.processes.model import BaseProcessModel

class MyProcess(BaseProcessModel):
    process_id = 'crop.my_calc'
    frequency  = 'daily'
    description = "Example: biomass accumulation."

    # Model parameters. The runner instantiates the class via
    # MyClass(**process_parameters[process_id]) read from the YAML (see § Parameters).
    def __init__(self, efficiency=1e-6, initial_biomass=0.0):
        self.efficiency      = efficiency
        self.initial_biomass = initial_biomass

    def inputs(self):
        return [
            IOField('climate.radiation_w_m2', 'W/m^2', aggregation='mean'),
            IOField('soil.water_mm',          'mm'),
            IOField('crop.my_output',         'kg/m^2'),  # self-reference: previous-step value
        ]

    def outputs(self):
        return [
            IOField('crop.my_output', 'kg/m^2'),
        ]

    def run(self, inputs):
        # First tick: a self-reference with no prior value is None.
        biomass = inputs['crop.my_output']
        if biomass is None:
            biomass = self.initial_biomass
        radiation = inputs['climate.radiation_w_m2'] or 0.0
        water     = inputs['soil.water_mm']          or 0.0
        return {'crop.my_output': biomass + radiation * water * self.efficiency}

spec = MyProcess().build_spec()
```

Conventions:
- An output key must start with a canonical category prefix (`crop.xxx`).
- `run(inputs)` receives exactly the identifiers declared in `inputs()` (the key, or the `alias` when one is set).
- `run(inputs)` must return **exactly** the keys declared in `outputs()`.
- A non-`optional` output must produce a value (`None` is rejected at runtime).
- To read the previous step's state, declare the process's own output key as an input (self-reference).

### Model parameters (constructor)

The runner builds each model as `MyClass(**process_parameters[process_id])`, where `process_parameters[process_id]` is the scenario's YAML sub-dictionary. Therefore:
- declare your parameters as **named arguments** of `__init__` (with defaults) and store them on `self`;
- the YAML keys must match the argument names **exactly**; an unknown key raises an explicit `TypeError` (naming the process and the class).

### Execution order (`requires`)

By default the execution order is derived from **data flow**: a producer runs before its consumers (topological sort). When a process must run before another **without** a data dependency between them — a scientific-validity constraint — declare it through the `requires` class attribute, a list of `process_id`s that must run before this one:

```python
class MyProcess(BaseProcessModel):
    process_id = 'crop.my_calc'
    frequency  = 'daily'
    requires   = ['management.rotation']   # runs after rotation, with no data link
```

Each listed `process_id` must exist in the workflow, otherwise `validate_workflow` raises. Not to be confused with `explicit_order` (§4): in inferred mode `explicit_order` only breaks ties between same-rank processes, whereas `requires` imposes a real ordering edge in the dependency graph.

### Per-process private state

A model is instantiated once and its `run()` is called every tick, so any attribute stored on the instance (`self._x`) persists across ticks and is **private to the process**: it is not part of the SharedState contract — not declared as an `IOField`, not validated, not written to state/history, not visible to other processes. Use it for internal scratch and cross-tick accumulators (e.g. compartment ages, the intermediate per-cell arrays of a tightly-coupled growth computation).

Declare an `IOField` only for **genuine exchange variables** — values another process consumes, or that belong in the output report. A long `run()` that keeps its intermediates as locals or `self` attributes is fine: do not split a computation that is intrinsically coupled just to shorten it. The modular boundary should follow meaningful exchange variables, not internal steps.

### Initial state & first tick

At the very first tick of a variable, its history is empty. For a **self-reference** (an input that is also an output of the same process), the orchestrator therefore supplies `None`. Handle this case by falling back to an initial value — typically a constructor parameter:

```python
biomass = inputs['crop.my_output']
if biomass is None:           # first tick: no prior value yet
    biomass = self.initial_biomass
```

There is no dedicated initialization method: initial state is set through the model parameters (or, for structural fields, through `category_templates`).

**Reset pattern (crop rotation).** Beyond the first tick, an accumulated state must also be reset when the crop changes. The convention: an upstream process (e.g. `RotationManagementModel`) emits a `crop.changed` signal (1 on the first tick of a new crop — and at start-up — 0 otherwise) plus the start value `crop.initial_biomass_kg_m2`; the state process combines that signal with the `None` guard:

```python
crop_changed = inputs['crop.changed'] or 0
biomass      = inputs['crop.biomass_kg_m2']
if crop_changed or biomass is None:          # start-up OR rotation
    biomass = inputs['crop.initial_biomass_kg_m2']
```

### `IOField` parameters

| Parameter | Inputs | Outputs | Role |
|---|---|---|---|
| `key` | ✓ | ✓ | Namespaced key `category.variable` (required). |
| `unit` | ✓ | ✓ | Unit string (`'W/m^2'`, `'-'` for dimensionless). |
| `source` | ✓ | — | `'shared_state'` (default), `'external'` (data injected outside the workflow, dependency validation bypassed), or `'time'`. |
| `aggregation` | ✓ | — | Reduction of a producer window (see below). Forbidden on an output. |
| `kind` | ✓ | ✓ | `'scalar'` (default) or `'grid'` (numpy ndarray aligned on a grid). |
| `grid_key` | ✓ | ✓ | Name of the `Mesh` in `meta.grids`; **required** when `kind='grid'`, **must** be `None` when `kind='scalar'`. A grid input **must** declare the same `grid_key` as its producer's output — otherwise an error is raised before execution (a mismatched `grid_key` would mix cells from distinct surfaces). |
| `optional` | ✓ | ✓ | Input: no producer required, falls back to `default`. May combine with `aggregation` (no producer → `default`; with a producer → aggregated). |
| `default` | ✓ | — | Value used when `optional` and no producer is present. |
| `alias` | ✓ | — | Alternative name under which the value is exposed to `run()` (see "Reading one key through several aggregations"). Forbidden on an output. |

#### Units and conversion

When a producer and a consumer of the same key declare **different but dimensionally compatible** units, the value is **converted automatically** into the consumer's unit by a multiplicative factor precomputed once per run (e.g. a producer in `kg/m^2` read as `g/m^2` is multiplied by 1000; applied to scalars and grids alike). The factor composes with `aggregation='integral'` (the producer's effective unit becomes `unit × second`, e.g. `W/m^2` integrated → `MJ/m^2`).

> **Restricted unit checks (minimal version).** Validation allows only **multiplicative** conversions. **Affine / offset** units (`°C`↔`K`, `°C`↔`°F`) are not converted: such a producer/consumer pair is **rejected at validation** with an explicit error (declare multiplicatively compatible units, e.g. `K` on both sides). Dimensionless units (`''`, `'-'`, `'1'`) are treated as a 1:1 ratio. Validation stays **dimensional**: it does not check the physical soundness of an aggregation (summing temperatures is possible and meaningless).

#### `source='time'`

Reads directly from `SharedState['time']` (the simulation clock); no producer is required. The key **must** start with `time.`. Available keys:

```python
IOField('time.t',           's', source='time')   # elapsed time since t0, seconds
IOField('time.t0',          '-', source='time')   # start datetime (UTC)
IOField('time.dt_s',        's', source='time')   # base step, seconds
IOField('time.datetime',    '-', source='time')   # current datetime (t0 + t)
IOField('time.month',       '-', source='time')   # calendar month (1-12)
IOField('time.day_of_year', '-', source='time')   # day of year (1-366)
```

`time.datetime`, `time.month` and `time.day_of_year` are derived from the clock once per tick (from `t0 + t`), so calendar-driven models (annual reset of a temperature sum, monthly crop coefficient, dated cut/fertilisation) need not rebuild the date in every `run()`.

### Frequencies and aggregation

| Case | Behaviour |
|---|---|
| Producer same frequency as consumer | Direct read from `state` |
| Producer finer (e.g. quarter_hourly → daily) | `aggregation` required on the input |
| Producer coarser (e.g. daily → hourly) | Allowed: the consumer reads the last available value |

The aggregated window holds the `N = consumer_period / producer_period` values produced before the current tick (anchored on a snapshot taken at the start of the tick, so it is independent of intra-tick execution order).

#### Built-in aggregation functions

| Name | Result | Typical use |
|---|---|---|
| `'last'` | last value of the window | instantaneous state |
| `'mean'` | mean | temperature, mean radiation |
| `'sum'` | sum | cumulative fluxes (precipitation) |
| `'max'` | maximum (element-wise) | maximum temperature |
| `'min'` | minimum (element-wise) | minimum temperature |
| `'integral'` | `sum × producer_period_s` | integrates a **rate** (e.g. W/m² → J/m²/day), independent of the base step |

`'integral'` is *period-aware*: the orchestrator passes it the producer period in seconds, sparing every model a manual conversion via `time.dt_s`. All functions operate element-wise, so they work identically on scalars and on grids (`kind='grid'`). Custom functions can be added via `AggregationRegistry.register(name, func, period_aware=False, cumulative=False)` (`period_aware=True` to receive `period_s`; `cumulative=True` to mark a sum-like reduction subject to the warm-up below).

> **Concrete example — a "per-day" value emitted "per step".** `ClimateForcingModel` receives `precip_mm_per_day` (a daily total) but emits it **spread over its steps** (`precip_mm_per_day / steps_per_day`) at each tick. A `daily` consumer with `aggregation='sum'` reconstructs the exact total. Takeaway: a parameter expressed "per day" can be produced "per step" — the `sum` aggregation restores the total on the consumer side.

#### Start-up: incomplete cumulative window (warm-up)

At the start of a simulation, a consumer **coarser** than its producer does not yet have a full window of history (e.g. a monthly integrator, at the first tick, does not see 30 days of data). A **cumulative** aggregation (`sum`, `integral`) would be under-counted there. The socle therefore produces **no invalid value**: the process is **skipped** until its first window is full (its `run()` is not called), and a **warm-up 0** is appended to its outputs' history to keep series **index-aligned** across same-frequency variables. `state` is **not** written (so a self-reference's `None` guard keeps working).

Takeaways:
- a cumulative consumer's series starts with one (or more) warm-up `0`s, then the full windows; treat those leading `0`s as "not yet defined", not as a measurement;
- `0` being the additive identity of `sum`/`integral`, these zeros do not bias a downstream cumulative;
- an **optional** cumulative input with a partial window falls back to its `default` (instead of skipping the process);
- an **intensive** aggregation (`mean`/`last`/`max`/`min`) is never skipped: it simply aggregates whatever is available.

#### Reading one key through several aggregations (`alias`)

The same producer can feed a process through several aggregations by declaring the key several times with distinct `alias`es:

```python
def inputs(self):
    return [
        IOField('climate.temperature_c', 'degC', aggregation='mean', alias='climate.tmean'),
        IOField('climate.temperature_c', 'degC', aggregation='max',  alias='climate.tmax'),
        IOField('climate.temperature_c', 'degC', aggregation='min',  alias='climate.tmin'),
    ]

def run(self, inputs):
    amplitude = inputs['climate.tmax'] - inputs['climate.tmin']
    ...
```

Without `alias`, two inputs sharing the same key trigger a validation error (duplicate input identifier).

---

## 3. Registering and validating a workflow

```python
from pase.processes.registry import ProcessRegistry

registry = ProcessRegistry()
registry.register_many([spec_a, spec_b, spec_c])

sorted_specs = registry.validate_workflow(
    processes        = [spec_a, spec_b, spec_c],
    required_outputs = ['crop.biomass_kg_m2'],
    external_inputs  = {'climate.radiation_w_m2'},
)
```

`validate_workflow` collects all errors before raising and returns the list in execution order (dependencies before consumers). It also accepts an optional `explicit_order`; see § 4 for how a *total* order switches it to manual mode.

#### `source='external'` vs `external_inputs`

Two complementary mechanisms for inputs **with no producer** in the workflow; either one bypasses dependency validation:
- `IOField(..., source='external')` — declared **on the field**, in the process code: marks this input as supplied outside the pipeline.
- `external_inputs` — a **set of keys** passed to `validate_workflow` (and read from `workflow.external_inputs` in the YAML): declares at the workflow level which keys are injected from outside.

Use `source='external'` when the field is *always* external by nature; `external_inputs` when it is the **scenario** that decides a given key is supplied externally (e.g. a forcing injected by the calling script).

> **Units of external inputs.** Since an external input has no producer in the workflow, **no unit conversion is applied**: the injected value must already be in the unit declared by the consuming `IOField`. That contract is the caller's responsibility (validation cannot check it).

---

## 4. Running the pipeline

```python
from pase.orchestration.orchestrator import Orchestrator

orchestrator = Orchestrator(registry)
data = orchestrator.run(
    ss,
    specs,
    duration_s       = 86400 * 7,
    required_outputs = ['crop.biomass_kg_m2'],
    explicit_order   = ['climate.forcing', 'soil.water_balance', 'crop.growth'],
)
```

### Two ordering modes

The intra-tick execution order is governed by `explicit_order` (read from `workflow.explicit_order` in the YAML). There are **two modes**, selected by whether `explicit_order` lists *every* process in the workflow:

**Inferred order** — `explicit_order` is absent or lists only *some* processes. The execution order is derived by a topological sort of the data dependencies (a producer runs before its consumers), so you do not order dependencies yourself. A *partial* `explicit_order` only breaks ties between independent same-rank processes. In this mode the socle **polices** the order: it detects cycles, requires each key to have a single producer, and rejects a same-frequency consumer placed before its producer (e.g. "explicit_order places 'crop.growth' before its dependency 'climate.forcing'").

**Manual order** — `explicit_order` lists *every* process (a *total* order). The modeller then fully owns the sequence and the socle executes it **verbatim**: the topological sort and cycle detection are skipped, the same-frequency inversion guard is **disabled**, and a key may be written by **several** processes in turn (read-modify-write). This deliberately allows same-tick feedback between two processes — a read returns the current state (today's value if the producer already ran this tick, otherwise the previous tick's value), the semantics of a hand-written monolithic loop. The shipped demo scenarios list all processes, so they run in manual mode; their graph is descending, so the verbatim order is already correct.

> In manual mode the ordering guards are off **on purpose**: an incorrect order silently reads a stale value instead of raising — you own the order. Use the inferred mode (drop some processes from `explicit_order`, or omit it entirely) if you want the socle to derive and check the order for you.

**History keeps one value per tick per variable.** When a key is written more than once in a tick (read-modify-write, or two producers in manual mode), the later write **overwrites** that tick's history entry instead of appending a second one, so series stay index-aligned across same-frequency variables (the aggregation windows and warm-up padding rely on this). `state` always reflects the latest write.

---

## 5. Running a scenario from YAML

Each `processes` entry declares its implementation via the `impl` key (`'module:Class'` or `'module.Class'`), which the runner imports dynamically and instantiates with its `process_parameters`. **There is no implicit fallback to the toy models**: a process with neither `impl` nor an instance supplied via `model_provider` is a configuration error.

```yaml
processes:
  - id: climate.forcing
    impl: pase.processes.toy:ClimateForcingModel
  - id: crop.growth
    impl: pase.processes.toy:CropGrowthModel

process_parameters:
  climate.forcing:                       # inline parameters
    temperature_c: 20.0
  crop.growth: params/crop.yaml          # reference: parameters in a dedicated file
```

#### Per-model parameters in separate files

For complex models, a process's parameters can be moved to a dedicated YAML instead of being inline. A `process_parameters` entry's value is then a **string = path** (resolved relative to the scenario) to a file holding that model's parameters **under its own `process_id` key**:

```yaml
process_parameters:
  crop.growth:    params/crop.yaml        # → params/crop.yaml[crop.growth]
  soil.water:     params/soil_block.yaml  # grouping: same file…
  crop.phenology: params/soil_block.yaml  # …different key
```
```yaml
# params/soil_block.yaml
soil.water:     {field_capacity_mm: 120}
crop.phenology: {gdd_base: 5}
```

Several models may point to the same file (each reads its own key). Because each model is referenced **exactly once**, a parameter always has a single source: no silent override is possible. A referenced file is not itself re-routed (one level deep). Inline and reference forms mix freely across models.

A complete, runnable example: `INPUTS/SCENARIOS/modular_demo_split_params.yaml` (and its `INPUTS/SCENARIOS/params/` folder) — a variant of `modular_demo.yaml` showing a per-model file (`climate`, `animal`) and grouped files (`management`, `soil`).

A process can also be supplied "live" via `model_provider` (`{process_id: instance}`) — handy for weather/spatial adapters; in that case the supplied instance takes precedence over the `impl` key.

```python
from pase.ENVIRONMENT.mesh import Mesh
from pase.orchestration.runner import run_pipeline

M = Mesh()
M.add_rectangular_surface(width=10.0, height=10.0, density=1.0, name='field')

result = run_pipeline(
    config_path = 'INPUTS/SCENARIOS/modular_demo.yaml',
    grids       = {'crop': M, 'soil': M},
    output_path = 'OUTPUTS/result.json',
)
```

Grids are not defined in the YAML — they are built by the calling script and injected via `grids` (only needed when the `crop`/`soil` categories are declared).

### Spatial (agrivoltaic) models

For PV/agrivoltaic scenarios the package ships two spatial components, both usable like any other process:

- **`SpatialCropGrowthModel`** (`pase.processes.spatial_crop`) — a drop-in replacement for the scalar `crop.growth` that reads `climate.irradiance_grid` (`kind='grid'`, MJ/m²/day per cell) instead of a scalar radiation, and uses its spatial mean to drive the canopy. PV shading is therefore implicit: shaded cells receive less irradiance. It takes no constructor argument, so it is declarable from YAML:

  ```yaml
  - id: crop.growth
    impl: pase.processes.spatial_crop:SpatialCropGrowthModel
  ```

- **`IrradianceMapModel`** (`pase.processes.irradiance_adapter`) — serves a precomputed per-cell irradiance map at each tick as `climate.irradiance_grid`. It needs a ray-traced lookup, so it is supplied via `model_provider`, not `impl`. `PanelArray` + `build_panel_irradiance_model` (same module) build that model from named panel-geometry parameters (tilt, azimuth, number of rows, row pitch, size, density), so comparing layouts is a parameter sweep rather than editing geometric code. The ground mesh and weather data are injected by the caller (runtime objects, not YAML values). See `INPUTS/SCENARIOS/modular_demo_spatial.yaml` and `example_weather_adapter.py`.

### Exporting output to `OutputsManager`

`run_pipeline` returns a `{summary, final_state, history}` report and, via `output_path`, can write it **flat into a single JSON**. For richer storage — per-variant deduplication, large spatial series — use `PipelineExporter`, the opt-in bridge to `OutputsManager`:

```python
from pase.DATA_MANAGEMENT.OUTPUT.outputs_manager import OutputsManager
from pase.orchestration.exporter import PipelineExporter

# `result`: the report returned by run_pipeline (see the example above — remember
#           to pass `grids=` if the scenario declares crop/soil categories).
# `cfg`   : the scenario config (dict, e.g. yaml.safe_load of the file), used as the
#           variant's identity fingerprint.
om = OutputsManager('demo', 2026, 2026)          # location_name, sim years
PipelineExporter(om).export(result, scenario_config=cfg)
```

The export opens (or reuses) a **variant** whose identity is the hash of `scenario_config` — two runs with identical inputs share the same folder; different inputs create a new variant. It then writes into the `4-results/` sub-folder: `summary.json`, `final_state.json`, `history_scalars.json`, and one `.npy` file per **grid** series (`history_<category.variable>.npy`, better suited to spatial fields than JSON). The supplied `scenario_config` is kept in `1-inputs/scenario_config.json` for traceability. A variant name can be forced (`variant='run_A'`) instead of the auto-incremented `variant_XX`.

The runner stays independent of `OutputsManager` (the dependency goes one way only): the export is therefore entirely optional.

### Base step (`dt_s`) and frequencies

Two distinct notions:
- `frequency` (on the model) = how often the process runs. Values shipped as standard: `quarter_hourly`, `hourly`, `daily`, `weekly`, `monthly` (any other value is rejected at `ProcessSpec` construction). The set is an **open registry**: an integrator can add a frequency at import time via `register_frequency(name, period_s)` (see the technical reference).
- `dt_s` = the **base step** of the clock, in seconds.

**`dt_s` is derived automatically and is not configurable.** It is a derived quantity, not a parameter: the runner computes it as the **gcd of all process periods** — the largest step that aligns every process onto the time grid. Example: `quarter_hourly` (900 s) + `daily` → `dt_s = 900`; `weekly` + `monthly` → `dt_s = 86400`. `simulation.time` requires (and accepts) only `t0`: declaring a `dt_s` key in the YAML is **rejected** by schema validation. `duration_s` must be a multiple of the derived `dt_s` (hence a multiple of the gcd of the periods).

> **`monthly` convention (MVP).** A `monthly` period is **a fixed 30 days** (2,592,000 s), not a calendar month. Over a long simulation, 12 monthly steps cover 360 days: a drift of about 5 days per year accumulates, with no warning. For multi-year calendar-aligned balances, prefer a finer frequency and a month counter in the model.
>
> Corollary — **non-divisible frequencies.** Aggregating a `weekly` producer into a `monthly` consumer truncates the window to 4 weeks out of ~4.28 (30 days ≠ a whole number of weeks). For a **cumulative** aggregation (`sum`, `integral`) this is a silent under-count → **rejected at validation**. For an **intensive** aggregation (`mean`, `last`, `max`, `min`) the value stays approximately right → **allowed with a warning**. Prefer frequencies where the consumer period is an integer multiple of the producer period (e.g. `daily` → `monthly`).

### Minimal runnable scenario

The smallest complete scenario: one category, one self-sufficient process (no input to produce), no grid required.

```yaml
simulation:
  scenario_id: minimal
  # dt_s is derived automatically (here 900 s, since ClimateForcingModel is quarter_hourly).
  time: {t0: "2026-01-01T00:00:00Z"}
  duration_s: 604800            # 7 days (multiple of the derived dt_s)
  categories: [climate]
processes:
  - id: climate.forcing
    impl: pase.processes.toy:ClimateForcingModel
process_parameters:
  climate.forcing: {temperature_c: 20.0, radiation_w_m2: 300.0, precip_mm_per_day: 0.0}
```

```python
from pase.orchestration.runner import run_pipeline
result = run_pipeline('minimal.yaml')   # no grids: no crop/soil category
print(result['final_state'])
```

### Test helpers (`toy.py`)

To quickly assemble a full workflow from the 9 toy models without rewriting each instantiation:
- `build_toy_models(process_parameters=None)` → list of `BaseProcessModel` instances (parameters overridable per `process_id`).
- `build_toy_specs(process_parameters=None)` → list of `ProcessSpec` ready for `ProcessRegistry.register_many(...)` then `validate_workflow(...)`.

---

## Best practices

- Name I/O keys as `category.variable` (e.g. `soil.water_mm`).
- **Choosing a output's namespace (category)**: the category reflects the *domain* of the quantity, not the process that computes it. A reference ET belongs to climate (`climate.et0_mm`); a soil water store belongs to soil (`soil.water_mm`); biomass belongs to the crop (`crop.biomass_kg_m2`). Valid categories: `climate`, `soil`, `crop`, `management`, `animal`.
- **Units**: free string, `'-'` (or `''`/`'1'`) for dimensionless. Validation is **dimensional** (via Pint) between a producer and its consumer — the strings may differ if the dimensions match (e.g. `'W/m^2'` integrated → `'J/m^2'`). Prefer standard Pint units (`'W/m^2'`, `'kg/m^2'`, `'mm'`, `'kg/ha'`, `'degC'`) and avoid inventing ambiguous composites (e.g. `'degC.day'`).
- Use `aggregation='sum'` for cumulative fluxes (precipitation), `'mean'` for means (temperature, radiation), `'integral'` to integrate a rate (W/m² → J/m²).
- For state accumulated over several steps (biomass, water), declare the output key as an input with `source='shared_state'` and handle the first-tick `None` (see § Initial state).
- **Several models acting on one quantity — the "delta" pattern.** A key may have only **one producer**: declaring the same output (e.g. `crop.biomass_kg_m2`) in two processes raises a validation error ("produced by both …"). To couple several effects, each model writes its **own effect** under a distinct key (e.g. `crop.biomass_delta_growth`, `crop.biomass_delta_grazing`), and **a single integrator process** reads those effects (+ the previous state via `source='shared_state'`) and produces the cumulated quantity. This is the pattern used by the toy models' animal→biomass feedback (animal consumption read by `crop.growth`). (In manual ordering mode, an alternative is a same-tick read-modify-write of the shared key — see § 4.)
- Do not store business logic in `SharedState`: it carries values, not rules.
