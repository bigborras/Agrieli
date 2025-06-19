import importlib
import inspect
import yaml
import pint
from pathlib import Path
from typing import Tuple, List, Dict, Any
from dataclasses import dataclass

import numpy as np

from MODULES.CROPS.MODULAR_FRAMEWORK.engine.registry import SharedState
from MODULES.CROPS.MODULAR_FRAMEWORK.engine.timeseries_inputs import TimeSeriesInputs

from MODULES.CROPS.MODULAR_FRAMEWORK.run_simulation import ureg, Q_

# ------------------------------------------------------------------
# Helper dataclass for run control
# ------------------------------------------------------------------
@dataclass
class RunConfig:
    start:   np.datetime64
    end:     np.datetime64
    dt:      pint.Quantity
    shape:   Tuple
    inits:   Dict[str, Any]
    modules: List[Dict[str, Any]]      # path + params
    variables_to_save: List[str]
    
# ------------------------------------------------------------------
# public entry point ------------------------------------------------
# ------------------------------------------------------------------
def run_simulation(cfg_file: str | Path, timeseries_inputs: TimeSeriesInputs=None) -> dict:
    cfg = _parse_cfg(cfg_file, timeseries_inputs)
    engine = SimulationEngine(cfg, timeseries_inputs)
    engine.initialize()
    engine.run()
    engine.finalize()
    return engine.data

# ------------------------------------------------------------------
class SimulationEngine:
    """Drives the timestep-loop and orchestrates plug-in modules."""

    # -------------- construction ----------------------------------
    def __init__(self, cfg: RunConfig, timeseries_inputs: TimeSeriesInputs = None):
        self.cfg      = cfg
        self.shape    = cfg.shape
        self.state    = SharedState(self.shape)
        self.timeseries_inputs = timeseries_inputs
        self.input_vars = set(timeseries_inputs.data.keys()) if timeseries_inputs else set()
        
    # -------------- prepare simulation ----------------------------
    def initialize(self):
        # -------- Register initial variables --------
        self.state.register(name="timestep", unit=ureg.dimensionless, init=0, shape=(1))
        for var_name, init in self.cfg.inits.items():
            self.state.register(name=var_name, unit=init.units, init=init.magnitude)
            
        # --------------- load modules ---------------
        self.modules  = self._load_modules(self.cfg.modules)
        self._order_modules()
        
        # ----------- load time variables ------------
        dt_seconds = self.cfg.dt.to("seconds").magnitude
        self.dt_np = np.timedelta64(int(dt_seconds), "s")  # store it for reuse
        self.nsteps = int((self.cfg.end - self.cfg.start) // self.dt_np) + 1
        self.time = self.cfg.start
        
        for mod in self.modules:
            mod.initialize(self.state)
            
        # ----- check variables to save validity ------
        if self.cfg.variables_to_save:
            valid_vars = []
            for var in self.cfg.variables_to_save:
                if var not in self.state:
                    print(f"Warning: Variable '{var}' is listed in 'variables_to_save' but is not registered in SharedState before run() — removing it.")
                else:
                    valid_vars.append(var)
            self.cfg.variables_to_save = valid_vars
        
        # ------- initialize output dictionnary -------
        self.data = {'date':[]} 
        for var in self.cfg.variables_to_save:
            self.data[var] = []
            
    # -------------- main loop -------------------------------------
    def run(self):
        for step in range(self.nsteps + 1):
            self.data['date'].append(self.time)
            
            for var in self.cfg.variables_to_save:
                self.data[var].append(self.state[var])
                    
            for mod in self.modules:
                mod.advance(self.cfg.dt, self.state, self.timeseries_inputs)
                self.state["timestep"] = Q_(step, ureg.dimensionless)
            self.time += self.dt_np

    # -------------- teardown --------------------------------------
    def finalize(self):
        pass
        
    
    # ---- module loading ------------------------------------------
    def _load_modules(self, module_cfgs):
       modules = []
       for spec in module_cfgs:
           mod_cls = _import_symbol(spec["path"])
           params = spec.get("params", {})
           mod_inst = mod_cls(params=params)
            
           modules.append(mod_inst)
       return modules
   
    # ---- module orderind -----------------------------------------
    def _order_modules(self):
        """Topologically sort modules so all `requires` are satisfied."""
        provided = set(self.state.keys()) | self.input_vars
        ordered  = []
        remaining = self.modules.copy()

        while remaining:
            progress = False
            for m in remaining[:]:
                if set(getattr(m, "requires", [])) <= provided:
                    ordered.append(m)
                    provided.update(getattr(m, "provides", []))
                    remaining.remove(m)
                    progress = True
            if not progress:
                bad = ", ".join(m.__class__.__name__ for m in remaining)
                raise RuntimeError(f"Circular or unsatisfied deps among: {bad}")

        self.modules = ordered
   
# ------------------------------------------------------------------
# ------------------------- helpers --------------------------------
# ------------------------------------------------------------------
def _parse_cfg(file: Path, timeseries_inputs: TimeSeriesInputs | None = None) -> RunConfig:
    raw = _load_yaml(file)
    sim = raw["simulation"]

    if sim == "from pase":
        if timeseries_inputs is None:
            raise ValueError("TimeSeriesInputs must be provided when simulation is 'from pase'")
        return _parse_cfg_from_timeseries(raw, timeseries_inputs)
    else:
        return _parse_cfg_explicit(raw)
    
def _parse_cfg_explicit(raw: dict):
    sim = raw["simulation"]
    
    start = np.datetime64(sim["start_date"])
    end = np.datetime64(sim["end_date"])

    # Parse dt using Pint
    dt = Q_(sim["dt"])
    
    # Parse shape
    shape = tuple(sim["shape"])

    # Parse inits using Pint
    inits = {}
    for key, val in raw.get("inits", {}).items():
        try:
            value = val["value"]
        except KeyError:
            raise KeyError(f"'value' key missing for '{key}'")
    
        if "unit" not in val:
            response = input(f"No unit specified for {key}. Set to dimensionless ? (yes/no): ").strip().lower()
            if response == "yes":
                inits[key] = Q_(value)  # dimensionless
            else:
                raise KeyError(f"Unit missing for key '{key}' and user chose not to set dimensionless. Add unit in config file.")
        else:
            inits[key] = Q_(value, val["unit"])
            

    # Parse module params with Pint
    modules = []
    for entry in raw["modules"]:
        path = entry["path"]
        params = {
            k: Q_(v) if isinstance(v, str) else v
            for k, v in entry.get("params", {}).items()
        }
        modules.append({"path": path, "params": params})
        
    # Parse variables to save at runtime
    try:
        variables_to_save = raw['variables_to_save']
    except KeyError:
        variables_to_save = []

    return RunConfig(start=start, end=end, dt=dt, shape=shape, inits=inits, modules=modules, variables_to_save=variables_to_save)

def _parse_cfg_from_timeseries(raw: dict, timeseries_inputs: TimeSeriesInputs) -> RunConfig:
    if "irradiance" not in timeseries_inputs.data:
        raise ValueError("Cannot infer shape: 'irradiance' not found in TimeSeriesInputs")
    
    irradiance = timeseries_inputs.data["irradiance"] 
    if irradiance.ndim != 2:
        raise ValueError("Expected irradiance to be 2D: (n_cells, time)")

    n_cells, n_times = irradiance.shape
    shape = (n_cells,)
    
    dates = timeseries_inputs.dates
    
    start = dates[0]
    end = dates[-1]
    dt = dates[1] - dates[0]
    dt_days = dt.astype('timedelta64[D]').item()

    # Create pint quantity
    dt_pint = dt_days.days * ureg.day
    
    # Parse inits using Pint
    inits = {}
    for key, val in raw.get("inits", {}).items():
        try:
            value = val["value"]
        except KeyError:
            raise KeyError(f"'value' key missing for '{key}'")
    
        if "unit" not in val:
            response = input(f"No unit specified for {key}. Set to dimensionless ? (yes/no): ").strip().lower()
            if response == "yes":
                inits[key] = Q_(value)  # dimensionless
            else:
                raise KeyError(f"Unit missing for key '{key}' and user chose not to set dimensionless. Add unit in config file.")
        else:
            inits[key] = Q_(value, val["unit"])
            

    # Parse module params with Pint
    modules = []
    for entry in raw["modules"]:
        path = entry["path"]
        params = {
            k: Q_(v) if isinstance(v, str) else v
            for k, v in entry.get("params", {}).items()
        }
        modules.append({"path": path, "params": params})
        
    # Parse variables to save at runtime
    try:
        variables_to_save = raw['variables_to_save']
    except KeyError:
        variables_to_save = []

    return RunConfig(start=start, end=end, dt=dt_pint, shape=shape, inits=inits, modules=modules, variables_to_save=variables_to_save)
    

def _load_yaml(file: Path) -> Dict[str, Any]:
        with open(file, "r") as f:
            return yaml.safe_load(f)
        
        
def _import_symbol(dotted_path: str):
    module_path, attr = dotted_path.rsplit(".", 1)
    mod  = importlib.import_module(module_path)
    sym  = getattr(mod, attr)
    if not inspect.isclass(sym):
        raise ImportError(f"{dotted_path} is not a class")
    return sym

