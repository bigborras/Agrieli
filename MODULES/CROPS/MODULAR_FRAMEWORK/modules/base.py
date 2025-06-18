from abc import ABC, abstractmethod
from typing import Dict, Sequence, Any
from copy import deepcopy
import pint

from MODULES.CROPS.MODULAR_FRAMEWORK.engine.registry import SharedState
from MODULES.CROPS.MODULAR_FRAMEWORK.engine.timeseries_inputs import TimeSeriesInputs

from MODULES.CROPS.MODULAR_FRAMEWORK.run_simulation import ureg, Q_ 


class Module(ABC):
    """
    Minimal contract:

        requires : Sequence[str]   – variable names needed *before* advance()
        provides : Sequence[str]   – variable names guaranteed *after*  advance()
        params : Dict[str, Any]    – Parameter names and default values

    Subclasses MUST implement:
        • initialize(state, grid)   – create/validate state arrays
        • advance(dt, state, grid)  – mutate state from t to t+dt
    """
    #: Class attributes that children are expected to override
    requires: Sequence[str] = ()
    provides: Sequence[str] = ()
    params:   Dict[str, Any] = {}
    
    def __init__(self, params: Dict[str, Any] = None):
        """Override default parameter values with config file"""
        # Deep copy to avoid modifying class-level defaults
        self.params = deepcopy(self.__class__.params)

        if params:
            for k, v in params.items():
                # Attempt to parse units if value is string
                try:
                    self.params[k] = Q_(v) if isinstance(v, str) else v
                except Exception:
                    self.params[k] = v
    
    @abstractmethod
    def initialize(self, state: SharedState) -> None: ...

    @abstractmethod
    def advance(self, dt: pint.Quantity, state: SharedState, timeseries_inputs: TimeSeriesInputs = None) -> None: ...
    
    
    
    def _assert_units(self, state: SharedState, var: str, expected: pint.Unit) -> None:
        unit = state.units.get(var).units
        if unit and unit != expected:
            raise ValueError(f"{self}: '{var}' units '{unit}' ≠ expected '{expected}'")

    # Nice repr for logging
    def __repr__(self):
        cls = self.__class__.__name__
        return f"<{cls} requires={list(self.requires)} provides={list(self.provides)}>"