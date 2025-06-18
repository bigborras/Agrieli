from MODULES.CROPS.MODULAR_FRAMEWORK.modules.base import Module
from MODULES.CROPS.MODULAR_FRAMEWORK.run_simulation import ureg, Q_
import numpy as np


class TestModule(Module):
    """
    Simple exponential growth of biomass for testing purposes.
    """
    requires = ['biomass']
    provides = ['biomass']
    params = {'growth_rate': 1.01 / ureg.day}
    
    def initialize(self, state):
        pass
    
    def advance(self, dt, state, timeseries_inputs=None):
        dt = Q_(dt)  # Ensure dt is a pint Quantity
        growth_rate = self.params['growth_rate']

        # Ensure state['biomass'] is a pint Quantity
        biomass = Q_(state['biomass'])

        # Apply exponential growth: biomass_new = biomass * exp(growth_rate * dt)
        growth_factor = np.exp((growth_rate * dt).to('').magnitude)
        state['biomass'] = biomass * growth_factor