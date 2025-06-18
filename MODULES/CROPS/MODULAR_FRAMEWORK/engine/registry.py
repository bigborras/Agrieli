import numpy as np
import pint
from MODULES.CROPS.MODULAR_FRAMEWORK.run_simulation import ureg, Q_


class SharedState(dict):
    def __init__(self, grid_shape: tuple):
        super().__init__()
        self.shape = grid_shape
        self.units = {}  # var_name → unit (pint.Unit)

    def register(self, name, unit: pint.Unit, init, shape=None, dtype=float):
        shape = shape or self.shape
        if name in self:
            raise KeyError(f"Variable '{name}' already registered")

        self.units[name] = unit

        init_array = np.full(shape, init, dtype)
        quantity = Q_(init_array, unit)

        # Bypass __setitem__ to avoid KeyError during initial registration
        super().__setitem__(name, quantity)

    def __setitem__(self, key, value):
        """Update variable value (NumPy array only), checking shape."""
        if key not in self.units:
            raise KeyError(f"Variable '{key}' not registered in SharedState")
            
        if not isinstance(value, Q_):
            raise TypeError(f"value.magnitude for '{key}' must be a Pint Quantity")

        existing_quantity = super().__getitem__(key)
        
        
        if hasattr(value.magnitude, 'shape'):
            if value.magnitude.shape != existing_quantity.magnitude.shape:
                raise ValueError(f"Shape mismatch for '{key}': "
                                 f"expected {existing_quantity.magnitude.shape}, got {value.shape}")

        # Replace only the magnitude, preserve unit
        unit = self.units[key]
        updated_quantity = Q_(value, unit)

        super().__setitem__(key, updated_quantity)
        

        