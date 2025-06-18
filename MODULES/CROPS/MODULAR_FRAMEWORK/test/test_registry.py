import numpy as np
from engine.registry import SharedState

def test_register_biomass():
    shape = (2, 2)
    registry = SharedState(shape)

    registry.register('biomass', 'kg/ha', init=1000)

    expected = np.array([[1000.0, 1000.0],
                         [1000.0, 1000.0]])
    np.testing.assert_array_equal(registry['biomass'].magnitude, expected)

def test_setitem():
    shape = (2, 2)
    registry = SharedState(shape)

    registry.register('biomass', 'kg/ha', init=1000)

    new_value = np.array([[10000.0, 10000.0],
                         [10000.0, 10000.0]])

    registry['biomass'] = new_value

    expected = np.array([[10000.0, 10000.0],
                         [10000.0, 10000.0]])
    
    np.testing.assert_array_equal(registry['biomass'].magnitude, expected)


