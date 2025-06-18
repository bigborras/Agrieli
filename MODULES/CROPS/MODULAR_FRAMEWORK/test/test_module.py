import numpy as np
from engine.registry import SharedState, ureg, Q_
from modules.test_module import TestModule

shape = (2, 2)
registry = SharedState(shape)

registry.register('biomass', 'kg/ha', init=1000)

def test_module():
    dt = 1 * ureg.day
    test_module = TestModule()
    test_module.advance(dt, registry)

for i in range(10):
    test_module()
    print(registry['biomass'].magnitude.mean())
    




