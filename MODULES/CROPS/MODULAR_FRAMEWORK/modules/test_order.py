from modules.base import Module


class Empty1(Module):
    requires = ['var1']
    provides = ['var2']
    
    def initialize(self, state):
        pass
    
    def advance(self, dt, state, timeseries_inputs=None):
        pass
    
class Empty2(Module):
    requires = ['var2']
    provides = ['var3']
    
    def initialize(self, state):
        pass
    
    def advance(self, dt, state, timeseries_inputs=None):
        pass
    
class Empty3(Module):
    requires = ['var1', 'var2', 'var3']
    provides = ['var4']
    
    def initialize(self, state):
        pass
    
    def advance(self, dt, state, timeseries_inputs=None):
        pass
    
class Empty4(Module):
    requires = ['var2']
    provides = ['var1']
    
    def initialize(self, state):
        pass
    
    def advance(self, dt, state, timeseries_inputs=None):
        pass
    
    
    
class Empty5(Module):
    requires = ['var2']
    provides = ['var1']