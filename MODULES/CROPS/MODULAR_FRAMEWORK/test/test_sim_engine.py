# 18/06/2025 - Quick example
#To run in pase/MODULES/CROPS/MODULAR_FRAMEWORK


from engine.core import run_simulation
from engine.timeseries_inputs import TimeSeriesInputs
from utils.unpack_pase_time_series import irradiance_to_timeseries, weather_data_to_timeseries

import deepdish as dd
import pandas as pd

test_irr = dd.io.load('test/test_daily_irr.h5')
test_wd = dd.io.load('test/test_daily_WD.h5')

data, dates = irradiance_to_timeseries(test_irr)
wd, dates = weather_data_to_timeseries(test_wd)
data.update(wd)
timeseries = TimeSeriesInputs(data, dates)

results = run_simulation('config/test_config_pase.yaml', timeseries)
df = pd.DataFrame(results)
