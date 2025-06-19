import numpy as np
from MODULES.CROPS.MODULAR_FRAMEWORK.run_simulation import ureg, Q_

def irradiance_to_timeseries(pase_irradiance):
    years = list(pase_irradiance.keys())
    start_year = int(years[0])
    end_year = int(years[-1])

    start = np.datetime64(f'{start_year}-01-01')
    end = np.datetime64(f'{end_year}-12-31') + np.timedelta64(1, 'D') 

    dates = np.arange(start, end, dtype='datetime64[D]')
    irradiance_list = []

    for year in years:
        yearly_data = pase_irradiance[year]  # shape: (n_cells, n_days)
        irradiance_list.append(yearly_data)

    irradiance_array = np.hstack(irradiance_list)        # shape: (n_total_days, n_cells)

    data = {
        'irradiance': Q_(irradiance_array, ureg.megajoule / ureg.meter**2 / ureg.day)
    }

    return data, dates

weather_units = {
    'Daily_rad': ureg.megajoule / ureg.meter**2 / ureg.day,
    'Avg_temp': ureg.degC,
    'Min_temp': ureg.degC,
    'Max_temp': ureg.degC,
    'Rain': ureg.millimeter / ureg.day,
    'Avg_WS_2m': ureg.meter / ureg.second,
    'Vap_press': ureg.hectopascal
}

def weather_data_to_timeseries(pase_weather_data):
    years = list(pase_weather_data.keys())

    dates = []
    raw_data = {var: [] for var in weather_units.keys()}

    for year in years:
        df = pase_weather_data[year].sort_index()
        dates.extend(df.index.to_list())

        for var in raw_data:
            raw_data[var].append(df[var].values)

    data = {
        var: Q_(np.concatenate(raw_data[var]), unit)
        for var, unit in weather_units.items()
    }

    dates = np.array(dates, dtype='datetime64[D]')
    return data, dates
    
