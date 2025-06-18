import numpy as np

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
        yearly_data = yearly_data.T          # shape: (n_days, n_cells)
        irradiance_list.append(yearly_data)

    data = np.vstack(irradiance_list)        # shape: (n_total_days, n_cells)

    return {'irradiance': data}, dates

def weather_data_to_timeseries(pase_weather_data):
    years = list(pase_weather_data.keys())

    dates = []
    data_dict = {}

    for year in years:
        df = pase_weather_data[year].sort_index()  # Ensure chronological order
        dates.extend(df.index.to_list())

        for col in df.columns:
            if col not in data_dict:
                data_dict[col] = []
            data_dict[col].append(df[col].values)

    # Concatenate values across years for each variable
    for var in data_dict:
        data_dict[var] = np.concatenate(data_dict[var], axis=0)

    dates = np.array(dates, dtype='datetime64[D]')

    return data_dict, dates
    
