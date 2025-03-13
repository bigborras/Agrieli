import os
import pandas as pd
import copy

def apply_weather_coef(path, weather_data, suffix):
    new_weather_data = copy.deepcopy(weather_data
                                     )
    for dir in os.listdir(path):
        year = dir[-4:] 
        irrad_coef, rain_coef = None, None 

        for subdir in os.listdir(os.path.join(path,dir)):
            subdir_path = os.path.join(path, dir, subdir)

            if os.path.isdir(subdir_path) and subdir.endswith(suffix):
                for filename in os.listdir(subdir_path):
                    file_path = os.path.join(subdir_path, filename)

                    if filename.endswith('.csv'):
                        if subdir.startswith('Irrad'):
                            irrad_coef = pd.read_csv(file_path, sep=';')
                            
                        elif subdir.startswith("Pluie"):
                            rain_coef = pd.read_csv(file_path, sep=';')

        # Ensure coefficients were found before applying
        if irrad_coef is not None and rain_coef is not None:
            original_index = new_weather_data.nyears_daily_data[year].index

            new_weather_data.nyears_daily_data[year]['Daily_rad'] = pd.Series(
                weather_data.nyears_daily_data[year]['Daily_rad'].to_numpy() * irrad_coef['Valeur'].to_numpy(),
                index=original_index
                )

            new_weather_data.nyears_daily_data[year]['Rain'] = pd.Series(
                weather_data.nyears_daily_data[year]['Rain'].to_numpy() * rain_coef['Valeur'].to_numpy(),
                index=original_index
                )
        else:
            print(f"Warning: Missing coefficient files for {year}")

    return new_weather_data

def replace_rain_with_local(weather_data, local_rain_path):
    # Load local rain records
    local_rain_data = pd.read_csv(local_rain_path, sep=',', parse_dates=['Date'], index_col='Date')

    # Iterate over years in weather data
    for year in weather_data.nyears_daily_data.keys():
        # Convert index to datetime for merging
        weather_data.nyears_daily_data[year].index = pd.to_datetime(weather_data.nyears_daily_data[year].index)

        # Update rain values only where local records exist
        weather_data.nyears_daily_data[year]['Rain'].update(local_rain_data['pluviometrie'])

    return weather_data  # Modified in place