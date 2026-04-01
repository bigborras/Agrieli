# -*- coding: utf-8 -*-
"""
Created on Wed Mar  4 16:58:03 2026

@author: Roxane Bruhwyler
"""

import pandas as pd
import numpy as np
from pase.DATA_MANAGEMENT import weather_data_provider_ssp370
#from python_modules import generate_java_stics_files

def generate_WD_Gembloux_ssp370():
        
    # Spécifiez le chemin de votre fichier et le séparateur
    nom_fichier = 'climate/Gembloux-EC3-ssp370.txt'
    separateur = ' '  # Exemple : si les colonnes sont séparées par des tabulations
    
    # Créez le DataFrame
    colonnes = ["year", "month", "day", "hour",
                "SurfTemp", "T2m", "RH", "WS",
                "Precip", "SolarRad", "?", "??"]
    
    index = pd.date_range("01-01-2020 01:00:00", "01-01-2101 00:00:00", freq='1H')
    
    
    
    df = pd.read_csv(nom_fichier, delim_whitespace=True, header=None, 
                     decimal='.', names=colonnes)
    
    test = pd.to_datetime(
        dict(year=df["year"].astype(int),
             month=df["month"].astype(int),
             day=df["day"].astype(int))
    ) + pd.to_timedelta((df["hour"] - 1), unit="h")
    
    df['datetime'] = test
    df = df.set_index(test)
    
    date_min = df["datetime"].min()
    date_max = df["datetime"].max()
    toutes_les_heures = pd.date_range(start=date_min, end=date_max, freq="H")
    df_complet = pd.DataFrame({"datetime": toutes_les_heures}).merge(df, on="datetime", how="left").set_index(index)
    
    
    mask_feb29 = (df_complet.index.month == 2) & (df_complet.index.day == 29)
    dates_feb29 = df_complet.index[mask_feb29]
    val_cols = [c for c in df_complet.columns] #if c not in ("year", "month", "day", "hour", "datetime")]
    
    for col in val_cols:
        # on soustrait 1 jour aux dates (donc 28 février du même an)
        prev_dates = dates_feb29 - pd.Timedelta(days=1)
    
        # on ne garde que les dates réellement présentes dans l'index (sécurité)
        valid_prev = prev_dates.intersection(df_complet.index)
    
        # on affecte uniquement là où la date précédente existe
        for d_prev in valid_prev:
            d_next = d_prev + pd.Timedelta(days=1)
            df_complet.loc[d_next, col] = df_complet.loc[d_prev, col]
            
    df_complet = df_complet.drop('datetime', axis=1)
    
    ### Replace data from 2020 to 2025 by the one from Bernard Longdoz, Lonzee.
    index2 = pd.date_range("01-01-2021 00:00:00", "31-12-2021 23:30:00", freq='30min')
    df_2021 = pd.read_excel('climate/BE-Lon - 2021.xlsx').set_index(index2).filter(items=['Ta', 'VPD', 'SW_in', 'Prec', 'Wind Speed', 'CO2'])
    agg_rules = {
        "Ta": "mean",
        "VPD": "mean",
        "SW_in": "sum",
        "Prec": "sum",
        "Wind Speed": "mean",
        "CO2": "mean"
    }
    
    columnss=["Avg_temp", "Vap_press", "Daily_rad", "Rain", "Avg_WS_2m", "CO2"]
    
    df_daily_2021 = df_2021.resample("D").agg(agg_rules)
    df_daily_2021["SW_in"] = df_daily_2021["SW_in"]*(60*(60/2)*10**-6)
    df_daily_2021.columns = columnss
    df_daily_2021["Min_temp"] = df_2021["Ta"].resample("D").min()
    df_daily_2021["Max_temp"] = df_2021["Ta"].resample("D").max()
    
    index2 = pd.date_range("01-01-2020 00:00:00", "31-12-2020 23:30:00", freq='30min')
    df_2020 = pd.read_excel('climate/BE-Lon - 2020.xlsx').set_index(index2).filter(items=['Ta', 'VPD', 'SW_in', 'Prec', 'Wind Speed', 'CO2'])
    df_daily_2020 = df_2020.resample("D").agg(agg_rules)
    df_daily_2020["SW_in"] = df_daily_2020["SW_in"]*(60*(60/2)*10**-6)
    df_daily_2020.columns = columnss
    df_daily_2020["Min_temp"] = df_2020["Ta"].resample("D").min()
    df_daily_2020["Max_temp"] = df_2020["Ta"].resample("D").max()
    
    index2 = pd.date_range("01-01-2022 00:00:00", "31-12-2022 23:30:00", freq='30min')
    df_2022 = pd.read_excel('climate/BE-Lon - 2022.xlsx').set_index(index2).filter(items=['Ta', 'VPD', 'SW_in', 'Prec', 'Wind Speed', 'CO2'])
    df_daily_2022 = df_2022.resample("D").agg(agg_rules)
    df_daily_2022["SW_in"] = df_daily_2022["SW_in"]*(60*(60/2)*10**-6)
    df_daily_2022.columns = columnss
    df_daily_2022["Min_temp"] = df_2022["Ta"].resample("D").min()
    df_daily_2022["Max_temp"] = df_2022["Ta"].resample("D").max()
    
    index2 = pd.date_range("01-01-2023 00:00:00", "31-12-2023 23:30:00", freq='30min')
    df_2023 = pd.read_excel('climate/BE-Lon - 2023.xlsx').set_index(index2).filter(items=['Ta', 'VPD', 'SW_in', 'Prec', 'Wind Speed', 'CO2'])
    df_daily_2023 = df_2023.resample("D").agg(agg_rules)
    df_daily_2023["SW_in"] = df_daily_2023["SW_in"]*(60*(60/2)*10**-6)
    df_daily_2023.columns = columnss
    df_daily_2023["Min_temp"] = df_2023["Ta"].resample("D").min()
    df_daily_2023["Max_temp"] = df_2023["Ta"].resample("D").max()
    
    index2 = pd.date_range("01-01-2024 00:00:00", "31-12-2024 23:30:00", freq='30min')
    df_2024 = pd.read_excel('climate/BE-Lon - 2024.xlsx').set_index(index2).filter(items=['Ta', 'VPD', 'SW_in', 'Prec', 'Wind Speed', 'CO2'])
    df_daily_2024 = df_2024.resample("D").agg(agg_rules)
    df_daily_2024["SW_in"] = df_daily_2024["SW_in"]*(60*(60/2)*10**-6)
    df_daily_2024.columns = columnss
    df_daily_2024["Min_temp"] = df_2024["Ta"].resample("D").min()
    df_daily_2024["Max_temp"] = df_2024["Ta"].resample("D").max()
    
    
    index2 = pd.date_range("01-01-2025 00:00:00", "31-07-2025 23:30:00", freq='30min')
    df_2025 = pd.read_excel('climate/BE-Lon - 2025 draft.xlsx').set_index(index2).filter(items=['Ta', 'VPD', 'HR', 'SW_in', 'Prec', 'Wind Speed', 'CO2'])
    agg_rules = {
        "Ta": "mean",
        "VPD": "mean",
        "HR": "mean",
        "SW_in": "sum",
        "Prec": "sum",
        "Wind Speed": "mean",
        "CO2": "mean"
    }
    columnss=["Avg_temp", "Vap_press", "HR", "Daily_rad", "Rain", "Avg_WS_2m", "CO2"]
    df_daily_2025 = df_2025.resample("D").agg(agg_rules)
    df_daily_2025["SW_in"] = df_daily_2025["SW_in"]*(60*(60/2)*10**-6)
    df_daily_2025.columns = columnss
    df_daily_2025["Min_temp"] = df_2025["Ta"].resample("D").min()
    df_daily_2025["Max_temp"] = df_2025["Ta"].resample("D").max()
    es = 6.112*np.exp((17.62*np.array(df_daily_2025['Avg_temp']))/(243.12+np.array(df_daily_2025['Avg_temp'])))
    df_daily_2025["Vap_press"] = ((df_daily_2025['HR']/100)*es).tolist()
    
    
    df_complet = df_complet.rename(columns={
                        "SolarRad": "G(h)",
                        "WS": "WS10m"
                                            })
    
    new_row = df_complet.iloc[[0]].copy()
    new_row.index = new_row.index - pd.Timedelta(hours=1)
    print(new_row)
    df_complet = pd.concat([new_row, df_complet])
            
    df_complet['year'] = df_complet['year'].astype('int')
    WD = {annee: data for annee, data in df_complet.groupby("year")}
    del WD[2101]
    
    
    
    CO2_data = pd.read_excel('climate/Gembloux-EC3 & MPI-ssp370.xlsx', sheet_name='Composition atmosphère ssp370', index_col=0)
    CO2_data = CO2_data.loc[2020:2100, 'CO2']
    CO2_data['year'] = CO2_data.index 
    
    daily_WD = weather_data_provider_ssp370.get_n_years_daily_WD(WD, 8760, CO2_data)
    
    
    daily_WD[2020] = df_daily_2020
    daily_WD[2021] = df_daily_2021
    daily_WD[2022] = df_daily_2022
    daily_WD[2023] = df_daily_2023
    daily_WD[2024] = df_daily_2024
    
    return WD, daily_WD


#x, y = generate_WD_Gembloux_ssp370()