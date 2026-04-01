#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
#Authors : Roxane Bruhwyler (roxane.bruhwyler@uliege.be or roxane.bruhwyler@hotmail.com) and Benoît Stalport
#This file is part of the PASE software, and is distributed under the MIT license.

from datetime import datetime, timedelta
import pandas as pd
import csv
import json
import requests
import time
import math
import numpy as np
import os

            
def get_n_years_daily_WD(WD, freq_deter, CO2_data):
    
    nyears_daily_data = {}
              
    if freq_deter == 8760 or freq_deter == 8784:
        n = 1
    elif freq_deter == 35040 or freq_deter == 35136:
        n = 4
    elif freq_deter == 52560 or freq_deter == 52704:
        n = 6

    for year in WD.keys():
        
        msg = 'Computation of daily weather data for year '+str(year)
        print(msg)
        
        data_to_resample = WD[year]
        
        new_index = pd.date_range(str(year)+"-01-01 00:00:00",
                                  str(year)+"-12-31 00:00:00",
                                  freq='D')
       
        daily_rad = ((data_to_resample['G(h)'].resample('D').sum())
                     *60*(60/n)*10**-6).tolist()                          # W/m² to MJ/m²            
        min_temp = data_to_resample['T2m'].resample('D').min().tolist()
        max_temp = data_to_resample['T2m'].resample('D').max().tolist()
        mean_temp = data_to_resample['T2m'].resample('D').mean().tolist()
        mean_WS = data_to_resample['WS10m'].resample('D').mean().tolist()
        daily_rain = data_to_resample['Precip'].resample('D').sum()
        vap_press_HR = np.array(data_to_resample['RH'].resample('D').mean())
        
        es = 6.112*np.exp((17.62*np.array(mean_temp))/(243.12+np.array(mean_temp)))
        vap_press_hPa = ((vap_press_HR/100)*es).tolist()
        
        daily_weather = pd.DataFrame({'Daily_rad': daily_rad,
                                     'Avg_temp': mean_temp,
                                     'Min_temp': min_temp,
                                     'Max_temp': max_temp,
                                     'Rain': daily_rain,
                                     'Avg_WS_2m': mean_WS,
                                     'Vap_press': vap_press_hPa},
                                     index=new_index)
        
        daily_weather['year'] = daily_weather.index.year
        daily_weather = daily_weather.merge(CO2_data, on='year', how='left')
        daily_weather = daily_weather.drop('year', axis=1)
        daily_weather = daily_weather.set_index(new_index)

        nyears_daily_data[year] = daily_weather
        
    return nyears_daily_data
        
        
           
