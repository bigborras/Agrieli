from MODULES.CROPS.MODULAR_FRAMEWORK.modules.base import Module
from MODULES.CROPS.MODULAR_FRAMEWORK.run_simulation import ureg, Q_
import numpy as np

class ET0(Module):
    """
    Computes reference evapotranspiration (ET0) using Penman-Monteith, supporting vector inputs.
    See https://www.fao.org/4/x0490e/x0490e07.htm#latent%20heat%20of%20vaporization%20(l) for details
    """
    requires = ['Avg_temp', 'Min_temp', 'Max_temp', 'Avg_WS_2m', 'Vap_press', 'irradiance', 'leaf_area_index']
    provides = ['ET0']
    params = {
        'alt': 0 * ureg.m,
        'lat': 0 * ureg.degree,
        'soil_albedo': 0.2 * ureg.dimensionless,
        'ndays': 365
    }

    def initialize(self, state):
        state.register('ET0', ureg('mm/day'), init=0.0)

    def advance(self, dt, state, timeseries_inputs=None):
        timestep = int(state['timestep'].magnitude)

        lat = self.params['lat'].to('radian').magnitude
        alt = self.params['alt'].to('meter').magnitude
        soil_albedo = self.params['soil_albedo'].magnitude
        
        date = timeseries_inputs.dates[timestep]

        # Vector inputs
        avg_T = timeseries_inputs.data['Avg_temp'][timestep].to('degC').magnitude
        min_T = timeseries_inputs.data['Min_temp'][timestep].to('degC').magnitude
        max_T = timeseries_inputs.data['Max_temp'][timestep].to('degC').magnitude
        avg_WS = timeseries_inputs.data['Avg_WS_2m'][timestep].to('m/s').magnitude
        vap_press = timeseries_inputs.data['Vap_press'][timestep].to('mbar').magnitude
        irrad = timeseries_inputs.data['irradiance'][:,timestep].to('MJ/m^2/day').magnitude
        LAI = Q_(state['leaf_area_index']).magnitude

        # Compute ET0 vector
        et0_values = self.get_ET0(avg_T, min_T, max_T, avg_WS, vap_press, irrad, LAI,
                                  date, lat, alt, soil_albedo)

        state['ET0'] = Q_(et0_values, 'mm/day')

    def get_ET0(self, avg_T, min_T, max_T, avg_WS, vap_press, irrad, LAI, date, lat, alt, soil_albedo):
        
        year = date.astype('datetime64[Y]').astype(int) + 1970
        ndays = _get_ndays_in_year(year)
        start_of_year = np.datetime64(f'{year}-01-01')

        # Compute day of year (Jday), zero-based +1 to make it 1-based
        Jday = (date - start_of_year).astype(int) + 1
        print(date)

        avg_T = np.asarray(avg_T)
        min_T = np.asarray(min_T)
        max_T = np.asarray(max_T)
        avg_WS = np.asarray(avg_WS)
        vap_press = np.asarray(vap_press)
        irrad = np.asarray(irrad)
        LAI = np.asarray(LAI)

        specific_heat = 1.013e-3
        latent_heat_vaporization = 2.45
        mw_ratio = 0.622
        solar_constant = 0.0820
        sigma = 4.903e-9
        G = 0
        crop_albedo = 0.25

        avg_T_K = avg_T + 273.16
        max_T_K = max_T + 273.16
        min_T_K = min_T + 273.16

        albedo = np.where(
            LAI < 3,
            (LAI / 3) * crop_albedo + (1 - (LAI / 3)) * soil_albedo,
            crop_albedo
        )

        delta = (4098 * 0.6108 * np.exp((17.27 * avg_T) / (avg_T + 237.3))) / ((avg_T + 237.3) ** 2)
        P = 101.3 * ((293 - 0.0065 * alt) / 293) ** 5.26
        gamma = (specific_heat * P) / (latent_heat_vaporization * mw_ratio)

        es = 0.6108 * (np.exp((17.27 * max_T) / (max_T + 237.3)) + np.exp((17.27 * min_T) / (min_T + 237.3))) / 2
        ea = vap_press / 10.0
        delta_e = np.maximum(es - ea, 0)

        dr = 1 + 0.033 * np.cos((2 * np.pi * Jday) / ndays)
        delta_s = 0.409 * np.sin(((2 * np.pi * Jday) / ndays) - 1.39)
        ws = np.arccos(-np.tan(lat) * np.tan(delta_s))
        Ra = ((24 * 60) / np.pi) * solar_constant * dr * (
            ws * np.sin(lat) * np.sin(delta_s) + np.cos(lat) * np.cos(delta_s) * np.sin(ws)
        )

        Rso = (0.75 + 2e-5 * alt) * Ra
        Rs_Rso = irrad / Rso
        Rs_Rso = np.clip(Rs_Rso, 0, 2)

        Rnl = sigma * ((max_T_K ** 4 + min_T_K ** 4) / 2) * \
              (0.34 - 0.14 * np.sqrt(ea)) * (1.35 * Rs_Rso - 0.35)

        Rns = (1 - albedo) * irrad
        Rn = Rns - Rnl

        ET0 = ((0.408 * delta * (Rn - G)) / (delta + gamma * (1 + 0.34 * avg_WS))) + \
              ((gamma * (900 / avg_T_K) * avg_WS * delta_e) / (delta + gamma * (1 + 0.34 * avg_WS)))

        ET0 = np.maximum(ET0, 0)
        return ET0
    
def _get_ndays_in_year(year):
    is_leap = (year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0))
    ndays = 366 if is_leap else 365
    
    return ndays

# https://www.fao.org/4/x0490e/x0490e07.htm#latent%20heat%20of%20vaporization%20(l)