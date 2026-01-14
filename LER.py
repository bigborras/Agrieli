# -*- coding: utf-8 -*-
"""
Created on Mon Nov 10 14:40:33 2025

@author: ROLAND DUMONCEAU
"""
import numpy as np
from pase.DATA_MANAGEMENT.weather_data_provider import Weather_data
from pase.PHOTOVOLTAICS.configuration import PV_Configuration_3D
from pase.ENVIRONMENT.light import Sun_positions_sampled, Sun_positions, Light
from pase.ENVIRONMENT.sky_model import ReinhartSky
from pase.ENVIRONMENT.light import Ray_casting_scene
from pase.ENVIRONMENT.mesh import Mesh
from pase.PHOTOVOLTAICS.production import PV_Production
from pase.CROPS.run_crop_simulations import run_crop_simu



class LerCalculation:
    """
    Class for the calculation of the LER (Land Equivalent Ratio) of an agrivoltaic
    field (AV) with the formula used in the article of Bruhwyler Roxane:
    "Modelling light-sharing in agrivoltaics: the open-source Python Agrivoltaic
    Simulation Environment (PASE 1.0)" (DOI: 10.1007/s10457-024-01090-8,
    Permalien: https://hdl.handle.net/2268/324372)
    We will use the ratio of the fresh crop yield of an agrivoltaic field (AV)
    and the crop fresh yieldfully agricultural field (AG) plus the ratio between
    the photovoltaic production of an agrivoltaic field (AV) and the photovoltaic
    production of an photovoltaic central (PC).
    """

    def __init__(self, crop_config_AG,
                 PV_params_LER,
                 Loc_1=None,
                 Loc_1_LER=None,
                 crop_config=None,
                 option_2D=1,
                 PV_prod_AV=None,
                 agro_results=None):
        """
        Parameters:
        crop_config_AG : Agricultural configuration for pure agricultural system (AG)
        PV_params_LER : Photovoltaic parameters for photovoltaic central (PC)
        Loc_1 : optional, Location parameters from main script (AV system), can be used for this LER script
        Loc_1_LER : optional, New location parameters for LER calculation (if different from Loc_1)
        crop_config : optional, Crop configuration for agrivoltaic system (AV), not used if same localisation than main script
        option_2D : default=1, Spatialization option (0: no 2D, 1: 2D spatialization)
        PV_prod_AV : optional, Calculated PV production for AV system (MW·h/year) in main script. 
                        Used if same localisation than main script
        agro_result : optional, Calculated fresh crop yield for AV system (gr/m²) in main script. 
                        Used if same localisation than main script
        """
        self.crop_config_AG = crop_config_AG
        self.PV_params_LER = PV_params_LER
        self.Loc_1 = Loc_1
        self.Loc_1_LER = Loc_1_LER
        self.Loc_1_LER_option = Loc_1_LER['Option_New_Location']
        self.crop_config = crop_config
        self.option_2D = option_2D
        self.PV_prod_AV_input = PV_prod_AV
        self.crop_yield_AV_input = agro_results

        # Extract main script results for PV production [MW*h] and fresh crop yield [gr/m²]
        if PV_prod_AV is not None:
            self.PV_prod_AV_input = PV_prod_AV["P_central"].sum()

        if agro_results is not None:
            self.crop_yield_AV_input = np.mean(list(agro_results[next(iter(agro_results))]
                                                    ['Fresh_yield'].values())[-1])

        # Validation of the new location and already calculated parameters in the main script
        if self.Loc_1_LER is not None and self.Loc_1_LER_option == 1:
            if PV_prod_AV is not None or agro_results is not None:
                raise ValueError(
                    "ERROR: You provided the calculated agrivoltaic results (PV_prod_AV or agro_results) "
                    "but also specified a new location (Loc_1_LER['Option_New_Location'] == 1). "
                    "With a new location, AV results must be recalculated. "
                    "Please set PV_prod_AV=None and agro_results=None or Loc_1_LER['Option_New_Location'] == 0")

        #Execute the calculation:
        self.run_all()

    def setup_weather_data(self):
        if self.Loc_1_LER_option == 0:
            self.Loc_1_LER = self.Loc_1

        self.WD_LER = Weather_data(
            self.Loc_1_LER['Latitude'],
            self.Loc_1_LER['Longitude'],
            self.Loc_1_LER['SimulationStartingYear'],
            self.Loc_1_LER['SimulationEndingYear'],
            self.Loc_1_LER['WeatherDataOption'],
            self.Loc_1_LER['WeatherFileName'],
            self.Loc_1_LER['DailyWeatherFileName'])

    def setup_mesh(self):
        self.Mesh_AV = Mesh()
        self.Mesh_AV.add_plane_ground_regular_meshes(self.Loc_1_LER['Xmin_InterestZone'],
                                                     self.Loc_1_LER['Xmax_InterestZone'],
                                                     self.Loc_1_LER['Ymin_InterestZone'],
                                                     self.Loc_1_LER['Ymax_InterestZone'],
                                                     self.Loc_1_LER['dX_InterestZone'],
                                                     self.Loc_1_LER['dY_InterestZone'],
                                                     flag="crop")

    def setup_sun_positions_sampled(self):
        self.Sun_positions_samp_AV = Sun_positions_sampled(
            self.Loc_1_LER['Latitude'],
            self.Loc_1_LER['Longitude'],
            self.Loc_1_LER['PrecisionLevelOnSunPosition'],
            self.Loc_1_LER['LocationName'],
            len(self.WD_LER.nyears_data[str(self.Loc_1_LER['SimulationStartingYear'])]),
            self.Loc_1_LER['TimeZone'])

    def setup_sun_positions_complete(self):
        self.Sun_positions_complete = Sun_positions(
            self.Loc_1_LER['Latitude'],
            self.Loc_1_LER['Longitude'],
            len(self.WD_LER.nyears_data[str(self.Loc_1_LER['SimulationStartingYear'])]),
            self.Loc_1_LER['TimeZone'])

    def setup_discrete_sky(self):
        self.discrete_sky = ReinhartSky(MF=self.Loc_1_LER['MF']).reinhart_patches

    def setup_light_instance(self):
        self.Light_instance = Light(
            self.WD_LER.nyears_data,
            self.Sun_positions_complete,
            self.Loc_1_LER['DiffuseSkyType'])

    def setup_pv_configuration(self):
        self.PV_1_3Dconfig_AV = PV_Configuration_3D(
            self.PV_params_LER,
            self.Sun_positions_samp_AV.solar_vector,
            visualization=False)

    def setup_L(self):
        self.L_LER = Ray_casting_scene(
            mesh=self.Mesh_AV,
            geometry=self.PV_1_3Dconfig_AV.PV_central_PD,
            discrete_sky = self.discrete_sky)

        self.L_LER.get_light_maps(
            self.Sun_positions_samp_AV.solar_vector,
            visualization=False,
            Sun_P_map_to_visualize=3)

        self.L_LER.get_daily_irradiation_map(
            self.Sun_positions_samp_AV.SP,
            self.Light_instance.data,
            False,
            self.Loc_1_LER['SimulationStartingYear'],
            5)

    def calculation_crop_yield_AV(self):
        #Calculation of the yield of an agrivoltaic field [gr/m²]
        #Uses calculated value in main script if available, otherwise computes it.

        if self.Loc_1_LER_option == 0:
            self.crop_yield_AV = self.crop_yield_AV_input
            print(f"Main script calculated fresh crop yield AV: {self.crop_yield_AV:.2f} gr/m²")

        elif self.Loc_1_LER_option == 1:
            self.agro_results_AV = run_crop_simu(
                self.crop_config,
                self.option_2D,
                self.WD_LER.nyears_daily_data,
                self.L_LER.daily_irr_spat,
                self.Loc_1_LER)

            self.crop_yield_AV = np.mean(list(self.agro_results_AV[next(
                iter(self.agro_results_AV))]['Fresh_yield'].values())[-1])
            print(f"LER script calculated fresh crop yield AV: {self.crop_yield_AV:.2f} gr/m²")

        return self.crop_yield_AV

    def calculation_crop_yield_AG(self):
        #Calculation of the yield of a fully agricultural field in grammes per square meters [gr/m²]
        #Can use predefined value or compute it.
        if self.crop_config_AG['Option_simulation'] == 0:
            self.crop_yield_AG = self.crop_config_AG['crop_yield_AG'] * 100
            print(f"Using predefined fresh crop yield AG: {self.crop_yield_AG:.2f} gr/m²")

        elif self.crop_config_AG['Option_simulation'] == 1:
            self.agro_results_AG = run_crop_simu(self.crop_config_AG,
                                                  self.option_2D,
                                                  self.WD_LER.nyears_daily_data,
                                                  self.L_LER.daily_irr_spat,
                                                  self.Loc_1_LER)

            self.crop_yield_AG = np.mean(list(self.agro_results_AG[next(
                iter(self.agro_results_AG))]['Fresh_yield'].values())[-1])
            print(f"Calculated fresh crop yield AG: {self.crop_yield_AG:.2f} gr/m²")

        return self.crop_yield_AG

    def calculation_pv_prod_AV(self):
        #Calculation of the electric photovoltaic yearly production for an agrivoltaic system in MW·h per year
        #Uses main script calculated value if available, otherwise computes it.
        if self.Loc_1_LER_option == 0:
            self.PV_prod_AV = self.PV_prod_AV_input
            print(f"Using main script calculated photovoltaic production AV: {self.PV_prod_AV:.2f} MW·h/year")

        elif self.Loc_1_LER_option == 1:
            self.PV_prod_agrivol = PV_Production(self.PV_params_LER)
            self.PV_prod_agrivol.get_several_years_of_electricity_production(
                self.Sun_positions_complete,
                self.Light_instance.data,
                self.WD_LER.nyears_data)
            total = 0
            years = self.PV_prod_agrivol.production.keys()
            for year in years:
                total += self.PV_prod_agrivol.production[year]['P_central'].sum()

            self.PV_prod_AV = total / len(years)
            print(f"LER script calculated photovoltaic production AV: {self.PV_prod_AV:.2f} MW·h/year")

        return self.PV_prod_AV

    def calculation_pv_prod_PC(self):
        #Calculation of the electric photovoltaic yearly production for a photovoltaic central in MW·h
        #Can use predefined value based on area or compute it with new PV system.
        if self.PV_params_LER['Option_New_PV_system'] == 0:
            area = ((self.Loc_1_LER['Xmax_InterestZone'] + abs(self.Loc_1_LER['Xmin_InterestZone']))
                   * (self.Loc_1_LER['Ymax_InterestZone'] + abs(self.Loc_1_LER['Ymin_InterestZone'])))
            self.PV_prod_PC = (self.PV_params_LER['Average_PV_production'] / 10000) * area
            print(f"Using predefinded photovoltaic production PC: {self.PV_prod_PC:.2f} MW·h/year")

        elif self.PV_params_LER['Option_New_PV_system'] == 1:
            self.PV_prod_photocentr = PV_Production(self.PV_params_LER)
            self.PV_prod_photocentr.get_several_years_of_electricity_production(
                self.Sun_positions_complete,
                self.Light_instance.data,
                self.WD_LER.nyears_data)

            total = 0
            years = self.PV_prod_photocentr.production.keys()
            for year in years:
                total += self.PV_prod_photocentr.production[year]['P_central'].sum()

            self.PV_prod_PC = total / len(years)
            print(f"Calculated photovoltaic production PC: {self.PV_prod_PC:.2f} MW·h/year")

        return self.PV_prod_PC

    def calculation_LER(self):
        #Calculate the Land Equivalent Ratio (LER)
        #LER = a * (crop_yield_AV / crop_yield_AG) + (PV_prod_AV / PV_prod_PC)
        crop_ratio = self.crop_yield_AV / self.crop_yield_AG
        pv_ratio = self.PV_prod_AV / self.PV_prod_PC

        self.LER_value = (self.crop_config_AG['a'] * crop_ratio) + pv_ratio

        self.LER_data = {"LER_value": self.LER_value,
                         "Crop yield ratio (AV/AG)": crop_ratio, 
                         "PV production ratio (AV/PC)": pv_ratio,
                         "a (Area loss due to AV system)": self.crop_config_AG['a'],
                         "Crop yield Agrivoltaic system": self.crop_yield_AV, 
                         "Crop yield Agricultural system": self.crop_yield_AG, 
                         "PV production Agrivoltaic system": self.PV_prod_AV, 
                         "PV production Photovoltaic central": self.PV_prod_PC}

        print(f'\nThe Land Equivalent Ratio (LER) for this system is {self.LER_value:.2f}.')

        return self.LER_value

    def run_all(self):
        #Execute all calculations in the correct order to compute LER.
        if self.Loc_1_LER_option == 0:
            if self.crop_config_AG['Option_simulation'] == 0:
                if self.PV_params_LER['Option_New_PV_system'] == 0:
                    self.calculation_crop_yield_AV()
                    self.calculation_crop_yield_AG()
                    self.calculation_pv_prod_AV()
                    self.calculation_pv_prod_PC()
                    self.calculation_LER()

                elif self.PV_params_LER['Option_New_PV_system'] == 1:
                    self.setup_weather_data()
                    self.setup_sun_positions_complete()
                    self.setup_light_instance()
                    self.calculation_crop_yield_AV()
                    self.calculation_crop_yield_AG()
                    self.calculation_pv_prod_AV()
                    self.calculation_pv_prod_PC()
                    self.calculation_LER()

            elif self.crop_config_AG['Option_simulation'] == 1:
                if self.PV_params_LER['Option_New_PV_system'] == 0:
                    self.setup_weather_data()
                    self.setup_mesh()
                    self.setup_sun_positions_sampled()
                    self.setup_discrete_sky()
                    self.setup_light_instance()
                    self.setup_pv_configuration()
                    self.setup_L()
                    self.calculation_crop_yield_AV()
                    self.calculation_crop_yield_AG()
                    self.calculation_pv_prod_AV()
                    self.calculation_pv_prod_PC()
                    self.calculation_LER()

                elif self.PV_params_LER['Option_New_PV_system'] == 1:
                    self.setup_weather_data()
                    self.setup_mesh()
                    self.setup_sun_positions_sampled()
                    self.setup_sun_positions_complete()
                    self.setup_discrete_sky()
                    self.setup_light_instance()
                    self.setup_pv_configuration()
                    self.setup_L()
                    self.calculation_crop_yield_AV()
                    self.calculation_crop_yield_AG()
                    self.calculation_pv_prod_AV()
                    self.calculation_pv_prod_PC()
                    self.calculation_LER()

        elif self.Loc_1_LER_option == 1:
            self.setup_weather_data()
            self.setup_mesh()
            self.setup_sun_positions_sampled()
            self.setup_sun_positions_complete()
            self.setup_discrete_sky()
            self.setup_light_instance()
            self.setup_pv_configuration()
            self.setup_L()
            self.calculation_crop_yield_AV()
            self.calculation_crop_yield_AG()
            self.calculation_pv_prod_AV()
            self.calculation_pv_prod_PC()
            self.calculation_LER()
