#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
#Author : Roxane Bruhwyler (roxane.bruhwyler@uliege.be or roxane.bruhwyler@hotmail.com)
#This file is part of the PASE software, and is distributed under the MIT license.

import numpy as np
import os
import pickle
import yaml
from MODULES.user_support_tools import PASE_Logger
from MODULES.DATA_MANAGEMENT.yaml_inputs_provider import YAML_Inputs_provider, Inputs_aggregator
from MODULES.DATA_MANAGEMENT.weather_data_provider import Weather_data
from MODULES.PHOTOVOLTAICS.configuration import PV_Configuration_3D
from MODULES.ENVIRONMENT.light import Sun_positions_sampled, Sun_positions, Light
from MODULES.ENVIRONMENT.light import show_light_map2, Ray_casting_scene
from MODULES.ENVIRONMENT.mesh import Mesh
from MODULES.PHOTOVOLTAICS.production import PV_Production
from MODULES.CROPS.run_crop_simulations import run_crop_simu

PASE_Logger()
# Import of general parameters
Loc_1 = YAML_Inputs_provider(file='NICO.yaml', subpath='SCENARIOS').inputs
Loc_2 = YAML_Inputs_provider(file='JC.yaml', subpath='SCENARIOS').inputs
# Import PV system and PV modules parameters
AV_1 = YAML_Inputs_provider(file='None.yaml', subpath='AV_CENTRAL').inputs
PV_module_1 = YAML_Inputs_provider(file='PV_module_SigueSOL.yaml', subpath=os.path.join('HARDWARE','PV_MODULES')).inputs
PV_params_dict = Inputs_aggregator([AV_1, PV_module_1]).aggregated_inputs

# Import of weather data and computation of daily weather data
WD_1 = Weather_data(Loc_1['Latitude'],
                  Loc_1['Longitude'],
                  Loc_1['SimulationStartingYear'],
                  Loc_1['SimulationEndingYear'],
                  Loc_1['WeatherDataOption'],
                  Loc_1['WeatherFileName'],
                  Loc_1['DailyWeatherFileName'])
# Import of weather data and computation of daily weather data
WD_2 = Weather_data(Loc_2['Latitude'],
                  Loc_2['Longitude'],
                  Loc_2['SimulationStartingYear'],
                  Loc_2['SimulationEndingYear'],
                  Loc_2['WeatherDataOption'],
                  Loc_2['WeatherFileName'],
                  Loc_2['DailyWeatherFileName'])

# Import sun positions, complete for the HDKR model and sampled for the direct light model
Sun_positions_samp_1 = Sun_positions_sampled(Loc_1['Latitude'],
                                      Loc_1['Longitude'],
                                      Loc_1['PrecisionLevelOnSunPosition'],
                                      Loc_1['LocationName'],
                                      len(WD_1.nyears_data[str(Loc_1['SimulationStartingYear'])]),
                                      Loc_1['TimeZone'])
Sun_positions_complete_1 = Sun_positions(Loc_1['Latitude'],
                                       Loc_1['Longitude'],
                                       len(WD_1.nyears_data[str(Loc_1['SimulationStartingYear'])]),
                                       Loc_1['TimeZone'])

Sun_positions_samp_2 = Sun_positions_sampled(Loc_2['Latitude'],
                                      Loc_2['Longitude'],
                                      Loc_2['PrecisionLevelOnSunPosition'],
                                      Loc_2['LocationName'],
                                      len(WD_2.nyears_data[str(Loc_2['SimulationStartingYear'])]),
                                      Loc_2['TimeZone'])
Sun_positions_complete_2 = Sun_positions(Loc_2['Latitude'],
                                       Loc_2['Longitude'],
                                       len(WD_2.nyears_data[str(Loc_2['SimulationStartingYear'])]),
                                       Loc_2['TimeZone'])
# Creation of the 3D PV central
PV_1_3Dconfig = PV_Configuration_3D(PV_params_dict, Sun_positions_samp_1.solar_vector,
                                    visualization=False)                        # !!!! Problem with rotation angle that are negative

# Initiation of the object containing points of interest to compute light
M_1 = Mesh()
M_2 = Mesh()

# Add of the points of interests on the ground for crop models
M_1.add_plane_ground_regular_meshes(Loc_1['Xmin_InterestZone'],
                                  Loc_1['Xmax_InterestZone'],
                                  Loc_1['Ymin_InterestZone'],
                                  Loc_1['Ymax_InterestZone'],
                                  Loc_1['dX_InterestZone'],
                                  Loc_1['dY_InterestZone'],
                                  flag="crop")
M_2.add_plane_ground_regular_meshes(Loc_2['Xmin_InterestZone'],
                                  Loc_2['Xmax_InterestZone'],
                                  Loc_2['Ymin_InterestZone'],
                                  Loc_2['Ymax_InterestZone'],
                                  Loc_2['dX_InterestZone'],
                                  Loc_2['dY_InterestZone'],
                                  flag="crop")

#Activation of the ray castinf from a PV module of the central (this functionnalities is under construction)
#M.add_PV_mesh(PV_1_3Dconfig.PV_central_MB[3]) #(This will not work if you are with a PV system with a rotation axis)


# Computation of sun and light data
Light_instance_1 = Light(WD_1.nyears_data, Sun_positions_complete_1)
# Iniation and run of light ray casting model (direct and diffuse) with points of interest and scene
L_1 = Ray_casting_scene(mesh=M_1, geometry=PV_1_3Dconfig.PV_central_PD)
L_1.get_light_maps(180,Sun_positions_samp_1.solar_vector)
# Integration of irradiation along days
L_1.get_daily_irradiation_map(Sun_positions_samp_1.SP,
                            Light_instance_1.data)
# Computation of sun and light data
Light_instance_2 = Light(WD_2.nyears_data, Sun_positions_complete_2)
# Iniation and run of light ray casting model (direct and diffuse) with points of interest and scene
L_2 = Ray_casting_scene(mesh=M_2, geometry=PV_1_3Dconfig.PV_central_PD)
L_2.get_light_maps(180,Sun_positions_samp_2.solar_vector)
# Integration of irradiation along days
L_2.get_daily_irradiation_map(Sun_positions_samp_2.SP,
                            Light_instance_2.data)


# PV production model based on a geometric approach
#PV_central = PV_Production(PV_params_dict)
#PV_central.get_several_years_of_electricity_production(Sun_positions_complete, Light_instance.data, WD.nyears_data)


### CROP MODEL
#Temporary line, this parameters (option_2D) should be in SCENARIOS input files (general parameters)
option_2D = 1 # 0 pour pas de spatialisation et 1 pour une spatialisation du modèle de culture

with open('INPUTS/CROPS/config/grassim_NICO.yml', 'r') as file:
    config_NICO = yaml.safe_load(file)
    
Soil_NICO, Crop_NICO = run_crop_simu(config_NICO, option_2D, WD_1.nyears_daily_data, 
                                     L_1.daily_irr_spat,
                                     Loc_1)

with open('INPUTS/CROPS/config/grassim_JC.yml', 'r') as file:
    config_JC = yaml.safe_load(file)
    
Soil_JC, Crop_JC = run_crop_simu(config_JC, option_2D, WD_2.nyears_daily_data, 
                                     L_2.daily_irr_spat,
                                     Loc_2)


