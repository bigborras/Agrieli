#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
#Author : Roxane Bruhwyler (roxane.bruhwyler@uliege.be or roxane.bruhwyler@hotmail.com)
#This file is part of the PASE software, and is distributed under the MIT license.

import numpy as np
import os
import pickle
from MODULES.user_support_tools import PASE_Logger
from MODULES.DATA_MANAGEMENT.yaml_inputs_provider import YAML_Inputs_provider, Inputs_aggregator
from MODULES.DATA_MANAGEMENT.weather_data_provider import Weather_data
from MODULES.PHOTOVOLTAICS.configuration import PV_Configuration_3D
from MODULES.ENVIRONMENT.light import Sun_positions_sampled, Sun_positions, Light
from MODULES.ENVIRONMENT.light import show_light_map2, Ray_casting_scene,  Lenticular_Diffuser
from MODULES.ENVIRONMENT.mesh import Mesh
from MODULES.PHOTOVOLTAICS.production import PV_Production
from MODULES.CROPS.run_crop_simulations import run_crop_simu

PASE_Logger()
# Import of general parameters
Loc_1 = YAML_Inputs_provider(file='Siguesol_loc.yaml', subpath='SCENARIOS').inputs
# Import PV system and PV modules parameters
AV_1 = YAML_Inputs_provider(file='AV_siguesol.yaml', subpath='AV_CENTRAL').inputs
PV_module_1 = YAML_Inputs_provider(file='PV_module_SigueSOL.yaml', subpath=os.path.join('HARDWARE','PV_MODULES')).inputs
diffuser = YAML_Inputs_provider(file='dplenticular_3D 20 LPI UV-LF.yaml', subpath=os.path.join('HARDWARE','LENTICULAR_DIFFUSING_SHEETS')).inputs
PV_params_dict = Inputs_aggregator([AV_1, PV_module_1, diffuser]).aggregated_inputs

# Import of weather data and computation of daily weather data
WD = Weather_data(Loc_1['Latitude'],
                  Loc_1['Longitude'],
                  Loc_1['SimulationStartingYear'],
                  Loc_1['SimulationEndingYear'],
                  Loc_1['WeatherDataOption'],
                  Loc_1['WeatherFileName'],
                  Loc_1['DailyWeatherFileName'])

# Import sun positions, complete for the HDKR model and sampled for the direct light model
Sun_positions_samp = Sun_positions_sampled(Loc_1['Latitude'],
                                      Loc_1['Longitude'],
                                      Loc_1['PrecisionLevelOnSunPosition'],
                                      Loc_1['LocationName'],
                                      len(WD.nyears_data[str(Loc_1['SimulationStartingYear'])]),
                                      Loc_1['TimeZone'])
Sun_positions_complete = Sun_positions(Loc_1['Latitude'],
                                       Loc_1['Longitude'],
                                       len(WD.nyears_data[str(Loc_1['SimulationStartingYear'])]),
                                       Loc_1['TimeZone'])
# Creation of the 3D PV central

# PV_1_3Dconfig = PV_Configuration_3D(PV_params_dict, Sun_positions_samp.solar_vector,
#                                     visualization=False)                        # !!!! Problem with rotation angle that are negative

PV_1_3Dconfig = PV_Configuration_3D()
PV_1_3Dconfig.create_regular_central(PV_params_dict)
# Initiation of the object containing points of interest to compute light
M = Mesh()

# Parts to integer in a function that aims to use ray casting light model for PV panels production
# Still have to integer this in a user friendly way and to couple with eletricity production part
"""
PV_params_dictBis = PV_params_dict.copy()
PV_params_dictBis['PanelThickness'] = False
PV_1_3DconfigMeshTop = PV_Configuration_3D(PV_params_dictBis, Sun_positions_samp.solar_vector,
                                    visualization=False)
PV_params_dictBis["PanelDimensionZ"] = -0.1
PV_1_3DconfigMeshBot = PV_Configuration_3D(PV_params_dictBis, Sun_positions_samp.solar_vector,
                                    visualization=False)
M.Add_PV_Mesh(PV_1_3DconfigMeshTop.PV_central,flag = "TopPV", radius = 0.5)
M.Add_PV_Mesh(PV_1_3DconfigMeshBot.PV_central, flag = "BotPV", radius = 0.5)
#TopPoints = M.Get_SourcePoints_ByFlag('TopPV')
#BotPoints = M.Get_SourcePoints_ByFlag('BotPV')
#TopPointsBis = M.Get_SourcePoints(FlagId=[0])
#BotPointsBis = M.Get_SourcePoints(FlagId=[1])
#FlagIdTop = M.Get_FlagId_ByFlag("BotPV")
#print("The Bottom of the PV have the FlagID = " + str(FlagIdTop))
"""

# Add of the points of interests on the ground for crop models
M.add_plane_ground_regular_meshes(Loc_1['Xmin_InterestZone']*2,
                                  Loc_1['Xmax_InterestZone']*2,
                                  Loc_1['Ymin_InterestZone']*2,
                                  Loc_1['Ymax_InterestZone']*2,
                                  0.25,
                                  0.25,
                                  flag="crop")

#Activation of the ray castinf from a PV module of the central (this functionnalities is under construction)
#M.add_PV_mesh(PV_1_3Dconfig.PV_central_MB[3]) #(This will not work if you are with a PV system with a rotation axis)


# Computation of sun and light data
Light_instance = Light(WD.nyears_data, Sun_positions_complete)
# Iniation and run of light ray casting model (direct and diffuse) with points of interest and scene
scene = PV_1_3Dconfig.get_polydata_by_property({"Central":[0]})
L = Ray_casting_scene(mesh=M, geometry=scene)
L.get_light_maps(180,Sun_positions_samp.solar_vector)

# geometry_diffusers = PV_1_3Dconfig.get_polydata_by_property({"Module_Y":[1, 3]})
geometry_diffusers = PV_1_3Dconfig.get_polydata_by_property({"Type": ["diffuser"]})
# DiffuserMap,coordinates = L.diffusers_map(Sun_positions_samp.SP, geometry_diffusers)
diffusers = Lenticular_Diffuser(azimut_diff=45, elevation_diff=15, geometry=geometry_diffusers)
diffusers.get_light_direction(Sun_positions_samp.SP)
DiffuserMap,coordinates = L.diffusers_map(diffusers, geometry_diffusers)
# Integration of irradiation along days
L.get_daily_irradiation_map(Sun_positions_samp.SP,
                            Light_instance.data)

#Patch for light intensity to be done
# Pas forcément quantitativement correct - à vérifier
transmittivity = 0.9  # TODO vogelpick
DiffuserMap_ = L.daily_diffusing_irr_spat['2021'] * L.daily_dir_irr_spat['2021'].max(axis=0) * transmittivity
                #        / number of ray * irr of the day * transmitivity

show_light_map2(L.sourcepoints[:,:-1], 
                L.daily_diffusing_irr_spat['2021'].sum(axis=1), 
                PV_1_3Dconfig,
                "Diffuser map [mol/(m²·an)]") # mol/(m²·an) diffusé car sommé sur l'année


show_light_map2(L.sourcepoints[:,:-1], 
                L.daily_dir_irr_spat['2021'].sum(axis=1)+L.daily_diff_irr_spat['2021'].sum(axis=1),
                PV_1_3Dconfig,
                "Yearly sum direct + diffuse")

show_light_map2(L.sourcepoints[:,:-1],
                L.daily_diffusing_irr_spat['2021'].sum(axis=1) + L.daily_diff_irr_spat['2021'].sum(axis=1),
                PV_1_3Dconfig,
                "Yearly sum diffused direct + diffuse [-]")

sun_pos = 200
show_light_map2(L.sourcepoints[:,:-1],
                L.diffusing_map[:, sun_pos],
                PV_1_3Dconfig,
                "Yearly sum diffused direct + diffuse [-]",
                timestamp=Sun_positions_samp.SP.iloc[sun_pos].name,
                solar_vector=Sun_positions_samp.solar_vector[sun_pos])

