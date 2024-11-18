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
PV_params_dict = Inputs_aggregator([AV_1, PV_module_1]).aggregated_inputs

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

geometry_diffusers = PV_1_3Dconfig.get_polydata_by_property({"Module_Y":[1,3]})
# DiffuserMap,coordinates = L.diffusers_map(Sun_positions_samp.SP, geometry_diffusers)
diffusers = Lenticular_Diffuser(azimut_diff=45, elevation_diff=15, geometry=geometry_diffusers)
diffusers.get_light_direction(Sun_positions_samp.SP)
DiffuserMap,coordinates = L.diffusers_map(diffusers, geometry_diffusers)
# Integration of irradiation along days
L.get_daily_irradiation_map(Sun_positions_samp.SP,
                            Light_instance.data)

#Patch for light intensity to be done
DiffuserMap_ = L.daily_diffusing_irr_spat['2021']/10*L.daily_dir_irr_spat['2021'].max(axis=0)*0.8
                #        / number of ray * irr of the day * transmitivity
show_light_map2(L.sourcepoints[:,:-1], 
                L.daily_diffusing_irr_spat['2021'].sum(axis=1), 
                scene,
                "Diffuser map [-]")


show_light_map2(L.sourcepoints[:,:-1], 
                DiffuserMap_.sum(axis=1)+L.daily_dir_irr_spat['2021'].sum(axis=1)+L.daily_diff_irr_spat['2021'].sum(axis=1), 
                scene,
                "Diffuser map [-]")





# #BENCHMARK
# import pyvista
# geometry_diffusers = pyvista.Rectangle([[-0.5, -0.5, 1],[-0.5, 0.5, 1],[0.5, 0.5,1]]).extract_surface().triangulate()#.rotate_y(35)

# #geometry_diffusers2 = pyvista.Rectangle([[-3.0, 1.0, 1.5],[-3.0, 0.0, 1.5],[-1.0, 0.0, 1.5]]).extract_surface().triangulate()
# #geometry_diffusers = geometry_diffusers + geometry_diffusers2
# import pandas as pd
# artificial_sun = pd.DataFrame()
# artificial_sun['azimuth'] = np.arange(0,360,45 )
# artificial_sun["zenith"] = 60 #np.arange(0,90,45 )


# artificial_sun['zenith_rad'] = np.radians(artificial_sun['zenith'])
# artificial_sun['azimuth_rad'] = np.radians(artificial_sun['azimuth'])
# artificial_sun['x_sun'] = np.sin(artificial_sun['zenith_rad']) * np.cos(artificial_sun['azimuth_rad'])
# artificial_sun['y_sun'] = np.sin(artificial_sun['zenith_rad']) * np.sin(artificial_sun['azimuth_rad'])
# artificial_sun['z_sun'] = np.cos(artificial_sun['zenith_rad'])
# artificial_sun["center"] = list(zip(artificial_sun['x_sun'],artificial_sun['y_sun'],artificial_sun['z_sun']))
# DiffuserMap,coordinates = L.diffusers_map(artificial_sun, geometry_diffusers)
# #DiffuseGround = L.Get_diffuse_map_byFlag(Flags=["wheat","corn"])
# #DirectGround = L.Get_direct_map_byFlag(Flags=["crop"])

# plotter = pyvista.Plotter(shape=(3, 3))

# for i in range(0,8):
#     labels = dict(zlabel='Z (ZENITH)', xlabel='X (EAST)', ylabel='Y (NORTH)')
    
#     plotter.subplot(i%3, i//3)
#     plotter.add_text("azimuth = " + str(artificial_sun['azimuth'][i]) + "°", font_size=10)
#     plotter.add_mesh(geometry_diffusers, color='black')

    
#   #   plotter.add_mesh(grnd, color='green')
#     plotter.add_mesh(pyvista.Sphere(0.2,artificial_sun["center"][i]),color='yellow')
#     plotter.add_axes(**labels)

#     plotter.add_mesh(L.sourcepoints[:,:-1],
#                       scalars=DiffuserMap[:,i],
#                       point_size=10,
#                       lighting=False,
#                       show_edges=False,
                
#                       clim=[DiffuserMap.min(), 
#                             DiffuserMap.max()])
#     plotter.view_xy()
# plotter.show()




# artificial_sun = pd.DataFrame()
# artificial_sun["zenith"] = np.arange(0,90,10 )
# artificial_sun['azimuth'] = 0


# artificial_sun['zenith_rad'] = np.radians(artificial_sun['zenith'])
# artificial_sun['azimuth_rad'] = np.radians(artificial_sun['azimuth'])
# artificial_sun['x_sun'] = np.sin(artificial_sun['zenith_rad']) * np.cos(artificial_sun['azimuth_rad'])
# artificial_sun['y_sun'] = np.sin(artificial_sun['zenith_rad']) * np.sin(artificial_sun['azimuth_rad'])
# artificial_sun['z_sun'] = np.cos(artificial_sun['zenith_rad'])
# artificial_sun["center"] = list(zip(artificial_sun['x_sun'],artificial_sun['y_sun'],artificial_sun['z_sun']))
# DiffuserMap,coordinates = L.diffusers_map(artificial_sun, geometry_diffusers)
# #DiffuseGround = L.Get_diffuse_map_byFlag(Flags=["wheat","corn"])
# #DirectGround = L.Get_direct_map_byFlag(Flags=["crop"])

# plotter = pyvista.Plotter(shape=(3, 3))

# for i in range(0,9):
#     labels = dict(zlabel='Z (ZENITH)', xlabel='X (EAST)', ylabel='Y (NORTH)')
    
#     plotter.subplot(i%3, i//3)
#     plotter.add_text("zenith = " + str(artificial_sun['zenith'][i]) + "°", font_size=10)
#     plotter.add_mesh(geometry_diffusers, color='black')
#     ground = np.array([[-100, 100, 0],
#                        [100, 100, 0],
#                        [-100, -100, 0],
#                        [100, -100, 0]])

#     ground_m = np.hstack([[3, 0, 1, 2],    
#                           [3, 1, 2, 3],])

#   #  grnd = pyvista.PolyData(ground, ground_m)
    
#  #   plotter.add_mesh(grnd, color='green')
#     plotter.add_mesh(pyvista.Sphere(0.005,artificial_sun["center"][i]),color='yellow')
#     plotter.add_axes(**labels)
#     plotter.add_mesh(pyvista.Sphere(0.1,[0,0,0]),color="red")
#     plotter.add_mesh(L.sourcepoints[:,:-1],
#                      scalars=DiffuserMap[:,i],
#                      point_size=10,
#                      lighting=False,
#                      show_edges=False,
                
#                      clim=[DiffuserMap.min(), 
#                            DiffuserMap.max()])
#     plotter.view_xy()
# plotter.show()


# import matplotlib.pyplot as plt
# import numpy as np



# ax = plt.axes(projection='3d')
# ax.scatter3D(L.sourcepoints[:,0],L.sourcepoints[:,1],L.sourcepoints[:,2],c=DiffuserMap[:,0],alpha=0.5)
# ax.scatter3D(0,0,0,c=0,marker='^')
# ax.view_init(azim=0, elev=-90)


# a=b
# show_light_map2(L.sourcepoints[:,:-1], 
#                 DiffuserMap[:,3], 
#                 geometry_diffusers,
#                 "Diffuser map [-]")

# show_light_map2(L.sourcepoints[:,:-1], 
#                 DiffuserMap.sum(axis=1), 
#                 geometry_diffusers,
#                 "Diffuser map [-]")

# a  = b
# A = fibonacci_half_sphere(360)
# # Examples of visualisation for the direct light map, diffuse light map (sky view factor)
# # and daily irradiation map. Those lines are for PV system with no rotation axis. 
# j = 5 #day definition

# show_light_map2(L.sourcepoints[:,:-1], 
#                 L.dir_map[:,3], 
#                 PV_1_3Dconfig.PV_central_PD,
#                 "Direct map [-]")

# show_light_map2(L.sourcepoints[:,:-1], 
#                 np.array(L.diff_map,dtype=np.float32), 
#                 PV_1_3Dconfig.PV_central_PD,
#                 "Sky visibility map [-]")

# show_light_map2(L.sourcepoints[:,:-1], 
#                 L.daily_irr_spat['2021'][:,j], 
#                 PV_1_3Dconfig.PV_central_PD,
#                 "Total irradiation reaching the ground on the julian day "+str(j)+" [MJ/m²]")

# """
# # Examples of visualisation for the direct light map, diffuse light map (sky view factor)
# # and daily irradiation map. Those lines are for PV system with ONE rotation axis. 
# j = 5 #Julian day definition
# sun_p = 5 #Index of the sun positions as it is in the Sun_positions_samp.SP attribute
# show_light_map2(L.sourcepoints[:,:-1], 
#                 L.dir_map[:,sun_p], 
#                 PV_1_3Dconfig.PV_central_PD[sun_p],
#                 "Direct map [-]")

# show_light_map2(L.sourcepoints[:,:-1], 
#                 np.array(L.diff_map[:,sun_p],dtype=np.float32), 
#                 PV_1_3Dconfig.PV_central_PD[sun_p],
#                 "Sky visibility map [-]")

# show_light_map2(L.sourcepoints[:,:-1], 
#                 L.daily_irr_spat['2021'][:,j], 
#                 PV_1_3Dconfig.PV_central_PD[sun_p],
#                 "Total irradiation reaching the ground on the julian day "+str(j)+" [MJ/m²]")"
# """


# # Example of visualisation of the meshes generate on both sides of the PV panels to compute light
# """
# import pyvista
# P = pyvista.Plotter()
# P.add_mesh(PV_1_3Dconfig.PV_central_PD)
# P.add_mesh(pyvista.PolyData(TopPoints[:,:-1]),color="blue")
# P.add_mesh(pyvista.PolyData(BotPoints[:,:-1]),color="red")
# P.show()
# """

# # Method to compute the computational time of different parts of the model
# """
# import time
# start = time.time()
# L.diffuse_map(180)
# time1 = time.time() - start
# print(time1)
# start = time.time()
# L.direct_map(Sun_positions_samp.solar_vector)
# time2 = time.time() - start
# print(time2)
# """

# """
# #Example of a way to combine multiple configurations of PV rows and integration of a barrier 
# #(Nicolas started to integrate the combination of mutpliple PV_central files in functions in the MaiBis.py)
# #### TEMPORARY: EXAMPLE OF a .OBJ importation and merging with the PV panels and merge of the 2 PV polydata
# import pyvista
# reader = pyvista.get_reader('INPUTS/HARDWARE/STRUCTURES/gen_siguesol.obj')
# structure = reader.read()

# xrng = np.arange(1.08, 2.08, 2, dtype=np.float32)
# yrng = np.arange(-1.54, -0.54, 2, dtype=np.float32)
# zrng = np.arange(-3.3, -2.3, 2, dtype=np.float32)

# x, y, z = np.meshgrid(xrng, yrng, zrng)    
# GlobalMesh = pyvista.StructuredGrid(x, y, z)
# structures = GlobalMesh.glyph(geom=structure, factor=0.001)
# structures = structures.rotate_z(-AV_1['CentralAzimut'])

# merged = PV_1_3Dconfig.PV_central_PD.merge(structures)
# PV_1_3Dconfig.PV_central_PD.plot()
# structures.plot()
# merged.plot()
# """

# # PV production model based on a geometric approach
# PV_central = PV_Production(PV_params_dict)
# PV_central.get_several_years_of_electricity_production(Sun_positions_complete, Light_instance.data, WD.nyears_data)



# ### CROP MODEL
# #Temporary lines, those 2 parameters (crop_model and option_2D) should be in SCENARIOS input files (general parameters)
# crop_model = 1 # 1 pour SIMPLE, 2 pour STICS JAVA et 3 pour GRASSIM
# option_2D = 1 # 0 pour pas de spatialisation et 1 pour une spatialisation du modèle de culture
# Soil_plot, Crop_plot = run_crop_simu(crop_model, option_2D, WD.nyears_daily_data, 
#                                      L.daily_irr_spat,
#                                      Loc_1)

# show_light_map2(L.sourcepoints[:,:-1], 
#                 Crop_plot.nyears_data['2005']['Dry_yield']['2005-10-10 00:00:00']/100, 
#                 PV_1_3Dconfig.PV_central_PD,
#                 "Dry yield SIMPLE 2005 [t/ha]")
