#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
#Author : Arnaud Bouvry (abouvry@uliege.be)
#This file is part of the PASE software, and is distributed under the MIT license.

from datetime import datetime
import numpy as np
import os
import pickle
import pyvista as pyV

from pase.user_support_tools import PASE_Logger
from pase.DATA_MANAGEMENT.yaml_inputs_provider import YAML_Inputs_provider, Inputs_aggregator
from pase.DATA_MANAGEMENT.input_checker import InputsEvaluator
from pase.DATA_MANAGEMENT.weather_data_provider import Weather_data
from pase.DATA_MANAGEMENT.visualization_in_3D import open_pyvista_3D_visualization
from pase.PHOTOVOLTAICS.configuration import PV_Configuration_3D
from pase.ENVIRONMENT.light import Sun_positions_sampled, Sun_positions, Light
from pase.ENVIRONMENT.light import Ray_casting_scene
from pase.ENVIRONMENT.mesh import Mesh
from pase.ENVIRONMENT.sky_model import ReinhartSky
from pase.PHOTOVOLTAICS.production import PV_Production
from pase.CROPS.run_crop_simulations import run_crop_simu, visualize_map_of_a_variable

PASE_Logger()

from pase.CROPS.CPlantBox import plantbox as pb
from pase.CROPS.CPlantBox.src.visualisation import vtk_plot as vp
from pase.CROPS.CPlantBox.src.visualisation import vtk_tools as vt

###############
# Load inputs #
###############
Loc_1 = YAML_Inputs_provider(file='Example1_loc.yaml', subpath='SCENARIOS').inputs
# Import PV system and PV modules parameters
AV_1 = YAML_Inputs_provider(file='Example1_AV.yaml', subpath='AV_CENTRAL').inputs
PV_module_1 = YAML_Inputs_provider(file='Example1_PV_Module.yaml', subpath=os.path.join('HARDWARE','PV_MODULES')).inputs
crop_config = YAML_Inputs_provider(file='simple_example.yml', subpath=os.path.join('CROPS', 'config')).inputs

# InputsEvaluator is there to safeguard computing time and memory usage by checking some parameters values
input_checker = InputsEvaluator(Loc_1, AV_1)

PV_params_dict = Inputs_aggregator([AV_1, PV_module_1]).aggregated_inputs

##################
# Pre-processing #
##################
# Import of weather data and computation of daily weather data
WD = Weather_data(Loc_1['Latitude'],
                  Loc_1['Longitude'],
                  Loc_1['SimulationStartingYear'],
                  Loc_1['SimulationEndingYear'],
                  Loc_1['WeatherDataOption'],
                  Loc_1['WeatherFileName'],
                  Loc_1['DailyWeatherFileName'])

# Import sun positions

# sampled for the direct light model
Sun_positions_samp = Sun_positions_sampled(Loc_1['Latitude'],
                                      Loc_1['Longitude'],
                                      Loc_1['PrecisionLevelOnSunPosition'],
                                      Loc_1['LocationName'],
                                      len(WD.nyears_data[str(Loc_1['SimulationStartingYear'])]),
                                      Loc_1['TimeZone'])
# complete for the HDKR model
Sun_positions_complete = Sun_positions(Loc_1['Latitude'],
                                       Loc_1['Longitude'],
                                       len(WD.nyears_data[str(Loc_1['SimulationStartingYear'])]),
                                       Loc_1['TimeZone'])

# Instantiation of the 3D PV central
PV_1_3Dconfig = PV_Configuration_3D(PV_params_dict,
                                    Sun_positions_samp.solar_vector,
                                    visualization=True)  # !!!! Problem with rotation angle that are negative

############################
# Plant model in the scene #
############################

# Open plant and root parameter from a file
path = "pase/CROPS/CPlantBox/modelparameter/structural/plant/"
name = "shootOnly_fspm2023.xml"
filename = path + name

time_init = 10
time_max = 20
dt = 1
N = int((time_max -time_init  )/dt)

leaf_res = 30
# create a plant
plant = pb.MappedPlant()
plant.readParameters(filename)
#vis = pb.PlantVisualiser(plant)
plant.initialize()
#vis.SetGeometryResolution(8)
#vis.SetLeafResolution(leaf_res)
plant.simulate(time_init, False)

for i in range(N):
    print('loop',i+1,'/',N)
    plant.simulate(dt, False)

# Get the leaves polydata somehow
import vtk

leaf_points = vtk.vtkPoints()
leaf_polys = vtk.vtkCellArray()  # describing the leaf surface area
leafes = plant.getOrgans(pb.leaf)
for l in leafes:
    vp.create_leaf_(l, leaf_points, leaf_polys)

pd_leafs = vtk.vtkPolyData()
pd_leafs.SetPoints(leaf_points)
pd_leafs.SetPolys(leaf_polys)

# triangulate the leaves mesh
pd_leaves = pyV.PolyData(pd_leafs).triangulate()

# Add the leaves polydata to the 3D scene polydata
PV_1_3Dconfig.PV_central_PD += pd_leaves

# Continue as usual

# Initiation of the object containing points of interest to compute light
M = Mesh()

# Add of the points of interests on the ground for crop models
M.add_plane_ground_regular_meshes(Loc_1['Xmin_InterestZone'],
                                  Loc_1['Xmax_InterestZone'],
                                  Loc_1['Ymin_InterestZone'],
                                  Loc_1['Ymax_InterestZone'],
                                  Loc_1['dX_InterestZone'],
                                  Loc_1['dY_InterestZone'],
                                  flag="crop")

# Discrete sky model
discrete_sky = ReinhartSky(MF=Loc_1['MF']).reinhart_patches

# Computation of sun and light data
Light_instance = Light(WD.nyears_data, Sun_positions_complete, Loc_1['DiffuseSkyType'])

# Instantiation of light ray casting model (direct and diffuse) with points of interest and scene
L = Ray_casting_scene(mesh=M,
                      geometry=PV_1_3Dconfig.PV_central_PD,
                      discrete_sky=discrete_sky)

# Run light ray casting model (direct and diffuse) with points of interest and scene
L.get_light_maps(Sun_positions_samp.solar_vector,
                 visualization=False,
                 Sun_P_map_to_visualize=3)

# Integration of irradiation along days
L.get_daily_irradiation_map(Sun_positions_samp.SP, Light_instance.data,
                            visualization=True,
                            year=2005, julian_day=5)

for i in range(70, 80):
    L.visualize_direct_light_map(i)
L.visualize_diffuse_light_map(10)
L.visualize_daily_irrad_map(Loc_1['SimulationStartingYear'], 15)
