#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
#Author : Roxane Bruhwyler (roxane.bruhwyler@uliege.be or roxane.bruhwyler@hotmail.com)
#This file is part of the PASE software, and is distributed under the MIT license.

from datetime import datetime
import numpy as np
import os
import pickle

from MODULES.user_support_tools import PASE_Logger
from MODULES.DATA_MANAGEMENT.yaml_inputs_provider import YAML_Inputs_provider, Inputs_aggregator
from MODULES.DATA_MANAGEMENT.weather_data_provider import Weather_data
from MODULES.DATA_MANAGEMENT.visualization_in_3D import open_pyvista_3D_visualization
from MODULES.PHOTOVOLTAICS.configuration import PV_Configuration_3D
from MODULES.ENVIRONMENT.light import Sun_positions_sampled, Sun_positions, Light
from MODULES.ENVIRONMENT.light import Ray_casting_scene
from MODULES.ENVIRONMENT.mesh import Mesh
from MODULES.PHOTOVOLTAICS.production import PV_Production
from MODULES.CROPS.run_crop_simulations import run_crop_simu, visualize_map_of_a_variable

PASE_Logger()

###############
# Load inputs #
###############
Loc_1 = YAML_Inputs_provider(file='tutorial_5_full_sim.yaml', subpath='SCENARIOS').inputs
# Import PV system and PV modules parameters
AV_1 = YAML_Inputs_provider(file='tutorial_5_AV_full_simu.yaml', subpath='AV_CENTRAL').inputs
PV_module_1 = YAML_Inputs_provider(file='Example1_PV_Module.yaml', subpath=os.path.join('HARDWARE','PV_MODULES')).inputs
crop_config = YAML_Inputs_provider(file='simple_example.yml', subpath=os.path.join('CROPS', 'config')).inputs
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

# Add a sensor far away south from the PV modules to use as reference (soil conditions are considered homogeneous).
M.add_sensor(0, -50, 0)

# Add a sensor under a module
M.add_sensor(10, 0, 0)

# Add a sensor between rows
M.add_sensor(10, 3, 0)

# Computation of sun and light data
Light_instance = Light(WD.nyears_data, Sun_positions_complete)

# Initiation and run of light ray casting model (direct and diffuse) with points of interest and scene
L = Ray_casting_scene(mesh=M, geometry=PV_1_3Dconfig.PV_central_PD)
L.get_light_maps(Sun_positions_samp.solar_vector,
                 scheme=Loc_1['SkyDiscretizationScheme'],
                 MF=Loc_1['MF'],
                 n_small_suns=Loc_1['FibonacciSamples'],
                 visualization=False,
                 Sun_P_map_to_visualize=3)

# Integration of irradiation along days
L.get_daily_irradiation_map(Sun_positions_samp.SP, Light_instance.data, True,
                            2005, 5)

L.visualize_direct_light_map(10)
L.visualize_diffuse_light_map()
L.visualize_daily_irrad_map(2007, 150)


##############
# Processing #
##############

# PV production model
PV_central = PV_Production(PV_params_dict)
PV_central.get_several_years_of_electricity_production(Sun_positions_complete, Light_instance.data, WD.nyears_data)

for _ in ['2005', '2006', '2007']:
    PV_prod = PV_central.production[_]
    print(f'PV production for year {_}: {PV_prod["P_central"].sum():.2f} MW·h')

# Crop model
#Temporary line, this parameter (option_2D) should be in SCENARIOS input files (general parameters)
option_2D = 1 # 0: no 2D-spatialization ; 1 : 2D spatialization

agro_results = run_crop_simu(crop_config, option_2D, WD.nyears_daily_data,
                                     L.daily_irr_spat,
                                     Loc_1)
# Display spatialized dry yield
if crop_config['CropModel'] == ('simple' or 'stics'):
    visualize_map_of_a_variable(crop_config, agro_results, 'Fresh_yield',
                                PV_1_3Dconfig.PV_central_PD, M, 2006, 
                                MM_DD='10-10', unit='g/m²')
else:
    visualize_map_of_a_variable(crop_config, agro_results,'BM',
                                PV_1_3Dconfig.PV_central_PD, M, 2006,
                                MM_DD='10-10', unit='t/ha')

# Plot values from the 3 sensors (reference, under PV, between rows)

def extract_time_series_from_agroresult(variable, idx):
    output = dict()
    for year in list(agro_results.keys()):
        dry_yield_ref_dict = agro_results[year][variable]
        dry_yield_ref_list = []

        for day in list(dry_yield_ref_dict.keys()):

            dry_yield_ref_list.append(dry_yield_ref_dict[day][idx])

        dry_yield_ref_array = np.array(dry_yield_ref_list)
        output.update({year: dry_yield_ref_array})

    return output

dry_yield_ref = extract_time_series_from_agroresult('Dry_yield', -3)
dry_yield_underPV = extract_time_series_from_agroresult('Dry_yield', -2)
dry_yield_betw_rows = extract_time_series_from_agroresult('Dry_yield', -1)

from matplotlib import pyplot as plt

fig, axs = plt.subplots(1, 3, sharey='all')

for i, year in enumerate(list(agro_results.keys())):
    axs[i].plot(dry_yield_ref[year], 'k-', label='ref')
    axs[i].plot(dry_yield_underPV[year], 'k--', label='under PV')
    axs[i].plot(dry_yield_betw_rows[year], 'k:', label='between rows')

    axs[i].set_xlabel('DAS [d]')
    axs[i].set_title(year)
    axs[i].grid()

plt.legend()

plt.show()

# Compute yield reduction factors
for i, year in enumerate(list(agro_results.keys())):
    dry_yield_ref_tot = dry_yield_ref[year][-1]
    dry_yield_underPV_tot = dry_yield_underPV[year][-1]
    dry_yield_betw_rows_tot = dry_yield_betw_rows[year][-1]

underPV_vs_ref = dry_yield_underPV_tot/dry_yield_ref_tot
betw_rows_vs_ref = dry_yield_betw_rows_tot/dry_yield_ref_tot

print(f'Yield under PV vs ref = {underPV_vs_ref:.3g}')
print(f'Yield between rows vs ref = {betw_rows_vs_ref:.3g}')

from MODULES.DATA_MANAGEMENT.plots.generic_time_series import plot_variables
plot_variables([agro_results], ['Dry_yield'], '2005-01-01', '2005-12-31')
plot_variables([agro_results], ['Dry_yield'], '2006-01-01', '2006-12-31')
plot_variables([agro_results], ['Dry_yield'], '2007-01-01', '2007-12-31')
