# -*- coding: utf-8 -*-
"""
Created on Tue Apr 14 15:19:06 2026

@author: Roxane Bruhwyler
"""

from datetime import datetime
import numpy as np
import os

from pase.DATA_MANAGEMENT.visualization_in_3D import open_pyvista_3D_visualization
from pase.DATA_MANAGEMENT.graphs2 import graph_1Y_axis
from pase.user_support_tools import PASE_Logger
from pase.DATA_MANAGEMENT.yaml_inputs_provider import YAML_Inputs_provider, Inputs_aggregator
from pase.DATA_MANAGEMENT.input_checker import InputsEvaluator
from pase.DATA_MANAGEMENT.weather_data_provider_siguesol import (fetch_weather_from_pvgis,
                                                        get_cache_key,
                                                        Weather_data)
from pase.PHOTOVOLTAICS.configuration import PVConfiguration3D
from pase.ENVIRONMENT.light_not_all_year import Sun_positions_sampled, Sun_positions, Light
from pase.ENVIRONMENT.light_not_all_year import Ray_casting_scene
from pase.ENVIRONMENT.mesh import Mesh
from pase.ENVIRONMENT.sky_model import ReinhartSky
from pase.PHOTOVOLTAICS.diffuser import LenticularDiffuser
from pase.DATA_MANAGEMENT.OUTPUT.outputs_manager import OutputsManager

def rmse(predictions, targets):    
    return np.sqrt((((predictions - targets)) ** 2).mean())

def rrmse(predictions, targets):    
    return (np.sqrt(((predictions - targets) ** 2).mean())/np.sum(targets))*100




PASE_Logger()

Loc_1 = YAML_Inputs_provider(file='Siguesol_diffusers_loc.yaml', subpath='SCENARIOS').inputs

AV_1 = YAML_Inputs_provider(file='AV_Siguesol_with_diffusers.yaml', subpath='AV_CENTRAL').inputs
PV_module_1 = YAML_Inputs_provider(file='PV_module_SigueSOL.yaml', subpath=os.path.join('HARDWARE','PV_MODULES')).inputs
crop_config = YAML_Inputs_provider(file='grassim_example.yml', subpath=os.path.join('CROPS', 'config')).inputs
diffuser_config = YAML_Inputs_provider(file='dplenticular_3D 20 LPI UV-LF.yaml', subpath=os.path.join('HARDWARE', 'DIFFUSERS')).inputs
input_checker = InputsEvaluator(Loc_1, AV_1)

PV_params_dict = Inputs_aggregator([AV_1, PV_module_1,diffuser_config]).aggregated_inputs

om = OutputsManager(Loc_1['LocationName'],
                    Loc_1['SimulationStartingYear'],
                    Loc_1['SimulationEndingYear'])

variant_dir = om.setup_variant(loc=Loc_1,
                               av=AV_1,
                               pv_module=PV_module_1,
                               structure=dict(),
                               crop_config=crop_config,
                               source=__file__)

cache_key = get_cache_key(Loc_1['Latitude'],
                          Loc_1['Longitude'],
                          Loc_1['SimulationStartingYear'],
                          Loc_1['SimulationEndingYear'])

##################
# Pre-processing #
##################
# Import weather data and compute daily weather data
lat = Loc_1['Latitude']
lon = Loc_1['Longitude']
start_year = Loc_1['SimulationStartingYear']
end_year = Loc_1['SimulationEndingYear']

if Loc_1['WeatherDataOption'] == 1:
    raw_weather = om.load_or_fetch_weather(
        key=cache_key,
        fetch_fn=lambda: fetch_weather_from_pvgis(lat, lon, start_year, end_year)
    )
else:  # Weather data from csv file
    raw_weather=None

WD = Weather_data(Loc_1['Latitude'],
                  Loc_1['Longitude'],
                  Loc_1['SimulationStartingYear'],
                  Loc_1['SimulationEndingYear'],
                  Loc_1['WeatherDataOption'],
                  raw_weather,
                  Loc_1['WeatherFileName'],
                  Loc_1['DailyWeatherFileName']
                  )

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
PV_1_3Dconfig = PVConfiguration3D()
PV_1_3Dconfig.create_regular_central(PV_params_dict)
PV_1_3Dconfig.visualize_simple()

M = Mesh()
M.set_interest_zone_orientation(Loc_1, AV_1)
M.add_oriented_plane_ground_mesh(Loc_1['Xmin_InterestZone'],
                                  Loc_1['Xmax_InterestZone'],
                                  Loc_1['Ymin_InterestZone'],
                                  Loc_1['Ymax_InterestZone'],
                                  Loc_1['dX_InterestZone'],
                                  Loc_1['dY_InterestZone'],
                                  flag="crop")

M.add_oriented_plane_ground_mesh(Loc_1['Xmin_InterestZone'],
                                  Loc_1['Xmax_InterestZone'],
                                  Loc_1['Ymin_InterestZone'],
                                  Loc_1['Ymax_InterestZone'],
                                  Loc_1['dX_InterestZone'],
                                  Loc_1['dY_InterestZone'],
                                  flag="crop",
                                  zcoord=0.81)

discrete_sky = ReinhartSky(MF=Loc_1['MF']).reinhart_patches

# Computation of sun and light data
Light_instance = Light(WD.nyears_data, Sun_positions_complete, Loc_1['DiffuseSkyType'])
Diffuser = LenticularDiffuser(AV_1['CentralAzimut'], PV_params_dict['TiltY'],
                              omega=PV_params_dict['half_aperture_angle'],
                              res=PV_params_dict['Resolution'])

L = Ray_casting_scene(mesh=M,
                      geometry=PV_1_3Dconfig,
                      discrete_sky=discrete_sky,
                      diffusers=Diffuser)

L.get_light_maps(Sun_positions_samp.solar_vector,
                 visualization=False,
                 Sun_P_map_to_visualize=3)

L.get_daily_irradiation_map(Sun_positions_samp.SP,
                            Light_instance.data,
                            visualization=True,
                            year=2005, julian_day=5)


L.visualize_daily_irrad_map(2023, 2)
L.visualize_diffuser_light_map(50, Sun_positions_samp.solar_vector)

RMSE = {}
RMSE['PASE'] = {}

RRMSE = {}
RRMSE['PASE'] = {}

Daily_irradiation_PASE = {}
Daily_irradiation_PASE['AV_Exp'] = []
Daily_irradiation_PASE['PASE'] = []

L.tot_irradiance = np.transpose(L.tot_irradiance)

for j_day in np.arange(222, 240, 1):
    ind = np.where(L.time_index==j_day)
    
    ind_jour = Sun_positions_samp.SP.loc[Sun_positions_samp.SP.index.dayofyear==j_day].index
    
    indf = ind_jour.tz_localize(None).strftime('%H:%M:%S')
    
    PASE_0cm = L.tot_irradiance[0:11, :].mean(axis=0)[ind[1]]
    PASE_81cm = L.tot_irradiance[12:23, :].mean(axis=0)[ind[1]]
    Exp_AV_diff = WD.nyears_data['2023'].loc['2023-08-'+str(j_day-212)+' '+indf[0]:'2023-08-'+str(j_day-212)+' '+indf[len(indf)-1]]['Pyrano3Wm2_diff']
    GHI = Light_instance.data['2023'].loc['2023-08-'+str(j_day-212)+' '+indf[0]:'2023-08-'+str(j_day-212)+' '+indf[len(indf)-1]]['GHI']
    Exp_AV = WD.nyears_data['2023'].loc['2023-08-'+str(j_day-212)+' '+indf[0]:'2023-08-'+str(j_day-212)+' '+indf[len(indf)-1]]['Pyrano1Wm2_AV']


    graph_1Y_axis(data_x=GHI.index, 
              data1=PASE_81cm,
              data2=GHI,
              data3=Exp_AV_diff,
              data4=None, 
              data_x_name='time', data1_name='Diffuser PASE', data2_name='Full sun exp', data3_name='Diffuser exp', 
              data4_name='Gd(h)', c1='#9765EE', c2='#F1D90F', c3='#0F76F1', c4=None, ax1_name='W/m²', 
              graph_name='Capt83_JJ_'+str(j_day)+'_'+GHI.index[0].strftime('%d_%m_%Y'), gd_color='#A8A7A9', 
              y_inf=0, y_sup=950)
    
    RMSE['PASE'][str(j_day)] = rmse(PASE_81cm, Exp_AV_diff)
    RRMSE['PASE'][str(j_day)] = rrmse(PASE_81cm, Exp_AV_diff)
    
    Daily_irradiation_PASE['AV_Exp'].append(np.sum(np.array(Exp_AV_diff))/60)    
    Daily_irradiation_PASE['PASE'].append(np.sum(np.array(PASE_81cm))/60)
    
    if j_day==222:
        CSD_1_PASE = PASE_81cm
        CSD_1_AV_Exp = Exp_AV_diff
        CSD_1_GHI = GHI
        
    if j_day==235:
        CSD_2_PASE = PASE_81cm
        CSD_2_AV_Exp = Exp_AV_diff
        CSD_2_GHI = GHI
        
    if j_day==224:
        OSD_1_PASE = PASE_81cm
        OSD_1_AV_Exp = Exp_AV_diff
        OSD_1_GHI = GHI
        
    if j_day==237:
        OSD_2_PASE = PASE_81cm
        OSD_2_AV_Exp = Exp_AV_diff
        OSD_2_GHI = GHI
        
import matplotlib.pyplot as plt
#### CLEAAAAAR SKY DAYYYYYYS

plt.rc('xtick', labelsize=18) 
plt.rc('ytick', labelsize=18) 

fig, axs = plt.subplots(1, 2)
fig.set_figwidth(20)
fig.set_figheight(8)
axs[0].plot(CSD_1_GHI.index.strftime('%H:%M'), CSD_1_GHI, '#F1D90F', linewidth=1.5)
axs[0].plot(CSD_1_GHI.index.strftime('%H:%M'), CSD_1_AV_Exp, '#0F76F1', linewidth=1.5)
axs[0].plot(CSD_1_GHI.index.strftime('%H:%M'), CSD_1_PASE, '#9765EE', linewidth=1.5)
axs[0].set_ylim(0,900)
axs[0].set_yticks([0,200,400,600,800])
axs[0].set_xticks(['08:00', '10:00', '12:00', '14:00', '16:00', '18:00', '20:00'])

axs[1].plot(CSD_2_GHI.index.strftime('%H:%M'), CSD_2_GHI, '#F1D90F', linewidth=1.5)
axs[1].plot(CSD_2_GHI.index.strftime('%H:%M'), CSD_2_AV_Exp, '#0F76F1', linewidth=1.5)
axs[1].plot(CSD_2_GHI.index.strftime('%H:%M'), CSD_2_PASE, '#9765EE', linewidth=1.5)
axs[1].set_ylim(0,900)
axs[1].set_yticks([0,200,400,600,800])
axs[1].set_xticks(['08:00', '10:00', '12:00', '14:00', '16:00', '18:00', '20:00'])
axs[1].legend(['Full sun exp', 'AV exp', 'PASE'], prop={'size': 18})

for ax in axs.flat:
    ax.label_outer()
    ax.grid()

fig.text(0.3, 0.91, str(CSD_1_GHI.index[0].strftime('%B %d %Y')), ha='center', weight="bold", fontsize=18)
fig.text(0.7, 0.91, str(CSD_2_GHI.index[0].strftime('%B %d %Y')), ha='center', weight="bold", fontsize=18)
fig.text(0.5, 0.025, 'Hours (UTC +2h)', ha='center', weight="bold", fontsize=20)
fig.text(0.08, 0.5, 'Irradiance (W/m²)', va='center', rotation='vertical', weight="bold", fontsize=20)


fig.text(0.189, 0.85, 'RMSE: '+str(np.round(RMSE['PASE'][str(222)],1))+' W/m²', ha='center', fontsize=18)
fig.text(0.585, 0.851, 'RMSE: '+str(np.round(RMSE['PASE'][str(235)],1))+' W/m²', ha='center', fontsize=18)

fig.subplots_adjust(wspace=0.025, 
            hspace=0.01)
    
fig.savefig('OUTPUTS/GRAPHS/CSD_tousensemble_Siguesol.png', format='png')
plt.close(fig)




#### OVECAST SKY DAYYYYYYS

fig, axs = plt.subplots(1, 2)
fig.set_figwidth(20)
fig.set_figheight(8)
axs[0].plot(OSD_1_GHI.index.strftime('%H:%M'), OSD_1_GHI, '#F1D90F', linewidth=1.5)
axs[0].plot(OSD_1_GHI.index.strftime('%H:%M'), OSD_1_AV_Exp, '#0F76F1', linewidth=1.5)
axs[0].plot(OSD_1_GHI.index.strftime('%H:%M'), OSD_1_PASE, '#9765EE', linewidth=1.5)
axs[0].set_ylim(0,900)
axs[0].set_yticks([0,200,400,600,800])
axs[0].set_xticks(['08:00', '10:00', '12:00', '14:00', '16:00', '18:00', '20:00'])

axs[1].plot(OSD_2_GHI.index.strftime('%H:%M'), OSD_2_GHI, '#F1D90F', linewidth=1.5)
axs[1].plot(OSD_2_GHI.index.strftime('%H:%M'), OSD_2_AV_Exp, '#0F76F1', linewidth=1.5)
axs[1].plot(OSD_2_GHI.index.strftime('%H:%M'), OSD_2_PASE, '#9765EE', linewidth=1.5)
axs[1].set_ylim(0,900)
axs[1].set_yticks([0,200,400,600,800])
axs[1].set_xticks(['08:00', '10:00', '12:00', '14:00', '16:00', '18:00', '20:00'])
axs[1].legend(['Full sun exp', 'AV exp', 'PASE'], prop={'size': 18})

for ax in axs.flat:
    ax.label_outer()
    ax.grid()

fig.text(0.3, 0.91, str(OSD_1_GHI.index[0].strftime('%B %d %Y')), ha='center', weight="bold", fontsize=18)
fig.text(0.7, 0.91, str(OSD_2_GHI.index[0].strftime('%B %d %Y')), ha='center', weight="bold", fontsize=18)
fig.text(0.5, 0.025, 'Hours (UTC +2h)', ha='center', weight="bold", fontsize=20)
fig.text(0.08, 0.5, 'Irradiance (W/m²)', va='center', rotation='vertical', weight="bold", fontsize=20)


fig.text(0.187, 0.85, 'RMSE: '+str(np.round(RMSE['PASE'][str(224)],1))+' W/m²', ha='center', fontsize=18)
fig.text(0.58, 0.851, 'RMSE: '+str(np.round(RMSE['PASE'][str(237)],1))+' W/m²', ha='center', fontsize=18)

fig.subplots_adjust(wspace=0.025, 
            hspace=0.01)
    
fig.savefig('OUTPUTS/GRAPHS/OSD_tousensemble_Siguesol.png', format='png')
plt.close(fig)