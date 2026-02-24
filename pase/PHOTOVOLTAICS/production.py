#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
#Author : Roxane Bruhwyler (roxane.bruhwyler@uliege.be or roxane.bruhwyler@hotmail.com)
#This file is part of the PASE software, and is distributed under the MIT license.

import numpy as np
import pandas as pd
import os
import calendar
from scipy.spatial.transform import Rotation as R
from pase.DATA_MANAGEMENT.helpers import get_sampling_period
from pase.user_support_tools import PASE_Logger

class PV_Production:
    
    def __init__(self, inputs, sim_start_year, sim_end_year):
        
        self.bifaciality = inputs['Bifaciality']
        self.bifaciality_factor = inputs['Bifaciality_factor']
        self.azimut = np.deg2rad(inputs['CentralAzimut'])
        panel_peak_power = inputs['Panel_Peak_Power']
        self.panel_area = inputs['PanelDimensionX']*inputs['PanelDimensionY']
        self.panel_efficiency = panel_peak_power/(self.panel_area*1000)
        self.n_panels = (inputs['NumberOfPanelsX']*inputs['NumberOfPanelsY']*
                         inputs['NumberOfPVBlocksX']*inputs['NumberOfPVBlocksY'])
        
        self.n_rot_axis = inputs['RotationAxisNumber']
        self.tiltY = inputs['TiltY']
        self.tracking_control = inputs['TrackingControl']
        self.vector_file = inputs['TrackingControlVectorFile']
        self.inclination_limit = np.deg2rad(inputs['InclinationLimit'])
        self.same_track_all_years = inputs['SameTrackingAllYears']
        
        #Temporary line
        #self.slope_in_rot_axis_direction = 0
        self.soil_angle = 0
        self.block_dim_x = (inputs['RepetitionDistanceOfPanelsX']*inputs['NumberOfPanelsX']
                            -inputs['RepetitionDistanceOfPanelsX']
                            +inputs['PanelDimensionX'])
        
        self.block_space_x = inputs['RepetitionDistanceOfPVBlocksX']
        
        self.GCR_x = (inputs['PanelDimensionX']*inputs['NumberOfPanelsX']/
                      self.block_space_x)
        
        self.sim_start_year = sim_start_year
        self.sim_end_year = sim_end_year
            
    
    def get_several_years_of_electricity_production(self, SP, light, WD):
        
        self.production = {}
        self.tiltY_along_time = {}
        
        for year in light.keys():
            
            if calendar.isleap(int(year)):
                sun_vect = SP.sun_vect_leapY
                app_zenith = SP.sp_leapY['apparent_zenith'].to_numpy()
                
            else:
                sun_vect = SP.sun_vect_nonleapY
                app_zenith = SP.sp_nonleapY['apparent_zenith'].to_numpy()
            
            tiltY, sv_CC = self.get_tiltY_along_time(sun_vect, year)
            self.tiltY_along_time[year] = tiltY
            SF_front, SF_rear = self.get_shading_factor(sv_CC, tiltY)
            
            #Temporary lines !!!!!!!
            GHI_reaching_ground = light[year]['GHI'].to_numpy()*0.5
            albedo = 0.25  #should be a vector with the albedo of the crop evolving on the year
            
            GTI_front, GTI_rear = self.get_GTI(sun_vect, app_zenith, 
                                               light[year], GHI_reaching_ground,
                                               albedo, SF_front, SF_rear, tiltY)
            
            ws = WD[year]['WS10m'].to_numpy()
            amb_temp = WD[year]['T2m'].to_numpy()
            
            panels_temp = self.get_panels_temperature(ws, amb_temp,
                                                      GTI_front+GTI_rear)
            
            frontP_panel, rearP_panel, P_central = self.get_power_production(
                panels_temp, GTI_front, GTI_rear)
            
            df = pd.DataFrame({'GTI_f': GTI_front.tolist(),
                               'GTI_r': GTI_rear.tolist(),
                               'panels_T': panels_temp.tolist(),
                               'SF_f': SF_front.tolist(),
                               'SF_r': SF_rear.tolist(),   
                               'front_P_panel': frontP_panel.tolist(),
                               'rear_P_panel': rearP_panel.tolist(),
                               'P_central': P_central.tolist()}, 
                               index=WD[year].index)
            
            self.production[year] = df 

            
    def get_power_production(self, panels_T, GTI_front, GTI_rear, alpha=-0.4, T_std=25):
        
        one = np.ones((len(panels_T)))
        
        front_power_panel = (self.panel_efficiency*GTI_front
                                  *(1+((alpha/100)*(panels_T-T_std*one)))
                                  *self.panel_area) # W
        
        rear_power_panel = (self.panel_efficiency*self.bifaciality_factor
                                 *GTI_rear
                                 *(1+((alpha/100)*(panels_T-T_std*one)))
                                 *self.panel_area) # W
                                   
        power_central = ((front_power_panel + rear_power_panel)
                              *self.n_panels*(10**-6))  # MW    
        
        return front_power_panel, rear_power_panel, power_central
            
                
    def get_GTI(self, sun_vect, app_zenith, light, GHI_reaching_ground,
                albedo, SF_f, SF_r, tiltY):
        
        self.cos_teta = self.get_cos_angle_btw_light_and_panels_normal(sun_vect,
                                                                       [0,0,1],
                                                                       tiltY)
        cos_teta_z = self.get_cos_angle_btw_light_and_zenith(app_zenith)
        
        self.Rb = self.get_ratio_beam_radiation(self.cos_teta, cos_teta_z)
        
        GTI_front = self.compute_global_tilted_irradiance(self.Rb,
                                                          GHI_reaching_ground,
                                                          albedo,
                                                          light['BHI'].to_numpy(),
                                                          light['DHI'].to_numpy(),
                                                          light['Ai'].to_numpy(),
                                                          light['f'].to_numpy(),
                                                          SF_f,
                                                          tiltY)
        
        if self.bifaciality == 1:
            
            self.cos_teta_rear = self.get_cos_angle_btw_light_and_panels_normal(
                sun_vect, [0,0,-1], tiltY)
            
            self.Rb_rear = self.get_ratio_beam_radiation(self.cos_teta_rear, cos_teta_z)
            
            GTI_rear = self.compute_global_tilted_irradiance(self.Rb_rear,
                                                             GHI_reaching_ground,
                                                             albedo,
                                                             light['BHI'].to_numpy(),
                                                             light['DHI'].to_numpy(),
                                                             light['Ai'].to_numpy(),
                                                             light['f'].to_numpy(),
                                                             SF_r,
                                                             tiltY)
            
        else:
            GTI_rear = np.zeros(len(sun_vect))
            
        return GTI_front, GTI_rear
            
            
    def compute_global_tilted_irradiance(self, Rb, GHI_ground, albedo, BHI,
                                         DHI, Ai, f, SF, tiltY):
        """

        Args:
            Rb: TODO
            GHI_ground: GHI reaching the ground [W/m²]
            albedo: albedo [-]
            BHI: Beam Horizontal Irradiance [W/m²]
            DHI: Diffuse Horizontal Irradiance [W/m²]
            Ai: Anisotropy index
            f: modulating factor
            SF: shading factor of a row to the next
            tiltY: panel inclination [°]

        Returns:
            GTI: Global Tilted Irradiance [W/m²]
        """
        one = np.ones((len(Ai)))
        zero_vector = np.zeros((len(Ai)))  # TODO   remove ? this is unused
        
        tilt = np.deg2rad(tiltY)
        
        direct_component = (BHI + DHI*Ai)*Rb*(one - SF)
        
        diffuse_component = (DHI*(one - Ai)*((one + np.cos(tilt))/2)
                                  *(one + f*(np.sin(tilt/2))**3))    
        
        reflected_component = (GHI_ground*albedo*(one-np.cos(tilt))/2)   
        
        GTI = direct_component + diffuse_component + reflected_component
        
        return GTI
    
             
    def get_cos_angle_btw_light_and_panels_normal(self, sun_vect, 
                                                  init_panel_normal,
                                                  tiltY):    
        
        rot_axis_init = np.array([[0,1,0]])*np.ones((len(sun_vect),1))
        panels_normal_init = np.array((init_panel_normal))
        zenith = np.array([[0,0,1]])
        panels_tilt_rad = np.zeros((len(sun_vect[:,0]),1))
        panels_tilt_rad[:,0] = np.deg2rad(tiltY)
        rotation_vector1 = panels_tilt_rad*rot_axis_init
        rotation_vector2 = -self.azimut*zenith
        rotation1 = R.from_rotvec(rotation_vector1)
        rotation2 = R.from_rotvec(rotation_vector2)
        panels_normal = rotation2.apply(rotation1.apply(panels_normal_init))
        cos_teta = np.sum(panels_normal*sun_vect, axis=1) #panels_normal and sun_vect are normed vectors
        
        return cos_teta
    
    def get_cos_angle_btw_light_and_zenith(self, app_zenith):
        
        cos_teta_z = np.cos(np.deg2rad(app_zenith))
        
        return cos_teta_z
    
    def get_ratio_beam_radiation(self, cos_teta, cos_teta_z):
        #source : John A. Duffie, William A. Beckman(auth.)- Solar Engineering of Thermal Processes, 
        #Fourth Edition (2013), page 23, equation 1.8.1
        Rb = cos_teta/cos_teta_z
        ind1 = np.where(cos_teta<=0)
        Rb[ind1] = 0
        ind2 = np.where(cos_teta_z<=0)
        Rb[ind2] = 0
        Rb[Rb>25] = 25
        
        return Rb

        
    def get_panels_temperature(self, WS, T, tot_GTI):
        
        #Source : Thermal lost in PVsyst (https://www.pvsyst.com/help/thermal_loss.htm)
        
        Uc = 25 # [W/m².K] 
        Uv = 1.2  # [(W/(m².K))/(m/s)]
        alpha = 0.9  # absorption coefficient
        U = Uc*np.ones((len(WS))) + Uv*WS
        
        panels_temp = T + 1/U*(alpha*tot_GTI*(1-self.panel_efficiency))
        
        return panels_temp
    
    
    def get_tiltY_along_time(self, sun_vect, yr):
        
        sun_vect_central_coord = self.get_sun_vect_in_central_coord(sun_vect)
        
        if self.n_rot_axis == 0: # Fixed panels
            
            tiltY = self.tiltY*np.ones((len(sun_vect[:,0]))) # Create an array with the same length as sun positions vector with the fixed tilt
                        
        elif self.n_rot_axis == 1: # One rotation axis
            
            if self.tracking_control == 0 or self.tracking_control == 1: #Always back-tracking or balanced-tracking, the back-tracking angles are calculated
                
                true_tracking_angle = self.get_true_tracking_angle(sun_vect_central_coord)
                self.TiltY_true_tracking = np.rad2deg(true_tracking_angle)
                backT_corr_angle = self.get_backT_corr_angle(true_tracking_angle)
                tiltY_corrected = self.get_corrected_tracking_angle(true_tracking_angle,
                                                                     backT_corr_angle)
                tiltY = tiltY_corrected
                
                
                if self.tracking_control == 1: #Balanced tracking activated, the external file contains 0 and 1 values for anti-tracking and back-tracking operation
                                       
                    vctr = self.get_tiltY_from_external_file(yr, sun_vect)
                    
                    ind_0 = np.where(vctr==0)
                    ind_1 = np.where(vctr==1)
                    antitracking_sign = np.ones(len(true_tracking_angle))*np.pi/2
                    neg = np.where(true_tracking_angle>=0)
                    antitracking_sign[neg] = -antitracking_sign[neg]
                    tiltY[ind_0] = true_tracking_angle[ind_0] + antitracking_sign[ind_0]
                    tiltY[ind_1] = tiltY_corrected[ind_1]
            
                tiltY_limited = self.get_limitated_angle(tiltY_corrected)
                tiltY = np.rad2deg(tiltY_limited)
                
            else: #Custom tracking activated, the external file contains the exacte inclination angles of the PV modules along time
                
                tiltY = self.get_tiltY_from_external_file(yr, sun_vect)
                
        return tiltY, sun_vect_central_coord
    
    
    def get_tiltY_from_external_file(self, yr, sun_vect):        
        
        # Read the csv file for the balanced or custom tracking angles
        vector = pd.read_csv(os.path.join('INPUTS', 'AV_CENTRAL',
                                          self.vector_file + '.csv'),
                             delimiter=',|;', index_col=None, engine='python')
        
        if self.same_track_all_years == 1:
            # The same year of tracking angles is used for all the simulated years.
            # Check that the file has the proper length.
            vector = np.array(vector['Tilt'])
            if not calendar.isleap(int(yr)):
                # number of time steps per day (365 days in non-leap year)
                num_time_steps_per_day = len(sun_vect[:, 0])/365

                if len(vector) != num_time_steps_per_day*365:
                    PASE_Logger('When choosing option 1 for the parameter Same_tracking_all_years of the AV_CENTRAL, your tracking control file must have the length of one non leap year', 'ERROR', 'value')
                    
            elif calendar.isleap(int(yr)):
                # number of time steps per day (366 days in non-leap year)
                num_time_steps_per_day = len(sun_vect[:, 0])/366

                if len(vector) != num_time_steps_per_day*365:
                    PASE_Logger('When choosing option 1 for the parameter Same_tracking_all_years of the AV_CENTRAL, your tracking control file must have the length of one non leap year, without the 29th February if leap year', 'ERROR', 'value')
                else:
                    vector = np.insert(vector, 59*num_time_steps_per_day,
                                       vector[(59*num_time_steps_per_day)-1:(59*num_time_steps_per_day)-1+num_time_steps_per_day])
        
        else:
            # There must be multiple years of tracking angles in the control file.
            # Extract the tracking angles for the needed year.
            new_index = pd.date_range("01-01-" + str(self.sim_start_year)
                                      + " 00:00:00",
                                      "31-12-" + str(self.sim_end_year)
                                      + " 23:59:00",
                                      freq=get_sampling_period(vector['Datetime'], format='%d-%m-%Y %H:%M:%S'))
            vector = vector.set_index(new_index)
            vector = vector.loc[vector.index.year==int(yr)]
            vector = np.array(vector['Tilt'])
        
        return vector
        
    def get_sun_vect_in_central_coord(self, sun_vect):
        # Do not take into account the slope of the area and the slope of the 
        # rotation axis (see the previous framework to complete)
        sun_vect_CC = np.zeros((len(sun_vect[:,0]),3))
            
        sun_vect_CC[:,0] = sun_vect[:,0]*np.cos(self.azimut)\
            - sun_vect[:,1]*np.sin(self.azimut)                                               
                                                     
        sun_vect_CC[:,1] = sun_vect[:,0]*np.sin(self.azimut)\
            + sun_vect[:,1]*np.cos(self.azimut)
                                                       
        sun_vect_CC[:,2] = sun_vect[:,2]
        
        return sun_vect_CC
    
    
    def get_true_tracking_angle(self, sun_v_central_coord):
                    
        true_tracking_angle = np.arctan2(sun_v_central_coord[:,0],
                                         sun_v_central_coord[:,2])
            
        return true_tracking_angle
        
    def get_backT_corr_angle(self, true_angle):
        
        one = np.ones((len(true_angle)))
        soil_angle = self.soil_angle*one
        value = np.abs((np.cos(true_angle-self.soil_angle))/
                                   (self.GCR_x*np.cos(self.soil_angle)))  
           
        backT_corr_angle = np.zeros((len(true_angle)))
        backT_corr_angle[value>=1] = 0
        backT_corr_angle[value<1] = -np.sign(true_angle[value<1])*np.arccos(
                                                         (np.abs(np.cos(true_angle[value<1]-soil_angle[value<1])))/
                                                         (self.GCR_x*np.cos(soil_angle[value<1])))
            
        return backT_corr_angle
    
    def get_corrected_tracking_angle(self, true_T_angle, backT_corr_angle):
            
        corrected_tiltY = true_T_angle + backT_corr_angle
                    
        return corrected_tiltY
    
    def get_limitated_angle(self, tiltY):
       
        ind = np.where(tiltY>self.inclination_limit)
        tiltY[ind] = self.inclination_limit
        ind = np.where(tiltY<-self.inclination_limit)
        tiltY[ind] = -self.inclination_limit
               
        return tiltY

    def get_shading_factor(self, sun_vect_cc, tiltY):
        
        # Teta_r is the sun elevation in the plane perpendicular to the 
        # rotation axis of the blocks of panels
        
        # Don't take into account the possibility to have an area with a slope 
        # perpendicular to the rotation axis or a slope of the rotation axis
        
        teta_r_front = np.arctan(sun_vect_cc[:,2]/sun_vect_cc[:,0])
        teta_r_front[sun_vect_cc[:,2]<0] = 'NaN'
        teta_r_front[sun_vect_cc[:,0]<0] = 'NaN'
        
        teta_r_rear = - np.arctan(sun_vect_cc[:,2]/sun_vect_cc[:,0])
        teta_r_rear[sun_vect_cc[:,2]<0] = 'NaN'
        teta_r_rear[sun_vect_cc[:,0]>0] = 'NaN'
                       
        one = np.ones((len(tiltY)))
            
        delta_H_h_l = (np.sin(tiltY)*self.block_dim_x)                    # Height difference between highest point of one panel and the lowest point of the panel just next to it
        delta_L_h_l_front = (self.block_space_x*one)-(np.cos(tiltY)*
                                                      self.block_dim_x)        # Distance between the highest point of one panel and the lowest point of the panel just next to it
        delta_L_h_l_rear = (self.block_space_x*one)+(np.cos(tiltY)*
                                                      self.block_dim_x)
        
        sun_elev_treshold_front = np.arctan(delta_H_h_l/delta_L_h_l_front)     # Sun elevation at which shade factor reaches 0, which is the min value of shade factor
        sun_elev_treshold_rear = np.arctan(delta_H_h_l/delta_L_h_l_rear)
            
        shade_factor_max = one                                                 # Max value of the shade factor
            
        m_front = -shade_factor_max/sun_elev_treshold_front                    # Angular coefficient of the linear equation
        m_rear = -shade_factor_max/sun_elev_treshold_rear
            
        p = shade_factor_max                                                   # y-intercept
            
        SF_front = m_front*teta_r_front + p                               # Linear equation
        SF_rear = m_rear*teta_r_rear + p
                
        SF_front[np.isnan(teta_r_front)] = 1                              # When sun elevation is < 0 or the sun on the other side of the panel face ==> SF = 1
        SF_rear[np.isnan(teta_r_rear)] = 1
        
        SF_front[np.where(teta_r_front>sun_elev_treshold_front)] = 0      # When sun elevation is > treshold, then the SF is nul
        SF_rear[np.where(teta_r_rear>sun_elev_treshold_rear)] = 0  
        
        return SF_front, SF_rear
         
        
