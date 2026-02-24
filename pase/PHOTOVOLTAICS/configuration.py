#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
#Authors : Roxane Bruhwyler (roxane.bruhwyler@uliege.be or roxane.bruhwyler@hotmail.com) and Nicolas De Cock (nicolas.decock1@gmail.com)
#This file is part of the PASE software, and is distributed under the MIT license.

import pyvista as pyV
import numpy as np
import pandas as pd
import os
from pase.user_support_tools import prompt
from pase.user_support_tools import PASE_Logger
from pase.DATA_MANAGEMENT.helpers import get_sampling_period

pyV.global_theme.allow_empty_mesh = True

class MultiBlock_PASE(pyV.MultiBlock):
    '''
    New class which add new functionnalities
    '''
    
    def Get_Lowest_Corners(self,polydata):
        corners = polydata.points
        lowestCorner = corners[corners[:,2]==np.min(corners[:,2]),:]
        if len(lowestCorner) == 2:
            lowestCorner = np.hstack([lowestCorner[0,:],lowestCorner[1,:]])
            return lowestCorner
        elif len(lowestCorner) == 1:
            otherCorners = corners[~corners[:,2]==np.min(corners[:,2]),:]
            SecondLowestCorner = otherCorners[otherCorners[:,2]==np.min(otherCorners[:,2]),:]
            lowestCorner = np.hstack([lowestCorner,SecondLowestCorner])
            return lowestCorner
        else:
            raise("More than 2 lowest corners found")
 
    def Get_Lowest_Corners_Multiblock(self,flag='PV'):
        geometry = self.Get_Polydata_By_Flag('PV')
        for i,g in enumerate(geometry):
            if i ==0:
                corners = self.Get_Lowest_Corners(g)  
            else:
                corners = np.vstack([corners,self.Get_Lowest_Corners(g)])
        return corners

    def Get_Area_Multiblock(self,flag='PV'):
        geometry = self.Get_Polydata_By_Flag('PV')

        for i,g in enumerate(self):
            if i ==0:
                areas = g.area 
            else:
                areas = np.vstack([areas,g.area ])
        return areas
    
    def Get_Height_Multiblock(self,flag='PV'):
        geometry = self.Get_Polydata_By_Flag('PV')

        for i,g in enumerate(self):
            if i ==0:
                height = np.array([np.min(g.points[:,2])])
            else:
                height = np.vstack([height,np.min(g.points[:,2]) ])
        return height.reshape(len(height),1)
    
    def Get_Normal_Multiblock(self,flag='PV'):
        geometry = self.Get_Polydata_By_Flag('PV')

        for i,g in enumerate(self):
            if i ==0:
                areas = g.cell_normals[0]
            else:
                areas = np.vstack([areas,g.cell_normals[0] ])
        return areas
    
    def Get_Polydata_By_Flag(self,flag):
        multi = MultiBlock_PASE()
        for i in range(self.n_blocks):
            if self.get_block_name(i) in flag:
                multi.append(self[i], self.get_block_name(i))
        return multi

class PV_Configuration_3D:
    
    def __init__(self, PV_i, sun_vector, ind_daytime, sim_start_year, sim_end_year, precision_level_sun, visualization=False):
        
        if ((precision_level_sun != 3)
                and (PV_i['RotationAxisNumber'] == 1)
                and (PV_i['TrackingControl'] > 0)):
            PASE_Logger('When having a one-rotation axis PV central with the option '
                        'TrackingControl on 1 or 2, the PrecisionLevelOnSunPosition '
                        'parameter should be set to 3.', 'ERROR', 'value')
        
        PV_i = self.get_dict_default_parameters(PV_i)
        
        self.panel_dim_x = PV_i['PanelDimensionX']
        self.panel_dim_y = PV_i['PanelDimensionY']
        panel_thickness = PV_i['PanelThickness']
        self.repet_dist_panels_x = PV_i['RepetitionDistanceOfPanelsX']
        self.repet_dist_panels_y = PV_i['RepetitionDistanceOfPanelsY']
        self.n_panels_x = PV_i['NumberOfPanelsX']
        self.n_panels_y = PV_i['NumberOfPanelsY']
        self.repet_dist_block_x = PV_i['RepetitionDistanceOfPVBlocksX']
        self.repet_dist_block_y = PV_i['RepetitionDistanceOfPVBlocksY']
        self.n_blocks_x = PV_i['NumberOfPVBlocksX']
        self.n_blocks_y = PV_i['NumberOfPVBlocksY']
        self.height = PV_i['Height']
        self.azimut = PV_i['CentralAzimut']
        self.GCR_x = (PV_i['PanelDimensionX']*PV_i['NumberOfPanelsX']/
                      PV_i['RepetitionDistanceOfPVBlocksX'])        
        self.two_facets_rel_position = PV_i['TwoFacetsRelativePosition']
        
        self.rot_axis_nbr = PV_i['RotationAxisNumber']
        self.vector_file = PV_i['TrackingControlVectorFile']
        self.same_track_all_years = PV_i['SameTrackingAllYears']
        self.ind_daytime = ind_daytime
        self.sim_start_year = sim_start_year
        self.sim_end_year = sim_end_year
        
        self.visualization = visualization
        
        if panel_thickness is True:
            first_panel = self.create_first_panel_3D(PV_i["PanelDimensionZ"])
        else:
            first_panel = self.create_first_panel(PV_i["PanelDimensionZ"]/2)
            
        PV_block_PD, xyz_block = self.create_block_of_panels(first_panel)
        
        
        if self.rot_axis_nbr == 0:
            PV_block_PD = self.rotation_1st_axis(PV_block_PD, PV_i['TiltY'])
            self.tilt = PV_i['TiltY']
            self.PV_central_PD, self.PV_central_MB = self.create_central(PV_block_PD,
                                                                         first_panel,
                                                                         xyz_block)
            
            
        else:
            if PV_i['TrackingControl'] == 0 or PV_i['TrackingControl'] == 1:
                # Always back-tracking or balanced tracking activated, the external
                # file contains 0 and 1 values for anti-tracking and back-tracking
                # operation
                self.get_tiltY_along_time(sun_vector,
                                          PV_i['TrackingControl'],
                                          PV_i['TrackingControlVectorFile'],
                                          np.deg2rad(PV_i['InclinationLimit']))

            else:
                # Custom tracking activated, the external file contains the exact
                # inclination angles of the PV modules along time.
                self.tiltY_along_time, self.tiltY_along_time_years = self.get_tiltY_from_external_file()
            
            if ((PV_i['TrackingControl'] == 0) or (self.same_track_all_years == 1)):
                #If it is always back-tracking or the same strategy of tracking for all
                # the years simulated ==> Creation of a list of polydatas
                self.PV_central_PD = []
                self.create_centrals_along_time(self.tiltY_along_time, PV_block_PD)
                
            else: # If there are different control strategies of the trackers on the simulated years ==> Creation of a dictionnary of lists of polydatas (as much list as the number of years simulated)
                PV_central_PD_years = {}
                for yr in range(self.sim_start_year, self.sim_end_year+1, 1):
                    self.PV_central_PD = []
                    self.create_centrals_along_time(self.tiltY_along_time_years[str(yr)], PV_block_PD)
                    PV_central_PD_years[str(yr)] = self.PV_central_PD
                self.PV_central_PD = PV_central_PD_years
                        
                        
    def create_centrals_along_time(self, tiltY_a_t, PV_block_PD):
        """
        Method that creates PV centrals with different tilts along time under the form of a list of polydata.

        Parameters
        ----------
        tiltY_a_t : array
            Array giving the tilt of the 1-axis rotation system along time during one year.
        PV_block_PD : pyvista polydata
            Polydata representing a block of PV modules.

        Returns
        -------
        None.

        """
        
        counter_viz = 0
        for tilt in tiltY_a_t:
            PV_block_tilted = self.rotation_1st_axis(PV_block_PD, tilt)
            PV_central, PV_central_mb = self.create_central(PV_block_tilted)
            self.PV_central_PD.append(PV_central)
            
            # If visualization is activated, let the user choose to continue to 
            # visualise each central polydata or to stop the visualisation
            if self.visualization:
                counter_viz += 1
            # Prompt : keep showing PV structure ?
            if counter_viz % 3 == 0 and self.visualization:
                counter_viz += 1
                resp = prompt('Keep showing PV structures ? y/[n]', valid=('y', 'n'), default='n')
                if resp == 'n':
                    self.visualization = False
            
    #Set default parameters in the dict, this avoid error of missing key
    def get_dict_default_parameters(self, PV_i):
        
        keys = list(PV_i.keys())
        if not("PanelDimensionZ" in keys):
            PV_i["PanelDimensionZ"] = 0.1
        if not("MeshConfig" in keys):
            PV_i["MeshConfig"] = False
        return PV_i
            
    def create_first_panel(self, z_level = 0):
                
        first_panel_vertices = np.array([[-self.panel_dim_x/2, self.panel_dim_y/2, z_level],
                                         [self.panel_dim_x/2, self.panel_dim_y/2, z_level],
                                         [-self.panel_dim_x/2, -self.panel_dim_y/2, z_level],
                                         [self.panel_dim_x/2, -self.panel_dim_y/2, z_level]])
        
        first_panel_meshes = np.hstack([[3, 0, 1, 2],    # first triangular mesh
                                        [3, 1, 2, 3],])  # second triangular mesh
        
        first_panel = pyV.PolyData(first_panel_vertices, first_panel_meshes)
        
        return first_panel
    
    
    def create_first_panel_3D(self,panel_dimZ):
                 
         first_panel_vertices = np.array([
                                          [-self.panel_dim_x/2, self.panel_dim_y/2, panel_dimZ/2],
                                          [self.panel_dim_x/2, self.panel_dim_y/2, panel_dimZ/2],
                                          [-self.panel_dim_x/2, -self.panel_dim_y/2, panel_dimZ/2],
                                          [self.panel_dim_x/2, -self.panel_dim_y/2, panel_dimZ/2],
                                          
                                          [-self.panel_dim_x/2, self.panel_dim_y/2, -panel_dimZ/2],
                                          [self.panel_dim_x/2, self.panel_dim_y/2, -panel_dimZ/2],
                                          [-self.panel_dim_x/2, -self.panel_dim_y/2, -panel_dimZ/2],
                                          [self.panel_dim_x/2, -self.panel_dim_y/2, -panel_dimZ/2],

                                          ])
         
         first_panel_meshes = np.hstack([
                                         [3, 0, 1, 2],    # first triangular mesh
                                         [3, 1, 2, 3],
                                         [3, 4, 5, 6],    
                                         [3, 5, 6, 7],
                                         [3, 1, 3, 7],    
                                         [3, 1, 5, 7],
                                         [3, 0, 2, 6],
                                         [3, 0, 4, 6],
                                         [3, 2, 3, 7],
                                         [3, 2, 6, 7],
                                         [3, 0, 1, 5],
                                         [3, 0, 4, 5]
                                         ])  # second triangular mesh
         
         first_panel = pyV.PolyData(first_panel_vertices, first_panel_meshes)
         
         return first_panel
        
    
    def create_block_of_panels(self,
                               fst_panel):

        xrng = np.linspace(self.repet_dist_panels_x*0.5*(1-self.n_panels_x),
                         self.repet_dist_panels_x*0.5*(self.n_panels_x-1),
                         self.n_panels_x, dtype=np.float32)
        yrng = np.linspace(self.repet_dist_panels_y*0.5*(1-self.n_panels_y),
                         self.repet_dist_panels_y*0.5*(self.n_panels_y-1),
                         self.n_panels_y, dtype=np.float32)
        zrng = np.arange(0, 1, 2, dtype=np.float32)
        
        x, y, z = np.meshgrid(xrng, yrng, zrng)            
        GlobalMesh = pyV.StructuredGrid(x, y, z)
        PV_block_polydata  = GlobalMesh.glyph(geom=fst_panel, factor=1)
        
        #From Stackoverflow 3D coordinates from meshgrid
        xyz = np.stack(np.meshgrid(xrng, yrng, zrng),axis = -1).reshape(-1,3)  
        
        return PV_block_polydata, xyz
        
    def rotation_1st_axis(self, PV_polydata_or_multiblock, tilt, center=None):
        if type(PV_polydata_or_multiblock) == pyV.core.pointset.PolyData:
            PV_polydata_or_multiblock = PV_polydata_or_multiblock.rotate_y(tilt)
        
        else:
            for i, panel in enumerate(PV_polydata_or_multiblock):
                panel.rotate_y(tilt, center[i], inplace=True)
        
        return PV_polydata_or_multiblock 
        
    def create_central(self, PV_block_polydata, fst_panel=None, xyz_block=None):
        
        xrng = np.linspace(self.repet_dist_block_x*0.5*(1-self.n_blocks_x)+self.two_facets_rel_position,
                         self.repet_dist_block_x*0.5*(self.n_blocks_x-1)+self.two_facets_rel_position,
                         self.n_blocks_x, dtype=np.float32)
        yrng = np.linspace(self.repet_dist_block_y*0.5*(1-self.n_blocks_y),
                         self.repet_dist_block_y*0.5*(self.n_blocks_y-1),
                         self.n_blocks_y, dtype=np.float32)
        zrng = np.arange(self.height, self.height*2, self.height, dtype=np.float32)
        x, y, z = np.meshgrid(xrng, yrng, zrng)
        
        GlobalMesh = pyV.StructuredGrid(x, y, z)        
        PV_central_polydata = GlobalMesh.glyph(geom=PV_block_polydata, factor=1)        
        PV_central_polydata = PV_central_polydata.rotate_z(-self.azimut)
        
        if self.rot_axis_nbr == 0:   
            #From Stackoverflow 3D coordinates from meshgrid
            xyz_central = np.stack(np.meshgrid(xrng, yrng, zrng),axis = -1).reshape(-1,3)
                    
            PV_central_multiblock = MultiBlock_PASE()  
            #rot_centre_list = []
            for coord_block in xyz_central:
                for coord_panel in xyz_block:
                    PV_central_multiblock.append(fst_panel.copy().translate(coord_panel)
                                                 .translate(coord_block)
                                                 .rotate_y(self.tilt,coord_block,inplace=True)
                                                 .rotate_z(-self.azimut),'PV')
                    #rot_centre_list.append(coord_block)
            
            #PV_central_multiblock = self.rotation_1st_axis(PV_central_multiblock, self.tilt, rot_centre_list)
        else:
            PV_central_multiblock = None
        
        if self.visualization:
            plotter = pyV.Plotter(lighting=None)
            plotter.add_mesh(PV_central_polydata, color='black')
            
            ground = np.array([[-100, 100, 0],
                               [100, 100, 0],
                               [-100, -100, 0],
                               [100, -100, 0]])
            
            ground_m = np.hstack([[3, 0, 1, 2],    
                                  [3, 1, 2, 3],])
            
            grnd = pyV.PolyData(ground, ground_m)
            
            plotter.add_mesh(grnd, color='green', opacity=0.5)

            labels = dict(zlabel='Z (ZENITH)', xlabel='X (EAST)',
                          ylabel='Y (NORTH)')
            plotter.add_axes(**labels)
            
            light = pyV.Light()
            light.set_direction_angle(30, 45)    
            plotter.add_light(light)
            
            #plotter.set_background(color='#A6D0DE')
            
            plotter.show()
            
        return PV_central_polydata, PV_central_multiblock
            
    def get_tiltY_along_time(self, sun_vect, tracking_control, vector_file, limit_angle):
                    
        sun_vect_central_coord = self.get_sun_vect_in_central_coord(sun_vect)
        true_tracking_angle = self.get_true_tracking_angle(sun_vect_central_coord)
        self.TiltY_true_tracking = np.rad2deg(true_tracking_angle)
        backT_corr_angle = self.get_backT_corr_angle(true_tracking_angle)
        tiltY_corrected = self.get_corrected_tracking_angle(true_tracking_angle,
                                                             backT_corr_angle)
        
        self.tiltY_along_time = tiltY_corrected
        
        if tracking_control == 1:  #Balanced tracking activated, the external file contains 0 and 1 values for anti-tracking and back-tracking operation
            vctr, vctr_years = self.get_tiltY_from_external_file()
            
            if self.same_track_all_years == 1:
                self.apply_balanced_tracking(vctr, true_tracking_angle, tiltY_corrected, limit_angle)
            else:
                self.tiltY_along_time_years = {}
                for yr in range(self.sim_start_year, self.sim_end_year+1, 1):
                    self.apply_balanced_tracking(vctr_years[str(yr)], true_tracking_angle, tiltY_corrected, limit_angle)
                    self.tiltY_along_time_years[str(yr)] = self.tiltY_along_time
        
        else:  # Always back_tracking option
            self.get_limitated_angle(limit_angle)
            self.tiltY_along_time = np.rad2deg(self.tiltY_along_time)
        
    def get_tiltY_from_external_file(self):        
        
        vector_i = pd.read_csv(os.path.join('INPUTS', 'AV_CENTRAL',
                                          self.vector_file + '.csv'),
                             delimiter = ',|;', index_col=None, engine='python')
        fq=get_sampling_period(vector_i['Datetime'], format='%d-%m-%Y %H:%M:%S')
        # Compute the number of timestep in a day depending on the frequency of tilt data
        SECONDS_PER_DAY = 86400
        num_time_steps_per_day = SECONDS_PER_DAY/(int(fq[:-1]))
        vctr_years = {}
        
        if self.same_track_all_years == 1:
            vector = np.array(vector_i['Tilt'])
            
            if len(vector) != num_time_steps_per_day*365:
                PASE_Logger('When choosing option 1 for the parameter '
                            'SameTrackingAllYears of the AV_CENTRAL, the tracking '
                            'control file must have the length of one non leap year',
                            'ERROR', 'value')
            vector = vector[self.ind_daytime]
        
        else:            
            if len(vector_i['Tilt']) != num_time_steps_per_day*365*(self.sim_end_year+1-self.sim_start_year):
                PASE_Logger('When choosing option 0 for the parameter '
                            'SameTrackingAllYears of the AV_CENTRAL, the tracking '
                            'control file must contain all the years of your simulation '
                            'but without the 29th february for leap years.',
                            'ERROR', 'value')
            else:
                count = 0
                for yr in range(self.sim_start_year, self.sim_end_year+1, 1):                       
                    vector = np.array(vector_i['Tilt'])[int(count*num_time_steps_per_day*365):int((count+1)*num_time_steps_per_day*365)]
                    count+=1
                    vector = vector[self.ind_daytime]
                    vctr_years[str(yr)] = vector
        
        return vector, vctr_years
    
    def apply_balanced_tracking(self, vector, true_tracking_angle, tiltY_corrected, limit_angle):
        
        ind_0 = np.where(vector==0)  # mask for anti-tracking timesteps
        ind_1 = np.where(vector==1)  # mask for back-tracking timesteps

        # neg: mask to identify positive values of the tracking angle
        neg = np.where(true_tracking_angle >= 0)

        # antitracking_signed: angle used to go from true tracking angle (normal of PV modules
        # pointing towards the sun) to anti-tracking angle (PV modules parallel
        # to the sun). All values are either +pi/2 or -pi/2
        antitracking_signed = np.ones(len(true_tracking_angle))*np.pi/2

        antitracking_signed[neg] = -antitracking_signed[neg]

        # Set angles at ind_0 to anti-tracking values
        self.tiltY_along_time[ind_0] = true_tracking_angle[ind_0] + antitracking_signed[ind_0]

        # Set angles at ind_1 to back-tracking values
        self.tiltY_along_time[ind_1] = tiltY_corrected[ind_1]
        
        # Clip values
        self.get_limitated_angle(limit_angle)
        self.tiltY_along_time = np.rad2deg(self.tiltY_along_time)
        
    def get_sun_vect_in_central_coord(self, sun_vect):
        # Do not take into account the slope of the area and the slope of the 
        # rotation axis (see the previous framework to complete)
        sun_vect_CC = np.zeros((len(sun_vect[:,0]),3))
            
        sun_vect_CC[:,0] = sun_vect[:,0]*np.cos(np.deg2rad(self.azimut))\
            - sun_vect[:,1]*np.sin(np.deg2rad(self.azimut))
                                                     
        sun_vect_CC[:,1] = sun_vect[:,0]*np.sin(np.deg2rad(self.azimut))\
            + sun_vect[:,1]*np.cos(np.deg2rad(self.azimut))
                                                       
        sun_vect_CC[:,2] = sun_vect[:,2]
        
        return sun_vect_CC
    
    
    def get_true_tracking_angle(self, sun_v_central_coord):
                    
        true_tracking_angle = np.arctan2(sun_v_central_coord[:,0],
                                         sun_v_central_coord[:,2])
            
        return true_tracking_angle
        
    def get_backT_corr_angle(self, true_angle):
        
        value = np.abs(np.cos(true_angle)/self.GCR_x)
           
        backT_corr_angle = np.zeros((len(true_angle)))
        backT_corr_angle[value>=1] = 0
        backT_corr_angle[value<1] = (-np.sign(true_angle[value<1])
                                     *np.arccos((np.abs(np.cos(true_angle[value<1])))/
                                                         self.GCR_x))
        
        return backT_corr_angle
    
    def get_corrected_tracking_angle(self, true_T_angle, backT_corr_angle):
            
        corrected_tiltY = true_T_angle + backT_corr_angle
                    
        return corrected_tiltY
    
    def get_limitated_angle(self, limit_angle):
       
        ind = np.where(self.tiltY_along_time>limit_angle)
        self.tiltY_along_time[ind] = limit_angle
        ind = np.where(self.tiltY_along_time<-limit_angle)
        self.tiltY_along_time[ind] = -limit_angle
        
        
