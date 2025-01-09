#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
# Authors : Roxane Bruhwyler (roxane.bruhwyler@uliege.be or roxane.bruhwyler@hotmail.com) and Nicolas De Cock (nicolas.decock1@gmail.com)
# This file is part of the PASE software, and is distributed under the MIT license.

import numpy as np
import pandas as pd
import pyvista as pyV
import pvlib.solarposition as pvlibSP
import matplotlib.pyplot as plt
import os
import pvlib.irradiance as pvlibI
#from pyquaternion import Quaternion
from scipy.spatial.transform import Rotation as R

def fibonacci_half_sphere(samples=18):
    """
    Function computing a number of direction sampling a virtual upper half sphere with a center at 0,0,0

    Parameters:
        samples (int): Number of directions

    Returns:
       Directions (np.array): Matrix (samples x 3) providing the direction
    """
    phi = np.pi * (3. - np.sqrt(5.))
    i = np.linspace(0, samples-1, num=samples)
    yp = (1 - i/float(samples-1))
    radius = np.sqrt(1-yp**2)
    theta = phi * i
    xp = np.cos(theta) * radius
    zp = np.sin(theta) * radius
    return np.column_stack([xp, zp, yp])


class Sun_positions:

    def __init__(self, lat, long, freq_deter, TZ):

        self.lat = lat
        self.long = long
        self.get_solar_positions(freq_deter, TZ)

    def get_solar_positions(self, freq_deter, TZ):

        if (freq_deter == 8760 or freq_deter == 8784):
            frq = '1H'
            n = 1
        elif (freq_deter == 35040 or freq_deter == 35136):
            frq = '15min'
            n = 4
        elif (freq_deter == 52560 or freq_deter == 52704):
            frq = '10min'
            n = 6

        self.SD_leap_year(frq, n, TZ)
        self.SD_nonleap_year(frq, n, TZ)

    def SD_leap_year(self, frq, n, TZ):

        index_leap_year = pd.date_range(start='2008-01-01 00:00', freq=frq,
                                        periods=366*24*n, tz=TZ)
        self.sp_leapY = pvlibSP.get_solarposition(index_leap_year,
                                                  self.lat,
                                                  self.long)

        self.sun_vect_leapY = self.get_sun_vector(self.sp_leapY['elevation'],
                                                  self.sp_leapY['azimuth'])

        self.sp_leapY['Top_atm_radiation'] = self.get_top_of_atm_radiation(index_leap_year,
                                                                           n)

    def SD_nonleap_year(self, frq, n, TZ):

        index_com_year = pd.date_range(start='2005-01-01 00:00', freq=frq,
                                       periods=365*24*n, tz=TZ)
        self.sp_nonleapY = pvlibSP.get_solarposition(index_com_year,
                                                     self.lat,
                                                     self.long)

        self.sun_vect_nonleapY = self.get_sun_vector(self.sp_nonleapY['elevation'],
                                                     self.sp_nonleapY['azimuth'])

        self.sp_nonleapY['Top_atm_radiation'] = self.get_top_of_atm_radiation(index_com_year,
                                                                              n)

    def get_sun_vector(self, beta, gamma):
        # Vectorial based system = {0,East=X, North=Y, Zenith=Z}
        # beta : sun elevation (from -90 to 90°), negative angle means it's night
        # gamma : azimuth from north to east
        gamma, beta = gamma*np.pi/180, beta*np.pi/180
        solar_vector = np.zeros((len(gamma), 3))
        solar_vector[:, 0] = np.sin(gamma)*np.cos(beta)
        solar_vector[:, 1] = np.cos(gamma)*np.cos(beta)
        solar_vector[:, 2] = np.sin(beta)
        # SOURCE : Kevin Anderson and Mark Mikofski, Slope-Aware Backtracking for Single-Axis Trackers, NREL
        return solar_vector

    def get_top_of_atm_radiation(self, index, n):

        day_of_year = np.array(index.dayofyear)
        n_days_in_year = day_of_year[len(index)-1]
        solar_declination = self.get_solar_declination(day_of_year)
        solar_hour_angle = self.get_solar_hour_angle(day_of_year, index)

        lat_rad = self.lat*np.pi/180
        solar_cst = 1367
        top_of_atm_radiation = solar_cst*(np.ones(len(index)) +
                                          0.033*np.cos((360*day_of_year/n_days_in_year)*np.pi/180)) * \
            (np.cos(lat_rad)*np.cos(solar_declination) *
             np.cos(solar_hour_angle*np.pi/180) +
             np.sin(lat_rad)*np.sin(solar_declination))
        top_of_atm_radiation[top_of_atm_radiation < 0] = 0
        return top_of_atm_radiation

    def get_solar_declination(self, day_of_year):

        declination = pvlibSP.declination_spencer71(day_of_year)

        return declination

    def get_solar_hour_angle(self, day_of_year, index):

        equation_of_time = pvlibSP.equation_of_time_spencer71(day_of_year)
        solar_hour_angle = pvlibSP.hour_angle(
            index, self.long, equation_of_time)

        return solar_hour_angle


class Light:

    def __init__(self, WD, SP):

        self.data = {}

        for year in WD.keys():

            GHI = WD[year]['G(h)'].to_numpy()

            if int(year) % 4 == 0:
                rad_top_atm = SP.sp_leapY['Top_atm_radiation'].to_numpy()
            else:
                rad_top_atm = SP.sp_nonleapY['Top_atm_radiation'].to_numpy()

            kt = self.get_clearness_sky_index(rad_top_atm, GHI)
            DHI = self.get_diffuse_horizontal_radiation(kt, GHI)
            BHI = self.get_beam_horizontal_radiation(GHI, DHI)
            Ai = self.get_anisotropy_index(rad_top_atm, BHI)
            f = self.get_modulating_factor(GHI, BHI)

            df = pd.DataFrame({'GHI': GHI.tolist(),
                               'BHI': BHI.tolist(),
                               'DHI': DHI.tolist(),
                               'rad_top_atm': rad_top_atm.tolist(),
                               'kt': kt.tolist(),
                               'Ai': Ai.tolist(),
                               'f': f.tolist()}, index=WD[year].index)

            self.data[year] = df

    def get_clearness_sky_index(self, rad_top_atm, GHI):

        kt = np.zeros(len(rad_top_atm))
        kt[rad_top_atm > 0] = np.maximum(0.1, np.minimum(
            GHI[rad_top_atm > 0]/rad_top_atm[rad_top_atm > 0], 0.9))
        kt[np.where(rad_top_atm <= 0)] = 0.1

        return kt

    def get_diffuse_horizontal_radiation(self, kt, GHI):
        # Erbs et al. correlation (1982),
        # source : John A. Duffie, William A. Beckman(auth.)- Solar Engineering of Thermal Processes,
        # Fourth Edition (2013), page 76, equation 2.10.1
        DHI = np.zeros(len(GHI))

        ind = np.where(kt <= 0.8)
        DHI[ind] = (0.9511*np.ones_like(ind)
                    - 0.1604*kt[ind]
                    + 4.388*kt[ind]**2
                    - 16.638*kt[ind]**3
                    + 12.336*kt[ind]**4)*GHI[ind]

        ind = np.where(kt <= 0.22)
        DHI[ind] = (np.ones_like(ind) - 0.09*kt[ind])*GHI[ind]

        ind = np.where(kt > 0.8)
        DHI[ind] = 0.165*GHI[ind]

        return DHI

    def get_beam_horizontal_radiation(self, GHI, DHI):

        BHI = GHI - DHI

        return BHI

    def get_anisotropy_index(self, rad_top_atm, BHI):
        # source : John A. Duffie, William A. Beckman(auth.)- Solar Engineering of Thermal Processes,
        # Fourth Edition (2013), page 92, equation 2.16.3

        Ai = np.zeros(len(rad_top_atm))
        ind = np.where(rad_top_atm != 0)
        Ai[ind] = BHI[ind]/rad_top_atm[ind]

        return Ai

    def get_modulating_factor(self, GHI, BHI):

        f = np.zeros(len(GHI))
        f[GHI > 0] = np.sqrt(BHI[GHI > 0]/GHI[GHI > 0])

        return f


class Sun_positions_sampled:

    def __init__(self, lat, long, precision_lvl, loc_name, freq_deter, TZ):

        self.lat = lat
        self.long = long
        self.loc_name = loc_name
        self.get_solar_positions_sampled(
            lat, long, precision_lvl, freq_deter, TZ)
        self.get_sun_vector(self.SP['elevation'], self.SP['azimuth'])
        # self.get_sun_path_diagram()
        # self.get_PVSyst_Plot()

    def get_solar_positions_sampled(self, lat, long, precision_lvl, freq_deter, TZ):
        """
        Private method, used to compute the sun positions at an hourly or 1/4 hourly frequence
        for each day (precision = 3), one day per week (precision = 2) or one day per month (precision = 1)

        Returns:
           None
       Attribute SP is a dataframe containing the sun positions at the requested sampling
        """
        if (freq_deter == 8760 or freq_deter == 8784):
            frq = '1H'
            n = 1
        elif (freq_deter == 35040 or freq_deter == 35136):
            frq = '15min'
            n = 4
        elif (freq_deter == 52560 or freq_deter == 52704):
            n = 6
            frq = '10min'
        # Query of the sun positions parameters from pvlib
        index = pd.date_range(start='2005-01-01 00:00', freq=frq,
                              periods=365*24*n, tz=TZ)
        solar_position = pvlibSP.get_solarposition(index, lat, long)

        # Sampling based on required precision level
        if precision_lvl == 1:

            SP = solar_position.loc[solar_position.index.day == 15]

        elif precision_lvl == 2:

            SP = solar_position.loc[solar_position.index.day_of_week == 3]

        else:

            SP = solar_position
        # Positions when the sun elevation is below the horizon are discarded to save computation ressources
        self.SP = SP.loc[SP['elevation'] >= 0]

    def get_sun_vector(self, beta, gamma):
        # Vectorial based system = {0,East=X, North=Y, Zenith=Z}
        # beta : sun elevation (from -90 to 90°), negative angle means it's night
        # gamma : azimuth from north to east
        gamma, beta = gamma*np.pi/180, beta*np.pi/180
        self.solar_vector = np.zeros((len(gamma), 3))
        self.solar_vector[:, 0] = np.sin(gamma)*np.cos(beta)
        self.solar_vector[:, 1] = np.cos(gamma)*np.cos(beta)
        self.solar_vector[:, 2] = np.sin(beta)
        # SOURCE : Kevin Anderson and Mark Mikofski, Slope-Aware Backtracking for Single-Axis Trackers, NREL

    def get_sun_path_diagram(self):

        # SOURCE : https://pvlib-python.readthedocs.io/en/stable/gallery/solar-position/plot_sunpath_diagrams.html#sphx-glr-gallery-solar-position-plot-sunpath-diagrams-py

        fig = plt.figure()
        ax = plt.subplot(1, 1, 1, projection='polar')
        points = ax.scatter(np.radians(self.SP.azimuth), self.SP.apparent_zenith,
                            s=2, label=None, c=self.SP.doy.round(0))
        ax.figure.colorbar(points)

        self.SP = self.SP.reset_index(level='hour')

        # draw hour labels
        SP_june = self.SP.query("month == 6")
        for h in np.unique(SP_june.hour):
            # choose label position by the smallest radius for each hour
            subset = SP_june.loc[SP_june['hour'] == h]
            r = subset.apparent_zenith
            pos = subset.loc[r.idxmin(), :]
            ax.text(np.radians(pos['azimuth']), pos['apparent_zenith'], str(h))

        # draw individual days
        for date in pd.to_datetime(['2019-03-21', '2019-06-21', '2019-12-21']):
            times = pd.date_range(date, date+pd.Timedelta('24h'), freq='5min')
            solpos = pvlibSP.get_solarposition(times,
                                               self.lat,
                                               self.long)
            solpos = solpos.loc[solpos['apparent_elevation'] > 0, :]
            label = date.strftime('%Y-%m-%d')
            ax.plot(np.radians(solpos.azimuth),
                    solpos.apparent_zenith, label=label)

        ax.figure.legend(loc='upper left')

        # change coordinates to be like a compass
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.set_rmax(90)

        fig.savefig(os.path.join('OUTPUTS', 'GRAPHS',
                    'SunPathDiagram_'+self.loc_name+'.svg'))

    def get_PVSyst_Plot(self):

        fig, ax = plt.subplots()
        points = ax.scatter(self.SP.azimuth, self.SP.apparent_elevation, s=2,
                            c=self.SP.doy.round(0), label=None)
        fig.colorbar(points)

        SP_june = self.SP.query("month == 6")

        for h in np.unique(SP_june.hour):
            # choose label position by the largest elevation for each hour
            subset = SP_june.loc[SP_june['hour'] == h]
            height = subset.apparent_elevation
            pos = subset.loc[height.idxmax(), :]
            ax.text(pos['azimuth'], pos['apparent_elevation'], str(h))

        for date in pd.to_datetime(['2019-03-21', '2019-06-21', '2019-09-21', '2019-12-21']):
            times = pd.date_range(date, date+pd.Timedelta('24h'), freq='5min')
            solpos = pvlibSP.get_solarposition(times,
                                               self.lat,
                                               self.long)
            solpos = solpos.loc[solpos['apparent_elevation'] > 0, :]
            label = date.strftime('%Y-%m-%d')
            ax.plot(solpos.azimuth, solpos.apparent_elevation, label=label)

        ax.figure.legend(loc='upper left')
        ax.set_xlabel('Solar Azimuth (degrees)')
        ax.set_ylabel('Solar Elevation (degrees)')

        plt.show()
        fig.savefig(os.path.join('OUTPUTS', 'GRAPHS',
                    'PVSystDiagram_'+self.loc_name+'.svg'))


class Ray_casting_scene:
    '''
    Class Light_shade_scene

    This class compute the diffuse and direct light using ray casting.
    The ray casting requires point sources from which the ray are casted and direction  
    towards the ray are casted. The point sources are provided by the "Mesh" class.
    For diffuse light, the directions are compute within the class, whilst for direct light
    the directions require the position of the sun which is an input of the class.


    The class is initiate with a mesh containing the source points and a geometry
    '''
    # The class light shade scene init with a geometry (pyvista.polydata) and a mesh instance

    def __init__(self, mesh, geometry):
        self.mesh = mesh
        self.sourcepoints = self.mesh.get_sourcepoints()
        self.geometry = geometry
        self.n_sourcepoints = self.sourcepoints.shape[0]
        self.sources_flag_dict = mesh.get_sources_flag_dict()

    def get_light_maps(self, n_small_suns, sun_P):

        if type(self.geometry) == list:
            sv = np.zeros((1, 3))
            self.dir_map = np.zeros((len(self.sourcepoints), len(sun_P[:, 0])))
            self.diff_map = np.zeros(
                (len(self.sourcepoints), len(sun_P[:, 0])))

            for time in range(len(sun_P[:, 0])):
                print(time)
                geometry = self.geometry[time]
                difff_map = self.diffuse_map(geometry, n_small_suns)
                sv[0, :] = sun_P[time, :]
                dirrr_map = self.direct_map(sv, geometry)
                self.dir_map[:, time] = dirrr_map
                self.diff_map[:, time] = difff_map
        else:
            self.diff_map = self.diffuse_map(self.geometry, n_small_suns)
            self.dir_map = self.direct_map(sun_P, self.geometry)
#            self.diffusers_map = self.diffusers_map(sun_P, self.geometry)

    def self_intercept(self, SourcePoints, intercept_points, id_rays_stopped, tol=0.01):
        """
        Private method, used to discard auto-intercept of rays. This can happend when a mesh has been
        done on a geometry (e.g. on a top of a PV). The ray can be intercept nearly at his starting position

        Parameters:
            SourcePoints (np.ndarray n x 3): Coordinates of the source points
            intercept_points (np.ndarray n x 3): Coordinates of the interception points
            id_rays_stopped  (list of int): List containing the mapping 
                                            between the source points and the interception points
            tol (float): maximal distance below which an interception is discarded

        Returns:
           cleaned id_rays_stopped list where the auto-interception have been removed
        """

        delta = np.linalg.norm(
            intercept_points - SourcePoints[id_rays_stopped, :], axis=1)
        return np.unique(id_rays_stopped[delta > tol])

    def diffuse_map(self, geometry, n_small_suns=180):
        """
        Public method, compute the diffuse light at the point sources defined in the input mesh using
         the approximation of a isotropic half sphere sky. 
         The method uses the mesh and the geometry set at the initialization of the instance

        Parameters:
            n_small_suns (int): number of sources consider in the sky for the diffuse light computation
            higher number will provide a better accuracy but heavier computation

        Returns:
           Diffu (np.array 1 x n):  Providing a vector with the fraction ([0-1]) of diffuse light 
                                   for each of the "n" source points defined in the mesh
        """

        # Get direction of ray to reach the small suns and compute the sky view of each point
        pTarget = fibonacci_half_sphere(n_small_suns)

        # Creation of the source points array (Nx3) with N = len(Source) * len(n_small_suns)
        SourcePoints = np.repeat(np.column_stack((
            self.sourcepoints[:, 0],
            self.sourcepoints[:, 1],
            self.sourcepoints[:, 2]
        )),
            n_small_suns,
            axis=0)

        # Creation of the target points array (Nx3) with N = len(Source) * len(n_small_suns)
        TargetPoints = np.tile(pTarget, [self.n_sourcepoints, 1])

        # Computation of the ray interception of the N rays
        # id_rays_stopped provided the index of the ray which has been intercepted
        intercept_points, id_rays_stopped, _ = geometry.multi_ray_trace(SourcePoints,
                                                                        TargetPoints,
                                                                        first_point=False,
                                                                        retry=False)

        id_rays_stopped_filtred = self.self_intercept(
            SourcePoints, intercept_points, id_rays_stopped, tol=0.01)

        # Creation of a vector providing the sourceID from which each ray has been shooted

        SourceID = np.repeat(np.linspace(0,
                                         self.n_sourcepoints-1,
                                         self.n_sourcepoints),
                             n_small_suns,
                             axis=0)

        # Touched provide a list with the sourceID of the intercept ray
        # Then the number of time a ray from a position has been intercepted is count
        # and given in the counts variable
        Touched = SourceID[id_rays_stopped_filtred]
        unique, counts = np.unique(Touched, return_counts=True)

        # Creation of the empty matrix of sky view
        Diffu = np.ones(self.n_sourcepoints, dtype=np.float16)

        # Transformation of the 1D index to 2D indexes
        # matrix_index = np.unravel_index(unique.astype("int"),Diffu.shape)

        # Computation of the sky view by removing the fraction of intercepted ray at each location
        Diffu[unique.astype("int")] = 1 - counts/n_small_suns

        return Diffu
    
    def get_diffuser_map(self, diffusers, geometry):
        n_direct = diffusers.x_sr.shape[0]*diffusers.x_sr.shape[1]
        pTarget = np.array([diffusers.x_sr, diffusers.y_sr, diffusers.z_sr]).T
        print(pTarget.shape)
        if len(pTarget.shape) == 3:pTarget = pTarget.reshape((pTarget.shape[0]*pTarget.shape[1], 3))
        SourcePoints = np.repeat(np.column_stack((
            self.sourcepoints[:, 0],
            self.sourcepoints[:, 1],
            self.sourcepoints[:, 2]
        )),
            n_direct,
            axis=0)
        TargetPoints = np.tile(pTarget, [self.n_sourcepoints, 1])
        print(TargetPoints.shape)
        print(SourcePoints.shape)
        # Computation of the ray interception of the N rays
        # id_rays_stopped provided the index of the ray which has been intercepted
        intercept_points, id_rays_stopped, _ = geometry.multi_ray_trace(SourcePoints,
                                                                        TargetPoints,
                                                                        first_point=False,
                                                                        retry=False)

        id_rays_stopped_filtred = self.self_intercept(
            SourcePoints, intercept_points, id_rays_stopped, tol=0.01)

        # Creation of a vector providing the sourceID from which each ray has been shooted

        SourceID = np.repeat(np.linspace(0,
                                         self.n_sourcepoints-1,
                                         self.n_sourcepoints),
                             n_direct,
                             axis=0)
        SourceID = SourceID.reshape(self.n_sourcepoints, diffusers.x_sr.shape[1],diffusers.x_sr.shape[0]).sum(axis=2)
        #id_rays_stopped_filtred = id_rays_stopped_filtred.reshape(self.n_sourcepoints, diffusers.x_sr.shape[1],diffusers.x_sr.shape[0]).sum(axis=2)
        print(id_rays_stopped_filtred)
        # Touched provide a list with the sourceID of the intercept ray
        # Then the number of time a ray from a position has been intercepted is count
        # and given in the counts variable
        Touched = SourceID[id_rays_stopped_filtred]
        unique, counts = np.unique(Touched, return_counts=True, axis=0)

        # Creation of the empty matrix of sky view
        Diffusers_map= np.ones(self.n_sourcepoints, dtype=np.float16)

        # Transformation of the 1D index to 2D indexes
        # matrix_index = np.unravel_index(unique.astype("int"),Diffu.shape)

        # Computation of the sky view by removing the fraction of intercepted ray at each location
        Diffusers_map[unique.astype("int")] = 1 - counts/n_direct
        #Diffusers_map = Diffusers_map.reshape(self.n_sourcepoints, diffusers.x_sr.shape[1],diffusers.x_sr.shape[0]).sum(axis=2)
        return Diffusers_map

    def get_direct_map_by_flag(self, Flags):
        """
        Public method, filter the computed Direct_Map based on flags

        Parameters:
            Flags (list of str): flag used to filter the direct_map

        Returns:
           direct_t_map (np.array t x n):  Providing a matrix of boolean (0/1) for each source points (n) and each
                                           sun positions (t). If the point does not directly see the sun a value of 0 is given.
        """

        Index = self.mesh.get_source_points_index(Flags)
        return self.dir_map[Index, :]

    def get_diffuse_map_by_flag(self, Flags):
        """
        Public method, filter the computed Diffuse_Map based on flags


        Parameters:
            Flags (list of str): flag used to filter the diffuse_map

        Returns:
           Diffu (np.array 1 x n):  Providing a vector with the fraction ([0-1]) of diffuse light 
                                   for each of the "n" source points defined in the mesh
        """

        Index = self.mesh.get_source_points_index(Flags)
        return self.diff_map[Index]

    def get_irradiation_map_by_flag(self, Flags):
        """
        Public method, filter the computed Diffuse_Map based on flags


        Parameters:
            Flags (list of str): flag used to filter the diffuse_map

        Returns:
            Diffu (np.array 1 x n):  Providing a vector with the fraction ([0-1]) of diffuse light 
                                    for each of the "n" source points defined in the mesh
        """

        Index = self.mesh.get_source_points_index(Flags)
        return {y: self.daily_irr_spat[y][:, Index] for y in self.daily_irr_spat}

    def direct_map(self, sun_P, geometry):
        """
        Public method, compute the direct light at the point sources defined in the input mesh for
         the positions provide in the sun_P input.
         The method uses the mesh and the geometry set at the initialization of the instance


        Parameters:
            sun_P (np.array t x 3): sun positions

        Returns:
           direct_ID_t_map (np.array n x t):  Providing a matrix of boolean (0/1) for each source points (n) and each
                                           sun positions (t). If the point does not directly see the sun a value of 0 is given.
        """
        # Creation of the source points array (Nx3) with N = len(Source) * len(sun_positions)
        SourcePoints = np.repeat(np.column_stack((
            self.sourcepoints[:, 0],
            self.sourcepoints[:, 1],
            self.sourcepoints[:, 2]
        )),
            len(sun_P[:, 0]),
            axis=0)

        # Creation of the target points array (Nx3) with N = len(Source) * len(sun_positions)
        TargetPoints = np.tile(sun_P, [self.n_sourcepoints, 1])

        # Computation of the ray interception of the N rays
        # id_rays_stopped provided the index of the ray which has been intercepted
        intercept_points, id_rays_stopped, _ = geometry.multi_ray_trace(SourcePoints,
                                                                        TargetPoints,
                                                                        first_point=False,
                                                                        retry=False)

        # Creation of the initial direct map based on the shape of sun_Positions
        direct_1D_map = np.ones(len(TargetPoints[:, 0]), dtype=np.uint16)

        if len(intercept_points) == 0:
            pass
        else:
            id_rays_stopped_filtred = self.self_intercept(
                SourcePoints, intercept_points, id_rays_stopped, tol=0.01)
            # Computation of the shade by setting at 0 the locations where rays were intercepted

            direct_1D_map[id_rays_stopped_filtred] = 0

        if type(self.geometry) != list:
            # Reshape of direct map to get a ID,t map
            direct_ID_t_map = direct_1D_map.reshape(self.n_sourcepoints,
                                                    len(sun_P[:, 0]))
        else:
            direct_ID_t_map = direct_1D_map

        return direct_ID_t_map

    def spherical_to_cartesian(self, azimuth, zenith):
        """
        Converts spherical coordinates to Cartesian coordinates.

        azimuth : float : azimuth angle in degrees
        zenith : float : zenith angle in degrees

        Returns:
        x, y, z : float : Cartesian coordinates
        """
        azimuth = np.radians(azimuth)
        zenith = np.radians(zenith)
        x = np.sin(zenith) * np.cos(azimuth)
        y = np.sin(zenith) * np.sin(azimuth)
        z = np.cos(zenith)
        return x, y, z

    def cartesian_to_spherical(self, x, y, z):
        """
        Converts Cartesian coordinates to spherical coordinates.

        x, y, z : float : Cartesian coordinates

        Returns:
        azimuth : float : azimuth angle in degrees
        zenith : float : zenith angle in degrees
        """
        h = np.sqrt(x**2 + y**2)
        azimuth = np.degrees(np.arctan2(y, x))
        zenith = np.degrees(np.arctan2(h, z))
        return azimuth, zenith

    def generate_fibonacci_sphere_section(self, num_rays, initial_azimuth, initial_zenith, azimuth_range, zenith_range):
        """
        Generates rays equally spaced on a section of a sphere using Fibonacci lattice method.

        num_rays : int : number of rays to generate
        initial_azimuth : np.ndarray : array of initial azimuth angles in degrees
        initial_zenith : np.ndarray : array of initial zenith angles in degrees
        azimuth_range : int : range of azimuth angles around the initial azimuth in degrees
        zenith_range : int : range of zenith angles around the initial zenith in degrees

        Returns:
        rays_cartesian : np.ndarray : array of Cartesian coordinates of the generated rays
        """
        rays = []
        # Generate more points to ensure we have enough after filtering
        total_points = num_rays * 5
        phi = np.pi * (3. - np.sqrt(5.))  # golden angle in radians

        for az_init, zen_init in zip(initial_azimuth, initial_zenith):
            section_rays = []
            for i in range(total_points):
                y = 1 - (i / float(total_points - 1)) * \
                    2  # y goes from 1 to -1
                radius = np.sqrt(1 - y * y)  # radius at y

                theta = phi * i  # golden angle increment

                x, z = np.cos(theta) * radius, np.sin(theta) * radius

                # Convert back to spherical coordinates
                azimuth, zenith = self.cartesian_to_spherical(x, y, z)

                # Adjust the azimuth and zenith to be within the specified ranges
                azimuth = az_init + (azimuth - az_init) * \
                    (azimuth_range / 360.0)
                zenith = zen_init + (zenith - zen_init) * \
                    (zenith_range / 180.0)

                # Ensure the azimuth and zenith are within the desired range
                if abs(np.arctan2(np.sin(azimuth - az_init), np.cos(azimuth - az_init))) <= azimuth_range / 2 and abs(np.arctan2(np.sin(zenith - zen_init), np.cos(zenith - zen_init))) <= zenith_range / 2:
                    ray_cartesian = self.spherical_to_cartesian(
                        azimuth, zenith)
                    section_rays.append(ray_cartesian)

            # If there are more points than needed, randomly select num_rays from section_rays
            if len(section_rays) > num_rays:
                section_rays = np.array(section_rays)
                indices = np.random.choice(
                    len(section_rays), num_rays, replace=False)
                section_rays = section_rays[indices]

            rays.append(section_rays)

        return np.vstack(rays)


    def muliraytrace(self, geometry, SourcePoints, TargetPoints, first_point, retry):
        threshold = 100000
        nPoints = len(geometry.points)
        nRay = len(SourcePoints)
        nPointsXnRay = nPoints*nRay
        print("Large Case multiraytrace is called " +
              str(int(np.ceil(nPointsXnRay/threshold))) + " times")
        if nPointsXnRay > threshold:
            for i in range(int(np.ceil(nPointsXnRay/threshold))):
                if i == 0:
                    intercept_points, id_rays_stopped, __ = geometry.multi_ray_trace(SourcePoints[:threshold],
                                                                                     TargetPoints[:threshold],
                                                                                     first_point=first_point,
                                                                                     retry=retry)
                elif i == int(np.ceil(nPointsXnRay/threshold)):
                    temp0, temp, __ = geometry.multi_ray_trace(SourcePoints[threshold*i:],
                                                               TargetPoints[threshold*i:],
                                                               first_point=first_point,
                                                               retry=retry)
                    temp = temp + (i*threshold)
                    id_rays_stopped = np.hstack((id_rays_stopped, temp))
                    intercept_points = np.vstack((intercept_points, temp0))
                else:
                    temp0, temp, __ = geometry.multi_ray_trace(SourcePoints[threshold*i:threshold*(i+1)],
                                                               TargetPoints[threshold *
                                                                            i:threshold*(i+1)],
                                                               first_point=first_point,
                                                               retry=retry)
                    temp = temp + (i*threshold)
                    id_rays_stopped = np.hstack((id_rays_stopped, temp))
                    intercept_points = np.vstack([intercept_points, temp0])

        else:
            intercept_points, id_rays_stopped, __ = geometry.multi_ray_trace(SourcePoints,
                                                                             TargetPoints,
                                                                             first_point=True,
                                                                             retry=False)

        return intercept_points, id_rays_stopped, None

  
    
    def diffusers_map(self, diffuser, geometry):
        """
        Public method, compute the direct light at the point sources defined in the input mesh for
         the positions provide in the sun_P input.
         The method uses the mesh and the geometry set at the initialization of the instance


        Parameters:
            diffuser : Diffuser object with the calculated transmitted light directions
            geometry: geometry of the diffuser (pyVista object)

        Returns:
           direct_ID_t_map (np.array n x t):  Providing a matrix of boolean (0/1) for each source points (n) and each
                                           sun positions (t). If the point does not directly see the sun a value of 0 is given.
        """
        nsun_P = diffuser.x_sr.shape[0]
        nPoints = diffuser.x_sr.shape[1]
        print('nPoints = ' + str(nPoints))
        x_cart = diffuser.x_sr  # shape (T, NPoints)
        y_cart = diffuser.y_sr
        z_cart = diffuser.z_sr
        # Stack the coordinates along the third axis to form (T, NPoints, 3)
        coordinates_rot = np.stack((x_cart, y_cart, z_cart), axis=2)
        
        diffusers_direct = coordinates_rot.reshape(nsun_P*(nPoints), 3)
        
       # diffusers_direct = sun_P_to_diffusers_direction(sun_P,5)
        # Creation of the source points array (Nx3) with N = len(Source) * len(sun_positions)
        SourcePoints = np.repeat(np.column_stack((
            self.sourcepoints[:, 0],
            self.sourcepoints[:, 1],
            self.sourcepoints[:, 2]
        )),
            len(diffusers_direct[:, 0]),
            axis=0)
        # Creation of the target points array (Nx3) with N = len(Source) * len(sun_positions)
        TargetPoints = np.tile(diffusers_direct, [self.n_sourcepoints, 1])
        # Computation of the ray interception of the N rays
        # id_rays_stopped provided the index of the ray which has been intercepted
        intercept_points, id_rays_stopped, _ = self.muliraytrace(geometry, SourcePoints,
                                                                 TargetPoints,
                                                                 first_point=True,
                                                                 retry=False)
        
        # Creation of the initial direct map based on the shape of sun_Positions
        direct_1D_map = np.zeros(len(TargetPoints[:, 0]), dtype=np.uint16)

        if len(intercept_points) == 0:
            pass
        else:
            id_rays_stopped_filtred = self.self_intercept(
                SourcePoints, intercept_points, id_rays_stopped, tol=0.01)
            
            # Computation of the diffuser light by setting at 1 the locations where rays were intercepted by a diffusers
            direct_1D_map[id_rays_stopped_filtred] += 1
            
        if type(self.geometry) != list:
            # Reshape of direct map to get a ID,t map
            direct_ID_t_map = direct_1D_map.reshape(
                self.n_sourcepoints, nsun_P, nPoints).sum(axis=2)
            # len(diffusers_direct[:,0]))
        else:
            direct_ID_t_map = direct_1D_map
        self.diffusing_map = direct_ID_t_map
        print(direct_ID_t_map[2865, 5])
        print(direct_ID_t_map[534,4])
        print(direct_ID_t_map[1586, 7])
        print(direct_ID_t_map[263,2])
        print(direct_ID_t_map[25,1])
        return direct_ID_t_map, coordinates_rot

    def get_daily_irradiation_map(self, SP_sampled, light_data):
        """
        Public method, compute the daily diffuse direct and total irradiation for each location of the input mesh.
        The results are written as an attribute of the class instance

        Parameters:
            SP_sampled (df): dataframe with sun positions
            light_data (df): dataframe with meterological data

        Returns:
           None
        """

        self.daily_irr_spat = {}
        self.daily_dir_irr_spat = {}
        self.daily_diff_irr_spat = {}
        self.daily_diffusing_irr_spat = {}

        # initialisation des différents dataframes utilisés
        # df1 contient les données lié aux positions du soleil utilisé pour les cartes d'ombrage
        # df2 et df3 contiennent les données météos

        # df_1 = SP_sampled.tz_convert('Etc/GMT+0').reset_index()
        dfShade = SP_sampled.tz_localize(None).reset_index()
        dfShade['doy'] = dfShade['index'].dt.dayofyear
        dfShade['RefDate'] = pd.to_datetime(dfShade['index'].dt.date)
 #       dfShade['hour'] = dfShade['index'].dt.hour
        dfShade['second'] = pd.to_timedelta(
            dfShade['index'].dt.time.astype(str)).dt.total_seconds()
 #       dfShade['RefHour'] = dfShade['hour']
        dfShade['RefSecond'] = dfShade['second']

        for year in light_data:

            freq_deter = len(light_data[year]['GHI'])
            if (freq_deter == 8760 or freq_deter == 8784):
                n = 1
            elif (freq_deter == 35040 or freq_deter == 35136):
                n = 4
            elif (freq_deter == 52560 or freq_deter == 52704):
                n = 6

            # dfWeather = light_data[year].tz_localize('Etc/GMT+0').reset_index()
            dfWeather = light_data[year].tz_localize(None).reset_index()
            dfWeather['doy'] = dfWeather['index'].dt.dayofyear
     #       dfWeather['hour'] = dfWeather['index'].dt.hour
            dfWeather['second'] = pd.to_timedelta(
                dfWeather['index'].dt.time.astype(str)).dt.total_seconds()

            # Jointure entre les données météos et les données d'ombrage en vue de déterminée la date/index liée aux données d'ombrage
            # la plus proche pour chaque donnée météo
            dfWeatherMerged = pd.merge_asof(dfWeather, dfShade[['RefDate', 'doy']], on=[
                                            'doy'], direction='nearest', suffixes=('_x', '_y')).sort_values('second')
            irradianceMap_direct = {}
            irradianceMap_diffus = {}
            irradianceMap_diffusing = {}

            # Boucle sur les n jours de l'annee afin de calculer l'irradiation journaliere
            doy = dfWeatherMerged['index'].dt.dayofyear.unique()
            doy.sort()
            for day in doy:

                # Creation de sous dataframe comprenant les donnees du jour numero "doy"
                sublight_df = dfWeatherMerged.loc[dfWeatherMerged['index'].dt.dayofyear == day, :]
                df_subShade = dfShade.loc[sublight_df['RefDate'].unique()[
                    0] == dfShade['RefDate']]
                df_subShade_merged = df_subShade.join(sublight_df[['second', 'BHI', 'GHI', 'DHI']].set_index(
                    'second'), on='second', how='left', rsuffix='_', lsuffix="__")

                # df_subShade_merged = df_subShade.join(sublight_df[['hour','BHI','GHI','DHI']].set_index('hour'),on='hour',how='left',rsuffix='_',lsuffix="__")
                # Jointure sur l'instant de la journee la plus proche sur base des secondes écoulées depuis le debut de la journee
                df_subShade_merged = pd.merge_asof(df_subShade, sublight_df[['second', 'BHI', 'GHI', 'DHI', 'doy']].set_index(
                    'second'), on=['second'], direction='nearest', suffixes=('_x', '_y')).sort_values('second')

                # Calcul de l'irradiation directe et diffuse dans ce jour et injection de la donnee dans le dictionnaire lie
                irradianceMap_direct[day] = np.sum(self.dir_map[:, list(
                    df_subShade.index)] * df_subShade_merged['BHI'].to_numpy(), axis=1)*10**-6*60*60/n
                irradianceMap_diffusing[day] = np.sum(self.diffusing_map[:, list(
                    df_subShade.index)] * df_subShade_merged['BHI'].to_numpy(), axis=1)*10**-6*60*60/n

                if type(self.geometry) != list:
                    irradianceMap_diffus[day] = np.sum(
                        df_subShade_merged['DHI'].to_numpy())*self.diff_map*10**-6*60*60/n
                else:
                    print('day')
                    irradianceMap_diffus[day] = np.sum(df_subShade_merged['DHI'].to_numpy(
                    )*self.diff_map[:, list(df_subShade.index)], axis=1)*10**-6*60*60/n

            # Conversion des dictionnaires en matrice numpy et ajout dans l attribut ad-hoc
            self.daily_irr_spat[year] = pd.DataFrame.from_dict(irradianceMap_diffus).to_numpy(
            ) + pd.DataFrame.from_dict(irradianceMap_direct).to_numpy() + pd.DataFrame.from_dict(irradianceMap_diffusing).to_numpy()
            self.daily_dir_irr_spat[year] = pd.DataFrame.from_dict(
                irradianceMap_direct).to_numpy()
            self.daily_diff_irr_spat[year] = pd.DataFrame.from_dict(
                irradianceMap_diffus).to_numpy()
            self.daily_diffusing_irr_spat[year] = pd.DataFrame.from_dict(
                irradianceMap_diffusing).to_numpy()
            
class Diffuser:
    """
    General class for diffusers, allowing transfer functions not to be specified.
    Must be completed (by inheritance) by a specific diffuser class such as Lenticular_diffuser.
    
    azimut_diff : Diffuser azimuth
    elevation_diff : Diffuser elevation
    geometry : Diffuser geometry (pyVista)
    """
    
    def __init__(self, azimut_diff, elevation_diff, geometry):
        self.geometry = geometry
        self.azimut_diff = np.radians(azimut_diff)
        self.elevation_diff = np.radians(elevation_diff)      
        self.res = 0.25
    def generate_direction_diffuser_referential(self, vect_sun):
        '''
        Call the transfer function to compute the direction of the transfered light with a giver resolution.
        Input : 
            vect_sun : the sun vectors
            res : the angle resolution for the transmitted light direction in degrees
        '''
        res = np.radians(self.res)
        self.x_dr, self.y_dr, self.z_dr = self.transfer_function(vect_sun,self.res)
        
    def Rotation_coordinate(self, vector_to_rotate, unit_vector, angle):
        '''
        Function to rotate the directions of transmitted light 
        from the diffuser frame of reference to the global frame of reference.
        
        Input :
            Vector_to_rotate : matrix of 3xNxP
            unit_vector : vector of rotation (rotation axis)
            angle : angle of rotation in radians
        Output :
            rotated vector with the same shape as the entry
        '''
        x, y, z = unit_vector
        rot_mat = R.from_quat([np.sin(angle/2)*x, np.sin(angle/2)*y, np.sin(angle/2)*z, np.cos(angle/2)])
        vect_to_reshapeT = vector_to_rotate.T
        vtr = vect_to_reshapeT.reshape(vect_to_reshapeT.shape[0]*vect_to_reshapeT.shape[1], 3)
        vect_rot = rot_mat.apply(vtr)
        vect_rot = vect_rot.reshape(vect_to_reshapeT.shape)
        return vect_rot.T

    def get_direction_sky_referencial(self):
        '''
        Call the function to switch to the sky reference frame
        '''
        y_vector = np.array([0, 1, 0])
        z_vector = np.array([0, 0, 1])
        vect_0 = np.array([self.x_dr, self.y_dr, self.z_dr])
        vect_1 = self.Rotation_coordinate(vect_0, z_vector, self.azimut_diff)
        vect_2 = self.Rotation_coordinate(vect_1, y_vector, self.elevation_diff)
        self.x_sr, self.y_sr, self.z_sr = vect_2
    
    def get_light_direction(self, vect_sun):
        '''
        General function to compute the directions and transform them in the right frame.
        Input : 
            vect_sun : sun vectors
        '''
        vect_sun['zenith_rad'] = np.radians(vect_sun['zenith'])
        vect_sun['azimuth_rad'] = np.radians(vect_sun['azimuth'])
        vect_sun['x_sun'] = np.sin(vect_sun['zenith_rad']) * np.cos(vect_sun['azimuth_rad'])
        vect_sun['y_sun'] = np.sin(vect_sun['zenith_rad']) * np.sin(vect_sun['azimuth_rad'])
        vect_sun['z_sun'] = np.cos(vect_sun['zenith_rad'])
        self.generate_direction_diffuser_referential(np.array(vect_sun[['x_sun','y_sun','z_sun']]))
        self.get_direction_sky_referencial()
        
    
    def spherical_to_cartesian(self, azimuth, zenith):
        """
        Converts spherical coordinates to Cartesian coordinates.

        azimuth : float : azimuth angle in degrees
        zenith : float : zenith angle in degrees

        Returns:
        x, y, z : float : Cartesian coordinates
        """
        azimuth = np.radians(azimuth)
        zenith = np.radians(zenith)
        x = np.sin(zenith) * np.cos(azimuth)
        y = np.sin(zenith) * np.sin(azimuth)
        z = np.cos(zenith)
        return x, y, z

    def cartesian_to_spherical(self, x, y, z):
        """
        Converts Cartesian coordinates to spherical coordinates.

        x, y, z : float : Cartesian coordinates

        Returns:
        azimuth : float : azimuth angle in degrees
        zenith : float : zenith angle in degrees
        """
        h = np.sqrt(x**2 + y**2)
        azimuth = np.degrees(np.arctan2(y, x))
        zenith = np.degrees(np.arctan2(h, z))
        return azimuth, zenith
    
    def get_BTDF_plot(self, azimuth, zenith):
        '''
        Create the BTDF plot for the given azimuth and zenith data. 
        '''
        zenith_d = np.degrees(zenith)
        fig, ax = plt.subplots(subplot_kw=dict(projection='polar'))
        ax.scatter(azimuth, zenith)
        ax.set_ylim(0, 90)
    
class Lenticular_Diffuser(Diffuser):
    '''
    Specific class that inherits from the Diffuser class. Adds the transfer function specific to lenticular diffusers 
    
    Omega = Lens aperture angle in degrees
    '''
    def __init__(self, omega = 30, **kwargs):
        super().__init__(**kwargs)
        self.omega = np.deg2rad(omega)  # Angle d'ouverture
        self.len_vector = np.array([np.cos(self.elevation_diff) * np.cos(self.azimut_diff),
                                    np.cos(self.elevation_diff) * np.sin(self.azimut_diff),
                                    np.sin(self.elevation_diff)])
        
    def transfer_function(self, vect_sun, res):
        '''
        Specific transfer function for lenticular diffusers. 
        
        Gamma : Angle between the lens direction and the sun direction
        beta : Angle between the diffuser plan and the the plan created by the 
        sun vector and the lens vector.
        
        Input : 
            vect_sun : sun vectors 
            res : output angular resolution
            
        Return : 
            x, y, z : the direction of the transmitted light in the diffuser frame
        '''
        gamma = self.get_gamma_angle(vect_sun, res)
        beta = self.get_beta_angle(vect_sun, res)
        x = np.cos(gamma)
        y = np.cos(beta) * np.sin(gamma)
        z = np.sin(beta) * np.sin(gamma)
        return x, y, z
    
    def get_beta_angle(self, vect_sun,Angle_res):
        '''
        Compute the beta angle (i.e. angle between the diffuser plan and 
        the plan created by the sun vector and the lens vector.)
          
        Input : 
            vect_sun : sun vectors 
            Anle_res : output angular resolution
        '''
        normal = self.geometry.cell_normals[0]  # Normal des diffuseurs (constante)
        plan_sunl =np.cross(vect_sun, self.len_vector)
        beta = np.arccos(np.dot(plan_sunl, normal) /(np.linalg.norm(plan_sunl, axis=1)*np.linalg.norm(normal)))
        betat = np.arange(-self.omega, self.omega+Angle_res, Angle_res)
        beta = beta[:, np.newaxis]+betat
        return beta
    
    def get_gamma_angle(self, vect_sun, Angle_res):
        '''
        Compute the gamma angle (i.e. the Angle between the lens direction 
        and the sun direction)
        
        Input : 
            vect_sun : sun vectors 
            Anle_res : output angular resolution
        '''
        gamma = np.arccos(np.abs(np.dot(vect_sun, self.len_vector))/(np.linalg.norm(vect_sun, axis=1)*np.linalg.norm(self.len_vector)))
        ind=np.where((vect_sun[:, 0]<0))
        gamma[ind] = -gamma[ind] + np.pi
        gamma = gamma[:, np.newaxis]
        gamma = np.tile(gamma, (1, int((2*self.omega+Angle_res)//Angle_res + 1)))  # shape (T, NPoints)
        return gamma
        
def show_light_map(light_matrix, msh_grid, PV_central, lim_min, lim_max, lgd_title):

    grid = pyV.StructuredGrid(msh_grid.X, msh_grid.Y, np.ones(
        (len(msh_grid.X[:, 0]), len(msh_grid.X[0, :])))*0.05)

    test1 = light_matrix.ravel()

    labels = dict(zlabel='Z (ZENITH)', xlabel='X (EAST)', ylabel='Y (NORTH)')

    plotter = pyV.Plotter()

    plotter.add_mesh(PV_central, color='black')
    ground = np.array([[-100, 100, 0],
                       [100, 100, 0],
                       [-100, -100, 0],
                       [100, -100, 0]])

    ground_m = np.hstack([[3, 0, 1, 2],
                          [3, 1, 2, 3],])

    grnd = pyV.PolyData(ground, ground_m)

    plotter.add_mesh(grnd, color='green')
    # plotter.show_axes()
    plotter.add_axes(**labels)

    plotter.add_mesh(
        grid,
        scalars=test1,
        lighting=False,
        show_edges=False,
        scalar_bar_args={"title": lgd_title},
        clim=[lim_min, lim_max])

    plotter.camera.position = (30, 60, 40)
    plotter.camera.focal_point = (0, 10, 0)

    plotter.show()


def show_light_map2(source_points, light_at_source_points,
                    PV_3D_config,
                    lgd_title,
                    timestamp=None, solar_vector=None):

    labels = dict(zlabel='Z (ZENITH)', xlabel='X (EAST)', ylabel='Y (NORTH)')

    plotter = pyV.Plotter()

    # PV modules
    plotter.add_mesh(PV_3D_config.get_polydata_by_property({'Type': ['PV']}),
                     color='black')

    # Diffusers
    plotter.add_mesh(PV_3D_config.get_polydata_by_property({'Type': ['diffuser']}),
                     color=[0.5, 0.5, 0.5], opacity=0.5)

    ground = np.array([[-100, 100, 0],
                       [100, 100, 0],
                       [-100, -100, 0],
                       [100, -100, 0]])

    ground_m = np.hstack([[3, 0, 1, 2],
                          [3, 1, 2, 3],])

    grnd = pyV.PolyData(ground, ground_m)

    plotter.add_mesh(grnd, color='green', opacity=0.3)

    plotter.add_axes(**labels)

    plotter.add_mesh(source_points,
                     scalars=light_at_source_points,
                     point_size=10,
                     lighting=False,
                     show_edges=False,
                     scalar_bar_args={"title": lgd_title},
                     clim=[light_at_source_points.min(),
                           light_at_source_points.max()])

    if solar_vector is not None:
        origin = (0, 0, 0)
        sun_ray = pyV.Line(origin, solar_vector * 100)
        plotter.add_mesh(sun_ray)

    if timestamp is not None:
        plotter.add_text(str(timestamp))

    plotter.show()
