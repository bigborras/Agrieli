#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
#Authors : Roxane Bruhwyler (roxane.bruhwyler@uliege.be or roxane.bruhwyler@hotmail.com)
#This file is part of the PASE software, and is distributed under the MIT license.

import numpy as np
import pyvista as pyV

def open_pyvista_3D_visualization(interest_points, spatialized_variable, scene,
                                  lgd_title):
    """

    Function to open a 3D visualization window of the scene with a specific spatialized variable plotted.

    Parameters
    ----------
    interest_points : Array of float (n, 3) with n the number of interest points
        The (n, 3) array listing the coordinates of the interest points where results of spatialized models are calculted.
    spatialized_variable : Array of float (n,) with n the number of interest points
        The (n,) array listing the spatialized results at each interest point.
    scene : pyvista.core.pointset.PolyData (or pyvista MultiBlock)
        A PolyData (or list of PolyData object) containing geometrical information about the 3D objects of the scene.
    lgd_title : string
        Legend title describing the spatialized variable visualized

    Returns
    -------
    None, just open a pyvista visualization window. You have to close the window to keep the code running.

    """

    labels = dict(zlabel='Z (ZENITH)', xlabel='X (EAST)', ylabel='Y (NORTH)')

    plotter = pyV.Plotter()

    plotter.add_mesh(scene, color='black')
    ground = np.array([[-200, 200, 0],
                       [200, 200, 0],
                       [-200, -200, 0],
                       [200, -200, 0]])

    ground_m = np.hstack([[3, 0, 1, 2],
                          [3, 1, 2, 3], ])

    grnd = pyV.PolyData(ground, ground_m)

    plotter.add_mesh(grnd, color='green')

    plotter.add_axes(**labels)

    plotter.add_mesh(interest_points,
                     scalars=spatialized_variable,
                     point_size=10,
                     lighting=False,
                     show_edges=False,
                     scalar_bar_args={"title": lgd_title},
                     clim=[spatialized_variable.min(),
                           spatialized_variable.max()])

    plotter.show()


def plot_polydata(polydata_to_plot):
    """

    Function to open a 3D visualization window of the scene with a specific spatialized variable plotted.

    Parameters
    ----------
    polydata_to_plot : pyvista.core.pointset.PolyData (or pyvista MultiBlock)
        A PolyData (or list of PolyData object) containing geometrical information about the 3D objects of the scene.

    Returns
    -------
    None, just open a pyvista visualization window. You have to close the window to keep the code running.

    """

    labels = dict(zlabel='Z (ZENITH)', xlabel='X (EAST)', ylabel='Y (NORTH)')

    plotter = pyV.Plotter()

    plotter.add_mesh(polydata_to_plot, color='black')

    ground = np.array([[-200, 200, 0],
                       [200, 200, 0],
                       [-200, -200, 0],
                       [200, -200, 0]])

    ground_m = np.hstack([[3, 0, 1, 2],
                          [3, 1, 2, 3], ])

    grnd = pyV.PolyData(ground, ground_m)

    plotter.add_mesh(grnd, color='green', opacity=0.5)

    plotter.add_axes(**labels)

    plotter.set_position([7, -25, 4])
    plotter.set_focus([0, 0, 0])
    plotter.camera.roll = -60

    plotter.show()

    return plotter