#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
# Author : Nicolas De Cock (nicolas.decock1@gmail.com)
# This file is part of the PASE software, and is distributed under the MIT license.

"""
IrradianceMapModel - adapter that returns, at each tick, a precomputed
spatial irradiance map (ndarray per grid cell) produced by Ray_casting_scene.

Principle
---------
Geometric ray tracing (PV panel shading over the field) is expensive, but the
geometry is fixed: panel relative positions do not change during a simulation.
Solar angles repeat every year (same day-of-year -> same shading mask).

The computation is therefore split into two phases:

Phase 1 - precomputation (once, before running the pipeline)
    Ray_casting_scene.get_daily_irradiation_map(...)
    -> yearly array  daily_irr_spat[year]  shape (n_days, n_cells)
    -> daily resolution (MJ/m^2/day per cell)

    For hourly resolution, use intermediate masks:
    dir_mask (n_cells x n_sun_positions) x BHI[h] +
    diffuse_mask (n_cells x n_sky_patches) x DHI[h]
    -> hourly array  hourly_irr_map  shape (8760, n_cells)

Phase 2 - lookup (at each pipeline tick)
    IrradianceMapModel.run() reads time.t, computes (day_of_year, hour),
    and returns the precomputed slice as an ndarray.

This model outputs climate.irradiance_grid (kind='grid', grid_key='crop'),
which makes it compatible with any spatial crop model that declares the same
variable as input.

Lookup table builders
---------------------
Two helpers are provided:

build_daily_lookup(daily_irr_spat, year, t0)
    Builds a dict {day_of_year (0-based): ndarray(n_cells,)}
    from daily_irr_spat[str(year)] produced by
    Ray_casting_scene.get_daily_irradiation_map().

build_hourly_lookup(hourly_irr_map)
    Builds a dict {(day_of_year, hour): ndarray(n_cells,)}
    from a precomputed hourly irradiance array.

Minimal usage
-------------
    from pase.ENVIRONMENT.light import Ray_casting_scene, Light
    from pase.processes.irradiance_adapter import IrradianceMapModel, build_daily_lookup
    from pase.processes.weather_adapter import build_model_provider
    from pase.orchestration.runner import run_pipeline

    # Precompute once
    light = Light(weather_data.nyears_data)
    scene = Ray_casting_scene(mesh, geometry, discrete_sky)
    scene.get_daily_irradiation_map(sun_positions, light.data)

    t0 = datetime(2026, 3, 1, tzinfo=timezone.utc)
    lookup = build_daily_lookup(scene.daily_irr_spat, year=2021, t0=t0)

    # Spatial irradiance model (lookup only, no geometric computation)
    irr_model = IrradianceMapModel(lookup, t0, resolution='daily')

    # Pipeline
    provider = build_model_provider(proc_params, weather_data, t0)
    provider['climate.irradiance'] = irr_model

    result = run_pipeline(yaml_path, grids=grids, model_provider=provider)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from math import cos, radians, sin
from typing import Dict, Tuple

import numpy as np

from pase.processes.model import BaseProcessModel
from pase.processes.spec import IOField


class IrradianceMapModel(BaseProcessModel):
    """Return a precomputed spatial irradiance map at each tick.

    The model performs no geometric computation at runtime: it only indexes
    the lookup table by (day_of_year) or (day, hour), depending on the chosen
    resolution.

    Parameters
    ----------
    lookup : dict
        - 'daily' resolution  : {day_of_year (int, 0-based) : ndarray(n_cells,)}
          Daily irradiance in MJ/m^2/day per grid cell.
        - 'hourly' resolution : {(day_of_year, hour) : ndarray(n_cells,)}
          Hourly irradiance in W/m^2 per grid cell.
    t0 : datetime
        Simulation start datetime (must match the YAML scenario).
    resolution : str
        'daily' or 'hourly'. Determines model execution frequency and lookup
        table format.
    grid_key : str
        Grid key in meta.grids. Default is 'crop'.
    fallback : float
        Value returned when a timestamp is missing from the lookup table.
        Default is 0.0.
    """

    process_id = 'climate.irradiance'

    def __init__(self, lookup: dict, t0, resolution: str = 'daily',
                 grid_key: str = 'crop', fallback: float = 0.0):
        if resolution not in ('daily', 'hourly'):
            raise ValueError(f"resolution must be 'daily' or 'hourly', got '{resolution}'")
        self._lookup     = lookup
        self._t0         = t0
        self._resolution = resolution
        self._grid_key   = grid_key
        self._fallback   = fallback
        self.frequency   = resolution   # set before build_spec() is called

    def inputs(self):
        return [IOField('time.t', 's', source='time')]

    def outputs(self):
        return [
            IOField('climate.irradiance_grid', 'W/m^2' if self._resolution == 'hourly' else 'MJ/m^2',
                    kind='grid', grid_key=self._grid_key),
        ]

    def run(self, inputs):
        t          = inputs['time.t'] or 0
        current_dt = self._t0 + timedelta(seconds=t)
        doy        = current_dt.timetuple().tm_yday - 1   # 0-based

        if self._resolution == 'daily':
            key = doy
        else:
            key = (doy, current_dt.hour)

        arr = self._lookup.get(key)
        if arr is None:
            # Key not found - use fallback scalar broadcast to expected shape
            n = next(iter(self._lookup.values())).shape[0] if self._lookup else 1
            arr = np.full(n, self._fallback)

        return {'climate.irradiance_grid': arr}


# ---------------------------------------------------------------------------
# Lookup table builders
# ---------------------------------------------------------------------------

def build_daily_lookup(daily_irr_spat: dict, year: int, t0) -> dict:
    """Build a daily lookup table from daily_irr_spat.

    Parameters
    ----------
    daily_irr_spat : dict
        ``Ray_casting_scene.daily_irr_spat`` attribute - dict {year_str: array}.
        The array shape can be (n_days, n_cells) or (n_cells, n_days)
        depending on Ray_casting_scene version; this function detects shape.
    year : int
        Data year to use (key in daily_irr_spat).
    t0 : datetime
        Simulation start time (currently kept for interface consistency).

    Returns
    -------
    dict {day_of_year (int, 0-based): ndarray(n_cells,)}
    """
    arr = np.asarray(daily_irr_spat[str(year)])

    # Ray_casting_scene produces shape (n_cells, n_days).
    # Detect by checking if the last axis is 365 or 366 (days in a year);
    # transpose to (n_days, n_cells) for indexed lookup.
    if arr.ndim == 2 and arr.shape[1] in (365, 366):
        arr = arr.T   # now (n_days, n_cells)

    n_days = arr.shape[0]
    return {d: arr[d] for d in range(n_days)}


def build_hourly_lookup(hourly_irr_map: np.ndarray) -> dict:
    """Build an hourly lookup table from an array (8760, n_cells).

    Parameters
    ----------
    hourly_irr_map : ndarray, shape (n_hours_per_year, n_cells)
        Irradiance (W/m^2) per cell and per hour of the year.
        Produced by combining Ray_casting_scene masks with hourly Light data
        (see module docstring).

    Returns
    -------
    dict {(day_of_year, hour): ndarray(n_cells,)} - day_of_year is 0-based.
    """
    n_hours, n_cells = hourly_irr_map.shape
    lookup = {}
    for h in range(n_hours):
        doy  = h // 24
        hour = h % 24
        lookup[(doy, hour)] = hourly_irr_map[h]
    return lookup


# ---------------------------------------------------------------------------
# Panel-geometry constructor: ray-trace a PV array into an IrradianceMapModel
# ---------------------------------------------------------------------------
#
# The agrivoltaic coupling (panel geometry -> ray tracing -> per-cell shading map
# -> IrradianceMapModel) used to live inline in an example script: comparing two
# layouts meant editing geometric Python and re-running by hand. PanelArray +
# build_panel_irradiance_model package it so a layout is described by *named
# parameters* and the ray-tracing precomputation is a single call.
#
#     panels = PanelArray(width=6.0, height=2.0, tilt_deg=30.0, azimuth_deg=180.0,
#                         n_rows=3, row_pitch_m=4.0, base_center=(0.0, 0.0, 3.0))
#     irr_model = build_panel_irradiance_model(
#         ground_mesh=grids['crop'], weather_data=wd, panels=panels,
#         lat=-35.7, lon=-72.7, t0=t0, year=2021)
#     provider = {'climate.irradiance': irr_model, 'crop.growth': SpatialCropGrowthModel()}
#
# Comparing layouts is then a parameter sweep over PanelArray. The ground mesh and
# the weather data are still injected by the caller (runtime objects, not YAML
# values); what is removed is the hand-written geometry and ray-tracing glue.


@dataclass
class PanelArray:
    """Geometry of a regular PV panel array, as named parameters.

    width       : panel width in metres (row-length direction).
    height      : panel slope length in metres.
    tilt_deg    : tilt from horizontal in degrees (0 = flat, 90 = vertical).
    azimuth_deg : facing azimuth in degrees, clockwise from North
                  (0 = N, 90 = E, 180 = S, 270 = W). 180 = south-facing.
    n_rows      : number of identical rows (>= 1).
    row_pitch_m : centre-to-centre spacing between rows in metres (ignored when
                  n_rows == 1). Rows are spaced along the North-South (Y) axis and
                  centred on base_center.
    base_center : (x, y, z) centre of the array in metres; z is the mounting
                  height of the panel centres.
    density     : meshing density (points/m) of the panel obstacle surface.
    name        : base name for the generated obstacle meshes.
    """

    width:       float
    height:      float
    tilt_deg:    float
    azimuth_deg: float = 180.0
    n_rows:      int = 1
    row_pitch_m: float = 0.0
    base_center: Tuple[float, float, float] = (0.0, 0.0, 3.0)
    density:     float = 0.5
    name:        str = 'pv_panel'

    def normal(self):
        """Outward normal of the tilted panel plane (unit vector).

        The horizontal component points toward the azimuth direction with
        magnitude sin(tilt), the vertical component is cos(tilt). azimuth_deg=180,
        tilt_deg=t gives (0, -sin t, cos t), a south-facing panel.
        """
        tl = radians(self.tilt_deg)
        az = radians(self.azimuth_deg)
        return (sin(tl) * sin(az), sin(tl) * cos(az), cos(tl))

    def to_polydata(self):
        """Build the array obstacle as a single merged pyvista PolyData.

        Used only as the ray-tracing obstacle (panel cells are not measurement
        points). Raises ValueError for invalid counts.
        """
        import pyvista as pv
        from pase.ENVIRONMENT.mesh import Mesh

        if self.n_rows < 1:
            raise ValueError(f"n_rows must be >= 1, got {self.n_rows}")
        if self.n_rows > 1 and self.row_pitch_m <= 0:
            raise ValueError("row_pitch_m must be > 0 when n_rows > 1")

        normal = self.normal()
        cx, cy, cz = self.base_center
        # Centre the row block on base_center along the Y (North-South) axis.
        first_offset = (self.n_rows - 1) / 2.0 * self.row_pitch_m

        m = Mesh()
        for k in range(self.n_rows):
            y = cy - first_offset + k * self.row_pitch_m
            m.add_rectangular_surface(
                width   = self.width,
                height  = self.height,
                density = self.density,
                name    = f'{self.name}_{k}',
                center  = (cx, y, cz),
                normal  = normal,
            )
        blocks = [m.meshes[i] for i in range(len(m.meshes))]
        if len(blocks) == 1:
            return blocks[0]
        return pv.MultiBlock(blocks).combine().extract_surface()


def build_panel_irradiance_model(
    ground_mesh,
    weather_data,
    *,
    panels: PanelArray,
    lat: float,
    lon: float,
    t0,
    year: int,
    precision_lvl: int = 1,
    resolution: str = 'daily',
    grid_key: str = 'crop',
    sky_type_source: str = 'uniform',
    loc_name: str = 'site',
    tz: str = 'UTC',
    fallback: float = 0.0,
    verbose: bool = False,
):
    """Ray-trace a PV array over a ground mesh and return an IrradianceMapModel.

    Runs the geometric precomputation once (the array geometry is fixed for the
    simulation) and wraps the resulting per-cell daily irradiance map in an
    IrradianceMapModel that the pipeline consumes as climate.irradiance_grid.

    ground_mesh    : Mesh whose source points (cell centres) are the measurement
                     points; same object injected as grids['crop'].
    weather_data   : populated Weather_data instance (nyears_data must hold `year`).
    panels         : PanelArray describing the obstacle geometry.
    lat, lon       : site latitude/longitude in degrees.
    t0             : simulation start datetime (must match the scenario YAML).
    year           : data year (key into weather_data.nyears_data).
    precision_lvl  : Sun_positions_sampled precision (1 = 12 sampled days; raise
                     to 2/3 for production accuracy).
    resolution     : 'daily' (only supported resolution for now).
    grid_key       : meta.grids key the irradiance grid is aligned on.
    sky_type_source: sky model passed to Light.
    loc_name, tz   : labels forwarded to the solar-position helpers.
    fallback       : value used by IrradianceMapModel for a missing timestamp.
    verbose        : print progress of the (slow) precomputation.

    Returns an IrradianceMapModel ready to drop into a model_provider under
    process_id 'climate.irradiance'. Raises NotImplementedError for a non-daily
    resolution.
    """
    if resolution != 'daily':
        raise NotImplementedError(
            "build_panel_irradiance_model currently supports resolution='daily' "
            "only; combine the ray-tracing masks with hourly Light data and "
            "build_hourly_lookup for an hourly map."
        )

    # Imported lazily: heavy modules (pyvista scene, sky model) only needed here.
    from pase.ENVIRONMENT.light import (Light, Ray_casting_scene,
                                        Sun_positions, Sun_positions_sampled)
    from pase.ENVIRONMENT.sky_model import ReinhartSky

    def _log(msg):
        if verbose:
            print(msg)

    panel_pd   = panels.to_polydata()
    freq_deter = len(weather_data.nyears_data[str(year)])

    _log("  Computing solar positions ...")
    sun_samp = Sun_positions_sampled(
        lat, lon,
        precision_lvl = precision_lvl,
        loc_name      = loc_name,
        freq_deter    = freq_deter,
        TZ            = tz,
    )
    sun_full = Sun_positions(lat, lon, freq_deter, TZ=tz)

    discrete_sky = ReinhartSky(MF=1).reinhart_patches

    _log("  Building Ray_casting_scene (diffuse mask) ...")
    scene = Ray_casting_scene(
        mesh         = ground_mesh,
        geometry     = panel_pd,
        discrete_sky = discrete_sky,
    )

    _log("  Computing direct light masks ...")
    scene.get_light_maps(sun_samp.solar_vector, visualization=False)

    _log("  Decomposing GHI -> BHI / DHI ...")
    light = Light(weather_data.nyears_data, sun_full, sky_type_source=sky_type_source)

    _log("  Integrating daily irradiance maps ...")
    scene.get_daily_irradiation_map(sun_samp.SP, light.data)

    lookup = build_daily_lookup(scene.daily_irr_spat, year=year, t0=t0)

    return IrradianceMapModel(
        lookup     = lookup,
        t0         = t0,
        resolution = 'daily',
        grid_key   = grid_key,
        fallback   = fallback,
    )
