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

from datetime import timedelta
from typing import Dict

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
