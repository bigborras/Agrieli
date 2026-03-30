#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
# Author : Nicolas De Cock (nicolas.decock1@gmail.com)
# This file is part of the PASE software, and is distributed under the MIT license.

"""
WeatherDataModel — adapter connecting Weather_data (PVGIS or CSV) to the
modular PASE pipeline.

Drop-in replacement for ClimateForcingModel (process_id = 'climate.forcing').
Reads hourly data from a Weather_data instance and indexes it by the current
simulation timestamp provided via source='time'.

Minimal usage
-------------
    from datetime import datetime, timezone
    from pase.DATA_MANAGEMENT.weather_data_provider import Weather_data
    from pase.processes.weather_adapter import WeatherDataModel, build_model_provider
    from pase.orchestration.runner import run_pipeline

    # 1. Build a Weather_data instance (WD_option=2 reads a local CSV file)
    wd = Weather_data(
        latitude=50.57, longitude=4.70,
        sim_starting_year=2016, sim_ending_year=2016,
        WD_option=2, raw_weather=None,
        file='Weather_Gembloux_2016',
    )

    # 2. Build the model provider: standard toy models + real weather
    t0 = datetime(2026, 3, 1, tzinfo=timezone.utc)
    proc_params = {...}   # same dict as in the YAML
    provider = build_model_provider(proc_params, weather_data=wd, t0=t0)

    # 3. Run — same YAML, real climate data
    result = run_pipeline(yaml_path, grids=grids, model_provider=provider)

Year mapping
------------
If the simulation year is not available in the dataset (e.g. simulation is
2026 but PVGIS data covers 2016 only), the model maps by day-of-year to
the nearest available data year.  This allows a typical-year dataset to
drive multi-year simulations.

Precipitation
-------------
PVGIS hourly data does not include precipitation.  Daily totals are read
from ``weather_data.nyears_daily_data`` (column ``Rain``, produced by
Weather_data when a daily Agri4Cast file is supplied).  The daily total is
broadcast uniformly across the 24 hourly ticks of each day.
If no daily precipitation data is available, precipitation defaults to 0.
"""

from __future__ import annotations

import pandas as pd

from pase.processes.model import BaseProcessModel
from pase.processes.spec import IOField


class WeatherDataModel(BaseProcessModel):
    """Serve real hourly weather data from a ``Weather_data`` instance.

    At each hourly tick the model looks up the current simulation datetime
    in the hourly DataFrame (``weather_data.nyears_data``) and returns:

    ``climate.temperature_c``
        Ambient temperature at 2 m height (°C) — column ``T2m``.
    ``climate.radiation_w_m2``
        Global horizontal irradiance (W/m²) — column ``G(h)``.
    ``climate.precip_mm``
        Hourly precipitation (mm), derived from the daily total
        (``nyears_daily_data['Rain']``) divided by 24.
        Defaults to 0 when daily precipitation data is unavailable.

    Parameters
    ----------
    weather_data : Weather_data
        Populated ``Weather_data`` instance.  ``nyears_data`` must be
        non-empty (hourly DataFrames with columns ``T2m`` and ``G(h)``).
    t0 : datetime
        Simulation start datetime (timezone-aware recommended).
        Used with ``time.t`` (seconds from t0) to reconstruct the current
        simulation datetime at each tick.
    """

    process_id = 'climate.forcing'
    frequency  = 'hourly'

    def __init__(self, weather_data, t0):
        self._wd = weather_data
        self._t0 = t0
        # Sorted list of available data years (int) for year mapping
        self._data_years = sorted(int(y) for y in weather_data.nyears_data)

    # ------------------------------------------------------------------
    # ProcessSpec contract
    # ------------------------------------------------------------------

    def inputs(self):
        return [IOField('time.t', 's', source='time')]

    def outputs(self):
        return [
            IOField('climate.temperature_c',  'degC'),
            IOField('climate.radiation_w_m2', 'W/m^2'),
            IOField('climate.precip_mm',      'mm'),
        ]

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run(self, inputs):
        from datetime import timedelta

        t = inputs['time.t'] or 0
        current_dt = self._t0 + timedelta(seconds=t)

        # Map simulation datetime to an available data datetime
        data_dt = self._map_to_data_year(current_dt)

        row       = self._get_hourly_row(data_dt)
        precip_mm = self._get_hourly_precip(data_dt)

        return {
            'climate.temperature_c':  float(row['T2m']),
            'climate.radiation_w_m2': float(row['G(h)']),
            'climate.precip_mm':      precip_mm,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _map_to_data_year(self, dt):
        """Map dt to the nearest available data year, stripping timezone."""
        nearest = min(self._data_years, key=lambda y: abs(y - dt.year))
        try:
            return dt.replace(year=nearest, tzinfo=None)
        except ValueError:
            # Feb 29 in a leap simulation year mapped to a non-leap data year
            return dt.replace(year=nearest, day=28, tzinfo=None)

    def _get_hourly_row(self, data_dt):
        """Return the DataFrame row whose timestamp is the last one <= data_dt."""
        df  = self._wd.nyears_data[str(data_dt.year)]
        idx = df.index.asof(data_dt)
        if pd.isnull(idx):
            return df.iloc[0]   # data_dt before first entry — use first row
        return df.loc[idx]

    def _get_hourly_precip(self, data_dt):
        """Return mm/h from daily precipitation data (daily total / 24).

        Returns 0.0 when no precipitation data is available.
        """
        daily_data = getattr(self._wd, 'nyears_daily_data', {})
        daily_df   = daily_data.get(str(data_dt.year))
        if daily_df is None or 'Rain' not in daily_df.columns:
            return 0.0
        day_start = data_dt.replace(hour=0, minute=0, second=0, microsecond=0)
        idx = daily_df.index.asof(day_start)
        if pd.isnull(idx):
            return 0.0
        try:
            return float(daily_df.loc[idx, 'Rain']) / 24.0
        except (KeyError, TypeError):
            return 0.0


# ---------------------------------------------------------------------------
# Convenience builder
# ---------------------------------------------------------------------------

def build_model_provider(proc_params, weather_data, t0):
    """Return a model_provider dict with WeatherDataModel replacing ClimateForcingModel.

    Builds the standard toy models from ``proc_params`` (same dict as in the
    YAML ``process_parameters`` section), then replaces ``climate.forcing``
    with a ``WeatherDataModel`` backed by ``weather_data``.

    Parameters
    ----------
    proc_params  : dict   — process_parameters section from the YAML (or {}).
    weather_data : Weather_data — populated Weather_data instance.
    t0           : datetime     — simulation start datetime.

    Returns
    -------
    dict {process_id: BaseProcessModel}
    """
    from pase.processes.toy import build_toy_models

    provider = {m.process_id: m for m in build_toy_models(proc_params)}
    provider['climate.forcing'] = WeatherDataModel(weather_data, t0)
    return provider
