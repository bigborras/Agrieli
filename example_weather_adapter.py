#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Example: WeatherDataModel + IrradianceMapModel with a real Ray_casting_scene.

Run from the project root:
    python example_weather_adapter.py

Three simulations are run and compared:
  1. Toy model  - constant forcing (ClimateForcingModel, scalar radiation).
  2. Real weather - variable hourly climate (WeatherDataModel), scalar radiation.
  3. Spatial      - variable hourly climate + precomputed ray-tracing irradiance
                    map per grid cell (IrradianceMapModel + SpatialCropGrowthModel).

Simulation timeline (90 days, 1 Mar – 30 May 2026):
  J0  : simulation start, crop 1 begins (RUE = 1.5).
  J30 : animals arrive (10 heads start grazing).
  J45 : crop rotation → crop 2 starts (RUE = 1.2), biomass resets.
  J60 : animals leave.
  J90 : end of simulation.

Scene geometry (shared across all three runs)
----------------------------------------------
  Ground : flat rectangle 20 m x 10 m, 1 m resolution -> 200 cells.
           Used as measurement mesh for the ray-tracing scene.
  Panel  : one south-facing row, 6 m x 2 m, tilted 30 deg, centre at Z=3 m.
           Used as obstacle geometry in Ray_casting_scene (not a source point).

Ray-tracing precomputation
--------------------------
  Solar positions are sampled at precision_lvl=1 (one representative day per
  month, 12 days total) to keep the example fast.  In production use
  precision_lvl=2 or 3 for better accuracy.
  Weather data: Chanco_Chile_WD.csv (2021, 15-min), mapped to 2026 by
  WeatherDataModel._map_to_data_year().
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np

from pase.DATA_MANAGEMENT.weather_data_provider import Weather_data
from pase.DATA_MANAGEMENT.visualization_in_3D import open_pyvista_3D_visualization
from pase.ENVIRONMENT.mesh import Mesh
from pase.orchestration.runner import run_pipeline, load_pipeline_config
from pase.processes.irradiance_adapter import IrradianceMapModel, build_daily_lookup
from pase.processes.model import BaseProcessModel
from pase.processes.spec import IOField
from pase.processes.weather_adapter import build_model_provider, WeatherDataModel


DEMO_YAML         = 'INPUTS/SCENARIOS/modular_demo.yaml'
SPATIAL_YAML      = 'INPUTS/SCENARIOS/modular_demo_spatial.yaml'
WEATHER_CSV       = 'Chanco_Chile_WD'
LAT, LON          = -35.7, -72.7
YEAR              = 2021
T0                = datetime(2026, 3, 1, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Scene construction
# ---------------------------------------------------------------------------

def make_scene(verbose=True):
    """Build the agrivoltaic scene.

    Returns
    -------
    grids : dict {'crop': Mesh, 'soil': Mesh}
        Ground mesh used as SharedState grid reference and as ray-tracing
        measurement mesh (source points = ground cell centres).
    panel_pd : pyvista.PolyData
        Panel surface used as the ray-tracing obstacle geometry.
        Not part of the ground Mesh so panel cells are not measurement points.
    """
    # Ground mesh - source points for irradiance measurement
    ground = Mesh()
    ground.add_oriented_plane_ground_mesh(
        X_min=-10.0, X_max=10.0,
        Y_min=-5.0,  Y_max=5.0,
        X_increment=1.0, Y_increment=1.0,
        azimuth_deg=0,
        flag='ground',
        zcoord=0.0,
    )

    # Panel surface - obstacle only, built in a throw-away Mesh to get a PolyData
    tilt_deg  = 30.0
    panel_aux = Mesh()
    pid       = panel_aux.add_rectangular_surface(
        width=6.0,
        height=2.0,
        density=0.5,
        name='panel_row_south',
        center=(0.0, 0.0, 3.0),
        normal=(0.0,
                -math.sin(math.radians(tilt_deg)),
                 math.cos(math.radians(tilt_deg))),
    )
    panel_pd = panel_aux.meshes[pid]   # pyvista.PolyData

    if verbose:
        pts = ground.get_sourcepoints()
        print(f"  Ground : {pts.shape[0]} source points "
              f"({ground.meshes[0].n_cells} cells, 1 m resolution)")
        print(f"  Panel  : {panel_aux.meshes[pid].n_cells} cells "
              f"(obstacle only, not a measurement surface)")

    grids = {'crop': ground, 'soil': ground}
    return grids, ground, panel_pd


# ---------------------------------------------------------------------------
# Weather data
# ---------------------------------------------------------------------------

def load_weather():
    """Load Chanco 15-min CSV weather data (year 2021)."""
    print("  Loading weather data ...")
    wd = Weather_data(
        latitude          = LAT,
        longitude         = LON,
        sim_starting_year = YEAR,
        sim_ending_year   = YEAR,
        WD_option         = 2,
        raw_weather       = None,
        file              = WEATHER_CSV,
        daily_file        = None,
    )
    print(f"  Loaded {len(wd.nyears_data[str(YEAR)])} rows "
          f"({wd.nyears_data[str(YEAR)].shape[1] - 1} weather variables)")
    return wd


# ---------------------------------------------------------------------------
# Ray-tracing precomputation
# ---------------------------------------------------------------------------

def precompute_irradiance(ground_mesh, panel_pd, weather_data):
    """Run Ray_casting_scene once and return a daily irradiance lookup table.

    Parameters
    ----------
    ground_mesh : Mesh
        Measurement mesh whose cell centres are the source points.
    panel_pd    : pyvista.PolyData
        Panel surface acting as the ray-tracing obstacle.
    weather_data : Weather_data
        Populated Weather_data instance (nyears_data must be non-empty).

    Returns
    -------
    lookup : dict {day_of_year (0-based): ndarray(n_cells,)}
        Daily irradiance in MJ/m^2/day per ground cell.
    """
    from pase.ENVIRONMENT.light import (Light, Ray_casting_scene,
                                        Sun_positions, Sun_positions_sampled)
    from pase.ENVIRONMENT.sky_model import ReinhartSky

    freq_deter = len(weather_data.nyears_data[str(YEAR)])  # 35040 for 15-min

    # --- solar positions ---
    # Sampled positions (one representative day per month) for direct-light masks.
    # Increase precision_lvl to 2 or 3 for production runs.
    print("  Computing solar positions ...")
    sun_samp = Sun_positions_sampled(
        LAT, LON,
        precision_lvl=1,   # 1 = 12 days (one per month)
        loc_name='Chanco',
        freq_deter=freq_deter,
        TZ='UTC',
    )
    # Complete solar positions required by the Light irradiance decomposition model
    sun_full = Sun_positions(LAT, LON, freq_deter, TZ='UTC')

    # --- sky discretization ---
    discrete_sky = ReinhartSky(MF=1).reinhart_patches   # 145 sky patches

    # --- ray tracing scene ---
    # __init__ immediately computes the diffuse visibility mask
    print("  Building Ray_casting_scene (diffuse mask) ...")
    scene = Ray_casting_scene(
        mesh         = ground_mesh,
        geometry     = panel_pd,
        discrete_sky = discrete_sky,
    )

    # Compute direct shading masks for all sampled sun positions
    print("  Computing direct light masks ...")
    scene.get_light_maps(sun_samp.solar_vector, visualization=False)

    # Decompose GHI into beam (BHI) and diffuse (DHI) components
    print("  Decomposing GHI -> BHI / DHI ...")
    light = Light(weather_data.nyears_data, sun_full, sky_type_source='uniform')

    # Integrate to daily irradiance maps: shape (n_cells, 365)
    print("  Integrating daily irradiance maps ...")
    scene.get_daily_irradiation_map(sun_samp.SP, light.data)

    # Build lookup table: {day_of_year (0-based): ndarray(n_ground_cells,)}
    lookup = build_daily_lookup(scene.daily_irr_spat, year=YEAR, t0=T0)

    n_cells = next(iter(lookup.values())).shape[0]
    mean_irr = np.mean([v.mean() for v in lookup.values()])
    print(f"  Precomputation done: {len(lookup)} days x {n_cells} cells, "
          f"annual mean = {mean_irr:.2f} MJ/m^2/day")
    return lookup


# ---------------------------------------------------------------------------
# Spatial plant growth model
# ---------------------------------------------------------------------------

class SpatialCropGrowthModel(BaseProcessModel):
    """Radiation-use efficiency model driven by a precomputed irradiance grid.

    Replaces CropGrowthModel (same process_id 'crop.growth') but reads
    climate.irradiance_grid (kind='grid', MJ/m^2/day) instead of the scalar
    climate.radiation_w_m2.  The mean irradiance across all ground cells is
    used to drive a single-layer canopy RUE model, keeping biomass scalar
    (kg/m^2) for compatibility with all other models in the pipeline.

    The shading effect of PV panels is therefore implicit: cells shaded by
    a panel receive less irradiance, reducing the spatial mean and thus
    the daily biomass increment.
    """

    process_id = 'crop.growth'
    frequency  = 'daily'

    def inputs(self):
        return [
            # Precomputed irradiance map (MJ/m^2/day per ground cell) - daily
            IOField('climate.irradiance_grid',         'MJ/m^2',
                    kind='grid', grid_key='crop'),
            IOField('crop.water_stress',              '-'),
            IOField('crop.n_stress',                  '-'),
            # Self-reference: accumulate biomass across days
            IOField('crop.biomass_kg_m2',             'kg/m^2'),
            # Active crop parameters from RotationManagementModel
            IOField('crop.rue',                  '-'),
            IOField('crop.specific_lai',         '-'),
            IOField('crop.changed',              '-'),
            # biomass to reset to on a new crop — produced by RotationManagementModel
            IOField('crop.initial_biomass_kg_m2', 'kg/m^2'),
            # Previous-day animal consumption (Pattern 1 feedback, cross-frequency)
            IOField('animal.biomass_consumed_kg_m2',   'kg/m^2', aggregation='sum'),
        ]

    def outputs(self):
        return [
            IOField('crop.biomass_kg_m2', 'kg/m^2'),
            IOField('crop.lai',           'm^2/m^2'),
        ]

    def run(self, inputs):
        crop_changed = inputs['crop.changed'] or 0
        biomass      = inputs['crop.biomass_kg_m2']

        if crop_changed or biomass is None:
            biomass = inputs['crop.initial_biomass_kg_m2']

        # Spatial mean irradiance (MJ/m^2/day) - already in daily units,
        # no conversion needed unlike the scalar W/m^2 path
        irr_grid     = inputs['climate.irradiance_grid']
        irr_mj       = float(irr_grid.mean()) if irr_grid is not None else 0.0

        water_stress  = inputs['crop.water_stress']              or 0.0
        n_stress      = inputs['crop.n_stress']                  or 0.0
        rue           = inputs['crop.rue']                  or 0.0
        specific_lai  = inputs['crop.specific_lai']         or 0.0
        consumed      = inputs['animal.biomass_consumed_kg_m2']   or 0.0

        # Subtract previous-day grazing consumption before computing growth
        biomass = max(0.0, biomass - consumed)

        stress        = max(water_stress, n_stress)
        delta_biomass = rue * irr_mj * (1.0 - stress) * 1e-3   # g -> kg
        biomass      += delta_biomass

        lai = biomass * 1000.0 * specific_lai

        return {
            'crop.biomass_kg_m2': biomass,
            'crop.lai':           lai,
        }


# ---------------------------------------------------------------------------
# Simulation runs
# ---------------------------------------------------------------------------

def run_toy(grids):
    print("\n=== Run 1 — ClimateForcingModel (toy, scalar, constant 340 W/m²) ===")
    result = run_pipeline(DEMO_YAML, grids=grids)
    _print_summary(result)
    return result


def run_real_weather(grids, weather_data):
    print("\n=== Run 2 — WeatherDataModel (real hourly climate, scalar radiation) ===")
    proc_params = load_pipeline_config(DEMO_YAML).get('process_parameters', {})
    provider = build_model_provider(proc_params=proc_params, weather_data=weather_data, t0=T0)
    result   = run_pipeline(DEMO_YAML, grids=grids, model_provider=provider)
    _print_summary(result)
    return result


def run_spatial(grids, weather_data, lookup):
    """Run 3: real climate + spatially-resolved irradiance from ray tracing."""
    print("\n=== Run 3 — WeatherDataModel + IrradianceMapModel (spatial ray tracing) ===")

    # Build model provider from toy defaults, then override climate + crop.growth
    proc_params = load_pipeline_config(SPATIAL_YAML).get('process_parameters', {})
    provider = build_model_provider(proc_params=proc_params, weather_data=weather_data, t0=T0)

    # Replace scalar crop.growth with the spatial version (initial biomass now
    # comes from the rotation schedule, like the scalar CropGrowthModel)
    provider['crop.growth'] = SpatialCropGrowthModel()

    # Add daily irradiance map model (lookup only, no runtime geometry)
    provider['climate.irradiance'] = IrradianceMapModel(
        lookup     = lookup,
        t0         = T0,
        resolution = 'daily',
        grid_key   = 'crop',
    )

    result = run_pipeline(SPATIAL_YAML, grids=grids, model_provider=provider)
    _print_summary(result)
    return result


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def _print_summary(result):
    fs = result['final_state']
    h  = result['history']

    biomass = fs.get('crop', {}).get('biomass_kg_m2', None)
    water   = fs.get('soil',  {}).get('water_mm',      None)

    def _f(v, fmt, unit):
        return (fmt.format(v) + unit) if isinstance(v, (int, float)) else str(v)

    print("  " + _f(biomass, "{:.4f}", " kg/m²  final biomass"))
    print("  " + _f(water,   "{:.1f}",  " mm     final soil water"))

    rad_hist    = h.get('climate.radiation_w_m2', [])
    temp_hist   = h.get('climate.temperature_c',  [])
    precip_hist = h.get('climate.precip_mm',       [])

    if rad_hist:
        print(f"  {sum(rad_hist)/len(rad_hist):.1f} W/m²  mean radiation "
              f"(min {min(rad_hist):.0f} / max {max(rad_hist):.0f})")
    if temp_hist:
        print(f"  {sum(temp_hist)/len(temp_hist):.1f} °C   mean temperature")
    if precip_hist:
        print(f"  {sum(precip_hist):.1f} mm   total precipitation (simulation)")


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------

def visualize_irradiance_3d(ground_mesh, panel_pd, lookup, doy=0):
    """3D PyVista visualization of the spatial irradiance map for a given day.

    Parameters
    ----------
    ground_mesh : Mesh
        Ground mesh whose source points are coloured by irradiance.
    panel_pd : pyvista.PolyData
        Panel surface displayed as obstacle (coloured black).
    lookup : dict
        Daily lookup table {day_of_year (0-based): ndarray(n_cells,)}.
    doy : int
        Day-of-year index (0-based) to visualise.  Defaults to 0 (first day).
    """
    import pyvista as pv

    pts   = ground_mesh.get_sourcepoints()   # (n, 3) numpy array
    irr   = lookup.get(doy)
    if irr is None:
        print(f"  [viz] doy={doy} not in lookup, skipping 3D visualisation.")
        return

    # Wrap source points as a pyvista PolyData point cloud
    pts_pd = pv.PolyData(pts.astype(float))

    print(f"\n  Opening 3D irradiance map — day {doy} "
          f"(mean {irr.mean():.3f}, min {irr.min():.3f}, "
          f"max {irr.max():.3f} MJ/m²/day)")
    print("  Close the PyVista window to continue.")

    open_pyvista_3D_visualization(
        interest_points     = pts_pd,
        spatialized_variable= irr,
        scene               = panel_pd,
        lgd_title           = "Irradiance [MJ/m²/day]",
    )


def visualize_biomass_series(r_toy, r_weather, r_spatial):
    """Matplotlib chart: daily biomass time series for the three simulation runs.

    Parameters
    ----------
    r_toy, r_weather, r_spatial : dict
        Pipeline result dicts (keys 'history', 'final_state').
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [viz] matplotlib not available — skipping biomass chart.")
        return

    def _extract(result, key='crop.biomass_kg_m2'):
        """Return the biomass history sampled once per day (last hourly tick)."""
        hist = result.get('history', {}).get(key, [])
        return hist

    bio_toy     = _extract(r_toy)
    bio_weather = _extract(r_weather)
    bio_spatial = _extract(r_spatial)

    # Each list contains one entry per pipeline tick (daily frequency for crop.growth).
    # x axis = simulation day
    def _days(series):
        return list(range(len(series)))

    fig, ax = plt.subplots(figsize=(9, 5))

    if bio_toy:
        ax.plot(_days(bio_toy),     bio_toy,     'o-',  label='Toy (340 W/m², constant)',      linewidth=2)
    if bio_weather:
        ax.plot(_days(bio_weather), bio_weather, 's--', label='Real weather (scalar radiation)', linewidth=2)
    if bio_spatial:
        ax.plot(_days(bio_spatial), bio_spatial, '^:', label='Spatial (ray-traced irradiance)', linewidth=2)

    ax.set_xlabel('Simulation day')
    ax.set_ylabel('Biomass [kg/m²]')
    ax.set_title('Plant biomass — 90-day agrivoltaic simulation (Chanco, Chile)')
    ax.legend()
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print("=== Building agrivoltaic scene ===")
    grids, ground_mesh, panel_pd = make_scene(verbose=True)

    print("\n=== Loading weather data ===")
    wd = load_weather()

    print("\n=== Precomputing irradiance maps (Ray_casting_scene) ===")
    lookup = precompute_irradiance(ground_mesh, panel_pd, wd)

    # Run the three simulations
    r_toy     = run_toy(grids)
    r_weather = run_real_weather(grids, wd)
    r_spatial = run_spatial(grids, wd, lookup)

    # Comparison table
    print("\n=== Biomass comparison (90-day simulation) ===")
    b = {
        'Toy (constant 340 W/m²)':          r_toy    ['final_state']['crop']['biomass_kg_m2'],
        'Real weather (scalar radiation)':   r_weather['final_state']['crop']['biomass_kg_m2'],
        'Spatial (ray-traced irradiance)':   r_spatial['final_state']['crop']['biomass_kg_m2'],
    }
    b_ref = b['Toy (constant 340 W/m²)']
    for label, val in b.items():
        ratio = f"  ({val/b_ref:+.0%} vs toy)" if b_ref else ""
        print(f"  {label:<40} {val:.4f} kg/m²{ratio}")

    print("\n=== Spatial irradiance (run 3, day 0) ===")
    day0 = lookup[0]
    print(f"  Grid cells      : {day0.shape[0]}")
    print(f"  Mean irradiance : {day0.mean():.3f} MJ/m²/day")
    print(f"  Min  irradiance : {day0.min():.3f} MJ/m²/day  (shaded cells)")
    print(f"  Max  irradiance : {day0.max():.3f} MJ/m²/day  (unshaded cells)")
    print(f"  Shaded cells (<50% of mean): "
          f"{(day0 < 0.5 * day0.mean()).sum()} / {day0.shape[0]}")

    # --- Graphical output ---
    print("\n=== Visualisations ===")

    # 1. Biomass time series comparison (matplotlib)
    print("  1/2 — Biomass time series (matplotlib) ...")
    visualize_biomass_series(r_toy, r_weather, r_spatial)

    # 2. 3D spatial irradiance map for simulation day 0 (PyVista)
    print("  2/2 — 3D irradiance map for day 0 (PyVista) ...")
    visualize_irradiance_3d(ground_mesh, panel_pd, lookup, doy=0)