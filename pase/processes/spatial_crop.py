#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
# Author : Nicolas De Cock (nicolas.decock1@gmail.com)
# This file is part of the PASE software, and is distributed under the MIT license.

"""
SpatialCropGrowthModel - radiation-use-efficiency crop growth driven by a
spatial irradiance grid (e.g. the PV-shaded irradiance map from
IrradianceMapModel) instead of a scalar radiation value.

This is the spatial counterpart of pase.processes.toy.CropGrowthModel: it keeps
the same process_id ('crop.growth') and the same scalar biomass/LAI outputs, so
it drops into any workflow in place of the scalar model. The only difference is
the radiation input: it reads climate.irradiance_grid (kind='grid', MJ/m^2/day)
and uses the spatial mean to drive a single-layer canopy. PV shading is therefore
accounted for implicitly — cells shaded by a panel receive less irradiance,
lowering the spatial mean and the daily biomass increment.

The model takes no constructor arguments, so it can be wired straight from a
scenario YAML:

    processes:
      - id: crop.growth
        impl: pase.processes.spatial_crop:SpatialCropGrowthModel

The irradiance producer (climate.irradiance / IrradianceMapModel) still needs a
precomputed lookup injected via model_provider, since it depends on a ray-traced
shading map (see pase.processes.irradiance_adapter: IrradianceMapModel and
build_panel_irradiance_model).
"""

from __future__ import annotations

from pase.processes.model import BaseProcessModel
from pase.processes.spec import IOField


class SpatialCropGrowthModel(BaseProcessModel):
    """RUE crop growth driven by a precomputed irradiance grid.

    Reads climate.irradiance_grid (kind='grid', MJ/m^2/day per cell) and reduces
    it to its spatial mean to drive a single-layer canopy RUE model, keeping
    biomass scalar (kg/m^2) for compatibility with the rest of the pipeline.
    """

    process_id = 'crop.growth'
    frequency  = 'daily'

    def inputs(self):
        return [
            # Precomputed irradiance map (MJ/m^2/day per ground cell) - daily.
            IOField('climate.irradiance_grid', 'MJ/m^2',
                    kind='grid', grid_key='crop'),
            IOField('crop.water_stress', '-'),
            IOField('crop.n_stress',     '-'),
            # Self-reference: accumulate biomass across days.
            IOField('crop.biomass_kg_m2', 'kg/m^2'),
            # Active crop parameters from RotationManagementModel.
            IOField('crop.rue',          '-'),
            IOField('crop.specific_lai', '-'),
            IOField('crop.changed',      '-'),
            # Biomass to reset to on a new crop - produced by RotationManagementModel.
            IOField('crop.initial_biomass_kg_m2', 'kg/m^2'),
            # Previous-day animal consumption (cross-frequency feedback).
            IOField('animal.biomass_consumed_kg_m2', 'kg/m^2', aggregation='sum'),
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

        # Spatial mean irradiance (MJ/m^2/day) - already in daily units, so no
        # conversion is needed (unlike the scalar W/m^2 path of CropGrowthModel).
        irr_grid = inputs['climate.irradiance_grid']
        irr_mj   = float(irr_grid.mean()) if irr_grid is not None else 0.0

        water_stress = inputs['crop.water_stress'] or 0.0
        n_stress     = inputs['crop.n_stress']     or 0.0
        rue          = inputs['crop.rue']          or 0.0
        specific_lai = inputs['crop.specific_lai'] or 0.0
        consumed     = inputs['animal.biomass_consumed_kg_m2'] or 0.0

        # Subtract previous-day grazing consumption before computing growth.
        biomass = max(0.0, biomass - consumed)

        stress        = max(water_stress, n_stress)
        delta_biomass = rue * irr_mj * (1.0 - stress) * 1e-3   # g -> kg
        biomass      += delta_biomass

        lai = biomass * 1000.0 * specific_lai

        return {
            'crop.biomass_kg_m2': biomass,
            'crop.lai':           lai,
        }
