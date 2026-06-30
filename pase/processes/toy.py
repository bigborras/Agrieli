#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
# Author : Nicolas De Cock (nicolas.decock1@gmail.com)
# This file is part of the PASE software, and is distributed under the MIT license.

"""
Toy process models for end-to-end validation of the modular pipeline.

Nine deterministic models covering the five categories:

  climate.forcing       (quarter_hourly) → temperature, radiation, precipitation
  management.events     (daily)          → irrigation, fertilization
  management.rotation   (daily)          → active crop parameters + change signal
  management.grazing    (daily)          → active herd size from grazing schedule
  soil.water_balance    (daily)          → soil water bucket
  soil.nitrogen         (daily)          → mineral nitrogen balance
  crop.stress          (daily)          → water and nitrogen stress indices
  crop.growth          (daily)          → biomass and LAI accumulation
  animal.herd           (hourly)         → grazing and excretion

All formulas are intentionally simple (no scientific calibration).
Parameters are configurable at construction time.

Crop rotation
-------------
RotationManagementModel reads a ``rotation_schedule``: an ordered list of crop
entries, each with a ``start_s`` (seconds from t0) and the crop parameters.
At each daily tick it finds the active crop (last entry whose ``start_s <= t``),
emits its parameters, and signals ``crop.changed = 1`` on the first tick
of a new crop so that CropGrowthModel can reset the biomass accumulation.

Animal arrivals / departures
-----------------------------
GrazingManagementModel reads a ``grazing_schedule``: a list of grazing periods,
each with ``start_s``, optional ``stop_s`` (None = indefinite), and ``n_heads``.
It sums the heads of all currently active periods and emits
``management.active_n_heads``.  When the value is 0 the AnimalHerdModel
produces zero weight and zero excretion.

Usage:

    models = build_toy_models()
    specs  = [m.build_spec() for m in models]

    # with crop rotation and grazing schedule:
    specs = build_toy_specs({
        'management.rotation': {
            'rotation_schedule': [
                {'start_s': 0,      'rue': 1.5, 'specific_lai': 0.02,
                 'optimal_water_mm': 80.0, 'optimal_n_kg_ha': 20.0},
                {'start_s': 259200, 'rue': 1.2, 'specific_lai': 0.018,
                 'optimal_water_mm': 60.0, 'optimal_n_kg_ha': 15.0},
            ]
        },
        'management.grazing': {
            'grazing_schedule': [
                {'start_s': 86400, 'stop_s': 432000, 'n_heads': 10},
            ]
        },
    })
"""

from pase.processes.spec import IOField, frequency_period_s
from pase.processes.model import BaseProcessModel
import math

# Seconds in one day — the conceptual 'per-day' scale used to convert daily
# quantities (day indices, daily precipitation) to/from the second-based clock.
_DAILY_S = frequency_period_s('daily')



# ---------------------------------------------------------------------------
# 1. Climate forcing  (quarter_hourly)
# ---------------------------------------------------------------------------

class ClimateForcingModel(BaseProcessModel):
    """Emit constant climate values at each quarter-hourly tick.

    Parameters
    ----------
    temperature_c     : air temperature (°C).
    radiation_w_m2    : solar radiation (W/m²), instantaneous value at each step.
    precip_mm_per_day : daily precipitation total (mm/day). It is emitted as an
                        equal per-step amount (precip_mm_per_day / steps_per_day)
                        so the daily consumer's aggregation='sum' reconstructs the
                        daily total. steps_per_day derives from this model's own
                        frequency — not from time.dt_s: the model knows how many
                        times it fires per day whatever the base step is.
    """

    process_id = 'climate.forcing'
    frequency  = 'quarter_hourly'
    description = "Constant climate forcing: temperature, radiation, and daily precipitation spread over the day."

    def __init__(self, temperature_c=20.0, radiation_w_m2=300.0, precip_mm_per_day=0.0):
        self._temperature_c     = temperature_c
        self._radiation_w_m2    = radiation_w_m2
        self._precip_mm_per_day = precip_mm_per_day
        # Spread the daily precipitation over the producer ticks of one day,
        # using this model's own frequency (steps_per_day), not the base step.
        steps_per_day = _DAILY_S / frequency_period_s(self.frequency)
        self._precip_mm_per_step = precip_mm_per_day / steps_per_day

    def inputs(self):
        return []

    def outputs(self):
        return [
            IOField('climate.temperature_c',  'degC'),
            IOField('climate.radiation_w_m2', 'W/m^2'),
            IOField('climate.precip_mm',      'mm'),
        ]

    def run(self, inputs):
        return {
            'climate.temperature_c':  self._temperature_c,
            'climate.radiation_w_m2': self._radiation_w_m2,
            'climate.precip_mm':      self._precip_mm_per_step,
        }


# ---------------------------------------------------------------------------
# 2. Management events  (daily)
# ---------------------------------------------------------------------------

class ManagementEventsModel(BaseProcessModel):
    """Emit constant daily management events (irrigation, fertilization).

    Parameters
    ----------
    irrigation_mm     : irrigation applied per day (mm).
    fertilizer_kg_ha  : mineral nitrogen applied per day (kg N/ha).
    """

    process_id = 'management.events'
    frequency  = 'daily'
    description = "Constant daily irrigation and fertilisation amounts."

    def __init__(self, irrigation_mm=0.0, fertilizer_kg_ha=0.0):
        self._irrigation_mm    = irrigation_mm
        self._fertilizer_kg_ha = fertilizer_kg_ha

    def inputs(self):
        return []

    def outputs(self):
        return [
            IOField('management.irrigation_mm',    'mm'),
            IOField('management.fertilizer_kg_ha', 'kg/ha'),
        ]

    def run(self, inputs):
        return {
            'management.irrigation_mm':    self._irrigation_mm,
            'management.fertilizer_kg_ha': self._fertilizer_kg_ha,
        }


# ---------------------------------------------------------------------------
# Schedule helpers
# ---------------------------------------------------------------------------

def _normalize_entry(entry):
    """Convert start_day / stop_day to start_s / stop_s (seconds from t0).

    Both forms are accepted in the same schedule; the day form takes precedence
    only when the corresponding *_s key is absent.
    1 day = 86 400 s.
    """
    e = dict(entry)
    if 'start_day' in e and 'start_s' not in e:
        e['start_s'] = int(e.pop('start_day') * _DAILY_S)
    if 'stop_day' in e and 'stop_s' not in e:
        e['stop_s'] = int(e.pop('stop_day') * _DAILY_S)
    return e


# ---------------------------------------------------------------------------
# 3. Rotation management  (daily)
# ---------------------------------------------------------------------------

class RotationManagementModel(BaseProcessModel):
    """Emit active crop parameters at each daily tick from a rotation schedule.

    Each entry in ``rotation_schedule`` is a dict with:
        start_day        : int   — day from t0 when this crop becomes active (preferred).
        start_s          : int   — seconds from t0 (alternative to start_day).
        rue              : float — radiation use efficiency (g biomass / MJ).
        specific_lai     : float — LAI per unit biomass (m²leaf / g biomass).
        optimal_water_mm : float — soil water threshold for zero water stress (mm).
        optimal_n_kg_ha  : float — mineral N threshold for zero N stress (kg/ha).
        initial_biomass_kg_m2 : float — biomass each new crop starts from (kg/m²);
                                defaults to 0.0 when omitted.

    The active crop is the last entry whose ``start_s <= t``.
    ``crop.changed`` is 1 on the first tick of a new crop, 0 otherwise.
    At t = 0 (simulation start), ``crop.changed`` is always 1 so that
    CropGrowthModel initialises the biomass accumulation.

    Parameters
    ----------
    rotation_schedule : list of crop-entry dicts (see above).
                        Default: a single generic crop covering the whole run.
    """

    process_id = 'management.rotation'
    frequency  = 'daily'
    description = "Active crop parameters, initial biomass, and change signal from a crop rotation schedule."

    _DEFAULT_CROP = {
        'start_s':               0,
        #'rue':                   1.5,
        'specific_lai':          0.02,
        'optimal_water_mm':      60.0,
        'optimal_n_kg_ha':       15.0,
        'initial_biomass_kg_m2': 0.0,
    }

    def __init__(self, rotation_schedule=None):
        if rotation_schedule is None:
            rotation_schedule = [dict(self._DEFAULT_CROP)]
        normalized = [_normalize_entry(e) for e in rotation_schedule]
        # Initial biomass is optional per entry; default to 0.0 when omitted so
        # the rotation always carries it (single source for the growth reset).
        for entry in normalized:
            entry.setdefault('initial_biomass_kg_m2', 0.0)
        # Sort ascending by start_s to guarantee correct lookup
        self._schedule = sorted(normalized, key=lambda e: e['start_s'])

    def _active_crop(self, t):
        """Return the crop entry active at time t (seconds from t0)."""
        active = self._schedule[0]
        for entry in self._schedule:
            if entry['start_s'] <= t:
                active = entry
        return active

    def inputs(self):
        return [IOField('time.t', 's', source='time')]

    def outputs(self):
        return [
            #IOField('crop.rue',                   '-'),
            IOField('crop.specific_lai',          '-'),
            IOField('crop.optimal_water_mm',      'mm'),
            IOField('crop.optimal_n_kg_ha',       'kg/ha'),
            IOField('crop.changed',               '-'),
            # biomass each new crop starts from — single source for the growth reset
            IOField('crop.initial_biomass_kg_m2', 'kg/m^2'),
        ]

    def run(self, inputs):
        t      = inputs['time.t'] or 0
        active = self._active_crop(t)
        # Detect crop change: compare active crop's start with yesterday's active crop
        prev   = self._active_crop(max(0, t - _DAILY_S))
        crop_changed = 1 if (t == 0 or active['start_s'] != prev['start_s']) else 0

        return {
            #'crop.rue':                   active['rue'],
            'crop.specific_lai':          active['specific_lai'],
            'crop.optimal_water_mm':      active['optimal_water_mm'],
            'crop.optimal_n_kg_ha':       active['optimal_n_kg_ha'],
            'crop.changed':               crop_changed,
            'crop.initial_biomass_kg_m2': active['initial_biomass_kg_m2'],
        }
    





# ---------------------------------------------------------------------------
# 4. Grazing management  (daily)
# ---------------------------------------------------------------------------

class GrazingManagementModel(BaseProcessModel):
    """Compute the active herd size at each daily tick from a grazing schedule.

    Each entry in ``grazing_schedule`` is a dict with:
        start_day : int       — day from t0 when animals enter the field (preferred).
        start_s   : int       — seconds from t0 (alternative to start_day).
        stop_day  : int|None  — day from t0 when animals leave (preferred).
        stop_s    : int|None  — seconds from t0 (alternative to stop_day; None = indefinite).
        n_heads   : int       — number of animals in this batch.

    Multiple periods may overlap; their ``n_heads`` are summed.
    When no period is active the output is 0 (field is empty).

    Parameters
    ----------
    grazing_schedule : list of grazing-period dicts (see above).
                       Default: empty list (no animals).
    """

    process_id = 'management.grazing'
    frequency  = 'daily'
    description = "Active herd size from a grazing schedule (sum of currently present periods)."

    def __init__(self, grazing_schedule=None):
        self._schedule = [_normalize_entry(e) for e in (grazing_schedule or [])]

    def inputs(self):
        return [IOField('time.t', 's', source='time')]

    def outputs(self):
        return [IOField('management.active_n_heads', '-')]

    def run(self, inputs):
        t       = inputs['time.t'] or 0
        n_heads = 0
        for period in self._schedule:
            stop = period.get('stop_s')
            if period['start_s'] <= t and (stop is None or t < stop):
                n_heads += period['n_heads']
        return {'management.active_n_heads': n_heads}


# ---------------------------------------------------------------------------
# 5. Soil water balance  (daily)
# ---------------------------------------------------------------------------

class SoilWaterBalanceModel(BaseProcessModel):
    """Simple soil water bucket updated daily.

    Inflow  = daily precipitation (sum of quarter-hourly steps) + irrigation.
    Losses  = evapotranspiration (fraction of stored water) + runoff + drainage.

    Parameters
    ----------
    capacity_mm   : maximum soil water holding capacity (mm).
    et_coeff      : daily ET fraction of current water content (dimensionless).
    drainage_coeff: fraction of excess water drained below capacity (dimensionless).
    initial_mm    : initial soil water content (mm).
    """

    process_id = 'soil.water_balance'
    frequency  = 'daily'
    description = "Daily soil water balance from precipitation, evapotranspiration, runoff and drainage."

    def __init__(self, capacity_mm=100.0, et_coeff=0.05,
                 drainage_coeff=0.1, initial_mm=50.0):
        self._capacity    = capacity_mm
        self._et_coeff    = et_coeff
        self._drain_coeff = drainage_coeff
        self._initial_mm  = initial_mm

    def inputs(self):
        return [
            # precip is produced quarter_hourly → aggregate daily sum
            IOField('climate.precip_mm',          'mm',  aggregation='sum'),
            IOField('management.irrigation_mm',    'mm'),
            # previous water content (self-reference: reads own last output)
            IOField('soil.water_mm',              'mm'),
        ]

    def outputs(self):
        return [
            IOField('soil.water_mm',    'mm'),
            IOField('soil.runoff_mm',   'mm'),
            IOField('soil.drainage_mm', 'mm'),
        ]

    def run(self, inputs):
        water     = inputs['soil.water_mm']
        if water is None:
            water = self._initial_mm

        precip     = inputs['climate.precip_mm']      or 0.0
        irrigation = inputs['management.irrigation_mm'] or 0.0

        water += precip + irrigation

        # Evapotranspiration
        et     = water * self._et_coeff
        water -= et

        # Runoff: water exceeding capacity
        runoff  = max(0.0, water - self._capacity)
        water  -= runoff

        # Drainage: fraction of remaining water
        drainage = water * self._drain_coeff
        water   -= drainage

        water = max(0.0, water)

        return {
            'soil.water_mm':    water,
            'soil.runoff_mm':   runoff,
            'soil.drainage_mm': drainage,
        }


# ---------------------------------------------------------------------------
# 6. Soil nitrogen balance  (daily)
# ---------------------------------------------------------------------------

class SoilNitrogenModel(BaseProcessModel):
    """Simple mineral nitrogen balance updated daily.

    N available = previous N + fertilization - plant uptake (fixed fraction).

    Parameters
    ----------
    uptake_coeff : daily fraction of available N taken up by the plant (dimensionless).
    initial_kg_ha: initial mineral N content (kg N/ha).
    """

    process_id = 'soil.nitrogen'
    frequency  = 'daily'
    description = "Daily soil mineral nitrogen balance (fertiliser supply minus crop uptake)."

    def __init__(self, uptake_coeff=0.05, initial_kg_ha=20.0):
        self._uptake_coeff = uptake_coeff
        self._initial_n    = initial_kg_ha

    def inputs(self):
        return [
            IOField('management.fertilizer_kg_ha', 'kg/ha'),
            # self-reference: reads own last output
            IOField('soil.n_available_kg_ha',       'kg/ha'),
        ]

    def outputs(self):
        return [
            IOField('soil.n_available_kg_ha', 'kg/ha'),
        ]

    def run(self, inputs):
        n = inputs['soil.n_available_kg_ha']
        if n is None:
            n = self._initial_n

        fertilizer = inputs['management.fertilizer_kg_ha'] or 0.0

        n += fertilizer
        n -= n * self._uptake_coeff
        n  = max(0.0, n)

        return {'soil.n_available_kg_ha': n}


# ---------------------------------------------------------------------------
# 7. Plant stress  (daily)
# ---------------------------------------------------------------------------

class CropStressModel(BaseProcessModel):
    """Compute water and nitrogen stress indices (0 = no stress, 1 = full stress).

    stress = 1 - actual / optimal,  clamped to [0, 1].

    Optimal thresholds are read from the active crop parameters produced by
    RotationManagementModel, so they update automatically on crop rotation.
    """

    process_id = 'crop.stress'
    frequency  = 'daily'
    description = "Daily water and nitrogen stress factors from soil availability vs crop demand."

    def inputs(self):
        return [
            IOField('soil.water_mm',               'mm'),
            IOField('soil.n_available_kg_ha',      'kg/ha'),
            IOField('crop.optimal_water_mm', 'mm'),
            IOField('crop.optimal_n_kg_ha',  'kg/ha'),
        ]

    def outputs(self):
        return [
            IOField('crop.water_stress', '-'),
            IOField('crop.n_stress',     '-'),
        ]

    def run(self, inputs):
        water        = inputs['soil.water_mm']               or 0.0
        n            = inputs['soil.n_available_kg_ha']      or 0.0
        optimal_w    = inputs['crop.optimal_water_mm'] or 1.0  # avoid div/0
        optimal_n    = inputs['crop.optimal_n_kg_ha']  or 1.0

        water_stress = max(0.0, min(1.0, 1.0 - water / optimal_w))
        n_stress     = max(0.0, min(1.0, 1.0 - n     / optimal_n))

        return {
            'crop.water_stress': water_stress,
            'crop.n_stress':     n_stress,
        }


class CropPhenologySIMPLE(BaseProcessModel):
    """Computation of the variable f_Solar of the crop model SIMPLE
    based on the cumulative temperature to challenge the integration of
    a new toy.

    Parameters
    ----------
    Tbase : base temperature for phenological development and also for 
                crop growth
    fSolar_Max : the maximum fraction of radiation interception that a crop 
                can reach (-).
    I50A : the cumulative temperature required for leaf area development to
                intercept 50% of solar radiation during canopy closure (°C d).
    I50B : the cumulative temperature required from maturity to 50% of 
                radiation interception during canopy senescence (°C d).
    I50C : the cumulative temperature where fSolar reaches fSolar_Max (°C d).
    Tsum : the cumulative temperature requirement from sowing to maturity
                (°C d).
    I50_max_water : maximum daily increase in I50B due to drought stress (°C d).    
    """

    process_id = 'crop.PhenologySIMPLE'
    frequency  = 'daily'

    def __init__(self, Tbase=0.5, fSolar_Max=0.95, I50A=400, I50B=200, I50C=None, Tsum=2000, I50_max_water=25):
        self._Tbase = Tbase
        self._fSolar_Max = fSolar_Max
        self._I50A = I50A
        self._I50B = I50B
        if I50C is None:
            self._I50C = I50A + (Tsum-I50B-I50A)/2
        else:
            self._I50C = I50C
        self._Tsum = Tsum
        self._I50_max_water = I50_max_water

    def inputs(self):
        return [IOField('crop.water_stress', '-'),
                IOField('crop.TT', 'degC'),
                IOField('crop.I50B_Wstressed', 'degC'),
                IOField('climate.temperature_c', 'degC', aggregation='mean', alias='climate.tmean'),
                IOField('climate.temperature_c', 'degC', aggregation='max', alias='climate.tmax')]

    def outputs(self):
        return [
            IOField('crop.rue', '-'),
            IOField('crop.TT', 'degC'),
            IOField('crop.I50B_Wstressed', 'degC'),
            IOField('climate.tmean', 'degC'),
            IOField('climate.tmax', 'degC')
        ]

    def run(self, inputs):
        
        TT = inputs['crop.TT']
        if TT is None:
            TT = 0
        if inputs['climate.tmean'] > self._Tbase:
            TT += (inputs['climate.tmean']-self._Tbase)
        else:
            pass
        
        
        I50B_Wstressed = inputs['crop.I50B_Wstressed']
        if I50B_Wstressed is None:
            I50B_Wstressed = self._I50B            
        I50B_Wstressed += self._I50_max_water*inputs['crop.water_stress'] #In SIMPLE, no water stress = 1 and max water stress = 0 but here it is the contrary


        if (1-inputs['crop.water_stress'])<0.1:
            fSolar_Wstressed = 0.9 + (1-inputs['crop.water_stress'])
        else:
            fSolar_Wstressed = 1
        
        
        if TT <= self._I50C:
            fSolar = self._fSolar_Max/(1+(math.exp(-0.01*(TT-self._I50A))))
        else:
            fSolar = self._fSolar_Max/(1
                            +(math.exp(0.01*(TT-(self._Tsum-I50B_Wstressed)))))
        fSolar = fSolar*fSolar_Wstressed

        return {
            'crop.rue': fSolar,
            'crop.TT': TT,
            'crop.I50B_Wstressed': I50B_Wstressed,
            'climate.tmean': inputs['climate.tmean'],
            'climate.tmax': inputs['climate.tmax']
        }



# ---------------------------------------------------------------------------
# 8. Plant growth  (daily)
# ---------------------------------------------------------------------------

class CropGrowthModel(BaseProcessModel):
    """Radiation-use efficiency model for daily biomass and LAI accumulation.

    delta_biomass = RUE * radiation_MJ_m2 * (1 - max_stress)

    where radiation_MJ_m2 is the daily radiation integral. The orchestrator
    integrates the sub-daily W/m² producer over the day via
    ``aggregation='integral'`` (period-aware: sum × producer_period), so the
    input arrives already in J/m². The model only applies the fixed J→MJ scale
    (×1e-6). This keeps the energy conversion independent of the base timestep.

    RUE, specific_lai and the reset biomass are read from the active crop
    parameters produced by RotationManagementModel.  When ``crop.changed == 1``
    (new crop or simulation start), the biomass accumulator is reset to the
    active crop's ``crop.initial_biomass_kg_m2`` — held by the rotation schedule
    so there is a single source of truth.
    """

    process_id = 'crop.growth'
    frequency  = 'daily'
    description = "Daily biomass and LAI growth from integrated radiation, radiation-use efficiency, and stress."

    def inputs(self):
        return [
            # radiation produced at the climate frequency → integrate over the day.
            # 'integral' multiplies the W/m² sum by the producer period (seconds)
            # at the socle, so this input arrives already in J/m² (= W/m²·s).
            IOField('climate.radiation_w_m2',          'J/m^2', aggregation='integral'),
            IOField('crop.water_stress',              '-'),
            IOField('crop.n_stress',                  '-'),
            # self-reference: accumulate biomass across days
            IOField('crop.biomass_kg_m2',             'kg/m^2'),
            # active crop parameters from RotationManagementModel
            IOField('crop.rue',                  '-'),
            IOField('crop.specific_lai',         '-'),
            IOField('crop.changed',              '-'),
            # biomass to reset to on a new crop — produced by RotationManagementModel
            IOField('crop.initial_biomass_kg_m2', 'kg/m^2'),
            # biomass consumed by animals during the previous day (Pattern 1 feedback)
            # animal.herd is hourly → aggregate daily sum; cross-frequency read is
            # inherently backward-looking and does not create a same-tick dependency.
            # optional: a crop-only workflow (no AnimalHerdModel) is valid — defaults
            # to 0.0 consumption.
            IOField('animal.biomass_consumed_kg_m2',   'kg/m^2', aggregation='sum',
                    optional=True, default=0.0),
        ]

    def outputs(self):
        return [
            IOField('crop.biomass_kg_m2', 'kg/m^2'),
            IOField('crop.lai',           'm^2/m^2'),
        ]

    def run(self, inputs):
        crop_changed = inputs['crop.changed'] or 0
        biomass      = inputs['crop.biomass_kg_m2']

        # Reset at simulation start or on crop rotation to the active crop's
        # initial biomass (provided by RotationManagementModel).
        if crop_changed or biomass is None:
            biomass = inputs['crop.initial_biomass_kg_m2']

        # climate.radiation_w_m2 arrives already integrated over the day (J/m²)
        # via aggregation='integral' (period-aware) at the socle.
        radiation_j_m2 = inputs['climate.radiation_w_m2']          or 0.0
        water_stress   = inputs['crop.water_stress']               or 0.0
        n_stress       = inputs['crop.n_stress']                   or 0.0
        rue            = inputs['crop.rue']                   or 0.0
        specific_lai   = inputs['crop.specific_lai']          or 0.0
        consumed       = inputs['animal.biomass_consumed_kg_m2']    or 0.0

        # Subtract previous-day animal consumption (Pattern 1 feedback, one-day lag)
        biomass = max(0.0, biomass - consumed)

        # Convert the daily radiation integral from J/m² to MJ/m² (fixed unit scale).
        radiation_mj  = radiation_j_m2 / 1e6
        stress        = max(water_stress, n_stress)
        delta_biomass = rue * radiation_mj * (1.0 - stress) * 1e-3  # g→kg
        biomass      += delta_biomass

        # LAI from biomass (biomass in g/m² for this formula)
        lai = biomass * 1000.0 * specific_lai

        return {
            'crop.biomass_kg_m2': biomass,
            'crop.lai':           lai,
        }


# ---------------------------------------------------------------------------
# 9. Animal herd  (hourly)
# ---------------------------------------------------------------------------

class AnimalHerdModel(BaseProcessModel):
    """Simple grazing model updated hourly.

    Consumes a fraction of plant biomass each hour.
    The active herd size is read from ``management.active_n_heads`` produced by
    GrazingManagementModel.  When ``active_n_heads == 0`` (no animals on the
    field), weight and excretion are both 0.

    Producer (crop.growth) runs daily → the herd reads the last available
    daily biomass value at each hourly tick (relaxed frequency rule).

    Parameters
    ----------
    grazing_rate      : fraction of available biomass consumed per hour per head.
    excretion_coeff   : fraction of consumed biomass returned as excretion.
    weight_per_head_kg: reference body weight used for the toy weight output (kg).
    """

    process_id = 'animal.herd'
    frequency  = 'hourly'
    description = "Hourly herd intake and excretion from active animal numbers and available biomass."

    def __init__(self, grazing_rate=0.001, excretion_coeff=0.3,
                 weight_per_head_kg=500.0):
        self._grazing_rate       = grazing_rate
        self._excretion_coeff    = excretion_coeff
        self._weight_per_head_kg = weight_per_head_kg

    def inputs(self):
        return [
            # crop.growth runs daily; animal reads last available value (hourly tick)
            IOField('crop.biomass_kg_m2',       'kg/m^2'),
            # dynamic herd size from GrazingManagementModel
            IOField('management.active_n_heads', '-'),
        ]

    def outputs(self):
        return [
            IOField('animal.weight_kg',              'kg'),
            IOField('animal.excretion_kg_ha',        'kg/ha'),
            IOField('animal.biomass_consumed_kg_m2', 'kg/m^2'),
        ]

    def run(self, inputs):
        n_heads = inputs['management.active_n_heads'] or 0
        biomass = inputs['crop.biomass_kg_m2']       or 0.0

        if n_heads == 0 or biomass <= 0.0:
            return {
                'animal.weight_kg':              0.0,
                'animal.excretion_kg_ha':        0.0,
                'animal.biomass_consumed_kg_m2': 0.0,
            }

        consumed_kg_m2  = biomass * self._grazing_rate * n_heads
        # Convert kg/m² to kg/ha for excretion
        excretion_kg_ha = consumed_kg_m2 * self._excretion_coeff * 10000.0
        weight_kg       = n_heads * self._weight_per_head_kg

        return {
            'animal.weight_kg':              weight_kg,
            'animal.excretion_kg_ha':        excretion_kg_ha,
            'animal.biomass_consumed_kg_m2': consumed_kg_m2,
        }


# ---------------------------------------------------------------------------
# Builder helpers
# ---------------------------------------------------------------------------

_MODEL_CLASSES = [
    ClimateForcingModel,
    ManagementEventsModel,
    RotationManagementModel,
    GrazingManagementModel,
    SoilWaterBalanceModel,
    SoilNitrogenModel,
    CropStressModel,
    CropPhenologySIMPLE,
    CropGrowthModel,
    AnimalHerdModel,
]


def build_toy_models(process_parameters=None):
    """Return a list of instantiated toy BaseProcessModel objects.

    process_parameters: optional dict {process_id: {param: value}} used to
                        override default constructor parameters per model.

    Example:
        models = build_toy_models({
            'climate.forcing':    {'temperature_c': 25.0},
            'management.rotation': {
                'rotation_schedule': [
                    {'start_s': 0,      'rue': 1.5, 'specific_lai': 0.02,
                     'optimal_water_mm': 80.0, 'optimal_n_kg_ha': 20.0},
                    {'start_s': 259200, 'rue': 1.2, 'specific_lai': 0.018,
                     'optimal_water_mm': 60.0, 'optimal_n_kg_ha': 15.0},
                ]
            },
            'management.grazing': {
                'grazing_schedule': [
                    {'start_s': 86400, 'stop_s': 432000, 'n_heads': 10},
                ]
            },
        })
    """
    params = process_parameters or {}
    models = []
    for cls in _MODEL_CLASSES:
        kwargs = params.get(cls.process_id, {})
        models.append(cls(**kwargs))
    return models


def build_toy_specs(process_parameters=None):
    """Return a list of ProcessSpec objects for all toy models.

    process_parameters: same format as build_toy_models.
    """
    return [m.build_spec() for m in build_toy_models(process_parameters)]
