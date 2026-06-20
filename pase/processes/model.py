#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
# Author : Nicolas De Cock (nicolas.decock1@gmail.com)
# This file is part of the PASE software, and is distributed under the MIT license.

"""
BaseProcessModel: abstract base class for process model implementations.

Subclass BaseProcessModel to define a process with explicit inputs, outputs,
frequency and run logic. Call build_spec() to produce a ready-to-register
ProcessSpec.

Usage:

    class ClimateForcing(BaseProcessModel):
        process_id = 'climate.forcing'
        frequency  = 'quarter_hourly'

        def inputs(self):
            return []

        def outputs(self):
            return [
                IOField('climate.temperature_c',   'degC'),
                IOField('climate.radiation_w_m2',  'W/m^2'),
            ]

        def run(self, inputs):
            return {
                'climate.temperature_c':  20.0,
                'climate.radiation_w_m2': 500.0,
            }

    spec = ClimateForcing().build_spec()
"""

from abc import ABC, abstractmethod

from pase.processes.spec import ProcessSpec


class BaseProcessModel(ABC):
    """Abstract base class for process model implementations.

    Class attributes to define in subclasses:
        process_id : str  — unique process identifier.
        frequency  : str  — execution frequency (see valid_frequencies()).

    Methods to implement:
        inputs()          — return list[IOField] of declared inputs.
        outputs()         — return list[IOField] of declared outputs.
        run(inputs: dict) — execute the process logic; return dict of outputs.
    """

    process_id  = None
    frequency   = None
    description = ""
    requires    = None

    @abstractmethod
    def inputs(self):
        """Return the list of IOField instances for this process's inputs."""

    @abstractmethod
    def outputs(self):
        """Return the list of IOField instances for this process's outputs."""

    @abstractmethod
    def run(self, inputs):
        """Execute the process logic.

        inputs : dict {key: value} — resolved values for declared inputs.
        returns: dict {key: value} — exactly the keys declared in outputs().
        """

    def build_spec(self, metadata=None):
        """Build and return a ProcessSpec from this model.

        metadata: optional dict for documentation, version, assumptions, etc.

        Returns a ProcessSpec built from the model's class attributes and its
        declared inputs/outputs. Raises ValueError if ``process_id`` or
        ``frequency`` is not set on the subclass.
        """
        if not self.process_id:
            raise ValueError(
                f"'{type(self).__name__}.process_id' must be set before calling build_spec()"
            )
        if not self.frequency:
            raise ValueError(
                f"'{type(self).__name__}.frequency' must be set before calling build_spec()"
            )
        return ProcessSpec(
            process_id=self.process_id,
            frequency=self.frequency,
            inputs=self.inputs(),
            outputs=self.outputs(),
            run=self.run,
            description=self.description,
            requires=self.requires,
            metadata=metadata or {},
        )
