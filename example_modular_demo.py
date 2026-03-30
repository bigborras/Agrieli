#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
# Author : Nicolas De Cock (nicolas.decock1@gmail.com)
# This file is part of the PASE software, and is distributed under the MIT license.

"""
End-to-end demonstration of the modular crop model pipeline.

Reads the scenario from INPUTS/SCENARIOS/modular_demo.yaml, builds a simple
flat crop field mesh, runs the full pipeline and writes a JSON report.

Usage:
    python example_modular_demo.py
    python example_modular_demo.py --config INPUTS/SCENARIOS/modular_demo.yaml
    python example_modular_demo.py --config ... --output OUTPUTS/my_result.json
"""

import argparse

from pase.ENVIRONMENT.mesh import Mesh
from pase.orchestration.runner import run_pipeline


# ---------------------------------------------------------------------------
# Mesh construction
# ---------------------------------------------------------------------------

def build_demo_grids(field_width=10.0, field_length=10.0, density=1.0):
    """Build a simple flat crop field mesh shared by crop and soil categories.

    field_width  : width of the crop field (m).
    field_length : length of the crop field (m).
    density      : sampling density (points/m²).

    Returns a grids dict compatible with build_shared_state.
    """
    M = Mesh()
    M.add_rectangular_surface(
        width  = field_width,
        height = field_length,
        density = density,
        name   = 'crop_field',
        center = (0.0, 0.0, 0.0),
        normal = (0.0, 0.0, 1.0),
    )
    # Same mesh for crop and soil (simple 2D case)
    return {'crop': M, 'soil': M}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Run the PASE modular crop model pipeline.'
    )
    parser.add_argument(
        '--config',
        default='INPUTS/SCENARIOS/modular_demo.yaml',
        help='Path to the scenario YAML file.',
    )
    parser.add_argument(
        '--output',
        default='OUTPUTS/modular_demo_result.json',
        help='Path for the output JSON report.',
    )
    args = parser.parse_args()

    print(f"Loading scenario: {args.config}")
    grids = build_demo_grids()

    result = run_pipeline(
        config_path = args.config,
        grids       = grids,
        output_path = args.output,
    )

    # --- Print summary ---
    summary    = result['summary']
    final      = result['final_state']
    duration_d = summary['duration_s'] / 86400

    print(f"\n--- Simulation complete ---")
    print(f"Scenario   : {summary['scenario_id']}")
    print(f"Duration   : {duration_d:.1f} days")

    def _fmt(value, fmt):
        return format(value, fmt) if value is not None else 'N/A'

    if 'crop' in final:
        print(f"Biomass    : {_fmt(final['crop'].get('biomass_kg_m2'), '.4f')} kg/m²")
        print(f"LAI        : {_fmt(final['crop'].get('lai'), '.3f')} m²/m²")
    if 'soil' in final:
        print(f"Soil water : {_fmt(final['soil'].get('water_mm'), '.1f')} mm")
        print(f"Soil N     : {_fmt(final['soil'].get('n_available_kg_ha'), '.2f')} kg N/ha")
    if 'animal' in final:
        print(f"Excretion  : {_fmt(final['animal'].get('excretion_kg_ha'), '.4f')} kg/ha")

    print(f"\nReport saved to: {args.output}")


if __name__ == '__main__':
    main()
