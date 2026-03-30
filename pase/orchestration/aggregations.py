#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
# Author : Nicolas De Cock (nicolas.decock1@gmail.com)
# This file is part of the PASE software, and is distributed under the MIT license.

"""
AggregationRegistry: built-in and custom aggregation functions.

An aggregation function takes a non-empty list of values and returns one value.
Used by the orchestrator when a finer-frequency producer feeds a coarser consumer.

Built-in functions: 'last', 'mean', 'sum'.
Custom functions can be added via register(...).
"""


def _agg_last(values):
    return values[-1]


def _agg_mean(values):
    return sum(values) / len(values)


def _agg_sum(values):
    return sum(values)


class AggregationRegistry:
    """Registry of aggregation functions.

    Built-in functions ('last', 'mean', 'sum') are always available.
    Custom functions can be registered via register(...).
    Each function must accept a non-empty list and return one value.
    """

    def __init__(self):
        self._funcs = {
            'last': _agg_last,
            'mean': _agg_mean,
            'sum':  _agg_sum,
        }

    def register(self, name, func):
        """Register a custom aggregation function under the given name."""
        if not isinstance(name, str) or not name:
            raise ValueError("'name' must be a non-empty string")
        if not callable(func):
            raise ValueError("'func' must be callable")
        self._funcs[name] = func

    def apply(self, name, values):
        """Apply the named aggregation to a list of values.

        Raises KeyError if the name is unknown.
        Raises ValueError if values is empty.
        """
        if name not in self._funcs:
            raise KeyError(f"Unknown aggregation '{name}'")
        if not values:
            raise ValueError(f"Cannot aggregate empty list with '{name}'")
        return self._funcs[name](values)

    def list_names(self):
        """Return registered aggregation names."""
        return list(self._funcs.keys())
