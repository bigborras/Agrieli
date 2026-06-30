#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright (c) 2020-2024 - University of Liège - Digital Energy and Agriculture Lab (DEAL)
# Author : Nicolas De Cock (nicolas.decock1@gmail.com)
# This file is part of the PASE software, and is distributed under the MIT license.

"""
AggregationRegistry: built-in and custom aggregation functions.

An aggregation reduces a non-empty list of values (one per producer tick within
the consumer window) to a single value. Used by the orchestrator when a
finer-frequency producer feeds a coarser consumer.

Built-in functions
-------------------
  'last'     -> values[-1]
  'mean'     -> sum(values) / len(values)
  'sum'      -> sum(values)
  'max'      -> element-wise maximum
  'min'      -> element-wise minimum
  'integral' -> sum(values) * period_s   (period-aware, see below)

Period-aware aggregations
-------------------------
'integral' converts a per-time *rate* sampled at the producer frequency into the
quantity accumulated over the consumer window. It multiplies the summed values
by the producer period (in seconds), which the orchestrator passes as
``period_s``. Example: radiation in W/m^2 (= J/s/m^2) integrated over a day
yields J/m^2, independently of the base timestep. This removes the need for any
model to convert using ``time.dt_s`` (which is the *base* step, not the producer
period).

Polymorphism contract
----------------------
The same registry is used for scalar inputs (float/int) and for grid inputs
(numpy ndarray). Every aggregation must therefore work element-wise on both. The
built-ins use ``sum``/``len`` and ``np.maximum.reduce``/``np.minimum.reduce``
rather than ``np.mean`` (no ``axis``) or ``statistics.mean`` (rejects ndarray) so
that a list of scalars returns a scalar and a list of equally-shaped arrays
returns an array of that shape.

Custom aggregations
-------------------
Register your own via ``register(name, func)``. A plain aggregation takes the
list of values and returns one value::

    reg = AggregationRegistry()
    reg.register('median', lambda values: float(np.median(values)))
    reg.apply('median', [1.0, 2.0, 9.0])        # -> 2.0

A period-aware aggregation additionally receives the producer period in seconds
and must be registered with ``period_aware=True``::

    reg.register('integral_kJ',
                 lambda values, period_s: sum(values) * period_s / 1e3,
                 period_aware=True)

Remember the polymorphism contract above: prefer numpy ufunc reductions over
functions that collapse array shapes if you intend to support grid inputs.
"""

import numpy as np


def _agg_last(values):
    return values[-1]


def _agg_mean(values):
    # sum/len keeps element-wise semantics for both scalars and ndarrays
    return sum(values) / len(values)


def _agg_sum(values):
    return sum(values)


def _agg_max(values):
    # np.maximum.reduce is element-wise: works for scalars and equally-shaped grids
    return np.maximum.reduce(values)


def _agg_min(values):
    return np.minimum.reduce(values)


def _agg_integral(values, period_s):
    """Integrate a per-time rate over the consumer window.

    sum(values) * period_s, where period_s is the producer period in seconds.
    For a rate in X/s this returns the quantity X accumulated over the window.
    """
    return sum(values) * period_s


# Built-in aggregations whose result scales with the number of values (extensive):
# a truncated/partial window under-counts them. Exposed so workflow validation can
# treat them more strictly than intensive ones (mean/last/max/min).
CUMULATIVE_AGGREGATIONS = frozenset({'sum', 'integral'})


class AggregationRegistry:
    """Registry of aggregation functions.

    Built-in functions ('last', 'mean', 'sum', 'max', 'min', 'integral') are
    always available. Custom functions can be registered via register(...).

    A plain aggregation is called as ``func(values)``. A period-aware
    aggregation (registered with ``period_aware=True``) is called as
    ``func(values, period_s)`` and the orchestrator supplies the producer
    period in seconds.
    """

    def __init__(self):
        self._funcs = {
            'last':          _agg_last,
            'mean':          _agg_mean,
            'sum':           _agg_sum,
            'max':           _agg_max,
            'min':           _agg_min,
            'integral':      _agg_integral,
        }
        # Names whose function takes (values, period_s) instead of (values,).
        self._period_aware = {'integral'}
        # Names whose result scales with the number of values (extensive): a
        # partial window under-counts them. The orchestrator uses this to warn
        # on an incomplete first window. 'mean'/'last'/'max'/'min' are intensive
        # and unaffected.
        self._cumulative = set(CUMULATIVE_AGGREGATIONS)

    def register(self, name, func, *, period_aware=False, cumulative=False):
        """Register a custom aggregation function under the given name.

        period_aware: if True, the function is called as func(values, period_s)
                      and the orchestrator provides the producer period (s).
                      Otherwise it is called as func(values).
        cumulative  : if True, the result scales with the number of values, so a
                      partial first window under-counts it and the orchestrator
                      warns (e.g. 'sum', 'integral').
        """
        if not isinstance(name, str) or not name:
            raise ValueError("'name' must be a non-empty string")
        if not callable(func):
            raise ValueError("'func' must be callable")
        self._funcs[name] = func
        if period_aware:
            self._period_aware.add(name)
        else:
            self._period_aware.discard(name)
        if cumulative:
            self._cumulative.add(name)
        else:
            self._cumulative.discard(name)

    def is_period_aware(self, name):
        """Return True if the named aggregation needs a producer period."""
        return name in self._period_aware

    def is_cumulative(self, name):
        """Return True if the aggregation under-counts on a partial window."""
        return name in self._cumulative

    def apply(self, name, values, period_s=None):
        """Apply the named aggregation to a list of values.

        period_s: producer period in seconds; required for period-aware
                  aggregations (e.g. 'integral'), ignored otherwise.

        Raises KeyError if the name is unknown.
        Raises ValueError if values is empty, or if a period-aware aggregation
        is applied without a period.
        """
        if name not in self._funcs:
            raise KeyError(f"Unknown aggregation '{name}'")
        if not values:
            raise ValueError(f"Cannot aggregate empty list with '{name}'")
        if name in self._period_aware:
            if period_s is None:
                raise ValueError(
                    f"Aggregation '{name}' is period-aware and requires a "
                    f"producer period (period_s), but none was provided"
                )
            return self._funcs[name](values, period_s)
        return self._funcs[name](values)

    def list_names(self):
        """Return registered aggregation names."""
        return list(self._funcs.keys())
