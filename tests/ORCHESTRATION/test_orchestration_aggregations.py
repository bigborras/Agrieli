from __future__ import annotations

import numpy as np
import pytest

from pase.orchestration.aggregations import AggregationRegistry


def test_last_returns_last_element() -> None:
    """'last' returns the final element of the input list."""
    reg = AggregationRegistry()
    assert reg.apply('last', [1, 2, 3]) == 3


def test_last_single_element() -> None:
    """'last' on a single-element list returns that element."""
    reg = AggregationRegistry()
    assert reg.apply('last', [42]) == 42


def test_mean_returns_average() -> None:
    """'mean' returns the arithmetic average of the values."""
    reg = AggregationRegistry()
    assert reg.apply('mean', [1.0, 3.0]) == 2.0


def test_mean_single_element() -> None:
    """'mean' on a single-element list returns that element."""
    reg = AggregationRegistry()
    assert reg.apply('mean', [7.0]) == 7.0


def test_sum_returns_total() -> None:
    """'sum' returns the sum of all values."""
    reg = AggregationRegistry()
    assert reg.apply('sum', [1, 2, 3]) == 6


def test_sum_single_element() -> None:
    """'sum' on a single-element list returns that element."""
    reg = AggregationRegistry()
    assert reg.apply('sum', [5]) == 5


def test_apply_empty_list_raises() -> None:
    """Applying any aggregation to an empty list raises ValueError."""
    reg = AggregationRegistry()
    with pytest.raises(ValueError, match='empty'):
        reg.apply('last', [])


def test_apply_unknown_name_raises() -> None:
    """Applying an unregistered aggregation name raises KeyError."""
    reg = AggregationRegistry()
    with pytest.raises(KeyError, match='Unknown aggregation'):
        reg.apply('median', [1, 2, 3])


def test_register_custom_function() -> None:
    """A registered custom function is applied by apply()."""
    reg = AggregationRegistry()
    reg.register('max', max)
    assert reg.apply('max', [1, 5, 3]) == 5


def test_register_empty_name_raises() -> None:
    """Registering with an empty name raises ValueError."""
    reg = AggregationRegistry()
    with pytest.raises(ValueError, match='name'):
        reg.register('', max)


def test_register_non_callable_raises() -> None:
    """Registering a non-callable raises ValueError."""
    reg = AggregationRegistry()
    with pytest.raises(ValueError, match='callable'):
        reg.register('myagg', 'not_callable')


def test_list_names_includes_builtins() -> None:
    """list_names() includes at least 'last', 'mean', and 'sum'."""
    reg = AggregationRegistry()
    names = reg.list_names()
    assert 'last' in names
    assert 'mean' in names
    assert 'sum' in names


def test_custom_function_appears_in_list_names() -> None:
    """A freshly registered name appears in list_names()."""
    reg = AggregationRegistry()
    reg.register('my_func', lambda v: v[0])
    assert 'my_func' in reg.list_names()


# ---------------------------------------------------------------------------
# Built-ins: max / min
# ---------------------------------------------------------------------------

def test_max_returns_maximum() -> None:
    """'max' built-in returns the largest scalar."""
    reg = AggregationRegistry()
    assert reg.apply('max', [1.0, 5.0, 3.0]) == 5.0


def test_min_returns_minimum() -> None:
    """'min' built-in returns the smallest scalar."""
    reg = AggregationRegistry()
    assert reg.apply('min', [4.0, 2.0, 8.0]) == 2.0


def test_max_min_are_element_wise_on_grids() -> None:
    """max/min reduce element-wise over equally-shaped grids (polymorphism)."""
    reg = AggregationRegistry()
    grids = [np.array([1.0, 9.0]), np.array([4.0, 2.0])]
    assert np.array_equal(reg.apply('max', grids), np.array([4.0, 9.0]))
    assert np.array_equal(reg.apply('min', grids), np.array([1.0, 2.0]))


def test_mean_sum_are_element_wise_on_grids() -> None:
    """mean/sum keep grid shape (the #6 polymorphism contract)."""
    reg = AggregationRegistry()
    grids = [np.array([2.0, 4.0]), np.array([6.0, 8.0])]
    assert np.array_equal(reg.apply('sum', grids), np.array([8.0, 12.0]))
    assert np.array_equal(reg.apply('mean', grids), np.array([4.0, 6.0]))


# ---------------------------------------------------------------------------
# Period-aware built-in: integral
# ---------------------------------------------------------------------------

def test_integral_multiplies_sum_by_period() -> None:
    """'integral' integrates a rate over the window: sum(values) * period_s."""
    reg = AggregationRegistry()
    # 4 samples of 100 W/m^2, producer period 900 s -> 360 000 J/m^2
    assert reg.apply('integral', [100.0] * 4, period_s=900) == pytest.approx(360000.0)


def test_integral_is_element_wise_on_grids() -> None:
    """integral reduces grids element-wise then scales by the period."""
    reg = AggregationRegistry()
    grids = [np.array([1.0, 2.0]), np.array([3.0, 4.0])]
    result = reg.apply('integral', grids, period_s=10)
    assert np.array_equal(result, np.array([40.0, 60.0]))


def test_integral_without_period_raises() -> None:
    """Applying a period-aware aggregation without period_s is an error."""
    reg = AggregationRegistry()
    with pytest.raises(ValueError, match='period'):
        reg.apply('integral', [1.0, 2.0])


def test_is_period_aware_flags_integral_only() -> None:
    """is_period_aware() returns True only for 'integral' among the built-ins."""
    reg = AggregationRegistry()
    assert reg.is_period_aware('integral') is True
    assert reg.is_period_aware('sum') is False


def test_is_cumulative_flags_sum_and_integral() -> None:
    """is_cumulative() returns True for 'sum' and 'integral', False for 'mean' and 'last'."""
    reg = AggregationRegistry()
    assert reg.is_cumulative('sum') is True
    assert reg.is_cumulative('integral') is True
    assert reg.is_cumulative('mean') is False
    assert reg.is_cumulative('last') is False


def test_list_names_includes_new_builtins() -> None:
    """list_names() includes 'max', 'min', and 'integral'."""
    names = AggregationRegistry().list_names()
    for name in ('max', 'min', 'integral'):
        assert name in names


# ---------------------------------------------------------------------------
# Custom period-aware / cumulative registration
# ---------------------------------------------------------------------------

def test_register_period_aware_custom_receives_period() -> None:
    """A custom period-aware aggregation is called as func(values, period_s)."""
    reg = AggregationRegistry()
    reg.register('integral_kJ',
                 lambda values, period_s: sum(values) * period_s / 1e3,
                 period_aware=True)
    assert reg.apply('integral_kJ', [100.0, 100.0], period_s=900) == pytest.approx(180.0)
    assert reg.is_period_aware('integral_kJ') is True


def test_register_cumulative_custom_is_flagged() -> None:
    """A custom aggregation registered with cumulative=True is reported by is_cumulative()."""
    reg = AggregationRegistry()
    reg.register('count_sum', lambda values: sum(values), cumulative=True)
    assert reg.is_cumulative('count_sum') is True


def test_register_plain_custom_is_not_period_aware_or_cumulative() -> None:
    """A plain custom aggregation is neither period-aware nor cumulative."""
    reg = AggregationRegistry()
    reg.register('first', lambda values: values[0])
    assert reg.is_period_aware('first') is False
    assert reg.is_cumulative('first') is False
