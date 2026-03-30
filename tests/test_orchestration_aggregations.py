from __future__ import annotations

import pytest

from pase.orchestration.aggregations import AggregationRegistry

# Test intent map (short descriptions):
# - test_last_returns_last_element: checks that "last" returns the final value.
# - test_last_single_element: checks "last" with a one-item list.
# - test_mean_returns_average: checks arithmetic mean on multiple values.
# - test_mean_single_element: checks "mean" with a one-item list.
# - test_sum_returns_total: checks sum aggregation on multiple values.
# - test_sum_single_element: checks "sum" with a one-item list.
# - test_apply_empty_list_raises: checks rejection of empty input values.
# - test_apply_unknown_name_raises: checks rejection of unknown aggregation names.
# - test_register_custom_function: checks registration and execution of a custom function.
# - test_register_empty_name_raises: checks validation of empty custom aggregation names.
# - test_register_non_callable_raises: checks validation of non-callable custom functions.
# - test_list_names_includes_builtins: checks built-in names are listed.
# - test_custom_function_appears_in_list_names: checks custom names are listed after registration.


def test_last_returns_last_element() -> None:
    reg = AggregationRegistry()
    assert reg.apply('last', [1, 2, 3]) == 3


def test_last_single_element() -> None:
    reg = AggregationRegistry()
    assert reg.apply('last', [42]) == 42


def test_mean_returns_average() -> None:
    reg = AggregationRegistry()
    assert reg.apply('mean', [1.0, 3.0]) == 2.0


def test_mean_single_element() -> None:
    reg = AggregationRegistry()
    assert reg.apply('mean', [7.0]) == 7.0


def test_sum_returns_total() -> None:
    reg = AggregationRegistry()
    assert reg.apply('sum', [1, 2, 3]) == 6


def test_sum_single_element() -> None:
    reg = AggregationRegistry()
    assert reg.apply('sum', [5]) == 5


def test_apply_empty_list_raises() -> None:
    reg = AggregationRegistry()
    with pytest.raises(ValueError, match='empty'):
        reg.apply('last', [])


def test_apply_unknown_name_raises() -> None:
    reg = AggregationRegistry()
    with pytest.raises(KeyError, match='Unknown aggregation'):
        reg.apply('median', [1, 2, 3])


def test_register_custom_function() -> None:
    reg = AggregationRegistry()
    reg.register('max', max)
    assert reg.apply('max', [1, 5, 3]) == 5


def test_register_empty_name_raises() -> None:
    reg = AggregationRegistry()
    with pytest.raises(ValueError, match='name'):
        reg.register('', max)


def test_register_non_callable_raises() -> None:
    reg = AggregationRegistry()
    with pytest.raises(ValueError, match='callable'):
        reg.register('myagg', 'not_callable')


def test_list_names_includes_builtins() -> None:
    reg = AggregationRegistry()
    names = reg.list_names()
    assert 'last' in names
    assert 'mean' in names
    assert 'sum' in names


def test_custom_function_appears_in_list_names() -> None:
    reg = AggregationRegistry()
    reg.register('my_func', lambda v: v[0])
    assert 'my_func' in reg.list_names()
