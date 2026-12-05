"""Stochastic expectations are applied only after row interpolation."""

from collections.abc import Callable
from typing import NotRequired, TypedDict, Unpack

import pytest

import _lcm.egm.continuation as cont_mod
from _lcm.egm.carry import EGMCarry
from _lcm.egm.continuation import _ActualChildQuery, _ChildCarryResult, _ChildRead
from lcm.typing import Float1D, FloatND, IntND, ScalarFloat, ScalarInt
from tests.test_models import nbegm_stochastic_node_toy as toy


class _ExpectKwargs(TypedDict):
    read: _ChildRead
    carry: EGMCarry
    prepared_search_grid: FloatND
    prepared_valid_length: IntND
    stochastic_node_values: tuple[FloatND | IntND, ...]
    weight_vecs: tuple[Float1D, ...]
    deterministic_index: tuple[ScalarInt, ...]
    child_passive_values: tuple[ScalarFloat, ...]
    queries_and_gradients: Callable[
        [tuple[ScalarFloat | ScalarInt, ...]], tuple[FloatND, FloatND]
    ]
    resources_reads_stochastic: bool
    stochastic_node_width: int | None
    risk_aversion: NotRequired[FloatND | None]
    actual_query: NotRequired[_ActualChildQuery | None]
    collect_continuation_read_counts: NotRequired[bool]


def test_stochastic_nodes_remain_until_after_interpolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every stochastic row is interpolated before its expectation is taken."""
    calls = []
    original = cont_mod._expect_over_stochastic_nodes

    def spy(**kwargs: Unpack[_ExpectKwargs]) -> _ChildCarryResult:
        calls.append(
            (
                kwargs["read"].stochastic_state_names,
                kwargs["carry"].breakpoints is not None,
            )
        )
        return original(**kwargs)

    monkeypatch.setattr(cont_mod, "_expect_over_stochastic_nodes", spy)
    toy.build_model(variant="nbegm").solve(params=toy.build_params(), log_level="debug")
    smooth_calls = [names for names, has_jumps in calls if not has_jumps]
    jumped_calls = [names for names, has_jumps in calls if has_jumps]
    assert smooth_calls
    assert all("income" in names for names in smooth_calls)
    assert all("income" in names for names in jumped_calls)
