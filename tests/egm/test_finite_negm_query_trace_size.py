"""The finite-outer NEGM query traces its native row reader once, not per candidate.

`read_finite_outer_choices` reads the native rows of every outer candidate `O` of a
nested child. Those reads differ only in the candidate's index and are the bulk of
the query's program, so they are one batched program over the candidate axis.
Tracing the row reader once per candidate instead unrolls it `outer_capacity`
times, and the compiler's time and memory grow with it.
"""

from typing import Never, TypedDict, Unpack

import pytest

import _lcm.egm.dcegm_query as dcegm_query_consumer
from _lcm.egm import finite_negm_query
from _lcm.egm.dcegm_query import DCEGMQuery
from _lcm.egm.finite_negm_query import _FiniteRowRead
from _lcm.egm.query_data import EGMQueryData
from _lcm.typing import EconFunctionKwargs
from lcm.typing import ActionName, Float1D, FloatND, IntND, ScalarFloat
from tests.conftest import EXACT_KERNEL_SKIP_REASON
from tests.test_models.ds2024_housing import build_model, build_params


class _QueryTracedError(Exception):
    """Stop the solve once the first finite-outer query has been traced."""


class _NativeRowInputs(TypedDict):
    coordinate: ScalarFloat
    grid: Float1D
    value: Float1D
    marginal: Float1D
    data: EGMQueryData
    owner_capacity: int
    side_is_row_side: bool


class _OuterChoiceInputs(TypedDict):
    query: DCEGMQuery
    grid: FloatND
    value: FloatND
    marginal: FloatND
    data: EGMQueryData
    row_queries: FloatND
    row_gradients: FloatND
    passive_values: tuple[ScalarFloat, ...]
    passive_grids: tuple[Float1D, ...]
    action_names: tuple[ActionName, ...]
    action_values: tuple[FloatND | IntND, ...]
    pool: EconFunctionKwargs
    euler_gradient: ScalarFloat
    paired_marginal_read: bool
    collect_continuation_read_counts: bool


@pytest.mark.requires_exact_affine_kernel(reason=EXACT_KERNEL_SKIP_REASON)
def test_read_finite_outer_choices_traces_native_row_reader_once(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One trace of the finite query traces the native row reader exactly once."""
    traces: list[None] = []
    original_reader = finite_negm_query._read_finite_native_row
    original_query = finite_negm_query.read_finite_outer_choices

    def counted_reader(
        **kwargs: Unpack[_NativeRowInputs],
    ) -> _FiniteRowRead:
        traces.append(None)
        return original_reader(**kwargs)

    def stop_after_query(**kwargs: Unpack[_OuterChoiceInputs]) -> Never:
        original_query(**kwargs)
        raise _QueryTracedError

    monkeypatch.setattr(finite_negm_query, "_read_finite_native_row", counted_reader)
    # The consumer imports the name lazily: patch it first, so that its saved
    # original is the real function and not the stub set on the provider.
    monkeypatch.setattr(
        dcegm_query_consumer, "read_finite_outer_choices", stop_after_query
    )
    monkeypatch.setattr(
        finite_negm_query, "read_finite_outer_choices", stop_after_query
    )
    model = build_model(
        variant="negm", n_grid=4, n_periods=3, n_consumption=10, n_outer_grid=4
    )
    with pytest.raises(_QueryTracedError):
        model.solve(params=build_params(variant="negm", delta=0.0), log_level="off")

    assert len(traces) == 1
