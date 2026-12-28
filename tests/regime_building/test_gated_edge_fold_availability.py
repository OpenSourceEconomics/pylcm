"""One answer to "may this gated edge fold at this period".

Backward induction and forward simulation both fold a gated edge's ``Wbar`` on
one period's solved value arrays, and both decide the same three-way question:
fold, keep the value already held, or reject the model.

The distinction that carries the behaviour is whether the source regime is
there to READ the folded ``Wbar`` one period earlier. Where it is not, a
reference regime that was never solved is a boundary no-op; where it is, the
same absence is a misconfigured edge that would feed the source a stale
later-period value. The last test pins that qualifier on a live model — a
repeating self-loop edge whose fallback is not solved in the target's earliest
period — because without it the rule collapses into the naive "every reference
must always be solved", which rejects a model that is legal and solves.
"""

from typing import cast

import pytest

from _lcm.regime_building.gated_edges import (
    CompiledEdgeFold,
    ResolvedGatedEdge,
    ResolvedMemberRoute,
    edge_may_fold_at_period,
    source_reads_folded_wbar,
)
from _lcm.regime_building.processing import _merge_deterministic_transitions
from _lcm.regime_building.Q_and_F import ResolvedProjectedRegimeValue
from _lcm.transition_plans import TargetTransitionPlan
from _lcm.typing import ConstraintFunction, EconFunctionArg, TransitionFunctionsMapping
from lcm.exceptions import ModelInitializationError
from lcm.typing import BoolND, FloatND, RegimeName

_BETA = 0.95


def test_gate_transition_representative_follows_regime_ids() -> None:
    """The first planned bundle wins even if stored last."""

    def first(*_args: EconFunctionArg, **_kwargs: EconFunctionArg) -> FloatND:
        raise AssertionError

    def second(*_args: EconFunctionArg, **_kwargs: EconFunctionArg) -> FloatND:
        raise AssertionError

    transitions: TransitionFunctionsMapping = frozendict(
        {
            "a": frozendict({"next_x": second}),
            "z": frozendict({"next_x": first}),
        }
    )
    order = ("z", "a")
    plans = frozendict(
        {
            name: TargetTransitionPlan(
                source="source",
                target=name,
                phase="solve",
                lotteries=frozendict(),
                outputs=frozendict(),
                output_order=(),
                lottery_order=(),
            )
            for name in order
        }
    )
    merged = _merge_deterministic_transitions(
        transitions=transitions, transition_plans=plans, target_order=order
    )
    assert merged["next_x"] is first


def _gate(x: FloatND) -> BoolND:
    return x > 0.0


def _edge(
    *,
    target: RegimeName,
    fallbacks: tuple[RegimeName, ...],
    fold_periods: tuple[int, ...] = (0, 1, 2),
) -> ResolvedGatedEdge:
    """A minimal resolved edge with one leg per regime in `fallbacks`.

    It carries a compiled fold at each of `fold_periods`; the availability
    question reads only which periods have one.
    """
    return ResolvedGatedEdge(
        target=target,
        # The availability question never calls the gate; a plain predicate
        # stands in for the user's, which the user-facing `GatedEdge` widens
        # to the protocol on the modeller's behalf.
        gate=cast("ConstraintFunction", _gate),
        legs=tuple(
            ResolvedMemberRoute(
                route=f"leg_{index}",
                source_member="self",
                target_component_index=0,
                fallback=ResolvedProjectedRegimeValue(
                    regime=fallback, projection=frozendict(), member_index=0
                ),
            )
            for index, fallback in enumerate(fallbacks)
        ),
        reference_regimes=tuple(
            name for name in dict.fromkeys(fallbacks) if name != target
        ),
        folds_by_period=frozendict(
            dict.fromkeys(fold_periods, cast("CompiledEdgeFold", None))
        ),
    )


def test_source_reads_folded_wbar_when_the_source_is_covered_one_period_earlier() -> (
    None
):
    """A folded ``Wbar`` is read exactly when the source is covered at `t - 1`."""
    assert source_reads_folded_wbar(source_active_periods=(0, 1), fold_period=1) is True


def test_source_does_not_read_a_wbar_folded_at_the_targets_earliest_period() -> None:
    """A self-loop target's earliest active period has no source one period earlier."""
    assert (
        source_reads_folded_wbar(source_active_periods=(0, 1), fold_period=0) is False
    )


def test_edge_does_not_fold_when_its_target_is_unsolved() -> None:
    """An edge whose target was not solved this period keeps the value already held."""
    assert (
        edge_may_fold_at_period(
            edge=_edge(target="src", fallbacks=("src_fallback",)),
            source_name="src",
            fold_period=2,
            solved_regimes={"src_fallback"},
            source_reads_wbar=True,
        )
        is False
    )


def test_edge_does_not_fold_at_a_period_without_a_compiled_fold() -> None:
    """A period where no gated case owes a fold keeps the value already held."""
    assert (
        edge_may_fold_at_period(
            edge=_edge(target="src", fallbacks=("src_fallback",), fold_periods=(2,)),
            source_name="src",
            fold_period=1,
            solved_regimes={"src"},
            source_reads_wbar=True,
        )
        is False
    )


def test_edge_folds_when_its_target_and_every_reference_are_solved() -> None:
    """An edge folds once the target and every reference regime are solved."""
    assert (
        edge_may_fold_at_period(
            edge=_edge(target="src", fallbacks=("src_fallback",)),
            source_name="src",
            fold_period=1,
            solved_regimes={"src", "src_fallback"},
            source_reads_wbar=True,
        )
        is True
    )


def test_edge_does_not_fold_when_an_unread_periods_reference_is_unsolved() -> None:
    """An unsolved reference is a boundary no-op where no source reads the ``Wbar``."""
    assert (
        edge_may_fold_at_period(
            edge=_edge(target="src", fallbacks=("src_fallback",)),
            source_name="src",
            fold_period=0,
            solved_regimes={"src"},
            source_reads_wbar=False,
        )
        is False
    )


def test_edge_with_an_unsolved_reference_at_a_read_period_is_rejected() -> None:
    """An unsolved reference whose ``Wbar`` a source reads rejects the model."""
    with pytest.raises(
        ModelInitializationError,
        match=(
            r"'src' can enter 'src' in period 1, but the fallback regime\(s\) "
            r"\('src_fallback',\) are not solved in that period\. "
            r"Change `Model\(edges=\.\.\.\)`"
        ),
    ):
        edge_may_fold_at_period(
            edge=_edge(target="src", fallbacks=("src_fallback",)),
            source_name="src",
            fold_period=1,
            solved_regimes={"src"},
            source_reads_wbar=True,
        )


def test_rejection_names_every_unsolved_reference_regime() -> None:
    """The rejection names all unsolved references, not just the first."""
    with pytest.raises(ModelInitializationError, match=r"'fb'.*'ref'|'ref'.*'fb'"):
        edge_may_fold_at_period(
            edge=_edge(target="tgt", fallbacks=("fb", "ref")),
            source_name="src",
            fold_period=1,
            solved_regimes={"tgt"},
            source_reads_wbar=True,
        )
