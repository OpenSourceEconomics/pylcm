"""Exact algebra tests for certified winner identity across interval blocks."""

from fractions import Fraction
from itertools import permutations

from _interval_block_winner_oracle import (
    Candidate,
    Identity,
    blocked_winner,
    compositions,
    every_carry_slot,
    one_shot_winner,
    partition_by_sizes,
    winner_signature,
)


def _certified_candidates(*, n: int, depth: str) -> tuple[Candidate, ...]:
    midpoint = n // 2
    result: list[Candidate] = []
    for index in range(n):
        value = Fraction(7, 3)
        right = True
        exact_slope = Fraction(11, 5)
        if depth == "value":
            value += Fraction(index == midpoint, 17)
        elif depth == "right":
            right = index == midpoint
        elif depth == "slope":
            exact_slope += Fraction(index == midpoint, 19)
        elif depth != "stable_index":
            raise ValueError(depth)
        result.append(
            Candidate(
                stable_index=index,
                value=value,
                right_available=right,
                slope=exact_slope,
                policy=Fraction(3000 + index),
                marginal=Fraction(4000 + index),
            )
        )
    return tuple(result)


def _first_partition_mismatch(*, identity: Identity) -> str | None:
    """Exhaust the small counterexample class and return the first mismatch."""
    for depth in ("value", "right", "slope", "stable_index"):
        for n_candidates in range(2, 8):
            candidates = _certified_candidates(n=n_candidates, depth=depth)
            expected = winner_signature(one_shot_winner(candidates=candidates))
            # Full permutations at n<=6 and a deterministic exhaustive set of
            # one-element relocations at n=7 keep the RED/GREEN command bounded
            # while still crossing every stable id with every block boundary.
            arrangements = (
                permutations(candidates)
                if n_candidates <= 6
                else (
                    tuple(candidates[offset:] + candidates[:offset])
                    for offset in range(n_candidates)
                )
            )
            for offered in arrangements:
                arrangement = tuple(offered)
                for sizes in compositions(n_candidates):
                    blocks = partition_by_sizes(candidates=arrangement, sizes=sizes)
                    for slots in every_carry_slot(len(blocks) - 1):
                        observed = winner_signature(
                            blocked_winner(
                                blocks=blocks,
                                identity=identity,
                                carry_slots=slots,
                            )
                        )
                        if observed != expected:
                            return (
                                f"depth={depth} n={n_candidates} "
                                f"arrangement={[c.stable_index for c in arrangement]} "
                                f"sizes={sizes} slots={slots} expected={expected} "
                                f"observed={observed}"
                            )
    return None


def test_stable_identity_is_partition_invariant() -> None:
    """The stable-index order preserves the winner and payload across blocks."""
    assert _first_partition_mismatch(identity="stable") is None


def test_position_based_positive_control_is_rejected() -> None:
    """Prove the enumeration distinguishes the historical defective semantics."""
    assert _first_partition_mismatch(identity="position") is not None


def test_empty_and_excluded_blocks_are_identity_elements() -> None:
    winner = Candidate(
        stable_index=5,
        value=Fraction(1),
        right_available=True,
        slope=Fraction(0),
        policy=Fraction(9),
        marginal=Fraction(8),
    )
    excluded = Candidate(
        stable_index=0,
        value=Fraction(99),
        right_available=True,
        slope=Fraction(99),
        brackets=False,
    )
    observed = blocked_winner(
        blocks=((), (excluded,), (winner,), (), (excluded,)),
        identity="stable",
        carry_slots=("head", "middle", "tail", "head"),
    )
    assert winner_signature(observed) == winner_signature(winner)
    assert (
        blocked_winner(
            blocks=((), (excluded,), ()),
            identity="stable",
        )
        is None
    )
