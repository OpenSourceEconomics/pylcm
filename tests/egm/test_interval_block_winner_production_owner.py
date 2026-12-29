"""The owner a query gets when candidate blocks are folded into a standing winner.

`merge_envelope_winner` folds one candidate block into a standing winner that carries
the global stored-link index of the candidate that produced it. These cases put
candidates within a few units in the last place of one another. Under both
arithmetics the strictly larger stored value owns the query, whatever the block, the
slot or the dead blocks a winner is carried through. An exact tie goes to the first
folded candidate under the ordinary arithmetic, and to the smallest stable identity,
wherever it is stored, under the certified one. The published payload is the owner's
stored record, so a wrong owner is a wrong level as well.
"""

from itertools import permutations
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
import pytest

from _lcm.egm.upper_envelope.query import (
    ComparisonArithmetic,
    EnvelopeWinner,
    empty_envelope_winner,
    envelope_at_query,
    finish_envelope_winner,
    fold_ascending_runs,
    merge_envelope_winner,
)
from lcm.typing import FloatND
from tests.ci._capability import kernel_built_for_current_backend
from tests.conftest import X64_ENABLED

# Self-brackets are named above every consecutive link, as in the one-shot layout
# where the links precede the self-brackets in stored order.
_SELF_BASE = 10_000
_LOCAL = (2, 3, 4)
_NONLOCAL = (350, 7, 1000)
_CANONICAL = (0, 1, 2)


class _Case(NamedTuple):
    """One near-tie neighbourhood and one layout of it."""

    value_ulp: int
    """Units in the last place by which the first value exceeds the second."""
    payload_ulp: int
    """Units in the last place between the near-tied records' policy and marginal."""
    identities: tuple[int, ...]
    """Global identity of each canonical candidate."""
    order: tuple[int, ...]
    """Storage order of the canonical candidates across the layout."""
    block_size: int
    """Candidates per folded block."""
    dead_block_after: int | None
    """Index of the block after which an all-dead block is folded, if any."""


_LAYOUTS = (
    (_LOCAL, (0, 1, 2), 3, None),
    (_NONLOCAL, (2, 1, 0), 1, None),
    (_NONLOCAL, (1, 2, 0), 2, 0),
    (_LOCAL, (2, 0, 1), 1, 0),
)
_CASES = tuple(
    _Case(value_ulp, value_ulp, identities, order, block_size, dead_block_after)
    for value_ulp in (0, 1, 2, 16)
    for identities, order, block_size, dead_block_after in _LAYOUTS
)
_DECIDED = tuple(case for case in _CASES if case.value_ulp > 0)
_TIED = tuple(case for case in _CASES if case.value_ulp == 0)


def _case_id(case: _Case) -> str:
    return (
        f"v{case.value_ulp}ulp-ids{'local' if case.identities == _LOCAL else 'far'}"
        f"-order{''.join(map(str, case.order))}-block{case.block_size}"
        f"-dead{case.dead_block_after}"
    )


def _dtype() -> np.dtype:
    return np.dtype(np.float64 if X64_ENABLED else np.float32)


def _ulp_from(*, anchor: float, n_ulp: int) -> float:
    out = np.asarray(anchor, dtype=_dtype())
    step = np.asarray(np.inf if n_ulp >= 0 else -np.inf, dtype=_dtype())
    for _ in range(abs(n_ulp)):
        out = np.nextafter(out, step)
    assert np.isfinite(out)
    return float(out)


class _Records(NamedTuple):
    """Three zero-width self-brackets at the query, in canonical order."""

    value: tuple[float, ...]
    policy: tuple[float, ...]
    marginal: tuple[float, ...]


def _records(case: _Case) -> _Records:
    low = 1.0
    return _Records(
        value=(
            _ulp_from(anchor=low, n_ulp=case.value_ulp),
            low,
            _ulp_from(anchor=low, n_ulp=-32),
        ),
        policy=(_ulp_from(anchor=0.5, n_ulp=case.payload_ulp), 0.5, 0.25),
        marginal=(_ulp_from(anchor=2.0, n_ulp=case.payload_ulp), 2.0, 3.0),
    )


def _query() -> jnp.ndarray:
    return jnp.asarray([0.0], dtype=_dtype())


def _fold_block(
    *,
    held: EnvelopeWinner,
    records: _Records,
    identities: tuple[int, ...],
    block: tuple[int, ...],
    arithmetic: ComparisonArithmetic,
) -> EnvelopeWinner:
    dtype = _dtype()
    # Distinct segment labels make every consecutive link dead, so a block's live
    # candidates are its self-brackets, each carrying its own global identity.
    link_ids = [identities[position] for position in block[:-1]]
    self_ids = [_SELF_BASE + identities[position] for position in block]
    return merge_envelope_winner(
        held=held,
        endog_grid=jnp.zeros(len(block), dtype=dtype),
        policy=jnp.asarray([records.policy[p] for p in block], dtype=dtype),
        value=jnp.asarray([records.value[p] for p in block], dtype=dtype),
        marginal=jnp.asarray([records.marginal[p] for p in block], dtype=dtype),
        segment_id=jnp.asarray([float(p) for p in block], dtype=dtype),
        stable_index=jnp.asarray(link_ids + self_ids, dtype=jnp.int32),
        query=_query(),
        arithmetic=arithmetic,
    )


def _fold_dead_block(
    *, held: EnvelopeWinner, arithmetic: ComparisonArithmetic
) -> EnvelopeWinner:
    dtype = _dtype()
    dead = jnp.full(2, jnp.nan, dtype=dtype)
    return merge_envelope_winner(
        held=held,
        endog_grid=dead,
        policy=dead,
        value=dead,
        marginal=dead,
        segment_id=jnp.asarray([90.0, 91.0], dtype=dtype),
        stable_index=jnp.asarray([8000, 8001, 8002], dtype=jnp.int32),
        query=_query(),
        arithmetic=arithmetic,
    )


def _fold(
    *,
    records: _Records,
    identities: tuple[int, ...],
    order: tuple[int, ...],
    block_size: int,
    dead_block_after: int | None,
    arithmetic: ComparisonArithmetic,
) -> EnvelopeWinner:
    held = empty_envelope_winner(query=_query())
    blocks = [
        order[start : start + block_size] for start in range(0, len(order), block_size)
    ]
    for index, block in enumerate(blocks):
        held = _fold_block(
            held=held,
            records=records,
            identities=identities,
            block=block,
            arithmetic=arithmetic,
        )
        if index == dead_block_after:
            held = _fold_dead_block(held=held, arithmetic=arithmetic)
    return held


def _layout_owner(*, case: _Case, arithmetic: ComparisonArithmetic) -> int:
    winner = _fold(
        records=_records(case),
        identities=case.identities,
        order=case.order,
        block_size=case.block_size,
        dead_block_after=case.dead_block_after,
        arithmetic=arithmetic,
    )
    assert bool(winner.live[0])
    assert bool(winner.settled[0])
    return int(np.asarray(winner.stable_index)[0])


def _one_shot_owner(*, case: _Case, arithmetic: ComparisonArithmetic) -> int:
    winner = _fold(
        records=_records(case),
        identities=case.identities,
        order=_CANONICAL,
        block_size=len(_CANONICAL),
        dead_block_after=None,
        arithmetic=arithmetic,
    )
    return int(np.asarray(winner.stable_index)[0])


def _skip_without_payload(arithmetic: ComparisonArithmetic) -> None:
    if arithmetic == "certified" and not kernel_built_for_current_backend():
        pytest.skip("the certified exact-affine payload is not built for this backend")


@pytest.mark.parametrize(
    ("case", "arithmetic"),
    [
        *((case, "ordinary") for case in _DECIDED),
        *((case, "certified") for case in _CASES),
    ],
    ids=[
        *(f"{_case_id(case)}-ordinary" for case in _DECIDED),
        *(f"{_case_id(case)}-certified" for case in _CASES),
    ],
)
def test_every_layout_publishes_the_one_shot_owner(
    *, case: _Case, arithmetic: ComparisonArithmetic
) -> None:
    """Storage order, block width, and dead blocks never move a query's owner."""
    _skip_without_payload(arithmetic)
    assert _layout_owner(case=case, arithmetic=arithmetic) == _one_shot_owner(
        case=case, arithmetic=arithmetic
    )


@pytest.mark.parametrize("arithmetic", ["ordinary", "certified"])
@pytest.mark.parametrize("case", _DECIDED, ids=_case_id)
def test_a_strictly_larger_stored_value_owns_the_query(
    *, case: _Case, arithmetic: ComparisonArithmetic
) -> None:
    """One unit in the last place of stored value decides ownership in every layout."""
    _skip_without_payload(arithmetic)
    assert _layout_owner(case=case, arithmetic=arithmetic) == (
        _SELF_BASE + case.identities[0]
    )


@pytest.mark.parametrize("case", _TIED, ids=_case_id)
def test_a_certified_exact_tie_falls_to_the_smallest_stable_identity(
    case: _Case,
) -> None:
    """Identical stored values fall to the smaller identity wherever it is stored."""
    _skip_without_payload("certified")
    assert _layout_owner(case=case, arithmetic="certified") == _SELF_BASE + min(
        case.identities[:2]
    )


@pytest.mark.parametrize("case", _TIED, ids=_case_id)
def test_an_ordinary_exact_tie_goes_to_the_first_folded_candidate(case: _Case) -> None:
    """Identical stored values stay with the one that was folded first."""
    first = next(position for position in case.order if position in (0, 1))
    assert _layout_owner(case=case, arithmetic="ordinary") == (
        _SELF_BASE + case.identities[first]
    )


# Three two-point segments worth exactly 2 at liquid 1: one ends there, one starts
# there and is the steepest, one passes through. The policy names the segment.
_TIED_GRID = ((0.0, 1.0), (1.0, 2.0), (0.0, 2.0))
_TIED_VALUE = ((1.0, 2.0), (2.0, 5.0), (0.0, 4.0))


@pytest.mark.parametrize("order", permutations(range(3)))
def test_an_ordinary_exact_tie_goes_to_the_first_segment_on_every_route(
    order: tuple[int, ...],
) -> None:
    """Slope, right extension, block width and fold route do not move a tie."""
    dtype = _dtype()
    query = jnp.ones(1, dtype=dtype)
    grid = jnp.asarray([_TIED_GRID[s] for s in order], dtype=dtype)
    value = jnp.asarray([_TIED_VALUE[s] for s in order], dtype=dtype)
    segment = jnp.repeat(jnp.arange(3, dtype=dtype)[:, None], 2, axis=1)
    policy = 10.0 + segment
    marginal = 20.0 + segment

    one_shot = [
        envelope_at_query(
            endog_grid=grid.ravel(),
            policy=policy.ravel(),
            value=value.ravel(),
            marginal=marginal.ravel(),
            segment_id=segment.ravel(),
            x_query=query,
            segment_block_size=block_size,
            arithmetic="ordinary",
        )
        for block_size in (0, 1, 2, 3)
    ]

    def finish(winner: EnvelopeWinner) -> tuple[FloatND, FloatND, FloatND]:
        return finish_envelope_winner(winner=winner, query=query, arithmetic="ordinary")

    def fold(width: int) -> tuple[FloatND, FloatND, FloatND]:
        held = empty_envelope_winner(query=query)
        for start in range(0, 3, width):
            rows = slice(start, start + width)
            n_point = grid[rows].size
            held = merge_envelope_winner(
                held=held,
                endog_grid=grid[rows].ravel(),
                policy=policy[rows].ravel(),
                value=value[rows].ravel(),
                marginal=marginal[rows].ravel(),
                segment_id=segment[rows].ravel(),
                stable_index=jnp.arange(2 * n_point - 1, dtype=jnp.int32),
                query=query,
                arithmetic="ordinary",
            )
        return finish(held)

    runs = fold_ascending_runs(
        held=empty_envelope_winner(query=query),
        endog_grid=grid.ravel(),
        policy=policy.ravel(),
        value=value.ravel(),
        marginal=marginal.ravel(),
        segment_id=segment.ravel(),
        stable_index=jnp.arange(11, dtype=jnp.int32),
        query=query,
    )
    assert isinstance(runs, EnvelopeWinner)
    published = [*one_shot, *(fold(width) for width in (1, 2, 3)), finish(runs)]
    np.testing.assert_array_equal(
        np.asarray(published)[..., 0], np.tile([2.0, 10.0, 20.0], (len(published), 1))
    )


@pytest.mark.parametrize("arithmetic", ["ordinary", "certified"])
@pytest.mark.parametrize("case", _CASES, ids=_case_id)
def test_the_published_payload_is_the_owners_stored_record(
    *, case: _Case, arithmetic: ComparisonArithmetic
) -> None:
    """Value, policy and marginal are read from the owning record exactly."""
    _skip_without_payload(arithmetic)
    records = _records(case)
    winner = _fold(
        records=records,
        identities=case.identities,
        order=case.order,
        block_size=case.block_size,
        dead_block_after=case.dead_block_after,
        arithmetic=arithmetic,
    )
    owner = case.identities.index(int(np.asarray(winner.stable_index)[0]) - _SELF_BASE)
    published = finish_envelope_winner(
        winner=winner, query=_query(), arithmetic=arithmetic
    )
    np.testing.assert_array_equal(
        [float(np.asarray(channel)[0]) for channel in published],
        [records.value[owner], records.policy[owner], records.marginal[owner]],
    )


def test_the_certified_owner_follows_the_identity_not_the_slot() -> None:
    """Swapping two tied records' identities in place swaps the published policy."""
    _skip_without_payload("certified")
    tied = _Case(0, 16, (5, 3, 9), _CANONICAL, 3, None)
    swapped = tied._replace(identities=(3, 5, 9))
    published = [
        float(
            np.asarray(
                finish_envelope_winner(
                    winner=_fold(
                        records=_records(case),
                        identities=case.identities,
                        order=case.order,
                        block_size=case.block_size,
                        dead_block_after=None,
                        arithmetic="certified",
                    ),
                    query=_query(),
                    arithmetic="certified",
                )[1]
            )[0]
        )
        for case in (tied, swapped)
    ]
    assert not np.array_equal(published[0], published[1])
