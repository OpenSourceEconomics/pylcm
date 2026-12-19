"""Lowering a case-piece model into per-case smooth DAG variants.

The lowering reads structured predicates and piece metadata from a regime's
function pool, checks that every split output is fully covered, and produces one
producer-swap map per (predicate, side) case — the specialized smooth DAG NBEGM
runs EGM on.
"""

import json
import operator
import os
import subprocess
import sys
from pathlib import Path
from types import MethodType
from typing import cast

import pytest

from _lcm.egm.nbegm import PieceSet, collect_nbegm_metadata
from _lcm.solution.nbegm import (
    _NBEGMCaseIntervalEvaluators,
    build_nbegm_interval_recipe,
)
from _lcm.typing import EconFunctionsMapping
from lcm import ref
from lcm.case_piece import case_boundary, piece
from lcm.exceptions import NBEGMCaseError
from lcm.typing import ContinuousAction, FloatND, FunctionName, UserFunction

medicaid_eligible = case_boundary(
    condition=ref("assets") < ref("medicaid_asset_limit"),
    kind="jump",
)


@piece(output="oop", when=medicaid_eligible)
def oop_medicaid(medical_expense: FloatND) -> FloatND:
    return 0.1 * medical_expense


@piece(output="oop", otherwise=medicaid_eligible)
def oop_private(medical_expense: FloatND) -> FloatND:
    return 0.9 * medical_expense


def utility(*, consumption: ContinuousAction, oop: FloatND) -> FloatND:
    return consumption - oop


def _covered_pool() -> dict[FunctionName, UserFunction]:
    return {
        "medicaid_eligible": medicaid_eligible,
        "oop_medicaid": oop_medicaid,
        "oop_private": oop_private,
        "utility": utility,
    }


def test_collect_records_the_piece_set_and_its_boundary() -> None:
    """A fully-covered split yields one `PieceSet` and registers its boundary."""
    registry = collect_nbegm_metadata(functions=frozendict(_covered_pool()))
    assert registry.piece_sets == (
        PieceSet(
            output="oop",
            predicate_name="medicaid_eligible",
            when_func="oop_medicaid",
            otherwise_func="oop_private",
        ),
    )
    assert set(registry.boundaries) == {"medicaid_eligible"}


_SPLIT_OUTPUTS = ("premium", "oop", "rebate", "copay", "allowance", "levy")


def _amount(medical_expense: FloatND) -> FloatND:
    return medical_expense


def _many_split_pool() -> dict[FunctionName, UserFunction]:
    """Six split outputs, each `when` piece declared before its `otherwise`."""
    pool: dict[FunctionName, UserFunction] = {"medicaid_eligible": medicaid_eligible}
    for output in _SPLIT_OUTPUTS:
        pool[f"{output}_when"] = piece(output=output, when=medicaid_eligible)(
            _named_amount(name=f"{output}_when")
        )
    for output in _SPLIT_OUTPUTS:
        pool[f"{output}_otherwise"] = piece(output=output, otherwise=medicaid_eligible)(
            _named_amount(name=f"{output}_otherwise")
        )
    return pool


def _named_amount(*, name: str) -> UserFunction:
    def amount(medical_expense: FloatND) -> FloatND:
        return _amount(medical_expense)

    amount.__name__ = name
    return amount


def test_collect_orders_piece_sets_by_output_name() -> None:
    """Piece sets are a tuple ordered by output name, not by the pool's order."""
    pool = _many_split_pool()
    registry = collect_nbegm_metadata(functions=frozendict(pool))
    reordered = collect_nbegm_metadata(
        functions=frozendict({name: pool[name] for name in reversed(tuple(pool))})
    )

    assert tuple(piece_set.output for piece_set in registry.piece_sets) == tuple(
        sorted(_SPLIT_OUTPUTS)
    )
    assert reordered.piece_sets == registry.piece_sets
    assert type(registry.piece_sets) is tuple


@pytest.mark.parametrize("hash_seed", [0, 1, 2, 3])
def test_piece_set_order_does_not_depend_on_the_hash_seed(hash_seed: int) -> None:
    """Another process, whatever its string hashing, sees the same order."""
    root = Path(__file__).resolve().parents[1]
    script = (
        "import json\n"
        "from _lcm.egm.nbegm import collect_nbegm_metadata\n"
        "from tests.test_nbegm_lowering import _many_split_pool\n"
        "registry = collect_nbegm_metadata(functions=frozendict(_many_split_pool()))\n"
        "print('PIECE_SETS=' + json.dumps([p.output for p in registry.piece_sets]))\n"
    )
    completed = subprocess.run(  # noqa: S603 - fixed, repository-owned test script
        [sys.executable, "-c", script],
        cwd=root,
        env={
            **os.environ,
            "PYTHONHASHSEED": str(hash_seed),
            "JAX_PLATFORMS": "cpu",
            "PYTHONPATH": os.pathsep.join((str(root / "src"), str(root))),
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    (line,) = (
        line for line in completed.stdout.splitlines() if line.startswith("PIECE_SETS=")
    )
    assert json.loads(line.removeprefix("PIECE_SETS=")) == sorted(_SPLIT_OUTPUTS)


def test_collect_rejects_a_split_missing_its_otherwise_side() -> None:
    """A `when` piece without its `otherwise` counterpart fails coverage."""
    pool = {
        "medicaid_eligible": medicaid_eligible,
        "oop_medicaid": oop_medicaid,
        "utility": utility,
    }
    with pytest.raises(NBEGMCaseError, match="otherwise"):
        collect_nbegm_metadata(functions=frozendict(pool))


def test_collect_rejects_a_piece_referencing_an_undeclared_boundary() -> None:
    """A piece whose predicate is not a `case_boundary` cannot be lowered."""

    undeclared_boundary = case_boundary(condition=ref("assets") < 0.0, kind="jump")

    @piece(output="oop", when=undeclared_boundary)
    def oop_a(medical_expense: FloatND) -> FloatND:
        return medical_expense

    @piece(output="oop", otherwise=undeclared_boundary)
    def oop_b(medical_expense: FloatND) -> FloatND:
        return medical_expense

    pool = {"oop_a": oop_a, "oop_b": oop_b}
    with pytest.raises(NBEGMCaseError, match="not present"):
        collect_nbegm_metadata(functions=frozendict(pool))


def test_a_literal_case_threshold_is_bound_once_when_the_recipe_is_built() -> None:
    """Resolving a literal boundary returns the one JAX scalar bound at build.

    The compiled body that resolves the threshold performs no conversion: every
    call reads back the same array the recipe bound in the working float format.
    """
    literal_boundary = case_boundary(condition=ref("assets") < 5.0, kind="jump")

    @piece(output="oop", when=literal_boundary)
    def oop_low(medical_expense: FloatND) -> FloatND:
        return 0.1 * medical_expense

    @piece(output="oop", otherwise=literal_boundary)
    def oop_high(medical_expense: FloatND) -> FloatND:
        return 0.9 * medical_expense

    pool = frozendict(
        {"eligible": literal_boundary, "oop_low": oop_low, "oop_high": oop_high}
    )
    recipe = build_nbegm_interval_recipe(
        budget_target="resources",
        declarations=pool,
        functions=cast("EconFunctionsMapping", pool),
        liquid_name="assets",
        state_names=("assets",),
        action_names=(),
    )
    evaluators = cast(
        "_NBEGMCaseIntervalEvaluators",
        cast("MethodType", recipe.evaluate_preimages).__self__,
    )
    resolve = evaluators.threshold
    assert resolve(frozendict({})) is resolve(frozendict({}))


_ORDERINGS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


@pytest.mark.parametrize("op", tuple(_ORDERINGS))
def test_the_threshold_point_lies_on_the_side_its_case_condition_gives_it(
    *, op: str
) -> None:
    """At the threshold the condition holds exactly when it admits equality.

    The point therefore belongs to the `when` piece then, and to `otherwise`
    else; it lies above the threshold when that piece is the upper one.
    """
    boundary = case_boundary(condition=_ORDERINGS[op](ref("assets"), 5.0), kind="jump")

    @piece(output="oop", when=boundary)
    def oop_when(medical_expense: FloatND) -> FloatND:
        return 0.1 * medical_expense

    @piece(output="oop", otherwise=boundary)
    def oop_otherwise(medical_expense: FloatND) -> FloatND:
        return 0.9 * medical_expense

    pool = frozendict(
        {"eligible": boundary, "oop_when": oop_when, "oop_otherwise": oop_otherwise}
    )
    recipe = build_nbegm_interval_recipe(
        budget_target="resources",
        declarations=pool,
        functions=cast("EconFunctionsMapping", pool),
        liquid_name="assets",
        state_names=("assets",),
        action_names=(),
    )
    holds_at_threshold = op in {"<=", ">="}
    when_is_below = op in {"<", "<="}
    equal_above = holds_at_threshold != when_is_below
    evaluators = cast(
        "_NBEGMCaseIntervalEvaluators",
        cast("MethodType", recipe.evaluate_preimages).__self__,
    )
    assert recipe.equal_above == (equal_above,)
    assert evaluators.equal_above is equal_above
