"""NB-EGM metadata collection sees phased declarations and rejects bad schedules."""

from typing import cast

import pytest

import lcm
from _lcm.egm.nbegm import collect_nbegm_metadata
from _lcm.solution.nbegm import build_nbegm_interval_recipe
from _lcm.typing import EconFunctionsMapping
from lcm.exceptions import NBEGMCaseError
from lcm.phased import Phased
from lcm.typing import FloatND


@lcm.piecewise_affine(
    output="subsidy",
    variable="income",
    breakpoints=(lcm.affine_breakpoint(threshold="cutoff", kind="jump"),),
)
def subsidy(*, income: FloatND, cutoff: FloatND) -> FloatND:
    return income - cutoff


@lcm.piecewise_affine(
    output="subsidy",
    variable="income",
    breakpoints=(
        lcm.affine_breakpoint(threshold="other_cutoff", kind="continuous_kink"),
    ),
)
def subsidy_again(*, income: FloatND, other_cutoff: FloatND) -> FloatND:
    return income - other_cutoff


@lcm.piecewise_affine(output="rebate", variable="income", breakpoints=())
def rebate(income: FloatND) -> FloatND:
    return income


def simulate_subsidy(*, income: FloatND, cutoff: FloatND) -> FloatND:
    return income - cutoff


def test_collect_reads_a_schedule_declared_on_a_phased_solve_variant() -> None:
    """A `Phased` entry contributes the declaration its solve variant carries."""
    registry = collect_nbegm_metadata(
        functions=frozendict(
            {"subsidy": Phased(solve=subsidy, simulate=simulate_subsidy)}
        )
    )
    assert registry.piecewise_affine_schedules["subsidy"].output == "subsidy"


def test_collect_ignores_a_none_entry() -> None:
    """A `None` entry (a model-level broadcast mask) contributes no declaration."""
    registry = collect_nbegm_metadata(
        functions=frozendict({"mask": None, "subsidy": subsidy})
    )
    assert len(registry.piecewise_affine_schedules) == 1


@pytest.mark.parametrize("reverse", [False, True])
def test_collect_rejects_two_schedules_declaring_the_same_output(
    *, reverse: bool
) -> None:
    """Two schedules on one output would collide in the threshold parameter names.

    The error names both, whatever the order of the function mapping.
    """
    functions = {"subsidy": subsidy, "subsidy_again": subsidy_again}
    if reverse:
        functions = dict(reversed(functions.items()))
    with pytest.raises(
        NBEGMCaseError,
        match=r"\('subsidy', 'subsidy_again'\) declare the same output 'subsidy'",
    ):
        collect_nbegm_metadata(functions=frozendict(functions))


def test_collect_rejects_a_schedule_without_breakpoints() -> None:
    """An empty schedule still routes the regime through the breakpoint kernels."""
    with pytest.raises(NBEGMCaseError, match=r"'rebate' declares no breakpoint"):
        collect_nbegm_metadata(functions=frozendict({"rebate": rebate}))


@pytest.mark.parametrize("reverse", [False, True])
def test_referenced_boundary_requires_one_name(*, reverse: bool) -> None:
    """Two names for one predicate would select a cutoff namespace by chance."""
    boundary = lcm.case_boundary(
        condition=lcm.ref("income") < lcm.ref("cutoff"), kind="jump"
    )

    @lcm.piece(output="benefit", when=boundary)
    def benefit_when(income: FloatND) -> FloatND:
        return income

    @lcm.piece(output="benefit", otherwise=boundary)
    def benefit_otherwise(income: FloatND) -> FloatND:
        return income * 0

    names = ("a", "z") if reverse else ("z", "a")
    aliases = dict.fromkeys(names, boundary)
    pieces = {"benefit_when": benefit_when, "benefit_otherwise": benefit_otherwise}
    regime = lcm.Regime(functions={**aliases, **pieces})
    with pytest.raises(NBEGMCaseError, match=r"case boundary.*multiple.*names"):
        collect_nbegm_metadata(functions=frozendict(regime.decomposed_functions))

    # An unreferenced alias and two distinct predicates remain unambiguous.
    assert not collect_nbegm_metadata(functions=frozendict(aliases)).piece_sets
    aliases["a"] = lcm.case_boundary(
        condition=lcm.ref("income") < lcm.ref("cutoff"), kind="jump"
    )
    registry = collect_nbegm_metadata(functions=frozendict({**aliases, **pieces}))
    (piece_set,) = registry.piece_sets
    assert piece_set.predicate_name == "z"


def test_interval_sources_follow_budget_dependencies() -> None:
    """A shared schedule has one position at its first signature reference."""

    @lcm.piecewise_affine(
        output="tax",
        variable="income",
        breakpoints=(lcm.affine_breakpoint(threshold="limit", kind="jump"),),
    )
    def tax(*, income: FloatND, limit: FloatND) -> FloatND:
        return income - limit

    def net(*, tax: FloatND, subsidy: FloatND) -> FloatND:
        return subsidy - tax

    def resources(*, net: FloatND, tax: FloatND) -> FloatND:
        return net - tax

    entries = (
        ("subsidy", subsidy),
        ("tax", tax),
        ("net", net),
        ("resources", resources),
    )
    for sequence in (entries, entries[::-1]):
        pool = cast("EconFunctionsMapping", frozendict(sequence))
        recipe = build_nbegm_interval_recipe(
            budget_target="resources",
            declarations=pool,
            functions=pool,
            liquid_name="income",
            state_names=("income",),
            action_names=(),
        )
        assert recipe.source_identity == (
            ("tax", "income", "tax__limit", "jump", "above", None, None, None),
            ("subsidy", "income", "subsidy__cutoff", "jump", "above", None, None, None),
        )
