"""Which regimes the front end lowers: the whitelist of fields, grids and constructs.

`unsupported` names the first construct a regime uses that the IR cannot represent;
`aggregation` reads the regime's aggregator and certainty equivalent.
"""

import dataclasses
from collections.abc import Callable, Iterator, Mapping
from typing import cast

from _lcm.bellman_compiler.frontend.context import (
    Declaration,
    ModelContext,
    NotRepresentable,
)
from _lcm.bellman_compiler.ir.graph import carries_member_axis
from _lcm.certainty_equivalent import CertaintyEquivalent, aggregates_nonlinearly
from _lcm.solution.grid_search import GridSearch
from _lcm.utils.containers import in_message_order
from lcm import Decoupled, LinearExpectation, Phased, Regime
from lcm.grids import (
    ConditionalAction,
    DiscreteGrid,
    IrregSpacedGrid,
    LinSpacedGrid,
    LogSpacedGrid,
    PiecewiseLinSpacedGrid,
    PiecewiseLogSpacedGrid,
)
from lcm.koopmans_aggregation import LinearAggregator
from lcm.processes import (
    LogNormalIIDProcess,
    NormalIIDProcess,
    NormalMixtureIIDProcess,
    RouwenhorstAR1Process,
    TauchenAR1Process,
    TauchenNormalMixtureAR1Process,
    UniformIIDProcess,
)
from lcm.taste_shocks import ExtremeValueTasteShocks
from lcm.transition import AgeSpecializedGrid, JointTransition
from lcm.typing import (
    FloatND,
)

# Regime fields the IR understands. Every other field must hold its default.
_DEFAULT_FIELDS = frozendict(
    {
        "taste_shocks": "EV1 taste shocks",
        "koopmans_aggregator": "a Koopmans aggregator",
        "certainty_equivalent": "a certainty equivalent",
        "shocks": "current-period shocks (ShockGroup)",
        "composition_action": "a composition action",
    }
)

# Regime fields the IR reads. A field pylcm adds or renames is refused, not ignored.
_LOWERED_FIELDS = frozenset(
    {
        "state_order",
        "action_order",
        "constraint_order",
        "states",
        "joint_transitions",
        "state_transitions",
        "actions",
        "functions",
        "constraints",
        "output_only_functions",
        "derived_categoricals",
        "solver",
        "description",
        "members",
        "pareto_objective",
    }
)

# Grids and processes lowered natively; anything else is refused.
_NATIVE_GRIDS = (
    DiscreteGrid,
    LinSpacedGrid,
    LogSpacedGrid,
    IrregSpacedGrid,
    PiecewiseLinSpacedGrid,
    PiecewiseLogSpacedGrid,
    RouwenhorstAR1Process,
    TauchenAR1Process,
    TauchenNormalMixtureAR1Process,
    UniformIIDProcess,
    NormalIIDProcess,
    LogNormalIIDProcess,
    NormalMixtureIIDProcess,
)


def aggregation(
    ctx: ModelContext,
) -> tuple[tuple[Callable[..., FloatND], ...], CertaintyEquivalent | None]:
    """Return the regime's Koopmans aggregators in the solve, and its nonlinear CE.

    One aggregator chooses the actions and is stored; a `Decoupled` declaration has
    two, the objective first. The certainty equivalent is None when it is the linear
    expectation. A field the regime leaves unset takes the model's.
    """
    user = ctx.user
    value = (
        user.get_koopmans_aggregator(phase="solve")
        or ctx.aggregator
        or LinearAggregator()
    )
    objective = user.get_objective_aggregator(phase="solve")
    ce = user.certainty_equivalent or ctx.certainty_equivalent
    # A subclass that inherits both reductions is the linear expectation; one that
    # restates either keeps its certainty equivalent and the joint lottery.
    if isinstance(ce, LinearExpectation) and not aggregates_nonlinearly(ce):
        ce = None
    if isinstance(value, Mapping) or isinstance(ce, Mapping):
        msg = f"{ctx.regime}: per-member aggregators (one value per member)"
        raise NotRepresentable(msg)
    declared = (value,) if objective is None else (objective, value)
    # a user aggregator returns its value as an array
    return tuple(cast("Callable[..., FloatND]", agg) for agg in declared), ce


def _leaves(declaration: Declaration) -> Iterator[Declaration]:
    """Yield a declaration and what it wraps: per-target dicts and phase variants."""
    yield declaration
    if isinstance(declaration, Mapping):
        for key in in_message_order(frozenset(declaration)):
            yield from _leaves(declaration[key])
    if isinstance(declaration, Phased):
        yield from _leaves(declaration.solve)
        yield from _leaves(declaration.simulate)


def _unphased(declaration: Declaration) -> Declaration:
    return declaration.solve if isinstance(declaration, Phased) else declaration


def unsupported(user: Regime) -> str | None:
    """Return why the IR cannot represent a user regime, or None.

    A whitelist, not a blacklist: a construct the IR does not know is refused.
    Every reason is named, in message order, so the refusal does not depend on the
    order in which the regime declares its parts.
    """
    if type(user) is not Regime:
        return f"is a {type(user).__name__}, not a plain Regime"
    reasons = _unsupported_reasons(user)
    return "; ".join(in_message_order(reasons)) if reasons else None


def _unsupported_reasons(user: Regime) -> tuple[str, ...]:  # noqa: C901, PLR0912 - one refusal per construct
    reasons = []
    if not isinstance(user.solver, GridSearch):
        reasons.append(f"uses solver {type(user.solver).__name__}")
    for f in dataclasses.fields(user):
        if f.name in _LOWERED_FIELDS or f.name in _DEFAULT_FIELDS:
            continue
        default = (
            f.default_factory()
            if f.default_factory is not dataclasses.MISSING
            else f.default
        )
        if getattr(user, f.name) != default:
            reasons.append(f"declares {f.name!r}, a Regime field the IR does not know")
    for name in in_message_order(_DEFAULT_FIELDS):
        what = _DEFAULT_FIELDS[name]
        value = getattr(user, name)
        if name == "koopmans_aggregator":
            # one function of utility and continuation, or two (`Decoupled`); a
            # `Phased` one is read for the solve
            if isinstance(value, Mapping):
                reasons.append("declares a Koopmans aggregator per member")
            elif isinstance(value, Decoupled) and carries_member_axis(user.members):
                reasons.append("declares a Decoupled aggregator for several members")
            continue
        if name == "certainty_equivalent" and isinstance(value, CertaintyEquivalent):
            continue
        if name == "taste_shocks" and isinstance(value, ExtremeValueTasteShocks):
            continue  # lowered: log-sum-exp over the discrete actions
        if name == "shocks":
            continue  # current-period shocks: a fed draw summed outside the actions
        if name == "composition_action":
            # solved by the composition kernel, which refuses what it does not
            # lower (`composition.unsupported_composition`); this regime's IR is
            # its ordinary problem, without the composition action
            continue
        if value is not None and not (hasattr(value, "__len__") and len(value) == 0):
            shown = (
                f"{what} ({type(value).__name__})"
                if name == "certainty_equivalent"
                else what
            )
            reasons.append(f"declares {shown}; the IR has no factor for it yet")
    variables = frozendict({**user.states, **user.actions})
    for name in in_message_order(variables):
        declared = variables[name]
        if isinstance(declared, Phased) and callable(declared.solve):
            continue  # a carried state: a derived function in the solve, no grid axis
        grid = _unphased(declared)  # the solve uses the solve-phase grid
        if name in user.actions and isinstance(grid, ConditionalAction):
            # pylcm pins the action where it is inactive with a constraint of the
            # finalized regime, which is lowered like any other; the nodes are the
            # wrapped grid's
            grid = grid.grid
        if isinstance(grid, AgeSpecializedGrid):
            continue  # built per period group; the built grid must be a native type
        if not isinstance(grid, _NATIVE_GRIDS):
            reasons.append(f"{name!r} is a {type(grid).__name__}")
        elif getattr(grid, "off_grid", "extrapolate") == "raise" and not hasattr(
            grid, "compute_transition_probs"
        ):
            reasons.append(
                f"{name!r} declares off_grid='raise' (needs GridSearch's landing "
                "counts)"
            )
    # laws and functions are read from pylcm's finalized regime (pieces composed,
    # per-target laws resolved); refuse only the forms whose semantics the IR lacks
    for kind, declarations in (
        ("law of motion of", user.state_transitions),
        ("function", user.functions),
    ):
        for name in sorted(declarations):
            reasons.extend(
                f"{kind} {name!r} is a {type(leaf).__name__}"
                for leaf in _leaves(declarations[name])
                if isinstance(leaf, JointTransition)
            )
    return tuple(reasons)
