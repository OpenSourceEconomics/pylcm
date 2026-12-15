"""Infer which `Model(shocks=...)` groups a regime reads only as their draw.

A regime lists a group in `Regime(shocks=...)`. Reading a shock `x` means this
period's realization, known at the choice; reading `next_x` means the draw after
the choice. A group whose shocks the regime reads only as `next_x` is integrated
out: each shock becomes a fixed node set, and the solve sums the source's
continuation over its nodes with its weights. The nodes serve the solve's
integration only. Simulation draws each agent's value from the shock's
continuous law, since the draw enters only next period's state law and indexes
no policy read. The regime stores no axis for it.
"""

import inspect
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import ClassVar, Literal, cast

import jax.numpy as jnp

from _lcm.current_iid import _draw_base_value
from _lcm.processes import _IIDProcess
from _lcm.regime_building.broadcast import root_functions
from _lcm.regime_law import RegimeLaws
from _lcm.typing import PRNGKeyND
from _lcm.utils.containers import unique_in_order
from _lcm.utils.error_messages import format_messages
from lcm.exceptions import ModelInitializationError
from lcm.phased import Phased
from lcm.regime import Regime
from lcm.shocks import (
    Discrete,
    MonteCarlo,
    Product,
    QuasiMonteCarlo,
    ShockGroup,
    ShockGroupName,
    ShockName,
    Uniform,
    _Independence,
    _ordered_laws,
)
from lcm.typing import (
    Float1D,
    FloatND,
    FunctionName,
    RegimeName,
    ScalarFloat,
    UserFunction,
)

type PostDecisionShocks = frozendict[
    RegimeName, frozendict[ShockName, PostDecisionShock]
]


def lower_post_decision_shocks(
    *,
    regimes: frozendict[RegimeName, Regime],
    laws: RegimeLaws,
    groups: frozendict[ShockGroupName, ShockGroup],
) -> tuple[
    frozendict[RegimeName, Regime],
    PostDecisionShocks,
    frozendict[RegimeName, tuple[ShockName, ...]],
]:
    """Take every group a regime reads only as its draw out of `Regime.shocks`.

    Returns:
        Tuple of the regimes without their post-decision groups and, per regime that
        has any, the lowered shock nodes and declared draw order.

    Raises:
        ModelInitializationError: If a regime reads a group both as its value and
            as its draw, or a post-decision group is unusable: also read as a value
            in another regime, or not lowerable to one fixed node set per shock.

    Only `GridSearch` readers reach this lowering: a group any endogenous-grid
    regime reads was already moved onto its readers' states as node processes,
    which `split_post_decision_states` integrates out per solver.

    """
    post_decision_groups = frozendict(
        {
            name: _post_decision_groups(
                regime_name=name, regime=regime, laws=laws, groups=groups
            )
            for name, regime in regimes.items()
        }
    )
    _fail_if_groups_are_unusable(
        regimes=regimes, groups=groups, post_decision_groups=post_decision_groups
    )
    lowered = {
        group_name: _lower_group(group_name=group_name, group=groups[group_name])
        for names in post_decision_groups.values()
        for group_name in names
    }
    stripped = {
        name: regime.replace(
            shocks=_without(declared=regime.shocks, removed=post_decision_groups[name])
        )
        if post_decision_groups[name]
        else regime
        for name, regime in regimes.items()
    }
    return (
        frozendict(stripped),
        frozendict(
            {
                regime_name: frozendict(
                    {
                        shock: process
                        for group_name in names
                        for shock, process in lowered[group_name].items()
                    }
                )
                for regime_name, names in post_decision_groups.items()
                if names
            }
        ),
        frozendict(
            {
                name: tuple(shock for group in names for shock in groups[group].order)
                for name, names in post_decision_groups.items()
                if names
            }
        ),
    )


def _without(
    *, declared: tuple[ShockGroupName, ...], removed: tuple[ShockGroupName, ...]
) -> tuple[ShockGroupName, ...]:
    if isinstance(declared, Phased):
        return cast(  # noqa: IMM008 - Regime.shocks is typed a tuple but also holds a Phased pair
            "tuple[ShockGroupName, ...]",
            Phased(
                solve=_without(declared=declared.solve, removed=removed),
                simulate=_without(declared=declared.simulate, removed=removed),
            ),
        )
    return tuple(name for name in declared if name not in removed)


def _post_decision_groups(
    *,
    regime_name: RegimeName,
    regime: Regime,
    laws: RegimeLaws,
    groups: frozendict[ShockGroupName, ShockGroup],
) -> tuple[ShockGroupName, ...]:
    """Name the listed groups the regime reads as `next_<shock>` and never as a value.

    Raises:
        ModelInitializationError: If a group is read both ways.

    """
    names = (
        (*regime.shocks.solve, *regime.shocks.simulate)
        if isinstance(regime.shocks, Phased)
        else regime.shocks
    )
    listed = tuple(name for name in unique_in_order(names) if name in groups)
    if not listed:
        return ()
    reads: set[str] = set()
    for phase in ("solve", "simulate"):
        functions = _phase_functions(regime=regime, phase=phase)
        roots = dict(
            root_functions(
                regime_name=regime_name, regime=regime, laws=laws, phase=phase
            )
        ) | _law_roots(regime=regime, phase=phase)
        for root_name, root in roots.items():
            reads |= _reads(root_name=root_name, root=root, functions=functions)
    post_decision_groups: list[ShockGroupName] = []
    errors: list[str] = []
    for group_name in listed:
        group = groups[group_name]
        values = sorted(shock for shock in group.shocks if shock in reads)
        draws = sorted(
            f"next_{shock}" for shock in group.shocks if f"next_{shock}" in reads
        )
        if values and draws:
            errors.append(
                f"Regime '{regime_name}' reads {values} and {draws} of shock group "
                f"'{group_name}'. A group's value is integrated within the period "
                "it is realized in, so no later period can condition on the draw. "
                "To carry the realization into the next period, declare the shock "
                "as an IID process state, such as `NormalIIDProcess`, in "
                "`states=`; reading both its value and its draw keeps its axis."
            )
        elif draws:
            post_decision_groups.append(group_name)
    if errors:
        raise ModelInitializationError(format_messages(errors))
    return tuple(post_decision_groups)


def _law_roots(
    *, regime: Regime, phase: Literal["solve", "simulate"]
) -> frozendict[str, UserFunction]:
    """Key every law of motion the regime declares, toward any target."""
    roots: dict[str, UserFunction] = {}
    for state, raw in regime.state_transitions.items():
        entry = (
            (raw.solve if phase == "solve" else raw.simulate)
            if isinstance(raw, Phased)
            else raw
        )
        cells = entry.items() if isinstance(entry, Mapping) else (("", entry),)
        for target, cell in cells:
            law = (
                (cell.solve if phase == "solve" else cell.simulate)
                if isinstance(cell, Phased)
                else cell
            )
            if callable(law):
                roots[f"__law_{state}_{target}"] = cast("UserFunction", law)
    return frozendict(roots)


@dataclass(frozen=True, kw_only=True)
class PostDecisionShock(_IIDProcess):
    """One post-decision shock's physical nodes and weights, fixed at model build.

    The nodes and weights are the solve's integration rule. Simulation draws from
    the shock's law, mapped from one addressed base innovation per agent.
    """

    group: ShockGroup = field(compare=False)
    """One-shock group whose law maps a base draw to the physical value."""
    nodes: tuple[float, ...]
    """Physical values, in the group's node order."""
    weights: tuple[float, ...]
    """Integration weights, one per node, summing to one."""

    _NON_PARAM_FIELDS: ClassVar[frozenset[str]] = (
        _IIDProcess._NON_PARAM_FIELDS | {"group", "nodes", "weights"}  # noqa: SLF001
    )

    def compute_gridpoints(self, **kwargs: ScalarFloat) -> Float1D:  # noqa: ARG002
        return jnp.asarray(self.nodes)

    def compute_transition_probs(self, **kwargs: ScalarFloat) -> FloatND:  # noqa: ARG002
        return jnp.full(
            (self.n_points, self.n_points), fill_value=jnp.asarray(self.weights)
        )

    def draw_shock(
        self,
        *,
        params: frozendict[str, ScalarFloat],  # noqa: ARG002
        key: PRNGKeyND,
    ) -> ScalarFloat:
        ((name, law),) = _ordered_laws(group=self.group)
        base = _draw_base_value(key=key, uniform=isinstance(law, Uniform))
        realisation = self.group.transform(base_nodes=jnp.reshape(base, (1, 1)))
        return realisation.values[name][0]


def _fail_if_groups_are_unusable(
    *,
    regimes: frozendict[RegimeName, Regime],
    groups: frozendict[ShockGroupName, ShockGroup],
    post_decision_groups: frozendict[RegimeName, tuple[ShockGroupName, ...]],
) -> None:
    """Refuse a post-decision group read as a value in another regime, or without a
    fixed node set."""
    current = {
        name
        for regime_name, regime in regimes.items()
        for name in (
            (*regime.shocks.solve, *regime.shocks.simulate)
            if isinstance(regime.shocks, Phased)
            else regime.shocks
        )
        if name not in post_decision_groups[regime_name]
    }
    errors: list[str] = []
    for regime_name in regimes:
        for group_name in post_decision_groups[regime_name]:
            group = groups[group_name]
            if group_name in current:
                errors.append(
                    f"Shock group '{group_name}' is read only as its draw in regime "
                    f"'{regime_name}' and as its value in another regime. Declare a "
                    "separate group for each timing."
                )
            elif problem := _unlowerable(group):
                errors.append(
                    f"Shock group '{group_name}', read only as its draw in regime "
                    f"'{regime_name}', {problem}"
                )
    if errors:
        raise ModelInitializationError(format_messages(sorted(set(errors))))


def _unlowerable(group: ShockGroup) -> str | None:
    """Explain why a group has no single fixed node set per shock, else `None`."""
    laws = group.shocks.values()
    problems = (
        (
            any(isinstance(law, Discrete) for law in laws),
            "declares a discrete law; a post-decision shock must be continuous.",
        ),
        (
            any(
                not isinstance(getattr(law, item.name), float)
                for law in laws
                for item in fields(law)
            ),
            (
                "has a runtime or state-dependent law parameter; every "
                "post-decision law parameter must be a fixed number."
            ),
        ),
        (
            group.correlation is not _Independence.DEFAULT,
            "declares a correlation; post-decision shocks must be independent.",
        ),
        (
            isinstance(group.nodes, MonteCarlo | QuasiMonteCarlo),
            (
                "uses a sampled node rule, which differs by age; use a "
                "deterministic rule such as `GaussHermite`."
            ),
        ),
        (
            len(laws) > 1 and not isinstance(group.nodes, Product),
            "combines several shocks without a `Product` rule.",
        ),
    )
    return next((message for failed, message in problems if failed), None)


def _lower_group(
    *, group_name: ShockGroupName, group: ShockGroup
) -> frozendict[ShockName, PostDecisionShock]:
    """Realise each shock of an independent group on its own one-dimensional rule."""
    lowered: dict[ShockName, PostDecisionShock] = {}
    for shock, law in _ordered_laws(group=group):
        single = (
            group
            if len(group.shocks) == 1
            else ShockGroup(
                shocks={shock: law},
                nodes=Product(**{shock: cast("Product", group.nodes).rules[shock]}),
            )
        )
        realised = single.realise(
            nodes=single.resolve_nodes(group_name=group_name, age=0)
        )
        realised.raise_if_invalid()
        weights = tuple(float(w) for w in realised.weights)
        lowered[shock] = PostDecisionShock(
            group=single,
            n_points=len(weights),
            nodes=tuple(float(v) for v in realised.values[shock]),
            weights=weights,
        )
    return frozendict(lowered)


def _phase_functions(
    *, regime: Regime, phase: Literal["solve", "simulate"]
) -> frozendict[FunctionName, UserFunction]:
    return frozendict(
        {
            name: cast(
                "UserFunction",
                (func.solve if phase == "solve" else func.simulate)
                if isinstance(func, Phased)
                else func,
            )
            for name, func in regime.decomposed_functions.items()
        }
    )


def _reads(
    *,
    root_name: str,
    root: UserFunction,
    functions: frozendict[FunctionName, UserFunction],
) -> frozenset[str]:
    """Collect every argument name `root`'s closure through regime functions reads."""
    found: set[str] = set()
    frontier: list[UserFunction] = [root]
    visited = {root_name}
    while frontier:
        for arg in inspect.signature(frontier.pop()).parameters:
            found.add(arg)
            if arg in functions and arg not in visited:
                visited.add(arg)
                frontier.append(functions[arg])
    return frozenset(found)
