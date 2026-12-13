"""The `Decoupled` declaration for the Koopmans aggregator slot.

A thin leaf module, like `lcm.phased`: the class definition only, so the
user-facing `Regime`, the regime validators and the regime-building code can
all import it without an import cycle.
"""

import itertools
from collections.abc import Mapping
from typing import Final, Literal

from beartype import beartype

from _lcm.beartype_conf import REGIME_CONF
from lcm.exceptions import RegimeInitializationError
from lcm.phased import Phased
from lcm.typing import UserFunction


class Decoupled:
    """Choose actions with one aggregator and store the value of another.

    Pass it as a regime's `koopmans_aggregator`. Both functions take the
    Koopmans aggregator's arguments, `W(utility, CE, ...)`, and see the same
    period utility and certainty-equivalent continuation:

    - `objective` ranks the actions: the action taken maximizes it over the
      feasible set, or, with taste shocks, it sets the choice probabilities.
      It may be `Phased`, so the solve and simulation can choose differently.
    - `value` is stored at the chosen action and passed back; simulation and
      policy lookup publish it. With taste shocks the stored value is its
      expectation at the noisy choice, including the chosen action's shock.

    Quasi-hyperbolic (naive, sophisticated and partially naive) agents are the
    leading use; `docs/methods/preferences.md` states the recipe and its
    caveats, and the beta-delta explanation notebook works it through.
    """

    __slots__ = ("_objective", "_value")

    @beartype(conf=REGIME_CONF)
    def __init__(
        self,
        *,
        objective: UserFunction | Phased[UserFunction, UserFunction],
        value: UserFunction,
    ) -> None:
        _fail_if_an_objective_variant_is_not_an_aggregator(objective=objective)
        self._objective: Final[UserFunction | Phased[UserFunction, UserFunction]] = (
            objective
        )
        self._value: Final[UserFunction] = value

    @property
    def objective(self) -> UserFunction | Phased[UserFunction, UserFunction]:
        """The declaration used to rank actions."""
        return self._objective

    @property
    def value(self) -> UserFunction:
        """The aggregator whose value is stored at the chosen action."""
        return self._value

    def __repr__(self) -> str:
        return f"Decoupled(objective={self.objective!r}, value={self.value!r})"


def _fail_if_an_objective_variant_is_not_an_aggregator(
    *, objective: UserFunction | Phased[UserFunction, UserFunction]
) -> None:
    """Refuse a `Phased` objective whose variants are not plain aggregators."""
    if isinstance(objective, Phased) and any(
        isinstance(variant, Decoupled) or not callable(variant)
        for variant in (objective.solve, objective.simulate)
    ):
        msg = "`Decoupled(objective=Phased(...))` needs an aggregator for each phase."
        raise RegimeInitializationError(msg)


type KoopmansDeclaration = (
    UserFunction
    | Phased[UserFunction, UserFunction]
    | Decoupled
    | Mapping[str, UserFunction | Phased[UserFunction, UserFunction]]
    | None
)


def resolve_koopmans_aggregator(
    *, declaration: KoopmansDeclaration, phase: Literal["solve", "simulate"]
) -> tuple[UserFunction | frozendict[str, UserFunction] | None, UserFunction | None]:
    """Return the value aggregator and the objective aggregator one phase runs.

    The objective aggregator is `None` unless the slot declares a
    `Decoupled`; then the value aggregator also chooses.

    Args:
        declaration: The regime's `koopmans_aggregator` slot.
        phase: Which variant a `Phased` part resolves to.

    Returns:
        The value aggregator — each member's, by member name, when the slot is
        keyed by member — or `None` when the slot is empty, and the objective
        aggregator, or `None`.

    """
    if isinstance(declaration, Decoupled):
        return declaration.value, _phase_variant(
            value=declaration.objective, phase=phase
        )
    if declaration is None:
        return None, None
    if isinstance(declaration, Mapping):
        return frozendict(
            {
                member: _phase_variant(value=value, phase=phase)
                for member, value in declaration.items()
            }
        ), None
    return _phase_variant(value=declaration, phase=phase), None


def koopmans_aggregator_variants(
    *,
    declaration: KoopmansDeclaration,
    members: tuple[str, ...],
    phase: Literal["solve", "simulate"] | None = None,
) -> tuple[UserFunction, ...]:
    """Return every aggregator the slot runs, in one phase or in both.

    Each callable appears once, in the order value, solve objective, simulate
    objective, so a consumer that resolves a parameter by the first variant
    declaring it reads the value aggregator first.

    Args:
        declaration: The regime's `koopmans_aggregator` slot.
        members: The regime layout for a member-specific declaration.
        phase: Restrict to the variants this phase runs; `None` for both.

    Returns:
        Tuple of the distinct aggregators.

    """
    phases: tuple[Literal["solve", "simulate"], ...] = (
        ("solve", "simulate") if phase is None else (phase,)
    )
    found: list[UserFunction] = []
    for current in phases:
        value, objective = resolve_koopmans_aggregator(
            declaration=declaration, phase=current
        )
        values = (
            tuple(value[name] for name in members)
            if isinstance(value, Mapping)
            else (value,)
        )
        for func in itertools.chain(values, (objective,)):
            if func is not None and all(func is not prior for prior in found):
                found.append(func)
    return tuple(found)


def _phase_variant(
    *,
    value: UserFunction | Phased[UserFunction, UserFunction],
    phase: Literal["solve", "simulate"],
) -> UserFunction:
    if isinstance(value, Phased):
        return value.solve if phase == "solve" else value.simulate
    return value
