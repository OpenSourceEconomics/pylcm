"""Writing engine-generated functions back onto a regime that declares a household.

Regime building composes extra functions — case-piece outputs, margin
resources, derived categoricals — and hands the result back to the regime. It
reads that mapping from `decomposed_functions`, so a plain write-back into
`functions` would replace the author's declaration with what the declaration
was decomposed into, and the household would be gone. The write-back seam
keeps the declaration and overlays only what the engine actually added.
"""

from collections.abc import Mapping

import jax.numpy as jnp
import pytest

from lcm import (
    CollectiveUtility,
    DiscreteGrid,
    LinSpacedGrid,
    Regime,
    categorical,
    fixed_transition,
)
from lcm.exceptions import RegimeInitializationError
from lcm.regime import FunctionEntry
from lcm.typing import ContinuousState, DiscreteAction, FloatND, FunctionName, ScalarInt

_WEALTH = LinSpacedGrid(start=1.0, stop=3.0, n_points=3)


@categorical(ordered=True)
class Work:
    """The binary action of the miniature."""

    leisure: ScalarInt
    work: ScalarInt


def _u_f(*, wealth: ContinuousState, work: DiscreteAction) -> FloatND:
    """The first member's flow utility."""
    return jnp.log(wealth) - 0.1 * work


def _u_m(*, wealth: ContinuousState, work: DiscreteAction) -> FloatND:
    """The second member's flow utility."""
    return 0.5 * jnp.log(wealth) - 0.1 * work


def _other_u_m(*, wealth: ContinuousState, work: DiscreteAction) -> FloatND:
    """A different body for the second member."""
    return 0.9 * jnp.log(wealth) - 0.1 * work


def _resources(wealth: ContinuousState) -> FloatND:
    """A function regime building composes and hands back."""
    return 1.05 * wealth


def _couple(*, functions: Mapping[FunctionName, FunctionEntry]) -> Regime:
    """The collective regime of the miniature."""
    return Regime(
        states={"wealth": _WEALTH},
        state_transitions={"wealth": fixed_transition("wealth")},
        actions={"work": DiscreteGrid(category_class=Work)},
        functions=functions,
    )


def _declaring_regime() -> Regime:
    """A regime whose household is written as a `CollectiveUtility`."""
    return _couple(
        functions={
            "utility": CollectiveUtility(
                utilities={"m": _u_m, "f": _u_f}, tie_order=("f", "m")
            )
        }
    )


def test_the_declaration_survives_the_write_back() -> None:
    """What the author wrote is still there after the engine adds to it."""
    regime = _declaring_regime()
    engine_functions = {**regime.decomposed_functions, "resources": _resources}

    written = regime.with_engine_functions(engine_functions=engine_functions)

    assert written.functions["utility"] is regime.functions["utility"]


def test_an_engine_addition_reaches_the_decomposed_view() -> None:
    """The composed function is what the next stage reads off the regime."""
    regime = _declaring_regime()
    engine_functions = {**regime.decomposed_functions, "resources": _resources}

    written = regime.with_engine_functions(engine_functions=engine_functions)

    assert written.decomposed_functions["resources"] is _resources


def test_a_members_own_body_is_not_written_into_the_raw_slot() -> None:
    """A synthesized entry belongs to the declaration, not beside it."""
    regime = _declaring_regime()
    engine_functions = {**regime.decomposed_functions, "resources": _resources}

    written = regime.with_engine_functions(engine_functions=engine_functions)

    assert "utility_f" not in written.functions


def test_rewriting_a_members_body_is_refused() -> None:
    """A member's utility is hers to declare; the engine may not swap it."""
    regime = _declaring_regime()
    engine_functions = {**regime.decomposed_functions, "utility_m": _other_u_m}

    with pytest.raises(RegimeInitializationError, match="utility_m"):
        regime.with_engine_functions(engine_functions=engine_functions)


def test_replacing_the_declaration_itself_is_refused() -> None:
    """Handing back a plain `utility` would silently dissolve the household."""
    regime = _declaring_regime()
    engine_functions = {**regime.decomposed_functions, "utility": _u_f}

    with pytest.raises(RegimeInitializationError, match="utility"):
        regime.with_engine_functions(engine_functions=engine_functions)


def test_dropping_a_member_is_refused() -> None:
    """The write-back must reproduce what the regime decomposes to, in full."""
    regime = _declaring_regime()
    engine_functions = {
        name: func
        for name, func in regime.decomposed_functions.items()
        if name != "utility_m"
    }

    with pytest.raises(RegimeInitializationError, match="utility_m"):
        regime.with_engine_functions(engine_functions=engine_functions)


def test_a_delegated_body_may_be_updated_because_it_is_the_regimes_own() -> None:
    """A `None` member's body is the regime's own, so the engine may compose it."""
    regime = _couple(
        functions={
            "utility": CollectiveUtility(
                utilities={"m": None, "f": _u_f}, tie_order=("f", "m")
            ),
            "utility_m": _u_m,
        }
    )
    engine_functions = {**regime.decomposed_functions, "utility_m": _other_u_m}

    written = regime.with_engine_functions(engine_functions=engine_functions)

    assert written.decomposed_functions["utility_m"] is _other_u_m


def test_a_singleton_regime_is_written_back_wholesale() -> None:
    """With no declaration to protect, the engine mapping is the mapping."""
    regime = _couple(functions={"utility": _u_f, "helper": _resources})
    engine_functions = {"utility": _u_f, "resources": _resources}

    written = regime.with_engine_functions(engine_functions=engine_functions)

    assert dict(written.functions) == engine_functions


def _other_u_f(*, wealth: ContinuousState, work: DiscreteAction) -> FloatND:
    """A different body for the first member."""
    return 0.8 * jnp.log(wealth) - 0.1 * work


_OTHER_BODIES = {"utility_f": _other_u_f, "utility_m": _other_u_m}


@pytest.mark.parametrize(
    "names", [("utility_f", "utility_m"), ("utility_m", "utility_f")]
)
def test_rewriting_every_members_body_is_refused_at_once(
    names: tuple[str, str],
) -> None:
    """The refusal names each member whose body the engine mapping swaps."""
    regime = _declaring_regime()
    engine_functions = {
        **regime.decomposed_functions,
        **{name: _OTHER_BODIES[name] for name in names},
    }

    with pytest.raises(
        RegimeInitializationError, match=r"(?s)'utility_f'.*'utility_m'"
    ):
        regime.with_engine_functions(engine_functions=engine_functions)


@pytest.mark.parametrize(
    "names", [("utility_f", "utility_m"), ("utility_m", "utility_f")]
)
def test_every_member_declared_twice_is_refused_at_once(
    names: tuple[str, str],
) -> None:
    """The refusal names each member whose utility is also a plain function."""
    with pytest.raises(
        RegimeInitializationError, match=r"(?s)'utility_f'.*'utility_m'"
    ):
        _couple(
            functions={
                "utility": CollectiveUtility(
                    utilities={"m": _u_m, "f": _u_f}, tie_order=("f", "m")
                ),
                **{name: _OTHER_BODIES[name] for name in names},
            }
        )
