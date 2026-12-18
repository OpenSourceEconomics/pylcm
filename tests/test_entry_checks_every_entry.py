"""The entry layer checks every entry it is handed, not the one beartype samples."""

import re
from collections import UserList
from collections.abc import Mapping
from operator import attrgetter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import pytest

import lcm
from lcm import (
    ConsumptionSavingsRegime,
    DiscreteGrid,
    LinSpacedGrid,
    LiquidMargin,
    NestedConsumptionSavingsRegime,
    OuterContinuousMargin,
    Regime,
    categorical,
    characteristics,
    shocks,
)
from lcm.exceptions import (
    CategoricalDefinitionError,
    InvalidParamsError,
    RegimeInitializationError,
    ShockDeclarationError,
)
from lcm.params import as_leaf
from lcm.solvers import SolverExecutionCapabilities
from lcm.typing import ScalarInt, StateName


@categorical(ordered=False)
class _Status:
    a: ScalarInt
    b: ScalarInt


@categorical(ordered=False)
class _Health:
    good: ScalarInt
    bad: ScalarInt


class _Axes(NamedTuple):
    state: StateName


@pytest.mark.parametrize(
    ("data", "path"),
    [
        ({"ok": 1.0, "bad": "typo"}, "['bad']"),
        ({"ok": 1.0, "bad": None}, "['bad']"),
        ((1.0, None), "[1]"),
        ([1.0, "typo"], "[1]"),
    ],
    ids=["mapping-str", "mapping-none", "tuple-none", "list-str"],
)
def test_as_leaf_refuses_an_entry_outside_the_leaf_types_naming_its_path(
    *,
    data: dict[str, float | str | None] | tuple[float | None, ...] | list[float | str],
    path: str,
) -> None:
    """A wrong entry is refused wherever it sits, with its key or position."""
    expected = re.escape(f"as_leaf(data=...){path}")
    with pytest.raises(InvalidParamsError, match=expected):
        as_leaf(data=data)  # ty: ignore[no-matching-overload]


def _public_regime_classes() -> tuple[type[Regime], ...]:
    return tuple(
        value
        for name in lcm.__all__
        if isinstance(value := getattr(lcm, name), type) and issubclass(value, Regime)
    )


_LIQUID = LiquidMargin(
    state="wealth", action="c", resources="wealth", post_decision_state="savings"
)
_OUTER = OuterContinuousMargin(
    state="durable",
    action="d",
    post_decision_state="durable_after",
    no_adjustment="keep",
)


def _regime_of_kind(
    *, cls: type[Regime], derived_categoricals: Mapping[str, DiscreteGrid]
) -> Regime:
    """Build a regime of kind `cls`, with what that kind needs beside its slots."""
    if cls is NestedConsumptionSavingsRegime:
        return NestedConsumptionSavingsRegime(
            liquid=_LIQUID,
            outer_continuous=_OUTER,
            derived_categoricals=derived_categoricals,
        )
    if cls is ConsumptionSavingsRegime:
        return ConsumptionSavingsRegime(
            liquid=_LIQUID, derived_categoricals=derived_categoricals
        )
    return cls(derived_categoricals=derived_categoricals)


def test_every_public_regime_class_is_covered_here() -> None:
    """A new public regime class must join the entry check below."""
    assert set(_public_regime_classes()) == {
        Regime,
        ConsumptionSavingsRegime,
        NestedConsumptionSavingsRegime,
    }


@pytest.mark.parametrize("cls", _public_regime_classes(), ids=attrgetter("__name__"))
@pytest.mark.parametrize("bad_first", [True, False], ids=["bad-first", "bad-second"])
def test_every_public_regime_class_checks_every_slot_entry(
    *, cls: type[Regime], bad_first: bool
) -> None:
    """No regime kind skips the check, and its message does not depend on order."""
    entries = (
        ("h", DiscreteGrid(category_class=_Health)),
        ("k", LinSpacedGrid(start=0.0, stop=1.0, n_points=2)),
    )
    with pytest.raises(
        RegimeInitializationError, match=r"derived_categoricals\['k'\] is LinSpacedGrid"
    ):
        _regime_of_kind(
            cls=cls,
            derived_categoricals=dict(entries[::-1] if bad_first else entries),  # ty: ignore[invalid-argument-type]
        )


def test_pairs_row_with_a_repeated_key_is_refused_naming_its_category() -> None:
    """A row given as pairs could drop a repeated key; a row must be a mapping."""
    with pytest.raises(CategoricalDefinitionError, match=r"\['b'\]"):
        characteristics(
            category_class=_Status,
            by_category={"a": {"x": 0}, "b": (("x", 1), ("x", 2))},  # ty: ignore[invalid-argument-type]
        )


def test_named_tuple_of_axes_is_stored_as_a_plain_tuple() -> None:
    """A tuple subclass is a tuple; the record keeps a plain one."""
    capabilities = SolverExecutionCapabilities(
        required_declaration="Regime",
        problem_shape="Discrete",
        prerequisites="Grid",
        main_tradeoff="Memory",
        reduced_axes=_Axes(state="asset"),
    )
    assert (type(capabilities.reduced_axes), capabilities.reduced_axes) == (
        tuple,
        ("asset",),
    )


def _eps_group() -> shocks.ShockGroup:
    return shocks.ShockGroup(
        shocks={"eps": shocks.Normal()},
        nodes=shocks.Product(eps=shocks.GaussHermite(2)),
    )


def test_shock_parameters_are_checked_whatever_their_order() -> None:
    """A list-valued parameter is refused, the same way in either key order."""
    entries = (("eps__mu", 0.0), ("eps__sigma", [2.0, 3.0]))
    messages = []
    for ordered in (entries, entries[::-1]):
        with pytest.raises(ShockDeclarationError) as error:
            _eps_group().transform(
                base_nodes=jnp.asarray([[1.0], [2.0]]),
                params=dict(ordered),  # ty: ignore[invalid-argument-type]
            )
        messages.append(str(error.value))
    assert messages[0] == messages[1]
    assert "['eps__sigma']" in messages[0]


@pytest.mark.parametrize("position", [0, 1])
def test_as_leaf_checks_every_position_of_a_user_sequence(position: int) -> None:
    """An invalid entry of a sequence is reported at its own position."""
    values: UserList[float | None] = UserList([2.0, 3.0])
    values[position] = None
    with pytest.raises(
        InvalidParamsError, match=re.escape(f"as_leaf(data=...)[{position}]")
    ):
        as_leaf(values)  # ty: ignore[no-matching-overload]


def test_as_leaf_captures_a_user_sequence_before_the_caller_edits_it() -> None:
    values = UserList([2.0, 3.0])
    stored = as_leaf(values)
    values[0] = 8.0
    assert stored.data == (2.0, 3.0)


def test_as_leaf_checks_nested_leaves_after_jax_reconstruction() -> None:
    """JAX may supply opaque children, but parameters may not contain them."""
    nested = as_leaf({"rate": as_leaf((2.0, 3.0))})
    structure = jax.tree.structure(nested)
    rebuilt = jax.tree.unflatten(structure, [2.0, object()])
    with pytest.raises(
        InvalidParamsError, match=re.escape("as_leaf(data=...)[0]['rate'][1]")
    ):
        as_leaf(UserList([rebuilt]))


def test_as_leaf_accepts_valid_nested_leaves_after_jax_reconstruction() -> None:
    nested = as_leaf({"rate": as_leaf((2.0, 3.0))})
    rebuilt = jax.tree.unflatten(jax.tree.structure(nested), [4.0, 5.0])
    assert jax.tree.leaves(as_leaf(UserList([rebuilt]))) == [4.0, 5.0]
