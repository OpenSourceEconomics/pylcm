"""Explicit coordinates of admissible starting nodes."""

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from beartype import beartype

from _lcm.beartype_conf import MODEL_CONF
from lcm.exceptions import ModelInitializationError, RegimeInitializationError
from lcm.transition import (
    AgeRange,
    AgeSelector,
    PeriodRange,
    Periods,
    PeriodSelector,
    _DeclaredSelector,
    _fail_if_invalid_age_selector,
    _fail_if_invalid_period_selector,
)
from lcm.typing import RegimeName, UserAge


@dataclass(frozen=True, init=False)
class InitialNodes:
    """Declare admissible starts using exactly one named coordinate mapping.

    `by_age` or `by_period` maps selectors to one regime name or a nonempty
    sequence or set of names. Containers are copied and frozen. The model unions
    overlapping selectors and publishes exact coordinates with unique regime
    tuples. Clock compatibility, grid membership and regime existence are checked
    when the model is built. These declarations carry no population weights.
    """

    by_age: frozendict[AgeSelector, tuple[RegimeName, ...]] | None = None
    """Age selectors and sorted, unique regime names; absent in period mode."""

    by_period: (
        frozendict[
            int | tuple[int, ...] | range | PeriodRange | Periods,
            tuple[RegimeName, ...],
        ]
        | None
    ) = None
    """Period selectors and sorted, unique regime names; absent in age mode."""

    @beartype(conf=MODEL_CONF)
    def __init__[K: _DeclaredSelector](
        self,
        *,
        by_age: Mapping[K, str | Sequence[str] | AbstractSet[str]] | None = None,
        by_period: Mapping[K, str | Sequence[str] | AbstractSet[str]] | None = None,
    ) -> None:
        if (by_age is None) == (by_period is None):
            raise ModelInitializationError(
                "InitialNodes requires exactly one of by_age and by_period."
            )
        kind = "age" if by_age is not None else "period"
        selected = by_age if by_age is not None else by_period
        if not selected:
            raise ModelInitializationError(
                f"`InitialNodes.by_{kind}` must be nonempty."
            )
        normalized: dict[K, tuple[RegimeName, ...]] = {}
        for selector, value in selected.items():
            if kind == "age" and isinstance(selector, PeriodRange | Periods):
                raise ModelInitializationError(
                    "InitialNodes.by_age requires age selectors."
                )
            try:
                if kind == "period":
                    _fail_if_invalid_period_selector(selector)
                else:
                    _fail_if_invalid_age_selector(selector)
            except RegimeInitializationError as error:
                raise ModelInitializationError(str(error)) from error
            names = (
                (value,)
                if isinstance(value, str)
                else tuple(value)
                if isinstance(value, Sequence | AbstractSet)
                else ()
            )
            if not names or any(
                not isinstance(name, str) or not name for name in names
            ):
                raise ModelInitializationError(
                    f"`InitialNodes.by_{kind}` requires nonempty regime names; "
                    f"got {value!r}."
                )
            normalized[selector] = tuple(sorted(set(names)))
        object.__setattr__(self, "by_age", None)
        object.__setattr__(self, "by_period", None)
        object.__setattr__(self, f"by_{kind}", frozendict(normalized))

    @classmethod
    def _from_pairs(
        cls,
        *,
        pairs: frozenset[tuple[UserAge, RegimeName]],
        kind: Literal["age", "period"],
    ) -> InitialNodes:
        """Group resolved pairs by exact coordinate for publication or restoration."""
        names_by_coordinate: dict[UserAge, list[RegimeName]] = {}
        for coordinate, name in sorted(pairs):
            names_by_coordinate.setdefault(coordinate, []).append(name)
        if kind == "age":
            return cls(by_age=names_by_coordinate)
        return cls(by_period=names_by_coordinate)


if TYPE_CHECKING:
    type UserInitialNodes = (
        InitialNodes
        | Sequence[tuple[UserAge | float, RegimeName]]
        | AbstractSet[tuple[UserAge | float, RegimeName]]
        | Mapping[AgeSelector, RegimeName | Sequence[RegimeName]]
    )
else:
    # The runtime check admits any start coordinate and selector, so that the
    # model refuses a malformed age naming it rather than with a type violation.
    type UserInitialNodes = (
        InitialNodes
        | Sequence[tuple[object, RegimeName]]
        | AbstractSet[tuple[object, RegimeName]]
        | Mapping[object, RegimeName | Sequence[RegimeName]]
    )

if TYPE_CHECKING:
    # One `initial_nodes` entry's coordinate selector, and one legacy exact pair.
    type InitialSelector = AgeSelector | PeriodSelector
    type _InitialPair = tuple[UserAge | float, RegimeName]
    # One entry's regime names as the user declares them: public vocabulary.
    type DeclaredRegimeNames = RegimeName | Sequence[RegimeName]
else:
    # A malformed `initial_nodes` entry reaches the normalizers, whose checks
    # refuse it with a model error naming it rather than a type violation.
    type InitialSelector = object
    type _InitialPair = object
    type DeclaredRegimeNames = object


_INITIAL_NODE_ARITY = 2


def initial_node_entries(
    *, initial_nodes: UserInitialNodes, kind: str = "age"
) -> tuple[tuple[InitialSelector, tuple[RegimeName, ...]], ...]:
    """Normalize a `Model(initial_nodes=...)` declaration into frozen entries.

    `InitialNodes` explicitly names the model's age or period coordinate. Legacy
    exact pairs and bare selector mappings remain age-only inputs. Each entry
    pairs a selector with the regime names it starts, as a tuple.
    """
    return tuple(
        (selector, _entry_names(value))
        for selector, value in _declared_entries(initial_nodes=initial_nodes, kind=kind)
    )


def _declared_entries(
    *, initial_nodes: UserInitialNodes, kind: str
) -> tuple[tuple[InitialSelector, DeclaredRegimeNames], ...]:
    """Read exact-pair or selector-mapping entries as the user declared them.

    Each entry's regime names are returned as declared, for `_entry_names` to
    check.
    """
    if isinstance(initial_nodes, InitialNodes):
        selected = initial_nodes.by_age if kind == "age" else initial_nodes.by_period
        if selected is None:
            raise ModelInitializationError(
                f"This model requires InitialNodes(by_{kind}=...)."
            )
        return tuple(selected.items())  # noqa: MOR002 - the user's declaration of initial nodes
    if kind == "period":
        raise ModelInitializationError(
            "Period models require InitialNodes(by_period=...)."
        )
    if isinstance(initial_nodes, Sequence | AbstractSet) and not isinstance(
        initial_nodes, str
    ):
        if not initial_nodes:
            raise ModelInitializationError(
                "`initial_nodes` must name at least one starting pair."
            )
        entries = tuple(_initial_node_pair(pair) for pair in initial_nodes)
    elif isinstance(initial_nodes, Mapping) and initial_nodes:
        entries = tuple(initial_nodes.items())  # noqa: MOR002 - the user's declaration of initial nodes
        if any(isinstance(selector, PeriodRange | Periods) for selector, _ in entries):
            raise ModelInitializationError(
                "Age initial-node mappings cannot use period selectors."
            )
    else:
        raise ModelInitializationError(
            "`initial_nodes` must be a nonempty mapping from age selectors to "
            f"regime names, e.g. `{{25: ('single', 'couple')}}`; got "
            f"{initial_nodes!r}."
        )
    return entries


def _initial_node_pair(pair: _InitialPair) -> tuple[InitialSelector, RegimeName]:
    """Normalize one legacy exact age pair."""
    if (
        not isinstance(pair, Sequence)
        or isinstance(pair, str)
        or len(pair) != _INITIAL_NODE_ARITY
    ):
        raise ModelInitializationError(
            f"`initial_nodes` must contain (age, regime) pairs; got {pair!r}."
        )
    age, name = pair
    if isinstance(age, AgeRange | PeriodRange | Periods | tuple | range):
        raise ModelInitializationError(
            f"`initial_nodes` pairs require an exact age; got {age!r}."
        )
    if not isinstance(name, str):
        raise ModelInitializationError(
            f"`initial_nodes` pair must name one regime; got {pair!r}."
        )
    return age, name


def _entry_names(value: DeclaredRegimeNames) -> tuple[str, ...]:
    """Check one entry's regime names as declared and return them as a tuple."""
    if isinstance(value, str):
        return (value,)
    if (
        isinstance(value, Sequence)
        and value
        and all(isinstance(name, str) for name in value)
    ):
        return tuple(value)
    raise ModelInitializationError(
        "`initial_nodes` names regimes by a name or a nonempty sequence of "
        f"names; got {value!r}."
    )
