"""Explicit coordinates of admissible starting nodes."""

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Literal

from beartype import beartype

from _lcm.beartype_conf import MODEL_CONF
from _lcm.utils.containers import in_message_order
from _lcm.utils.error_messages import format_messages
from lcm.exceptions import ModelInitializationError, RegimeInitializationError
from lcm.transition import (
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
        listed = frozendict(
            {
                selector: (value,)
                if isinstance(value, str)
                else tuple(value)
                if isinstance(value, Sequence | AbstractSet)
                else ()
                for selector, value in selected.items()
            }
        )
        order = in_message_order(frozenset(selected))
        # Selector refusals first, then values without regime names.
        failures = tuple(
            failure
            for selector in order
            if (failure := _selector_failure(kind=kind, selector=selector)) is not None
        ) + tuple(
            (
                (
                    f"`InitialNodes.by_{kind}` requires nonempty regime names; "
                    f"got {selected[selector]!r}."
                ),
                None,
            )
            for selector in order
            if not listed[selector]
            or any(not isinstance(name, str) or not name for name in listed[selector])
        )
        if failures:
            causes = tuple(cause for _, cause in failures if cause is not None)
            raise ModelInitializationError(
                format_messages(tuple(message for message, _ in failures))
            ) from (causes[0] if causes else None)
        normalized = frozendict(
            {selector: tuple(sorted(set(names))) for selector, names in listed.items()}
        )
        object.__setattr__(self, "by_age", None)
        object.__setattr__(self, "by_period", None)
        object.__setattr__(self, f"by_{kind}", normalized)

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


def _selector_failure(
    *,
    kind: Literal["age", "period"],
    selector: _DeclaredSelector,
) -> tuple[str, RegimeInitializationError | None] | None:
    """Return the refusal of one `InitialNodes` selector and its cause, if any."""
    if kind == "age" and isinstance(selector, PeriodRange | Periods):
        return f"InitialNodes.by_age requires age selectors, not {selector!r}.", None
    try:
        if kind == "period":
            _fail_if_invalid_period_selector(selector)
        else:
            _fail_if_invalid_age_selector(selector)
    except RegimeInitializationError as error:
        return str(error), error
    return None


# A bare mapping is the short form of `InitialNodes(by_age=...)`.
type UserInitialNodes = (
    InitialNodes
    | Mapping[AgeSelector, RegimeName | Sequence[RegimeName] | AbstractSet[RegimeName]]
)

# One `initial_nodes` entry's coordinate selector.
type InitialSelector = AgeSelector | PeriodSelector


def initial_node_entries(
    *, initial_nodes: UserInitialNodes, kind: Literal["age", "period"] = "age"
) -> tuple[tuple[InitialSelector, tuple[RegimeName, ...]], ...]:
    """Normalize a `Model(initial_nodes=...)` declaration into frozen entries.

    `InitialNodes` explicitly names the model's age or period coordinate; a bare
    mapping means `InitialNodes(by_age=mapping)`. Each entry pairs a selector with
    the sorted, unique regime names it starts.
    """
    declared = (
        initial_nodes
        if isinstance(initial_nodes, InitialNodes)
        else InitialNodes(by_age=initial_nodes)
    )
    selected = declared.by_age if kind == "age" else declared.by_period
    if selected is None:
        raise ModelInitializationError(
            f"This model requires InitialNodes(by_{kind}=...)."
        )
    return tuple(selected.items())  # noqa: MOR002 - the user's declaration of initial nodes


def fail_if_initial_nodes_not_a_declaration(
    initial_nodes: object,  # noqa: PAN001 - any supplied value, refused unless declared
) -> None:
    """Refuse `initial_nodes` that is neither `InitialNodes` nor its short form.

    A bare mapping is checked as `InitialNodes(by_age=mapping)`, so that a
    malformed entry is refused with the message naming it, before the type check
    samples one entry.
    """
    if isinstance(initial_nodes, InitialNodes):
        return
    if not isinstance(initial_nodes, Mapping):
        raise ModelInitializationError(
            "`initial_nodes` takes `InitialNodes(by_age=...)` or "
            "`InitialNodes(by_period=...)`, or a mapping from age selectors to "
            "regime names as the short form of `InitialNodes(by_age=...)`, e.g. "
            f"`{{25: ('single', 'couple')}}`; got {initial_nodes!r}."
        )
    InitialNodes(by_age=initial_nodes)
