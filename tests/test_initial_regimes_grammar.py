"""Required `initial_nodes`, keyword-only declarations, and `ByAge` availability."""

import inspect
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from typing import TypedDict, Unpack

import jax.numpy as jnp
import pytest

import lcm
from lcm import (
    AgeGrid,
    AgeRange,
    ByAge,
    DeterministicTransition,
    LinSpacedGrid,
    Model,
    StochasticTransition,
    Transition,
    categorical,
)
from lcm.exceptions import ModelInitializationError
from lcm.initial_nodes import UserInitialNodes
from lcm.regime import Regime
from lcm.transition import AgeCaseLaw, AgeSelector
from lcm.typing import (
    ContinuousState,
    FloatND,
    RegimeName,
    ScalarInt,
    UserAge,
    UserFunction,
)

AGES = AgeGrid(start=25, inclusive_stop=75, step="10Y")


@categorical(ordered=False)
class RegimeId:
    working: ScalarInt
    retirement: ScalarInt
    dead: ScalarInt


def _utility(*, wealth: ContinuousState) -> FloatND:
    return wealth


def _keep_wealth(wealth: ContinuousState) -> ContinuousState:
    return wealth


def _zero_utility() -> float:
    return 0.0


def _regime() -> Regime:
    return Regime(
        states={"wealth": LinSpacedGrid(start=0, stop=100, n_points=3)},
        state_transitions={"wealth": _keep_wealth},
        functions={"utility": _utility},
    )


def _stay() -> FloatND:
    return jnp.asarray(0.9)


def _die() -> FloatND:
    return jnp.asarray(0.1)


EDGES = {
    "working": Transition(
        targets={"working": (25, 35, 45), "dead": (25, 35, 45), "retirement": 55},
        law=ByAge.until(
            stop_age_exclusive=65,
            law={
                "working": StochasticTransition(func=_stay),
                "dead": StochasticTransition(func=_die),
            },
            then="retirement",
        ),
    ),
    "retirement": {"dead": 65},
}


def _regimes() -> dict[RegimeName, Regime]:
    return {
        "working": _regime(),
        "retirement": _regime(),
        "dead": Regime(functions={"utility": _zero_utility}),
    }


type InitialNodesFixture = (
    UserInitialNodes
    | str
    | tuple[str, ...]
    | Mapping[str, RegimeName]
    | tuple[tuple[int, RegimeName], ...]
    | frozenset[tuple[int, RegimeName]]
    | None
)


class ModelRootKwargs(TypedDict, total=False):
    initial_nodes: InitialNodesFixture


def _model(**kwargs: Unpack[ModelRootKwargs]) -> Model:
    return Model(
        regimes=_regimes(),
        ages=AGES,
        regime_id_class=RegimeId,
        edges=EDGES,
        **kwargs,  # ty: ignore[invalid-argument-type] - Malformed starts exercise Model validation.
    )


def test_model_without_initial_nodes_is_a_signature_error() -> None:
    """`initial_nodes` is a required keyword with no default."""
    with pytest.raises(TypeError, match="initial_nodes"):
        _model()


def test_model_initial_nodes_has_no_default() -> None:
    """The signature itself carries no fallback root universe."""
    parameter = inspect.signature(Model.__init__).parameters["initial_nodes"]
    assert parameter.default is inspect.Parameter.empty


@pytest.mark.parametrize(
    ("initial_nodes", "match"),
    [
        ({}, r"^`InitialNodes.by_age` must be nonempty\.$"),
        ({25: ()}, r"requires nonempty regime names; got \(\)\.$"),
        ({25: "unknown"}, r"names unknown regime\(s\) \['unknown'\]"),
    ],
    ids=["empty", "empty-rule", "unknown"],
)
def test_model_rejects_malformed_initial_nodes(
    *, initial_nodes: InitialNodesFixture, match: str
) -> None:
    """Empty and unknown-name roots fail at construction."""
    with pytest.raises(ModelInitializationError, match=match):
        _model(initial_nodes=initial_nodes)


@pytest.mark.parametrize(
    ("initial_nodes", "match"),
    [
        ({61: "working"}, r"^Age 61 in selector 61 is not an age of the model"),
        ({"25": "working"}, r"^Age selector '25' must name numeric ages"),
    ],
    ids=["off-grid", "string-age"],
)
def test_model_rejects_malformed_root_ages(
    *, initial_nodes: InitialNodesFixture, match: str
) -> None:
    """Root ages are exact grid coordinates; nothing is rounded onto the clock."""
    with pytest.raises(ModelInitializationError, match=match):
        _model(initial_nodes=initial_nodes)


@pytest.mark.parametrize(
    ("initial_nodes", "expected"),
    [
        ({25: "working"}, frozenset({(25, "working")})),
        (
            {
                (25, 45): "working",
                AgeRange(start=65, exclusive_stop=75): ("retirement",),
            },
            frozenset({(25, "working"), (45, "working"), (65, "retirement")}),
        ),
        (
            {25: "working", range(25, 36, 10): "working"},
            frozenset({(25, "working"), (35, "working")}),
        ),
    ],
    ids=["one-pair", "tuple-and-range", "overlapping-rules-union"],
)
def test_initial_nodes_are_the_cartesian_union_of_rules(
    *,
    initial_nodes: InitialNodesFixture,
    expected: frozenset[tuple[UserAge, RegimeName]],
) -> None:
    """Each rule contributes ages times names; rules are unioned."""
    assert _model(initial_nodes=initial_nodes).graph.initial_nodes == expected


@pytest.mark.parametrize(
    "initial_nodes",
    [((25, "working"),), frozenset({(25, "working")}), ("working",)],
    ids=["tuple-of-pairs", "set-of-pairs", "tuple-of-names"],
)
def test_model_refuses_initial_nodes_that_are_not_a_mapping(
    initial_nodes: InitialNodesFixture,
) -> None:
    """Starts are an `InitialNodes` or its short form, a mapping from ages."""
    with pytest.raises(
        ModelInitializationError,
        match=r"^`initial_nodes` takes `InitialNodes\(by_age=\.\.\.\)` or "
        r"`InitialNodes\(by_period=\.\.\.\)`, or a mapping from age selectors",
    ):
        _model(initial_nodes=initial_nodes)


def test_bare_mapping_accepts_a_set_of_regime_names() -> None:
    """A set of names is as good in the short form as in `InitialNodes`."""
    model = _model(initial_nodes={25: frozenset({"working", "dead"})})
    assert model.initial_nodes.by_age == {25: ("dead", "working")}


def test_bare_mapping_is_initial_nodes_by_age() -> None:
    """The short form publishes what `InitialNodes(by_age=...)` publishes."""
    by_age: dict[AgeSelector, RegimeName | list[RegimeName]] = {
        (25, 35): ["working", "dead", "working"],
        65: "retirement",
    }
    short = _model(initial_nodes=by_age)
    explicit = _model(initial_nodes=lcm.InitialNodes(by_age=by_age))
    assert short.initial_nodes == explicit.initial_nodes
    assert short.initial_nodes.by_age == {
        25: ("dead", "working"),
        35: ("dead", "working"),
        65: ("retirement",),
    }


def test_initial_nodes_are_immutable() -> None:
    """`model.initial_nodes` is an immutable snapshot of the admissible starts."""
    assert isinstance(
        _model(initial_nodes={25: "working"}).initial_nodes, lcm.InitialNodes
    )


def test_explicit_initial_nodes_normalizes_and_unions_selectors() -> None:
    """Publish exact ages and sorted, unique regimes after binding the grid."""
    model = _model(
        initial_nodes=lcm.InitialNodes(
            by_age={
                AgeRange(start=24, exclusive_stop=36): ["working", "dead"],
                25: ["working", "working"],
            }
        )
    )
    assert model.initial_nodes.by_age == {
        25: ("dead", "working"),
        35: ("dead", "working"),
    }


def test_explicit_initial_nodes_owns_regime_collections() -> None:
    """Editing the source mapping or its lists leaves a declaration unchanged."""
    names = ["working"]
    by_age = {25: names}
    declaration = lcm.InitialNodes(by_age=by_age)
    names.append("dead")
    by_age[35] = ["dead"]
    assert declaration.by_age == {25: ("working",)}


@pytest.mark.parametrize(
    "by_age",
    [
        {},
        {25: ()},
        {25: ""},
        {25: ("working", "")},
        {float("nan"): "working"},
    ],
)
def test_explicit_initial_nodes_rejects_invalid_declarations(
    by_age: Mapping[AgeSelector, RegimeName | Sequence[RegimeName]],
) -> None:
    """Refuse empty declarations, invalid regime names and invalid selectors."""
    with pytest.raises(ModelInitializationError):
        lcm.InitialNodes(by_age=by_age)


@pytest.mark.parametrize(
    "by_age", [{26: "working"}, {25: "unknown"}, {AgeRange(start=80): "dead"}]
)
def test_explicit_initial_nodes_checks_model_coordinates(
    by_age: Mapping[AgeSelector, RegimeName | Sequence[RegimeName]],
) -> None:
    """Binding refuses off-grid starts, unknown regimes and empty selections."""
    with pytest.raises(ModelInitializationError):
        _model(initial_nodes=lcm.InitialNodes(by_age=by_age))


def test_explicit_initial_nodes_round_trip_preserves_fingerprint() -> None:
    """Equivalent declarations and reconstruction keep the model identity."""
    short = _model(initial_nodes={25: "working", 35: "working"})
    explicit = _model(
        initial_nodes=lcm.InitialNodes(by_age={range(25, 36, 10): "working"})
    )
    rebuilt = _model(initial_nodes=explicit.initial_nodes)
    assert (
        short._model_structure_fingerprint
        == explicit._model_structure_fingerprint
        == rebuilt._model_structure_fingerprint
    )


def test_explicit_initial_nodes_mapping_is_read_only() -> None:
    """A published initial-node mapping cannot be changed in place."""
    nodes = lcm.InitialNodes(by_age={25: "working"})
    with pytest.raises(TypeError):
        nodes.by_age[25] = ("dead",)  # ty: ignore[invalid-assignment]


def test_explicit_initial_nodes_field_is_frozen() -> None:
    """A declaration cannot switch its coordinate mapping after construction."""
    nodes = lcm.InitialNodes(by_age={25: "working"})
    with pytest.raises(AttributeError):
        nodes.by_age = {35: ("working",)}  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize(
    ("call", "kwargs"),
    [
        (StochasticTransition, {"func": _stay}),
        (DeterministicTransition, {"func": _stay}),
        (ByAge, {"cases": {25: "dead"}}),
        (AgeRange, {"start": 25, "exclusive_stop": 35}),
        (ByAge.until, {"stop_age_exclusive": 65, "law": "dead", "then": "dead"}),
    ],
    ids=[
        "StochasticTransition",
        "DeterministicTransition",
        "ByAge",
        "AgeRange",
        "ByAge.until",
    ],
)
def test_declarations_reject_positional_arguments(
    *,
    call: Callable[..., AgeCaseLaw | AgeRange],
    kwargs: dict[str, int | str | UserFunction | Mapping[AgeSelector, RegimeName]],
) -> None:
    """Declaration constructors take keyword arguments only."""
    for key, positional in kwargs.items():
        remaining = {name: item for name, item in kwargs.items() if name != key}
        with pytest.raises(TypeError, match="positional"):
            call(positional, **remaining)


def _until_periods(
    *, ages: AgeGrid, stop: UserAge, start: UserAge | None = None
) -> dict[UserAge, AgeCaseLaw]:
    schedule = ByAge.until(
        start_age_inclusive=start, stop_age_exclusive=stop, law="law", then="then"
    )
    return {
        ages.exact_values[period]: law
        for period, law in schedule.resolve(ages).law_by_period.items()
    }


@pytest.mark.parametrize(
    ("ages", "start", "expected"),
    [
        (
            AgeGrid(start=58, inclusive_stop=64, step="Y"),
            59,
            {59: "law", 60: "law", 61: "then"},
        ),
        (
            AgeGrid(start=61, inclusive_stop=63, step="Q"),
            Fraction(245, 4),
            {
                Fraction(245, 4): "law",
                Fraction(246, 4): "law",
                Fraction(247, 4): "then",
            },
        ),
        (
            AgeGrid(exact_values=(58, 60, Fraction(123, 2), 62, 64)),
            58,
            {58: "law", 60: "law", Fraction(123, 2): "then"},
        ),
        (AgeGrid(start=58, inclusive_stop=64, step="Y"), 61, {61: "then"}),
    ],
    ids=["annual", "quarterly", "irregular", "one-source-interval"],
)
def test_until_selects_law_from_start_and_then_at_the_stop_predecessor(
    *, ages: AgeGrid, start: UserAge, expected: dict[UserAge, RegimeName]
) -> None:
    """`[start, stop)`: `then` at the last source before 62, nothing at or after 62."""
    assert _until_periods(ages=ages, start=start, stop=62) == expected


def test_until_without_start_begins_at_the_first_age() -> None:
    """An omitted `start_age_inclusive` selects the first clock coordinate."""
    ages = AgeGrid(start=59, inclusive_stop=64, step="Y")
    assert _until_periods(ages=ages, stop=62) == {59: "law", 60: "law", 61: "then"}


def test_by_age_default_is_available_at_the_final_age() -> None:
    """An explicit fallback law may be selected at the last clock position."""
    ages = AgeGrid(start=25, inclusive_stop=45, step="10Y")
    resolved = ByAge(cases={}, default="dead").resolve(ages)
    assert tuple(resolved.law_by_period) == (0, 1, 2)


def test_unused_final_age_law_does_not_fail_model_construction() -> None:
    """A law declared at the last age is legal while no start requires it there.

    The `then` branch of the working law covers every age from 65 on,
    including the last age 75.
    """
    model = Model(
        regimes=_regimes(),
        edges=EDGES,
        ages=AGES,
        regime_id_class=RegimeId,
        initial_nodes={25: "working"},
    )
    assert model.graph.initial_nodes == frozenset({(25, "working")})


def test_root_at_final_age_of_a_nonterminal_regime_fails() -> None:
    """A start that requires a nonterminal problem at the last age fails."""
    with pytest.raises(ModelInitializationError, match="75"):
        Model(
            regimes=_regimes(),
            edges=EDGES,
            ages=AGES,
            regime_id_class=RegimeId,
            initial_nodes={75: "retirement"},
        )
