"""Validated construction of user-facing configuration records."""

import dataclasses
import inspect
import re
from collections.abc import Callable, Mapping
from decimal import Decimal
from fractions import Fraction
from functools import partial

import cloudpickle
import jax.numpy as jnp
import numpy as np
import pytest
from beartype.roar import BeartypeCallHintViolation
from jax import Array
from pydantic import ValidationError

from _lcm.egm.branch_aggregation import UniformObservedFixedCost
from _lcm.egm.outer_search import AdaptiveOuterMesh
from _lcm.input_validation import format_validation_error
from _lcm.solution.dcegm import (
    DCEGM,
    ExactEnvelope,
    FUESEnvelope,
    RFCEnvelope,
    SegmentEnvelope,
)
from _lcm.time import Stages
from lcm import (
    AdditiveShockTransition,
    ByAge,
    CollectiveUtility,
    CompositeState,
    CompositionAction,
    ConditionalAction,
    Counterparty,
    Destination,
    DiscreteGrid,
    Gate,
    InitialNodes,
    JointNormalIIDProcess,
    JointTransition,
    LinSpacedGrid,
    MemberRoute,
    Model,
    ParetoObjective,
    PCOnWeight,
    PeriodCandidate,
    Periods,
    ProjectedRegimeValue,
    Regime,
    StateConditioned,
    StochasticTransition,
    TimeVarying,
    Transition,
    categorical,
    category_with,
    characteristics,
)
from lcm.characteristics import CharacteristicValue
from lcm.exceptions import (
    CategoricalDefinitionError,
    ExecutionPlanningError,
    GridInitializationError,
    InvalidAdditionalTargetsError,
    InvalidInitialConditionsError,
    InvalidParamsError,
    InvalidSimulationInputError,
    ModelInitializationError,
    RegimeInitializationError,
    ShockDeclarationError,
)
from lcm.execution import ExecutionConfig, WidthSearchPolicy
from lcm.params import UserMappingLeaf, UserSequenceLeaf, as_leaf
from lcm.shocks import GaussHermite, Normal, Product, ShockGroup
from lcm.solvers import SolutionResult
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    FloatND,
    ScalarInt,
)

_GRID = LinSpacedGrid(start=0.0, stop=1.0, n_points=5)

type _Built = (
    SegmentEnvelope
    | ExactEnvelope
    | FUESEnvelope
    | RFCEnvelope
    | DCEGM
    | AdaptiveOuterMesh
    | UniformObservedFixedCost
    | WidthSearchPolicy
    | ExecutionConfig
)
# Constructors are called with keyword arguments assembled per case.
type _Record = Callable[..., _Built]
type _Required = dict[str, LinSpacedGrid | str | float]


class _IntSubclass(int):
    pass


class _FloatLike:
    def __float__(self) -> float:
        return 2.0


type _Inadmissible = (
    bool | int | float | str | np.generic | Decimal | Fraction | _FloatLike
)


# Every migrated floating option, with the error a refused value raises.
_FLOAT_OPTIONS = (
    pytest.param(FUESEnvelope, {}, "jump_thresh", RegimeInitializationError, id="fues"),
    pytest.param(RFCEnvelope, {}, "jump_thresh", RegimeInitializationError, id="rfc"),
    pytest.param(
        DCEGM,
        {"savings_grid": _GRID},
        "refined_grid_factor",
        RegimeInitializationError,
        id="dcegm",
    ),
    pytest.param(
        AdaptiveOuterMesh,
        {"initial_grid": _GRID},
        "value_atol",
        RegimeInitializationError,
        id="outer_mesh",
    ),
    pytest.param(
        UniformObservedFixedCost,
        {"shock_name": "chi", "scale_function": "scale", "upper": 3.0},
        "lower",
        RegimeInitializationError,
        id="fixed_cost",
    ),
    pytest.param(
        ExecutionConfig,
        {},
        "device_memory_headroom_fraction",
        ValueError,
        id="headroom",
    ),
)

# Every migrated count, with the error a refused value raises.
_COUNT_OPTIONS = (
    pytest.param(
        SegmentEnvelope, {}, "max_runs", RegimeInitializationError, id="segment"
    ),
    pytest.param(ExactEnvelope, {}, "max_runs", RegimeInitializationError, id="exact"),
    pytest.param(RFCEnvelope, {}, "search_radius", RegimeInitializationError, id="rfc"),
    pytest.param(
        DCEGM,
        {"savings_grid": _GRID},
        "n_constrained_points",
        RegimeInitializationError,
        id="dcegm",
    ),
    pytest.param(
        AdaptiveOuterMesh,
        {"initial_grid": _GRID},
        "max_nodes",
        RegimeInitializationError,
        id="outer_mesh",
    ),
    pytest.param(WidthSearchPolicy, {}, "max_evaluations", ValueError, id="search"),
    pytest.param(ExecutionConfig, {}, "device_memory_bytes", ValueError, id="budget"),
)

_NON_BUILTIN_REALS = (
    pytest.param(True, id="bool"),
    pytest.param("2", id="str"),
    pytest.param(np.float64(2.0), id="numpy_float"),
    pytest.param(np.int64(2), id="numpy_int"),
    pytest.param(Decimal(2), id="decimal"),
    pytest.param(Fraction(2), id="fraction"),
    pytest.param(_FloatLike(), id="float_protocol"),
)

_NON_EXACT_INTS = (
    pytest.param(True, id="bool"),
    pytest.param(4.0, id="float"),
    pytest.param("4", id="str"),
    pytest.param(_IntSubclass(4), id="int_subclass"),
    pytest.param(np.int64(4), id="numpy_int"),
)


@pytest.mark.parametrize(("record", "required", "name", "_error"), _FLOAT_OPTIONS)
def test_float_option_stores_an_integer_as_a_python_float(
    *, record: _Record, required: _Required, name: str, _error: type[Exception]
) -> None:
    """`2` is admitted and stored as the Python float `2.0`."""
    value = 0 if name == "device_memory_headroom_fraction" else 2
    stored = getattr(record(**required, **{name: value}), name)
    assert (type(stored), stored) == (float, float(value))


@pytest.mark.parametrize("value", _NON_BUILTIN_REALS)
@pytest.mark.parametrize(("record", "required", "name", "error"), _FLOAT_OPTIONS)
def test_float_option_refuses_a_non_builtin_real(
    *,
    record: _Record,
    required: _Required,
    name: str,
    error: type[Exception],
    value: _Inadmissible,
) -> None:
    """Only a builtin `int` or `float` is admitted, and the error names the field."""
    with pytest.raises(error, match=name):
        record(**required, **{name: value})


@pytest.mark.parametrize("value", _NON_EXACT_INTS)
@pytest.mark.parametrize(("record", "required", "name", "error"), _COUNT_OPTIONS)
def test_count_option_refuses_anything_but_an_exact_int(
    *,
    record: _Record,
    required: _Required,
    name: str,
    error: type[Exception],
    value: _Inadmissible,
) -> None:
    """A count is a builtin `int`; booleans, floats and subclasses are refused."""
    with pytest.raises(error, match=name):
        record(**required, **{name: value})


@pytest.mark.parametrize(
    "record",
    [
        SegmentEnvelope,
        ExactEnvelope,
        FUESEnvelope,
        RFCEnvelope,
        WidthSearchPolicy,
        ExecutionConfig,
    ],
)
def test_record_defaults_pass_their_own_validation(*, record: _Record) -> None:
    """Defaults are validated like supplied values and construct a record."""
    assert dataclasses.is_dataclass(record())


def test_execution_config_default_search_policy_is_a_policy_instance() -> None:
    assert type(ExecutionConfig().width_search) is WidthSearchPolicy


def test_refused_field_data_chains_the_validation_error() -> None:
    with pytest.raises(RegimeInitializationError) as raised:
        FUESEnvelope(jump_thresh=-1.0)
    assert isinstance(raised.value.__cause__, ValidationError)


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [
        pytest.param((2.0,), {}, id="positional"),
        pytest.param((), {"jump_threshold": 2.0}, id="unexpected"),
    ],
)
def test_wrong_call_shape_raises_type_error(
    *, args: tuple[float, ...], kwargs: dict[str, float]
) -> None:
    with pytest.raises(TypeError):
        FUESEnvelope(*args, **kwargs)  # ty: ignore[invalid-argument-type]


def test_missing_required_argument_raises_type_error() -> None:
    with pytest.raises(TypeError, match="shock_name"):
        UniformObservedFixedCost(scale_function="scale")  # ty: ignore[missing-argument]


def test_ordinary_functions_keep_beartype_checking() -> None:
    """The package claw still checks functions in the validation module."""
    with pytest.raises(BeartypeCallHintViolation):
        format_validation_error(class_name=1, error=None, inputs=frozendict())  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    "record",
    [SegmentEnvelope, ExactEnvelope, FUESEnvelope, RFCEnvelope, ExecutionConfig],
)
def test_record_is_frozen(*, record: _Record) -> None:
    instance = record()
    name = dataclasses.fields(instance)[0].name
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(instance, name, getattr(instance, name))


def test_replace_validates_the_changed_field() -> None:
    with pytest.raises(RegimeInitializationError, match=r"FUESEnvelope\.jump_thresh"):
        dataclasses.replace(FUESEnvelope(), jump_thresh=0.0)


def test_replace_normalizes_the_changed_field() -> None:
    replaced = dataclasses.replace(FUESEnvelope(), jump_thresh=3)
    assert type(replaced.jump_thresh) is float


def test_record_survives_a_cloudpickle_round_trip() -> None:
    """A configuration travels to a worker process unchanged."""
    config = ExecutionConfig(axis_widths={"cell": 4, "point": {"working": 2}})
    assert cloudpickle.loads(cloudpickle.dumps(config)) == config


@pytest.mark.parametrize(
    ("record", "module"),
    [
        (FUESEnvelope, "_lcm.solution.dcegm"),
        (ExecutionConfig, "lcm.execution"),
        (AdaptiveOuterMesh, "_lcm.egm.outer_search"),
        (UniformObservedFixedCost, "_lcm.egm.branch_aggregation"),
    ],
)
def test_record_keeps_its_defining_module(*, record: type[_Built], module: str) -> None:
    assert (record.__module__, record.__qualname__) == (module, record.__name__)


def test_record_signature_is_keyword_only() -> None:
    parameters = inspect.signature(FUESEnvelope).parameters.values()
    assert {parameter.kind for parameter in parameters} == {
        inspect.Parameter.KEYWORD_ONLY
    }


def test_an_error_path_names_the_field_not_the_union_members() -> None:
    """Each line names the field the caller wrote, never a schema member label."""
    with pytest.raises(ValueError, match="Invalid ExecutionConfig") as raised:
        ExecutionConfig(value_storage="scratch")  # ty: ignore[invalid-argument-type]
    assert str(raised.value) == (
        "Invalid ExecutionConfig:\n"
        "  ExecutionConfig.value_storage: Input should be 'device' or 'host'"
        " (got 'scratch')\n"
        "  ExecutionConfig.value_storage: Input should be an instance of Path"
        " (got 'scratch')"
    )


@pytest.mark.parametrize(
    ("kwargs", "path"),
    [
        pytest.param({"device_memory_bytes": "x"}, ".device_memory_bytes:", id="tag"),
        pytest.param(
            {"axis_widths": {"b": {"working": 0}}},
            ".axis_widths['b']['working']:",
            id="nested_union",
        ),
        pytest.param({"axis_widths": {"": 2}}, ".axis_widths['']:", id="key"),
    ],
)
def test_an_error_path_follows_the_supplied_containers(
    *, kwargs: dict[str, str | dict[str, int] | dict[str, dict[str, int]]], path: str
) -> None:
    with pytest.raises(ValueError, match="Invalid ExecutionConfig") as raised:
        ExecutionConfig(**kwargs)  # ty: ignore[invalid-argument-type]
    lines = str(raised.value).splitlines()[1:]
    assert lines
    assert all(line.startswith(f"  ExecutionConfig{path}") for line in lines), lines


def test_an_error_path_names_a_refused_inner_key() -> None:
    with pytest.raises(ValueError, match="Invalid WidthSearchPolicy") as raised:
        WidthSearchPolicy(hints={"working": {"": 1}})
    assert (
        str(raised.value)
        .splitlines()[1]
        .startswith("  WidthSearchPolicy.hints['working']['']:")
    ), str(raised.value)


@pytest.mark.parametrize(
    ("record", "args", "kwargs", "name"),
    [
        pytest.param(ExecutionConfig, (5,), {}, "ExecutionConfig", id="positional"),
        pytest.param(
            UniformObservedFixedCost,
            (),
            {},
            "UniformObservedFixedCost",
            id="missing",
        ),
        pytest.param(
            FUESEnvelope, (), {"jump_threshold": 2.0}, "FUESEnvelope", id="unexpected"
        ),
    ],
)
def test_a_wrong_call_shape_names_the_record(
    *,
    record: _Record,
    args: tuple[int, ...],
    kwargs: dict[str, float],
    name: str,
) -> None:
    with pytest.raises(TypeError, match=rf"^{name}\b"):
        record(*args, **kwargs)


@pytest.mark.parametrize(
    "support",
    [
        pytest.param({"lower": -np.inf}, id="lower"),
        pytest.param({"upper": np.inf}, id="upper"),
        pytest.param({"lower": -np.inf, "upper": np.inf}, id="both"),
    ],
)
def test_fixed_cost_support_must_be_finite(*, support: dict[str, float]) -> None:
    with pytest.raises(RegimeInitializationError, match="finite"):
        UniformObservedFixedCost(shock_name="chi", scale_function="scale", **support)


@pytest.mark.parametrize("name", ["value_atol", "value_rtol"])
def test_outer_mesh_tolerances_must_be_finite(*, name: str) -> None:
    with pytest.raises(RegimeInitializationError, match=rf"AdaptiveOuterMesh\.{name}"):
        AdaptiveOuterMesh(initial_grid=_GRID, **{name: float("inf")})  # ty: ignore[invalid-argument-type]


def test_outer_mesh_lipschitz_bound_may_be_infinite() -> None:
    mesh = AdaptiveOuterMesh(initial_grid=_GRID, outer_lipschitz_bound=float("inf"))
    assert mesh.outer_lipschitz_bound == float("inf")


def test_record_signature_shows_plain_annotations() -> None:
    parameter = inspect.signature(FUESEnvelope).parameters["jump_thresh"]
    assert (parameter.annotation, parameter.default) == (float, 2.0)


@pytest.mark.parametrize("record", [FUESEnvelope, DCEGM, ExecutionConfig])
def test_record_signature_hides_validators(*, record: type[_Built]) -> None:
    text = str(inspect.signature(record))
    assert "Annotated" not in text
    assert "Validator" not in text


# --- Every entry of a declared mapping or tuple --------------------------------
#
# beartype checks a `Mapping[K, V]` argument by its first entry only and a tuple
# by one item drawn at random (beartype/beartype#783), so each mapping case below
# puts the wrong entry after correct ones, and each tuple case puts it first, in
# the middle and last. The expected message names the argument and the entry;
# beartype's own message has neither form, so a case passes only through the
# entry point's own check, which runs before beartype's.

type _WrongEntry = int | str | LinSpacedGrid


def _with_key[K, V](*, entries: Mapping[K, V], key: int, value: V) -> Mapping[K, V]:
    """Return `entries` with one more entry under a key of the wrong type."""
    return {**entries, key: value}  # ty: ignore[invalid-explicit-return]


def _with_value[K, V](
    *, entries: Mapping[K, V], key: K, value: _WrongEntry
) -> Mapping[K, V]:
    """Return `entries` with one more entry holding a value of the wrong type."""
    return {**entries, key: value}  # ty: ignore[invalid-explicit-return]


def _with_item[T](*, items: tuple[T, ...], item: _WrongEntry, at: int) -> tuple[T, ...]:
    """Return `items` with the item at position `at` replaced by a wrong one."""
    return (*items[:at], item, *items[at + 1 :])  # ty: ignore[invalid-explicit-return]


@categorical(ordered=False)
class _EntryRegimeId:
    alive: ScalarInt
    dead: ScalarInt


@categorical(ordered=False)
class _EntryHealth:
    bad: ScalarInt
    good: ScalarInt


def _entry_utility(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> FloatND:
    return wealth + consumption


def _entry_terminal_utility() -> float:
    return 0.0


def _next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction
) -> ContinuousState:
    return wealth - consumption


def _positive_wealth(wealth: float) -> bool:
    return wealth > 0


def _wealth_projection(wealth: float) -> float:
    return wealth


_WEALTH = LinSpacedGrid(start=1.0, stop=10.0, n_points=3)
_CONSUMPTION = LinSpacedGrid(start=0.0, stop=1.0, n_points=2)
_HEALTH = DiscreteGrid(category_class=_EntryHealth)
_DEAD = Regime(functions={"utility": _entry_terminal_utility})
_alive = partial(
    Regime,
    states={"wealth": _WEALTH},
    actions={"consumption": _CONSUMPTION},
    state_transitions={"wealth": _next_wealth},
    functions={"utility": _entry_utility},
)
_model = partial(
    Model,
    regimes={"alive": _alive(), "dead": _DEAD},
    regime_id_class=_EntryRegimeId,
    n_periods=3,
    initial_nodes=InitialNodes(by_period={0: "alive"}),
    edges={"alive": {"dead": Periods(values=(0, 1))}},
)
_NAMES = ("n0", "n1", "n2", "n3", "n4")
_CODES = (0, 1, 2, 3, 4)
# First, middle and last position of `_NAMES` and `_CODES`.
_POSITIONS = (
    pytest.param(0, id="first"),
    pytest.param(2, id="middle"),
    pytest.param(4, id="last"),
)
_ROUTE = MemberRoute(
    target_member="f",
    fallback=ProjectedRegimeValue(regime="r", projection={"w": _wealth_projection}),
)
_DESTINATION = Destination(regime="r", projection={})
_RULE = PCOnWeight(state="mu", increasing_favours="f")
_GATE = Gate(predicate=_positive_wealth, routes={})
_SELECTOR = Periods(values=(0,))
_NORMAL = Normal(mu=0.0, sigma=1.0)
_ROW: frozendict[str, frozendict[str, CharacteristicValue]] = frozendict(
    bad=frozendict(x=1)
)
_COLUMNS = characteristics(
    category_class=_EntryHealth, by_category={"bad": {"x": 1}, "good": {"x": 2}}
)

_WRONG_ENTRIES = (
    # Regime
    pytest.param(
        partial(
            _alive,
            state_transitions=_with_key(
                entries={"wealth": _next_wealth}, key=1, value=_next_wealth
            ),
        ),
        RegimeInitializationError,
        "Regime.state_transitions has the key 1",
        id="regime-state-transitions-key",
    ),
    pytest.param(
        partial(
            _alive,
            states={"wealth": _WEALTH, "other": _WEALTH},
            state_transitions=_with_value(
                entries={"wealth": _next_wealth}, key="other", value=3
            ),
        ),
        RegimeInitializationError,
        r"Regime.state_transitions\['other'\] is 3",
        id="regime-state-transitions-value",
    ),
    pytest.param(
        partial(
            _alive,
            state_transitions={
                "wealth": _with_value(
                    entries={"dead": _next_wealth}, key="alive", value=3
                )
            },
        ),
        RegimeInitializationError,
        r"Regime.state_transitions\['wealth'\]\['alive'\] is 3",
        id="regime-state-transitions-per-target-value",
    ),
    pytest.param(
        partial(
            _alive,
            derived_categoricals=_with_key(
                entries={"h": _HEALTH}, key=1, value=_HEALTH
            ),
        ),
        RegimeInitializationError,
        "Regime.derived_categoricals has the key 1",
        id="regime-derived-categoricals-key",
    ),
    pytest.param(
        partial(
            _alive,
            derived_categoricals=_with_value(
                entries={"h": _HEALTH}, key="k", value=_CONSUMPTION
            ),
        ),
        RegimeInitializationError,
        r"Regime.derived_categoricals\['k'\] is LinSpacedGrid",
        id="regime-derived-categoricals-value",
    ),
    # Model
    pytest.param(
        partial(
            _model,
            regimes=_with_key(
                entries={"alive": _alive(), "dead": _DEAD}, key=3, value=_DEAD
            ),
        ),
        ModelInitializationError,
        r"Model\(regimes=...\) has the key 3",
        id="model-regimes-key",
    ),
    pytest.param(
        partial(
            _model,
            regimes=_with_value(entries={"alive": _alive()}, key="dead", value="dead"),
        ),
        ModelInitializationError,
        r"Model\(regimes=...\)\['dead'\] is 'dead'",
        id="model-regimes-value",
    ),
    pytest.param(
        partial(
            _model,
            functions=_with_key(
                entries={"h": _wealth_projection}, key=1, value=_wealth_projection
            ),
        ),
        RegimeInitializationError,
        r"Model\(functions=...\) has the key 1",
        id="model-functions-key",
    ),
    pytest.param(
        partial(
            _model,
            constraints=_with_key(
                entries={"c": _positive_wealth}, key=1, value=_positive_wealth
            ),
        ),
        RegimeInitializationError,
        r"Model\(constraints=...\) has the key 1",
        id="model-constraints-key",
    ),
    pytest.param(
        partial(
            _model,
            constraints=_with_value(entries={"c": _positive_wealth}, key="d", value=3),
        ),
        RegimeInitializationError,
        r"Model\(constraints=...\)\['d'\] is 3",
        id="model-constraints-value",
    ),
    pytest.param(
        partial(
            _model, states=_with_key(entries={"w2": _WEALTH}, key=1, value=_WEALTH)
        ),
        RegimeInitializationError,
        r"Model\(states=...\) has the key 1",
        id="model-states-key",
    ),
    pytest.param(
        partial(
            _model,
            actions=_with_key(entries={"a2": _CONSUMPTION}, key=1, value=_CONSUMPTION),
        ),
        RegimeInitializationError,
        r"Model\(actions=...\) has the key 1",
        id="model-actions-key",
    ),
    pytest.param(
        partial(
            _model,
            state_transitions=_with_key(
                entries={"w2": _next_wealth}, key=1, value=_next_wealth
            ),
        ),
        RegimeInitializationError,
        r"Model\(state_transitions=...\) has the key 1",
        id="model-state-transitions-key",
    ),
    pytest.param(
        partial(
            _model,
            state_transitions=_with_value(
                entries={"w2": _next_wealth}, key="w3", value=3
            ),
        ),
        RegimeInitializationError,
        r"Model\(state_transitions=...\)\['w3'\] is 3",
        id="model-state-transitions-value",
    ),
    pytest.param(
        partial(
            _model,
            derived_categoricals=_with_value(
                entries={"h": _HEALTH}, key="k", value=_CONSUMPTION
            ),
        ),
        RegimeInitializationError,
        r"Model\(derived_categoricals=...\)\['k'\] is LinSpacedGrid",
        id="model-derived-categoricals-value",
    ),
    pytest.param(
        partial(
            _model,
            fixed_params=_with_key(entries={"discount_factor": 0.5}, key=1, value=0.5),
        ),
        InvalidParamsError,
        "params has the key 1",
        id="model-fixed-params-key",
    ),
    # Declarations
    pytest.param(
        partial(
            StateConditioned, on="h", by=_with_key(entries={"a": 0.5}, key=1, value=0.5)
        ),
        GridInitializationError,
        "StateConditioned.by has the key 1",
        id="state-conditioned-by-key",
    ),
    pytest.param(
        partial(
            CompositeState,
            members=("a", "b"),
            start_codes=_with_key(entries={"a": (0,)}, key=1, value=(0,)),
        ),
        ModelInitializationError,
        "CompositeState.start_codes has the key 1",
        id="composite-state-start-codes-key",
    ),
    pytest.param(
        partial(
            AdditiveShockTransition,
            base="b",
            shock="s",
            conditioners=_with_key(entries={"x": (0,)}, key=1, value=(0,)),
        ),
        RegimeInitializationError,
        "AdditiveShockTransition.conditioners has the key 1",
        id="additive-shock-conditioners-key",
    ),
    pytest.param(
        partial(
            AdditiveShockTransition,
            base="b",
            shock="s",
            conditioners=_with_value(entries={"x": (0,)}, key="y", value="z"),
        ),
        RegimeInitializationError,
        r"AdditiveShockTransition.conditioners\['y'\] is 'z'",
        id="additive-shock-conditioners-value",
    ),
    pytest.param(
        partial(
            ConditionalAction,
            grid=_CONSUMPTION,
            active_when=_with_key(
                entries={"a": _EntryHealth.good}, key=1, value=_EntryHealth.good
            ),
            inactive_value=0.0,
        ),
        GridInitializationError,
        "ConditionalAction.active_when has the key 1",
        id="conditional-action-active-when-key",
    ),
    pytest.param(
        partial(
            ConditionalAction,
            grid=_CONSUMPTION,
            active_when=_with_value(
                entries={"a": _EntryHealth.good}, key="b", value="x"
            ),
            inactive_value=0.0,
        ),
        GridInitializationError,
        r"ConditionalAction.active_when\['b'\] is 'x'",
        id="conditional-action-active-when-value",
    ),
    pytest.param(
        partial(
            characteristics,
            category_class=_EntryHealth,
            by_category=frozendict(_with_key(entries=_ROW, key=1, value=_ROW["bad"])),
        ),
        CategoricalDefinitionError,
        r"characteristics\(by_category=...\) has the key 1",
        id="characteristics-by-category-key",
    ),
    pytest.param(
        partial(
            category_with,
            frozendict(
                _with_key(entries={"x": _COLUMNS["x"]}, key=1, value=_COLUMNS["x"])
            ),
            x=1,
        ),
        CategoricalDefinitionError,
        r"category_with\(columns=...\) has the key 1",
        id="category-with-columns-key",
    ),
    pytest.param(
        partial(
            category_with,
            frozendict(_with_value(entries={"x": _COLUMNS["x"]}, key="y", value="z")),
            x=1,
        ),
        CategoricalDefinitionError,
        r"category_with\(columns=...\)\['y'\] is 'z'",
        id="category-with-columns-value",
    ),
    pytest.param(
        partial(
            ParetoObjective, weights=_with_key(entries={"f": 1.0}, key=1, value=1.0)
        ),
        RegimeInitializationError,
        "ParetoObjective.weights has the key 1",
        id="pareto-weights-key",
    ),
    pytest.param(
        partial(
            ParetoObjective, weights=_with_value(entries={"f": 1.0}, key="m", value="x")
        ),
        RegimeInitializationError,
        r"ParetoObjective.weights\['m'\] is 'x'",
        id="pareto-weights-value",
    ),
    pytest.param(
        partial(
            ProjectedRegimeValue,
            regime="r",
            projection=_with_key(
                entries={"w": _wealth_projection}, key=1, value=_wealth_projection
            ),
        ),
        RegimeInitializationError,
        "ProjectedRegimeValue.projection has the key 1",
        id="projected-value-projection-key",
    ),
    pytest.param(
        partial(
            ProjectedRegimeValue,
            regime="r",
            projection=_with_value(entries={"w": _wealth_projection}, key="v", value=3),
        ),
        RegimeInitializationError,
        r"ProjectedRegimeValue.projection\['v'\] is 3",
        id="projected-value-projection-value",
    ),
    pytest.param(
        partial(
            CollectiveUtility,
            utilities=_with_value(
                entries={"f": _entry_terminal_utility}, key="m", value=3
            ),
            tie_order=("f", "m"),
        ),
        RegimeInitializationError,
        r"CollectiveUtility.utilities\['m'\] is 3",
        id="collective-utilities-value",
    ),
    pytest.param(
        partial(
            Gate,
            predicate=_positive_wealth,
            routes=_with_key(entries={"f": _ROUTE}, key=1, value=_ROUTE),
        ),
        RegimeInitializationError,
        "Gate.routes has the key 1",
        id="gate-routes-key",
    ),
    pytest.param(
        partial(
            Gate,
            predicate=_positive_wealth,
            routes=_with_value(entries={"f": _ROUTE}, key="m", value=3),
        ),
        RegimeInitializationError,
        r"Gate.routes\['m'\] is 3",
        id="gate-routes-value",
    ),
    pytest.param(
        partial(
            Destination,
            regime="r",
            projection=_with_key(
                entries={"w": _wealth_projection}, key=1, value=_wealth_projection
            ),
        ),
        RegimeInitializationError,
        "Destination.projection has the key 1",
        id="destination-projection-key",
    ),
    pytest.param(
        partial(
            Counterparty,
            regime="r",
            role="f",
            projection=_with_key(
                entries={"w": _wealth_projection}, key=1, value=_wealth_projection
            ),
        ),
        RegimeInitializationError,
        "Counterparty.projection has the key 1",
        id="counterparty-projection-key",
    ),
    pytest.param(
        partial(
            CompositionAction,
            rule=_RULE,
            destinations=_with_key(
                entries={"f": _DESTINATION}, key=1, value=_DESTINATION
            ),
        ),
        RegimeInitializationError,
        "CompositionAction.destinations has the key 1",
        id="composition-destinations-key",
    ),
    pytest.param(
        partial(
            CompositionAction,
            rule=_RULE,
            destinations=_with_value(entries={"f": _DESTINATION}, key="m", value=3),
        ),
        RegimeInitializationError,
        r"CompositionAction.destinations\['m'\] is 3",
        id="composition-destinations-value",
    ),
    pytest.param(
        partial(
            Transition,
            targets=_with_key(entries={"a": _SELECTOR}, key=1, value=_SELECTOR),
            law=_positive_wealth,
        ),
        RegimeInitializationError,
        "Transition.targets has the key 1",
        id="transition-targets-key",
    ),
    pytest.param(
        partial(
            Transition,
            targets=_with_value(entries={"a": _SELECTOR}, key="b", value="x"),
            law=_positive_wealth,
        ),
        RegimeInitializationError,
        r"Transition.targets\['b'\] is 'x'",
        id="transition-targets-value",
    ),
    pytest.param(
        partial(
            Transition,
            targets={"a": _SELECTOR, "b": _SELECTOR},
            law=_positive_wealth,
            gates=_with_value(entries={"a": _GATE}, key="b", value=3),
        ),
        RegimeInitializationError,
        r"Transition.gates\['b'\] is 3",
        id="transition-gates-value",
    ),
    pytest.param(
        partial(
            Transition,
            targets={"a": _SELECTOR, "b": _SELECTOR},
            law=_positive_wealth,
            roles=_with_key(entries={"a": "f"}, key=1, value="m"),
        ),
        RegimeInitializationError,
        "Transition.roles has the key 1",
        id="transition-roles-key",
    ),
    pytest.param(
        partial(ByAge, cases=_with_value(entries={0: "A"}, key=1, value=3)),
        RegimeInitializationError,
        r"ByAge\(cases=...\)\[1\] is 3",
        id="by-age-cases-value",
    ),
    pytest.param(
        partial(
            ByAge,
            cases={0: _with_value(entries={"A": _positive_wealth}, key="B", value="x")},
        ),
        RegimeInitializationError,
        r"ByAge\(cases=...\)\[0\]\['B'\] is 'x'",
        id="by-age-cases-per-target-value",
    ),
    pytest.param(
        partial(
            InitialNodes, by_period=_with_value(entries={0: "alive"}, key=1, value=3)
        ),
        ModelInitializationError,
        "`InitialNodes.by_period` requires nonempty regime names; got 3",
        id="initial-nodes-by-period-value",
    ),
    pytest.param(
        partial(
            ShockGroup,
            shocks=_with_key(entries={"a": _NORMAL}, key=1, value=_NORMAL),
            order=("a", "b"),
            nodes=Product(a=GaussHermite(n=3)),
        ),
        ShockDeclarationError,
        "ShockGroup.shocks has the key 1",
        id="shock-group-shocks-key",
    ),
    pytest.param(
        partial(
            PeriodCandidate,
            regime="alive",
            step=0,
            core="c",
            widths=frozendict(_with_key(entries={"agent": 8}, key=1, value=8)),
        ),
        ExecutionPlanningError,
        "PeriodCandidate.widths has the key 1",
        id="period-candidate-widths-key",
    ),
    pytest.param(
        partial(
            _model,
            edges={
                "alive": _with_value(
                    entries={"dead": _SELECTOR}, key="alive", value="x"
                )
            },
        ),
        ModelInitializationError,
        r"Model\(edges=...\)\['alive'\]\['alive'\] is 'x'",
        id="model-edges-target-value",
    ),
    pytest.param(
        partial(as_leaf, _with_key(entries={"a": 1.0}, key=1, value=2.0)),
        InvalidParamsError,
        r"as_leaf\(data=...\) has the key 1",
        id="as-leaf-key",
    ),
)


def _second_stage_regimes(regimes: tuple[str, ...]) -> Stages:
    return (("a", ("alive",)), ("b", regimes))


def _start_codes_of_b(codes: tuple[int, ...]) -> Mapping[str, tuple[int, ...]]:
    return {"a": (0,), "b": codes}


def _joint_transition(*, output_order: tuple[str, ...]) -> JointTransition:
    return JointTransition(
        support_size=2,
        support={"h": jnp.array([0, 1])},
        probabilities=_joint_probabilities,
        outputs=dict.fromkeys(_NAMES, _wealth_projection),
        output_order=output_order,
    )


def _joint_probabilities() -> FloatND:
    return jnp.array([0.5, 0.5])


# (build, argument, wrap, items, wrong item, error, label of the tuple)
_WRONG_ITEMS = (
    pytest.param(
        _alive,
        "shocks",
        None,
        _NAMES,
        1,
        RegimeInitializationError,
        r"Regime.shocks",
        id="regime-shocks",
    ),
    pytest.param(
        _alive,
        "output_only_functions",
        None,
        _NAMES,
        1,
        RegimeInitializationError,
        r"Regime.output_only_functions",
        id="regime-output-only-functions",
    ),
    pytest.param(
        _model,
        "output_only_functions",
        None,
        _NAMES,
        1,
        RegimeInitializationError,
        r"Model\(output_only_functions=...\)",
        id="model-output-only-functions",
    ),
    pytest.param(
        _model,
        "stages",
        _second_stage_regimes,
        _NAMES,
        3,
        ModelInitializationError,
        r"Model\(stages=...\)\[1\]\[1\]",
        id="model-stages",
    ),
    pytest.param(
        partial(CompositeState, members=("a", "b")),
        "start_codes",
        _start_codes_of_b,
        _CODES,
        "x",
        ModelInitializationError,
        r"CompositeState.start_codes\['b'\]",
        id="composite-state-start-codes",
    ),
    pytest.param(
        partial(
            CompositionAction,
            rule=_RULE,
            destinations={"f": _DESTINATION, "m": _DESTINATION},
        ),
        "observes",
        None,
        _NAMES,
        1,
        RegimeInitializationError,
        r"CompositionAction.observes",
        id="composition-observes",
    ),
    pytest.param(
        partial(TimeVarying, values=np.arange(5.0)),
        "periods",
        None,
        _CODES,
        "x",
        InvalidParamsError,
        r"TimeVarying.periods",
        id="time-varying-periods",
    ),
    pytest.param(
        partial(JointNormalIIDProcess, n_points=3, gauss_hermite=True),
        "states",
        None,
        _NAMES,
        1,
        GridInitializationError,
        r"JointNormalIIDProcess.states",
        id="joint-normal-states",
    ),
    pytest.param(
        partial(StochasticTransition, func=_positive_wealth),
        "fixed_component",
        None,
        _CODES,
        "x",
        RegimeInitializationError,
        r"StochasticTransition.fixed_component",
        id="stochastic-transition-fixed-component",
    ),
    pytest.param(
        _joint_transition,
        "output_order",
        None,
        _NAMES,
        1,
        RegimeInitializationError,
        r"JointTransition.output_order",
        id="joint-transition-output-order",
    ),
)


@pytest.mark.parametrize("at", _POSITIONS)
@pytest.mark.parametrize(
    ("build", "argument", "wrap", "items", "wrong", "error", "label"), _WRONG_ITEMS
)
def test_a_wrong_tuple_item_is_refused_by_name_at_any_position(
    *,
    build: Callable[..., object],  # noqa: PAN001 - each case builds a different public object
    argument: str,
    wrap: Callable[[tuple[str | int, ...]], object] | None,  # noqa: PAN001 - nests the tuple where the argument holds it
    items: tuple[str | int, ...],
    wrong: _WrongEntry,
    error: type[Exception],
    label: str,
    at: int,
) -> None:
    tuple_ = _with_item(items=items, item=wrong, at=at)
    with pytest.raises(error, match=rf"{label}\[{at}\] is {re.escape(repr(wrong))} "):
        build(**{argument: tuple_ if wrap is None else wrap(tuple_)})


@pytest.mark.parametrize(("build", "error", "match"), _WRONG_ENTRIES)
def test_a_wrong_entry_after_the_first_is_refused_by_name(
    *,
    build: Callable[[], object],  # noqa: PAN001 - each case builds a different public object
    error: type[Exception],
    match: str,
) -> None:
    with pytest.raises(error, match=match):
        build()


@pytest.fixture(scope="module")
def solved() -> tuple[Model, SolutionResult]:
    model = _model()
    return model, model.solve(params={"discount_factor": 0.9}, log_level="off")


_INITIAL = {
    "wealth": jnp.array([5.0]),
    "regime_id": jnp.array([0]),
    "period": jnp.array([0]),
}


def test_solve_refuses_a_wrong_params_key_after_the_first(
    *, solved: tuple[Model, SolutionResult]
) -> None:
    model, _ = solved
    with pytest.raises(InvalidParamsError, match="params has the key 1"):
        model.solve(
            params=_with_key(entries={"discount_factor": 0.9}, key=1, value=0.9),
            log_level="off",
        )


@pytest.mark.parametrize(
    ("initial_conditions", "match"),
    [
        pytest.param(
            _with_key(entries=_INITIAL, key=1, value=jnp.array([0])),
            "initial_conditions has the key 1",
            id="key",
        ),
        pytest.param(
            _with_value(entries=_INITIAL, key="x", value="y"),
            r"initial_conditions\['x'\] is 'y'",
            id="value",
        ),
    ],
)
def test_simulate_refuses_a_wrong_initial_condition_after_the_first(
    *,
    solved: tuple[Model, SolutionResult],
    initial_conditions: Mapping[str, Array],
    match: str,
) -> None:
    model, solution = solved
    with pytest.raises(InvalidInitialConditionsError, match=match):
        model.simulate(
            params={"discount_factor": 0.9},
            initial_conditions=initial_conditions,
            solution=solution,
            log_level="off",
            seed=0,
        )
    with pytest.raises(InvalidInitialConditionsError, match=match):
        model.validate_initial_conditions(
            params={"discount_factor": 0.9}, initial_conditions=initial_conditions
        )


@pytest.mark.parametrize(
    ("states", "match"),
    [
        pytest.param(
            _with_key(
                entries={"wealth": jnp.array([5.0])}, key=1, value=jnp.array([1.0])
            ),
            "states has the key 1",
            id="key",
        ),
        pytest.param(
            _with_value(entries={"wealth": jnp.array([5.0])}, key="x", value="y"),
            r"states\['x'\] is 'y'",
            id="value",
        ),
    ],
)
def test_lookup_policy_refuses_a_wrong_state_after_the_first(
    *,
    solved: tuple[Model, SolutionResult],
    states: Mapping[str, Array],
    match: str,
) -> None:
    model, solution = solved
    with pytest.raises(InvalidSimulationInputError, match=match):
        model.lookup_policy(
            params={"discount_factor": 0.9},
            solution=solution,
            period=0,
            regime_name="alive",
            states=states,
        )


@pytest.mark.parametrize("at", _POSITIONS)
def test_to_dataframe_refuses_a_wrong_target_name(
    *, solved: tuple[Model, SolutionResult], at: int
) -> None:
    model, solution = solved
    result = model.simulate(
        params={"discount_factor": 0.9},
        initial_conditions=_INITIAL,
        solution=solution,
        log_level="off",
        seed=0,
    )
    with pytest.raises(
        InvalidAdditionalTargetsError, match=rf"additional_targets\[{at}\] is 1 "
    ):
        result.to_dataframe(additional_targets=_with_item(items=_NAMES, item=1, at=at))


@pytest.mark.parametrize("dtype", ["U1", "complex64", "object"])
def test_fixed_params_rejects_nonnumeric_arrays(dtype: str) -> None:
    with pytest.raises(InvalidParamsError, match=r"params\['discount_factor'\]"):
        _model(fixed_params={"discount_factor": np.zeros(2, dtype=dtype)})


class _CustomGroup(UserMappingLeaf):
    pass


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("fixed", [False, True])
def test_params_reject_custom_leaf(*, nested: bool, fixed: bool) -> None:
    custom = _CustomGroup({"beta": 0.9})
    leaf = UserSequenceLeaf((1, custom)) if nested else custom
    params = {"discount_factor": leaf}
    path = r"params\['discount_factor'\]" + (r"\[1\]" if nested else "")
    expected = path + r".*_CustomGroup.*as_leaf"
    if fixed:
        with pytest.raises(InvalidParamsError, match=expected):
            _model(fixed_params=params)
    else:
        with pytest.raises(InvalidParamsError, match=expected):
            _model().solve(params=params, log_level="off")
