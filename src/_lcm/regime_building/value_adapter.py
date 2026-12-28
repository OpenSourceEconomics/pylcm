"""Hand user functions the numbers of value grids instead of their codes.

A `DiscreteGrid(values=...)` variable is a code `0..n-1` everywhere inside the
engine. `adapt_user_function` wraps a user function so that it receives the
values of the value-grid variables it reads, and, for a deterministic law or a
derived categorical of such a grid, so that the value it returns becomes the
code of the node it names. A value on no node becomes `MISSING_CAT_CODE`.

An argument `<name>_code` of any discrete variable `<name>`, declared by values
or by a category class, receives the code itself. For a category class the code
is what `<name>` holds as well. A stochastic process state `<name>` holds the
value of its node, and `<name>_code` receives that node's int32 position.

The wrapper publishes `DiscreteState` for every decoded argument and encoded
return, the annotation the engine's own nodes carry for codes, so the DAG sees
one annotation per node whichever function names it.
"""

import copy
import dataclasses
import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import cast, no_type_check

import jax.numpy as jnp
from dags import get_annotations, get_free_arguments

from _lcm.constraints.ir import Opaque
from _lcm.dtypes import name_of
from _lcm.gated_edge import GatedEdge
from _lcm.grids import Grid
from _lcm.identity_transition import _IdentityTransition
from _lcm.post_decision_bound import _PostDecisionLowerBound
from _lcm.processes import _ContinuousStochasticProcess
from _lcm.regime_building.schedules import RegimeTransitionLaw
from _lcm.regime_law import RegimeLaw, RegimeLaws
from _lcm.typing import AgeValue, EconFunctionArg, FunctionName, RegimeName
from _lcm.utils.ast_inspection import value_indexed_arrays
from _lcm.utils.containers import in_message_order
from _lcm.utils.error_messages import format_messages
from _lcm.utils.functools import is_user_function
from lcm._solver_api.shared_cache import SharedCache
from lcm.collective import CollectiveUtility, ProjectedRegimeValue
from lcm.condition import Condition
from lcm.decoupled import Decoupled
from lcm.exceptions import (
    InvalidFunctionOutputError,
    ModelInitializationError,
    RegimeInitializationError,
)
from lcm.grids import DiscreteGrid
from lcm.phased import Phased
from lcm.processes import JointNormalIIDProcess
from lcm.regime import (
    ConstraintEntry,
    FunctionEntry,
    StateEntry,
    StateTransitionEntry,
)
from lcm.regime import Regime as UserRegime
from lcm.transition import (
    AgeSpecializedFunction,
    AgeSpecializedGrid,
    DeterministicTransition,
    JointTransition,
    StochasticTransition,
)
from lcm.typing import StateOrActionName, UserFunction, ValueND

_CODE_ANNOTATION = "DiscreteState"


@dataclass(frozen=True)
class UnreadableProcessCode:
    """A process state whose node position a reading regime cannot supply."""

    reason: str
    """Why the reading regime has no node position to give."""


@dataclass(frozen=True, kw_only=True)
class StageClock:
    """The clock a user function's `period` is read through in a staged model.

    The engine runs over steps, the stages of each period in turn; a user function
    reads the period of the step.
    """

    n_stages: int
    """Number of stages in every period."""

    def decode(self, step: ValueND) -> ValueND:
        """Return the period of `step`."""
        return step // self.n_stages


# The grid a user function's argument is read through: a discrete grid, whose
# code the engine holds, the reading regime's process, whose node value the
# engine holds, or the clock of a staged model, whose step the engine holds.
type AdapterGrid = (
    DiscreteGrid | _ContinuousStochasticProcess | UnreadableProcessCode | StageClock
)

# The suffix of an argument that reads the code of a discrete variable.
CODE_SUFFIX = "_code"

# One entry of a regime's `functions`, `states`, `state_transitions`,
# `constraints` or `joint_transitions`.
type AdaptableEntry = (
    FunctionEntry
    | StateEntry
    | StateTransitionEntry
    | ConstraintEntry
    | Decoupled
    | JointTransition
    | frozendict[str, JointTransition | Phased]
)

# The model-level derived categoricals, as the user passes them to `Model`.
type DeclaredDerivedCategoricals = frozendict[FunctionName, DiscreteGrid]

# The adapters built for one model, keyed by every input of the adapter's
# constructor: the authored function, the encoding grid, and each argument's
# decoding grid, code variable, process grid and clock (grids by identity). An equal key
# means equal constructor inputs, so a shared adapter binds exactly as a fresh one.
# An age-specialized marker is keyed by itself, its encoding grid and every grid
# it binds; its adapted twin adapts each built function afresh.
type AdapterMemo = SharedCache[
    tuple[
        int,
        int,
        frozendict[str, int],
        frozendict[str, str],
        frozendict[str, int],
        StageClock | None,
    ]
    | tuple[int, int, frozendict[str, int]],
    tuple[UserFunction, ValueAdapter]
    | tuple[AgeSpecializedFunction, AgeSpecializedFunction],
]

# The attributes an adapter publishes itself and never takes from its function.
_ADAPTER_OWN_ATTRIBUTES: frozenset[str] = frozenset(
    {
        "func",
        "decoded",
        "encode",
        "__signature__",
        "__wrapped__",
        "__annotations__",
        "__annotate__",
        "__dict__",
        "__lcm_source__",
        "_reads",
    }
)


def collect_value_grids(
    *,
    regimes: frozendict[RegimeName, UserRegime],
    derived_categoricals: DeclaredDerivedCategoricals,
) -> frozendict[StateOrActionName, DiscreteGrid]:
    """Return the value grid of every variable a model declares by its values.

    A name declared with values in one place must be declared with the same
    values, numeric kind and tolerance wherever it appears, so one grid encodes
    a law's result whichever regime reads it next.

    Raises:
        RegimeInitializationError: If a name is a value grid in one declaration
            and differs in another, or a value grid meets a declaration that
            would read its codes.
        GridInitializationError: If a grid's values do not survive the
            precision in force, for instance collide once rounded to float32.

    """
    declared = (
        *_declared_discrete_grids(regimes=regimes),
        *(
            (name, "model", derived_categoricals[name])
            for name in sorted(derived_categoricals)
        ),
    )
    # A name's declarations by regime name, the model's own last.
    declarations = {
        name: tuple(
            (regime_name, grid)
            for declared_name, regime_name, grid in declared
            if declared_name == name
        )
        for name, _, _ in declared
    }
    value_grids = {
        name: value_grid
        for name, grids in declarations.items()
        for value_grid in [next((g for _, g in grids if g.values is not None), None)]
        if value_grid is not None
    }
    if mismatches := tuple(
        f"'{name}' is a `DiscreteGrid(values=...)` with values "
        f"{value_grids[name].values} and tolerance {value_grids[name].tolerance}, "
        f"but {mismatched} declare it differently. Declare it with the same "
        "values and tolerance everywhere. The numeric kind (all integers "
        "or all floats) must also match."
        for name in in_message_order(frozenset(value_grids))
        if (
            mismatched := [
                regime_name
                for regime_name, grid in declarations[name]
                if _value_grid_key(grid=grid) != _value_grid_key(grid=value_grids[name])
            ]
        )
    ):
        raise RegimeInitializationError(format_messages(mismatches))
    for name in in_message_order(frozenset(value_grids)):
        value_grid = value_grids[name]
        # A grid built at another precision holds its nodes at the model's
        # from here on; values that do not survive that precision raise now.
        value_grid.values_to_jax()
    frozen = frozendict(value_grids)
    if frozen:
        _fail_if_unsupported_reader(regimes=regimes, value_grids=frozen)
    return frozen


def collect_adapter_grids(
    *,
    regimes: frozendict[RegimeName, UserRegime],
    derived_categoricals: DeclaredDerivedCategoricals,
) -> frozendict[StateOrActionName, AdapterGrid]:
    """Return the grid of every discrete variable a user function can read.

    A variable declared by its values maps to its value grid, which decodes and
    encodes it. Every other discrete variable maps to one of its category grids,
    which only marks that `<name>_code` reads its code. A stochastic process
    state maps to a declaration of its process, on whose nodes `<name>_code`
    reads the position.

    Raises:
        RegimeInitializationError: If a regime declares a variable, function or
            constraint named `<name>_code` for a discrete variable `<name>`, or
            as `collect_value_grids` does.

    """
    value_grids = collect_value_grids(
        regimes=regimes,
        derived_categoricals=derived_categoricals,
    )
    # Any declaration of a category grid serves as the marker of its name.
    grids: dict[StateOrActionName, AdapterGrid] = {
        **_declared_process_grids(regimes=regimes),
        **derived_categoricals,
        **{name: grid for name, _, grid in _declared_discrete_grids(regimes=regimes)},
    }
    _fail_if_a_name_spells_a_code(regimes=regimes, discrete_names=frozenset(grids))
    _fail_if_a_condition_reads_a_code(regimes=regimes, discrete_names=frozenset(grids))
    return frozendict({**grids, **value_grids})


def bind_reading_regimes(
    *,
    value_grids: frozendict[StateOrActionName, AdapterGrid],
    regimes: frozendict[RegimeName, UserRegime],
) -> frozendict[RegimeName, frozendict[StateOrActionName, AdapterGrid]]:
    """Return, per reading regime, `value_grids` with each process bound to its own.

    A `<name>_code` argument reads the position of the value the reading regime
    holds, so its nodes are that regime's. Where the regime holds no process of
    that name, the name maps to an `UnreadableProcessCode`, which refuses a code
    read.

    Each regime binds its own copy of a process, so an adapter's process says
    which regime reads it, even where regimes share one declaration.

    A name that is a process in one regime and a discrete variable elsewhere is
    bound by the reading regime's own declaration: where the regime holds the
    process, its value is a node and `<name>_code` its position; elsewhere the
    name keeps its discrete grid, whose `<name>_code` is the category code.
    """
    process_names = frozenset(_declared_process_grids(regimes=regimes))
    return frozendict(
        {
            regime_name: frozendict(
                {
                    **value_grids,
                    **{
                        name: _local_binding(
                            regime=regime, name=name, global_grid=value_grids[name]
                        )
                        for name in process_names
                    },
                }
            )
            for regime_name, regime in regimes.items()
        }
    )


def process_code_reads(
    *,
    value_grids_by_regime: frozendict[
        RegimeName, frozendict[StateOrActionName, AdapterGrid]
    ],
    adapters: AdapterMemo,
) -> frozendict[
    RegimeName, frozendict[StateOrActionName, _ContinuousStochasticProcess]
]:
    """Return, per regime, the process states some adapter reads the position of.

    A regime's code readers are its own functions and the gates and fallbacks
    of the gated edges landing in it; each binds that regime's copy.
    """
    # An age-specialized marker's built functions read no position.
    read = {
        id(process)
        for _, adapter in adapters.entries.values()
        if isinstance(adapter, ValueAdapter)
        for process in adapter.positions.values()
    }
    return frozendict(
        {
            regime_name: frozendict(
                {
                    name: grid
                    for name, grid in grids.items()
                    if isinstance(grid, _ContinuousStochasticProcess)
                    and id(grid) in read
                }
            )
            for regime_name, grids in value_grids_by_regime.items()
        }
    )


def fail_if_a_fixed_entry_is_off_a_read_node(
    *,
    regimes: frozendict[RegimeName, UserRegime],
    process_code_reads: frozendict[
        RegimeName, frozendict[StateOrActionName, _ContinuousStochasticProcess]
    ],
) -> None:
    """Refuse an entry law that names one value off the nodes its target reads.

    A law that reads nothing has one value, known while the model builds. A
    target reading `<name>_code` takes the position of a node, so that value
    must be one of the target's nodes. A law that reads states is checked where
    the simulation draws it.

    Raises:
        ModelInitializationError: If such laws name a value on none of the
            target's nodes; one error names every such law, by source, state and
            target name.

    """
    errors: list[str] = []
    for source in in_message_order(regimes):
        transitions = regimes[source].state_transitions
        for name in in_message_order(frozenset(transitions)):
            entry = transitions[name]
            if not isinstance(entry, Mapping):
                continue
            for target in in_message_order(frozenset(entry)):
                law = entry[target]
                process = process_code_reads.get(target, {}).get(name)
                if (
                    process is None
                    or not callable(law)
                    or isinstance(law, StochasticTransition | Phased)
                    or [arg for arg in get_annotations(law) if arg != "return"]
                ):
                    continue
                nodes = jnp.asarray(process.to_jax())
                value = jnp.asarray(law(), dtype=nodes.dtype)
                if not bool(jnp.any(value == nodes)):
                    errors.append(
                        f"The entry law of '{name}' from regime '{source}' into "
                        f"regime '{target}' names {float(value)}, off the process's "
                        f"nodes {nodes.tolist()}: '{target}' reads its node "
                        f"position `{name}{CODE_SUFFIX}`, which exists only at a "
                        "node. Enter at one of its nodes."
                    )
    if errors:
        raise ModelInitializationError(format_messages(tuple(errors)))


def _local_binding(
    *, regime: UserRegime, name: StateOrActionName, global_grid: AdapterGrid
) -> AdapterGrid:
    """Return the grid `name` is read through in `regime`, by its own declaration."""
    local = _local_process(regime=regime, name=name)
    if isinstance(local, UnreadableProcessCode) and isinstance(
        global_grid, DiscreteGrid
    ):
        return global_grid
    return local


def _local_process(
    *, regime: UserRegime, name: StateOrActionName
) -> _ContinuousStochasticProcess | UnreadableProcessCode:
    """Return a copy of the process `regime` holds under `name`, or why it has none."""
    entry = regime.states.get(name)
    sides = (entry.solve, entry.simulate) if isinstance(entry, Phased) else (entry,)
    processes = [
        side for side in sides if isinstance(side, _ContinuousStochasticProcess)
    ]
    if not processes or len(processes) != len(sides):
        return UnreadableProcessCode(reason=f"the regime holds no process `{name}`")
    # Validation refuses two node-drawing phases with different laws, so the
    # phases of a process that stands on nodes share its nodes.
    unsafe = [process for process in processes if not _stands_on_nodes(process)]
    return copy.copy(unsafe[0] if unsafe else processes[0])


def declared_discrete_names(
    *,
    regimes: frozendict[RegimeName, UserRegime],
    derived_categoricals: DeclaredDerivedCategoricals,
) -> frozenset[StateOrActionName]:
    """Return the name of every variable whose code `<name>_code` is readable.

    Those are the declared discrete variables and the stochastic process states.
    """
    return (
        frozenset(derived_categoricals)
        | frozenset(name for name, _, _ in _declared_discrete_grids(regimes=regimes))
        | frozenset(_declared_process_grids(regimes=regimes))
    )


def _declared_process_grids(
    *, regimes: frozendict[RegimeName, UserRegime]
) -> frozendict[StateOrActionName, _ContinuousStochasticProcess]:
    """Return one declaration per process state name, both sides of `Phased`.

    A `<name>_code` read takes the node position from the value the process
    holds, which is exact only where that value is a node, so a declaration
    that simulates off its nodes or lacks fixed nodes is the one returned: the
    last such one by regime name, else the first declaration by regime name.
    """
    found: dict[StateOrActionName, _ContinuousStochasticProcess] = {}
    for regime_name in sorted(regimes):
        regime = regimes[regime_name]
        for name in sorted(regime.states):
            entry = regime.states[name]
            sides = (
                (entry.solve, entry.simulate) if isinstance(entry, Phased) else (entry,)
            )
            for side in sides:
                if not isinstance(side, _ContinuousStochasticProcess):
                    continue
                if name not in found or not _stands_on_nodes(side):
                    found[name] = side
    return frozendict(found)


def _stands_on_nodes(process: _ContinuousStochasticProcess) -> bool:
    """Whether every value the process holds is one of its fixed nodes."""
    return process.is_fully_specified and process.simulated_draws == "nodes"


def _declared_discrete_grids(
    *, regimes: frozendict[RegimeName, UserRegime]
) -> tuple[tuple[StateOrActionName, RegimeName, DiscreteGrid], ...]:
    """Return every discrete grid a regime declares, with its name and regime.

    Ordered by regime name, then by variable name; a carried state declares its
    grid on one side of `Phased`, and both sides are listed, solve first.
    """
    return tuple(
        (name, regime_name, side)
        for regime_name in sorted(regimes)
        for regime in (regimes[regime_name],)
        for name, entry in sorted(
            {
                **dict(regime.states),
                **dict(regime.actions),
                **dict(regime.derived_categoricals),
            }.items()
        )
        for side in (
            (entry.solve, entry.simulate) if isinstance(entry, Phased) else (entry,)
        )
        if isinstance(side, DiscreteGrid)
    )


def _fail_if_a_name_spells_a_code(
    *, regimes: frozendict[RegimeName, UserRegime], discrete_names: frozenset[str]
) -> None:
    """Raise where a declared name is `<name>_code` of a discrete variable."""
    collisions = sorted(
        f"'{name}' in regime '{regime_name}'"
        for regime_name, regime in regimes.items()
        for name in (
            *regime.states,
            *regime.actions,
            *regime.derived_categoricals,
            *regime.decomposed_functions,
            *regime.constraints,
        )
        if name.endswith(CODE_SUFFIX)
        and name.removesuffix(CODE_SUFFIX) in discrete_names
    )
    if collisions:
        raise RegimeInitializationError(
            f"{', '.join(collisions)} collides with the code of a discrete "
            f"variable: an argument `<name>{CODE_SUFFIX}` reads the code of the "
            "discrete variable `<name>`. Rename it."
        )


def _fail_if_a_condition_reads_a_code(
    *, regimes: frozendict[RegimeName, UserRegime], discrete_names: frozenset[str]
) -> None:
    """Raise where a condition constraint names `<name>_code` of a discrete variable.

    A condition is a tree of names the engine resolves against its own nodes,
    and no node holds a code under that name.
    """
    problems = sorted(
        f"the condition constraint '{name}' of '{regime_name}' reads `{read}`"
        for regime_name, regime in regimes.items()
        for name, entry in regime.constraints.items()
        if isinstance(entry, Condition)
        for read in sorted(entry.dependencies)
        if read.endswith(CODE_SUFFIX)
        and read.removesuffix(CODE_SUFFIX) in discrete_names
    )
    if problems:
        raise RegimeInitializationError(
            f"{'; '.join(problems)}. A condition cannot read the code of a "
            f"discrete variable; write the constraint as a function with the "
            f"argument `<name>{CODE_SUFFIX}`."
        )


def _value_grid_key(
    *, grid: DiscreteGrid
) -> tuple[tuple[int | float, ...] | None, float, bool | None]:
    """Return values, tolerance and numeric kind for one declared grid."""
    values = grid.values
    # Validated value grids are nonempty and hold only Python ints or floats.
    is_integer = None if values is None else isinstance(values[0], int)
    return values, grid.tolerance, is_integer


def adapt_user_function(
    *,
    func: UserFunction,
    value_grids: frozendict[StateOrActionName, AdapterGrid],
    encode: DiscreteGrid | None,
    adapters: AdapterMemo | None = None,
) -> UserFunction:
    """Wrap `func` to read values and, given `encode`, to return a code.

    Returns `func` itself when it reads no value-grid variable and `encode` is
    `None`.

    Args:
        func: The user function.
        value_grids: The value grid of every variable declared by its values.
        encode: The grid whose code the function's returned value names, for a
            deterministic law or a derived categorical of a value grid.
        adapters: The adapters already built for this model, so one authored
            function gets one adapter wherever it reads the same grids with the
            same encoding.

    Returns:
        The function the engine calls with codes.

    """
    # A finalized regime already holds adapters; re-adapting starts from the
    # user's function, so a regime reused in another model is wrapped once.
    if isinstance(func, ValueAdapter):
        func = func.func
    reads = _read_names(func)
    decoded = frozendict(
        {
            name: cast("DiscreteGrid", value_grids[grid_name])
            for name in reads
            if (grid_name := _value_grid_name(name=name, value_grids=value_grids))
            is not None
        }
    )
    codes = frozendict(
        {
            name: name.removesuffix(CODE_SUFFIX)
            for name in reads
            if name.endswith(CODE_SUFFIX)
            and name.removesuffix(CODE_SUFFIX) in value_grids
            and name not in value_grids
        }
    )
    positions = frozendict(
        {
            name: grid
            for name, variable in codes.items()
            if isinstance(
                grid := value_grids[variable],
                _ContinuousStochasticProcess | UnreadableProcessCode,
            )
        }
    )
    clock = value_grids.get("period") if "period" in reads else None
    clock = clock if isinstance(clock, StageClock) else None
    if not decoded and not codes and encode is None and clock is None:
        return func
    _fail_if_a_position_has_no_node(func=func, positions=positions, codes=codes)
    # The key covers every constructor input, so an equal key means equal
    # constructor inputs: one callable read in two regimes binds each regime's own
    # grids unless both regimes bind the same ones.
    key = (
        id(func),
        id(encode),
        frozendict({name: id(grid) for name, grid in decoded.items()}),
        codes,
        frozendict({name: id(grid) for name, grid in positions.items()}),
        clock,
    )
    known = None if adapters is None else adapters.get(key)
    if known is not None:
        return known[1]
    _fail_if_an_array_is_indexed_by_a_value(func=func, decoded=decoded)
    adapter = ValueAdapter(
        func=func,
        decoded=decoded,
        codes=codes,
        # `_fail_if_a_position_has_no_node` refused every unreadable position.
        positions=frozendict(
            {
                name: cast("_ContinuousStochasticProcess", grid)
                for name, grid in positions.items()
            }
        ),
        encode=encode,
        clock=clock,
    )
    if adapters is not None:
        # The adapter holds the function and every keyed grid, so no keyed id
        # can be reused while the memo lives.
        return adapters.get_or_build(key=key, build=lambda: (func, adapter))[1]
    return adapter


def adapt_regime_laws(
    *,
    laws: RegimeLaws,
    value_grids_by_regime: frozendict[
        RegimeName, frozendict[StateOrActionName, AdapterGrid]
    ],
    adapters: AdapterMemo | None = None,
) -> frozendict[RegimeName, RegimeLaw]:
    """Adapt every regime transition law to read the values of value grids.

    A law still returns a regime code or probabilities over regimes, so nothing
    it returns is encoded. A regime name and a terminal law read nothing. The
    transition reads the source regime's states; a gated edge's gate and
    fallbacks read the states of the target it lands in.
    """
    adapters = SharedCache() if adapters is None else adapters
    return frozendict(
        {
            name: law
            if not value_grids_by_regime[name] or law.terminal
            else _adapt_regime_law(
                law=law,
                source=name,
                value_grids_by_regime=value_grids_by_regime,
                adapters=adapters,
            )
            for name, law in laws.items()
        }
    )


def _adapt_regime_law(
    *,
    law: RegimeLaw,
    source: RegimeName,
    value_grids_by_regime: frozendict[
        RegimeName, frozendict[StateOrActionName, AdapterGrid]
    ],
    adapters: AdapterMemo,
) -> RegimeLaw:
    """Adapt the source law and target-dated gate callbacks."""
    transition = (
        law.transition
        if isinstance(law.transition, str)
        else cast(
            "RegimeTransitionLaw",
            adapt_entry(
                entry=cast("AdaptableEntry", law.transition),
                value_grids=value_grids_by_regime[source],
                encode=None,
                adapters=adapters,
            ),
        )
    )
    gated_edges = {
        target: _adapt_gated_edge(
            edge=edge,
            value_grids=value_grids_by_regime[target],
            adapters=adapters,
        )
        for target, edge in law.gated_edges.items()
    }
    if transition is law.transition and all(
        gated_edges[target] is edge for target, edge in law.gated_edges.items()
    ):
        return law
    return dataclasses.replace(
        law,
        transition=transition,
        gated_edges=frozendict(gated_edges),
    )


def adapt_collective_utility(
    *,
    declaration: CollectiveUtility,
    engine_functions: frozendict[FunctionName, UserFunction | Phased | None],
    value_grids: frozendict[StateOrActionName, AdapterGrid],
    adapters: AdapterMemo,
) -> CollectiveUtility:
    """Return the collective utility declaration with the bodies the engine runs.

    Each member's body is the adapted `utility_<s>` the engine holds, so the
    declaration and the engine name one object, and each Pareto weight reads
    values. A declaration that reads no value grid is returned as declared.
    """
    utilities = {
        member: None
        if body is None
        else cast(
            "UserFunction | Phased",
            engine_functions.get(f"utility_{member}", body),
        )
        for member, body in declaration.utilities.items()
    }
    objective = declaration.objective
    if objective is not None:
        weights = {
            member: adapt_user_function(
                func=weight, value_grids=value_grids, encode=None, adapters=adapters
            )
            if is_user_function(weight)
            else weight
            for member, weight in objective.weights.items()
        }
        if any(weights[s] is not w for s, w in objective.weights.items()):
            objective = dataclasses.replace(objective, weights=weights)
    if objective is declaration.objective and all(
        utilities[s] is body for s, body in declaration.utilities.items()
    ):
        return declaration
    return dataclasses.replace(declaration, utilities=utilities, objective=objective)


def _adapt_gated_edge(
    *,
    edge: GatedEdge,
    value_grids: frozendict[StateOrActionName, AdapterGrid],
    adapters: AdapterMemo,
) -> GatedEdge:
    """Adapt a gated edge's gate and its routes' fallbacks.

    The edge is kept as declared if none of them changes.
    """
    gate = adapt_user_function(
        func=edge.gate, value_grids=value_grids, encode=None, adapters=adapters
    )
    fallbacks = {
        name: _adapt_reference(
            reference=route.fallback, value_grids=value_grids, adapters=adapters
        )
        for name, route in edge.legs.items()
    }
    if gate is edge.gate and all(
        fallbacks[name] is route.fallback for name, route in edge.legs.items()
    ):
        return edge
    return dataclasses.replace(
        edge,
        gate=gate,
        legs=frozendict(
            {
                name: dataclasses.replace(route, fallback=fallbacks[name])
                for name, route in edge.legs.items()
            }
        ),
    )


def _adapt_reference(
    *,
    reference: ProjectedRegimeValue | Phased,
    value_grids: frozendict[StateOrActionName, AdapterGrid],
    adapters: AdapterMemo,
) -> ProjectedRegimeValue | Phased:
    """Adapt a projection: it reads values and returns each value-grid state's code.

    A projection lands on the reference regime's state of the same name, whose
    grid is the model's one grid of that name.
    """
    if isinstance(reference, Phased):
        solve, simulate = (
            _adapt_reference(reference=side, value_grids=value_grids, adapters=adapters)
            for side in (reference.solve, reference.simulate)
        )
        if solve is reference.solve and simulate is reference.simulate:
            return reference
        return Phased(solve=solve, simulate=simulate)
    projection = {
        name: adapt_user_function(
            func=func,
            value_grids=value_grids,
            encode=encoding_grid(value_grids=value_grids, name=name),
            adapters=adapters,
        )
        for name, func in reference.projection.items()
    }
    if all(projection[name] is func for name, func in reference.projection.items()):
        return reference
    return dataclasses.replace(reference, projection=projection)


def adapt_entry(  # noqa: C901, PLR0911 - one case per kind of declaration
    *,
    entry: AdaptableEntry,
    value_grids: frozendict[StateOrActionName, AdapterGrid],
    encode: DiscreteGrid | None,
    adapters: AdapterMemo | None = None,
) -> AdaptableEntry:
    """Adapt every user function inside one regime slot entry.

    Walks `Phased` sides, per-target mappings, both functions of a `Decoupled` Koopmans
    aggregator, the function of a `DeterministicTransition`, the callables of a
    `JointTransition`, the probability function of a `StochasticTransition`, which is
    decoded only: it returns probabilities over codes, every function an
    `AgeSpecializedFunction` builds, and the producer of a post-decision lower bound,
    which the regime publishes as a function of its own. With `adapters`, one authored
    function gets one adapter wherever it appears, so a function shared by both phases
    stays one function.
    """
    # A regime finalized for another model holds that model's adapters, so every
    # entry is walked, also where this model has no grid to read through. A grid
    # declares no function. A condition is a tree of names, not a function; the
    # model refuses one that reads a value or a code, and one that reads the period
    # of a staged model reads it through the clock as a function does, offering a
    # solver no structure. In a regime with several members, the member bodies are
    # adapted as the regime's `utility_<s>` functions. An identity law maps
    # codes to codes exactly as it maps values to values.
    if isinstance(entry, Condition):
        expression = entry.expression
        func = expression.func if isinstance(expression, Opaque) else entry
        adapted_condition = adapt_user_function(
            func=func,
            value_grids=clock_grids(value_grids),
            encode=None,
            adapters=adapters,
        )
        if adapted_condition is func:
            return entry
        return (
            adapted_condition
            if isinstance(adapted_condition, Condition)
            else Condition.from_callable(adapted_condition)
        )
    if isinstance(
        entry,
        CollectiveUtility
        | _IdentityTransition
        | AgeSpecializedGrid
        | Grid
        | JointNormalIIDProcess
        | None,
    ):
        return entry
    adapters = SharedCache() if adapters is None else adapters
    if isinstance(entry, AgeSpecializedFunction):
        return _adapt_age_specialized(
            entry=entry, value_grids=value_grids, encode=encode, adapters=adapters
        )
    if isinstance(entry, Phased):
        return _adapt_phased(
            entry=entry, value_grids=value_grids, encode=encode, adapters=adapters
        )
    if isinstance(entry, _PostDecisionLowerBound):
        return _adapt_lower_bound(
            entry=entry, value_grids=value_grids, adapters=adapters
        )
    if isinstance(entry, Mapping):
        adapted = {
            key: adapt_entry(
                entry=value, value_grids=value_grids, encode=encode, adapters=adapters
            )
            for key, value in entry.items()
        }
        if all(adapted[key] is value for key, value in entry.items()):
            return entry
        return cast("AdaptableEntry", frozendict(adapted))
    if isinstance(entry, Decoupled):
        return _adapt_decoupled(entry=entry, value_grids=value_grids, adapters=adapters)
    if isinstance(entry, JointTransition):
        return _adapt_joint(entry=entry, value_grids=value_grids, adapters=adapters)
    if isinstance(entry, StochasticTransition | DeterministicTransition):
        # A stochastic law returns probabilities over codes, never a value.
        func = adapt_user_function(
            func=entry.func,
            value_grids=value_grids,
            encode=None if isinstance(entry, StochasticTransition) else encode,
            adapters=adapters,
        )
        return entry if func is entry.func else dataclasses.replace(entry, func=func)
    return adapt_user_function(
        func=cast("UserFunction", entry),
        value_grids=value_grids,
        encode=encode,
        adapters=adapters,
    )


# A container whose parts all come back unchanged is returned as declared: other
# checks compare declarations, such as a member's utility, by identity.


def _adapt_phased(
    *,
    entry: Phased,
    value_grids: frozendict[StateOrActionName, AdapterGrid],
    encode: DiscreteGrid | None,
    adapters: AdapterMemo,
) -> Phased:
    """Adapt both sides of a `Phased` entry, keeping the entry if neither changes."""
    solve, simulate = (
        adapt_entry(
            entry=side, value_grids=value_grids, encode=encode, adapters=adapters
        )
        for side in (entry.solve, entry.simulate)
    )
    if solve is entry.solve and simulate is entry.simulate:
        return entry
    return Phased(solve=solve, simulate=simulate)


def _adapt_lower_bound(
    *,
    entry: _PostDecisionLowerBound,
    value_grids: frozendict[StateOrActionName, AdapterGrid],
    adapters: AdapterMemo,
) -> _PostDecisionLowerBound:
    """Adapt the producer of a lower bound, keeping the entry if nothing changes."""
    if not callable(entry.lower_bound):
        return entry
    lower_bound = cast(
        "UserFunction",
        adapt_entry(
            entry=cast("UserFunction", entry.lower_bound),
            value_grids=value_grids,
            encode=None,
            adapters=adapters,
        ),
    )
    if lower_bound is entry.lower_bound:
        return entry
    return dataclasses.replace(entry, lower_bound=lower_bound)


def _adapt_age_specialized(
    *,
    entry: AgeSpecializedFunction,
    value_grids: frozendict[StateOrActionName, AdapterGrid],
    encode: DiscreteGrid | None,
    adapters: AdapterMemo,
) -> AgeSpecializedFunction:
    """Return a marker whose `build(age)` adapts the function the entry builds.

    The marker's contract gives every age's function one call signature, so
    every age is adapted alike and the signature key carries over unchanged. One
    marker gets one adapted marker per encoding and set of grids, so a marker
    shared by both phases stays one and a marker read in two regimes binds each
    regime's own grids.
    """
    # As for a function, re-adapting starts from the factory the user wrote.
    build = entry.build.build if isinstance(entry.build, AdaptedBuild) else entry.build
    if not value_grids and build is entry.build:
        return entry
    key = (
        id(entry),
        id(encode),
        frozendict({name: id(grid) for name, grid in value_grids.items()}),
    )
    known = adapters.get(key)
    if known is not None:
        return cast("AgeSpecializedFunction", known[1])
    adapted = dataclasses.replace(
        entry,
        build=AdaptedBuild(
            build=build, value_grids=frozendict(value_grids), encode=encode
        )
        if value_grids
        else build,
    )
    # The marker is kept with its adapted twin, which holds every keyed grid, so
    # no keyed id can be reused while the memo lives.
    adapters.get_or_build(key=key, build=lambda: (entry, adapted))
    return adapted


@dataclass(frozen=True, kw_only=True, eq=False)
class AdaptedBuild:
    """The `build` of an age-specialized marker whose functions read codes.

    A frozen callable instance for the reason `ValueAdapter` is one: a function
    defined per model build would be pinned by the beartype claw's memo.
    """

    build: Callable[[float], UserFunction]
    """The marker's own factory, which builds functions that read values."""
    value_grids: frozendict[StateOrActionName, AdapterGrid]
    """The grid of every variable a built function can read the value or code of."""
    encode: DiscreteGrid | None
    """The grid whose code a built function's returned value names, if any."""

    def __call__(self, age: AgeValue) -> UserFunction:
        func = adapt_user_function(
            func=self.build(age), value_grids=self.value_grids, encode=self.encode
        )
        # The process states whose positions simulation tracks are collected
        # from the adapters built with the model, before any marker is built.
        if isinstance(func, ValueAdapter) and func.positions:
            reads = ", ".join(f"`{name}`" for name in sorted(func.positions))
            name = getattr(func.func, "__name__", type(func.func).__name__)
            raise RegimeInitializationError(
                f"The age-specialized function '{name}' reads {reads}, "
                "the node position of a process state, which an age-specialized "
                "function cannot read. Read it in a plain function."
            )
        return func


def _adapt_joint(
    *,
    entry: JointTransition,
    value_grids: frozendict[StateOrActionName, AdapterGrid],
    adapters: AdapterMemo,
) -> JointTransition:
    """Adapt a joint lottery: each output returns its state's code.

    The probabilities and a callable support read values; a literal support is
    the author's own numbers, which the outputs read as declared.
    """
    probabilities = adapt_user_function(
        func=entry.probabilities,
        value_grids=value_grids,
        encode=None,
        adapters=adapters,
    )
    support = (
        adapt_user_function(
            func=cast("UserFunction", entry.support),
            value_grids=value_grids,
            encode=None,
            adapters=adapters,
        )
        if callable(entry.support)
        else entry.support
    )
    outputs = {
        name: adapt_user_function(
            func=func,
            value_grids=value_grids,
            encode=encoding_grid(value_grids=value_grids, name=name),
            adapters=adapters,
        )
        for name, func in entry.outputs.items()
    }
    if (
        probabilities is entry.probabilities
        and support is entry.support
        and all(outputs[name] is func for name, func in entry.outputs.items())
    ):
        return entry
    return dataclasses.replace(
        entry, probabilities=probabilities, support=support, outputs=outputs
    )


def _adapt_decoupled(
    *,
    entry: Decoupled,
    value_grids: frozendict[StateOrActionName, AdapterGrid],
    adapters: AdapterMemo,
) -> Decoupled:
    """Adapt the objective and the value, keeping the entry if neither changes."""
    objective, value = (
        adapt_entry(entry=part, value_grids=value_grids, encode=None, adapters=adapters)
        for part in (entry.objective, entry.value)
    )
    if objective is entry.objective and value is entry.value:
        return entry
    return Decoupled(
        objective=cast("UserFunction | Phased", objective),
        value=cast("UserFunction", value),
    )


@dataclass(frozen=True, kw_only=True, eq=False)
class ValueAdapter:
    """A user function the engine calls with the codes of value grids.

    A frozen callable instance rather than a nested function: the beartype claw
    memoizes every function it decorates, so a function defined per model build
    would pin that build's user function after the model is dropped. It sets no
    `__wrapped__`, so nothing that unwraps callables reaches the function that
    reads values.
    """

    func: UserFunction
    """The user function, which reads values."""
    decoded: frozendict[str, DiscreteGrid]
    """The grid of each argument the function reads as a value."""
    codes: frozendict[str, StateOrActionName] = frozendict({})
    """The variable each `<name>_code` argument reads the code of."""
    positions: frozendict[str, _ContinuousStochasticProcess] = frozendict({})
    """The process of each `<name>_code` argument whose variable holds a node value."""
    encode: DiscreteGrid | None
    """The grid whose code the returned value names, if any."""
    clock: StageClock | None = None
    """The clock `period` is read through, in a model with several stages."""

    def __post_init__(self) -> None:
        # The function's own attributes, declaration markers such as a case
        # piece's among them, stay visible on the adapter that stands in for it.
        for name, value in getattr(self.func, "__dict__", {}).items():
            if name not in _ADAPTER_OWN_ATTRIBUTES:
                object.__setattr__(self, name, value)
        for name in ("__module__", "__name__", "__qualname__", "__doc__"):
            value = getattr(self.func, name, None)
            if value is not None:
                object.__setattr__(self, name, value)
        # Array subscripts are read off the source of the function the user wrote.
        object.__setattr__(self, "__lcm_source__", self.func)
        # A `partial` keeps the keywords it fixes in its signature; the adapter
        # publishes only the arguments the engine supplies, and a `<name>_code`
        # argument as the variable `<name>` whose code the engine holds.
        free = _read_names(self.func)
        object.__setattr__(self, "_reads", free)
        code_reads = {
            *self.decoded,
            *(
                variable
                for name, variable in self.codes.items()
                if name not in self.positions
            ),
        }
        annotations = {
            self.codes.get(name, name): _CODE_ANNOTATION
            if self.codes.get(name, name) in code_reads
            else annotation
            for name, annotation in get_annotations(self.func).items()
            if name in free
        }
        return_annotation = get_annotations(self.func).get("return")
        if self.encode is not None:
            return_annotation = _CODE_ANNOTATION
        if return_annotation is not None:
            annotations["return"] = return_annotation
        signature = inspect.signature(self.func)
        published: dict[str, inspect.Parameter] = {}
        for parameter in signature.parameters.values():
            name = self.codes.get(parameter.name, parameter.name)
            if parameter.name in free and name not in published:
                published[name] = parameter.replace(
                    name=name,
                    annotation=annotations.get(name, parameter.annotation),
                )
        object.__setattr__(
            self,
            "__signature__",
            signature.replace(
                parameters=list(published.values()),  # noqa: MOR002 - signature parameter order is the function's declaration
                return_annotation=annotations.get(
                    "return", signature.return_annotation
                ),
            ),
        )
        # `concatenate_functions` reads `__annotations__`, not `__signature__`.
        object.__setattr__(self, "__annotations__", annotations)

    @no_type_check
    def __call__(self, **kwargs: EconFunctionArg) -> ValueND:
        result = self.func(
            **{
                name: _node_position(
                    process=self.positions[name], value=kwargs[self.codes[name]]
                )
                if name in self.positions
                else kwargs[self.codes[name]]
                if name in self.codes
                else self.decoded[name].decode(kwargs[name])
                if name in self.decoded
                else self.clock.decode(kwargs[name])
                if self.clock is not None and name == "period"
                else kwargs[name]
                for name in self._reads
            }
        )
        if self.encode is None:
            return result
        try:
            return self.encode.encode(result)
        except TypeError as error:
            # An integer value grid refuses a non-integer dtype, which is static.
            msg = f"{name_of(self.func)} returned a value of the wrong kind: {error}"
            raise InvalidFunctionOutputError(msg) from error


def _node_position(*, process: _ContinuousStochasticProcess, value: ValueND) -> ValueND:
    """Return the int32 position of the node a process value stands on."""
    coordinate = jnp.clip(process.get_coordinate(value), 0, process.n_points - 1)
    return jnp.rint(coordinate).astype(jnp.int32)


def _fail_if_a_position_has_no_node(
    *,
    func: UserFunction,
    positions: frozendict[str, _ContinuousStochasticProcess | UnreadableProcessCode],
    codes: frozendict[str, StateOrActionName],
) -> None:
    """Raise where `func` reads the node position of a process that may hold none.

    A process holds a node value while the model solves. A simulation drawing
    from the continuous law realises values between the nodes, and a process
    parameterized at runtime has no nodes while the model builds.
    """
    problems = [
        f"`{name}` ({process.reason})"
        if isinstance(process, UnreadableProcessCode)
        else f"`{name}` (fix the parameters of `{codes[name]}` at construction)"
        if not process.is_fully_specified
        else f"`{name}` (declare `{codes[name]}` with `simulated_draws='nodes'`)"
        for name in _read_names(func)
        if (process := positions.get(name)) is not None
        and (
            isinstance(process, UnreadableProcessCode) or not _stands_on_nodes(process)
        )
    ]
    if problems:
        func_name = getattr(func, "__name__", type(func).__name__)
        raise RegimeInitializationError(
            f"'{func_name}' reads the node position of a process that does not "
            f"always stand on a node: {', '.join(problems)}."
        )


def _read_names(func: UserFunction) -> tuple[str, ...]:
    """Return the names a user function reads, without a `partial`'s fixed ones."""
    return get_free_arguments(func, return_immutables=True)


def _value_grid_name(
    *, name: str, value_grids: frozendict[StateOrActionName, AdapterGrid]
) -> StateOrActionName | None:
    """Return the value grid an argument reads: `x` or the next state `next_x`."""
    for grid_name in (name, name.removeprefix("next_")):
        grid = value_grids.get(grid_name)
        if isinstance(grid, DiscreteGrid) and grid.values is not None:
            return grid_name
    return None


def clock_grids(
    value_grids: frozendict[StateOrActionName, AdapterGrid],
) -> frozendict[StateOrActionName, AdapterGrid]:
    """Return only the clock of a staged model, or nothing in an unstaged one."""
    clock = value_grids.get("period")
    return frozendict({"period": clock} if isinstance(clock, StageClock) else {})


def encoding_grid(
    *, value_grids: frozendict[StateOrActionName, AdapterGrid], name: str
) -> DiscreteGrid | None:
    """Return the value grid a returned value of `name` is encoded on, if any."""
    grid = value_grids.get(name)
    return grid if isinstance(grid, DiscreteGrid) and grid.values is not None else None


def _fail_if_an_array_is_indexed_by_a_value(
    *, func: UserFunction, decoded: frozendict[str, DiscreteGrid]
) -> None:
    """Raise where `func` indexes an array argument by a value-grid variable's value.

    An array is laid out over a variable's codes, so its position is the code;
    reading `<name>_code` gives it.
    """
    found = value_indexed_arrays(
        func=func,
        names=frozenset(name for name in decoded if not name.startswith("next_")),
    )
    if found:
        func_name = getattr(func, "__name__", type(func).__name__)
        reads = ", ".join(
            f"`{array}[{name}]` (write `{array}[{name}{CODE_SUFFIX}]`)"
            for array, name in found
        )
        raise RegimeInitializationError(
            f"'{func_name}' indexes an array by the value of a value grid: {reads}. "
            f"An array's positions are a variable's codes; read the code as the "
            f"argument `<name>{CODE_SUFFIX}`."
        )


def _fail_if_unsupported_reader(
    *,
    regimes: frozendict[RegimeName, UserRegime],
    value_grids: frozendict[StateOrActionName, DiscreteGrid],
) -> None:
    """Raise where a value grid meets a declaration that would read its codes."""
    problems = sorted(
        f"the condition constraint '{name}' of '{regime_name}'"
        for regime_name, regime in regimes.items()
        for name, entry in regime.constraints.items()
        if isinstance(entry, Condition) and entry.dependencies & set(value_grids)
    )
    if problems:
        raise RegimeInitializationError(
            "Value grids are not supported where these declarations read them: "
            + "; ".join(problems)
            + ". Declare these variables with a category class."
        )
