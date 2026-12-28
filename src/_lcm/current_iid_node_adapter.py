"""Solve current-IID shocks read by an endogenous-grid regime on the node-state axis.

A group named in `Regime.shocks` by a regime whose solver is not `GridSearch` leaves
the current-IID route. Each of its shocks becomes an internal IID node state of every
regime that reads the group, so the ordinary node-state machinery solves every shape it
admits: several states, discrete states and actions, chains of dates, floors. The
parent's continuation integrates the node axis with the rule weights.

The adapter keeps the `shocks=` contract at the model boundary:

- published values integrate every node axis with its rule weights, so no value
  carries a shock axis;
- simulation realises each shock from the addressed stream of the current-IID route
  and applies `BaseInnovations` / `PhysicalValues` inputs with its override producer,
  then hands the physical paths to the node-state simulation;
- regimes, state listings and simulated panels show each group as declared: a reader
  lists the group in `shocks`, has no state for its shocks, and its panel carries the
  realised shocks beside the actions.
"""

import copy
import dataclasses
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from functools import partial
from typing import ClassVar, cast

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jaxtyping import Bool, Float, Int32, UInt32

from _lcm.current_iid import CurrentIIDDrawPlan, _draw_base_value
from _lcm.engine import PeriodRegimeSimulationData
from _lcm.processes.iid import _IIDProcess
from _lcm.shock_registry import ShockBinding
from _lcm.simulation.agent_groups import AgentRows
from _lcm.simulation.current_iid_overrides import (
    has_valid_override_shape,
    split_current_iid_inputs,
)
from _lcm.simulation.initial_conditions import resolve_initial_periods
from _lcm.simulation.memory import SimulationMemory, run_simulation_producer
from _lcm.simulation.random import create_simulation_key, draw_random_seed
from _lcm.simulation.random_address import AddressWords, RandomAddress, draw_row_keys
from _lcm.simulation.time_inputs import lower_initial_time
from _lcm.solution.host_values import (
    DerivedValueEntry,
    HostValueEntry,
    derived_read_view,
    is_device_read_view,
)
from _lcm.solution.native_values import is_native_value_entry
from _lcm.time import TimeAxis, step_count
from _lcm.transition_plans import TargetTransitionPlans
from _lcm.typing import (
    PRNGKeyND,
    ReadOnlyHostArray,
    RegimeNamesToIds,
    frozen_host_array,
    read_only_host_array,
)
from _lcm.utils.containers import by_position, in_message_order
from _lcm.utils.error_messages import format_messages
from lcm._solver_api.contract import ValueArraySchema
from lcm._solver_api.entries import _LazyEntry
from lcm._solver_api.identity import AxisDescriptor, AxisRole
from lcm._solver_api.result import _NODE_AXIS_SOLUTION, SolutionResult
from lcm._solver_api.shared_cache import SharedCache
from lcm._solver_api.stores import ValueStore
from lcm.exceptions import InvalidSimulationInputError, ShockDeclarationError
from lcm.processes import LogNormalIIDProcess, NormalIIDProcess, UniformIIDProcess
from lcm.regime import Regime
from lcm.result import SimulationResult
from lcm.shocks import (
    BaseInnovations,
    Discrete,
    EqualSpaced,
    EqualSpacedUniform,
    GaussHermite,
    Law,
    LogNormal,
    MonteCarlo,
    Normal,
    PhysicalValues,
    Product,
    QuasiMonteCarlo,
    ShockGroup,
    ShockGroupName,
    ShockName,
    ShockOverride,
    ShockPathsInput,
    SimulationInitialConditionsInput,
    Uniform,
    _ConditionedLookup,
    _Independence,
)
from lcm.solvers import GridSearch
from lcm.state_conditioned import StateConditioned
from lcm.typing import (
    BoolND,
    Float1D,
    FloatND,
    IntND,
    RegimeName,
    ScalarFloat,
    ScalarInt,
    StateName,
    UserInitialConditions,
    UserSeed,
)
lazy from _lcm.persistence.solution import DiskValueEntry, LoadedValueEntry

type _RowWords = UInt32[jax.Array | np.ndarray, " rows"]
type _Word = UInt32[jax.Array, ""]
type _RowPeriodInts = Int32[jax.Array | np.ndarray, "rows periods"]
type _RowPeriodFloats = Float[jax.Array | np.ndarray, "rows periods"]
type _RowPeriodFlags = Bool[jax.Array | np.ndarray, "rows periods"]

# Attribute of a published result that holds the solve's node-axis result.


@dataclass(frozen=True, kw_only=True)
class NodeAxisInputs:
    """Original tagged banks for fixed-law node states, gathered at consumption."""

    groups: frozendict[ShockGroupName, ShockGroup]
    """Fixed producing laws of adapted groups."""
    regime_shocks: frozendict[RegimeName, tuple[ShockGroupName, ...]]
    """Groups consumed by each reader."""
    entries: frozendict[ShockName, ShockOverride]
    """Original entry-only vectors."""
    paths: frozendict[ShockName, ShockOverride]
    """Original common or agent-by-period banks, superseding entries."""
    starts: ReadOnlyHostArray
    """Entry periods in original caller order."""
    ages: TimeAxis
    """The original scientific clock, retaining its canonical dtype."""

    def __post_init__(self) -> None:
        tagged = (
            ("entries", False, self.entries),
            ("paths", True, self.paths),
        )
        errors = tuple(
            f"Current-IID {'path' if dated else 'entry'} {name!r} "
            f"has invalid shape {np.shape(inputs[name].values)}."
            for _, dated, inputs in tagged
            for name in in_message_order(inputs)
            if not has_valid_override_shape(
                shape=np.shape(inputs[name].values),
                dated=dated,
                n_rows=len(self.starts),
            )
        )
        if errors:
            raise InvalidSimulationInputError(format_messages(errors))
        for field_name, _, inputs in tagged:
            object.__setattr__(
                self,
                field_name,
                frozendict(
                    {
                        name: type(item)(values=read_only_host_array(value=item.values))
                        for name, item in inputs.items()
                    }
                ),
            )

    def realise(
        self,
        *,
        key: PRNGKeyND,
        rows: np.ndarray,
        periods: np.ndarray,
        regime_ids: np.ndarray,
        regime_names_to_ids: RegimeNamesToIds,
        memory: SimulationMemory | None,
        read_targets: frozendict[ShockName, tuple[int, ...]] | None = None,
    ) -> tuple[frozendict[ShockName, FloatND], SimulationMemory | None]:
        """Realise one actual period per original row, masking before the producer.

        Returns the physical values with the memory holding them.
        """
        rows = np.minimum(rows, len(self.starts) - 1)
        readers_by_group = frozendict(
            {
                group_name: tuple(
                    regime_names_to_ids[name]
                    for name in by_position(
                        items=self.regime_shocks,
                        position=lambda name: regime_names_to_ids[name],
                    )
                    if group_name in self.regime_shocks[name]
                )
                for group_name in self.groups
            }
        )

        def consumed_by(*, group_name: ShockGroupName, name: ShockName) -> np.ndarray:
            return np.isin(
                regime_ids,
                readers_by_group[group_name]
                if read_targets is None
                else read_targets.get(name, ()),
            )

        # Check every path before the first producer runs: a refusal never follows
        # a producer that has already charged `memory`.
        errors = tuple(
            f"Current-IID path {name!r} does not cover a consumed period."
            for group_name in in_message_order(self.groups)
            for name in self.groups[group_name].order
            if name in self.paths
            and np.any(
                consumed_by(group_name=group_name, name=name)
                & (periods >= np.shape(self.paths[name].values)[-1])
            )
        )
        if errors:
            raise InvalidSimulationInputError(format_messages(errors))
        physical = {}
        for group_name, group in self.groups.items():
            supplied, active, kinds = {}, {}, {}
            for name in group.order:
                consumed = consumed_by(group_name=group_name, name=name)
                item = self.paths.get(name, self.entries.get(name))
                if item is None:
                    continue
                payload = np.asarray(item.values)
                if name in self.paths:
                    covered = periods < payload.shape[-1]
                    columns = np.minimum(periods, payload.shape[-1] - 1)
                    values = (
                        payload[columns]
                        if payload.ndim == 1
                        else payload[rows, columns]
                    )
                    enabled = consumed & covered & (self.starts[rows] <= periods)
                else:
                    values = payload[rows]
                    enabled = consumed & (self.starts[rows] == periods)
                supplied[name] = frozen_host_array(values[:, None])
                active[name] = frozen_host_array(enabled[:, None])
                kinds[name] = (
                    BaseInnovations
                    if isinstance(item, BaseInnovations)
                    else PhysicalValues
                )
            keys = {}
            for name in group.shocks:
                keys[name], memory = run_simulation_producer(
                    memory=memory,
                    function=_addressed_cell_keys,
                    arguments=frozendict(
                        {
                            "key": key,
                            "address_words": read_only_host_array(
                                value=RandomAddress(kind="shock", name=name).words(),
                                dtype=np.uint32,
                            ),
                            "row_high": frozen_host_array(
                                (rows.astype(np.uint64) >> np.uint64(32)).astype(
                                    np.uint32
                                )
                            ),
                            "row_low": frozen_host_array(
                                (rows.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(
                                    np.uint32
                                )
                            ),
                            "periods": frozen_host_array(periods.astype(np.uint32)),
                        }
                    ),
                )
            (values, valid), memory = run_simulation_producer(
                memory=memory,
                function=_cell_program(
                    group_name=group_name,
                    group=group,
                    kinds=frozendict(kinds),
                    flattened=True,
                ),
                arguments=frozendict(
                    {
                        "cell_keys": frozendict(keys),
                        "periods": frozen_host_array(periods[:, None].astype(np.int32)),
                        "ages": frozen_host_array(
                            np.asarray(self.ages.values)[periods, None]
                        ),
                        "supplied": frozendict(supplied),
                        "enabled": frozendict(active),
                    }
                ),
            )
            if not bool(valid):
                raise InvalidSimulationInputError(
                    f"Shock inputs for group {group_name!r} are invalid "
                    "under its law at a consumed cell: a supplied physical value lies "
                    "outside the law's support, or a base coordinate is not finite."
                )
            physical.update(values)
        return frozendict(physical), memory

    def transition_shocks(
        self,
        *,
        key: PRNGKeyND,
        period: int,
        regime_ids: IntND,
        in_source: BoolND,
        agent_slice: slice | AgentRows,
        regime_names_to_ids: RegimeNamesToIds,
        argument_names: tuple[str, ...],
        transition_plans: TargetTransitionPlans,
        memory: SimulationMemory | None,
    ) -> tuple[frozendict[str, FloatND], SimulationMemory | None]:
        """Supply destination innovations before dependent state transitions run.

        Returns the innovations with the memory holding them.
        """
        names = tuple(
            name
            for name in argument_names
            if name.startswith("supplied_shock__")
            and name.removeprefix("supplied_shock__")
            in {shock for group in self.groups.values() for shock in group.shocks}
        )
        if not names:
            return frozendict({}), memory
        rows = (
            agent_slice.rows
            if isinstance(agent_slice, AgentRows)
            else np.arange(agent_slice.start or 0, agent_slice.stop)
        )
        targets = by_position(
            items=transition_plans, position=regime_names_to_ids.__getitem__
        )
        physical, memory = self.realise(
            key=key,
            rows=rows,
            periods=np.full(len(rows), period, dtype=np.int32),
            regime_ids=np.where(np.asarray(in_source), np.asarray(regime_ids), -1),
            regime_names_to_ids=regime_names_to_ids,
            memory=memory,
            read_targets=frozendict(
                {
                    shock: tuple(
                        int(regime_names_to_ids[target])
                        for target in targets
                        if f"next_{shock}" in transition_plans[target].lotteries
                    )
                    for name in names
                    for shock in (name.removeprefix("supplied_shock__"),)
                }
            ),
        )
        return frozendict(
            {name: physical[name.removeprefix("supplied_shock__")] for name in names}
        ), memory


@dataclass(frozen=True, kw_only=True)
class NodeAxisAdapter:
    """Record which declared groups a model solves on the node-state axis."""

    declared_groups: frozendict[ShockGroupName, ShockGroup]
    """Every group declared on the model, keyed by group name."""
    groups: frozendict[ShockGroupName, ShockGroup]
    """The groups solved on the node-state axis."""
    processes: frozendict[ShockName, _IIDProcess]
    """Internal node state of each adapted shock, named as the shock."""
    regime_shocks: frozendict[RegimeName, tuple[ShockGroupName, ...]]
    """Declared `shocks` of every regime that reads an adapted group."""
    _zero_weight_axes: frozenset[ShockName] = field(init=False, repr=False)
    """Axes with exact-zero rule weights, resolved once for the fixed laws."""

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_zero_weight_axes",
            frozenset(
                name
                for name, process in self.processes.items()
                if np.any(np.asarray(process.get_transition_probs()[0]) == 0)
            ),
        )

    def present_regimes(
        self, *, regimes: frozendict[RegimeName, Regime]
    ) -> frozendict[RegimeName, Regime]:
        """Return the regimes with their declared shock groups and no node states."""
        return frozendict(
            {
                name: regime.rebuild(
                    states={
                        state: grid
                        for state, grid in regime.states.items()
                        if state not in self.processes
                    },
                    shocks=self.regime_shocks[name],
                )
                if name in self.regime_shocks
                else regime
                for name, regime in regimes.items()
            }
        )

    def present_solution(self, *, result: SolutionResult) -> SolutionResult:
        """Return the published result: values integrated over every node axis.

        A value kept off the device stays there and is integrated when it is read.
        The node-axis result stays attached, so simulation replays it by reference.
        """
        schemas = result.metadata.value_schemas
        store = cast("ValueStore", result.values)
        values = frozendict(
            {
                period: frozendict(
                    {
                        regime_name: self._published_value(
                            entry=store._raw(step=period, regime=regime_name),  # noqa: SLF001
                            read=partial(result.value, step=period, regime=regime_name),
                            axis_names=schemas[period, regime_name].axis_names,
                        )
                        for regime_name in regimes
                    }
                )
                for period, regimes in store.items()
            }
        )
        return _copy_result(
            result=result,
            values=values,
            schemas=frozendict(
                {key: self._published_schema(schema) for key, schema in schemas.items()}
            ),
            node_axis_solution=result,
        )

    def node_axis_solution(
        self,
        *,
        solution: SolutionResult,
        state_names: frozendict[RegimeName, tuple[StateName, ...]],
    ) -> SolutionResult:
        """Return the node-axis result a published result replays.

        A result without its attached node-axis result (restored from an archive or
        copied) is expanded: each value is broadcast along the node axes, one in an
        archive only when it is read. Replay reads only the node-weighted next-period
        value, which the broadcast reproduces up to the rounding of the weights' sum.
        """
        attached = getattr(solution, _NODE_AXIS_SOLUTION, None)
        if attached is not None:
            return attached
        schemas = solution.metadata.value_schemas
        if any(
            name in self.processes
            for schema in schemas.values()
            for name in schema.axis_names
        ):
            return solution
        expanded = frozendict(
            {
                key: self._node_axis_schema(
                    schema=schema, state_names=state_names[key[1]]
                )
                for key, schema in schemas.items()
            }
        )
        store = cast("ValueStore", solution.values)
        values = frozendict(
            {
                period: frozendict(
                    {
                        regime_name: _expanded_value(
                            entry=store._raw(step=period, regime=regime_name),  # noqa: SLF001
                            read=partial(
                                solution.value, step=period, regime=regime_name
                            ),
                            published=schemas[period, regime_name],
                            expanded=expanded[period, regime_name],
                        )
                        for regime_name in regimes
                    }
                )
                for period, regimes in store.items()
            }
        )
        return _copy_result(result=solution, values=values, schemas=expanded)

    def present_simulation(
        self, *, result: SimulationResult, solution: SolutionResult | None
    ) -> SimulationResult:
        """Publish the simulation's values, solution and panel without node states.

        Each realised shock moves from the states to the shocks of its rows, so
        the panel carries it beside the actions. `solution` is the published
        result the caller passed, if any.
        """
        # The adapter owns this boundary: it publishes a copy of the engine's
        # result, built here, and leaves the engine's result as it was.
        engine_result = result
        result = copy.copy(engine_result)
        result._raw_results = frozendict(  # noqa: SLF001
            {
                regime_name: frozendict(
                    {
                        period: self._shocks_out_of_states(data)
                        for period, data in periods.items()
                    }
                )
                for regime_name, periods in engine_result.raw_results.items()
            }
        )
        metadata = result._metadata  # noqa: SLF001
        result._metadata = dataclasses.replace(  # noqa: SLF001
            metadata,
            state_names=self._hide(metadata.state_names),
            regime_to_states=frozendict(
                {
                    name: self._hide(states)
                    for name, states in metadata.regime_to_states.items()
                }
            ),
        )
        replayed = result._solution  # noqa: SLF001
        if replayed is None:
            return result
        schemas = replayed.metadata.value_schemas
        values = result.step_to_regime_to_V_arr
        result._step_to_regime_to_V_arr = (  # noqa: SLF001
            derived_read_view(
                view=values,
                derive=lambda coordinate, entry: self._integrated_entry(
                    entry=entry, axis_names=schemas[coordinate].axis_names
                ),
            )
            if is_device_read_view(values)
            else frozendict(
                {
                    period: frozendict(
                        {
                            regime_name: self._integrate(
                                value=value,
                                axis_names=schemas[period, regime_name].axis_names,
                            )
                            for regime_name, value in regimes.items()
                        }
                    )
                    for period, regimes in values.items()
                }
            )
        )
        result._solution = (  # noqa: SLF001
            self.present_solution(result=replayed) if solution is None else solution
        )
        return result

    def lower_simulation_inputs(
        self,
        *,
        initial_conditions: SimulationInitialConditionsInput | pd.DataFrame,
        shock_paths: ShockPathsInput | None,
        seed: UserSeed | None,
        ages: TimeAxis,
        regime_names_to_ids: RegimeNamesToIds,
        memory: SimulationMemory | None = None,
    ) -> tuple[
        tuple[
            SimulationInitialConditionsInput | pd.DataFrame,
            ShockPathsInput,
            UserSeed,
            NodeAxisInputs | None,
        ],
        SimulationMemory | None,
    ]:
        """Keep tagged overrides until their actual node-state readers consume them.

        Fresh paths retain their addressed stream. Original caller buffers are
        admitted before host-bank normalization; only an entry vector and the
        active forward chunk are realized.

        Returns the lowered inputs with the memory holding the realized values.
        """
        initial, entries, paths, state_paths = split_current_iid_inputs(
            initial=initial_conditions,
            paths=shock_paths,
            names=frozenset(
                name for group in self.declared_groups.values() for name in group.shocks
            ),
        )
        other_entries = {
            name: item for name, item in entries.items() if name not in self.processes
        }
        other_paths = {
            name: item for name, item in paths.items() if name not in self.processes
        }
        entries = {
            name: item for name, item in entries.items() if name in self.processes
        }
        paths = {name: item for name, item in paths.items() if name in self.processes}
        seed = draw_random_seed() if seed is None else seed
        lowered = lower_initial_time(
            initial_conditions=cast("UserInitialConditions | pd.DataFrame", initial),
            ages=ages,
        )
        if "age" not in lowered:
            raise InvalidSimulationInputError(
                "Simulating current-IID shocks requires each row's entry time."
            )
        starts, _ = resolve_initial_periods(
            ages=ages, initial_ages=np.asarray(lowered["age"])
        )
        key, memory = create_simulation_key(seed=seed, memory=memory)
        if entries or paths:
            stored_starts = np.array(starts)
            stored_starts.flags.writeable = False
            bank = NodeAxisInputs(
                groups=self.groups,
                regime_shocks=self.regime_shocks,
                entries=frozendict(entries),
                paths=frozendict(paths),
                starts=stored_starts,
                ages=ages,
            )
            if isinstance(lowered, pd.DataFrame):
                ids = np.asarray(
                    [regime_names_to_ids[name] for name in lowered["regime_name"]]
                )
            else:
                ids = np.asarray(lowered["regime_id"])
            physical, memory = bank.realise(
                key=key,
                rows=np.arange(len(starts)),
                periods=np.asarray(starts),
                regime_ids=ids,
                regime_names_to_ids=regime_names_to_ids,
                memory=memory,
            )
            if isinstance(initial, pd.DataFrame):
                initial = initial.assign(
                    **{name: np.asarray(value) for name, value in physical.items()}
                )
            else:
                initial = {**initial, **other_entries, **physical}
            return (
                (initial, frozendict({**state_paths, **other_paths}), seed, bank),
                memory,
            )
        physical: dict[ShockName, FloatND] = {}
        for group_name, group in self.groups.items():
            physical.update(
                _realise_group_paths(
                    group_name=group_name,
                    group=group,
                    key=key,
                    starts=np.asarray(starts),
                    ages=ages,
                )
            )
        if other_entries:
            initial = {**initial, **other_entries}
        return (
            (
                initial,
                frozendict({**state_paths, **physical, **other_paths}),
                seed,
                None,
            ),
            memory,
        )

    def _hide(self, names: tuple[StateName, ...]) -> tuple[StateName, ...]:
        return tuple(name for name in names if name not in self.processes)

    def _shocks_out_of_states(
        self, data: PeriodRegimeSimulationData
    ) -> PeriodRegimeSimulationData:
        moved = {
            name: value for name, value in data.states.items() if name in self.processes
        }
        if not moved:
            return data
        return dataclasses.replace(
            data,
            states=frozendict(
                {
                    name: value
                    for name, value in data.states.items()
                    if name not in self.processes
                }
            ),
            shocks=frozendict({**data.shocks, **moved}),
        )

    def _published_value(
        self,
        *,
        entry: _LazyEntry,
        read: Callable[[], FloatND],
        axis_names: tuple[str, ...],
    ) -> FloatND | _LazyEntry:
        """Integrate a value on the device, or when it is read if it is kept off it."""
        if isinstance(entry, HostValueEntry | DiskValueEntry):
            return self._integrated_entry(
                entry=entry, axis_names=axis_names, budget_bytes=entry.budget_bytes
            )
        return self._integrate(value=read(), axis_names=axis_names)

    def _integrated_entry(
        self,
        *,
        entry: _LazyEntry,
        axis_names: tuple[str, ...],
        budget_bytes: int | None = None,
    ) -> _LazyEntry:
        """Return an entry that integrates a stored value's node axes when read."""
        keep = tuple(
            index for index, name in enumerate(axis_names) if name not in self.processes
        )
        if len(keep) == len(axis_names):
            return entry
        layout = cast(
            "HostValueEntry | DiskValueEntry | LoadedValueEntry | DerivedValueEntry",
            entry,
        ).device_stand_in()
        return DerivedValueEntry(
            source=entry,
            derive=partial(self._integrate, axis_names=axis_names),
            layout=jax.ShapeDtypeStruct(
                tuple(layout.shape[index] for index in keep),
                layout.dtype,
                sharding=_sharding_of_axes(sharding=layout.sharding, keep=keep),
            ),
            budget_bytes=budget_bytes,
        )

    def _integrate(self, *, value: FloatND, axis_names: tuple[str, ...]) -> FloatND:
        """Integrate the node axes with their rule weights, last axis first."""
        for index in reversed(range(len(axis_names))):
            process = self.processes.get(axis_names[index])
            if process is not None:
                weights = process.get_transition_probs()[0]
                if axis_names[index] in self._zero_weight_axes:
                    shape = [1] * value.ndim
                    shape[index] = weights.shape[0]
                    # Null events contribute zero even when their value is -inf.
                    # Positive-mass nonfinite values must still propagate.
                    value = jnp.where(
                        weights.reshape(shape) == 0,
                        jnp.zeros((), dtype=value.dtype),
                        value,
                    )
                value = jnp.tensordot(value, weights, axes=([index], [0]))
        return value

    def _published_schema(self, schema: ValueArraySchema) -> ValueArraySchema:
        keep = tuple(
            index
            for index, name in enumerate(schema.axis_names)
            if name not in self.processes
        )
        if len(keep) == len(schema.axis_names):
            return schema
        return ValueArraySchema(
            shape=tuple(schema.shape[index] for index in keep),
            dtype=schema.dtype,
            axis_names=tuple(schema.axis_names[index] for index in keep),
            named_axes=tuple(schema.named_axes[index] for index in keep)
            if schema.named_axes
            else (),
            categorical_domains=schema.categorical_domains,
        )

    def _node_axis_schema(
        self, *, schema: ValueArraySchema, state_names: tuple[StateName, ...]
    ) -> ValueArraySchema:
        """Re-insert a published schema's node axes in the regime's state order."""
        nodes = tuple(
            name
            for name in state_names
            if name in self.processes and name not in schema.axis_names
        )
        if not nodes:
            return schema
        state_set = frozenset(state_names)
        lengths = dict(zip(schema.axis_names, schema.shape, strict=True))
        descriptors = {name: self._node_axis(name) for name in nodes}
        lengths.update({name: axis.length for name, axis in descriptors.items()})
        if schema.named_axes:
            descriptors.update(zip(schema.axis_names, schema.named_axes, strict=True))
        order = tuple(name for name in state_names if name in lengths) + tuple(
            name for name in schema.axis_names if name not in state_set
        )
        return ValueArraySchema(
            shape=tuple(lengths[name] for name in order),
            dtype=schema.dtype,
            axis_names=tuple(order),
            named_axes=tuple(descriptors[name] for name in order)
            if schema.named_axes
            else (),
            categorical_domains=schema.categorical_domains,
        )

    def _node_axis(self, name: ShockName) -> AxisDescriptor:
        gridpoints = np.asarray(self.processes[name].get_gridpoints())
        return AxisDescriptor(
            name=name,
            length=len(gridpoints),
            role=AxisRole.STATE,
            coordinates=tuple(gridpoints.tolist()),
        )


def adapt_declaration(
    *,
    regimes: frozendict[RegimeName, Regime],
    shocks: frozendict[ShockGroupName, ShockGroup],
) -> tuple[
    frozendict[RegimeName, Regime],
    frozendict[ShockGroupName, ShockGroup],
    NodeAxisAdapter | None,
]:
    """Move every group an endogenous-grid regime reads onto its readers' states.

    Every reader of such a group gets its shocks as node states, GridSearch readers
    included, so one group has one representation. Groups read only by GridSearch
    regimes stay on the current-IID route.

    Returns:
        The internal regimes, the groups left on the current-IID route and the
        adapter record, which is `None` when no group moves.
    """
    adapted = {
        name: shocks[name]
        for regime in regimes.values()
        if not isinstance(regime.solver, GridSearch)
        for name in regime.shocks
        if name in shocks
    }
    if not adapted:
        return frozendict(regimes), frozendict(shocks), None
    processes = {
        shock: node_process(group_name=name, group=group, shock=shock)
        for name, group in adapted.items()
        for shock in group.order
    }
    internal = {}
    for regime_name, regime in regimes.items():
        read = tuple(name for name in regime.shocks if name in adapted)
        internal[regime_name] = (
            regime.rebuild(
                state_order=(
                    *regime.state_order,
                    *(shock for name in read for shock in adapted[name].order),
                ),
                states={
                    **regime.states,
                    **{
                        shock: processes[shock]
                        for name in read
                        for shock in adapted[name].order
                    },
                },
                shocks=tuple(name for name in regime.shocks if name not in adapted),
            )
            if read
            else regime
        )
    return (
        frozendict(internal),
        frozendict(
            {name: group for name, group in shocks.items() if name not in adapted}
        ),
        NodeAxisAdapter(
            declared_groups=frozendict(shocks),
            groups=frozendict(adapted),
            processes=frozendict(processes),
            regime_shocks=frozendict(
                {
                    name: regimes[name].shocks
                    for name, regime in internal.items()
                    if regime is not regimes[name]
                }
            ),
        ),
    )


def node_process(
    *, group_name: ShockGroupName, group: ShockGroup, shock: ShockName
) -> _IIDProcess:
    """Return the node state that solves one shock of an adapted group.

    The IID process classes cover the scalar rules they implement node for node;
    every other supported rule is realised from the group's resolved node set.
    """
    _require_supported(group_name=group_name, group=group)
    law = group.shocks[shock]
    rule = group.nodes.rules[shock] if isinstance(group.nodes, Product) else None
    if isinstance(law, Normal | LogNormal) and isinstance(
        rule, GaussHermite | EqualSpaced
    ):
        process = NormalIIDProcess if isinstance(law, Normal) else LogNormalIIDProcess
        return process(
            n_points=rule.n,
            gauss_hermite=isinstance(rule, GaussHermite),
            n_std=rule.n_std if isinstance(rule, EqualSpaced) else None,
            # A supported law's parameters are fixed scalars, stored as floats.
            mu=cast("float", law.mu),
            sigma=cast("float", law.sigma),
        )
    if isinstance(law, Uniform) and isinstance(rule, EqualSpacedUniform):
        return UniformIIDProcess(
            n_points=rule.n,
            start=cast("float", law.start),
            stop=cast("float", law.stop),
        )
    single = ShockGroup(
        shocks={shock: law},
        nodes=group.nodes if rule is None else Product(**{shock: rule}),
    )
    realisation = single.realise(
        nodes=single.resolve_nodes(
            group_name=group_name, age=0, coordinate_kind="period"
        )
    )
    realisation.raise_if_invalid()
    nodes = np.asarray(realisation.values[shock], dtype=float)  # noqa: PD011 - shock realisation
    weights = np.asarray(realisation.weights, dtype=float)
    order = np.argsort(nodes, kind="stable")
    return _ShockNodeProcess(
        n_points=len(nodes),
        group=single,
        nodes=tuple(nodes[order].tolist()),
        weights=tuple(weights[order].tolist()),
    )


@dataclass(frozen=True, kw_only=True)
class _ShockNodeProcess(_IIDProcess):
    """One shock's resolved rule as a node state, drawn from its declared law."""

    group: ShockGroup = field(compare=False)
    """One-shock group whose law places the nodes and maps base draws."""
    nodes: tuple[float, ...]
    """Physical nodes in increasing order."""
    weights: tuple[float, ...]
    """Rule weights in node order."""

    _NON_PARAM_FIELDS: ClassVar[frozenset[str]] = _IIDProcess._NON_PARAM_FIELDS | {  # noqa: SLF001 - extending the inherited process contract
        "group",
        "nodes",
        "weights",
    }

    def compute_gridpoints(self, **kwargs: ScalarFloat) -> Float1D:  # noqa: ARG002
        return jnp.asarray(self.nodes)

    def compute_transition_probs(self, **kwargs: ScalarFloat) -> FloatND:  # noqa: ARG002
        return jnp.full(
            (self.n_points, self.n_points), fill_value=jnp.asarray(self.weights)
        )

    def draw_shock(
        self, *, params: frozendict[str, ScalarFloat], key: PRNGKeyND
    ) -> ScalarFloat:
        del params
        ((name, law),) = self.group.shocks.items()
        base = _draw_base_value(key=key, uniform=isinstance(law, Uniform))
        realisation = self.group.transform(base_nodes=jnp.reshape(base, (1, 1)))
        return realisation.values[name][0]  # noqa: PD011 - shock realisation


def _require_supported(*, group_name: ShockGroupName, group: ShockGroup) -> None:
    """Refuse declarations the node-state axis does not represent."""
    unsupported = None
    if group.correlation is not _Independence.DEFAULT:
        unsupported = "correlated shocks"
    elif isinstance(group.nodes, MonteCarlo | QuasiMonteCarlo):
        unsupported = "Monte Carlo rules, whose nodes change with age"
    elif not isinstance(group.nodes, Product) and len(group.shocks) > 1:
        unsupported = "a joint node rule over several shocks that is not a Product"
    elif any(isinstance(law, Discrete) for law in group.shocks.values()):
        unsupported = "discrete laws"
    elif not all(_is_fixed(law) for law in group.shocks.values()):
        unsupported = (
            "law parameters that are runtime slots, callables or state-conditioned"
        )
    if unsupported is not None:
        raise ShockDeclarationError(
            f"Shock group {group_name!r} is read by an endogenous-grid regime, which "
            "solves it on the node-state axis; that axis does not support "
            f"{unsupported}. Use fixed scalar laws with an independent node rule, "
            "or read the group only from GridSearch regimes."
        )


def _is_fixed(law: Law) -> bool:
    return not any(
        value is None
        or callable(value)
        or isinstance(value, StateConditioned | _ConditionedLookup)
        for value in (getattr(law, item.name) for item in fields(law))
    )


@jax.jit
def _addressed_cell_keys(
    *,
    key: PRNGKeyND,
    address_words: AddressWords,
    row_high: _RowWords,
    row_low: _RowWords,
    periods: _RowWords,
) -> PRNGKeyND:
    """Gather each row's exact named address at its consumed period."""

    # keyword-only-exempt: library-callback=jax.vmap
    def one(
        high: _Word,
        low: _Word,
        period: _Word,
    ) -> PRNGKeyND:
        return draw_row_keys(
            key=key,
            address_words=address_words,
            row_high=high[None],
            row_low=low[None],
            period=period,
        )[0]

    return jax.vmap(one)(
        jnp.asarray(row_high), jnp.asarray(row_low), jnp.asarray(periods)
    )[:, None]


def _realise_group_paths(
    *,
    group_name: ShockGroupName,
    group: ShockGroup,
    key: PRNGKeyND,
    starts: np.ndarray,
    ages: TimeAxis,
) -> frozendict[ShockName, FloatND]:
    """Realise fresh addressed paths; supplied records use the consumption bank."""
    n_agents, n_steps = len(starts), step_count(ages)
    keys = {
        name: _addressed_keys(key=key, name=name, n_agents=n_agents, n_steps=n_steps)
        for name in group.shocks
    }

    physical, valid = _cell_program(
        group_name=group_name, group=group, kinds=frozendict({})
    )(
        cell_keys=frozendict(keys),
        periods=jnp.broadcast_to(
            jnp.arange(n_steps, dtype=jnp.int32), (n_agents, n_steps)
        ),
        ages=jnp.broadcast_to(jnp.asarray(ages.values), (n_agents, n_steps)),
        supplied=frozendict(),
        enabled=frozendict(),
    )
    if not bool(jnp.all(valid)):
        raise InvalidSimulationInputError(
            f"Shock inputs for group {group_name!r} are invalid under its law: a "
            "supplied physical value lies outside the law's support, or a base "
            "coordinate is not finite."
        )
    return frozendict(physical)


# Realisation programs by shock group and override kinds. A model's groups are
# few and live as long as the model, so entries are never evicted.
# ponytail: unbounded per-process cache; key by a weak reference if models churn.
# Simulations running on several threads at once share one program per key.
_CELL_PROGRAMS: SharedCache[
    tuple[
        ShockGroupName,
        int,
        frozendict[ShockName, type[BaseInnovations | PhysicalValues]],
        bool,
    ],
    tuple[
        ShockGroup, Callable[..., tuple[frozendict[ShockName, FloatND | IntND], BoolND]]
    ],
] = SharedCache()


def _cell_program(
    *,
    group_name: ShockGroupName,
    group: ShockGroup,
    kinds: frozendict[ShockName, type[BaseInnovations | PhysicalValues]],
    flattened: bool = False,
) -> Callable[..., tuple[frozendict[ShockName, FloatND | IntND], BoolND]]:
    """Return the compiled per-(agent, period) realisation of one shock group.

    Built once per group and override kinds, so a repeated simulate reuses the
    traced program instead of wrapping a fresh closure in `jax.jit`.
    """
    cache_key = (group_name, id(group), kinds, flattened)

    def built_for_this_group(
        entry: tuple[
            ShockGroup,
            Callable[..., tuple[frozendict[ShockName, FloatND | IntND], BoolND]],
        ],
    ) -> bool:
        return entry[0] is group

    def build() -> tuple[
        ShockGroup,
        Callable[..., tuple[frozendict[ShockName, FloatND | IntND], BoolND]],
    ]:
        return (
            group,
            _build_cell_program(
                group_name=group_name, group=group, kinds=kinds, flattened=flattened
            ),
        )

    return _CELL_PROGRAMS.get_or_build(
        key=cache_key, build=build, accept=built_for_this_group
    )[1]


def _build_cell_program(
    *,
    group_name: ShockGroupName,
    group: ShockGroup,
    kinds: frozendict[ShockName, type[BaseInnovations | PhysicalValues]],
    flattened: bool,
) -> Callable[..., tuple[frozendict[ShockName, FloatND | IntND], BoolND]]:
    """Wrap the realisation of one shock group in `jax.jit`."""
    override_kinds = kinds
    plan = CurrentIIDDrawPlan(
        group_order=(group_name,),
        bindings=frozendict(
            {
                group_name: ShockBinding(
                    group=group,
                    state_input_order=(),
                    helper_order=(),
                    state_domains=frozendict({}),
                    categorical_domains=frozendict({}),
                    functions=frozendict({}),
                    params_template=frozendict({}),
                    param_roles=frozendict({}),
                    callable_parameters=frozenset(),
                )
            }
        ),
    )

    # keyword-only-exempt: library-callback=jax.vmap
    def cell(
        cell_keys: frozendict[ShockName, PRNGKeyND],
        period: ScalarInt,
        age: ScalarFloat | ScalarInt,
        values: frozendict[ShockName, ScalarFloat],
        enabled: frozendict[ShockName, BoolND],
    ) -> tuple[frozendict[ShockName, FloatND | IntND], BoolND]:
        frame = plan.realise(
            keys=cell_keys,
            group_params=frozendict({group_name: frozendict({})}),
            arguments=frozendict({"period": period, "age": age}),
            overrides=frozendict(
                {
                    name: override_kinds[name](values=value)
                    for name, value in values.items()
                }
            ),
            override_active=enabled,
        )
        return frame.physical, frame.valid

    mapped = jax.vmap(jax.vmap(cell))

    @jax.jit
    def program(
        *,
        cell_keys: frozendict[ShockName, PRNGKeyND],
        periods: _RowPeriodInts,
        ages: _RowPeriodFloats | _RowPeriodInts,
        supplied: frozendict[ShockName, _RowPeriodFloats],
        enabled: frozendict[ShockName, _RowPeriodFlags],
    ) -> tuple[frozendict[ShockName, FloatND | IntND], BoolND]:
        physical, valid = mapped(
            cell_keys,
            jnp.asarray(periods),
            jnp.asarray(ages),
            frozendict({name: jnp.asarray(value) for name, value in supplied.items()}),
            frozendict({name: jnp.asarray(value) for name, value in enabled.items()}),
        )
        if flattened:
            return frozendict(
                {name: value[:, 0] for name, value in physical.items()}
            ), jnp.all(valid)
        return physical, valid

    return program


def _addressed_keys(
    *, key: PRNGKeyND, name: ShockName, n_agents: int, n_steps: int
) -> PRNGKeyND:
    """Address one shock's keys by original row and period, rows by periods."""
    rows = np.arange(n_agents, dtype=np.uint64)
    words = np.asarray(RandomAddress(kind="shock", name=name).words(), dtype=np.uint32)

    def period_keys(period: jax.Array) -> PRNGKeyND:
        return draw_row_keys(
            key=key,
            address_words=words,
            row_high=(rows >> np.uint64(32)).astype(np.uint32),
            row_low=(rows & np.uint64(0xFFFFFFFF)).astype(np.uint32),
            period=period,
        )

    return jax.vmap(period_keys, out_axes=1)(jnp.arange(n_steps, dtype=jnp.uint32))


def _broadcast(
    *, value: FloatND, published: ValueArraySchema, expanded: ValueArraySchema
) -> FloatND:
    positions = tuple(
        index
        for index, name in enumerate(expanded.axis_names)
        if name not in published.axis_names
    )
    return jnp.broadcast_to(jnp.expand_dims(value, positions), expanded.shape)


def _expanded_value(
    *,
    entry: _LazyEntry,
    read: Callable[[], FloatND],
    published: ValueArraySchema,
    expanded: ValueArraySchema,
) -> FloatND | _LazyEntry:
    """Broadcast a value along the node axes, an archive's only when it is read."""
    if not is_native_value_entry(entry=entry):
        return _broadcast(
            value=jnp.asarray(read()), published=published, expanded=expanded
        )
    if published.axis_names == expanded.axis_names:
        return entry
    return DerivedValueEntry(
        source=entry,
        derive=partial(_broadcast, published=published, expanded=expanded),
        layout=jax.ShapeDtypeStruct(expanded.shape, np.dtype(expanded.dtype)),
    )


def _sharding_of_axes(
    *, sharding: jax.sharding.Sharding | None, keep: tuple[int, ...]
) -> jax.sharding.Sharding | None:
    """Return an array's sharding once only the axes `keep` are left."""
    if not isinstance(sharding, jax.NamedSharding):
        return sharding
    names = dict(enumerate(sharding.spec))
    return jax.NamedSharding(
        sharding.mesh, jax.P(*(names.get(index) for index in keep))
    )


def _copy_result(
    *,
    result: SolutionResult,
    values: frozendict[int, frozendict[RegimeName, FloatND | _LazyEntry]],
    schemas: frozendict[tuple[int, RegimeName], ValueArraySchema],
    node_axis_solution: SolutionResult | None = None,
) -> SolutionResult:
    """Copy a result with other values and schemas, keeping its persisted extras.

    With `node_axis_solution`, the copy carries the node-axis result it replays.
    """
    return SolutionResult._built_by_engine(  # noqa: SLF001 - the engine's constructor
        values=ValueStore(values),
        metadata=dataclasses.replace(result.metadata, value_schemas=schemas),
        retained_continuations=result.retained_continuations,
        replay_artifacts=result.replay_artifacts,
        auxiliary_artifacts=result.auxiliary_artifacts,
        omissions=result.omissions,
        diagnostics=result.diagnostics,
        artifact_authority=result._artifact_authority,  # noqa: SLF001
        node_axis_solution=node_axis_solution,
    )
