"""Physical entry frames shared by seedless helpers and seeded preflight."""

from dataclasses import dataclass, replace
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Int32, UInt32

from _lcm.current_iid import (
    CORRELATION_SUPPORT_ARGUMENT,
    AdmittedGroupParams,
    CurrentIIDDrawFrame,
    CurrentIIDDrawPlan,
    _draw_base_value,
    _law_inputs,
    law_parameters,
)
from _lcm.engine import Regime
from _lcm.shock_overrides import CurrentIIDOverride, supplied_group_values
from _lcm.shock_registry import ShockBinding, law_input_validity
from _lcm.simulation.agent_groups import AgentRows, read_only
from _lcm.simulation.composition_actions import (
    _observe_query_frame,
    query_producing_bindings,
)
from _lcm.simulation.current_iid_overrides import (
    CurrentIIDOverrides,
    gather_current_iid_overrides,
)
from _lcm.simulation.memory import (
    SimulationMemory,
    run_simulation_operation,
    run_simulation_producer,
)
from _lcm.simulation.random import create_simulation_key
from _lcm.simulation.random_address import RandomAddress, draw_row_keys
from _lcm.time import TimeAxis
from _lcm.typing import (
    FlatParams,
    PRNGKeyND,
    PytreeValue,
    QueryArguments,
    QueryKey,
    frozen_host_array,
    read_only_host_array,
)
from _lcm.utils.containers import values_in_order
from lcm.exceptions import ShockDeclarationError, UnsupportedOperationError
from lcm.shocks import (
    BaseInnovations,
    Discrete,
    HostArray,
    LawInput,
    PhysicalValues,
    ShockGroupName,
    ShockName,
    ShockOverride,
    Uniform,
    _ordered_laws,
)
from lcm.typing import (
    BoolND,
    FloatND,
    IntND,
    ParameterName,
    PRNGKey,
    ReferenceName,
    RegimeName,
)
lazy from _lcm.policy_queries import ScalarPolicyQueries


@dataclass(frozen=True, kw_only=True, eq=False)
class _SuppliedGroup:
    """One bound scalar law mapped over explicitly gathered original entry rows."""

    binding: ShockBinding
    kinds: tuple[tuple[ShockName, str], ...]

    def __call__(
        self,
        *,
        arguments: frozendict[ReferenceName, FloatND | IntND],
        values: frozendict[ShockName, FloatND | IntND],
        params: frozendict[ParameterName, LawInput],
    ) -> tuple[frozendict[ShockName, FloatND | IntND], BoolND]:
        support = cast("BoolND | None", params.get(CORRELATION_SUPPORT_ARGUMENT))
        law_params = law_parameters(params=params)

        # keyword-only-exempt: library-callback=jax.vmap
        def cell(
            state: frozendict[ReferenceName, FloatND | IntND],
            supplied: frozendict[ShockName, FloatND | IntND],
        ) -> tuple[frozendict[ShockName, FloatND | IntND], BoolND]:
            inputs = _law_inputs(
                binding=self.binding,
                arguments=state,
                params=law_params,
            )
            overrides = frozendict(
                {
                    name: BaseInnovations(values=supplied[name])
                    if kind == "base"
                    else PhysicalValues(values=supplied[name])
                    for name, kind in self.kinds
                }
            )
            physical, valid = supplied_group_values(
                group=self.binding.group,
                supplied=overrides,
                params=law_params,
                inputs=inputs,
                admitted_correlation_support=support,
            )
            return physical, valid & law_input_validity(
                binding=self.binding, inputs=inputs
            )

        return jax.vmap(cell)(arguments, values)


@dataclass(frozen=True, kw_only=True)
class SuppliedEntryFrames:
    """Call-local supplied bank and parameters; no PRNG root or recovered draws."""

    entries: frozendict[ShockName, ShockOverride]
    flat_params: FlatParams

    @property
    def operand_roots(self) -> PytreeValue:
        """Retain supplied arrays explicitly in preflight's residency inventory."""
        return tuple(item.values for item in self.entries.values())  # noqa: MOR002 - residency counts buffers by identity

    def physical_inputs(
        self,
        *,
        regime: Regime,
        regime_name: RegimeName,
        initial_states: frozendict[ReferenceName, FloatND | IntND],
        indices: tuple[int, ...],
        periods: np.ndarray,
        ages: TimeAxis,
        needed: frozenset[ReferenceName],
        memory: SimulationMemory | None,
    ) -> frozendict[ReferenceName, FloatND | IntND]:
        """Validate mapped observations without revealing hidden tags."""
        plan = regime.simulation.current_iid_draw_plan
        local_names = frozenset() if plan is None else frozenset(plan.physical_names)
        seeded = isinstance(self, SeededEntryFrames)
        paths = (
            self.overrides.paths
            if isinstance(self, SeededEntryFrames) and self.overrides is not None
            else {}
        )
        supplied_names = self.entries.keys() | paths.keys()
        work = _mapped_entry_work(
            regime=regime,
            regime_name=regime_name,
            periods=periods,
            indices=indices,
            local_names=local_names,
            supplied_names=frozenset(supplied_names),
            seeded=seeded,
        )
        local_needed = needed
        if work:
            local_needed |= local_names & self.entries.keys()
        if seeded:
            local_needed |= frozenset(
                name
                for queries, _, _ in work.values()
                for name in queries.definitions[queries.root].read.policy_information
                if name in local_names
            )
        local = self._local_physical_inputs(
            regime=regime,
            regime_name=regime_name,
            initial_states=initial_states,
            indices=indices,
            periods=periods,
            ages=ages,
            needed=local_needed,
            memory=memory,
        )
        for period, (queries, groups, fixed) in work.items():
            positions = tuple(
                i for i, row in enumerate(indices) if periods[row] == period
            )
            original = tuple(indices[i] for i in positions)
            arguments, _ = run_simulation_operation(
                memory=memory,
                function=_gather_entry_values,
                arguments=frozendict(
                    {
                        "arguments": initial_states,
                        "values": frozendict({}),
                        "indices": read_only_host_array(value=original, dtype=np.int32),
                        "periods": read_only_host_array(value=periods, dtype=np.int32),
                        "age_values": ages.values,
                    }
                ),
            )
            source_physical, _ = run_simulation_operation(
                memory=memory,
                function=_gather_entry_values,
                arguments=frozendict(
                    {
                        "arguments": local,
                        "values": frozendict({}),
                        "indices": read_only_host_array(
                            value=positions, dtype=np.int32
                        ),
                        "periods": frozen_host_array(
                            np.asarray(periods, dtype=np.int32)[
                                np.asarray(indices, dtype=np.intp)
                            ]
                        ),
                        "age_values": ages.values,
                    }
                ),
            )
            bindings = query_producing_bindings(queries=queries)
            names = tuple(
                name
                for group in groups
                for name in bindings[group].group.order
                if name in supplied_names
            )
            if isinstance(self, SeededEntryFrames) and self.overrides is not None:
                values, kinds = _entry_overrides(
                    bank=self.overrides,
                    names=names,
                    indices=original,
                    periods=np.full(len(original), period, dtype=np.int32),
                )
            else:
                _, values = run_simulation_operation(
                    memory=memory,
                    function=_gather_entry_values,
                    arguments=frozendict(
                        {
                            "arguments": frozendict({}),
                            "values": frozendict(
                                {name: self.entries[name].values for name in names}
                            ),
                            "indices": read_only_host_array(
                                value=original, dtype=np.int32
                            ),
                            "periods": read_only_host_array(
                                value=periods, dtype=np.int32
                            ),
                            "age_values": ages.values,
                        }
                    ),
                )
                kinds = tuple(
                    "base"
                    if isinstance(self.entries[name], BaseInnovations)
                    else "physical"
                    for name in names
                )
            operation = (
                _mapped_entry_frames(
                    queries=queries,
                    groups=groups,
                    names=names,
                    kinds=kinds,
                    seeded=seeded,
                )
                if memory is None
                else memory.producers.built(
                    builder=_mapped_entry_frames,
                    queries=queries,
                    groups=groups,
                    names=names,
                    kinds=kinds,
                    seeded=seeded,
                )
            )
            rows = np.asarray(original, dtype=np.uint64)
            words = frozen_host_array(
                np.stack((rows >> np.uint64(32), rows), axis=-1).astype(np.uint32)
            )
            try:
                valid = run_simulation_producer(
                    memory=memory,
                    function=operation,
                    arguments=frozendict(
                        {
                            "arguments": arguments,
                            "source_physical": frozendict(
                                {name: source_physical[name] for name in local}
                            ),
                            "values": values,
                            "group_params": cast(
                                "PytreeValue",
                                frozendict(
                                    {
                                        group: self.flat_params.get(group, frozendict())
                                        for group in groups
                                    }
                                ),
                            ),
                            "query_arguments": queries.frame_arguments(
                                source_state_names=frozenset(
                                    regime.simulation.state_names
                                ),
                                flat_params=self.flat_params,
                                fixed_flat_params=fixed,
                                ages=ages,
                            ),
                            "key": create_simulation_key(seed=self.seed, memory=memory)
                            if isinstance(self, SeededEntryFrames)
                            else None,
                            "rows": words,
                        }
                    ),
                )
            except KeyError as error:
                raise UnsupportedOperationError(
                    f"Entry mapping for {regime_name!r} requires supplied source "
                    f"information {error.args[0]!r}."
                ) from error
            if not bool(np.all(np.asarray(valid))):
                raise ShockDeclarationError(
                    f"Invalid mapped entry frame for {regime_name!r} at period "
                    f"{period}; original rows {original}."
                )
        return frozendict(
            {name: value for name, value in local.items() if name in needed}
        )

    def _local_physical_inputs(
        self,
        *,
        regime: Regime,
        regime_name: RegimeName,
        initial_states: frozendict[ReferenceName, FloatND | IntND],
        indices: tuple[int, ...],
        periods: np.ndarray,
        ages: TimeAxis,
        needed: frozenset[ReferenceName],
        memory: SimulationMemory | None,
    ) -> frozendict[ReferenceName, FloatND | IntND]:
        """Validate every supplied local tag before any feasibility callback."""
        plan = regime.simulation.current_iid_draw_plan
        entries = self.entries
        if plan is None:
            return frozendict({})
        required = needed & frozenset(plan.physical_names)
        if missing := required - entries.keys():
            raise UnsupportedOperationError(
                f"Seedless entry feasibility for regime {regime_name!r} requires "
                f"supplied physical information for {sorted(missing)} at entry periods "
                f"{sorted({int(periods[index]) for index in indices})}."
            )
        result = {}
        for group_name in plan.group_order:
            binding = plan.bindings[group_name]
            names = tuple(name for name in binding.group.order if name in entries)
            if not names:
                continue
            if binding.group.correlation is not None and any(
                isinstance(entries[name], BaseInnovations) for name in names
            ):
                # Runtime correlation is judged by the admitted scalar producer
                # with this invocation's operands, never by a cached host proof.
                identity = binding.group._has_identity_correlation(params={})  # noqa: SLF001 - fixed metadata proof only
                if (not isinstance(identity, bool) or not identity) and len(
                    names
                ) != len(binding.group.shocks):
                    raise UnsupportedOperationError(
                        f"Seedless entry group {group_name!r} needs "
                        "a complete base frame "
                        "to determine its correlated outputs."
                    )
            arguments = frozendict(
                {name: initial_states[name] for name in binding.state_inputs}
            )
            gathered = run_simulation_operation(
                memory=memory,
                function=_gather_entry_values,
                arguments=frozendict(
                    {
                        "arguments": arguments,
                        "values": frozendict(
                            {name: entries[name].values for name in names}
                        ),
                        "indices": read_only_host_array(value=indices, dtype=np.int32),
                        "periods": read_only_host_array(value=periods, dtype=np.int32),
                        "age_values": ages.values,
                    }
                ),
            )
            kinds = tuple(
                "base" if isinstance(entries[name], BaseInnovations) else "physical"
                for name in names
            )
            operation = (
                _supplied_entry_group(
                    plan=plan, group_name=group_name, names=names, kinds=kinds
                )
                if memory is None
                else memory.producers.built(
                    builder=_supplied_entry_group,
                    plan=plan,
                    group_name=group_name,
                    names=names,
                    kinds=kinds,
                )
            )
            physical, valid = run_simulation_producer(
                memory=memory,
                function=operation,
                arguments=frozendict(
                    {
                        "arguments": gathered[0],
                        "values": gathered[1],
                        "params": cast(
                            "PytreeValue",
                            self.flat_params.get(group_name, frozendict()),
                        ),
                    }
                ),
            )
            if not bool(np.all(np.asarray(valid))):
                raise ShockDeclarationError(
                    f"Invalid supplied entry frame for regime {regime_name!r}, "
                    f"group {group_name!r}; original rows {indices}."
                )
            result.update(
                {name: value for name, value in physical.items() if name in needed}
            )
        return frozendict(result)


@dataclass(frozen=True, kw_only=True)
class SeededEntryFrames(SuppliedEntryFrames):
    """Recompute ordinary entry frames from the final decision's named addresses."""

    seed: int | PRNGKey
    overrides: CurrentIIDOverrides | None

    @property
    def operand_roots(self) -> PytreeValue:
        """Charge the root key and normalized banks without retaining draws."""
        return (
            self.seed,
            super().operand_roots,
            ()
            if self.overrides is None
            else tuple(item.values for item in self.overrides.paths.values()),  # noqa: MOR002 - residency counts buffers by identity
        )

    def _local_physical_inputs(
        self,
        *,
        regime: Regime,
        regime_name: RegimeName,
        initial_states: frozendict[ReferenceName, FloatND | IntND],
        indices: tuple[int, ...],
        periods: np.ndarray,
        ages: TimeAxis,
        needed: frozenset[ReferenceName],
        memory: SimulationMemory | None,
    ) -> frozendict[ReferenceName, FloatND | IntND]:
        """Validate support before constraints, using exact original-row draws."""
        plan = regime.simulation.current_iid_draw_plan
        names = frozenset() if plan is None else frozenset(plan.physical_names)
        paths = {} if self.overrides is None else self.overrides.paths
        partial_base = plan is not None and any(
            not binding.group.shocks.keys() <= self.entries.keys()
            and any(
                isinstance(self.entries.get(name), BaseInnovations)
                for name in binding.group.shocks
            )
            and (
                binding.group.correlation is None
                or not binding.group._has_identity_correlation(params={})  # noqa: SLF001 - fixed metadata determines whether supplied columns need seeded completion
            )
            for binding in plan.bindings.values()
        )
        if (
            not ((needed & names) - self.entries.keys())
            and not (paths.keys() & names)
            and not partial_base
        ):
            return super()._local_physical_inputs(
                regime=regime,
                regime_name=regime_name,
                initial_states=initial_states,
                indices=indices,
                periods=periods,
                ages=ages,
                needed=needed,
                memory=memory,
            )
        if plan is None:
            return frozendict({})
        gathered = run_simulation_operation(
            memory=memory,
            function=_gather_entry_values,
            arguments=frozendict(
                {
                    "arguments": frozendict(
                        {name: initial_states[name] for name in plan.state_inputs}
                    ),
                    "values": frozendict({}),
                    "indices": read_only_host_array(value=indices, dtype=np.int32),
                    "periods": read_only_host_array(value=periods, dtype=np.int32),
                    "age_values": ages.values,
                }
            ),
        )[0]
        local_periods = np.asarray(periods, dtype=np.int32)[np.asarray(indices)]
        values, kinds = _entry_overrides(
            bank=self.overrides
            if self.overrides is not None
            else CurrentIIDOverrides(
                entries=self.entries,
                paths=frozendict({}),
                starts=read_only(np.asarray(periods, dtype=np.int32)),
            ),
            names=plan.physical_names,
            indices=indices,
            periods=local_periods,
        )
        supplied = tuple(name for name in plan.physical_names if name in values)
        operation = (
            _seeded_entry_draw(plan=plan, names=supplied, kinds=kinds)
            if memory is None
            else memory.producers.built(
                builder=_seeded_entry_draw,
                plan=plan,
                names=supplied,
                kinds=kinds,
            )
        )
        rows = np.asarray(indices, dtype=np.uint64)
        words = frozen_host_array(
            np.stack((rows >> np.uint64(32), rows), axis=-1).astype(np.uint32)
        )
        physical, valid = run_simulation_producer(
            memory=memory,
            function=operation,
            arguments=frozendict(
                {
                    "key": create_simulation_key(seed=self.seed, memory=memory),
                    "arguments": gathered,
                    "rows": words,
                    "values": values,
                    "group_params": cast(
                        "PytreeValue",
                        frozendict(
                            {
                                name: self.flat_params.get(name, frozendict())
                                for name in plan.group_order
                            }
                        ),
                    ),
                }
            ),
        )
        if not bool(np.all(np.asarray(valid))):
            raise ShockDeclarationError(
                f"Invalid seeded entry frame for regime {regime_name!r}; "
                f"original rows {indices}."
            )
        return frozendict(
            {name: value for name, value in physical.items() if name in needed}
        )


def _entry_overrides(
    *,
    bank: CurrentIIDOverrides | None,
    names: tuple[ShockName, ...],
    indices: tuple[int, ...],
    periods: np.ndarray,
) -> tuple[frozendict[ShockName, HostArray], tuple[str, ...]]:
    """Reuse dated gathering on admitted original rows, never cohort row numbers.

    The kinds follow the supplied names in the order of `names`.
    """
    if bank is None:
        return frozendict(), ()
    values = {}
    kinds = {}
    for period in np.unique(periods):
        positions = np.flatnonzero(periods == period)
        gathered = gather_current_iid_overrides(
            bank=bank,
            names=frozenset(names),
            period=int(period),
            agent_slice=AgentRows(rows=read_only(np.asarray(indices)[positions])),
        )
        for name, item in gathered.items():
            if not np.all(np.asarray(item.active)):
                raise ShockDeclarationError(
                    "An entry override must be active at entry."
                )
            if name not in values:
                values[name] = np.empty(len(indices), dtype=item.values.dtype)
                kinds[name] = item.kind
            values[name][positions] = item.values
    supplied = tuple(name for name in names if name in kinds)
    return frozendict(
        {name: frozen_host_array(array) for name, array in values.items()}
    ), values_in_order(mapping=frozendict(kinds), names=supplied)


@dataclass(frozen=True, kw_only=True, eq=False)
class _SeededEntryDraw:
    """The native scalar producer projected to physical values and integrity."""

    plan: CurrentIIDDrawPlan
    names: tuple[ShockName, ...]
    kinds: tuple[str, ...]

    def __call__(
        self,
        *,
        key: PRNGKeyND,
        arguments: frozendict[ReferenceName, FloatND | IntND],
        rows: UInt32[jax.Array | np.ndarray, "rows 2"],
        values: frozendict[ShockName, FloatND | IntND | HostArray],
        group_params: AdmittedGroupParams,
    ) -> tuple[frozendict[ShockName, FloatND | IntND], BoolND]:
        # keyword-only-exempt: library-callback=jax.vmap
        def cell(
            state: frozendict[ReferenceName, FloatND | IntND],
            row: UInt32[jax.Array | np.ndarray, "2"],  # noqa: UP037 - jaxtyping shape string
            supplied: frozendict[ShockName, FloatND | IntND | HostArray],
        ) -> tuple[frozendict[ShockName, FloatND | IntND], BoolND]:
            keys = frozendict(
                {
                    name: draw_row_keys(
                        key=key,
                        address_words=np.asarray(
                            RandomAddress(kind="shock", name=name).words(),
                            dtype=np.uint32,
                        ),
                        row_high=row[:1],
                        row_low=row[1:],
                        period=jnp.asarray(state["period"], dtype=jnp.uint32),
                    )[0]
                    for name in self.plan.physical_names
                }
            )
            frame = self.plan.realise(
                keys=keys,
                group_params=group_params,
                arguments=state,
                overrides=frozendict(
                    {
                        name: BaseInnovations(values=supplied[name])
                        if kind == "base"
                        else PhysicalValues(values=supplied[name])
                        for name, kind in zip(self.names, self.kinds, strict=True)
                    }
                ),
            )
            return frame.physical, frame.valid

        return jax.vmap(cell)(arguments, rows, values)


def _supplied_entry_group(
    *,
    plan: CurrentIIDDrawPlan,
    group_name: ShockGroupName,
    names: tuple[ShockName, ...],
    kinds: tuple[str, ...],
) -> _SuppliedGroup:
    """Compose a model-owned supplied producer from immutable law/tag metadata."""
    return _SuppliedGroup(
        binding=plan.bindings[group_name], kinds=tuple(zip(names, kinds, strict=True))
    )


def _seeded_entry_draw(
    *, plan: CurrentIIDDrawPlan, names: tuple[ShockName, ...], kinds: tuple[str, ...]
) -> _SeededEntryDraw:
    """Compose once per model-owned plan and tag schema, without numeric captures."""
    return _SeededEntryDraw(plan=plan, names=names, kinds=kinds)


def _gather_entry_values(
    *,
    arguments: frozendict[ReferenceName, FloatND | IntND | HostArray],
    values: frozendict[ShockName, FloatND | IntND | HostArray],
    indices: Int32[jax.Array | np.ndarray, "..."],  # noqa: UP037 - jaxtyping shape string
    periods: Int32[jax.Array | np.ndarray, "..."],  # noqa: UP037 - jaxtyping shape string
    age_values: FloatND | IntND,
) -> tuple[
    frozendict[ReferenceName, FloatND | IntND], frozendict[ShockName, FloatND | IntND]
]:
    """Gather original caller rows once, leaving scientific tags outside states."""
    local_periods = jnp.asarray(periods, dtype=jnp.int32)[indices]
    return (
        frozendict(
            {
                **{
                    name: jnp.asarray(value)[indices]
                    for name, value in arguments.items()
                },
                "period": local_periods,
                "age": age_values[local_periods],
            }
        ),
        frozendict(
            {name: jnp.asarray(value)[indices] for name, value in values.items()}
        ),
    )


@dataclass(frozen=True, kw_only=True, eq=False)
class _MappedEntryFrames:
    """Validate observed tags at canonical mapped contexts, without policy reads."""

    queries: ScalarPolicyQueries
    groups: tuple[ShockGroupName, ...]
    kinds: tuple[tuple[ShockName, str], ...]
    seeded: bool

    def __call__(
        self,
        *,
        arguments: frozendict[ReferenceName, FloatND | IntND],
        source_physical: frozendict[ShockName, FloatND | IntND],
        values: frozendict[ShockName, FloatND | IntND | HostArray],
        group_params: AdmittedGroupParams,
        query_arguments: frozendict[QueryKey, QueryArguments],
        key: PRNGKeyND | None,
        rows: UInt32[jax.Array | np.ndarray, "rows 2"],
    ) -> BoolND:
        def cell(payload: frozendict[str, PytreeValue]) -> BoolND:
            state = cast("frozendict[ReferenceName, FloatND | IntND]", payload["state"])  # noqa: IMM008 - jax.vmap callback: the payload's values arrive typed only as pytrees
            physical = cast(  # noqa: IMM008 - jax.vmap callback: the payload's values arrive typed only as pytrees
                "frozendict[ShockName, FloatND | IntND]", payload["physical"]
            )
            supplied = cast("frozendict[ShockName, FloatND | IntND]", payload["values"])  # noqa: IMM008 - jax.vmap callback: the payload's values arrive typed only as pytrees
            row = cast('UInt32[jax.Array | np.ndarray, "2"]', payload["row"])
            bindings = query_producing_bindings(queries=self.queries)
            frame = CurrentIIDDrawFrame(
                physical=physical,
                addressed_bases=frozendict({}),
                held_bases=frozendict({}),
                source_params=frozendict(),
                source_inputs=frozendict(),
                recovery_error=frozendict({}),
                valid=jnp.asarray(a=True),
            )
            keys: frozendict[ShockName, PRNGKeyND] = frozendict()
            if self.seeded:
                if key is None:
                    raise ValueError(
                        "Seeded mapped entry requires its actual root key."
                    )
                keys = frozendict(
                    {
                        name: draw_row_keys(
                            key=key,
                            address_words=np.asarray(
                                RandomAddress(kind="shock", name=name).words(),
                                dtype=np.uint32,
                            ),
                            row_high=row[:1],
                            row_low=row[1:],
                            period=jnp.asarray(state["period"], dtype=jnp.uint32),
                        )[0]
                        for group in self.groups
                        for name in bindings[group].group.order
                    }
                )
                bases = frozendict(
                    {
                        name: _draw_base_value(
                            key=keys[name], uniform=isinstance(law, Uniform | Discrete)
                        )
                        for group in self.groups
                        for name, law in _ordered_laws(group=bindings[group].group)
                    }
                )
                frame = frame._replace(addressed_bases=bases, held_bases=bases)
            return _observe_query_frame(
                queries=self.queries,
                states=state,
                query_arguments=query_arguments,
                frame=frame,
                keys=keys,
                group_params=group_params,
                overrides=frozendict(
                    {
                        name: CurrentIIDOverride(
                            kind="base" if kind == "base" else "physical",
                            values=supplied[name],
                            active=jnp.asarray(a=True),
                        )
                        for name, kind in self.kinds
                    }
                ),
                supplied_only=not self.seeded,
            ).valid

        return jax.vmap(jax.custom_batching.sequential_vmap(cell))(
            frozendict(
                {
                    "state": arguments,
                    "physical": source_physical,
                    "values": values,
                    "row": rows,
                }
            )
        )


def _mapped_entry_frames(
    *,
    queries: ScalarPolicyQueries,
    groups: tuple[ShockGroupName, ...],
    names: tuple[ShockName, ...],
    kinds: tuple[str, ...],
    seeded: bool,
) -> _MappedEntryFrames:
    """Cache query and tag metadata with explicit numeric operands."""
    root = queries.definitions[queries.root]
    selected = replace(
        queries,
        definitions=frozendict(
            {
                **queries.definitions,
                queries.root: replace(
                    root,
                    observation_axes=tuple(
                        axis for axis in root.observation_axes if axis[0] in groups
                    ),
                    observation_aliases=frozendict(
                        {group: root.observation_aliases[group] for group in groups}
                    ),
                    observation_sources=frozendict(
                        {group: root.observation_sources[group] for group in groups}
                    ),
                ),
            }
        ),
    )
    return _MappedEntryFrames(
        queries=selected,
        groups=groups,
        kinds=tuple(zip(names, kinds, strict=True)),
        seeded=seeded,
    )


def _mapped_entry_work(
    *,
    regime: Regime,
    regime_name: RegimeName,
    periods: np.ndarray,
    indices: tuple[int, ...],
    local_names: frozenset[ShockName],
    supplied_names: frozenset[ShockName],
    seeded: bool,
) -> frozendict[
    int, tuple[ScalarPolicyQueries, tuple[ShockGroupName, ...], FlatParams]
]:
    """Resolve observed producers while refusing seedless hidden policy selection."""
    work = {}
    for period in sorted({int(periods[index]) for index in indices}):
        composition_plan = regime.simulation.composition_queries.get(period)
        if composition_plan is None or composition_plan.full is None:
            continue
        queries = composition_plan.full
        bindings = query_producing_bindings(queries=queries)
        root = queries.definitions[queries.root]
        groups = tuple(
            group
            for group in root.observation_groups
            if root.observation_sources[group] != queries.root
            and bindings[group].group.shocks.keys() & supplied_names
            and not bindings[group].group.shocks.keys() & local_names
        )
        if groups:
            work[period] = (queries, groups, composition_plan.fixed_flat_params)
        if not seeded:
            hidden = (
                {
                    name
                    for actor in composition_plan.final_actors
                    for binding in query_producing_bindings(
                        queries=composition_plan.participating[actor]
                    ).values()
                    for name in binding.group.shocks
                }
                - local_names
                - {
                    name
                    for binding in bindings.values()
                    for name in binding.group.shocks
                }
            )
            if unresolved := hidden & supplied_names:
                raise UnsupportedOperationError(
                    f"Seedless entry feasibility for {regime_name!r} at period "
                    f"{period} cannot select the first hidden producer of "
                    f"{sorted(unresolved)} without a policy decision."
                )
    return frozendict(work)
