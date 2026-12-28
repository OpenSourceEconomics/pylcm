"""Lower declared composite states to one generated discrete state each.

A composite state replaces the axes of its member states by one axis whose codes
index the member tuples reachable from the declared start codes. The lowering acts
on the user regimes before anything else reads them:

- a dense build of the declared model supplies the engine's own laws, constraint
  pools and fixed parameters to `enumerate_reachable_states`;
- every regime carrying the members holds the generated grid in their place, one
  decoder function per member, so user functions keep reading member names, and
  one law per carrying target that encodes the members' next values;
- a generated constraint makes each code infeasible at the periods it cannot be
  reached in, so its value there is `-inf` and no reachable cell reads it.

Codes off the generated set read as `MISSING_CAT_CODE`, whose value read is NaN.
"""

import inspect
from collections.abc import Callable
from dataclasses import dataclass, make_dataclass
from typing import cast

import jax.numpy as jnp
import numpy as np
import pandas as pd
from dags import concatenate_functions
from jaxtyping import Array, Int

from _lcm.dtypes import safe_to_int_dtype
from _lcm.engine import Regime as EngineRegime
from _lcm.grids import Grid
from _lcm.grids.categorical import categorical
from _lcm.grids.discrete import MISSING_CAT_CODE
from _lcm.identity_transition import _IdentityTransition
from _lcm.params.processing import find_param_candidates
from _lcm.regime_building.reachable_states import (
    ReachableStates,
    enumerate_reachable_states,
)
from _lcm.regime_building.value_adapter import DeclaredDerivedCategoricals
from _lcm.time import stage_position
from _lcm.typing import (
    DataclassInstance,
    EconFunctionArg,
    FlatRegimeParams,
    ReadOnlyHostArray,
    ReferenceName,
    RegimeName,
    RegimeNamesToIds,
    StateName,
)
from _lcm.utils.containers import in_message_order
from _lcm.utils.error_messages import format_messages
from _lcm.utils.functools import publish_signature
from _lcm.utils.namespace import flatten_regime_namespace
from lcm.composite_state import CompositeState
from lcm.exceptions import InvalidInitialConditionsError, ModelInitializationError
from lcm.grids import DiscreteGrid
from lcm.phased import Phased
from lcm.regime import Regime, StateTransitionEntry
from lcm.transition import fixed_transition
from lcm.typing import (
    BoolND,
    DiscreteState,
    IntND,
    ScalarInt,
    UserInitialConditions,
    UserParams,
)
lazy from lcm.model import Model


@dataclass(frozen=True, kw_only=True)
class CompositeLowering:
    """The generated code set of one composite state and how it was built."""

    name: StateName
    """Name of the generated state."""

    members: tuple[StateName, ...]
    """Member states, in tuple order."""

    reachable: ReachableStates
    """Reachable tuples per node and their union."""

    table: ReadOnlyHostArray
    """Member codes of every composite code, shape `(n_codes, n_members)`."""

    encoding: ReadOnlyHostArray
    """Composite code of every member tuple, `MISSING_CAT_CODE` off the set."""

    carriers: frozenset[RegimeName]
    """Regimes holding the composite state."""

    member_labels: tuple[tuple[str, ...], ...]
    """Category labels of every member, in code order."""

    member_grids: frozendict[RegimeName, frozendict[StateName, DiscreteGrid]]
    """Original member grids of every carrier regime."""

    @property
    def labels(self) -> tuple[str, ...]:
        """Category labels of the composite codes, in code order."""
        return tuple(f"h{code}" for code in range(len(self.table)))

    def encode(self, members: tuple[int, ...]) -> int:
        """Return the composite code of one member tuple."""
        return int(self.encoding[members])

    def encode_rows(self, codes: np.ndarray) -> np.ndarray:
        """Return the composite codes of member-code rows, missing off the set."""
        inside = np.all((codes >= 0) & (codes < np.asarray(self.encoding.shape)), 1)
        out = np.full(len(codes), MISSING_CAT_CODE, dtype=np.int32)
        out[inside] = self.encoding[tuple(codes[inside].T)]
        return out


def lower_composite_states(
    *,
    composite_states: frozendict[StateName, CompositeState],
    regimes: frozendict[RegimeName, Regime],
    fixed_params: UserParams,
    derived_categoricals: DeclaredDerivedCategoricals,
    build_dense_model: Callable[[], "Model"],  # noqa: UP037 - defer the circular import during claw decoration
) -> tuple[
    frozendict[RegimeName, Regime],
    frozendict[StateName, CompositeLowering],
    frozenset[str],
]:
    """Replace each composite state's members by one generated state.

    Args:
        composite_states: Mapping of generated state names to their declarations.
        regimes: Mapping of regime names to the declared user regimes.
        fixed_params: Parameters fixed at model initialization.
        derived_categoricals: Mapping of model-level derived categoricals.
        build_dense_model: Build the declared model without composite states.

    Returns:
        The rewritten regimes, each composite state's lowering, and the flat
        `fixed_params` keys consumed by member laws.

    Raises:
        ModelInitializationError: If more than one composite state is declared, a
            generated name collides with a declared one, or the enumeration
            refuses a member.

    """
    user_regimes = frozendict(regimes)
    if not composite_states:
        return user_regimes, frozendict({}), frozenset()
    if len(composite_states) > 1:
        msg = f"Only one composite state is supported; got {sorted(composite_states)}."
        raise ModelInitializationError(msg)
    ((name, declaration),) = composite_states.items()
    _fail_if_members_are_unsupported(
        name=name, members=declaration.members, regimes=user_regimes
    )
    dense = build_dense_model()
    engine = dense._regimes  # noqa: SLF001
    reachable = enumerate_reachable_states(
        regimes=engine,
        initial_nodes=dense.graph.initial_nodes,
        ages=dense._time,  # noqa: SLF001
        state_names=declaration.members,
        start_codes=frozendict(declaration.start_codes),
    )
    codes = reachable.union
    members = declaration.members
    value_inputs = _value_grid_inputs(
        name=name,
        members=members,
        engine=engine,
        regimes=user_regimes,
        derived_categoricals=derived_categoricals,
    )
    carriers = reachable.carriers
    declared = user_regimes[min(carriers)].states
    member_grids = [
        grid
        for member in members
        if isinstance(grid := declared.get(member), DiscreteGrid)
    ]
    if len(member_grids) != len(members):
        msg = f"Every member of {name!r} must be held on a discrete grid."
        raise ModelInitializationError(msg)
    shape = tuple(len(grid.codes) for grid in member_grids)
    table = np.asarray(codes, dtype=np.int32).reshape(len(codes), len(members))
    encoding = np.full(shape, MISSING_CAT_CODE, dtype=np.int32)
    encoding[tuple(table.T)] = np.arange(len(codes), dtype=np.int32)
    table.flags.writeable = False
    encoding.flags.writeable = False
    lowering = CompositeLowering(
        name=name,
        members=members,
        reachable=reachable,
        table=table,
        encoding=encoding,
        carriers=carriers,
        member_labels=tuple(tuple(grid.categories) for grid in member_grids),
        member_grids=frozendict(
            {
                regime_name: frozendict(
                    {
                        member: grid
                        for member in members
                        if isinstance(
                            grid := user_regimes[regime_name].states[member],
                            DiscreteGrid,
                        )
                    }
                )
                for regime_name in carriers
            }
        ),
    )
    grid = DiscreteGrid(category_class=_category_class(name=name, n_codes=len(codes)))
    period_masks = _period_masks(
        lowering=lowering,
        n_steps=len(dense._time.exact_values),  # noqa: SLF001
        n_stages=dense._time.n_stages,  # noqa: SLF001
    )
    rewritten = {
        regime_name: _rewrite_regime(
            regime=regime,
            regime_name=regime_name,
            lowering=lowering,
            grid=grid,
            engine_transitions=_member_laws(
                regime=engine[regime_name], members=members, carriers=carriers
            ),
            value_inputs=value_inputs,
            fixed=frozendict(
                {
                    **engine[regime_name].resolved_fixed_params,
                    **engine[regime_name].solution.resolved_fixed_params,
                }
            ),
            period_mask=period_masks[regime_name],
            n_stages=dense._time.n_stages,  # noqa: SLF001
            stage=stage_position(ages=dense._time, regime=regime_name),  # noqa: SLF001
        )
        if regime_name in carriers
        else regime
        for regime_name, regime in user_regimes.items()
    }
    consumed = _consumed_fixed_params(
        engine=engine, carriers=carriers, fixed_params=fixed_params, members=members
    )
    return frozendict(rewritten), frozendict({name: lowering}), consumed


def _fail_if_members_are_unsupported(
    *,
    name: StateName,
    members: tuple[StateName, ...],
    regimes: frozendict[RegimeName, Regime],
) -> None:
    """Refuse phase-specific members and members held on differing grids.

    Raises:
        ModelInitializationError: Naming every such member, by regime and member
            name.
    """
    errors: list[str] = []
    grids: dict[StateName, set[tuple[str, ...]]] = {}
    for regime_name in in_message_order(regimes):
        regime = regimes[regime_name]
        for member in in_message_order(members):
            if isinstance(regime.state_transitions.get(member), Phased) or isinstance(
                regime.states.get(member), Phased
            ):
                errors.append(
                    f"Member {member!r} of {name!r} is phase-specific in regime "
                    f"{regime_name!r}; composite members need one law and one grid "
                    "for both phases."
                )
                continue
            grid = regime.states.get(member)
            if isinstance(grid, DiscreteGrid):
                grids.setdefault(member, set()).add(tuple(grid.categories))
    errors += [
        f"Member {member!r} of {name!r} is held on different grids "
        f"{sorted(grids[member])}; every carrying regime needs the same one."
        for member in in_message_order(frozenset(grids))
        if len(grids[member]) > 1
    ]
    if errors:
        raise ModelInitializationError(format_messages(tuple(errors)))


def _value_grid_inputs(
    *,
    name: StateName,
    members: tuple[StateName, ...],
    engine: frozendict[RegimeName, EngineRegime],
    regimes: frozendict[RegimeName, Regime],
    derived_categoricals: DeclaredDerivedCategoricals,
) -> frozenset[ReferenceName]:
    """Refuse members declared by their values; return the other value-grid reads.

    A value grid hands its values to user functions and its codes to the engine.
    Members are read through generated decoders as codes, so a member declared by
    its values is refused; the returned names (`x` and `next_x` of every other value
    grid) are what a member law may not read.
    """
    valued = (
        {
            (regime_name, variable)
            for regime_name, regime in engine.items()
            for variable, grid in regime.solution.grids.items()
            if _is_value_grid(grid)
        }
        | {
            (regime_name, variable)
            for regime_name, regime in regimes.items()
            for variable, grid in regime.derived_categoricals.items()
            if _is_value_grid(grid)
        }
        | {
            (None, variable)
            for variable, grid in derived_categoricals.items()
            if _is_value_grid(grid)
        }
    )
    for regime_name, variable in sorted(valued, key=str):  # noqa: MOR006 - which member is refused first; str order
        if variable in members:
            msg = (
                f"Member {variable!r} of {name!r} is declared by its values in regime "
                f"{regime_name!r}; composite members must be held on category grids."
            )
            raise ModelInitializationError(msg)
    names = {variable for _, variable in valued}
    return frozenset({*names, *(f"next_{variable}" for variable in names)})


def _is_value_grid(grid: Grid) -> bool:
    """Whether `grid` is a discrete grid declared by its values."""
    return isinstance(grid, DiscreteGrid) and grid.values is not None  # noqa: PD011


def lower_composite_initial_conditions(
    *,
    initial_conditions: UserInitialConditions | pd.DataFrame,
    lowerings: frozendict[StateName, CompositeLowering],
    regime_names_to_ids: RegimeNamesToIds,
) -> UserInitialConditions | pd.DataFrame:
    """Replace member columns of initial conditions by composite codes.

    Only agents whose initial regime carries the members are encoded; every other
    agent keeps the missing code (`None` in a labelled frame), as the dense model
    does for a state its regime lacks. Member codes are checked for integrality and
    the int32 range before any conversion.

    Raises:
        InvalidInitialConditionsError: If a carrying agent's member tuple has no
            composite code, or a carrying agent's label is no category of its
            member.
        ValueError: If a member code is fractional or outside the int32 range.

    """
    if not lowerings:
        return initial_conditions
    if isinstance(initial_conditions, pd.DataFrame):
        return _lower_labelled_frame(frame=initial_conditions, lowerings=lowerings)
    if errors := _member_column_errors(
        initial_conditions=initial_conditions,
        lowerings=lowerings,
        regime_names_to_ids=regime_names_to_ids,
    ):
        raise InvalidInitialConditionsError(format_messages(errors))
    out = dict(initial_conditions)
    for name, lowering in lowerings.items():
        present = [member for member in lowering.members if member in out]
        if not present:
            continue
        columns = {
            member: np.asarray(safe_to_int_dtype(value=out.pop(member), name=member))
            for member in present
        }
        n_agents = (
            len(np.asarray(out["regime_id"]))
            if "regime_id" in out
            else len(columns[present[0]])
        )
        carrying = (
            np.isin(
                np.asarray(out["regime_id"]),
                [int(regime_names_to_ids[regime]) for regime in lowering.carriers],  # noqa: MOR006 - membership test by np.isin
            )
            if "regime_id" in out
            else np.ones(n_agents, dtype=bool)
        )
        composite = np.full(n_agents, MISSING_CAT_CODE, dtype=np.int32)
        if carrying.any():
            rows = np.stack(
                [columns[member] for member in lowering.members], axis=1
            ).astype(np.int64)
            composite[carrying] = _encode_or_fail(
                lowering=lowering, rows=rows[carrying]
            )
        out[name] = jnp.asarray(composite)
    return frozendict(out)


def _member_column_errors(
    *,
    initial_conditions: UserInitialConditions,
    lowerings: frozendict[StateName, CompositeLowering],
    regime_names_to_ids: RegimeNamesToIds,
) -> tuple[str, ...]:
    """Name each composite whose member columns are of the wrong length or missing.

    A member column gives one code per agent, and every member of a composite is
    given once any agent starts in a regime that carries it. Composites in name
    order.
    """
    errors: list[str] = []
    for name in in_message_order(lowerings):
        lowering = lowerings[name]
        present = [
            member for member in lowering.members if member in initial_conditions
        ]
        if not present:
            continue
        lengths = {
            member: len(np.asarray(initial_conditions[member])) for member in present
        }
        n_agents = (
            len(np.asarray(initial_conditions["regime_id"]))
            if "regime_id" in initial_conditions
            else lengths[present[0]]
        )
        if wrong_length := sorted(
            member for member in present if lengths[member] != n_agents
        ):
            errors.append(
                f"Initial member columns {wrong_length} must give one code per "
                f"agent ({n_agents})."
            )
            continue
        carrying = (
            np.isin(
                np.asarray(initial_conditions["regime_id"]),
                [int(regime_names_to_ids[regime]) for regime in lowering.carriers],  # noqa: MOR006 - membership test by np.isin
            ).any()
            if "regime_id" in initial_conditions
            else n_agents > 0
        )
        if carrying and (missing := sorted(set(lowering.members) - set(present))):
            errors.append(
                f"Initial conditions give {present} but not {missing}, which "
                "agents starting in a regime that carries them need."
            )
    return tuple(errors)


def _unknown_label_errors(
    *, frame: pd.DataFrame, lowerings: frozendict[StateName, CompositeLowering]
) -> tuple[str, ...]:
    """Name each member whose given labels are not among its categories.

    Composites in name order, their members in declared order.
    """
    errors: list[str] = []
    for name in in_message_order(lowerings):
        lowering = lowerings[name]
        if not any(member in frame for member in lowering.members):
            continue
        members = frame.reindex(columns=list(lowering.members))
        carrying = frame["regime_name"].isin(lowering.carriers).to_numpy()
        given = carrying & members.notna().all(axis=1).to_numpy()
        for member, labels in zip(
            lowering.members, lowering.member_labels, strict=True
        ):
            if unknown := sorted(set(members[member][given].astype(str)) - set(labels)):
                errors.append(
                    f"Initial labels {unknown} of {member!r} are not among its "
                    f"categories {list(labels)}."
                )
    return tuple(errors)


def _lower_labelled_frame(
    *, frame: pd.DataFrame, lowerings: frozendict[StateName, CompositeLowering]
) -> pd.DataFrame:
    """Replace member label columns by composite labels on carrying agents."""
    if errors := _unknown_label_errors(frame=frame, lowerings=lowerings):
        raise InvalidInitialConditionsError(format_messages(errors))
    out = frame.copy()
    for name, lowering in lowerings.items():
        if not any(member in out for member in lowering.members):
            continue
        members = out.reindex(columns=list(lowering.members))
        carrying = out["regime_name"].isin(lowering.carriers).to_numpy()
        given = carrying & members.notna().all(axis=1).to_numpy()
        rows = np.stack(
            [
                pd.Categorical(members[member], categories=labels).codes
                for member, labels in zip(
                    lowering.members, lowering.member_labels, strict=True
                )
            ],
            axis=1,
        ).astype(np.int64)
        composite = np.full(len(out), None, dtype=object)
        codes = _encode_or_fail(lowering=lowering, rows=rows[given])
        composite[given] = np.asarray(lowering.labels, dtype=object)[codes]
        out = out.drop(columns=[m for m in lowering.members if m in out])
        out[name] = composite
    return out


def _encode_or_fail(*, lowering: CompositeLowering, rows: np.ndarray) -> np.ndarray:
    """Return the composite codes of member-code rows, refusing unreachable ones."""
    composite = lowering.encode_rows(rows)
    unknown = composite == MISSING_CAT_CODE
    if unknown.any():
        first = dict(
            zip(lowering.members, rows[np.argmax(unknown)].tolist(), strict=True)
        )
        msg = (
            f"{int(unknown.sum())} initial member tuples of "
            f"{list(lowering.members)} are not reachable, e.g. {first}."
        )
        raise InvalidInitialConditionsError(msg)
    return composite


# Integer arrays of any width: with x64 enabled, a helper may be int64.
type _SignedInts = Int[Array, "..."]


@dataclass(frozen=True, kw_only=True, eq=False)
class _MemberDecoder:
    """Read one member's code off a composite code."""

    column: IntND
    """The member's code for every composite code."""

    def __call__(self, **kwargs: IntND) -> IntND:
        (code,) = kwargs.values()
        return jnp.take(self.column, code, mode="fill", fill_value=MISSING_CAT_CODE)


@dataclass(frozen=True, kw_only=True, eq=False)
class _CompositeEncoder:
    """Encode the members' next codes toward one target as a composite code."""

    laws: Callable[..., tuple[_SignedInts, ...]]
    """The member laws, returning next member codes in member order.

    Inputs follow the argument contract of a user economic function
    (`EconFunctionArg`). Helper values, including Python scalars, pass through
    unchanged. The returned member codes keep their signed-integer contract and are
    checked before indexing.
    """

    law_args: tuple[ReferenceName, ...]
    """Arguments of `laws`."""

    bound: FlatRegimeParams
    """Fixed parameters `laws` reads, by flat name."""

    encoding: IntND
    """Composite code of every member tuple in C order, flattened."""

    shape: tuple[int, ...]
    """Number of codes of every member."""

    n_stages: int
    """Number of stages in every period."""

    stage: int
    """Position of the source regime's stage within its period."""

    def __call__(self, **kwargs: EconFunctionArg) -> IntND:
        values = kwargs | dict(self.bound)
        if "period" in self.law_args:
            # The encoder reads the period, as a declared law does; the engine's
            # member laws it holds read the source's step and decode it themselves.
            period = cast("IntND", values["period"])
            values["period"] = period * self.n_stages + self.stage
        nexts = self.laws(**{arg: values[arg] for arg in self.law_args})
        return _read_flat(table=self.encoding, shape=self.shape, index=nexts)


@dataclass(frozen=True, kw_only=True, eq=False)
class _ReachableAtPeriod:
    """Whether a composite code is reachable at the period."""

    mask: IntND
    """Flattened table of shape `(n_periods, n_codes)`, one where reachable."""

    shape: tuple[int, int]
    """Number of periods and of composite codes."""

    name: StateName
    """Name of the composite state, the argument holding the code."""

    def __call__(self, **kwargs: IntND) -> BoolND:
        reached = _read_flat(
            table=self.mask,
            shape=self.shape,
            index=(kwargs["period"], kwargs[self.name]),
        )
        return reached == 1


def _read_flat(
    *, table: IntND, shape: tuple[int, ...], index: tuple[_SignedInts, ...]
) -> IntND:
    """Read a C-order flattened table, `MISSING_CAT_CODE` off its bounds.

    The bounds are checked in each index's own width, before it is narrowed to int32,
    so a wide code outside the table never wraps into it.
    """
    inside = jnp.ones((), dtype=bool)
    flat = jnp.zeros((), dtype=jnp.int32)
    for raw, size in zip(index, shape, strict=True):
        inside = inside & (raw >= 0) & (raw < size)
        position = jnp.clip(raw, 0, size - 1).astype(jnp.int32)
        flat = flat * size + position
    return jnp.where(inside, jnp.take(table, flat), MISSING_CAT_CODE)


def _publish(
    *,
    target: _MemberDecoder | _CompositeEncoder | _ReachableAtPeriod,
    args: tuple[tuple[ReferenceName, object], ...],  # noqa: PAN001 - annotation objects
    name: str,
    returns: object = DiscreteState,  # noqa: PAN001 - an annotation object
) -> None:
    """Give a callable instance the signature and annotations the DAG reads.

    `args` pairs each argument name with its annotation, in signature order.
    """
    publish_signature(
        target=target,
        signature=inspect.Signature(
            [
                inspect.Parameter(arg, inspect.Parameter.KEYWORD_ONLY, annotation=kind)
                for arg, kind in args
            ],
            return_annotation=returns,
        ),
    )
    object.__setattr__(target, "__annotations__", {**dict(args), "return": returns})
    object.__setattr__(target, "__name__", name)


def _category_class(*, name: StateName, n_codes: int) -> type[DataclassInstance]:
    labels = cast(
        "type[DataclassInstance]",
        make_dataclass(
            name.title().replace("_", ""),
            [(f"h{code}", ScalarInt) for code in range(n_codes)],
        ),
    )
    return categorical(ordered=False)(labels)


def _member_laws(
    *,
    regime: EngineRegime,
    members: tuple[StateName, ...],
    carriers: frozenset[RegimeName],
) -> frozendict[RegimeName, frozendict[str, Callable[..., IntND]]]:
    """Return the engine's member laws toward every carrying target."""
    laws: dict[RegimeName, frozendict[str, Callable[..., IntND]]] = {}
    for phase in (regime.solution, regime.simulation):
        for target, bundle in phase.transitions.items():
            if target in carriers and target not in laws:
                laws[target] = frozendict(
                    {f"next_{member}": bundle[f"next_{member}"] for member in members}
                )
    return frozendict(laws)


def _rewrite_regime(
    *,
    regime: Regime,
    regime_name: RegimeName,
    lowering: CompositeLowering,
    grid: DiscreteGrid,
    engine_transitions: frozendict[RegimeName, frozendict[str, Callable[..., IntND]]],
    value_inputs: frozenset[ReferenceName],
    fixed: FlatRegimeParams,
    period_mask: np.ndarray,
    n_stages: int,
    stage: int,
) -> Regime:
    """Hold the composite state in place of the members in one carrying regime."""
    name, members = lowering.name, lowering.members
    reachable_name = f"{name}_is_reachable"
    taken = (set(regime.states) - set(members)) | set(regime.functions)
    if (
        name in taken
        or set(members) & set(regime.functions)
        or reachable_name in regime.constraints
    ):
        msg = (
            f"Regime {regime_name!r} already declares {name!r}, the constraint "
            f"{reachable_name!r}, or a function named after a member of "
            f"{list(members)}."
        )
        raise ModelInitializationError(msg)
    functions = dict(regime.functions)
    for column, member in enumerate(members):
        decoder = _MemberDecoder(column=jnp.asarray(lowering.table[:, column]))
        _publish(target=decoder, args=((name, DiscreteState),), name=member)
        functions[member] = decoder
    transitions = {
        state: law
        for state, law in regime.state_transitions.items()
        if state not in members
    }
    if regime.state_transitions:
        transitions[name] = _composite_law(
            name=name,
            regime=regime,
            members=members,
            engine_transitions=engine_transitions,
            value_inputs=value_inputs,
            fixed=fixed,
            encoding=jnp.asarray(lowering.encoding),
            n_stages=n_stages,
            stage=stage,
        )
    check = _ReachableAtPeriod(
        mask=jnp.asarray(period_mask.ravel(), dtype=jnp.int32),
        shape=(period_mask.shape[0], period_mask.shape[1]),
        name=name,
    )
    _publish(
        target=check,
        args=((name, DiscreteState), ("period", ScalarInt)),
        name=reachable_name,
        returns=BoolND,
    )
    constraints = dict(regime.constraints) | {reachable_name: check}
    return regime.rebuild(
        state_order=(
            name,
            *(state for state in regime.state_order if state not in members),
        ),
        constraint_order=(*regime.constraint_order, reachable_name),
        states={name: grid}
        | {state: g for state, g in regime.states.items() if state not in members},
        functions=functions,
        # A decoder returns its member's code, so `<member>_code` still reads it.
        derived_categoricals={
            **regime.derived_categoricals,
            **lowering.member_grids[regime_name],
        },
        state_transitions=transitions,
        constraints=constraints,
    )


def _composite_law(
    *,
    name: StateName,
    regime: Regime,
    members: tuple[StateName, ...],
    engine_transitions: frozendict[RegimeName, frozendict[str, Callable[..., IntND]]],
    value_inputs: frozenset[ReferenceName],
    fixed: FlatRegimeParams,
    encoding: IntND,
    n_stages: int,
    stage: int,
) -> StateTransitionEntry:
    """Return the identity law, one encoder, or one encoder per target."""
    if not engine_transitions or all(
        isinstance(regime.state_transitions[member], _IdentityTransition)
        for member in members
    ):
        return fixed_transition(name)
    combined_by_target = {
        target: concatenate_functions(
            functions=dict(laws),
            targets=[f"next_{member}" for member in members],
            return_type="tuple",
            enforce_signature=False,
            set_annotations=True,
        )
        for target, laws in engine_transitions.items()
    }
    if errors := tuple(
        f"The member laws {sorted(engine_transitions[target])} of {name!r} toward "
        f"{target!r} read {read}, which are declared by their values; a composite "
        "state's member laws can only read category grids."
        for target in in_message_order(engine_transitions)
        if (
            read := sorted(
                (
                    set(inspect.signature(combined_by_target[target]).parameters)
                    - set(fixed)
                )
                & value_inputs
            )
        )
    ):
        raise ModelInitializationError(format_messages(errors))
    encoders = {}
    for target in engine_transitions:
        combined = combined_by_target[target]
        parameters = inspect.signature(combined).parameters
        encoder = _CompositeEncoder(
            laws=combined,
            law_args=tuple(parameters),  # noqa: MOR002 - the declared parameter order of the combined laws' signature
            bound=frozendict({a: fixed[a] for a in parameters if a in fixed}),
            encoding=encoding.ravel(),
            shape=tuple(encoding.shape),
            n_stages=n_stages,
            stage=stage,
        )
        _publish(
            target=encoder,
            args=tuple(
                (
                    arg,
                    DiscreteState
                    if parameter.annotation is inspect.Parameter.empty
                    else parameter.annotation,
                )
                for arg, parameter in parameters.items()  # noqa: MOR002 - the declared parameter order of the combined laws' signature
                if arg not in fixed
            ),
            name=f"next_{name}",
        )
        encoders[target] = encoder
    return next(iter(encoders.values())) if len(encoders) == 1 else encoders


def _period_masks(
    *, lowering: CompositeLowering, n_steps: int, n_stages: int
) -> frozendict[RegimeName, np.ndarray]:
    """Per carrying regime, which codes are reachable at which period.

    The generated constraint reads the period, not the step; a regime decides in
    one stage of each period, so its steps and periods correspond one to one.
    """
    masks = {
        regime_name: np.zeros((n_steps // n_stages, len(lowering.table)), dtype=bool)
        for regime_name in lowering.carriers
    }
    for (step, regime_name), tuples in lowering.reachable.by_node.items():
        # An empty successor set is a (0, n_members) table.
        rows = np.asarray(sorted(tuples), dtype=np.int64).reshape(
            len(tuples), len(lowering.members)
        )
        masks[regime_name][step // n_stages, lowering.encode_rows(rows)] = True
    return frozendict(masks)


def _consumed_fixed_params(
    *,
    engine: frozendict[RegimeName, EngineRegime],
    carriers: frozenset[RegimeName],
    fixed_params: UserParams,
    members: tuple[StateName, ...],
) -> frozenset[str]:
    """Return the flat `fixed_params` keys that fill a slot of a member law.

    The engine keys a law's fixed parameter as `<target>__next_<member>__<param>`
    within its source regime, so the template slot is that key under the source.
    """
    params_flat = flatten_regime_namespace(fixed_params)
    laws = {f"next_{member}" for member in members}
    return frozenset(
        candidate
        for source in carriers
        for key in engine[source].resolved_fixed_params
        if laws & set(key.split("__"))
        for candidate in find_param_candidates(
            qname=f"{source}__{key}", params_flat=params_flat
        )
    )
