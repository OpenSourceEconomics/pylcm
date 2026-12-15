"""Normalize tagged current innovations and gather their original dated rows."""

from dataclasses import dataclass
from typing import Literal

import jax
import numpy as np
import pandas as pd

from _lcm.engine import Regime
from _lcm.shock_overrides import CurrentIIDOverride
from _lcm.simulation.agent_groups import AgentRows, read_only
from _lcm.simulation.composition_actions import query_producing_bindings
from _lcm.time import TimeAxis
from _lcm.typing import (
    ReadOnlyBoolHostArray,
    ReadOnlyHostArray,
    RegimeNamesToIds,
    frozen_host_array,
)
from lcm.exceptions import InvalidInitialConditionsError, InvalidSimulationInputError
from lcm.shocks import (
    BaseInnovations,
    PhysicalValues,
    ShockName,
    ShockOverride,
    ShockPathsInput,
    SimulationInitialConditionsInput,
)
from lcm.typing import (
    FloatND,
    IntND,
    RegimeName,
    StateName,
    UserInitialConditions,
    UserInitialConditionsInput,
)
lazy from _lcm.simulation.initial_conditions import resolve_initial_periods
lazy from _lcm.simulation.shock_paths import _agent_occupancy

type CurrentIIDOverrideSchema = frozendict[
    ShockName, tuple[Literal["base", "physical"], str]
]


@dataclass(frozen=True, kw_only=True)
class CurrentIIDOverrides:
    """Host-owned call inputs; only gathered cells cross the native boundary."""

    entries: frozendict[ShockName, ShockOverride]
    """Entry-only vectors, with their original scientific tags."""
    paths: frozendict[ShockName, ShockOverride]
    """Common or original-row paths, superseding entry values by name."""
    starts: ReadOnlyHostArray
    """Actual computational entry periods in original caller order."""

    @property
    def schema(self) -> CurrentIIDOverrideSchema:
        """Return array-free tag/dtype identity for exact native prototypes."""
        return frozendict(
            {
                name: (
                    "base" if isinstance(value, BaseInnovations) else "physical",
                    value.values.dtype.str,  # noqa: PD011 - tagged numeric record
                )
                for name, value in (self.entries | self.paths).items()
            }
        )


def split_current_iid_inputs(  # noqa: C901, PLR0912 - distinct entry/path boundaries
    *,
    initial: SimulationInitialConditionsInput | pd.DataFrame,
    paths: ShockPathsInput | None,
    names: frozenset[ShockName],
) -> tuple[
    UserInitialConditionsInput | pd.DataFrame,
    frozendict[ShockName, ShockOverride],
    frozendict[ShockName, ShockOverride],
    frozendict[StateName, jax.Array | np.ndarray],
]:
    """Extract current tags before state encoding, refusing ambiguous raw values."""
    entries = {}
    if isinstance(initial, pd.DataFrame):
        if names & set(initial.columns):
            raise InvalidInitialConditionsError(
                "Current-IID entry values require a mapping with BaseInnovations "
                "or PhysicalValues records."
            )
        ordinary = initial
    else:
        ordinary = {}
        for name, value in initial.items():
            if name in names:
                if not isinstance(value, BaseInnovations | PhysicalValues):
                    raise InvalidInitialConditionsError(
                        f"Current-IID entry {name!r} requires BaseInnovations "
                        "or PhysicalValues."
                    )
                entries[name] = value
            elif isinstance(value, BaseInnovations | PhysicalValues):
                raise InvalidInitialConditionsError(
                    f"Tagged entry {name!r} is not a named current-IID shock."
                )
            else:
                ordinary[name] = value
    current_paths, state_paths = {}, {}
    for name, value in (paths or {}).items():
        if name in names:
            if not isinstance(value, BaseInnovations | PhysicalValues):
                raise InvalidSimulationInputError(
                    f"Current-IID path {name!r} requires BaseInnovations "
                    "or PhysicalValues."
                )
            current_paths[name] = value
        elif isinstance(value, BaseInnovations | PhysicalValues):
            raise InvalidSimulationInputError(
                f"Tagged path {name!r} is not a named current-IID shock."
            )
        else:
            state_paths[name] = value
    return (
        ordinary,
        frozendict(entries),
        frozendict(current_paths),
        frozendict(state_paths),
    )


def resolve_current_iid_overrides(  # noqa: C901, PLR0912 - shapes and demanded periods
    *,
    entries: frozendict[ShockName, ShockOverride],
    paths: frozendict[ShockName, ShockOverride],
    initial: UserInitialConditions,
    regimes: frozendict[RegimeName, Regime],
    ages: TimeAxis,
    regime_names_to_ids: RegimeNamesToIds,
) -> CurrentIIDOverrides | None:
    """Validate dated shapes and demanded coverage without uploading full banks."""
    if not entries and not paths:
        return None

    readers = {}
    for regime_name, regime in regimes.items():
        periods = {}
        for period in (
            regime.simulation.programs.decision.keys()
            | regime.simulation.composition_queries.keys()
        ):
            composition_plan = regime.simulation.composition_queries.get(period)
            if composition_plan is not None:
                queries = (
                    ()
                    if composition_plan.full is None
                    else (
                        composition_plan.full,
                        *(
                            composition_plan.participating[name]
                            for name in composition_plan.final_actors
                        ),
                    )
                )
                names = frozenset(
                    shock
                    for query in queries
                    for binding in query_producing_bindings(queries=query).values()
                    for shock in binding.group.shocks
                )
            else:
                draw = regime.simulation.current_iid_draw_plan
                names = frozenset() if draw is None else frozenset(draw.physical_names)
            periods[period] = names
        readers[regime_name] = periods
    consumed = {
        name
        for periods in readers.values()
        for names in periods.values()
        for name in names
    }
    if unused := (entries.keys() | paths.keys()) - consumed:
        raise InvalidSimulationInputError(
            f"Tagged current-IID inputs {sorted(unused)} have no simulation reader."
        )
    if "age" not in initial or "regime_id" not in initial:
        raise InvalidInitialConditionsError(
            "Tagged current-IID inputs require entry time and regime_id."
        )
    count = len(initial["regime_id"])
    _, on_grid = resolve_initial_periods(ages=ages, initial_ages=initial["age"])
    if not np.all(on_grid):
        raise InvalidInitialConditionsError(
            "Current-IID entry times must be on the model clock."
        )
    normalized_entries, normalized_paths = {}, {}
    for source, target, dated in (
        (entries, normalized_entries, False),
        (paths, normalized_paths, True),
    ):
        for name, item in source.items():
            values = np.asarray(item.values)
            if dated:
                valid_shape = (values.ndim == 1 and values.size > 0) or (
                    values.ndim == 2  # noqa: PLR2004 - row-by-period path matrix
                    and values.shape[0] == count
                    and values.shape[-1] > 0
                )
            else:
                valid_shape = values.ndim == 1 and values.shape[0] == count
            if not valid_shape:
                shape = "(periods,) or (agents, periods)" if dated else "(agents,)"
                raise InvalidSimulationInputError(
                    f"Current-IID {'path' if dated else 'entry'} {name!r} "
                    f"requires shape {shape} in original row order; got {values.shape}."
                )
            target[name] = type(item)(values=values)
    occupancy, starts = _agent_occupancy(
        initial_ages=initial["age"],
        regime_ids=np.asarray(initial["regime_id"]),
        ages=ages,
        regimes=regimes,
        regime_names_to_ids=regime_names_to_ids,
    )
    for name, item in normalized_paths.items():
        values = item.values  # noqa: PD011 - tagged numeric record
        for regime_name, periods in readers.items():
            for period, names in periods.items():
                if (
                    name in names
                    and occupancy[regime_name][:, period].any()
                    and period >= values.shape[-1]
                ):
                    raise InvalidSimulationInputError(
                        f"Current-IID path {name!r} does not cover period {period} "
                        f"in regime {regime_name!r}."
                    )
    return CurrentIIDOverrides(
        entries=frozendict(normalized_entries),
        paths=frozendict(normalized_paths),
        starts=read_only(starts),
    )


def gather_current_iid_overrides(
    *,
    bank: CurrentIIDOverrides | None,
    names: frozenset[ShockName],
    period: int,
    agent_slice: slice | AgentRows,
) -> frozendict[ShockName, CurrentIIDOverride]:
    """Gather original rows, repeating the final real row only for inert padding."""
    if bank is None:
        return frozendict({})
    rows = (
        agent_slice.rows
        if isinstance(agent_slice, AgentRows)
        else np.arange(agent_slice.start or 0, agent_slice.stop)
    )
    rows = np.minimum(rows, len(bank.starts) - 1)
    result = {}
    for name in names:
        if name not in bank.entries and name not in bank.paths:
            continue
        if name in bank.paths:
            item = bank.paths[name]
            payload = item.values  # noqa: PD011 - tagged numeric record
            if period < payload.shape[-1]:
                values = (
                    np.full(len(rows), payload[period], dtype=payload.dtype)
                    if payload.ndim == 1
                    else payload[rows, period]
                )
                active = bank.starts[rows] <= period
            else:
                values = np.zeros(len(rows), dtype=payload.dtype)
                active = np.zeros(len(rows), dtype=bool)
        else:
            item = bank.entries[name]
            values = item.values[rows]  # noqa: PD011 - tagged numeric record
            active = bank.starts[rows] == period
        # A host gather is a fresh array; a device gather stays on its device.
        gathered: FloatND | IntND | ReadOnlyHostArray = (
            frozen_host_array(values) if isinstance(values, np.ndarray) else values
        )
        active_rows: ReadOnlyBoolHostArray = frozen_host_array(active)
        result[name] = CurrentIIDOverride(
            kind="base" if isinstance(item, BaseInnovations) else "physical",
            values=gathered,
            active=active_rows,
        )
    return frozendict(result)


def current_iid_override_prototype(
    *,
    schema: CurrentIIDOverrideSchema,
    names: tuple[ShockName, ...],
    n_agents: int,
    sharding: jax.sharding.Sharding,
) -> frozendict[ShockName, CurrentIIDOverride]:
    """Build exact array-free native operands without public input constructors."""
    return frozendict(
        {
            name: CurrentIIDOverride(
                kind=schema[name][0],
                values=jax.ShapeDtypeStruct(
                    (n_agents,), np.dtype(schema[name][1]), sharding=sharding
                ),
                active=jax.ShapeDtypeStruct((n_agents,), np.bool_, sharding=sharding),
            )
            for name in names
            if name in schema
        }
    )
