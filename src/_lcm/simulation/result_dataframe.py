"""DataFrame assembly for `SimulationResult.to_dataframe`."""

from collections.abc import Iterator
from functools import partial
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from _lcm.engine import PeriodRegimeSimulationData, Regime
from _lcm.params.edges import regime_kernel_params
from _lcm.processes.joint_normal_lowering import (
    coordinate_names,
)
from _lcm.regime_building.collective import member_name
from _lcm.simulation.additional_targets import (
    _compute_targets,
    _filter_targets_for_regime,
)
from _lcm.simulation.result_metadata import CategoryValue, ResultMetadata
from _lcm.time import ModelTime, TimeAxis, coordinate_kind
from _lcm.typing import (
    ActionName,
    FlatParams,
    FlatRegimeParams,
    ProcessName,
    RegimeName,
    StateName,
)
from _lcm.utils.containers import by_position, unique_in_order
from lcm.processes import JointNormalIIDProcess
from lcm.typing import BoolND, FloatND, FunctionName, IntND


def _create_flat_dataframe(
    *,
    raw_results: frozendict[RegimeName, frozendict[int, PeriodRegimeSimulationData]],
    regimes: frozendict[RegimeName, Regime],
    flat_params: FlatParams,
    metadata: ResultMetadata,
    additional_targets: tuple[FunctionName, ...] | None,
    ages: TimeAxis,
    agent_batch_size: int | None = None,
) -> pd.DataFrame:
    """Create a single flat DataFrame from all regime results.

    `regimes` may be empty (or missing entries) when `additional_targets`
    is `None` — in that case only the regime *name* is needed and the
    compiled `Regime` objects can be released ahead of the dataframe
    construction to free their XLA program workspaces. When
    `additional_targets` is set the matching regime objects must be
    present.
    """
    regime_dfs = tuple(
        _process_regime(
            regime_name=name,
            regime=regimes.get(name),
            joint_normals=metadata.regime_to_joint_normals.get(name, frozendict({})),
            regime_results=raw_results[name],
            regime_states=metadata.regime_to_states[name],
            regime_actions=metadata.regime_to_actions[name],
            publishes_nested_policy=metadata.regime_to_publishes_nested_policy[name],
            regime_params=regime_kernel_params(
                flat_params=flat_params, regime_name=name
            ),
            members=metadata.regime_to_members[name],
            publishes_role=bool(metadata.member_names_to_ids),
            additional_targets=additional_targets,
            ages=ages,
            agent_batch_size=agent_batch_size,
        )
        for name in metadata.regime_names
        if raw_results[name]
    )

    frame = _assemble_dataframe(
        regime_dfs=regime_dfs,
        state_names=metadata.state_names,
        action_names=metadata.action_names,
        member_value_names=_member_value_column_names(
            regime_names=metadata.regime_names,
            regime_to_members=metadata.regime_to_members,
        ),
    )
    if isinstance(ages, ModelTime) and ages.stages:
        # Rows are ordered by step; a step is a period and one of its stages.
        stage_names = [name for name, _ in ages.stages]
        frame["period"] = frame["period"] // ages.n_stages
        frame.insert(
            list(frame.columns).index("period") + 1,
            "stage",
            pd.Series(
                pd.Categorical(
                    [stage_names[ages.stage_of[name]] for name in frame["regime_name"]],
                    categories=stage_names,
                    ordered=True,
                ),
                index=frame.index,
            ),
        )
    shock_names = {
        name
        for periods in raw_results.values()
        for result in periods.values()
        for name in result.shocks
    }
    for name in shock_names:
        if (
            name in frame.columns
            and name.removeprefix("source__") in metadata.discrete_categories
        ):
            missing = frame[name] == -1
            if missing.any():
                # Categorical draws keep exact integer bits until host assembly.
                frame[name] = frame[name].mask(missing)
    return frame


def _member_value_column_names(
    *,
    regime_names: tuple[RegimeName, ...],
    regime_to_members: frozendict[RegimeName, tuple[str, ...]],
) -> tuple[str, ...]:
    """Name the per-member value columns in the order the regimes declare them.

    Each regime contributes `value_<member>` for every entry of
    its `members` tuple, in that tuple's order — the same order that fixes
    the trailing axis of its value function. Regimes are walked in
    `regime_names` order and a name already contributed by an earlier regime
    keeps its first position, so two regimes sharing a member share one
    column. The member `"self"` publishes the ordinary `value` column, which
    is not one of these.

    Args:
        regime_names: Names of all regimes in the model.
        regime_to_members: Mapping of regime names to their ordered member
            names.

    Returns:
        Column names, in publication order.

    """
    names: list[str] = []
    for regime_name in regime_names:
        for member in regime_to_members[regime_name]:
            column = _member_value_column_name(member)
            if column not in names and column != "value":
                names.append(column)
    return tuple(names)


def _process_regime(
    *,
    regime_name: RegimeName,
    regime: Regime | None,
    joint_normals: frozendict[ProcessName, JointNormalIIDProcess] = frozendict({}),
    regime_results: frozendict[int, PeriodRegimeSimulationData],
    regime_states: tuple[str, ...],
    regime_actions: tuple[str, ...],
    publishes_nested_policy: bool,
    regime_params: FlatRegimeParams,
    members: tuple[str, ...],
    publishes_role: bool,
    additional_targets: tuple[FunctionName, ...] | None,
    ages: TimeAxis,
    agent_batch_size: int | None = None,
) -> pd.DataFrame:
    """Process results for a single regime into a DataFrame.

    `publishes_role` is a property of the MODEL, not of this regime: a model
    with any collective regime publishes `own_member` for every regime,
    since a row that leaves a collective regime still has to say it now occupies no
    role. A model with none would carry a column that is the sentinel in every
    row, so it publishes none.

    `regime` is required only for optional targets. With
    `additional_targets=None`, only `regime_name` is read, so callers
    may pass `regime=None` after dropping compiled `Regime` objects to
    free device workspaces. `members` is read unconditionally (from
    `ResultMetadata`, computed while `regime` was still guaranteed
    present) so the regime's `value` column can be split even when `regime`
    itself is `None`.
    """
    # Extracted lazily, so one period's device buffers are live at a time.
    period_data = (
        _extract_period_data(
            result=regime_results[period],
            period=period,
            regime_states=regime_states,
            regime_actions=regime_actions,
            publishes_nested_policy=publishes_nested_policy,
            publishes_role=publishes_role,
        )
        for period in sorted(regime_results)
    )

    data: dict[str, np.ndarray | FloatND | IntND | BoolND | tuple[str, ...]] = dict(
        _concatenate_and_filter(
            period_data=period_data,
            layout=(
                "agent_id",
                "period",
                "value",
                "own_member",
                "nested_policy_fallback",
                *regime_states,
                *regime_actions,
            ),
        )
    )

    recorded_value = data.pop("value")
    data.update(_split_member_value(value=np.asarray(recorded_value), members=members))

    if coordinate_kind(ages) == "age":
        data["age"] = np.asarray(ages.values)[np.asarray(data["period"])]
    data["regime_name"] = (regime_name,) * len(data["period"])

    data.update(
        _project_joint_shocks(
            data=frozendict(data),
            joint_normals=joint_normals,
            regime_params=regime_params,
            agent_batch_size=agent_batch_size,
        )
    )

    if additional_targets:
        if regime is None:
            msg = (
                f"additional_targets requested for regime {regime_name!r} but "
                "the Regime object is unavailable. Pass the regime when "
                "constructing the dataframe."
            )
            raise ValueError(msg)
        targets_for_regime = _filter_targets_for_regime(
            targets=additional_targets, regime=regime
        )
        if targets_for_regime:
            target_values = _compute_targets(
                data=frozendict(data),
                targets=targets_for_regime,
                regime=regime,
                regime_params=regime_params,
                agent_batch_size=agent_batch_size,
            )
            n_rows = len(data["period"])
            data.update(
                {
                    # A target that reads no per-agent variable evaluates to one
                    # value for the whole regime and arrives 0-d. Give it its rows
                    # here rather than leaving pandas to broadcast it: pandas does
                    # not recognize a 0-d device array as a numeric scalar and
                    # would build an object column, costing it arithmetic,
                    # aggregation and Arrow round-tripping.
                    name: jnp.full(n_rows, value) if jnp.ndim(value) == 0 else value
                    for name, value in target_values.items()
                }
            )

    for group, process in joint_normals.items():
        for name in coordinate_names(group=group, process=process):
            data.pop(name, None)
    return pd.DataFrame(data)


def _project_joint_shocks(
    *,
    data: frozendict[str, np.ndarray | FloatND | IntND | BoolND | tuple[str, ...]],
    joint_normals: frozendict[ProcessName, JointNormalIIDProcess],
    regime_params: FlatRegimeParams,
    agent_batch_size: int | None,
) -> frozendict[str, np.ndarray]:
    """Publish named shocks without retaining the compiled decision programs."""
    projected: dict[str, np.ndarray] = {}
    for group, process in joint_normals.items():
        mean = cast("FloatND | None", regime_params.get(f"{group}__mean"))
        cov = cast("FloatND | None", regime_params.get(f"{group}__cov"))
        names = coordinate_names(group=group, process=process)
        standard = np.stack([np.asarray(data[name]) for name in names], axis=-1)
        n_rows = len(standard)
        batch_size = agent_batch_size or max(n_rows, 1)
        transform = jax.jit(jax.vmap(partial(process.transform, mean=mean, cov=cov)))
        chunks = [
            np.asarray(
                transform(standard=jnp.asarray(standard[start : start + batch_size]))
            )
            for start in range(0, n_rows, batch_size)
        ]
        physical = (
            np.concatenate(chunks) if chunks else np.empty((0, len(process.states)))
        )
        projected.update(
            {
                name: physical[:, dimension]
                for dimension, name in enumerate(process.states)
            }
        )
    return frozendict(projected)


def _split_member_value(
    *,
    value: np.ndarray,
    members: tuple[str, ...],
) -> frozendict[str, np.ndarray]:
    """Split a regime's 2D `value` column into per-member columns.

    A recorded value carries a trailing member axis
    (`PeriodRegimeSimulationData.V_arr`, shape `(n_rows, n_members)`), so
    `pd.DataFrame` cannot ingest it as a single "value" column. Naming is
    deterministic: `value_<member>` (`value` for the member `"self"`), one 1D
    column per entry of `members`, in the same order as the trailing axis
    (fixed by `Regime.members`).
    """
    return frozendict(
        {
            _member_value_column_name(member): value[:, i]
            for i, member in enumerate(members)
        }
    )


def _member_value_column_name(member: str) -> str:
    """Name a member's value column: `value_<member>`, and `value` for `"self"`."""
    return member_name(base="value", member=member)


def _extract_period_data(
    *,
    result: PeriodRegimeSimulationData,
    period: int,
    regime_states: tuple[str, ...],
    regime_actions: tuple[str, ...],
    publishes_nested_policy: bool,
    publishes_role: bool,
) -> frozendict[str, FloatND | IntND | BoolND]:
    """Extract data from a single period's simulation results."""
    data: dict[str, FloatND | IntND | BoolND] = {
        "agent_id": jnp.arange(len(result.in_regime), dtype=jnp.int32),
        "period": jnp.full_like(result.in_regime, period, dtype=jnp.int32),
        "_in_regime": result.in_regime,
        "value": result.V_arr,
    }

    # The role each row occupies. Only a model with a collective regime has
    # roles to occupy; elsewhere the column would be the no-role sentinel in
    # every row of every user's frame.
    if publishes_role:
        data["own_member"] = result.own_member

    # Per-agent flag that a continuous-outer off-grid policy read was refused
    # and the grid-argmax pair retained. Only NNBEGM regimes can publish the flag;
    # omitting it elsewhere avoids a constant-False column in unrelated results.
    if publishes_nested_policy:
        data["nested_policy_fallback"] = result.nested_policy_fallback

    for name in regime_states:
        if name in result.states:
            data[name] = result.states[name]

    for name in regime_actions:
        if name in result.actions:
            data[name] = result.actions[name]
    data.update(result.shocks)

    return frozendict(data)


def _concatenate_and_filter(
    *,
    period_data: Iterator[frozendict[str, FloatND | IntND | BoolND]],
    layout: tuple[str, ...],
) -> frozendict[str, np.ndarray]:
    """Concatenate period data on host and filter to in-regime agents.

    Pulls `period_data` one period at a time. For each leaf the
    transfer goes through `_to_host`, which falls back to `np.asarray`
    for single-device arrays and uses shard iteration for sharded ones
    (each shard transfers its local data independently, side-stepping
    the implicit XLA all-gather that a `np.asarray` on a sharded array
    would trigger). Once a period's leaves are on host, its data is
    dropped before the next period is pulled, so its device buffers
    become GC-eligible — peak device residency is one period's leaves,
    regardless of how many periods the result spans.
    """
    mask_chunks: list[np.ndarray] = []
    host_chunks: dict[str, dict[int, np.ndarray]] = {}
    # The period's index is the count of masks so far: `enumerate` caches its
    # result tuple, which would keep the previous period's data alive while the
    # next one is pulled.
    for data in period_data:
        index = len(mask_chunks)
        mask_chunks.append(_to_host(data["_in_regime"]).astype(bool))
        for key in sorted(data):
            if key != "_in_regime":
                host_chunks.setdefault(key, {})[index] = _to_host(data[key])
        del data

    # Extra shock columns can vary by period. Give them a stable display
    # order after the common columns and declared state and action layouts.
    keys = unique_in_order(tuple(key for key in layout if key in host_chunks)) + tuple(
        sorted(set(host_chunks).difference(layout))
    )
    lengths = tuple(len(chunk) for chunk in mask_chunks)
    mask = np.concatenate(mask_chunks)
    del mask_chunks

    result: dict[str, np.ndarray] = {}
    for key in keys:
        chunks = host_chunks.pop(key)
        column = np.concatenate(
            [
                chunks[index] if index in chunks else np.full(length, np.nan)
                for index, length in enumerate(lengths)
            ]
        )
        del chunks
        result[key] = column[mask]
        del column

    return frozendict(result)


def _to_host(value: FloatND | IntND | BoolND) -> np.ndarray:
    """Copy a jax.Array (or numpy array) to a host-resident `np.ndarray`.

    For a value with at most one addressable shard the call collapses
    to `np.asarray`, which on a single-device jax.Array is a direct
    D2H copy. For a sharded value the loop walks
    `addressable_shards`, pulls each shard's local data to host, and
    drops it into the right slice of a host-allocated output via
    `shard.index`. This skips XLA's implicit all-gather into a
    contiguous device buffer — the contiguous reassembly happens in
    host memory, where the multi-GiB output is cheap.
    """
    shards = getattr(value, "addressable_shards", ())
    if len(shards) <= 1:
        return np.asarray(value)
    out = np.empty(value.shape, dtype=value.dtype)
    for shard in shards:
        out[shard.index] = np.asarray(shard.data)
    return out


def _assemble_dataframe(
    *,
    regime_dfs: tuple[pd.DataFrame, ...],
    state_names: tuple[StateName, ...],
    action_names: tuple[ActionName, ...],
    member_value_names: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Combine regime DataFrames, add missing columns, reorder, and sort."""
    if not regime_dfs:
        return _empty_dataframe(state_names=state_names, action_names=action_names)

    df = pd.concat(regime_dfs, ignore_index=True)
    df = _add_missing_columns(df=df, state_names=state_names, action_names=action_names)
    df = _reorder_columns(
        df=df,
        state_names=state_names,
        action_names=action_names,
        member_value_names=member_value_names,
    )
    return df.sort_values(["agent_id", "period"]).reset_index(drop=True)


def _empty_dataframe(
    *,
    state_names: tuple[StateName, ...],
    action_names: tuple[ActionName, ...],
) -> pd.DataFrame:
    """Create empty DataFrame with correct columns."""
    columns = ["agent_id", "period", "regime_name", "value"]
    columns.extend(state_names)
    columns.extend(action_names)
    return pd.DataFrame(columns=pd.Index(columns))


def _add_missing_columns(
    *,
    df: pd.DataFrame,
    state_names: tuple[StateName, ...],
    action_names: tuple[ActionName, ...],
) -> pd.DataFrame:
    """Add NaN columns for states/actions not present in DataFrame."""
    for name in state_names:
        if name not in df.columns:
            df[name] = float("nan")
    for name in action_names:
        if name not in df.columns:
            df[name] = float("nan")
    return df


def _reorder_columns(
    *,
    df: pd.DataFrame,
    state_names: tuple[StateName, ...],
    action_names: tuple[ActionName, ...],
    member_value_names: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Reorder columns: id, period, regime_name, role, value, states, actions, rest.

    `agent_id`, `period` and `regime_name` identify a row and are named
    unconditionally, so a frame that lacks one raises here rather than being
    published one column narrower. Two entries are conditional. A model with
    no collective regime publishes no `own_member`, and where it is
    published it joins the identifying block: which role a row occupies says
    who the row *is*, alongside which regime it is in. `"value"` is the other:
    an all-collective result has none, because `_process_regime` replaces it
    with `value_<member>` columns.

    Those member columns are named by `member_value_names`, which
    carries each collective regime's own `members` order — the order that
    also fixes the trailing axis of its value function. Selecting them by name
    rather than by a `value_` prefix leaves an ordinary computed column such as
    `value_of_leisure` in the trailing `rest` block where it belongs.
    """
    base = ["agent_id", "period", "regime_name"]
    if "own_member" in df.columns:
        base = [*base, "own_member"]
    if "value" in df.columns:
        base = [*base, "value"]
    member_value_cols = [c for c in member_value_names if c in df.columns]
    known = set(base) | set(state_names) | set(action_names) | set(member_value_cols)
    rest = [c for c in df.columns if c not in known]
    return df[[*base, *member_value_cols, *state_names, *action_names, *rest]]


def _convert_to_categorical(
    *,
    df: pd.DataFrame,
    metadata: ResultMetadata,
) -> pd.DataFrame:
    """Convert discrete columns to pandas Categorical dtype.

    Converts:
    - regime_name column: uses regime_names as categories
    - discrete state/action columns: uses categories from simulation metadata,
      the string labels of a category class or the numbers of a value grid

    """
    df = df.copy()

    df["regime_name"] = pd.Categorical(
        df["regime_name"], categories=metadata.regime_names
    )

    if "own_member" in df.columns and metadata.member_names_to_ids:
        df["own_member"] = _roles_to_categorical(
            codes=df["own_member"],
            member_names_to_ids=metadata.member_names_to_ids,
        )

    for var_name, merged_categories in metadata.discrete_categories.items():
        source_column = f"source__{var_name}"
        if source_column in df.columns:
            df[source_column] = _codes_to_categorical(
                codes=df[source_column],
                categories=merged_categories,
                ordered=metadata.discrete_ordered[var_name],
            )
        if var_name not in df.columns:
            continue

        needs_remap = any(
            metadata.regime_discrete_categories.get((rn, var_name)) != merged_categories
            for rn in metadata.regime_names
            if (rn, var_name) in metadata.regime_discrete_categories
        )

        if needs_remap:
            df[var_name] = _remap_codes_per_regime(
                df=df,
                var_name=var_name,
                merged_categories=merged_categories,
                ordered=metadata.discrete_ordered[var_name],
                metadata=metadata,
            )
        else:
            df[var_name] = _codes_to_categorical(
                codes=df[var_name],
                categories=merged_categories,
                ordered=metadata.discrete_ordered[var_name],
            )

    return df


def _remap_codes_per_regime(
    *,
    df: pd.DataFrame,
    var_name: str,
    merged_categories: tuple[CategoryValue, ...],
    ordered: bool,
    metadata: ResultMetadata,
) -> pd.Categorical:
    """Map per-regime integer codes to categories, then build a merged Categorical.

    When regimes define different categories for the same variable, the raw integer
    codes in the DataFrame correspond to each regime's own category ordering. This
    function converts per-regime codes to categories, then wraps them in a
    Categorical with the merged category set.

    """
    labels = pd.Series(pd.NA, index=df.index, dtype=object)

    for regime_name in metadata.regime_names:
        regime_cats = metadata.regime_discrete_categories.get((regime_name, var_name))
        if regime_cats is None:
            continue

        mask = df["regime_name"] == regime_name
        if not mask.any():
            continue

        codes_in_regime = df.loc[mask, var_name]
        valid = codes_in_regime.notna()
        int_codes = codes_in_regime[valid].astype(int)
        mapped = int_codes.map(dict(enumerate(regime_cats))).to_numpy()
        labels[mask & valid] = mapped

    return pd.Categorical(labels, categories=list(merged_categories), ordered=ordered)


def _roles_to_categorical(
    *,
    codes: pd.Series,
    member_names_to_ids: frozendict[str, int],
) -> pd.Categorical:
    """Label the role codes each row carries.

    A row in a singleton regime occupies no role, and the honest label for that
    is no label at all: it becomes a missing entry rather than a category
    competing with the real roles in a `value_counts` or a groupby.

    Args:
        codes: The raw `own_member` column.
        member_names_to_ids: The model's role vocabulary.

    Returns:
        The column as an unordered Categorical over the declared roles, in
        the order of their codes.
    """
    # The categories follow the role codes, never the vocabulary's key order.
    names = by_position(
        items=member_names_to_ids, position=member_names_to_ids.__getitem__
    )
    raw = codes.to_numpy()
    labels = np.full(raw.shape, -1, dtype=np.int64)
    for position, name in enumerate(names):
        labels[raw == member_names_to_ids[name]] = position
    return pd.Categorical.from_codes(  # ty: ignore[invalid-explicit-return]
        labels, categories=pd.Index(names), ordered=False
    )


def _codes_to_categorical(
    *,
    codes: pd.Series,
    categories: tuple[CategoryValue, ...],
    ordered: bool = False,
) -> pd.Categorical | pd.Series:
    """Convert integer codes to Categorical, handling NaN and out-of-range values.

    If values are outside the valid category range, returns the original series
    unchanged to avoid data loss.

    """
    codes_array = codes.to_numpy()
    has_nan = pd.isna(codes_array)
    n_categories = len(categories)

    valid_values = codes_array[~has_nan]
    if len(valid_values) > 0:
        int_values = valid_values.astype(int)
        if int_values.min() < 0 or int_values.max() >= n_categories:
            return codes

    if has_nan.any():
        int_codes = [-1 if pd.isna(c) else int(c) for c in codes_array]
        return pd.Categorical.from_codes(  # ty: ignore[no-matching-overload]
            int_codes,
            categories=pd.Index(categories),
            ordered=ordered,
        )

    return pd.Categorical.from_codes(  # ty: ignore[no-matching-overload]
        codes_array.astype(int),
        categories=pd.Index(categories),
        ordered=ordered,
    )
