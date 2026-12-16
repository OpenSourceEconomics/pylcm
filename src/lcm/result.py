"""User-facing `SimulationResult` with deferred DataFrame computation."""

import gc
import inspect
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import cloudpickle
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import pandas as pd

from _lcm.engine import PERSISTED_FIELD_NAMES, PeriodRegimeSimulationData, Regime
from _lcm.entry_validation import checked_first, fail_if_mistyped
from _lcm.regime_building.collective import NO_ROLE
from _lcm.simulation.additional_targets import (
    _collect_all_available_targets,
    _resolve_targets,
)
from _lcm.simulation.dissolution_route import DissolutionFallback
from _lcm.simulation.plan_summary import SimulationPlanSummary
from _lcm.simulation.result_dataframe import (
    _convert_to_categorical,
    _create_flat_dataframe,
)
from _lcm.simulation.result_metadata import ResultMetadata, _compute_metadata
from _lcm.time import TimeAxis
from _lcm.typing import (
    ActionName,
    ArrayTree,
    FlatParams,
    PeriodToRegimeToVArr,
    ReadOnlyHostArray,
    RegimeName,
    StateName,
    read_only_host_array,
)
from lcm._solver_api.entries import _LazyEntry
from lcm._solver_api.stores import ValueStore, ValueStoreBoundary
from lcm.typing import BoolND, FloatND, FunctionName
lazy from lcm.exceptions import IncompatibleSolutionError, InvalidAdditionalTargetsError
lazy from lcm.solver_api import SolutionResult

# Version of the directory layout `SimulationResult.save` writes and its readers
# read, stored in the file `_FORMAT_VERSION_FILE` at the directory root.
_SAVED_RESULT_FORMAT_VERSION = 1
_FORMAT_VERSION_FILE = "format_version"


def _fail_if_a_target_name_is_mistyped(
    *,
    arguments: frozendict[str, object],  # noqa: PAN001 - any supplied values
    signature: inspect.Signature,
) -> None:
    """Refuse a wrong target name, before beartype samples one."""
    del signature  # the target names have one declared type
    for name in ("additional_targets", "df_additional_targets"):
        if name in arguments:
            fail_if_mistyped(
                label=name,
                value=arguments[name],
                hint=Sequence[FunctionName],
                error=InvalidAdditionalTargetsError,
            )


@dataclass(frozen=True, kw_only=True)
class PolicyLookup:
    """The optimal choice and value at caller-supplied states of one regime-period."""

    action_names: tuple[ActionName, ...]
    """Action axes of the queried grid, including when taste shocks hide the choice."""

    actions: frozendict[ActionName, FloatND] | None
    """Argmax action value per action name, one entry per queried state row.

    `None` in a regime with taste shocks, where the discrete choice is random.
    """

    value: FloatND
    """Decision value using the solved continuation, per queried row and member.

    Without `Decoupled`, the hard maximum of `Q`, or with taste shocks the
    smoothed maximum `scale * logsumexp(Qc / scale)`.

    With `Decoupled`, the value profile at the objective's hard-max choice.
    With taste shocks, its expectation at the objective's noisy choice,
    including the selected centered shock. This is generally not a logsum of
    `Qc`: the choice probabilities come from the objective profile.

    The trailing axis is the regime's members, in member order (the
    `CollectiveUtility.tie_order` of a regime with several members): one entry,
    `"self"`, for a regime declared with a plain utility function. In a regime
    with several members and taste shocks, the deciding member's entry is its
    smoothed maximum. Every other member's entry is its mean action value under
    the deciding member's choice probabilities.
    """

    Q: FloatND | None = None
    """Action values over the queried action grid, or `None` unless requested.

    One leading row axis, then one axis per action in `action_names` order,
    then the member axis. Raw and unmasked: an infeasible entry holds the value
    the action would have,
    which may exceed `value`; only `F` excludes it from the maximization.
    """

    F: BoolND | None = None
    """Feasibility of each entry of `Q`, or `None` unless requested.

    The shape of `Q` without its member axis: feasibility is the regime's.
    """

    U: FloatND | None = None
    """Flow utility of each entry of `Q`, same shape, or `None` unless requested.

    The regime's `utility` at the queried state and action, raw and unmasked
    like `Q`.
    """

    CE: FloatND | None = None
    """Continuation of each entry of `Q`, same shape, or `None` unless requested.

    The certainty equivalent of next period's value, undiscounted: the `CE` that
    the regime's Koopmans aggregator combines with `U` into
    `Q == W(utility=U, CE=CE, ...)`. Under `LinearAggregator`,
    `Q == U + discount_factor * CE`. Zero in a terminal regime, where `Q == U`.
    An aggregator that reads a regime function, such as a type-specific discount
    factor, also needs that function's value to rebuild `Q` from `U` and `CE`.
    """

    Q_objective: FloatND | None = None
    """Value each entry of `Q` is chosen on, same shape, or `None`.

    With a `Decoupled` Koopmans aggregator, its simulate-phase objective
    aggregator applied to `U` and `CE`. Without taste shocks, the action is
    its first feasible maximizer and `value` is `Q` there. With taste shocks,
    conditional continuous choices maximize this profile, and their objective
    values determine the discrete choice probabilities. `None` when the
    Koopmans aggregator also chooses, or unless `Q_objective` is requested.
    """

    Qc: FloatND | None = None
    """Conditional value per discrete-action combination, or `None`.

    Filled for a regime with taste shocks only: one leading row axis, then one
    axis per discrete action of the queried grid. Without `Decoupled`, the max
    of `Q` over feasible continuous actions. With `Decoupled`, the value profile
    at the objective's first feasible continuous maximizer, not generally the
    max of `Q`. A combination without a feasible continuous action has `-inf`.
    In a regime with several members, the deciding member's own conditional
    value, with no member axis; every member shares the continuous actions attaining it.
    """

    choice_probabilities: FloatND | None = None
    """Probability of each discrete-action combination, shape of `Qc`, or `None`.

    Without `Decoupled`, `softmax(Qc / scale)` over the feasible combinations.
    With `Decoupled`, softmax of the objective's conditional continuous maxima
    divided by the scale, not generally of `Qc`. Exactly zero for an infeasible
    combination, and zero everywhere in a row without a feasible combination,
    whose `value` is `-inf`.
    """

    conditional_actions: frozendict[ActionName, FloatND] | None = None
    """Conditional continuous choices, one array of the shape of `Qc` each.

    With `Decoupled`, these maximize the objective and `Qc` reads the value
    profile there; they need not maximize the value profile itself.

    Filled for a regime with taste shocks only. A combination without a feasible
    continuous action holds the first grid value; mask it with
    `choice_probabilities > 0`.
    """


class SimulationResult:
    """Result object from model simulation with deferred DataFrame computation."""

    def __init__(
        self,
        *,
        raw_results: frozendict[
            RegimeName, frozendict[int, PeriodRegimeSimulationData]
        ],
        regimes: frozendict[RegimeName, Regime],
        flat_params: FlatParams,
        step_to_regime_to_V_arr: PeriodToRegimeToVArr,
        ages: TimeAxis,
        simulation_output_dtypes: frozendict[str, pd.CategoricalDtype],
        agent_batch_size: int | None = None,
        nested_policy_regimes: frozenset[RegimeName] = frozenset(),
        randomness: frozendict[str, str] = frozendict({}),
        plan_summary: SimulationPlanSummary | None = None,
        dissolution_fallbacks: tuple[DissolutionFallback, ...] = (),
        agent_rows: ReadOnlyHostArray | None = None,
    ) -> None:
        self._raw_results = raw_results
        self._regimes = regimes
        self._terminal_regime_names = frozenset(
            name for name, regime in regimes.items() if regime.terminal
        )
        self._flat_params = flat_params
        self._step_to_regime_to_V_arr = step_to_regime_to_V_arr
        self._ages = ages
        self._agent_batch_size = agent_batch_size
        self._solution: SolutionResult | None = None
        self._durable_identity = True
        # Diagnostics of the call that built this result; not saved.
        self._plan_summary = plan_summary
        self._dissolution_fallbacks = dissolution_fallbacks
        # The original rows of a simulation of selected codes, which holds
        # those rows alone; `None` for a simulation of the whole population.
        self._agent_rows = agent_rows
        self._metadata = _compute_metadata(
            regimes=regimes,
            raw_results=raw_results,
            simulation_output_dtypes=simulation_output_dtypes,
            ages=ages,
            nested_policy_regimes=nested_policy_regimes,
            randomness=randomness,
        )
        self._available_targets = tuple(sorted(_collect_all_available_targets(regimes)))

    @property
    def randomness(self) -> frozendict[str, str]:
        """Random-address version, PRNG implementations and precision of the run."""
        return self._metadata.randomness

    @property
    def raw_results(
        self,
    ) -> frozendict[RegimeName, frozendict[int, PeriodRegimeSimulationData]]:
        """Raw simulation results by regime and step.

        A step is one stage of one period, `Model.step_of`; without `stages` the
        step is the period.

        Leaves are `jax.Array`. When simulation uses multiple outer chunks, they
        are host-resident (CPU-backed), since each completed chunk is offloaded
        to host; a single outer chunk stays on the compute device.
        """
        return self._raw_results

    @property
    def flat_params(self) -> FlatParams:
        """Model parameters used in simulation."""
        return self._flat_params

    @property
    def step_to_regime_to_V_arr(self) -> PeriodToRegimeToVArr:
        """Value function arrays from the solution, keyed by step then regime.

        A block-major simulation holds the solution's `ValueStore`, which
        assembles each value when it is read.
        """
        return self._step_to_regime_to_V_arr

    @property
    def solution(self) -> SolutionResult | None:
        """The complete `SolutionResult` this simulation replayed.

        The result `Model.simulate` consumed, whether the caller passed it or
        the automatic solve produced it, so the values, replay artifacts, and
        metadata behind a simulation stay reachable from it. `None` once the
        result has been saved, and for a result read back with `load`.
        """
        return self._solution

    @property
    def plan_summary(self) -> SimulationPlanSummary | None:
        """The resolved execution plan this call's `simulate()` reported.

        Diagnostic only (route, agent devices, resolved widths, chunking,
        budget mode). Attached the same way as `solution`: never part of the
        constructor's persisted fields, so it is `None` after `save`/`load`.
        """
        return self._plan_summary

    @property
    def dissolution_fallbacks(self) -> tuple[DissolutionFallback, ...]:
        """Every agent sent down its gate's dissolution route.

        An agent that enters a gated target regime and finds no feasible
        action at its realised state takes the dissolution route of the gate it
        came through in that same period, so these are ordinary events of the
        model. With runtime checks on, each one is
        recorded here with the agent, period, regime, full state, source and
        fallback regime; with them off this is empty and a count per
        regime-period is logged. Diagnostic only, like `plan_summary`: empty
        after `save`/`load`.
        """
        return self._dissolution_fallbacks

    @property
    def regime_names(self) -> tuple[RegimeName, ...]:
        """Names of all regimes."""
        return self._metadata.regime_names

    @property
    def state_names(self) -> tuple[StateName, ...]:
        """Names of all state variables, in declared order.

        A regime lists its states as it declares them: model-level states first,
        then its own in `Regime.state_order`. The regimes are read in the order of
        their ids (`regime_names`), and a name that several regimes declare keeps
        the place of its first occurrence. A result read back with `load` has
        the names it was saved with.
        """
        return self._metadata.state_names

    @property
    def action_names(self) -> tuple[ActionName, ...]:
        """Names of all action variables, in declared order.

        The rule of `state_names`, with `Regime.action_order`.
        """
        return self._metadata.action_names

    @property
    def n_periods(self) -> int:
        """Number of periods in the simulation."""
        return self._metadata.n_periods

    @property
    def n_agents(self) -> int:
        """Number of agents simulated."""
        return self._metadata.n_agents

    @property
    def available_targets(self) -> tuple[FunctionName, ...]:
        """Names of all available additional targets.

        These can be passed to `to_dataframe(additional_targets=...)`. Includes utility
        functions, auxiliary functions, and constraints from all regimes, sorted
        by name: a regime declares no order for its functions.

        """
        return self._available_targets

    @checked_first(_fail_if_a_target_name_is_mistyped)
    def to_dataframe(
        self,
        *,
        additional_targets: Sequence[FunctionName] | Literal["all"] | None = None,
        use_categorical_codes: bool = False,
        terminal_rows: Literal["first", "all"] = "first",
    ) -> pd.DataFrame:
        """Convert simulation results to a flat pandas DataFrame.

        Args:
            additional_targets: Targets to compute. Can be:
                - None (default): No additional targets
                - Sequence[FunctionName]: Specific target names to compute
                - "all": Compute all available targets (see `available_targets`);
                  their columns are sorted by name
                Targets can be any function defined in a regime. Each target is
                computed for the regimes where it exists; rows from regimes without
                that target will have NaN. The result's saved outer chunk extent
                also bounds the number of agent-period rows evaluated together
                for these deferred targets.
            use_categorical_codes: If False (default), discrete variables (states,
                actions, and regime) are returned as pandas Categorical columns. A
                category-class grid's categories are its string labels. A grid
                declared with `values` gives an ordered Categorical whose
                categories are those numbers, all of them, observed or not; cast
                with `.astype(float)` before arithmetic. If True, discrete
                variables are returned as integer codes.
            terminal_rows: Which rows to emit for an agent in a terminal regime.
                Terminal regimes are absorbing: after entry, the agent is carried
                with frozen state through every later period the regime is active.
                - `"first"` (default): keep only each agent's entry row — a dead
                  agent appears once at death, like leaving a panel.
                - `"all"`: emit every solved period (the absorbing representation).

        Returns:
            DataFrame with simulation results. Its columns are, in this order:
            `agent_id`, `period`, `stage` (a model with stages), `regime_name`,
            `own_member` (a model with a collective regime), `value`, the
            `value_<member>` columns, the states in `state_names` order, the
            actions in `action_names` order, then the further columns such as
            `nested_policy_fallback` and `age`, and last the additional targets.
            Targets that one regime computes keep the order in which they were
            requested. Select columns by name, not by position.

        """
        resolved_targets = _resolve_targets(
            additional_targets=_frozen_targets(additional_targets),
            available_targets=self.available_targets,
        )

        df = _create_flat_dataframe(
            raw_results=self._raw_results,
            regimes=self._regimes,
            flat_params=self._flat_params,
            metadata=self._metadata,
            additional_targets=resolved_targets,
            ages=self._ages,
            agent_batch_size=self._agent_batch_size,
        )

        if terminal_rows == "first":
            df = _keep_first_terminal_row(
                df=df,
                terminal_regime_names=self._terminal_regime_names,
            )

        if not use_categorical_codes:
            return _convert_to_categorical(df=df, metadata=self._metadata)

        return df

    @checked_first(_fail_if_a_target_name_is_mistyped)
    def save(
        self,
        *,
        directory: Path,
        df_additional_targets: Sequence[FunctionName] | Literal["all"] | None = None,
        df_use_categorical_codes: bool = False,
    ) -> Path:
        """Persist the result to a directory.

        Five sibling artifacts land at the directory root:

        - `arrays/` — orbax checkpoint of the small array trees
          (`raw_results` and `flat_params`), whose individual leaves
          fit comfortably on a single device.
        - `V_arr/` — an orbax checkpoint of the solution value-function
          arrays. orbax streams each leaf's device-to-host transfer (a
          single-device leaf in place, a sharded leaf shard by shard), so
          a near-device-cap leaf does not need a second contiguous device
          buffer at save time.
        - `metadata.pkl` — cloudpickle of regimes, the age or period clock, pre-computed
          result metadata, the parameter scaffold, and the per-regime
          chunk specs needed to reassemble on `load`.
        - `simulated_data.arrow` — a feather dump of
          `self.to_dataframe(additional_targets=df_additional_targets,
          use_categorical_codes=df_use_categorical_codes)`, ready for
          downstream consumers that want the flat per-agent view without
          re-instantiating a `SimulationResult`.
        - `format_version` — the version of this layout, written last, which
          `load` and `load_solution` check before reading anything else.

        Args:
            directory: Target directory. Created if it does not exist;
                any `arrays/` or `V_arr/` checkpoint already present is
                overwritten, so re-running into the same directory is safe.
            df_additional_targets: Targets passed through to `to_dataframe`
                when projecting the on-disk arrow file. `None` (default)
                writes only the base columns (states, actions, regime, age,
                period, V_arr). Pass a sequence of target names to bake specific
                DAG outputs into the artifact, or `"all"` to include every
                available target — the latter can grow the file by an order
                of magnitude on large models with many DAG leaves.
            df_use_categorical_codes: Whether discrete variables are stored as
                pandas `Categorical` columns (default) or integer codes.
                Forwarded to `to_dataframe` as `use_categorical_codes`.

        Returns:
            The directory the result was written to.

        Notes:
            `save` consumes the in-memory result: on exit both
            `self.step_to_regime_to_V_arr` and `self._regimes` are
            empty mappings. The grid V-array (largest device-resident
            artifact) and the regimes' compiled `simulation` /
            `solution` phases (which pin XLA program workspaces on the
            device) are released before orbax stages the per-agent
            tree; otherwise the post-V-array D2H allocations exhaust
            the device on smaller GPUs. Callers needing further
            in-memory access after `save` must reload via
            `SimulationResult.load`. `to_dataframe` and `metadata.pkl`
            are produced upfront so the regimes are still available
            for their construction.

        """
        if not self._durable_identity:
            raise IncompatibleSolutionError(
                "An ephemeral simulation result cannot be persisted; "
                "export its dataframe instead."
            )
        df_additional_targets = _resolve_targets(
            additional_targets=_frozen_targets(df_additional_targets),
            available_targets=self.available_targets,
        )
        target = directory.resolve()
        target.mkdir(parents=True, exist_ok=True)
        # The version is written last, so a save that stops midway is refused.
        (target / _FORMAT_VERSION_FILE).unlink(missing_ok=True)

        # Save the solution and then drop the in-memory grid immediately. The
        # post-V-array D2H transfers (`to_dataframe`, orbax staging) need the
        # device pool the V-array was occupying.
        _save_period_to_regime_to_V_arr(
            period_to_regime_to_V_arr=self._step_to_regime_to_V_arr,
            output_dir=target / "V_arr",
        )
        self._step_to_regime_to_V_arr = frozendict({})
        self._solution = None
        gc.collect()

        # Snapshot metadata while `self._regimes` is still populated;
        # the on-disk pickle captures the regime objects so the
        # in-memory copy can be released afterwards.
        metadata = _SavedMetadata(
            regimes=self._regimes,
            flat_params=self._flat_params,
            ages=self._ages,
            result_metadata=self._metadata,
            available_targets=self._available_targets,
            agent_batch_size=self._agent_batch_size,
            agent_rows=self._agent_rows,
        )
        with (target / "metadata.pkl").open("wb") as fh:
            cloudpickle.dump(metadata, fh)

        # Drop the compiled `simulation` / `solution` phases
        # programs inside `self._regimes`; their XLA workspaces stay
        # live until the Python refs go, and the per-period D2H gathers
        # inside `to_dataframe` need a near-empty pool. When
        # `df_additional_targets` is set, the targets DAG needs the
        # compiled programs, so the drop is deferred until after the
        # dataframe is built.
        if df_additional_targets is None:
            self._regimes = frozendict({})
            gc.collect()

        # Defer the arrow write until after orbax succeeds so a partial
        # save doesn't leave stale per-agent data on disk.
        df = self.to_dataframe(
            additional_targets=df_additional_targets,
            use_categorical_codes=df_use_categorical_codes,
        )
        # Object columns can contain JAX 0-d arrays from constant targets.
        # Coerce those scalars for Feather while preserving numeric and
        # categorical column dtypes.
        for name in df.select_dtypes(include=["object"]).columns:
            df[name] = df[name].map(_coerce_jax_scalar_for_arrow)

        if self._regimes:
            self._regimes = frozendict({})
            gc.collect()

        small_array_tree: dict[str, _CheckpointTree] = {
            "raw_results": _raw_results_to_array_tree(self._raw_results),
        }
        _log_top_array_tree_leaves(
            tree=small_array_tree, top_k=20, label="save: small_array_tree"
        )
        checkpointer = ocp.StandardCheckpointer()
        checkpointer.save(target / "arrays", small_array_tree, force=True)
        # `StandardCheckpointer.save` is asynchronous; block until the
        # on-disk checkpoint is complete so the sibling
        # `simulated_data.arrow` write and any subsequent `load`
        # observe a consistent directory.
        checkpointer.wait_until_finished()
        df.to_feather(target / "simulated_data.arrow")
        (target / _FORMAT_VERSION_FILE).write_text(
            str(_SAVED_RESULT_FORMAT_VERSION), encoding="utf-8"
        )

        return target

    @classmethod
    def load_solution(
        cls, *, directory: Path
    ) -> frozendict[int, frozendict[RegimeName, FloatND]]:
        """Read only the solution from a directory produced by `save`.

        Restores `V_arr/` and nothing else. A consumer that compares or reuses
        value functions — a solver head-to-head, a warm start — therefore pays
        neither the per-agent checkpoint nor the metadata pickle, and does not
        need the device placement their leaves carry: the per-agent leaves are
        written from wherever the simulate loop left them, which need not be a
        device the reading process has.

        Args:
            directory: Directory `save` wrote to, holding the `V_arr/`
                checkpoint.

        Returns:
            Immutable mapping of steps to regime value-function arrays.

        Raises:
            IncompatibleSolutionError: If the directory holds another format version.

        """
        source = directory.resolve()
        _fail_if_saved_in_another_format(directory=source)
        return _load_period_to_regime_to_V_arr(input_dir=source / "V_arr")

    @classmethod
    def load(cls, *, directory: Path) -> SimulationResult:
        """Read a result from a directory produced by `save`.

        Reads `arrays/` (orbax, small trees), `V_arr/` (orbax solution
        checkpoint), and `metadata.pkl` (cloudpickle). The `simulated_data.arrow`
        artifact is not consumed — `to_dataframe` re-derives it on
        demand. Sharded arrays inside `arrays/` are restored onto the
        same sharding they had at save time, so no implicit gather
        happens during load.
        """
        source = directory.resolve()
        _fail_if_saved_in_another_format(directory=source)

        with (source / "metadata.pkl").open("rb") as fh:
            metadata: _SavedMetadata = cloudpickle.load(fh)

        array_tree = _restore_array_tree(input_dir=source / "arrays")

        raw_results = _array_tree_to_raw_results(array_tree["raw_results"])
        period_to_regime_to_V_arr = _load_period_to_regime_to_V_arr(
            input_dir=source / "V_arr"
        )

        instance = cls.__new__(cls)
        instance._raw_results = raw_results  # noqa: SLF001
        instance._regimes = metadata.regimes  # noqa: SLF001
        instance._terminal_regime_names = frozenset(  # noqa: SLF001
            name for name, regime in metadata.regimes.items() if regime.terminal
        )
        instance._flat_params = metadata.flat_params  # noqa: SLF001
        instance._step_to_regime_to_V_arr = period_to_regime_to_V_arr  # noqa: SLF001
        instance._ages = metadata.ages  # noqa: SLF001
        # An archive may hold the name listings as lists; loading freezes them.
        saved_names = metadata.result_metadata
        instance._metadata = replace(  # noqa: SLF001
            saved_names,
            regime_names=tuple(saved_names.regime_names),
            state_names=tuple(saved_names.state_names),
            action_names=tuple(saved_names.action_names),
        )
        instance._available_targets = tuple(metadata.available_targets)  # noqa: SLF001
        instance._agent_batch_size = metadata.agent_batch_size  # noqa: SLF001
        instance._agent_rows = (  # noqa: SLF001
            None
            if metadata.agent_rows is None
            else read_only_host_array(value=metadata.agent_rows)
        )
        instance._solution = None  # noqa: SLF001
        instance._durable_identity = True  # noqa: SLF001
        instance._plan_summary = None  # noqa: SLF001
        instance._dissolution_fallbacks = ()  # noqa: SLF001
        return instance

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(\n"
            f"  n_periods={self.n_periods},\n"
            f"  n_agents={self.n_agents},\n"
            f"  regime_names={self.regime_names},\n"
            f"  state_names={self.state_names},\n"
            f"  action_names={self.action_names}\n"
            f")"
        )


@dataclass(frozen=True)
class _SavedMetadata:
    """Non-array data persisted alongside the orbax array checkpoint."""

    regimes: frozendict[RegimeName, Regime]
    """Canonical regimes used to assemble the original result."""

    flat_params: FlatParams
    """Model parameters, cloudpickled whole. They are small scalars / short
    arrays (never the sharded grid- or agent-sized arrays), so the cloudpickle
    round-trip is cheap and keeps the JAX-array leaves intact."""

    ages: TimeAxis
    """Lifecycle age grid of the original model."""

    result_metadata: ResultMetadata
    """Pre-computed metadata; rebuilt to avoid re-deriving from regimes."""

    available_targets: tuple[FunctionName, ...]
    """Names of all additional targets exposed via `to_dataframe`."""

    agent_batch_size: int | None = None
    """Agent chunk size from `simulate`, reused to bound `to_dataframe` targets."""

    agent_rows: np.ndarray | None = None  # noqa: IMM011 - a pickle archive record: NumPy unpickles an array writable; `load` freezes it
    """Original rows of a simulation of selected codes; `None` for the whole
    population."""


def _fail_if_saved_in_another_format(*, directory: Path) -> None:
    """Refuse a saved result whose layout is not the one this pylcm writes.

    Raises:
        IncompatibleSolutionError: If the directory names another format version
            or none.
    """
    # A result saved before results carried a version has no version file.
    path = directory / _FORMAT_VERSION_FILE
    version = path.read_text(encoding="utf-8") if path.is_file() else None
    if version != str(_SAVED_RESULT_FORMAT_VERSION):
        raise IncompatibleSolutionError(
            f"The simulation result in {directory} was saved in format version "
            f"{version!r}; this pylcm reads format version "
            f"{_SAVED_RESULT_FORMAT_VERSION} only. Simulate the model again."
        )


@dataclass(frozen=True)
class _ArrayTreeLeaf:
    """Size record for one `jax.Array` leaf in a save-time array tree."""

    path: str
    """Dotted path from the tree root, e.g. `raw_results.regime_A.7.V_arr`."""

    shape: tuple[int, ...]
    """Leaf array shape."""

    dtype: jnp.dtype
    """Leaf array dtype."""

    n_bytes: int
    """`prod(shape) * dtype.itemsize` — what orbax must stage to host."""


def _keep_first_terminal_row(
    *, df: pd.DataFrame, terminal_regime_names: frozenset[RegimeName]
) -> pd.DataFrame:
    """Drop each agent's frozen post-entry terminal-regime rows.

    Terminal regimes are absorbing: an agent that enters one is carried with
    frozen state through every later period the regime is active. Keep every
    row up to and including the agent's first terminal-regime period;
    agents that never enter a terminal regime keep all rows.
    """
    is_terminal = df["regime_name"].isin(terminal_regime_names)
    entry_period = df["agent_id"].map(
        df.loc[is_terminal].groupby("agent_id")["period"].min()
    )
    keep = entry_period.isna() | (df["period"] <= entry_period)
    return df.loc[keep].reset_index(drop=True)


def _coerce_jax_scalar_for_arrow[T](value: T) -> T | bool | int | float:
    """Convert a 0-d JAX array to a Python scalar; pass everything else through."""
    if isinstance(value, jax.Array) and value.ndim == 0:
        return value.item()
    return value


# The tree orbax saves and restores: plain dicts with array leaves, read as
# mappings.
type _CheckpointTree = ArrayTree | Mapping[str, _CheckpointTree]  # noqa: IMM002 - orbax saves and restores plain-dict trees


def _collect_array_tree_leaf_sizes(
    *,
    tree: Mapping[str, _CheckpointTree],  # noqa: IMM001 - orbax saves and restores plain-dict trees
) -> tuple[_ArrayTreeLeaf, ...]:
    """Walk `tree` and return one `_ArrayTreeLeaf` per `jax.Array` leaf.

    Results come back sorted by `n_bytes` descending, equal sizes by path, so
    callers can log the biggest offenders first. Non-array leaves are skipped
    silently — orbax serialises only the array entries.
    """
    leaves = _walk_tree(node=tree, path_parts=())
    return tuple(sorted(leaves, key=_size_then_path))  # noqa: MOR006 - ties are broken by the unique path


def _size_then_path(leaf: _ArrayTreeLeaf) -> tuple[int, str]:
    return -leaf.n_bytes, leaf.path


def _walk_tree(
    *, node: _CheckpointTree, path_parts: tuple[str, ...]
) -> frozenset[_ArrayTreeLeaf]:
    """Return the `jax.Array` leaves below `node`; each has its own path."""
    if isinstance(node, jax.Array):
        return frozenset(
            {
                _ArrayTreeLeaf(
                    path=".".join(path_parts),
                    shape=tuple(node.shape),
                    dtype=node.dtype,
                    n_bytes=int(node.size) * node.dtype.itemsize,
                )
            }
        )
    if isinstance(node, Mapping):
        return frozenset(
            leaf
            for key, value in node.items()
            for leaf in _walk_tree(node=value, path_parts=(*path_parts, str(key)))
        )
    return frozenset()


def _log_top_array_tree_leaves(
    *,
    tree: Mapping[str, _CheckpointTree],  # noqa: IMM001 - orbax saves and restores plain-dict trees
    top_k: int,
    label: str,
) -> None:
    """Emit the `top_k` biggest `jax.Array` leaves plus aggregate tree size.

    Writes directly to `sys.stderr` so the lines surface even during a
    silent run (`log_level="off"`).
    Each line carries path, shape, dtype, and size in GiB; the leading
    line reports total leaf count and aggregate bytes.
    """
    leaves = _collect_array_tree_leaf_sizes(tree=tree)
    total_bytes = sum(leaf.n_bytes for leaf in leaves)
    total_gib = total_bytes / (1024**3)
    print(  # noqa: T201
        f"[{label}] total: {len(leaves)} jax.Array leaves, "
        f"{total_bytes:,} bytes ({total_gib:.3f} GiB). Top {top_k}:",
        file=sys.stderr,
        flush=True,
    )
    for leaf in leaves[:top_k]:
        gib = leaf.n_bytes / (1024**3)
        print(  # noqa: T201
            f"  {gib:>8.4f} GiB  shape={leaf.shape!s:<24} "
            f"dtype={leaf.dtype!s:<10} path={leaf.path}",
            file=sys.stderr,
            flush=True,
        )


def _save_period_to_regime_to_V_arr(
    *,
    period_to_regime_to_V_arr: PeriodToRegimeToVArr,
    output_dir: Path,
) -> None:
    """Persist the solution as a single orbax checkpoint.

    orbax serialises each leaf with a streaming device-to-host transfer — a
    single-device leaf is read in place (no second contiguous device buffer) and a
    sharded leaf is transferred shard by shard — so a near-device-cap leaf does not
    blow up at save time. A block-major value is assembled on the host and saved
    from a host array, so the save never holds every complete value on a device;
    it is restored on the host. Periods are stringified so orbax can use them as
    path components. `force=True` overwrites any checkpoint already at
    `output_dir`, so re-running into an existing output directory replaces it
    rather than failing.
    """
    checkpointer = ocp.StandardCheckpointer()
    checkpointer.save(
        output_dir,
        _period_V_to_array_tree(period_to_regime_to_V_arr),
        force=True,
    )
    checkpointer.wait_until_finished()


def _load_period_to_regime_to_V_arr(
    *,
    input_dir: Path,
) -> frozendict[int, frozendict[RegimeName, FloatND]]:
    """Inverse of `_save_period_to_regime_to_V_arr`.

    Each leaf is restored onto its saved sharding, including CPU leaves when
    the default backend is GPU.
    """
    array_tree = _restore_array_tree(input_dir=input_dir)
    return _array_tree_to_period_V(array_tree)


def _restore_array_tree(*, input_dir: Path) -> Mapping[str, _CheckpointTree]:  # noqa: IMM001 - orbax restores a plain-dict tree
    """Restore recorded placements using explicit CPU backend device lookup."""
    checkpointer = ocp.StandardCheckpointer()

    def restore_target(
        leaf: ocp.metadata.value.Metadata,
    ) -> ocp.metadata.value.Metadata | jax.ShapeDtypeStruct:
        if not isinstance(leaf, ocp.metadata.value.ArrayMetadata):
            return leaf
        sharding = leaf.sharding
        if isinstance(sharding, ocp.metadata.SingleDeviceShardingMetadata):
            device_name = sharding.device_str.replace("TFRT_CPU_", "cpu:")
            if device_name.startswith("cpu:"):
                devices = {
                    str(device).replace("TFRT_CPU_", "cpu:"): device
                    for device in jax.local_devices(backend="cpu")
                }
                if device_name not in devices:
                    msg = f"Saved CPU device {device_name} is unavailable"
                    raise ValueError(msg)
                restored_sharding = jax.sharding.make_single_device_sharding(
                    devices[device_name]
                )
            else:
                restored_sharding = sharding.to_jax_sharding()
        else:
            restored_sharding = None if sharding is None else sharding.to_jax_sharding()
        return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=restored_sharding)

    metadata = checkpointer.metadata(input_dir).item_metadata
    if metadata is None:
        msg = "Checkpoint array metadata is unavailable"
        raise ValueError(msg)
    target = jax.tree.map(restore_target, metadata.tree)
    return checkpointer.restore(input_dir, target=target)


def _raw_results_to_array_tree(
    raw_results: frozendict[RegimeName, frozendict[int, PeriodRegimeSimulationData]],
) -> dict[str, _CheckpointTree]:  # noqa: IMM001 - orbax saves plain-dict trees
    """Convert raw results into a plain-dict tree of JAX arrays.

    Periods are stringified so orbax can use them as path components.
    """
    return {
        regime_name: {
            str(period): {
                "V_arr": data.V_arr,
                "actions": dict(data.actions),
                "states": dict(data.states),
                **({"shocks": dict(data.shocks)} if data.shocks else {}),
                "in_regime": data.in_regime,
                PERSISTED_FIELD_NAMES["own_member"]: data.own_member,
                "nested_policy_fallback": data.nested_policy_fallback,
            }
            for period, data in regime_dict.items()
        }
        for regime_name, regime_dict in raw_results.items()
    }


def _array_tree_to_raw_results(
    tree: _CheckpointTree,
) -> frozendict[RegimeName, frozendict[int, PeriodRegimeSimulationData]]:
    """Inverse of `_raw_results_to_array_tree`."""
    return frozendict(
        {
            regime_name: frozendict(
                {
                    int(period): _restored_period_data(_restored_level(period_tree))
                    for period, period_tree in _restored_level(regime_tree).items()
                }
            )
            for regime_name, regime_tree in _restored_level(tree).items()
        }
    )


def _restored_period_data(
    tree: Mapping[str, _CheckpointTree],  # noqa: IMM001 - a level of the plain-dict tree orbax restores
) -> PeriodRegimeSimulationData:
    """Rebuild one period's simulation data from its restored checkpoint level.

    A checkpoint without the member or fallback leaves gets the values a
    singleton regime without nested replay records.
    """
    in_regime = _restored_array(tree["in_regime"])
    own_member = tree.get(PERSISTED_FIELD_NAMES["own_member"])
    nested_policy_fallback = tree.get("nested_policy_fallback")
    return PeriodRegimeSimulationData(
        V_arr=_restored_array(tree["V_arr"]),
        actions=_restored_arrays(tree["actions"]),
        states=_restored_arrays(tree["states"]),
        shocks=_restored_arrays(tree.get("shocks", {})),
        in_regime=in_regime,
        own_member=jnp.full_like(in_regime, NO_ROLE, dtype=jnp.int32)
        if own_member is None
        else _restored_array(own_member),
        nested_policy_fallback=jnp.zeros_like(in_regime, dtype=bool)
        if nested_policy_fallback is None
        else _restored_array(nested_policy_fallback),
    )


def _restored_level(
    node: _CheckpointTree,
) -> Mapping[str, _CheckpointTree]:  # noqa: IMM001 - a level of the plain-dict tree orbax restores
    """Return one mapping level of a restored checkpoint tree."""
    if not isinstance(node, Mapping):
        msg = f"Checkpoint holds {type(node).__name__} where a mapping was saved"
        raise TypeError(msg)
    return node


def _restored_array(node: _CheckpointTree) -> jax.Array:
    """Return one array leaf of a restored checkpoint tree."""
    if not isinstance(node, jax.Array):
        msg = f"Checkpoint holds {type(node).__name__} where an array was saved"
        raise TypeError(msg)
    return node


def _restored_arrays(node: _CheckpointTree) -> frozendict[str, jax.Array]:
    """Return a restored mapping level whose values are array leaves."""
    return frozendict(
        {name: _restored_array(leaf) for name, leaf in _restored_level(node).items()}
    )


def _period_V_to_array_tree(
    period_to_regime_to_V_arr: PeriodToRegimeToVArr,
) -> dict[str, dict[RegimeName, FloatND]]:  # noqa: IMM001 - orbax saves plain-dict trees
    """Convert the per-period V-array dict into orbax-friendly form.

    Periods are stringified so orbax can use them as path components. A value
    a `ValueStore` can assemble on the host is placed on the host device.
    """
    if isinstance(period_to_regime_to_V_arr, ValueStore):
        host = jax.devices("cpu")[0]
        return {
            str(period): {
                regime: _host_or_device_value(
                    store=period_to_regime_to_V_arr,
                    period=period,
                    regime=regime,
                    host=host,
                )
                for regime in regimes
            }
            for period, regimes in period_to_regime_to_V_arr.items()
        }
    return {
        str(period): dict(regime_dict)
        for period, regime_dict in period_to_regime_to_V_arr.items()
    }


def _host_or_device_value(
    *,
    store: ValueStoreBoundary,
    period: int,
    regime: RegimeName,
    host: jax.Device,
) -> FloatND:
    """Return one stored value, on the host when its entry can be assembled there."""
    entry = store._raw(step=period, regime=regime)  # noqa: SLF001
    host_value = entry.host_value() if isinstance(entry, _LazyEntry) else None
    if host_value is None:
        return store[period][regime]
    return jax.device_put(host_value, host)


def _array_tree_to_period_V(
    tree: Mapping[str, _CheckpointTree],  # noqa: IMM001 - the plain-dict tree orbax restores
) -> frozendict[int, frozendict[RegimeName, FloatND]]:
    """Inverse of `_period_V_to_array_tree`."""
    return frozendict(
        {
            int(period): _restored_arrays(regime_tree)
            for period, regime_tree in tree.items()
        }
    )


def _frozen_targets(
    targets: Sequence[FunctionName] | Literal["all"] | None,  # noqa: IMM001 - entry freezer: takes the caller's raw value and returns it frozen
) -> tuple[FunctionName, ...] | str | None:
    """Freeze a public target sequence; a string or `None` passes unchanged."""
    return targets if targets is None or isinstance(targets, str) else tuple(targets)
