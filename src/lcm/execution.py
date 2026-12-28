"""Public execution-policy configuration."""

from collections.abc import Mapping
from dataclasses import field
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal

from annotated_types import Ge, Gt, Lt, MinLen
from pydantic import Discriminator, InstanceOf, Tag
from pydantic.dataclasses import dataclass as pydantic_dataclass

from _lcm.input_validation import (
    CONFIG_FLOAT,
    EXACT_INT,
    FINITE,
    STRICT_CONFIG,
    NonEmptyName,
    translate_validation_errors,
)
from _lcm.zero_safe import Arithmetic
from lcm.typing import RegimeName

# The declared width of one execution axis: one width for every regime, or one
# width per named regime.
type AxisWidth = int | Mapping[RegimeName, int]


class WidthSearch(Enum):
    """How much of the width frontier a budgeted solve is willing to compile."""

    EXHAUSTIVE = "exhaustive"
    """Walk the ranked frontier widest-first and keep the first admitted candidate."""
    BOUNDED = "bounded"
    """Seed, shrink and refine within one evaluation budget per core."""


class InvariantBlockSchedule(Enum):
    """In which order a blocked solve visits periods and invariant codes."""

    PERIOD_MAJOR = "period_major"
    """Solve every code of a period before the next period; the default."""
    BLOCK_MAJOR = "block_major"
    """Solve each code through all of its periods before the next code.

    Simulation of that code's agents follows while its values are still on
    the device; its values are then retained on the host and its device
    buffers deleted.
    """


# A positive exact-integer width, block count or device count.
type _PositiveCount = Annotated[int, EXACT_INT, Gt(0)]

# A budget is told apart by its kind, so an error names only the form it chose.
type _DeviceMemoryBytes = Annotated[
    Annotated[_PositiveCount, Tag("bytes")]
    | Annotated[Literal["device"], Tag("device")]
    | Annotated[None, Tag("none")],
    Discriminator(
        lambda value: (
            "none" if value is None else "device" if isinstance(value, str) else "bytes"
        )
    ),
]

# A width is per-regime exactly when it is a mapping.
type _AxisWidth = Annotated[  # noqa: IMM001 - pydantic validation schema of the public input field `axis_widths`
    Annotated[_PositiveCount, Tag("width")]
    | Annotated[Mapping[NonEmptyName, _PositiveCount], MinLen(1), Tag("per_regime")],
    Discriminator(
        lambda value: "per_regime" if isinstance(value, Mapping) else "width"
    ),
]


@translate_validation_errors(ValueError)
@pydantic_dataclass(frozen=True, kw_only=True, config=STRICT_CONFIG)
class WidthSearchPolicy:
    """How a budgeted solve chooses a width when its first candidate is refused.

    - `EXHAUSTIVE` walks the ranked frontier widest-first and keeps the first
      admitted candidate: the widest feasible point, at the cost of compiling
      every ranked candidate above it. `max_evaluations`, `refinement_share`,
      `seed` and `hints` are ignored.
    - `BOUNDED` evaluates a seed, shrinks decisively on refusal and refines
      within one evaluation budget; keeps the widest admitted candidate found.
      The result may be narrower than the widest feasible point, and the
      refusal on exhaustion says the search, not the model, ran out.
    """

    kind: WidthSearch = WidthSearch.EXHAUSTIVE
    """Which of the two searches a budgeted solve runs."""
    max_evaluations: _PositiveCount = 24
    """Distinct width candidates evaluated by the memory-admission search per core,
    cache hits included. The optional post-selection materialised-gather pass
    has a separate, finite halving walk and is not charged to this count.
    Leave `halve_on_materialised_gather=False` (the default) when this
    admission-search count must also be the total width-evaluation ceiling.
    """
    refinement_share: Annotated[int, EXACT_INT, Ge(0)] = 8
    """Of `max_evaluations`, how many may be spent widening after admission."""
    seed: Literal["conservative", "widest"] = "conservative"
    """Start from the conservative bootstrap anchor, or from the widest candidate."""
    hints: Mapping[NonEmptyName, Mapping[NonEmptyName, _PositiveCount]] = field(
        default_factory=frozendict
    )
    """Regime name to a width mapping tried first; an incompatible hint is skipped."""

    def __post_init__(self) -> None:
        """Bound the refinement share by the budget and own the hints."""
        if self.refinement_share > self.max_evaluations:
            msg = (
                "WidthSearchPolicy.refinement_share must not exceed max_evaluations; "
                f"got {self.refinement_share} of {self.max_evaluations}."
            )
            raise ValueError(msg)
        object.__setattr__(self, "hints", _frozen_nested(self.hints))


@translate_validation_errors(ValueError)
@pydantic_dataclass(frozen=True, kw_only=True, config=STRICT_CONFIG)
class ExecutionConfig:
    """Hardware-local controls for solving and simulation.

    None of these values enters a model's durable fingerprint. By default a
    model plans against a device-memory budget derived from the devices that
    report an allocator pool limit (GPU, TPU); without a budget, omitted widths
    use conservative bootstrap choices. An axis width fixes the execution block
    of every program declaring that name; a sharded state spreads its grid axis
    over its regime's assigned devices.
    """

    device_memory_bytes: _DeviceMemoryBytes = "device"
    """Per-device ceiling for represented compiler reservation plus residency.

    The reservation enforces the raw peak and represented argument, output,
    alias, and temporary allocations. Runtime storage omitted by the compiler
    remains outside this accounting scope. `None` disables budget admission.

    - `"device"` (the default) derives the budget from the selected devices:
      the smallest reported pool limit less `device_memory_headroom_fraction`.
      Where no selected device reports a limit, as on CPU, the model runs
      unbudgeted. Routes that cannot be budgeted — `enable_jit=False`, and
      simulation through host gated or replay adapters — refuse it, naming the
      remedies.
    - `None` disables budget admission: every omitted width takes its bootstrap
      choice.
    - An integer is a budget every route must honour; a route that cannot be
      budgeted refuses it. A caller may pass the device's whole allocator pool
      limit here: the model resolves the ceiling it plans against by taking
      `device_memory_headroom_fraction` off every selected device's pool limit
      and keeping the smaller of that and this request.
    """

    device_memory_headroom_fraction: Annotated[
        float, CONFIG_FLOAT, FINITE, Ge(0.0), Lt(1.0)
    ] = 0.15
    """Share of each device's allocator pool kept out of the budget ceiling.

    An operational safety margin for pool pressure that lives outside the
    represented accounting: collective-communication buffers, library
    workspaces such as cuBLAS, the driver context, and allocator
    fragmentation. It is a policy awaiting workload validation, not a measured
    requirement, so a caller who has measured their own envelope may set it to
    `0.0` and plan against the whole pool.

    It moves only the ceiling a plan is admitted against; every compiler
    reservation and residency figure the admission compares to that ceiling is
    unchanged. A Python `int` or `float` in `[0, 1)`, stored as a `float`.
    """

    sharded_states: tuple[NonEmptyName, ...] = ()
    """States whose grid axis is spread over the regime's devices.

    Sharding is resolved per regime, from the state the regime actually carries:

    - A regime whose DAG reads the state carries its grid axis and runs on the
      submesh that axis defines.
    - A regime that never reads the state — so reachability prunes it there —
      publishes a value without the axis and runs on a single device. This is
      an ordinary plan for a terminal and a non-terminal regime alike, and the
      values crossing between the two placements are moved by the planner.

    A state every regime prunes leaves no axis to spread and is refused.

    A discrete state always qualifies. A continuous state qualifies only on a narrow
    route: it must be the sole sharded state, a model-level continuous grid with fixed
    nodes retained in every regime, solved everywhere with `GridSearch` under a
    hard maximum, and the regimes must carry no gated edges, taste shocks or
    `Decoupled` aggregator. Model construction
    checks every requirement and the error lists what a rejected model violates.
    """

    axis_widths: Mapping[NonEmptyName, _AxisWidth] = field(default_factory=frozendict)
    """Planner axis name to the block width it is compiled at; empty means planned.

    A width takes one of two forms, and the two may be mixed across axes:

    - A bare integer fixes that axis in every regime declaring it.
    - A mapping from regime name to width fixes it only in the regimes it
      names; every other regime keeps the width the planner chooses for it.

    The per-regime form serves the solve phase, where a regime's shape drives
    the choice: each regime is fixed independently, so two regimes of opposite
    shape need not share a width. Simulation plans without a regime in hand, so
    an axis only its programs declare takes the bare-integer form.

    The width of `"agent"` also sets how many agents are simulated at a time,
    rounded up to a multiple of the agent devices. Under a memory budget it is
    the only width simulation tries: one that does not fit raises
    `ExecutionPlanningError` with the required bytes and the budget.

    The width of `"query_cell"` is the number of cells one step of a loop on the
    device evaluates, in a regime with a composition action. It is not a batch size
    of a loop on the host. A smaller width needs less memory but more steps, which
    run one after another: the number of cells divided by the width. A very small
    width on a large grid can take hours to compile, and pylcm warns about it.
    """

    axis_width_ceilings: Mapping[NonEmptyName, _PositiveCount] = field(
        default_factory=frozendict
    )
    """Planner axis name to the widest block it may be compiled at; empty means none.

    A ceiling is an upper bound, not an override: the planner keeps every legal
    candidate at or below it and drops the wider ones. It leaves the axis extent,
    the output shape, the alignment and the floor of the axis untouched, and it
    binds only the axes it names. An axis whose `axis_widths` entry already fixes
    it is narrowed to the ceiling as well.

    A ceiling below an axis's narrowest legal width is refused when the axis is
    planned, naming the axis and the value.

    Under a memory budget, a ceiling on `"agent"` also caps how many agents are
    simulated at a time, rounded up to a multiple of the agent devices.
    """

    covered_axes: tuple[NonEmptyName, ...] = ()
    """Planner axis names whose conservative seed covers the whole extent.

    Without a budget, and as the conservative seed of a bounded search, an axis
    is lowered at the largest power of two below its extent. For an axis named
    here whose extent is at most the bootstrap cap and not a multiple of that
    power of two, the seed is the full extent instead, so the map over the axis
    needs no remainder program. A fixed width or a ceiling below the extent
    still binds. A bounded search refused at the covered width proposes the
    power-of-two width next. An empty tuple covers nothing.

    Only solve planning reads this option. Forward simulation plans its programs
    without it, so naming an axis that only simulation programs declare is
    accepted but covers nothing.
    """

    invariant_block_widths: Mapping[NonEmptyName, _PositiveCount] = field(
        default_factory=frozendict
    )
    """Invariant state to the number of its codes solved at once; empty blocks none.

    A state held fixed by `fixed_transition` makes every one of its codes an
    independent continuation problem. Naming it here solves each regime that
    carries it one code at a time, on the ordinary `GridSearch` route: the
    regime's period program runs once per code on the remaining states, and
    reads each continuation through that code's block only, so the replica a
    device holds of a typed continuation shrinks to one code's share. The
    code is a runtime operand of one shared executable per regime-period, and
    the published result has the unblocked solve's layout.

    Only width 1 and one state are supported. Model construction refuses, before
    anything is lowered, a state that is not provably invariant, a sharded state, a
    state no regime declares, and regimes the route does not serve: another solver,
    taste shocks, gated edges, edge-reference reads and a non-discrete grid for the
    state. Terminal regimes, which read no continuation, are solved unblocked.

    When the simulate phase provably keeps the state fixed too, and no regime
    declares taste shocks, gated edges or a policy replay, `simulate` groups
    agents by their starting code: each code's agents run in chunks of their
    own and read each value carrying the state through that code's block. Each
    agent keeps its original random keys and output row, so the panel is the
    ungrouped one. Otherwise simulation is ungrouped.
    """

    invariant_block_schedule: InvariantBlockSchedule = (
        InvariantBlockSchedule.PERIOD_MAJOR
    )
    """Order in which the blocked solve visits periods and codes.

    - `PERIOD_MAJOR` (the default) solves every code of a period before the
      next period and keeps every period's complete value on the device until
      the solve returns.
    - `BLOCK_MAJOR` solves one code through all of its periods, then the next
      code. A combined `simulate` (no `solution` passed) runs that code's
      agents while its values are still on the device. The code's values are
      then copied to the host and its device buffers deleted, so the device
      holds one code's values at a time. The result is still complete: each
      value is assembled from the retained codes, on the layout the
      period-major solve publishes, when it is read, and `ValueStore.materialize`
      refuses to place every value on a device whose budget they exceed.
      Simulating a block-major result reads one code's values at a time.

    `BLOCK_MAJOR` requires a blocked state in `invariant_block_widths` that
    every non-terminal regime carries; model construction refuses it otherwise.
    A terminal regime without the state is solved again with each code, and its
    value is published once. Construction also refuses a composition action that
    reads a stored value with the state, since it can need another code's value.
    Simulating from the schedule requires the grouped
    forward route; `simulate` refuses it otherwise. A device budget covers the solve of
    one code and the simulation of its agents beside that code's values. The
    published values and simulated panels are those of the period-major route.
    """

    value_storage: Literal["device", "host"] | Path = "device"
    """Where a solve keeps each period's values once no period still to be solved
    reads them.

    - `"device"` (the default) keeps every solved period's values on the device
      until the solve returns.
    - `"host"` copies each period's values, and the simulation policies of the
      EGM family, to pinned host memory while the next period computes, and
      frees the device copy once the period reading it has finished. The device
      then holds at most the values of three periods: the one being solved, the
      one it reads and one whose copy is still finishing. Reading a value or
      policy returns a device copy, so results, reads and simulated panels are
      those of device storage, bit for bit. Storage does not reorder the action
      grid. The copy runs on every backend, CPU
      included.
    - A directory buffers the values on disk, for when host memory is short too.
      Values and policies travel as under `"host"` and are then written, from a
      background thread, to a file of their own per solve, `solution-<id>.h5` in
      that directory; a written period leaves host memory. Host memory holds at
      most three periods waiting to be written: the solve queues each period and
      then waits, with no timeout, while more than two still wait. Reads load a
      value from the file. The file is in the `SolutionResult.save` format and is
      deleted with its result unless `SolutionResult.save` keeps a copy. While it
      is written, `solution-<id>.h5.partial` records the solve and how far it
      got, updated as each period lands. A failed solve leaves it behind as
      `solution-<id>.incomplete`, once nothing holds the failed solve any more.
      Should only flushing or renaming the finished file fail, the
      `.incomplete` file holds the complete solution and `load_solution` reads
      it.

    A copy or write that fails raises `ValueStorageError`, naming the period, the
    regime and the target, as does a directory the archive cannot be created in.
    A NaN is diagnosed while its period's values are still on the device, so no
    storage mode reads values back to report it.

    Under `InvariantBlockSchedule.BLOCK_MAJOR`, `"device"` keeps each code's
    values on the device through its solve and then copies them to host memory,
    as the schedule always has. `"host"` solves each code with host storage, so
    the device holds the window of one code, and keeps the pinned copies. A
    directory does the same and writes each code's blocks into one archive per
    solve, holding no block in memory. Component jobs take `"device"` only.

    A simulation from values kept off the device copies them there when a period
    reads them. It keeps those the current period reads and, with several chunks
    of agents, those of the next period.

    A simulation from a solution that `load_solution` restored works the same way
    under every setting. Under `"device"` and `"host"` the values are read from the
    archive once, into pinned host memory. Under a directory a simulation reads
    each value from the loaded archive when it needs it, so the archive must stay
    in place; nothing is written to the directory.

    A model that declares `shocks=` still holds all its values on the device,
    after a solve and after `load_solution`, under every setting.
    """

    action_partitions: Mapping[NonEmptyName, _PositiveCount] = field(
        default_factory=frozendict
    )
    """Regime name to the number of devices sharing its action product; empty
    shares none.

    Naming a regime here solves it on an action-parallel `GridSearch` route:
    the canonical action product is cut into that many contiguous runs of
    whole action blocks, each device of the regime's action group reduces its
    own run with the exact hard maximum, and the devices exchange one compact
    accumulator per state cell — best value, winning action identity and
    feasibility, and a collective regime's member values at its winner — which every
    device merges in partition order. Values equal the unpartitioned solve. The
    winning action is also the same, because both routes give a tie to the
    members in the order of `CollectiveUtility.tie_order` and then to the lowest
    action identity, and the
    partition does not change identities. Feasible `-inf` stays distinct from
    an all-infeasible cell, and signed zeros and NaNs keep their usual
    conventions.

    The regime's devices form a mesh of its sharded-state axes times this
    count, so a regime without a sharded state uses exactly this many devices
    and one with a sharded state uses the state's shards times this many.
    The action block width is capped so that every device owns at least one
    block where the product allows it.

    A count of one is the ordinary route. Model construction refuses, before anything is
    lowered, a count larger than the visible devices or the action product, a regime
    that does not exist, and regimes the route does not serve: terminal regimes, another
    solver, taste shocks, gated edges, a discrete sharded state, and a fixed action
    width that leaves a device without a block.
    """

    devices: (
        Annotated[tuple[Annotated[int, EXACT_INT, Ge(0)], ...], MinLen(1)] | None
    ) = None
    """Device ids the model may use, or `None` for every device JAX reports."""

    simulation_sharding: Literal["legacy", "agents"] = "legacy"
    """Use solve-derived placement, or shard forward agents on every device.

    The agents mode puts each compiled agent tile loop inside a device shard.
    Its agent width is a per-device upper bound, independent of solve axes.
    """

    arithmetic: Arithmetic = "fast"
    """How expectations over next period's values are computed.

    - `"fast"` (the default) forms plain weighted sums. A state that can occur with
      any positive probability and has the value `-inf` still makes the expectation
      `-inf`, however small the probability, and a state that cannot occur is
      ignored. A joint probability below the smallest normal number (about 1e-38
      for float32) counts as that number. Results can differ from `"exact"` in the
      last digits, so a choice between two nearly equal actions can differ too. If
      a sum of finite values exceeds the largest number of the dtype, the solution
      or simulation raises `InvalidValueFunctionError`, which names this option;
      with `runtime_checks=False` the value is NaN.
    - `"exact"` keeps the scale of each probability and value apart from its
      digits. Sums do not overflow, a very rare state keeps its contribution
      against a very large value, and a small gain survives large gains and
      losses that cancel. It takes more time and memory. Use it for values near
      the limits of the dtype (about 1e38 for float32 and 1e308 for float64).

    `solve` and `simulate` use the same setting. It applies to regimes solved by
    `GridSearch` and to the simulated choice on an action grid. `FactoredGridSearch`
    and the endogenous-grid solvers compute their solution in their own way. A
    solution that was saved can be loaded and simulated under either setting.
    """

    donate_buffers: bool = True
    """Allow eligible owned inputs to be donated by compiled solve programs."""

    halve_on_materialised_gather: bool = False
    """Opt in to halving a GridSearch cell width when its gather materialises.

    Disabled by default. Enable only for a measured workload and compiler/device
    configuration: unsuccessful trials still cost compilation time, and a fused
    program is not necessarily faster. Disabling this pass does not disable the
    ordinary memory-admission search.

    This targets one specific compiler pattern, observed on an NVIDIA A40 and not on
    other GPUs tried: past a device- and program-dependent cell count, XLA writes the
    continuation lookup table to device memory and the reduction reads it back, instead
    of recomputing it inside the reduction. The check matches that pattern in the
    optimized HLO text and nothing more. Similar layouts the compiler expresses through
    other fusion kinds or operations are not detected, and a future JAX/XLA release may
    emit HLO the check no longer recognises; "fused" below means only "this pattern was
    not found". The planner reads each compiled GridSearch solve program and, while one
    of its reduce fusions reads a gather table another fusion wrote, recompiles it at
    half the cell width. A width fixed through `axis_widths` is kept as given. A
    narrower width is kept only when the pattern is absent from its compiled program.
    When the walk reaches the narrowest width its cell axis admits and every program
    still materialises, or reaches a program whose structure the planner does not read
    completely, the solve keeps the width that passed memory admission, with its
    materialised gather and its already compiled program, and logs why no narrower width
    was kept. An unreadable program is diagnosed once and is never assumed fused. Under
    a device-memory budget, a narrower candidate is admitted like any other width: one
    that exceeds the budget raises `ExecutionPlanningError`. Each halving is a trial
    beyond `WidthSearchPolicy.max_evaluations`, and is compiled only when no earlier
    program shares its lowering. Other solvers and simulation are not checked.

    Halving is a bounded heuristic over the compiled executable, not a guarantee
    that no table is materialised or that the resulting program is faster: the
    compiler's choice need not be monotone in the width, so the walk can miss a
    useful width or give up at its floor although an unvisited width fuses.
    """

    width_search: InstanceOf[WidthSearchPolicy] = field(
        default_factory=WidthSearchPolicy
    )
    """How much of the width frontier a budgeted solve is willing to compile.

    The default walks the ranked frontier widest-first, so a solve keeps the
    widest feasible width and pays for every ranked candidate above it. The
    bounded policy trades that guarantee for an evaluation budget per core:
    the budgeted compilation waves take each core's next width from its search
    instead of from the ranked frontier.
    """

    @property
    def value_storage_kind(self) -> Literal["device", "host", "disk"]:
        """Where solved values are kept, naming a directory only as `"disk"`."""
        return "disk" if isinstance(self.value_storage, Path) else self.value_storage

    def __post_init__(self) -> None:
        """Reject repeated names and missing directories, and own every mapping."""
        for label, names in (
            ("covered_axes", self.covered_axes),
            ("sharded_states", self.sharded_states),
            ("devices", self.devices or ()),
        ):
            if len(set(names)) != len(names):
                msg = f"ExecutionConfig.{label} must be distinct; got {names!r}."
                raise ValueError(msg)
        _fail_if_value_storage_invalid(value_storage=self.value_storage)
        if isinstance(self.value_storage, Path):
            # Resolved now, so a later change of working directory cannot move it.
            object.__setattr__(self, "value_storage", self.value_storage.resolve())
        for name in (
            "axis_widths",
            "axis_width_ceilings",
            "invariant_block_widths",
            "action_partitions",
        ):
            object.__setattr__(self, name, _frozen_nested(getattr(self, name)))


def _fail_if_value_storage_invalid(
    *, value_storage: Literal["device", "host"] | Path
) -> None:
    """Require a value storage directory to exist."""
    if isinstance(value_storage, Path) and not value_storage.is_dir():
        raise ValueError(
            "ExecutionConfig.value_storage must name an existing directory, got "
            f"{value_storage!r}."
        )


def _frozen_nested(
    mapping: Mapping[str, int | Mapping[str, int]],  # noqa: IMM001 - entry freezer: takes a public field's raw value and returns it frozen
) -> frozendict[str, int | frozendict[str, int]]:
    """Copy a validated mapping, and each mapping value, into read-only mappings."""
    return frozendict(
        {
            key: frozendict(value) if isinstance(value, Mapping) else value
            for key, value in mapping.items()
        }
    )
