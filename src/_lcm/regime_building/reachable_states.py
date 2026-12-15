"""Reachable tuples of a declared set of deterministic discrete states.

The enumeration reads only the engine's own laws, constraint pools and fixed
parameters; it never solves. From declared start codes at the admissible initial
nodes, each period pushes every reachable tuple of the named states through their
laws toward every target the static regime graph of either phase retains:

- every code of each other discrete state or discrete action that the laws or the
  evaluable constraints read is tried, so the sets do not depend on probabilities;
- a constraint is evaluable when it reads only discrete variables, the period, the
  age and fixed parameters; any other constraint is skipped, which can only enlarge
  the sets, and is reported;
- a law that reads anything else, a stochastic law, or a state held on a
  non-discrete grid is refused, naming the law or state.

The union of every node's tuples is one code set for all periods; a tuple in it is
reachable at the periods whose nodes list it.
"""

import inspect
import itertools
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from dags import concatenate_functions
from numpy.typing import NDArray

from _lcm.engine import Regime, SimulationPhase, SolutionPhase
from _lcm.grids import Grid
from _lcm.time import TimeAxis, describe_step, landing_step
from _lcm.typing import (
    FlatRegimeParams,
    FunctionName,
    ReadOnlyHostArray,
    ReferenceName,
    RegimeName,
    StateName,
)
from _lcm.utils.containers import values_by_position
from lcm.exceptions import ModelInitializationError
from lcm.grids import DiscreteGrid
from lcm.transition import _period_by_age
from lcm.typing import ScalarFloat, ScalarInt, UserAge

type Phase = SolutionPhase | SimulationPhase
type Codes = tuple[int, ...]

_MAX_ROWS_PER_EVALUATION = 1 << 20
_TIME_ARGUMENTS = frozenset({"period", "age"})


@dataclass(frozen=True, kw_only=True)
class ReachableStates:
    """Reachable code tuples of the named states, per node and over all periods."""

    state_names: tuple[StateName, ...]
    """The enumerated states, in tuple order."""

    by_node: frozendict[tuple[int, RegimeName], frozenset[Codes]]
    """Per `(period, regime)` carrying the states, the tuples reachable there."""

    union: tuple[Codes, ...]
    """Sorted union of every node's tuples."""

    carriers: frozenset[RegimeName]
    """Regimes that carry every named state."""

    skipped_constraints: frozendict[
        tuple[RegimeName, FunctionName], tuple[ReferenceName, ...]
    ]
    """Constraints that read a non-enumerable input, with those inputs."""


def enumerate_reachable_states(
    *,
    regimes: frozendict[RegimeName, Regime],
    initial_nodes: frozenset[tuple[UserAge, RegimeName]],
    ages: TimeAxis,
    state_names: tuple[StateName, ...],
    start_codes: frozendict[StateName, tuple[int, ...]],
) -> ReachableStates:
    """Enumerate the tuples of `state_names` reachable from the declared starts.

    Args:
        regimes: Mapping of regime names to the canonical engine regimes.
        initial_nodes: The admissible `(age, regime)` starts.
        ages: The model's time axis.
        state_names: The deterministic discrete states to enumerate jointly.
        start_codes: Mapping of each named state to its admissible start codes.

    Returns:
        The reachable tuples per node and their union.

    Raises:
        ModelInitializationError: If a named state is not discrete in a regime
            carrying it, a regime carries only some of them, a regime without them
            leads into one with them, a start code is off the grid, or a law of a
            named state is stochastic or reads a non-enumerable input.

    """
    members = state_names
    carriers = _carriers(regimes=regimes, members=members)
    _fail_if_start_codes_are_invalid(
        regimes=regimes, carriers=carriers, members=members, start_codes=start_codes
    )
    period_of_age = _period_by_age(ages)
    evaluator = _SuccessorEvaluator(regimes=regimes, members=members, ages=ages)
    by_node: dict[tuple[int, RegimeName], set[Codes]] = {}
    starts = set(itertools.product(*(start_codes[m] for m in members)))
    # An agent starts in its regime's own stage of the period.
    for age, name in initial_nodes:
        if name in carriers:
            start = landing_step(ages=ages, step=period_of_age[age] - 1, target=name)
            by_node.setdefault((start, name), set()).update(starts)
    edges = _edges(regimes=regimes, carriers=carriers, ages=ages)
    for period in range(len(ages.exact_values) - 1):
        for source, target, phase_name in edges.get(period, ()):
            tuples = by_node.get((period, source))
            if tuples:
                by_node.setdefault(
                    (landing_step(ages=ages, step=period, target=target), target),
                    set(),
                ).update(
                    evaluator.successors(
                        phase_name=phase_name,
                        source=source,
                        target=target,
                        period=period,
                        tuples=frozenset(tuples),
                    )
                )
    return ReachableStates(
        state_names=members,
        by_node=frozendict(
            {node: frozenset(tuples) for node, tuples in sorted(by_node.items())}
        ),
        union=tuple(sorted({point for points in by_node.values() for point in points})),
        carriers=carriers,
        skipped_constraints=frozendict(sorted(evaluator.skipped.items())),
    )


def _carriers(
    *, regimes: frozendict[RegimeName, Regime], members: tuple[StateName, ...]
) -> frozenset[RegimeName]:
    """Return regimes carrying every member; refuse partial or non-discrete ones."""
    carriers: set[RegimeName] = set()
    for name, regime in sorted(regimes.items()):
        grids = regime.solution.grids
        held = [m for m in members if m in grids]
        if not held:
            continue
        if len(held) != len(members):
            missing = sorted(set(members) - set(held))
            msg = (
                f"Regime {name!r} carries {held} but not {missing}; every regime "
                "must carry all enumerated states or none of them."
            )
            raise ModelInitializationError(msg)
        for member in members:
            if not isinstance(grids[member], DiscreteGrid):
                msg = (
                    f"State {member!r} in regime {name!r} is held on "
                    f"{type(grids[member]).__name__}; only states on a discrete "
                    "grid can be enumerated."
                )
                raise ModelInitializationError(msg)
        carriers.add(name)
    return frozenset(carriers)


def _fail_if_start_codes_are_invalid(
    *,
    regimes: frozendict[RegimeName, Regime],
    carriers: frozenset[RegimeName],
    members: tuple[StateName, ...],
    start_codes: frozendict[StateName, tuple[int, ...]],
) -> None:
    """Require nonempty start codes on every member's grid."""
    if not carriers:
        msg = f"No regime carries the states {list(members)}."
        raise ModelInitializationError(msg)
    grids = regimes[min(carriers)].solution.grids
    for member in members:
        codes = start_codes.get(member, ())
        valid = set(_codes(grids[member]))
        if not codes or not set(codes) <= valid:
            msg = (
                f"Start codes of {member!r} must be a nonempty subset of its codes "
                f"{sorted(valid)}; got {codes!r}."
            )
            raise ModelInitializationError(msg)


def _edges(
    *,
    regimes: frozendict[RegimeName, Regime],
    carriers: frozenset[RegimeName],
    ages: TimeAxis,
) -> frozendict[int, tuple[tuple[RegimeName, RegimeName, str], ...]]:
    """Return each step's carrier-to-carrier edges of either phase.

    Refuses an edge entering a carrier from a regime without the states, since the
    enumeration has no tuple to start that edge from.
    """
    edges: dict[int, set[tuple[RegimeName, RegimeName, str]]] = {}
    for phase_name in ("solution", "simulation"):
        reachability = getattr(
            values_by_position(mapping=regimes, position=lambda item: item.regime_id)[
                0
            ],
            phase_name,
        ).reachability
        for step in range(reachability.n_steps - 1):
            for source in reachability.regime_names_by_id:
                if source not in reachability.active_regimes_by_period[step]:
                    continue
                for target in reachability.targets(step=step, source=source):
                    if target not in carriers:
                        continue
                    if source not in carriers:
                        msg = (
                            f"Edge {source} -> {target} at "
                            f"{describe_step(ages=ages, step=step)} enters a "
                            "regime carrying the enumerated states from one without "
                            "them."
                        )
                        raise ModelInitializationError(msg)
                    edges.setdefault(step, set()).add((source, target, phase_name))
    return frozendict({step: tuple(sorted(e)) for step, e in sorted(edges.items())})


class _SuccessorEvaluator:
    """Evaluate member laws and evaluable constraints on enumerated rows."""

    def __init__(
        self,
        *,
        regimes: frozendict[RegimeName, Regime],
        members: tuple[StateName, ...],
        ages: TimeAxis,
    ) -> None:
        self._regimes = regimes
        self._members = members
        self._ages = ages
        # Compiled programs that outlive the call, replaced as each is built.
        self._programs: frozendict[
            tuple[str, RegimeName, RegimeName, int], _Program
        ] = frozendict()

    @property
    def skipped(
        self,
    ) -> frozendict[tuple[RegimeName, FunctionName], tuple[ReferenceName, ...]]:
        """Constraints some program left out, with the inputs that excluded them."""
        found: dict[tuple[RegimeName, FunctionName], tuple[ReferenceName, ...]] = {}
        for program in self._programs.values():
            for key, reads in program.skipped.items():
                found.setdefault(key, reads)
        return frozendict(found)

    def successors(
        self,
        *,
        phase_name: str,
        source: RegimeName,
        target: RegimeName,
        period: int,
        tuples: frozenset[Codes],
    ) -> frozenset[Codes]:
        """Return the member tuples entering `target` from `tuples` at `period`."""
        program = self._program(
            phase_name=phase_name, source=source, target=target, period=period
        )
        rows = np.asarray(sorted(tuples), dtype=np.int32).reshape(
            len(tuples), len(self._members)
        )
        target_grids = getattr(self._regimes[target], phase_name).grids
        domains = tuple(frozenset(_codes(target_grids[m])) for m in self._members)
        out: set[Codes] = set()
        chunk = max(1, _MAX_ROWS_PER_EVALUATION // len(program.other_rows))
        for start in range(0, len(rows), chunk):
            # Skipping a constraint may expose an infeasible off-grid law output.
            # Such a tuple is not a state. Do not alter or clip the actual law:
            # normal transition validation must still catch a feasible violation.
            out.update(
                successor
                for successor in program.evaluate(rows[start : start + chunk])
                if all(
                    code in domain
                    for code, domain in zip(successor, domains, strict=True)
                )
            )
        return frozenset(out)

    def _program(
        self, *, phase_name: str, source: RegimeName, target: RegimeName, period: int
    ) -> _Program:
        key = (phase_name, source, target, period)
        program = self._programs.get(key)
        if program is None:
            regime = self._regimes[source]
            phase: Phase = getattr(regime, phase_name)
            program = _build_program(
                regime_name=source,
                phase=phase,
                target=target,
                period=period,
                age=self._ages.values[period],
                fixed_params=frozendict(
                    {
                        **regime.resolved_fixed_params,
                        **getattr(phase, "resolved_fixed_params", {}),
                    }
                ),
                members=self._members,
            )
            self._programs = self._programs | {key: program}
        return program


@dataclass(frozen=True, kw_only=True)
class _Program:
    """One source-target-period evaluation over members times other discrete codes."""

    func: Callable[..., tuple[frozendict[str, jax.Array], jax.Array]]
    members: tuple[StateName, ...]
    member_reads: tuple[StateName, ...]
    other_names: tuple[ReferenceName, ...]
    other_rows: ReadOnlyHostArray
    law_members: tuple[StateName, ...]
    skipped: frozendict[tuple[RegimeName, FunctionName], tuple[ReferenceName, ...]]
    """Constraints left out because they read inputs the enumeration cannot supply."""

    def evaluate(self, rows: np.ndarray) -> frozenset[Codes]:
        """Return the successors of `rows` under every allowed code of the others."""
        n_other = len(self.other_rows)
        histories = np.repeat(rows, n_other, axis=0)
        others = np.tile(self.other_rows, (len(rows), 1))
        kwargs = {
            name: jnp.asarray(histories[:, self.members.index(name)])
            for name in self.member_reads
        } | {name: jnp.asarray(others[:, i]) for i, name in enumerate(self.other_names)}
        nexts, feasible = jax.vmap(self.func)(**kwargs) if kwargs else self.func()
        # A boolean mask by construction: `self.func` returns the feasibility flag.
        feasible = cast(
            "NDArray[np.bool_]",
            np.broadcast_to(np.asarray(feasible), (len(histories),)),
        )
        # Wide enough for any law output, so the domain filter sees the true code.
        successors = histories.astype(np.int64)
        for member in self.law_members:
            successors[:, self.members.index(member)] = np.broadcast_to(
                np.asarray(nexts[f"next_{member}"]), (len(histories),)
            )
        return frozenset(map(tuple, successors[feasible].tolist()))


def _build_program(
    *,
    regime_name: RegimeName,
    phase: Phase,
    target: RegimeName,
    period: int,
    age: ScalarInt | ScalarFloat,
    fixed_params: FlatRegimeParams,
    members: tuple[StateName, ...],
) -> _Program:
    """Compose the member laws toward `target` with the evaluable constraints."""
    functions, constraints = phase.feasibility_pools_by_period[period]
    discrete = frozenset(
        name for name, grid in phase.grids.items() if isinstance(grid, DiscreteGrid)
    )

    def offending(
        func: Callable[..., frozendict[str, jax.Array] | jax.Array],
    ) -> tuple[ReferenceName, ...]:
        return tuple(
            sorted(
                arg
                for arg in inspect.signature(func).parameters
                if arg not in discrete
                and arg not in _TIME_ARGUMENTS
                and arg not in fixed_params
            )
        )

    plan = phase.transition_plans[target]
    laws = {}
    for member in members:
        law_name = f"next_{member}"
        output = plan.outputs.get(member)
        if plan.is_lottery(law_name) or (
            output is not None and output.lottery_dependencies
        ):
            msg = (
                f"The law {law_name} of {member!r} from regime {regime_name!r} to "
                f"{target!r} is stochastic; only deterministic states can be "
                "enumerated."
            )
            raise ModelInitializationError(msg)
        laws[law_name] = phase.transitions[target][law_name]
    law_func: Callable[..., frozendict[str, jax.Array]] = concatenate_functions(
        functions=dict(functions) | laws,
        targets=[f"next_{member}" for member in members],
        return_type="dict",
        return_immutables=True,
        enforce_signature=False,
    )
    if bad := offending(law_func):
        msg = (
            f"The laws {sorted(laws)} from regime {regime_name!r} to {target!r} "
            f"read {list(bad)}, which are neither discrete variables, the period, "
            "the age nor fixed parameters, so their support cannot be enumerated."
        )
        raise ModelInitializationError(msg)
    usable = {}
    skipped: dict[tuple[RegimeName, FunctionName], tuple[ReferenceName, ...]] = {}
    for name, constraint in constraints.items():
        reads = concatenate_functions(
            functions=dict(functions) | {name: constraint},
            targets=[name],
            enforce_signature=False,
        )
        if bad := offending(reads):
            skipped[regime_name, name] = bad
        else:
            usable[name] = constraint
    feasibility = (
        concatenate_functions(
            functions=dict(functions) | usable,
            targets=[name for name in phase.constraint_order if name in usable],
            aggregator=jnp.logical_and,
            enforce_signature=False,
        )
        if usable
        else None
    )
    law_args = tuple(inspect.signature(law_func).parameters)
    feasibility_args = (
        () if feasibility is None else tuple(inspect.signature(feasibility).parameters)
    )
    leaves = set(law_args) | set(feasibility_args)
    scalars = {
        name: value
        for name, value in (
            *fixed_params.items(),
            ("period", jnp.int32(period)),
            ("age", age),
        )
        if name in leaves
    }
    member_reads = tuple(m for m in members if m in leaves)
    other_names = tuple(
        sorted(name for name in leaves if name in discrete and name not in members)
    )
    # The product of zero inputs has one empty row, not zero scenarios.
    other_codes = list(
        itertools.product(*(_codes(phase.grids[name]) for name in other_names))
    )
    other_rows = np.asarray(other_codes, dtype=np.int32).reshape(
        len(other_codes), len(other_names)
    )
    other_rows.flags.writeable = False

    def evaluate(**row: jax.Array) -> tuple[frozendict[str, jax.Array], jax.Array]:
        values = row | scalars
        nexts = law_func(**{arg: values[arg] for arg in law_args})
        if feasibility is None:
            return nexts, jnp.ones((), dtype=bool)
        allowed = feasibility(**{arg: values[arg] for arg in feasibility_args})
        return nexts, jnp.asarray(allowed)

    return _Program(
        func=evaluate,
        members=members,
        member_reads=member_reads,
        other_names=other_names,
        other_rows=other_rows,
        law_members=tuple(m for m in members if f"next_{m}" in laws),
        skipped=frozendict(skipped),
    )


def _codes(grid: Grid) -> tuple[int, ...]:
    """Return a discrete grid's codes as Python integers."""
    if not isinstance(grid, DiscreteGrid):
        msg = f"Expected a discrete grid, got {type(grid).__name__}."
        raise TypeError(msg)
    return tuple(np.asarray(grid.codes).tolist())
