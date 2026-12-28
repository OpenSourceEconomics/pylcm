---
title: Defining Models
---

# Defining Models

A `Model` ties together regimes, a finite horizon, and a regime ID class. Define its
horizon with exactly one of `ages=AgeGrid(...)` or `n_periods=...`, and several
decisions within a period with `stages=...`; see
[Periods and temporal parameters](period_time.md).

> **Choose the solver-facing regime first.** The general `Regime` used below is the
> `GridSearch` baseline. A model intended for EGM should start with
> `ConsumptionSavingsRegime`; a nested liquid/outer problem should start with
> `NestedConsumptionSavingsRegime`. See
> [Choose your starting declaration](../getting_started/next_steps.md).

## The Model Constructor

```python
from lcm import InitialNodes, Model

model = Model(
    regimes=regimes,  # dict mapping names to Regime instances
    ages=ages,  # AgeGrid defining the lifecycle timeline
    regime_id_class=RegimeId,  # @categorical dataclass mapping names to ScalarInt indices
    edges=edges,  # source → destination → source ages
    initial_nodes=InitialNodes(by_age={25: "working"}),  # admissible starts
    enable_jit=True,  # controls JAX compilation (default: True)
    fixed_params={},  # optional params baked in at init time
    description="",  # optional description string
)
```

All arguments are keyword-only. Supply `regimes`, `regime_id_class`, `edges` and
`initial_nodes`, plus exactly one horizon declaration. `edges` maps source regimes to
destinations and their source-age selectors, and declares every regime transition. A
source with one destination at each source age needs nothing more: the graph is its law.
A source with several destinations at some age is declared as
`Transition(targets={target: source_ages, ...}, law=...)`, whose law picks one. A regime
with no outgoing edges is terminal. Declare the starting coordinates with
`InitialNodes(by_age={25: "working"})`, or with its short form for a model with an age
clock, the bare mapping `{25: "working"}`. There is no default. The solved problems are
derived from these roots, see [Age-indexed regimes](dated_regime_graph.md). The
finalized regimes are stored as `model.user_regimes` (plain `Regime` instances in user
vocabulary); the processed canonical form is the engine-internal `model._regimes`.

## Model-Level Regime Slots

When several regimes share functions, states, or actions, declare the shared structure
once at the model level instead of repeating it per regime — a lifecycle model with a
couple of dozen shared functions and a handful of shared states shrinks to one
declaration site:

```python
model = Model(
    regimes={"working": working, "retired": retired, "dead": dead},
    ages=ages,
    regime_id_class=RegimeId,
    edges=edges,
    initial_nodes=initial_nodes,
    functions={"taxes": taxes, "net_income": net_income},
    constraints={"budget": budget_constraint},
    states={"wealth": LinSpacedGrid(start=1, stop=100, n_points=50)},
    state_transitions={"wealth": next_wealth},
    actions={"consumption": LinSpacedGrid(start=1, stop=50, n_points=30)},
)
```

Each model-level slot accepts exactly what the regime-level slot accepts — including
`Phased`, stochastic processes, per-target dicts, and `fixed_transition`. The entries
are merged into every regime under three rules:

- **Exactly one level.** Each name (function, constraint, state, state transition,
  action) may be defined at the model level or at the regime level, never both —
  defining it at both raises an ambiguity error at model build, exactly like supplying a
  parameter at two levels of the params dict. The same rule applies uniformly to every
  slot, including `derived_categoricals`.
- **`None` masks.** A regime opts out of a model-level entry by setting that name to
  `None` at the regime level (the *mask*) — the entry is removed for that regime.
  Masking a state also drops its broadcast law of motion, and masking a name that has no
  model-level entry behind it is an error.
- **DAG pruning.** A model-level (broadcast) state or action survives in a given regime
  only if some root computation of that regime — utility, the Koopmans aggregator, a
  constraint, a derived categorical, the regime transition, or a law of motion toward a
  reachable target that carries the state — transitively reads it. Because "a law toward
  a reachable target that carries the state" refers to *other* regimes' carried states,
  pruning one variable in regime B can make a variable in regime A newly dead, so the
  pruning iterates across all regimes until nothing more can be dropped (a cross-regime
  fixed point). The solve slice and the simulate slice of each regime are closed
  **jointly** to a single such fixed point, not one application of each in turn: a
  target that keeps a state only because its simulate slice reads it makes the
  solve-side law of motion toward that target a root as well, and whatever that law
  reads then survives in the source regime. Both operators only ever add names to a
  finite pool, so the alternation reaches the least common fixed point and the result
  does not depend on which phase is closed first. Regime-level declarations are never
  pruned. `model.pruned_variables` records the outcome per regime.

Pruning means a model-level state costs nothing in regimes that never touch it — the
grid axis simply does not appear there. To spread a state's grid axis over the devices,
declare the state in `ExecutionConfig.sharded_states` on the `Model`. Sharding is legal
only on model-level states, and it follows pruning: the regimes that read the state
carry its device axis, while the regimes that prune it publish a value without that axis
and run on a single device. Placement is resolved per regime, so a sharded state may be
absent from a non-terminal regime as readily as from a terminal one, and the planner
moves the values that cross between the two placements. Only a state every regime prunes
is an error, because then no axis is left to spread.

## Dictionaries in model functions

Use `frozendict` whenever possible. If a model function returns a dictionary, it must be
a `frozendict`, including any dictionaries inside it. You can still pass ordinary
dictionaries to `Model`, `Regime`, `solve`, and `simulate`.

## Output-only functions

Every registered function must be read by another model computation, read by the engine
in a solver role, or declared for reporting:

```python
working = Regime(
    functions={"utility": utility, "gross_income": gross_income},
    output_only_functions=("gross_income",),
    # States, actions and transitions as required by the model.
)
```

Use `output_only_functions=("gross_income",)` on `Model` instead when the same
declaration should apply to every regime that defines that function. Declare each name
at exactly one level. A name declared at both levels, a regime-level name missing from
that regime, or a model-level name missing from every regime raises at model build. A
function the model already reads needs no declaration; declaring it as output-only
raises too.

An unread registration raises `RegimeInitializationError` identifying its regime and
function. Remove dead registrations. When sharing a function dictionary across regimes,
pick the entries each regime reads instead of registering unused helpers.

Output-only functions may have runtime parameters: supply them through `params` just
like any other function's arguments. Omitting a required value raises
`Missing required parameter(s)` at solve. After simulation,
`result.to_dataframe(additional_targets=["gross_income"])` selects the report.
`additional_targets` also accepts functions the model reads, without declaring them as
output-only, and `"all"` selects all available targets.

## Regime ID Classes

The `regime_id_class` maps regime names to integer indices. Use the `@categorical`
decorator to create it:

```python
from lcm import categorical
from lcm.typing import ScalarInt


@categorical(ordered=False)
class RegimeId:
    retired: ScalarInt
    working: ScalarInt
```

Rules:

- Fields must be annotated as `ScalarInt` — the 0-d `jnp.int32` scalar pylcm produces
  for category codes. Other annotations raise `CategoricalDefinitionError` at decoration
  time.
- Fields must match the keys of `regimes` exactly. Their declaration order sets the
  regime IDs.
- Values are auto-assigned as consecutive `jnp.int32` scalars starting from 0.
- Use `RegimeId.working` (class attribute access) to reference regime IDs in transition
  functions.

## Age Grids

The `ages` argument defines the lifecycle timeline. There are two construction modes:

### Range-based

```python
from lcm import AgeGrid

ages = AgeGrid(start=25, inclusive_stop=75, step="Y")  # annual steps, ages 25 to 75
```

Step formats:

- `"Y"` — 1 year
- `"2Y"` — 2 years
- `"Q"` — quarter (0.25 years)
- `"M"` — month (1/12 year)
- `"3M"` — 3 months

The `inclusive_stop` value belongs to the grid; `(inclusive_stop - start)` must be
exactly divisible by the step size.

### Exact values

```python
ages = AgeGrid(exact_values=[25, 35, 45, 55, 65, 75])
```

Use this for irregular age spacing.

### Key properties

- `ages.values` — JAX array of ages, indexed by period
- `ages.n_periods` — number of periods
- `ages.step_size` — step size in years (or `None` for exact values)
- `ages.period_to_age(period)` — convert period index to age
- `ages.get_periods_where(predicate)` — get periods matching a condition

## Annotating States and Actions

A function argument that names a state or action of its regime is annotated with the
alias for its role and grid kind from `lcm.typing`: `ContinuousState`, `DiscreteState`,
`ContinuousAction` or `DiscreteAction`. For a `DiscreteGrid`, the discrete aliases
accept the numbers in `values`, including floating-point values. With a
`category_class`, the function receives int32 codes. Every other grid and every
stochastic process is continuous. `Model(...)` refuses an argument that reads a state or
action without its role alias and lists all such arguments at once.

```python
import jax.numpy as jnp
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    DiscreteState,
    FloatND,
)


def utility(
    *,
    consumption: ContinuousAction,  # LinSpacedGrid action
    labor_supply: DiscreteAction,  # DiscreteGrid action
    wealth: ContinuousState,  # LinSpacedGrid state
    health: DiscreteState,  # DiscreteGrid state
) -> FloatND:
    return jnp.log(consumption) - labor_supply + 0.0 * wealth * health


def refused_utility(
    *, consumption: FloatND
) -> FloatND:  # refused: not ContinuousAction
    return jnp.log(consumption)
```

The rule covers the arguments of every function of the regime in each phase: utility,
helper functions, constraints, state transitions, the regime transition, the outputs,
support and probabilities of a `JointTransition`, Pareto weights, and the predicate and
route projections of a `Gate`, which read the states of the gate's target regime. It
does not cover return annotations, parameters, or a derived value that is no state or
action of the regime (a role alias there is allowed). A name that is a state in one
phase only, such as a `Phased(solve=function, simulate=grid)` state, follows the rule in
the phase where it is a state.

One function shared by two regimes in which one name has different kinds (a continuous
process in one regime, a `DiscreteGrid` in the other) is refused: write one function per
regime. A union such as `ContinuousState | DiscreteState` is not accepted.

To annotate an existing project, run `tools/rewrite_role_annotations.py` from pylcm's
repository, from the project's root and in its environment:

```console
pixi run python <pylcm>/tools/rewrite_role_annotations.py \
    --root . --tests tests --records role-records --paths src tests docs
```

It builds the models the project's tests build, records every argument `Model(...)`
refuses and rewrites those annotations; for documentation and notebooks it reads the
`states=` and `actions=` of each `Regime(...)` and `Model(...)` call instead. Add
`--dry-run` to list the edits without writing them. By default a test stops at its first
model; `--thorough` goes on past a model that passes, and `--seconds N` stops a test
that builds no model within `N` seconds (default 5). Its limits:

- A model built only inside a subprocess, or by code no test runs, is not seen.
- Within one file, a `FloatND` or `IntND` reader and the return of a name's producers
  are changed only when the name is read under exactly one alias; arguments typed
  `float`, `int` or `Scalar*` are changed only where a built model reports them.
- A function argument that built models or declarations read under different aliases is
  listed as "needs two functions or a hand decision" and left alone; run with
  `--thorough` so every model of a test reports.
- The summary counts the records it could not rewrite and says why (no source file, not
  a `.py` file, outside `--root`); when models reported violations and nothing was
  rewritten, the tool exits with status 1.
- A deliberately unannotated helper must be passed with `--exclude`.

Run the project's formatter and linter afterwards; `ruff check --fix` removes imports
that no longer serve.

## Model Validation Rules

The `Model` constructor validates:

- At least one terminal regime must be provided; terminal-only starts need no
  non-terminal regime.
- Names that become parameter-path segments — regime, state, action, function,
  constraint, member, route and gate-reference names, and the parameter arguments of
  model functions — cannot contain `__` (reserved separator) and cannot start or end
  with `_`. `edges` is reserved: it names the root of the edge parameters, so no regime,
  function or function argument may take it. No state, action or function may be named
  `self`.
- pylcm uses some names in its own results. No state, action, function, constraint or
  shock may be named `age`, `agent_id`, `nested_policy_fallback`, `own_member`,
  `period`, `regime_name` or `value`, and in a model with stages none may be named
  `stage`. A model declared with `n_periods` has no `age` column, so there a function
  may be named `age`. No state may be named `V`, `member` or `regime_id`. If a regime
  has several members, no state, action, function, constraint or shock may be named
  `value_<member>`.
- `regime_id_class` fields must exactly match the `regimes` dict keys.
- Every argument that reads a state or action carries its role alias (see
  [Annotating States and Actions](#annotating-states-and-actions)).
- All states and actions must be used by at least one function (utility, constraints, or
  transitions). A state a regime only carries, for example with `fixed_transition`, is
  used when a regime it can transition into keeps the state, because that regime's value
  depends on it. Carrying chains: `A` carrying to `B` carrying to `C`, where only `C`
  reads the state, uses the state in all three.
- The age grid must be nonempty; every outgoing edge must have a next grid coordinate.
- Required `edges` and `initial_nodes` must name known regimes and exact admissible
  ages.

## Conditions for splitting a model into regimes

Splitting a large model into regimes with fewer states leaves its solution unchanged if
the conditions below hold; the last three concern regimes with a
[composition action](../reference/model_and_regime.md#api-current-exits). Observed
Shocks and Shared Shocks are conditions on the model itself, however it is split. pylcm
sees only the regimes you write, not a larger model behind them: it can find a function
that reads a state its regime does not have, but not a state you left out although it
matters. Unless the table says otherwise, a check runs when the `Model` is created.

| Condition       | Meaning                                                                                                                                                        | What pylcm checks                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | What pylcm does not check                                                                                                                                                                                                                                                                                                                    |
| --------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Reads           | The feasible actions, payoffs and laws of a regime depend only on states the regime has.                                                                       | No function, constraint, law of motion, regime law or function of a composition action reads a state or action that only other regimes have. `ModelInitializationError`: "Function 'utility' of regime 'a' reads 'h', a state or action of regime(s) …"                                                                                                                                                                                                                                            | A Koopmans aggregator, Pareto weight or shock law that reads a state its regime does not have, and a gate or its fallback projection that reads a state only the source has. Such a name becomes a parameter, and `solve` stops only if its value is missing. The same holds everywhere for a name that is no state or action of any regime. |
| Updates         | Each state of a regime that is entered can be computed from the states of the regime that is left, the action and the shocks.                                  | Each state of the next regime has a value: "… defines no entry law, so no next-period value exists" (`ModelInitializationError`). Projections of a composition action and of a gate's fallback set every state: "… `projection` must name every state that its `regime` has …" (`RegimeInitializationError`), "… the projection must supply exactly one coordinate function per state" (`ModelInitializationError`). Laws and projections of a composition action are also checked as under Reads. | Whether a law or projection should depend on a state that you left out.                                                                                                                                                                                                                                                                      |
| Support         | Every feasible action leads to a regime and a state that the model has, also if the action is never chosen.                                                    | Each regime that is entered has an edge out of it at that age, unless it is terminal: "… requires 'b' at age …" (`ModelInitializationError`). In `solve`, with `runtime_checks=True`: no probability on a regime without an edge at that age (`InvalidRegimeTransitionProbabilitiesError`), and no discrete next state off its grid (`InvalidStateTransitionError`). In `solve`, always: no continuous next state outside a grid with `off_grid="raise"` (`OffGridStateError`).                    | A continuous next state outside any other grid. By default its value is extrapolated without an error.                                                                                                                                                                                                                                       |
| Landing Laws    | The law of an observed shock that a destination draws reads only states that the destination has, and these follow from the states of the regime that is left. | Only the second part: the projection sets every state of the destination and reads no state or action that only other regimes have, as under Updates and Reads.                                                                                                                                                                                                                                                                                                                                    | Whether the law reads a state that the destination does not have. The name becomes a parameter of the shock group, as under Reads.                                                                                                                                                                                                           |
| Observed Shocks | If only a destination draws an observed shock, its law does not depend on a state that the observed shocks or the transfer change.                             | The transfer does not change a state that the law reads: "Regime … observes group … One draw serves both landings" (`RegimeInitializationError`). No projection reads a shock that its regime does not draw: "… which belongs to a shock that the regime does not draw" (`UnsupportedOperationError`).                                                                                                                                                                                             | A projection that sets a state the law reads from a shock its own regime draws. pylcm accepts the model and evaluates the law at the state of arrival.                                                                                                                                                                                       |
| Shared Shocks   | If the destinations of two members draw the same observed shock, its law is the same for both.                                                                 | The two laws use the same functions, parameters and projections: "Regime … observes group … One draw serves both landings" (`RegimeInitializationError`). Equal laws written as different functions are refused too.                                                                                                                                                                                                                                                                               | No gap is known. The condition concerns observed shocks only.                                                                                                                                                                                                                                                                                |

## Inspecting a Model

After construction, the model exposes several useful attributes:

```python
model.graph.edges.solve  # declared perceived source-age support
model.graph.solution  # effective perceived graph, indexed by step
model.graph.nodes  # valued age–regime pairs
model.graph.visited_nodes  # realized reachable age–regime pairs
model.user_regimes  # immutable mapping of finalized `Regime` objects
model.pruned_variables  # per regime, the broadcast names pruned by DAG reachability
model.n_periods  # number of periods
model.n_steps  # number of steps: periods times stages
model.regime_names_to_ids  # name -> integer mapping
model.get_params_template()  # mutable copy of the parameter template
```

Use `model.get_params_template()` to get a mutable copy of the parameter template — see
[Parameters](parameters.md).

## Complete Example

```python
import jax.numpy as jnp
from lcm import (
    AgeGrid,
    AgeRange,
    DiscreteGrid,
    InitialNodes,
    LinSpacedGrid,
    Model,
    Regime,
    Transition,
    categorical,
)
from lcm.typing import (
    ContinuousAction,
    ContinuousState,
    DiscreteAction,
    ScalarInt,
)


@categorical(ordered=False)
class RegimeId:
    retired: ScalarInt
    working: ScalarInt


@categorical(ordered=True)
class LaborSupply:
    do_not_work: ScalarInt
    work: ScalarInt


def next_wealth(
    *, wealth: ContinuousState, consumption: ContinuousAction, interest_rate
):
    return (wealth - consumption) * (1 + interest_rate)


def next_regime(*, labor_supply: DiscreteAction, age):
    return jnp.where(
        (age < 74) & (labor_supply == LaborSupply.work),
        RegimeId.working,
        RegimeId.retired,
    )


def utility(
    *, consumption: ContinuousAction, labor_supply: DiscreteAction, disutility_of_work
):
    return jnp.log(consumption) - disutility_of_work * labor_supply


def terminal_utility(wealth: ContinuousState):
    return jnp.log(wealth)


working = Regime(
    states={
        "wealth": LinSpacedGrid(start=1, stop=100, n_points=50),
    },
    state_transitions={
        "wealth": next_wealth,
    },
    actions={
        "consumption": LinSpacedGrid(start=1, stop=50, n_points=30),
        "labor_supply": DiscreteGrid(category_class=LaborSupply),
    },
    functions={"utility": utility},
)

retired = Regime(
    states={
        "wealth": LinSpacedGrid(start=1, stop=100, n_points=50),
    },
    functions={"utility": terminal_utility},
)

model = Model(
    regimes={"working": working, "retired": retired},
    ages=AgeGrid(start=25, inclusive_stop=75, step="Y"),
    regime_id_class=RegimeId,
    edges={
        "working": Transition(
            targets={
                "working": AgeRange(start=25, exclusive_stop=74),
                "retired": AgeRange(start=25, exclusive_stop=75),
            },
            law=next_regime,
        )
    },
    initial_nodes=InitialNodes(by_age={25: "working"}),
)
```

`working` can stay or retire at every age before 74, so its edges carry `next_regime` as
their law; at 74 retirement is the only edge, and `next_regime` returns it there.
`retired` has no outgoing edges and is terminal.

## Correlated state transitions

Use `JointTransition` when several next states must share one stochastic draw. It owns a
joint support, one probability function, and one output projection per affected state.
Do not also declare separate transition laws for those outputs.

See [Transitions](transitions.ipynb) for the workflow and
[Transitions and phase specialization](../reference/transitions.md#api-joint-transitions)
for the exact support and output contract.

## See Also

- [Writing Economics](write_economics.ipynb) — function DAGs and regime design
- [Regimes](regimes.ipynb) — detailed guide to defining regimes
- [Parameters](parameters.md) — constructing the params dict
- [Solving and Simulating](solving_and_simulating.md) — running the model
