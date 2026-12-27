---
title: Periods and temporal parameters
---

# Periods and temporal parameters

Use `Model(n_periods=...)` when periods are the natural model clock. Keep
`Model(ages=AgeGrid(...))` when actual ages define that clock. Supply exactly one. A
model with [several decisions in one period](#several-decisions-in-one-period) declares
their order with `stages`.

## Model time

```python
from lcm import InitialNodes, Model, PeriodRange, Periods

model = Model(
    n_periods=3,
    regimes=regimes,
    regime_id_class=RegimeId,
    initial_nodes=InitialNodes(by_period={0: "working"}),
    edges={
        "working": {
            "working": PeriodRange(exclusive_stop=1),
            "terminal": Periods(values=(1,)),
        },
    },
)
```

This horizon contains slots 0, 1 and 2. An edge selects its **source period** and lands
in the next slot: the edge from period 1 reaches the terminal regime in period 2.
`n_periods` counts terminal slots too. It must be a positive integer; booleans are
invalid.

`model.ages` is `None` in period mode. Functions may request `period`. An unresolved
`age` argument is an error. Declare a separately named `biological_age` or
`economic_quarter` function when the economics needs it. A period does not determine
discounting, survival, interest accrual or how flows are aggregated.

Admissible starts use `InitialNodes(by_period={0: "working"})`; age models use
`InitialNodes(by_age={25: "working"})`. Exactly one nonempty mapping is required, and a
declaration for the other clock is rejected. Both forms copy their containers and
normalize regime collections. `model.initial_nodes` can be passed directly into another
model; `model.graph.initial_nodes` exposes expanded pairs labelled by
`graph.coordinate_kind`. See
[InitialNodes](../reference/model_and_regime.md#api-initial-nodes) for selector and
grid-membership rules.

Period graph declarations require `PeriodRange` or `Periods`; a bare integer or tuple
cannot silently change from an age into a period. `ByPeriod(cases={0: ..., 1: ...})`
declares its coordinate kind explicitly, so integer case keys are sufficient. As with
`ByAge`, it selects regime-transition laws on `Transition(law=...)`.
`PeriodSpecializedFunction` and `PeriodSpecializedGrid` take integer periods in their
`build` and `signature` callbacks and retain the age markers' determinism, deduplication
and shape contracts. Age declarations belong to age models; period declarations belong
to period models.

Simulation mappings carry `period` arrays and `regime_id` codes; DataFrames carry
`period` and `regime_name`. Starts must be integer periods within the horizon and among
the declared initial nodes. Wrong coordinate names, both names together, booleans,
fractional values and out-of-range starts fail even with `log_level="off"`. Validation
and feasibility methods use the same rules. Results always identify periods; only age
models publish an `age` column, including after a result is saved and loaded.

### Whole numbers: `age` and `period` in formulas

`period` is always a 32-bit integer, and so is `age` if all ages of the model are whole
numbers. A grid with a fractional age, for example a half-yearly grid, passes floats.
Two things follow for integers, also when 64-bit floats are switched on:

- **High powers overflow without an error.** The largest 32-bit integer is
  2,147,483,647. `age**4` stays below it up to age 215, but `age**5` exceeds it from age
  74 and `age**6` from age 36. The result is then a wrong number: at age 80,
  `1e-8 * age**5` gives -10.18 instead of 32.77.
- **Some operations use single precision.** Dividing an integer by a whole number, as in
  `age**3 / 10_000`, and functions such as `jnp.log(age)` give 32-bit floats with a
  relative error of about 1e-8 to 1e-7. The error of the final result is larger if large
  terms of opposite sign cancel, as in many estimated age profiles.

To avoid both, turn the integer into a float first:

```python
def log_wage_profile(age: Age) -> FloatND:
    age_float = 1.0 * age
    return 0.1 * age_float - 0.2 * age_float**2 / 100 + 1e-8 * age_float**5
```

Use `age` and `period` without this step where you need an integer, for example to index
an array with `period`. Discrete grids with integer values behave
[in the same way](grids.md).

## Temporal parameters

```python
import jax.numpy as jnp
from lcm import TimeVarying, time_varying_params
from lcm.typing import FloatND


@time_varying_params("wage")
def earnings(*, hours: FloatND, wage: FloatND) -> FloatND:
    return hours * wage


params = {
    "working": {
        "earnings": {
            "wage": TimeVarying(
                values=jnp.array([22.0, 20.0, 999.0]),
                periods=(1, 0, 8),
            ),
        },
    },
}
```

The function receives wage 20 in period 0 and wage 22 in period 1. It receives the
selected scalar or remaining tensor, with the time axis removed. It may also request
`period` for other logic. A scalar parameter is constant over time. If you call the
decorated function yourself, for example in a test, pass `period` as well; you can leave
it out if all its temporal parameters are scalars. In a model, let another function take
`earnings` as an argument instead of calling it. A `TimeVarying` input requires a
declared temporal slot; an unlabelled array cannot fill one. Names in the decorator must
be parameter arguments, never states or other DAG nodes.

Use `ages=(...)` for an age model. A Series with a named `age` or `period` index is an
equivalent labelled input. MultiIndex data retain named categorical dimensions; names
and category labels are checked and reordered to the consumer's indexing order.

Alignment follows this order:

1. Check coordinate kind, names, types and axis lengths, including surplus rows.
1. **Silently discard coordinates outside the model grid**, for ages and periods alike.
1. Reject duplicate selected keys. Repeated time labels for different categorical
   combinations are ordinary data. Duplicates only outside the grid are discarded.
1. Require every selected combination the consumer can structurally read.
1. Reorder by labels into period-addressed numeric values.

Missing required rows are errors, never NaN filling, interpolation or clipping. An
inactive or unused terminal slot needs no invented observation. Negative integer labels
in a wider period table are surplus rows; negative simulation starts are invalid.
Changing an ignored value has no effect on canonical consumed parameters.

A transition law consumes its **source period**. A function evaluated at a target node
consumes that node's period. If a table describes destinations, its author must realign
it to the source labels before supplying it to a transition law.

Fixed and runtime temporal inputs have the same alignment checks. A fixed slot is bound
at model construction and removed from the runtime template; rebuild the model to change
it. Supplying that slot at solve time is rejected by the ordinary parameter grammar.

`get_params_template()` marks temporal slots with `TimeVarying`. A parameter shared by
two phase variants or schedule cases must have the same managed-time declaration in both
consumers. Supply a separate parameter name when they need different axis meanings.

## Manual indexing

Labelled Series also work with the existing manual `table[period]` route. **Do not use
`table[age]` on these inputs: labelled arrays are normalized to period order, so an age
is not an array position.** Known direct uses are rejected.

In an age model, a known time-indexed raw array emits `UnlabelledTimeParameterWarning`,
independently of logging settings, including an explicit `table[age - start_age]`
mapping. The raw array's indexing convention remains the author's responsibility. In a
period model, that input is rejected. Use managed temporal selection or supply a
labelled Series.

Source inspection cannot prove the meaning of arbitrary helpers, closures or indexing
arithmetic. Managed selection removes the time axis before the consumer sees the value;
it is the route that prevents a consumer from confusing an age with a period position.

(several-decisions-in-one-period)=

## Several decisions in one period

A period is an economic unit of time. A stage is a decision opportunity within that
period. Use stages when the order of decisions matters, for example when a couple
decides whether to stay together before anyone chooses consumption.

| When                         | Who acts and what they decide                                                                                                                                                               |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Period `t`, separation stage | The couple compares staying with each partner's outside option.                                                                                                                             |
| Period `t`, spending stage   | A couple that stayed chooses joint spending. A member who left chooses spending as a single person, starting with their share of assets. People who began the period single can start here. |
| Period `t + 1`               | The new period starts. Apply the model's intertemporal discounting to the continuation.                                                                                                     |

In this example the separation regime uses a [composition action](collective_regimes.md)
with a destination for each partner. It compares staying with the value of spending as a
single in the **same period**. That comparison averages over any shocks first drawn in
the spending stage. Both paths reach spending without discounting.

Shocks can also be known before the couple compares. In many models of divorce, the
couple first learns its match quality (a "love shock") or its wages and then decides
whether to stay together. Declare such a shock in the regime with the composition
action, or carry it into that regime as a state. If the spending stage needs its value
too, carry it there as a state.

The syntax below uses work and spending as two ordered stages. Each regime appears in
one stage. If the same household makes a decision in both stages, declare one regime for
each decision.

```python
model = Model(
    n_periods=3,
    stages=(("work", ("working",)), ("spend", ("spending", "final"))),
    regimes=regimes,
    regime_id_class=RegimeId,
    initial_nodes=InitialNodes(by_period={0: "working"}),
    edges={
        "working": {
            "spending": PeriodRange(exclusive_stop=2),
            "final": Periods(values=(2,)),
        },
        "spending": {"working": PeriodRange(exclusive_stop=2)},
    },
)
```

### When a transition arrives

Every period has the same ordered stages. An ordinary edge goes to the next occurrence
of its target regime. In the example, `working` reaches `spending` in the same period,
and `spending` reaches `working` in the next period. A target in the same stage as its
source also means next period. Edge selectors such as `Periods(values=(2,))` name the
**source period**. Initial conditions name the starting regime, which determines the
agent's first stage.

- **Within the same period**, the source adds the certainty equivalent of the
  continuation to its current utility, without discounting. The source uses `GridSearch`
  or `FactoredGridSearch` and declares no Koopmans aggregator. If that source also
  crosses periods at other dates, the model's aggregator must be `LinearAggregator`.
- **Into the next period**, the source applies intertemporal discounting once, even if
  the edge skips stages.
- **For a composition action**, the value is the destination's value at its next
  occurrence in the period, in the current stage or a later one, at the projected state,
  with the composition action's `utility_adjustment` added once, at the departure. An
  agent changes its composition at most once per step, and this limit holds within the
  step of departure only. A destination in the current stage is therefore read without
  its own composition action. A destination in a later stage is read with it: the
  composition action carries no commitment across the stages in between, and when that
  stage arrives the agent decides as any member of the destination, which can include a
  new change of composition. To make the entry bind at the arrival, add a state that
  records it. A later-stage destination must have a way forward at the projected state
  for each shock node with positive weight: a feasible action, or its own composition
  action where its value is finite.

A composition action into a later occurrence has three limits. The first two are lifted
by an explicit pass-through regime, declared as described
[below](#explicit-pass-through):

1. The destination's next occurrence must lie in the same period; a destination in an
   earlier stage is refused. To enter it in the next period, let the composition action
   name a pass-through in the stage of the departure whose edge crosses into the next
   period to that destination; the period is then discounted once, at that edge. The
   pass-through may omit `utility`: a regime that a composition action enters counts as
   linked to the regime that takes it.
1. A later-stage destination must be solved by `GridSearch`. For a destination solved by
   an endogenous-grid method, let the composition action name a pass-through in the
   stage of the departure or a stage in between whose edge leads to that destination.
1. The composition action cannot observe a shock that is drawn in a later stage, by the
   destination or by a regime a pass-through leads to; a pass-through does not help.
   Draw the shock in the regime that takes the composition action, or in an earlier
   stage, and carry it into the destination as a state. A shock the regime that takes
   the composition action does not draw is observed only if a destination in the stage
   of the departure, the counterparty under `Consent` included, both draws and reads it.
   A read counts anywhere in the destination's `Regime`, also behind `Phased`, but not
   in its regime transition law alone.

A regime in a model with stages may omit `utility` if, at every age, a regime linked to
it within the period declares one; it then has no utility flow. Either every path from
it within the period meets a regime with utility, or every path into it does. At an age
at which its edges cross into the next period, only the second can hold. A path into it
also follows a composition action that enters it from a regime of its own or an earlier
stage, at every age: whether the composition action is available is known only when the
model is solved. A path that returns to a regime already on it is not followed. pylcm
cannot see at which ages a composition action is open, so it counts the link at every
age. A model whose composition action into a regime without utility is never open at an
age where agents start the period in that regime is accepted; those agents meet no
utility that period. A terminal regime always declares its utility. Under
`LinearAggregator` such a regime adds nothing to the value and discounts as any other.
If a regime that crosses into the next period uses another Koopmans aggregator, its own
or the model's, the period has one utility flow: declare it in that regime, carry
earlier choices there as states, and declare no utility in the regimes whose edges lead
to it within the period. Such a regime takes the certainty equivalent of the later
stage's value. A regime without utility crosses into the next period only under
`LinearAggregator`. To declare an additive aggregator of your own, derive it from
`LinearAggregator`; a subclass with its own `__call__` is solved with `GridSearch`.

A regime that acts once per period, such as a single who only chooses spending, is
declared only in that stage. It has a simulated row only when it acts. At each source
date, all ordinary targets must land in the same period as one another. A gated edge or
an edge into a regime with a continuous stochastic process cannot skip a stage.

(explicit-pass-through)=

If you need an explicit intermediate regime, a pass-through, give it the same states, no
action, no utility and no shock, and point its edge to the intended destination. If that
edge crosses into the next period, the regime's Koopmans aggregator is
`LinearAggregator`.

For two players who move in turn, declare a regime for each move. Include both players
in each regime, and assign all the Pareto weight to the player making that move. The
other player still gets their own value at the chosen action.

An edge cannot land beyond the model's horizon. In the last period, an ordinary
transition is possible only to a later stage. The regime finder does not analyze models
with stages. A condition that reads `period` is treated as a callable condition for
solver purposes.

### Periods and steps in results

Functions, laws of motion and time-varying parameters still read the economic `period`
or `age`. In the simulated DataFrame, use `period` and `stage` together to distinguish
decisions within a period.

A **step** is the zero-based position of a period and stage in chronological order. In
the work and spending example, period 0 has steps 0 and 1, and period 1 has steps 2 and
3\. Use `model.step_of(period=..., regime_name=...)` to find the step for a regime. Use
`model.period_of_step(step=...)` and `model.stage_of_step(step=...)` for the inverse
lookups.

- `model.n_periods` counts economic periods. `model.n_steps` counts all period-stage
  pairs. In a model without stages the two counts coincide.
- `solution.value(step=..., regime=...)`, raw simulation results and
  [supplied shock paths](solving_and_simulating.md#given-shock-paths) use steps.
- Model methods such as `lookup_policy(period=...)` and `state_grid(period=...)` take
  economic periods and find the regime's step for you.

## Economic profiles

For a labelled economic profile, use an explicit mapping:

```python
profile = TimeVarying.from_profile(
    values=jnp.array([20.0, 10.0, 999.0]),
    labels=("2031Q2", "2031Q1", "outside"),
    period_to_label={0: "2031Q1", 1: "2031Q1", 2: "2031Q2", 3: "2031Q2"},
)
```

This returns period-labelled values `[10, 10, 20, 20]`: the two periods of each quarter
deliberately share a source value. A missing mapped source label or a duplicate selected
source label is an error; unused source rows are ignored. The numeric gather preserves
derivatives with respect to the profile's values. The helper assigns neither elapsed
duration nor biological age to the resulting periods.

`period_to_label` returns a period-labelled table, which an age model rejects. In an age
model, map each model age to its source label with `age_to_label` instead. The result is
labelled by age, and the age keys must be finite numbers. Give exactly one of the two
mappings.

A parameter the model reads at the next age, with the last age reading its own row:

```python
ages = tuple(range(25, 86))
next_income = TimeVarying.from_profile(
    values=income_profile.to_numpy(),
    labels=tuple(income_profile.index),
    age_to_label={age: min(age + 1, ages[-1]) for age in ages},
)
```

A profile lagged by one year maps each age to the previous year's row,
`age_to_label={age: age - 1 for age in ages}`, provided the profile has a row for the
year before the first age.

Both mappings follow the same rules. Several ages may select the same source label, as
the last two ages do above. A source label that appears more than once in `labels` is an
error when it is selected and ignored otherwise.
