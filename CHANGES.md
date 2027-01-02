# Changes

This is a record of all past PyLCM releases and what went into them in reverse
chronological order. We follow [semantic versioning](https://semver.org/).

## Unreleased

### `FactoredGridSearch` solves couples whose Pareto weight is a state

- A regime with several members can use `FactoredGridSearch` with Pareto weights that
  are functions of states, parameters, `age` and `period`. Before, they had to be
  constants.
- `PCOnWeight(state=...)`, which moves the Pareto weight before the members separate, can
  use `FactoredGridSearch`, also in a couple formed by `Consent`. Before, it was refused.

### Fix: `FactoredGridSearch` no longer separates a couple with an undefined objective

- Under `PCOnWeight`, where a couple's objective was NaN at a feasible choice,
  `FactoredGridSearch` took the members to refuse to stay and separated them. The solve
  now stops with `InvalidValueFunctionError`.
- The same holds under `PCOnWeight` and `PCOnActions` where the value of a member's
  outside option or its `utility_adjustment` is NaN. Where only a formation by `Consent`
  reached such a state, the single stayed single without an error.

### `FactoredGridSearch` solves `ConditionalAction`

- A regime with a `ConditionalAction` can use `FactoredGridSearch`. Before, it was
  refused.

### `FactoredGridSearch` solves composition actions that see a destination's shocks

- A composition action may observe a shock that only its destinations draw, and a regime
  and its destinations may draw the same shock group. Before, `FactoredGridSearch`
  refused both.

### Fix: a formed couple sees the same draw as the single who forms it

- `GridSearch` returned a wrong value where a couple formed by `Consent` observes a
  shock that only its destination draws, and the single who forms the couple sees that
  shock too. The couple got a second, independent draw. It now sees the single's.
- Such a model is refused when it is built if the shock's law can differ between the
  regimes that draw it, for example because it reads a state that a divorce changes.

### Fix: a composition action may read an age-specialized function

- A model whose composition action reads an `AgeSpecializedFunction` through `functions`
  could not be built, or `GridSearch` stopped with a `KeyError`. It is now solved, with
  the function of each age.

### `FactoredGridSearch` takes your own Koopmans aggregator

- A regime's `koopmans_aggregator` can now be any function, and it can be `Phased` or
  `Decoupled`. Before, `FactoredGridSearch` refused all but `LinearAggregator` and
  `CESAggregator`.
- An aggregator of the form `utility + weight * CE` is as fast as the default one, and it
  also works with taste shocks, current-period shocks and several members who share it.
  Other functions work without these three.
- A different aggregator for each member is still refused, and so is `Decoupled` in a
  regime with several members.

### `DCEGM` and `NEGM` compare candidates in the working precision by default

- The new `SegmentEnvelope` is the default envelope of `DCEGM` and `NEGM`. It builds the
  same envelope as `ExactEnvelope`, the default so far, but compares candidates in the
  working precision and not exactly. Its values agree up to rounding. At a tie, exact or
  up to rounding, the policy can be the other candidate's, and values between grid
  points and of earlier periods can then change within the interpolation error of the
  grids.
- Repeated solves are faster on the CPU, and the default no longer needs the compiled
  kernel.
- `envelope=ExactEnvelope()` gives the previous behaviour. Solutions saved with the old
  default load only in a model that sets it.

### `NEGM` with a borrowing limit given as a function

- **Some values were wrong.** This concerns a period before such a regime that is solved
  with an endogenous-grid method. Where next period's wealth is exactly a point of the
  liquid grid, that period could use the marginal value of wealth from the wrong side of
  the point, or zero.

### Choices at the borrowing limit are no longer dropped by rounding

- **Some values were slightly wrong.** Where the borrowing limit binds, `NEGM` could read
  savings one rounding step below the limit. It then dropped the best durable choice at
  single wealth points and used the second best. In a housing model, values were off by up
  to about 3e-4. With 1,000 or more savings points, the solve could also stop with
  `query_coverage_missing`.

### `FactoredGridSearch` solves four kinds of models it stopped on

`GridSearch` already solved these models. No values change.

- The support of a `JointTransition` may read `age` or `period`.
- A utility may add a term in a continuous shock and a term in a `Discrete` one.
- The laws of several shock groups may read parameters of the same name through
  functions of the regime. The solve used to stop with "belongs to multiple regimes".
- A regime transition law with type checks at run time now gets `age` with the type of
  the model's ages. With ages that are not whole years, it used to get an integer.

### `NBEGM` compares candidates by their value only

- With the default `envelope_arithmetic="ordinary"`, `NBEGM` now takes the candidate with
  the largest value, and the first one if values are exactly equal. Values can differ by
  rounding. At an exact tie the policy can be the other candidate's, and values of
  earlier periods can then change within the interpolation error of the grids.
- On the CPU, the choice can be wrong if two candidates differ by less than the smallest
  normal number (about 1e-38 in 32 bit). `envelope_arithmetic="certified"` still
  chooses exactly.

### `PCOnWeight(state=...)` needs much less memory with many weights

- `solve` computed the couple's problem at every node of the Pareto weight again for
  every starting weight. It now computes each node once and keeps the values, so memory
  and time grow in proportion to the number of nodes, not with its square. With 81
  nodes, 100 wealth levels and 1000 actions, the largest program needs 93 MiB instead of
  6.1 GiB, and a repeated solve is about four times as fast. Saved solutions still load.
- Values and choices do not change. In a couple whose utility reads a shock of its own
  period, a value can differ by rounding. If two actions are then exactly equally good
  for the couple, `solve` can take the other one.
- `simulate` stopped with an error if the utility of a couple with
  `PCOnWeight(state=...)` read a shock of its own period. It now works.

### Transfer defaults read values, and simulations with stages use the right period

- **Some values were wrong.** The `default` of a `Transfer` received the position (0, 1,
  ...) of a state declared as `DiscreteGrid(values=...)`. It now receives the value, like
  every other function, and may read the position as `<state>_code`. Results change for a
  default that reads such a state, unless its values are 0, 1, 2 and so on. If your
  default was written for positions, read `<state>_code` instead.
- **Some simulations were wrong.** This concerns models with `stages` in which a regime
  sits out a stage and has a state on a `PeriodSpecializedGrid` or `AgeSpecializedGrid`.
  With `off_grid="clip_state"`, `simulate` cut the state at the ends of the grid of the
  wrong period. With `off_grid="raise"`, valid models could be refused. Both now use the
  grid of the period in which the regime decides next. Solved values do not change.
- `simulate` stopped with a `KeyError` if a regime with a composition action moved on to
  the next period and skipped a stage. It now runs.
- `simulate` refused a path in `shock_paths` for a shock of `shocks=` if the agents start
  in a regime of a later stage. It now accepts the path.

### `DCEGM` with a borrowing limit given as a function

- **Some values were wrong.** This concerns `DCEGM` and `NEGM` regimes whose borrowing
  limit is a function in `post_decision_lower_bound` and in which a transition
  probability or a law of motion reads current liquid wealth. Between some points of the
  liquid grid, the decision before read only the value of saving the minimum. Values were
  too low, without a warning. They now agree with those of a limit given as a number up
  to the interpolation error of the liquid grid. Solve such models again.

### `NBEGM` with a borrowing limit given as a function or a constraint with helpers

- **Some values were wrong.** This concerns `NBEGM` regimes whose only state is liquid
  wealth, whose budget declares a jump, and whose borrowing limit is a function in
  `post_decision_lower_bound`. Values of the decisions before the last one were too low
  near jumps, without a warning. `NBEGM` now keeps the value on both sides of each jump
  in this case as well. Solve such models again.
- **Values were slightly wrong if a kink lies close to a jump.** If the budget declares a
  jump and a kink within about one grid cell of liquid wealth above it, saving exactly up
  to the jump got the value of the next grid point. Values were too high. Models without a
  kink next to a jump keep their values.
- **Values were wrong if two regimes in a row declare the same jump.** This concerns an
  `NBEGM` regime whose only state is liquid wealth, followed by an `NBEGM` regime with a
  further state or a shock. Just above the jump, up to the next grid point, the first
  regime read values that were partly from below the jump. Savings that lead exactly to
  the jump now get the value that the next regime has there, also if the first regime
  counts this point to the lower side of its own budget. Savings that end just below the
  jump keep their value if the grid point before is infeasible. Solve such models again.
- **Values were much too high if the next regime has a jump that this regime does not
  declare.** This concerns two `NBEGM` regimes in a row. If this jump lay within one grid
  cell of liquid wealth next to a point that the first regime declares, `solve` read a
  line through both sides of the jump. Without a warning, values were too high by any
  amount. Solve such models again. Still declare each jump of the next regime in the
  budget of the regime before.
- With a discrete action and no state besides liquid wealth, `solve` stopped with an
  error about the shape of `next_liquid_grid` if the borrowing limit was a function and
  two such decisions followed each other. It now solves the model.
- With a shock in the law of liquid wealth, `solve` also stopped with an internal error if
  the budget declared a jump and the borrowing limit was a function. It now solves the
  model.
- A constraint in an `NBEGM` regime may read other functions of the regime.
  `solve` stopped with a `KeyError` before.

### Models with endogenous-grid solvers hold less device memory

- A model with an `EGM`, `DCEGM`, `NBEGM`, `NEGM` or `NNBEGM` regime kept one array of
  zeros of the size of the regime's continuation on the device as long as the model
  existed. It now keeps only the shape and the type. Values, choices and simulations do
  not change, and saved solutions still load.
- With `device_memory_bytes` set, `solve` made copies of the zero arrays that describe
  policies and continuations, and the memory plan did not count them. There are no such
  arrays any more. A custom solver that declares a template with arrays works as before.

### `FUESEnvelope` needs less memory

- The step that merges candidates at the same grid point needed memory that grew with the
  square of the number of candidates. It now grows in proportion to this number. The
  results do not change.

### `NBEGM` sees a budget interval between two liquid grid points

- **Some values were wrong.** This concerns `NBEGM` regimes whose only state is liquid
  wealth. If the budget is higher between two jumps than on either side, and no liquid
  grid point lies between the thresholds, the decision before could not see this
  interval. Its values were much too low, without a warning. `NBEGM` now also keeps the
  value on both sides of each jump. Other values of models with a declared jump can
  change slightly. Models without one keep their values.
- The documentation of [`NBEGM`](docs/reference/solvers.md) says what to do if the value
  of the next regime jumps upward: declare the jump in the budget of the regime that
  decides.

### Endogenous-grid solvers work in regimes that skip a stage

- **Some values were wrong.** This concerns models with `stages` in which a regime
  decides in an early stage of each period and its next decision is in a `DCEGM` or
  `NEGM` regime whose function for resources reads `age` or `period`. If the regime
  itself uses `EGM`, `DCEGM`, `NBEGM` or `NEGM`, these resources were computed at the
  current age, not at the age of the next decision. `solve` gave wrong values without an
  error. Solve such models again.
- With a `lower` function in `post_decision_lower_bound`, `solve` or `Model(...)`
  stopped with an error if a regime skipped a stage. It now gives the values and choices
  of the model without the skipped stage.
- A simulation of an `NNBEGM` regime with a `FiniteOuterGrid` and an age-specialized
  function or grid stopped with a `KeyError` in a model with `stages`, or compared the
  states with the grid of another period.
- Models without `stages` do not change.

### Correct choices for shocks between the nodes

- Utility in a `DCEGM` or `NBEGM` regime may read a process with
  `simulated_draws="nodes"`. If an agent started with a shock between two nodes,
  `simulate` mixed the solutions of these nodes. The value was wrong, and the discrete
  choice could be wrong. The agent now takes the best action on the action grid at the
  actual shock. The same holds for values in `shock_paths` and for `lookup_policy`.
- **Some constraints that read a shock are refused (breaking).** `Model(...)` stops with
  an error if a constraint in a `DCEGM` or `NBEGM` regime reads a process with
  continuous draws, or a draw of a `ShockGroup`, other than through resources. Before,
  `simulate` mixed the solutions of two nodes, although an action can be allowed at one
  node and forbidden at the next. The discrete choice could be wrong. Declare the process
  with `simulated_draws="nodes"`, or solve the regime with `GridSearch`. The `lower`
  function of `post_decision_lower_bound` may still read a process, and so may every
  constraint with `DCEGM(replay="grid")`, which simulates on the action grid.
- With `simulated_draws="nodes"`, a shock between two nodes that enters a constraint is
  treated like one that enters utility: the agent takes the best action on the action
  grid.
- The solver reference now says that a process in the discount factor or in the law of
  next wealth is read with an approximation between the nodes, and when it is poor.
- Shocks on a node, and processes that enter only resources, give the same results as
  before.

### Clearer error messages

- Several errors about shocks, composition actions, gates and the edges between regimes
  now say in plain words what is wrong, in which regime, and what to change. Their
  types and the conditions under which they are raised are the same.

### Functions and shocks cannot replace pylcm's own columns

- **Some names of functions and constraints are refused (breaking).** A function or a
  constraint cannot have the name `age`, `agent_id`, `nested_policy_fallback`,
  `own_member`, `period`, `regime_name` or `value`, and in a model with stages not
  `stage`. Before, `to_dataframe(additional_targets=["value"])` replaced the value
  function by the numbers of the function `value`, without an error. A model declared
  with `n_periods` has no `age` column and may still have a function `age`.
- The same names are refused for the shocks of a `ShockGroup`, because each shock has a
  column of its own name. If a regime has several members, `value_<member>` is refused for
  shocks, too, as it already is for states, actions and functions.
- `nested_policy_fallback` is now refused for states and actions, too.

### `RouwenhorstAR1Process` works with many points

- The transition matrix is computed without binomial coefficients. Before, it failed
  from 35 points in 32 bit and from 68 points in 64 bit. At smaller sizes only the last
  digits of the probabilities can change.

### Repeated solves no longer retry blocks that did not fit

- Under a memory budget, a model remembers the block widths of its last solves. It now
  does so also when the compilation of a wider block ran out of device memory. Before,
  every later `solve` compiled all such blocks again, only to fail again. Results do not
  change.

### Repeated policy lookups no longer retry blocks that did not fit

- The same holds for `lookup_policy`: a block whose compilation ran out of device memory
  is not compiled again in later lookups by the same model. If no block fits, a later
  lookup tries all of them again. Results do not change.

### Continuous actions between the points of their grid

- `GridSearch(action_refinement_steps=n)` improves the continuous actions between the
  chosen grid point and its neighbours, after the search over the grid. The search is
  the same in `solve`, `simulate` and `lookup_policy`. Constraints hold at the refined
  action, and the value is never below the value on the grid. The default is 0, which
  changes nothing.
- The search finds the best action if the action value has one peak between two
  neighbouring grid points. It is refused in regimes with taste shocks, a `Decoupled`
  aggregator or composition actions.
- `Phased(solve=grid, simulate=other_grid)` is now accepted for a continuous action. The
  simulation and `lookup_policy` then choose from their own grid, usually a finer one.
  Both grids must cover the same range. This works with `GridSearch` and
  `FactoredGridSearch`, but not in regimes with composition actions.

### A certainty equivalent no longer treats the next regime's shock as riskless

- `Model(...)` refuses a regime with a nonlinear certainty equivalent that leads into a
  regime reading a shock group from `shocks=` in its own period, for example in utility.
  Before, the value of that regime was averaged over the shock first, so `solve` returned
  a wrong value without an error. Declare the shock as an IID process state instead, for
  example `NormalIIDProcess`. Shock groups that a regime with an endogenous-grid solver
  reads, and shocks read only as `next_<shock>`, are not affected.

### Expectations are computed faster; the exact method is an option

- **Results change slightly.** The expectation over next period's states and regimes is
  now a plain weighted sum in regimes solved by `GridSearch` and in every simulation
  that chooses on the action grid. The last digits of values can change, and so can a
  choice between two actions that are equally good up to rounding. This takes less time
  and memory.
- `ExecutionConfig(arithmetic="exact")` selects the previous method, which works for
  values close to the largest number of the dtype. `solve` and `simulate` use the same
  setting.
- If the plain sum of finite values overflows, `solve` and `simulate` stop with
  `InvalidValueFunctionError`, which names this option.
- As before, a state with value `-inf` that can occur makes the expectation `-inf`,
  however small its probability, and a state with probability zero is ignored.
- The exact method is more accurate than before if large gains and losses cancel. This
  also holds for a certainty equivalent in `FactoredGridSearch`.
- A certainty equivalent that you wrote yourself is now called through `aggregate` by
  default, and through `aggregate_scaled` with `arithmetic="exact"` and in
  `FactoredGridSearch`.

### Simulations with a memory limit run faster

- With `device_memory_bytes`, which is set by default on a GPU, `simulate` adds up the
  arrays it holds before each step. It read all these arrays and sorted their memory
  ranges again each time. It now keeps the count of arrays that cannot have changed and
  adds only new ones. This saves most in models with many regimes and parameters. The
  counted bytes, the plans and all results stay the same.

### Models with `shocks=` keep solved values off the device

- `ExecutionConfig(value_storage="host")` or a directory had no effect on the solution of
  a model in which a regime with an endogenous-grid solver reads a shock group from
  `shocks=`. `solve` returned all values on the device, and `simulate` with a solution
  from `load_solution` placed all of them there, repeated for every shock node. The
  values now stay in host memory or on disk and are copied to the device when they are
  read, as in models without `shocks=`. Values and simulated panels do not change.
- For such models `SimulationResult.step_to_regime_to_V_arr` also reads a value onto the
  device only when you ask for it.

### The memory plan of a simulation on several devices covers every program

- With `simulation_sharding="agents"` and `device_memory_bytes`, a simulation could
  compile a program for the next states or the next regime that its memory plan did not
  contain. This happened if the program did not read all states and actions of the
  regime. It compiled the program twice, and a program that did not fit stopped the
  simulation in the middle. Every program is now planned before the simulation starts.
- States and actions that such a program does not read are no longer copied to all
  devices.

### Terminal regimes with the blocked state may have a composition action

- With `InvariantBlockSchedule.BLOCK_MAJOR`, `solve` stopped with "value output shape
  mismatch" if a regime without outgoing edges carried the blocked state and had a
  composition action with a destination in the same stage. It now gives the values of the
  default schedule.

### Clear errors in place of late or wrong results

- **A process with one equally spaced node is refused.** The node was at the lower end
  of the range, `n_std` standard deviations below the mean, so the model was solved with
  a wrong shock. This applies to `NormalIIDProcess`, `LogNormalIIDProcess` and
  `TauchenAR1Process` with `gauss_hermite=False`, and to the two processes with a normal
  mixture. Use `gauss_hermite=True`, which puts one node at the center, or replace the
  shock by a constant.
- **Some names of states and actions are refused (breaking).** A state or an action
  cannot have the name `age`, `agent_id`, `own_member`, `period`, `regime_name` or
  `value`. A state cannot have the name `V`, `member` or `regime_id` either. In a model
  with stages, `stage` is refused for both. pylcm uses these names in its own results,
  and such a model failed only after it was solved. The error names the regime and the
  variable.
- **An `AgeSpecializedGrid` or `PeriodSpecializedGrid` whose `off_grid` rule changes
  with age or period is refused.** The rule of the first age was applied at every age.
- pylcm needs the CPU backend of JAX also on a GPU. If `JAX_PLATFORMS` leaves it out,
  `solve` says so before it compiles. Set for example `JAX_PLATFORMS=cuda,cpu`.
- `ExecutionConfig(axis_widths={"query_cell": ...})` with a very small width on a large
  grid makes a loop that can take hours to compile. pylcm now warns and gives the number
  of iterations.
- If a solve does not fit the memory budget, the log has one line for each narrower
  attempt, and the final error says how long planning and compilation had taken.
- `replay_period_on_recorded_layout` names the kernel that it cannot replay and points
  to `replay_period`.
- `replay_period` works for a model whose functions read a `DiscreteGrid(values=...)`.
  It stopped with a JAX error.

### A solution stores the numbers of a value grid

- `CategoryDomain.values` holds the numbers of a `DiscreteGrid(values=...)`, and `None`
  for named categories. Before, the numbers were read back from the labels.
- The version of the solution schema is now 5. A solution saved with an earlier version
  is refused with an error. Solve and save the model again.

### The regime finder accepts a new link to a source file

- The finder stopped with `Source file changed` if an installation linked the files of
  the environment again while it ran. It now compares the content of the file.

### Simulated choices with an `AgeSpecializedGrid`

- **Results change** for a regime with an `AgeSpecializedGrid` in two cases: the solver
  is `NBEGM` with the varying grid on the liquid state and a further state, or the
  solver is `NNBEGM` with a `FiniteOuterGrid`. The simulation read the solved policy as
  if the grid of the first age held at every age. Choices and reported values were wrong
  from the second grid on. Simulate such models again. The solution was right, and
  solved values do not change.
- `lookup_policy` read the `NBEGM` policy with the same wrong grid. It now uses the grid
  of the period you ask for.
- With an `AgeSpecializedFunction` in the resources, `simulate` and `lookup_policy`
  stopped with `InvalidAdditionalTargetsError` for `DCEGM` and `NBEGM`. They now use
  the function of the simulated age.

### Grid points are the round numbers you write

- **Results change slightly.** The points of `LinSpacedGrid`, `LogSpacedGrid`,
  `PiecewiseLinSpacedGrid` and `PiecewiseLogSpacedGrid` are now computed from the
  decimal numbers you write and rounded once. Many points move by one rounding step, so
  the last digits of existing results change.
- **Some results change by more.** A point that should be a round number used to lie one
  rounding step off in about a third of the cases. A constraint such as
  `savings >= 0.9` could then exclude the grid point 0.9, and a constraint such as
  `assets >= 0` could make the grid point at zero infeasible. Such models now find the
  better choice. Solve them again.
- A solution saved with an earlier version no longer matches its model. Solve the model
  again.
- A value on a grid point now always reads the value function at that point alone. It
  could read `-inf` because of rounding if no choice was feasible at the grid point next
  to it. A value that differs from a grid point only by rounding counts as on it.
- `UniformIIDProcess` and equally spaced `NormalIIDProcess` nodes with fixed parameters
  are computed in the same way. Parameters supplied at run time are not known as decimal
  numbers; nodes from them can still lie one rounding step off.

### `UniformIIDProcess` uses midpoints

- **Results change** in every model with `UniformIIDProcess`, or with a shock group that
  uses `EqualSpacedUniform`. The nodes are now the midpoints of `n_points` equal cells.
  They used to include both ends of the interval, which overstated the variance of the
  shock in the solution, by 50 percent with 5 points. The variance is now 4 percent too
  small with 5 points. The simulation still draws from the whole interval.
- With one node, `UniformIIDProcess` now uses the middle of the interval. It used
  `start`.
- With `simulated_draws="nodes"`, the simulated values are the new nodes.
- A transition that enters the process at a chosen value has to name a value between the
  first and the last node. `start` and `stop` are no longer nodes, so entering there is
  now an error.
- If you passed a shorter interval for the solution to correct the variance, remove it.

### `simulate` uses the consumption function that `EGM` solved

- In regimes solved by `EGM`, simulated consumption used to be a point of the action
  grid. Small differences in wealth had no effect on it, and on a coarse grid it was far
  from the optimum. `simulate` and `lookup_policy` now read the solved consumption
  function at each agent's wealth, as they do for `DCEGM`. Simulated results change. The
  solved values do not.
- Agents with more wealth than the solution covers still choose on the action grid.
- A solution of an `EGM` regime that was saved before this change holds no consumption
  function and is refused with an error. Solve and save the model again.

### `NBEGM` reports the solved value in simulations

- With a state besides liquid wealth, the simulated `value` was too low for agents who
  save up to a declared jump, and a finer grid did not help. `simulate` and
  `lookup_policy` now report the solved value. For an agent on a grid point it equals
  the value in the solution. Between grid points it is a linear interpolation, so it
  changes slightly in models without a jump too.
- For an agent between two grid points with a jump between them, the action and the value
  are now read from the grid points on the agent's side of the jump. Such agents can get
  a different action.
- A solution of such a regime that was saved before this change is refused with an
  error. Solve and save the model again.
- Not changed: agents who choose on the action grid, regimes whose only state is liquid
  wealth, and `NNBEGM`. They can still report a value that is too low next to a jump.

### A function can be declared as a piece or a schedule only once

- `piece` and `piecewise_affine` raise an `NBEGMCaseError` if the same function was
  declared before in a different way. The second declaration used to replace the first
  one without a warning, so that models built afterwards with the first declaration were
  solved with the second. Repeating the same declaration is still allowed. If another
  model needs the formula in another role, write a second function.

### `NNBEGM` with `AdaptiveOuterMesh` simulates under a device-memory budget

- `simulate` now accepts a device-memory budget for regimes solved by `NNBEGM` with
  `AdaptiveOuterMesh`. It used to stop with an error that told the user to switch the
  budget off. The budget covers the read of the solved policy. From the same solution,
  the simulated panel equals the one without a budget. A budget that is too small still
  stops with an error before the first agents are simulated.
- `simulate` without a `solution` now also works under a budget for `NNBEGM` with a
  finite outer grid. It used to stop unless the same model had been solved before.
- The simulation of `AdaptiveOuterMesh` policies is now compiled. Simulated choices can
  change by rounding, within the accuracy of the search over the outer choice.
- Two cases stay refused under a budget: an `NNBEGM` solution that comes from another
  model instance or from disk, and a regime with an external replay reader.
- An agent outside the solved `AdaptiveOuterMesh` policy takes an action from the action
  grid. If no action on the grid was feasible for this agent, the panel used to hold an
  infeasible action. `simulate` now stops with `NoFeasibleActionError`, as it does for
  other solvers.
- With an `AgeSpecializedGrid` or an `AgeSpecializedFunction`, the simulation of
  `AdaptiveOuterMesh` policies used the grid and the functions of the first age of the
  regime at every age. With a grid that varies by age, the choices were wrong; with
  such a function, `simulate` stopped with an error. It now uses the grid and the
  functions of the simulated age. Simulate such models again; the solution was right.

### The first simulation compiles its programs in parallel

- The first call of `simulate` for a number of agents used to compile the programs of
  each regime and period one after another, while it ran. It now compiles them together
  before the first period, on several CPU cores, as `solve` does. Results do not change,
  and repeated calls take as long as before. With a device-memory budget, `simulate`
  already compiled in parallel.
- `max_compilation_workers` now also limits the threads of this step. Give a smaller
  number if compiling uses too much host memory.
- An error while a program is compiled names the regime, the period and the program. It
  is raised before the first period is simulated.
- Some programs are still compiled when the simulation reaches them: the choices of
  `CompositionAction`s and all programs of their period, the programs that send agents
  through a gated transition, the choices of regimes that read the solved policy of an
  endogenous-grid solver, and everything in regimes with their own policy reader. The
  same holds for all programs if agents are spread over several devices without a budget,
  or if `lookup_policy` was called for the same number of agents before.
- With a device-memory budget and gates that act in different periods, `simulate` no
  longer compiles the gate programs twice.

### `NBEGM` values at and next to a jump

- `NBEGM` gave too low a value at a grid point on a declared jump, or close to it, if
  the budget declares more than one breakpoint and at least one of them is a jump. With
  a state besides liquid wealth, a single jump was enough. Refining the grids did not
  help, and the error spread to other grid points in earlier periods. A value could also
  be too high with a jump on a grid point, or with two breakpoints close to the first
  grid point. Solve such models again. Models without a declared jump keep their values,
  except where a kink lies one floating-point step above the lowest grid point, or two
  kinks lie one step apart. There the solver could read the slope on the wrong side of
  the kink, which moves cash on hand at that grid point by about one step. This is
  visible only if cash on hand is itself close to zero.
- With a state besides liquid wealth and a jump, `NBEGM` never offered the highest point
  of the savings grid. Values were too low wherever the best saving is at or above that
  point.
- If the jump is declared in a variable that is computed from liquid wealth, a grid point
  next to the threshold could be solved on the wrong side because of rounding. The side
  now follows from the variable at the grid point, as in a simulation.
- With a state besides liquid wealth, a simulated agent who saves just enough to reach a
  jump, or to stay below it, could end on the wrong side of it because consumption is
  rounded. The solver now keeps a distance from the jump that covers this rounding.
- One case is still not solved: a range between two jumps that is only a few
  floating-point steps wide can be missed.
- With a state besides liquid wealth and a jump at exactly zero, `NBEGM` stopped because
  all values were NaN. It now solves such models. Two jumps at the same threshold no
  longer give wrong values in earlier periods, and two such jumps with different sides
  can be declared in either order.
- In regimes whose only state is liquid wealth, `NBEGM` ignored
  `affine_breakpoint(equality="below")` and solved the threshold itself with the budget
  above the jump. It now uses the declared side. This changes the value at a grid point
  that lies exactly on such a jump.
- `NBEGM` can now find a budget that contradicts the declared side of a jump, for example
  `liquid <= limit` without `equality="below"`, and stops with an error that names the
  side to declare. The check belongs to the checks that `probe_schedule` selects, so it
  is off by default. Set `probe_schedule="first_solve"` to run it once per model. The
  check stays silent if the jump is not larger than the change of the budget from one
  floating-point number to the next.

### `NBEGM` offers the savings that lead to the last liquid grid point

- Above the last point of the liquid grid, `NBEGM` keeps next period's value constant.
  The best choice of a rich agent can then be to save exactly the amount that leads to
  that point. `NBEGM` did not offer this choice, so values were too low if
  `savings_grid` leads beyond the liquid grid. The error was largest for a declared jump
  and for models whose only state is liquid wealth. With other states and no jump it was
  below the distance between two points of `savings_grid`. Solve such models again.

### `NBEGM` with a jump solves faster

- `NBEGM` models with a declared jump and the default `envelope_arithmetic="ordinary"`
  solve faster and use less memory. Values change by a few units in the last digit at
  most.

### `NBEGM` next to grid points without a feasible choice

- `NBEGM` stopped with "all values are NaN" or returned NaN if some grid points of the
  next period have no feasible choice, for example because a committed expense exceeds
  resources at the bottom of the grid, or because the last period is worth `-inf` there.
  It now solves such models, with and without declared kinks and jumps, also if the
  points without a feasible choice lie between or above feasible ones. The value is
  `-inf` where no affordable point of `savings_grid` leads to a finite value, and between
  a grid point without a feasible choice and the next one, as with `GridSearch`. Values
  of other models can change by a few units in the last digit.

### The breakdown of NaN values uses less memory

- When a solve finds NaN values, the error says in which part of the calculation they
  arise (utility, constraints or continuation value) and at which grid points. This
  breakdown used to compute all combinations of states and actions at once. In a large
  model it could run out of memory. It now works in blocks of 16,384 combinations, so
  its memory no longer grows with their number.
- If the breakdown cannot be computed, a note on the error now says so and gives the
  reason. Before, only the log had a warning.

### The checks of transition probabilities use less memory

- `solve`, `simulate` and `validate_transitions` check the transition probabilities of
  regimes, states and joint draws in every cell of the grids a law reads. They used to
  compute the probabilities of all these cells at once, which could take more memory
  than the solve itself. A law with more than 16,384 cells is now checked in blocks of
  cells, so the memory no longer grows with the number of cells. For such a law,
  the message lists the failing cells of the first block that has any.
- With a device-memory budget, the checks use the widest blocks the budget admits. They
  used to refuse a model if the probabilities of all cells did not fit. The budget now
  also holds for the first check of the regime probabilities in `solve` and
  `validate_transitions`, which ran without it.
- A law of a state that returns one number per cell, not one probability per outcome, is
  always refused with a message that says so. With as many cells as outcomes, the check
  took the numbers of the different cells for one distribution. An example is a law
  `next_health(health)` with two health states that returns only the probability of good
  health, 0.4 in one state and 0.6 in the other.

### The block-major schedule accepts a terminal regime without the blocked state

- Under `InvariantBlockSchedule.BLOCK_MAJOR`, a terminal regime no longer has to carry
  the state named in `invariant_block_widths`. Death with a value that does not depend
  on the preference type, for example, needs no payoff that reads the type and ignores
  it. The result holds one value of such a regime for all types. Values and simulated
  panels equal those of the default schedule. Every non-terminal regime must still carry
  the state.
- The schedule is refused at construction when a composition action reads a stored value
  that carries the state: that of a destination in a later stage, or that of the next
  regimes of a destination in the same stage. Example: a regime in which the agent may
  leave for a later stage, where the projection sets the preference type to `low`. The
  value of type `low` is then needed while another type is solved. The default schedule
  solves such a model, and its simulation no longer stops with "Too many indices".
- A state that is named `member` can be blocked.

### A standard deviation of zero or below in a process

- Every process refuses a negative or non-finite standard deviation, in the model and in
  `params`, with a message that names the process and the parameter. Most processes used
  a negative value like a positive one, or had negative probabilities.
- IID processes accept a standard deviation of zero with every kind of nodes, and give
  the solution of the model in which the shock is certain. The solve used to stop with
  "all values are NaN" unless the nodes were Gauss-Hermite nodes.
- A stationary AR(1) process refuses a standard deviation of zero, because all its nodes
  would lie at the long-run mean. `TauchenAR1Process.on_nodes` accepts it, except with
  `transition_rule="density"`.
- Mixture processes compute each probability from the stored nodes, as `TauchenAR1Process`
  does. If the intercept is so large that neighbouring nodes are adjacent floating-point
  numbers, no bin loses its probability any more.
- `TauchenAR1Process` with `n_points=1` has the transition probability one. The table
  used to be empty.

### Clearer errors for model functions

- `to_dataframe` names the function, the regime and the shape if an additional target
  returns an array instead of one number per agent and period. It used to stop with
  "cannot reshape array". An array that depends on no state, action, age or period, if
  requested alone, was even written into the table when it had as many entries as the
  regime had rows: each row got one entry.
- A function decorated with `time_varying_params` raises a `TypeError` that names the
  function and the missing argument. It used to raise a `KeyError`. A direct call needs no
  `period` if all its temporal parameters are constants. The fingerprint of a model that
  uses such a function changes; like every saved solution, one of such a model loads only
  in the version of pylcm that saved it.
- An additional target that returns an array of length one is reported as its entry. If it
  depended on no state, action, age or period, `to_dataframe` used to stop, depending on
  the number of rows and on the other targets.
- The regime finder counts a state correctly that is read by a function decorated with
  `time_varying_params` and has the name of a variable of that decorator, such as `zip`
  or `names`. It used to report too few grid points for it.
- If `Model(...)` refuses a function because of an object that it uses, the message names
  the regime, the function and the way out. An example is `len(fields(Work))` for a
  categorical class `Work`: compute the number outside the function.

### Each log message is printed once

- In a script that does not set up logging, every message of `solve` and `simulate` was
  printed twice. It is now printed once, with the prefix `WARNING:lcm:` or similar. The
  logging settings of a script stay as they are.

### Docs: `age` and `period` are integers

- The guide on periods explains that `age**5` overflows from age 74 and that divisions
  and logarithms of `age` use single precision, and how to avoid both.

### `DCEGM` accepts income shocks with parameters given at run time

- A regime solved with `DCEGM` may have resources that depend on a process whose `mu`,
  `sigma` or `rho` is given in `params`. `Model(...)` used to refuse it with a message
  about the budget equation. The checks of the budget equation and of marginal utility
  are skipped for functions that read such a process, as they are for functions that
  read a parameter. The solve gives the values of the model with fixed parameters. As
  the reference for solvers says, `simulate` then chooses from the regime's action grid
  instead of the solved policy.

### Simulating from a loaded solution needs less device memory

- `simulate` with a solution from `load_solution` used to place all values on the device,
  twice, whatever `ExecutionConfig(value_storage=...)` said. It now copies them there
  period by period, as after a solve with `value_storage="host"`. A solution whose
  values are larger than the device can be simulated. Simulated panels do not change.
- The values are read from the archive once, into pinned host memory, also if several
  models simulate the same loaded solution. If `value_storage` is a directory, a
  simulation reads each value from the archive when it needs it. The archive must then
  stay in place, and a damaged value stops the simulation when it is read.
- Simulating no longer marks the values of the loaded solution as loaded.

### Simulating from values kept off the device

This concerns `value_storage="host"`, a directory, and solutions from `load_solution`.

- `simulate` stopped with "The source array changed for value artifact" if two regimes
  had transitions into the same five or more later stages. It now works.
- A simulation used to keep the values of four periods on the device, and the memory
  budget did not count all of them. It could therefore use more than
  `ExecutionConfig.device_memory_bytes`. It now keeps the values that the current period
  reads and, with several chunks of agents, those of the next period. All of them count,
  so the smallest budget that suffices can be larger or smaller than before.

### An explicit agent width is the only one a simulation tries under a memory budget (breaking)

- `ExecutionConfig(axis_widths={"agent": k})` now simulates chunks of `k` agents under a
  device-memory budget, rounded up to a multiple of the agent devices, as it already did
  without a budget. The planner used to try all agents at once and then larger chunks
  than `k`, and compiled every program again for each of them.
- If `k` does not fit, `simulate` raises an `ExecutionPlanningError` with the required
  bytes and the budget. It used to narrow the action product instead. To get such a
  simulation back, fix a smaller agent width, or fix or cap `"action_product"`.
- `axis_width_ceilings={"agent": k}` now caps the chunk under a budget too. It used to cap
  only the inner agent width.
- With `simulation_sharding="agents"`, both values count agents over all devices.
- Without either, the same widths are chosen as before, but a candidate that does not fit
  is given up at its first program over the budget. The refusal is logged at
  `log_level="progress"` with the widths, the program, its bytes and the budget.
- The memory plan of a chunk now includes the program that evaluates the gates of a gated
  transition, and describes the gate programs exactly as they run. They used to be
  compiled a second time during the simulation.
- A model that is simulated first with drawn and then with supplied `shock_paths`, or the
  other way round, gets a memory plan for each. The second call used to reuse the first
  plan, although another transition program runs.

### Age-specialized member utilities and borrowing limits

- An `AgeSpecializedFunction` now works as a member's utility in a `CollectiveUtility`,
  also inside `Phased`. `Model(...)` used to accept it, and `solve` stopped with an
  `InvalidParamsError` about the parameters `args` and `kwargs`.
- An `AgeSpecializedFunction` now works as the `lower` argument of
  `post_decision_lower_bound` in a model with a discrete state or a stochastic process.
  `Model(...)` used to stop with an error about "a different producer". The same error
  is gone for an ordinary `lower` function that reads a state declared with
  `DiscreteGrid(values=...)` or the code `<name>_code` of a state.
- With the `EGM` solver, `lower` may now be an `AgeSpecializedFunction` or read a function
  that is one. `solve` used to stop with a `TypeError` about "canonical model authority".
- `Model(...)` now refuses an `AgeSpecializedFunction` as a Koopmans aggregator, a Pareto
  weight, a function in a `JointTransition`, a `Gate` or a `CompositionAction`, or the
  predicate inside a `Condition`. A shock law refuses one as a parameter. The error names
  the place and says to write a function that reads `age` instead. Such a model
  used to stop with an error that did not say so, for example one in `solve` about the
  parameters `args` and `kwargs`.

- `simulate` now uses the `simulate` side of a `Phased` function at every age. If one
  side was an `AgeSpecializedFunction` that returned the function of the other side at
  the regime's first age, a regime solved with `DCEGM` or `NBEGM` could simulate the
  solved policy at the later ages as well, without a message.
- Regimes taken from `model.user_regimes` of a model with `stages` and passed to a model
  without `stages` now read the period of the new model. Their age-specialized functions,
  state laws, constraints and borrowing limits kept the period of the old model and gave
  wrong values without a message.
- A function can read the code `<member>_code` of a member of a `CompositeState`, as it
  can without the composite state. The code used to become a parameter of the function.

### `NBEGM` solves regimes that lead to a terminal regime without states

- A regime solved with `NBEGM` or `NNBEGM` that has a state besides liquid wealth, such
  as an income process, may now be followed by a terminal regime without states, for
  example death with a constant value. The solve used to stop with a `KeyError` naming
  that regime.
- `NBEGM` on a regime whose only state is liquid wealth still needs that state in the
  next regime. `Model(...)` now says so and names the alternatives; it used to stop with
  the same `KeyError`.

### `NNBEGM` no longer drops choices at the borrowing limit because of rounding

- With a `FiniteOuterGrid`, an agent that consumes all it may could get a missing action
  and the value `-inf`, or a worse choice than the best one, without an error. The
  consumption read between grid points exceeded the budget by rounding and was treated
  as infeasible. It is now set to the budget, less a few units of rounding. Simulations
  of models in which the borrowing limit binds can change.
- `simulate` now stops with a `NoFeasibleActionError` that names the state if none of the
  solved choices is feasible for an agent. It used to return a missing action. This also
  happens between a grid point with a feasible action and one without.
- One problem remains. Where resources are curved between grid points, for example with a
  consumption floor or a convex or concave adjustment cost, the consumption read there
  can exceed the budget by more than rounding, and the choice is dropped. If no other
  choice is left, `simulate` stops with the error above. If one is left, the agent gets a
  worse choice without a warning.

### Actions that nothing reads in some periods

- A regime may have an action that no utility, constraint or law reads in some period,
  for example one that only affects a state that is not handed on after the last period.
  `GridSearch` used to stop with a `KeyError` or `TypeError`, and so did `simulate` and
  `lookup_policy` after a solve with `FactoredGridSearch`. The action now stays in the
  choice set. Without taste shocks its first value is chosen. Under taste shocks all
  values of an unread discrete action are equally likely, and its `n` values add
  `scale * log(n)` to the value; an unread continuous action takes its first value.

### Interpolating next to an infeasible state

- An interpolated value is `-inf` if a grid point with a nonzero weight is infeasible.
  With two or more interpolated states, a grid point whose weights were so small that
  their product rounded to zero was ignored. It now counts, in `GridSearch` and in
  `FactoredGridSearch`.
- The grids guide explains what this means where a constraint cuts through a grid cell,
  and how to avoid it.

### Simulation functions built per age are built only at ages agents reach

- A regime can be solved at ages at which no agent is ever in it. `Model(...)` used to
  build the simulation side of a function (`Phased(simulate=AgeSpecializedFunction(...))`)
  at such an age, and stopped with the factory's own error if the factory did not
  support it. It now builds these functions only at ages at which agents can be in the
  regime.

### `NBEGM` values below the first grid point

- `NBEGM` continues the next period's value along the first segment of the liquid grid
  when a choice leads to wealth below the first grid point, as `off_grid="extrapolate"`
  promises. It used to hold the value of the first grid point. An agent who saved
  nothing was credited with the wealth of that point, and values were too high.
- Affected are regimes solved with `NBEGM` whose only state is the liquid state and whose
  liquid grid starts above the lowest wealth a choice can reach, for example a grid from
  1 with a borrowing limit of 0. Solve such models again. Regimes with a further state,
  and grids that start at or below that lowest wealth, are not affected.
- In regimes whose only state is the liquid state, the value of the first grid point is
  still held if a declared jump lies between the first two grid points or on the second. Values are then
  too high for agents who choose to land below the grid. Put a grid point between the
  first point and the jump.
- Extrapolation remains an approximation. Start the liquid grid at or below the lowest
  wealth that the borrowing limit allows next period, or declare `off_grid="raise"` to
  be told about next states outside the grid. Above the last grid point `NBEGM` still
  holds the last value.

### `FactoredGridSearch` accepts regime functions that return several arrays

- A regime function may return a tuple or another pytree of arrays for other functions
  to read, as under `GridSearch`. The readers used to get a single scalar in its place,
  and the solve stopped with an error about the argument's type or shape.

### Factored plans for models solved one type at a time

- Under `InvariantBlockSchedule.BLOCK_MAJOR`, `FactoredGridSearch` planned each program
  for all codes of the blocked state although it solves one at a time. With a
  device-memory budget it chose narrower loops than needed, and a plan that looped over
  the blocked state stopped with a `TypeError`. Plans are now made for one code, and all
  codes share the compiled program.

### `FactoredGridSearch` solves regimes whose edges stay in the period

- In a model with `stages`, a regime whose edges land in its own period, at every age or
  at some, may use `FactoredGridSearch`. The model used to be refused with a message
  about a custom Koopmans aggregator, which the user had not declared.
- `FactoredGridSearch` refuses a composition action that `observes` a shock its regime
  does not draw. It used to decide as if the shock were not observed, and returned wrong
  values without a warning. Use `GridSearch` for such a regime.

### New run-time grid points reuse the compiled programs

- A model whose grid points, or the parameters of a process, come from `params` no
  longer compiles its solve again when they change. Under a device-memory budget the
  solve also starts from the widths the last call admitted.

### The regime finder's code digests repeat

- The digest of a function's code no longer depends on whether other objects refer to
  parts of that code. Two equal runs could give different digests, and with them
  different ids in the finder's report. Digests can differ from those of earlier
  versions.

### `FactoredGridSearch` accepts a law that ignores its draw

- A law that takes a lottery's draw as an argument may leave it unused. The solve used to
  stop with a `KeyError` on the draw's name, or with a `RuntimeError` if no law depended
  on the draw. `GridSearch` solved such models.

### A block-major model simulates under a device-memory budget

- `simulate` and `lcm.component_jobs.run_component_job` accept a block-major model
  (`InvariantBlockSchedule.BLOCK_MAJOR`) with a device-memory budget. Both used to refuse
  it, so a model that solves and simulates had to give up the budget and the wider
  blocks it admits in the solve. The budget now charges one code's values at a time. A
  budget that does not hold one code's values and one chunk of agents is refused before
  anything is solved, with the usual remedies (#711).

### `FactoredGridSearch` keeps the order of choices under taste shocks

- A regime with extreme-value taste shocks, more than five actions, at least two of
  them continuous and at least one discrete was solved with the smoothed maximum over
  the discrete actions inside the maximum over the continuous ones, which gives values
  that are too low. The continuous actions are now maximized first, as under
  `GridSearch`. A plan with any other order raises an error instead of being solved.

### A repeated block-major solve reuses its compiled programs

- Under `InvariantBlockSchedule.BLOCK_MAJOR` a model keeps its compiled solve programs
  between calls, as under the default schedule. Every `solve`, `simulate` and
  `run_component_job` used to compile all of them again.

### A repeated call starts from the widths the first call admitted

- Under a device-memory budget that refuses a program's full width, `solve` and
  `simulate` no longer repeat the width search on every call. The model keeps the widths
  its most recent plans admitted. A call with the same programs, budget, width policy,
  devices and bytes kept on the device evaluates each program once, at the kept width,
  and still admits it against the budget. If any of these differs, the widths are
  searched again, so the selected widths are those of a first call (#657).
- The search of a first call no longer compares each refused width with every program
  evaluated before it.

### Names of regimes and states that contain `next_` (breaking)

- The name of a regime or a state must not start with `next_`, because this prefix marks
  a value of the next period. Rename a regime `next_generation`, for example, to
  `child_generation`.
- `next_` may stand later in the name, as in `my_next_job`. If a random discrete state
  had such a name or moved to a regime with such a name, building the model stopped with
  a `KeyError`.

### Clear error for `solve` inside a JAX transformation

- `Model.solve` and `Model.simulate` cannot run inside `jax.grad`, `jax.jit` or
  `jax.vmap`. If a value in `params` comes from such a transformation, they now raise an
  `InvalidParamsError` that names the parameter and says so. Before, they stopped with
  one of JAX's own errors.

### Docs: collective household decisions

- The guide shows how to declare public and private consumption, maps the rules for
  separation to the terms of the literature on divorce, and says where a partner's
  states come from. It says that PyLCM does not solve for a marriage market equilibrium.
- The reference explains that a couple with different discount factors is
  time-inconsistent under constant Pareto weights, and how to obtain the allocation
  under commitment.
- In `lcm_examples.collective_regimes`, the husband works full time at constant
  earnings and all consumption is public. The choices are the same, the values are not.

### Faster repeated `solve` calls with joint transitions

- With `runtime_checks=True`, the check of a discrete state law that reads the draw of a
  `JointTransition` compiled its program again in every period of every `solve`. The
  program is now compiled once per law and reused, also with other parameter values.

### Faster `solve` with `runtime_checks=True`

- With runtime checks, a map over states or savings nodes that needs several blocks
  filled its last block up to the full block size and computed the added rows. With 33
  state combinations in blocks of 32, it computed 64. The blocks now split the rows
  evenly, so 33 rows take two blocks of 17.

### Grid points supplied in `params` belong to the regime that declares them

- Two regimes may carry a state of the same name on `IrregSpacedGrid(n_points=...)` and
  get different points in `params` or `fixed_params`. `GridSearch` used to read the next
  regime's value on the current regime's points, so values and choices were wrong
  without an error. The simulation and `lookup_policy` did so for `FactoredGridSearch`
  as well. Every read of the next regime's value now uses that regime's points, also
  for an `AdditiveShockTransition` and for `off_grid="raise"`. If the current regime does
  not carry the state, the solve no longer stops with a `KeyError` (#703).
- An outside option of a composition action now uses the action points that `params` or
  `fixed_params` supply for its regime. Both solvers used to evaluate it on undefined
  points, so the option counted as infeasible (#707).
- The same holds for a gated edge whose closed landing is a projected value, also when
  the points come from `fixed_params`.

### `lookup_policy` refuses a period with an active composition action (breaking)

- It used to return the best action of staying, also where `solve` and `simulate` choose
  the outside option. Only `PCOnWeight` with a `state` was refused. Use `simulate` for
  the decision of such a regime.

### Process parameters supplied in `params` belong to the regime that declares them

- Two regimes may carry a process of the same name, leave parameters such as `rho`,
  `sigma` or `mu` to `params`, and get different values. On the way from one regime to
  the other, the solve weighted next period's shock with the current regime's values,
  and the simulation drew it from them, so values, choices and panels were wrong without
  an error. The process of the regime the agent enters now governs the draw, as it
  always did for parameters in the process itself or in `fixed_params`. This holds for
  every solver. `DCEGM` also read the current regime's nodes in next period's
  `resources`; it now reads those of the regime the agent enters.
- Two regimes that carry the same process may each fix some of its parameters and leave
  the others to `params`. The model constructor used to refuse this where the fixed
  values differed.
- A joint transition may land on a process whose parameters `params` supplies. The value
  function used to be NaN everywhere, which stopped the solve.

### `lcm.typing` exports a type for read-only NumPy arrays

- `ReadOnlyHostArray` is a NumPy array that refuses writes, for an array stored in a
  frozen object; `ReadOnlyHostArray[np.float64]` also fixes the element type.
  `read_only_host_array(value=...)` returns a read-only copy of an array.

### jax 0.12.2 is the minimum version

- pylcm needs `jax>=0.12.2` and `jaxlib>=0.12.2`. On a GPU, jax 0.12.1 can fail to
  compile the solve of a regime with several members (`RET_CHECK failure
  (reduce_decomposer.cc)`).

### No state, action or function may be named `self`

- The model constructor refuses the name. It is a column of the simulated panel, and
  pandas cannot assign a column called `self` by name.

### `MutualConsent` can let the stayer accept a transfer on equality

- `MutualConsent(stayer_tie=...)` decides what the member who is willing to stay at the
  default does at a transfer that leaves it exactly indifferent. The default `None` uses
  `tie`, as before. `MutualConsent(tie="stay", stayer_tie="leave")` lets the stayer
  accept such a transfer, while the member who wants to leave must still gain strictly.
  The solve and the simulation use the same selection.
- The search for the transfer nearest the default goes by the candidates' order.
  Before, two candidates whose distances from the default round to the same number
  could be taken in the wrong order, also under `tie` alone.

### `FactoredGridSearch` handles more than 2^31 points and values

- A function evaluated over more than 2^31 combinations of grid points reads the right
  grid points. In double precision the values beyond the first 2^31 were read at wrong
  points without an error; in single precision the solve stopped with an
  `OverflowError`, also when only a candidate plan that was never admitted had such a
  step.
- A value table with more than 2^31 entries is read at the right entries. Before, the
  solver interpolated between wrong entries without an error.
- A joint choice of several members among more than 2^31 - 1 combinations of actions is
  refused with an `ExecutionPlanningError`.

### The example models solve with `FactoredGridSearch`

- `lcm_examples.mahler_yum_2024` declares `FactoredGridSearch()` on `WORKING_REGIME`,
  `RETIREMENT_REGIME` and `DEAD_REGIME`, so `MAHLER_YUM_MODEL` and `create_model()` use
  it. The values equal `GridSearch`'s to rounding. `create_model(solver=GridSearch())`
  gives the ordinary solver, which an `ExecutionConfig` that fixes the `cell` width
  needs.
- The example builders no longer take `lottery_contraction` (breaking):
  `mahler_yum_2024.create_model`, `precautionary_savings.create_model`,
  `collective_household.get_model` and `collective_regimes.get_dissolution_model`. Pass
  `solver=GridSearch(lottery_contraction=True)`. `lcm_examples.with_lottery_contraction`
  is removed.
- Every other grid-search example declares `FactoredGridSearch()` on its regimes too:
  `collective_household`, `collective_regimes`, `epstein_zin`, `fan_seshadri_taber_2024`,
  `hurst_keys_seru_vavra_2016`, `mortality`, `precautionary_savings`,
  `precautionary_savings_health`, `stochastic_volatility` and `tiny`. Each builder takes
  `solver`; `solver=GridSearch()` gives the ordinary solver.
- `mortality.get_model` and `precautionary_savings_health.get_model` take keyword
  arguments only (breaking): `get_model(n_periods=5)`, `get_model(retirement_age=24)`.

### An argument that reads a state or action carries its role alias (breaking)

- Every model function that reads a state or action of its regime annotates that
  argument with the alias for its role and grid kind from `lcm.typing`:
  `ContinuousState`, `DiscreteState`, `ContinuousAction` or `DiscreteAction`. A
  `DiscreteGrid` is discrete. Both discrete aliases admit floating-point grid values
  and int32 values or category codes. Every other grid and every stochastic process
  is continuous. `Model(...)` raises one
  `ModelInitializationError` listing each argument that carries another annotation or
  none. The rule holds per regime and phase for functions, constraints, state and
  regime laws, `JointTransition` parts, Pareto weights, Koopmans aggregators (including
  a separate choice objective and model defaults), and `Gate` predicates and route
  projections (against the target regime's states). Return annotations, parameters and
  derived values are not covered. Each case of a `ByAge` law is checked on its own;
  a case without an annotation used to pass when another case had one.
- A function shared by two regimes in which one name has different kinds is refused;
  write one function per regime. A union of aliases is not accepted.
- `tools/rewrite_role_annotations.py` rewrites a project's annotations from the models
  its tests build and from the declarations in its docs and notebooks (see "Annotating
  States and Actions" in the model-definition guide).
- Functions the engine builds annotate a state or action with its alias and any other
  name with the annotation its readers agree on. Two functions that annotate one
  derived name differently, a joint-transition node read without an annotation, a
  derived name a condition reads whose producer has no return annotation, and a
  nested endogenous-grid keeper whose outer post-decision no function annotates now
  raise `ModelInitializationError` where a default was used before.

### Reading continuation values on several devices

- In a model with `sharded_states`, a sharded state whose law toward the target regime is
  anything other than `fixed_transition` can send a code to another device's code. The
  solve now gathers that state's axis of the next-period value with a planned transfer,
  promotes a dense program that reads it to a planned one, and charges the transfer's
  bytes in budget admission. It used to plan the read as device-local and leave the
  crossing to the compiled program, uncharged. Values are unchanged. Such a model needs
  more device memory, and under a tight `device_memory_bytes` the solve can now raise
  `ExecutionPlanningError` where it ran before. Direct reads of states with
  `fixed_transition` stay local.
- The same holds for the next-period continuation an endogenous-grid solver reads, and for
  the value of a gated edge's fold, which is read through the law toward the edge's
  target.
- A gate route's fallback reads its reference regime at the coordinates of its
  projection, a function the solve cannot inspect. When the reference regime's value
  lies on the reading regime's devices, the solve now gathers every sharded axis of it,
  even if the projection keeps the codes.
- For a composition action, each device that evaluates the entire destination grid
  needs the full continuation value. The solve now includes the cost of gathering it
  even when both regimes use the same devices. This applies to stored values and
  point queries. A tight device memory budget can now prevent the solve.
- Grid search and NB-EGM now find a fixed state by name on the next period’s grid. For
  example, suppose education stays fixed and health first enters the model at
  retirement. If health came first on the retirement grid, the solver used the
  education code to select a health state. This could give wrong values when the
  two grids had the same size or stop the solve when their sizes differed.

### Python 3.15 and explicit orders for stages, transition outputs and policy axes

- PyLCM now requires Python 3.15 or later. Use the built-in `frozendict` for immutable
  solver inputs and outputs. Every model function (utility, helper functions,
  transition laws, constraints and a callable `JointTransition.support`) that returns
  a mapping, also inside a tuple or another mapping, must return a `frozendict`. A
  `dict` or any other mapping raises `TypeError` when the model is solved or
  simulated, not when it is built. Wrap the result in `frozendict(...)`.
- Pass `Model.stages` as a tuple of pairs in chronological order. For example, use
  `stages=(("work", ("working",)), ("spend", ("spending", "final")))`.
- For a `JointTransition` with several outputs, set `output_order` to a tuple naming
  every output exactly once. A single output needs no separate order.
- Use `PolicyLookup.action_names` to interpret the action axes of the returned arrays.
  These names are available even when taste shocks leave `actions` unset.
- A regime records its state, action and constraint declarations in `state_order`,
  `action_order` and `constraint_order`. Use the returned layout for each array.
  Discrete actions precede continuous ones on a policy grid. You may also pass these
  orders to `Regime`; each must then name every entry of its mapping exactly once, or
  `Regime` raises `RegimeInitializationError`.
- A transition probability whose arguments are all known when the model is built
  (fixed parameters, or none), together with the helper functions it reads, is
  evaluated at model construction to find edges whose probability is exactly zero. If
  that evaluation raises, `Model()` now raises `RegimeInitializationError` naming the
  function. It used to ignore the error and keep the edge. Make the function valid at
  those arguments.
- In a regime with a joint normal process, `lookup_policy` requires every state array
  to be one-dimensional and all of them to have the same length. It raises
  `InvalidInitialConditionsError` otherwise. It used to take the length of the first
  state.
- The NB-EGM validation probe reads only the probed regime's own parameters. A
  parameter the regime does not supply raises `InvalidParamsError` naming the regime
  and the parameter. The probe used to take a value that the other regimes agreed on.
- An NB-EGM piece whose case boundary is declared in `functions` under several names is
  refused with `NBEGMCaseError`. Declare each boundary that a piece references under
  one name.
- When an NB-EGM budget uses several piecewise-affine schedules, each schedule
  contributes its breakpoints once, at its first use when following the budget
  function's arguments recursively in signature order. Each schedule must be
  reachable from that budget.
- NB-EGM groups breakpoints at the same liquid value, including a jump and a kink
  in one schedule. The solution no longer depends on the position of the jump in
  the group or the order in which schedules are declared or read. Earlier versions
  could reject equal thresholds in one schedule. Across schedules, they could read
  cash on hand or a one-sided continuation limit from the empty interval between
  breakpoints and report a value above the feasible maximum.
- When a parent reads continuation values on a child's Euler grid, it now
  uses the child's configured liquid state (the inner margin for nested
  solvers). This includes an NB-EGM parent reading another NB-EGM regime or
  its own next period.
  - If the child has no Euler state of its own, the parent looks for a
    continuous grid state with the same name as its Euler state. This covers
    living and terminal grid-search regimes. A single eligible state can have
    another name where the solver allows it. With several candidates and no
    matching name, the model is refused.
  - Earlier versions could treat the first declared continuous grid state as
    the Euler state. Declaring a passive state first could make the parent
    read the wrong point and differentiate the wrong transition, even when
    the grids had equal sizes. Correcting these reads can change values and
    policies that depend on them, even in models without breakpoints.
- Factored grid search refuses an argument that could bind to several other
  regimes' runtime parameters. Supply the parameter in the source regime or
  use an unambiguous qualified name.
- Model construction rejects structured NumPy dtypes and record arrays captured
  by callbacks. The saved fingerprint could miss differences in field layout.
  Use field names as keys and a separate numeric array for each field.
- A saved solution now distinguishes callbacks that read the same mapping entries
  in different orders, including data stored on a callable's class. Rebuild saved
  results when the model fingerprint changes. For a durable callback, prefer
  direct reads such as `self.weights` or `type(self).weights`. If PyLCM cannot
  establish what a receiver contributes, for example through dynamic
  `getattr(self, name)`, it raises an error during model construction. A set a
  callback captures is identified by the values of its members, not by the order in
  which it is walked: two callbacks that capture sets of equal values share a
  fingerprint. Such a set may hold only members that compare by value: numbers,
  strings, `None`, enum members, and tuples, frozensets, `frozendict`s and dataclasses with
  generated equality made of these. A set holding a member that compares by
  identity, such as a function, a class or a `Phased` value, cannot be told apart
  from another set of equal-valued members, so model construction raises an error
  that names the callback and the captured name. Capture a tuple instead; a
  callback whose result depends on the order of a set should capture a tuple as
  well.
- `CertaintyEquivalent.aggregate` and `aggregate_scaled` now receive `params` as a
  `frozendict`. A subclass that overrides either method annotates `params` as
  `frozendict[str, FloatND]` (or `Mapping[str, FloatND]`) and must not modify it.
- `SimulationResult.save` only writes. The result keeps its values, solution and
  regimes and stays usable after `save`. To free its device memory once it is saved,
  drop it with `del result`.
- The key of stored tuning settings lists the parameter leaves in sorted order of
  their names, so it no longer depends on the order in which the params were
  built. A stored entry whose leaf order was not already sorted is not found once
  and is tuned again.
- The durable fingerprint of a model that declares one of the fixed forms in
  `lcm.fixed_forms` changes, because those functions no longer carry a marker
  attribute. Rebuild results saved from such a model.
- A `Model` pickled by an earlier version of pylcm no longer restores. Build the
  model again with this version.
- The durable fingerprint of every model changes, because a regime's members are
  hashed under the name `members`. Rebuild results saved from any model.
- `DiscreteGrid` takes keyword arguments only. Write
  `DiscreteGrid(category_class=Health)` instead of `DiscreteGrid(Health)`; the
  positional form raises `TypeError`. The regime finder refuses it in model source
  too.
- `Model(initial_nodes=...)` takes `InitialNodes(by_age=...)`,
  `InitialNodes(by_period=...)`, or, in a model with an age clock, a bare mapping as
  the short form of `InitialNodes(by_age=...)`. The tuple or set of `(age, regime)`
  pairs is removed and raises `ModelInitializationError` naming these forms. Write
  `initial_nodes=((25, "single"), (25, "couple"))` as
  `initial_nodes={25: ("single", "couple")}`, one entry per age. A bare mapping now
  accepts a set of names as a value, and its errors are those of `InitialNodes`. The
  regime finder reads `initial_nodes` from model source as such a mapping.
- Three changes affect how much device memory a simulation needs. With the same
  budget, PyLCM may select a different chunk width. A run that previously fit
  can exceed the budget, and a run that exceeded it can now fit.
  - If a validated integer or floating-point JAX array already has the required
    dtype and placement, PyLCM reuses it. The budget counts the existing buffer
    once and no longer reserves space to upload another copy.
  - When a member’s rule updates a retained state, PyLCM now counts the memory
    for projecting the state and applying the update.
  - When the initial conditions omit a state, PyLCM sizes the missing column
    like the `age` column. It used to size it like the first other column
    supplied. The reservation increases if that column had smaller elements
    than `age` and decreases if it had larger elements.
- Simulation orders a period's regimes only by the gates that land in that period.
  An agent with no feasible action in a gated target acts in the gate's fallback in
  the same period. Earlier versions also counted gates landing in other periods: two
  gates that fall back to each other but land in different periods looked like a
  cycle, and, depending on the regime ids, such an agent was refused with
  `NoFeasibleActionError` ("the gated targets and fallbacks form a cycle"). Such an
  agent is now simulated, for every regime id order.
- `Model(...)` refuses gates whose targets and fallbacks form a cycle within one
  period, such as a gate into `a` that falls back to `b` and a gate into `b` that
  falls back to `a`, both landing at the same age; longer loops likewise. It raises
  `ModelInitializationError` naming every cycle, its regimes in regime-id order, and
  the ages at which it forms. Earlier versions simulated such a model, and whether an
  agent rerouted inside the cycle acted or was refused with `NoFeasibleActionError`
  depended on the regime ids. Give one of the gates a fallback outside the cycle or
  its own target. A second pass that would let such models simulate is tracked in
  #712. A gate that falls back to its own target is no cycle.

### The project's own lint rules check what they claim (development only)

- The hooks on annotations and immutability are now the ones shared across projects in
  `.ai-instructions/hooks`: `precise-annotations` (`PAN` codes) and `immutability`
  (`IMM` codes), which replaces `immutable-boundaries`. Their codes are numbered anew.
  The rules that only this project needs, a bare `str` where a domain alias exists and
  generics without type arguments, are in the `lcm-annotations` hook (`LCM` codes).
  Imports from typing modules inside a function, `functools.cached_property`,
  `ContextVar.set` and attribute writes at module level are no longer reported.
- `engine-mapping-annotations`: the `CheckedFrozenDict` exemption is pinned to its
  definition in `src/_lcm/typing.py`, not to its text, and annotations written into
  `__annotations__` through `dict(...)`, `.update` or `setattr` are checked.
- `mapping-order`: `enumerate(iterable=...)`, keyed `min`/`max`/`sorted` over a
  display that unpacks a mapping, and chained assignments of a view are reported; a set
  may fill a mapping only where no two elements write different values under one key
  (`MOR006`).
- `keyword-only-convention` gains `KWO005`: a `primary-argument` exemption is accepted
  only on a reviewed public loader (`lcm.persistence.load_snapshot`). Every other
  marked function, method and test double now takes keyword arguments only.

### The candidate certificate checks code, not digests (development only)

- The candidate certificate no longer stores a digest per callable or per module
  surface; `repin_corridors.py` is gone. What it certifies is the set of bodies its
  statement and declaration checks read, listed by family in
  `docs/development/certification.md`; everything else is covered by tests.
- A certified source's seal is the digest of its code, the parsed module without
  docstrings, so a comment, docstring or formatting edit leaves it unchanged. A changed
  seal means code in that file changed; `check_seals.py --fix` renews it.
- The fault-injection cases keep only the defects a statement or declaration check
  rejects; each runs with its file's seal renewed and must fail for the reason its name
  gives.

### Graph, regime-analysis and artifact functions take keyword arguments only

- `lcm.graphs.analyze_regime_structure`, `digraph`, `find_regimes` and `layout_curve`
  take the model as `model=`, for example `digraph(model=model, phase="solve")`.
- `lcm.regime_analysis.result_from_report` takes `report=`.
- `Regime.get_all_functions` takes `phase=`.
- An artifact store's `materialize` takes `ref=`, for example
  `solution.replay_artifacts.materialize(ref=ref, template=template)`.

### Public records type their frozen mappings as `frozendict`

- `InvalidValueFunctionError.diagnostics` and `Realisation.values` are typed as
  the `frozendict`s they already held. Code that only reads them is unaffected.
- `lcm.regime.decompose_functions` always returns a new `frozendict`. A mapping
  without a `CollectiveUtility` comes back with the same entries rather than as
  the object passed in.
- `lcm.graphs.find_regimes`, `lcm.graphs.layout_curve` and
  `LinearRegimeCostModel.as_recommendation` return frozen JSON trees: `frozendict`
  objects and `tuple` arrays. Reading and `json.dumps` work as before. Code that
  edits a report in place, or tests for `dict` or `list`, must work on a copy instead,
  for example `json.loads(json.dumps(report))`; `RegimeAnalysisResult.to_dict` still
  returns plain dicts.
- When several transitions keep a state of a regime, `find_regimes` names the one
  whose target state comes first in the target regime's `state_order`, then a
  transition before a joint transition, and so on in a fixed order of relation kinds.
  It used to name the first one it met, which for joint transitions followed the order
  in which they were written. The reason is part of the interface option id, so ids
  change for models with such ties. Stored finder declarations
  (`regime-declarations/v1`) must give each cell a `state_order`, and a graph passed to
  the finder as JSON must give each regime a `state_order`, an `action_order` and a
  `constraint_order` that place every state, action and constraint, global ones
  included. Where one is missing or leaves an entry out, the finder raises
  `DeclarationError` naming the regime and the entries; it used to sort them by name. A
  graph captured from a `Model` carries all three orders. A policy-query owner lists its
  states and actions in the regime's declared order, not by name. The finder numbers
  its relations in declared orders only: cells by date and regime id, gates by the
  regime id of their target, gate legs and composition-action destinations by the
  regime's member order. The order in which `gated_edges`, `legs` or `destinations`
  are written no longer changes a reason or an interface option id. Each relation of
  stored finder declarations must state its `phase` (`solve`, `simulation` or
  `both`); a relation without one raises `DeclarationError` naming it.
- `BaseInnovations`, `PhysicalValues`, `TimeVarying`, `CapturedPeriodReplay`,
  `PeriodCaptureRecord` and a literal `JointTransition.support` store a NumPy array as
  a read-only copy, even when the original array already refuses writes. A later
  write through a view created before write protection cannot change the record.
  Writing to the stored array raises `ValueError`. Code that changed a record
  through its array must build a new record. Fixed law parameters (`Normal`,
  `Discrete`, ...) were already stored as floats.

### The names and columns of a simulation result follow the declared order

- `SimulationResult.state_names` and `action_names`, and with them the state and
  action columns of `to_dataframe` and of the saved `simulated_data.arrow`, list the
  names as declared. They used to be sorted by name. Each regime lists the model-level
  names first and then its own, in `Regime.state_order` and `Regime.action_order`. The
  regimes are read in the order of their ids, which is the field order of
  `regime_id_class`, and a name that several regimes declare keeps the place of its
  first occurrence.
- The other columns stay where they were: `agent_id`, `period`, `stage`, `regime_name`,
  `own_member`, `value` and the `value_<member>` columns come before the states, and
  `nested_policy_fallback`, `age` and the additional targets come after the actions.
- The `edges` branch of `Model.get_params_template()` lists its sources and each
  source's targets in the order of the regime ids, a gate's routes in the source's
  member order, and a fallback's states in the reference regime's `state_order`. The
  targets, routes and states used to be sorted by name. The flat parameter order of the
  engine is unchanged.
- `available_targets` is still sorted by name, because a regime declares no order for
  its functions.
- `model.graph.pruned_edges` lists the removed targets of a source in the order of the
  regime ids, and `model.fixed_params[<shock group>]` lists the parameters bound from
  model level in the order `fixed_params` gives them. Both used to follow the
  iteration order of a set, which differs between two Python processes.
- Migration: select columns by name, not by position, and compare two frames by name
  when their models declare the same variables in different orders. A result saved
  before this change is refused (format version 2); simulate again.

### A kernel names the order of its programs; solvers hand over frozendicts

- A period kernel with several core programs implements `core_program_order()`,
  returning the tuple of its program names, each exactly once. Programs that do not
  read each other's internal outputs are planned and dispatched in that order; the
  order in which the `core_programs()` keys are written no longer means anything. A
  kernel with one program may omit `core_program_order()`.
- Every mapping a solver hands the engine is a `frozendict`: the fields of
  `SolutionKernels`, the graph `core_programs()` returns, what a core's argument
  builder returns and `CoreProgram.retained_artifact_payload_types`. The engine no
  longer copies other mappings into one; it refuses them. `PeriodCandidate.widths`
  is a `frozendict` too.
- A period kernel builds its programs' arguments from a `SolveBuildContext`, which
  requires the state-action space and the age axis. `CoreBuildContext` no longer has
  either field; an argument builder reads them through `solve_context(context)`, which
  refuses a forward-simulation context. `lcm.solvers` exports both and `TimeAxis`.
- `SOLVER_API_VERSION` is 6. Migration for custom solvers: add `core_program_order()`
  to every kernel with two or more programs, listing them in the order in which the
  `core_programs()` keys were written before, build the mappings above as
  `frozendict`s, construct a `SolveBuildContext` where a kernel built a
  `CoreBuildContext`, and read the state-action space and ages in an argument builder
  through `solve_context`.
- Solver API version 6 requires a floating-point JAX array for `KernelOutput.value` and
  a JAX array for every entry of `ActionOutput.actions`. Use `jax.numpy.array` for
  NumPy outputs and scalar actions. This applies to read-only NumPy arrays too.
- `SolverBuildContext.regimes_on_other_devices` is removed. The engine now plans a
  read of a value stored on other devices itself, so a solver only declares its reads
  and no longer needs to know which regimes run elsewhere. A custom solver that read
  the field drops that code.
- A `ConditionalAction`'s `active_when` reaches the model fingerprint by name: two
  declarations that list the same conditions in another order have the same
  fingerprint.
- A condition on an integer action compares integers, also where the listed value is
  written as a float. In single precision a neighbour that is not listed, such as
  `16777217`, used to satisfy a condition on `16777216.0`. The chosen action and the
  value can change.

### A shock group names the order of its shocks

- `ShockGroup` takes `order`, the tuple of its shock names. It is required with two or
  more shocks and must name each shock exactly once; a group with one shock may omit
  it. The base columns, the rows and columns of `correlation` and the column order of
  the node rule follow `order`. The order in which the `shocks` keys are written no
  longer means anything. `Product` rules stay keyed by name.
- Migration: add `order=(...)` to every group with two or more shocks, listing the
  shocks in the order in which the `shocks` keys were written before. That keeps the
  joint law, its correlation rows and its fingerprint unchanged.

### The regime order of the output follows the regime ids

- `Model` keeps its regimes in the field order of `regime_id_class`. `model.user_regimes`
  lists them in that order, whatever order the `regimes` mapping was written in.
- A regime evaluates and folds its target regimes in the order of their ids, where the
  previous release used the order of their names, and this alone can change a solved
  value in its last bit. In a DC-EGM model with taste shocks a few cells differ by one
  unit in the last place at float64, and the values equal the previous release's bit
  for bit when the regime ids are declared in the order of the names.
- When NB-EGM tries another input shape during a budgeted simulation, it releases
  the arrays from the failed attempt first. It reports a memory or planning error
  immediately, even with `probe_failure="assume_declared"`.
- Where several declarations are invalid at once, the error that is raised first, and
  the order of the lines of a combined message, no longer depend on the order in which
  a mapping was written.
- The categories of the `regime_name` column, and the order of the regimes in the
  simulation output, follow the ids of `regime_id_class`. They used to follow the order
  in which the `regimes` mapping was written.
- The member roles are numbered by regime id, and within a regime in the order of its
  members: the codes of `model.member_names_to_ids`, of the simulated `own_member`
  column and of `initial_conditions["own_member"]`, and the order of the `own_member`
  categories. They used to follow the order in which the `regimes` mapping was
  written.
- A saved solution lists its regimes in the order of their ids, and a model accepts a
  stored solution whose regimes it writes in another order. Two models that differed
  only in the written order of their regimes used to refuse each other's solutions.
- The leading axes of an `AdditiveShockTransition`'s averaged value follow the order
  in which the shock's signatures declare its conditioners, not the order in which the
  `conditioners` keys are written.
- The draws of several `JointTransition` kernels toward one target are ordered by the
  target's states: each kernel takes the place of its earliest output in the target's
  state order. The order in which the kernels are written in `joint_transitions` no
  longer means anything. Results of a model with several joint kernels toward one
  target can move in the last bits.
- With a `MonteCarlo` or `QuasiMonteCarlo` query, the shock groups that only the
  targets of a composition read take their columns of draws in the order of the regime
  ids of the regimes they land in, then in the order of each regime's `shocks`. They
  used to follow the order in which `destinations` was written. With `MonteCarlo` the
  distribution of the estimate is unchanged, but a fixed-seed estimate can change. With
  `QuasiMonteCarlo` a group can take another coordinate of the scrambled Sobol net, and
  the coordinates of a finite net are not interchangeable: with a fixed seed the
  estimate, and the sum over the nodes, can differ from the previous release. Compute
  saved estimates again. `Product` draws nothing and is unaffected.
- The probability mass of a regime transition is summed in value order, as the
  expected continuation value it divides already was under `GridSearch`. It used to be
  summed in the order of the target names. `FactoredGridSearch` now sums both the
  expected continuation value and the mass in value order; it used to sum them in the
  order of the targets. Under either solver, neither the regime ids nor the names reach
  the sum.
- For three or more targets, both solvers now keep a running sum of the rounding
  errors and add it back once. This recovers the small term in `-L + 0 + 1 + L`
  and improves the calculation of transition probabilities. Sums with one or
  two targets and sums containing an infinite value or NaN are unchanged.
- **Large gains and losses can still change the best action when they cancel.**
  The sum of the rounding errors can itself lose a small term. For example, in
  double precision, five weighted payoffs of `-2**110`, `2**110`, `-2**55`,
  `2**55` and `1` sum to one. The solver can compute zero and select a sure
  payoff of 0.5 instead. A scaled lottery can also lose a small payoff when it
  expresses all payoffs on the scale of the largest one. This can happen even
  when each payoff and probability is exactly representable. If your model
  combines such different scales, check the preferred action against a
  higher-precision calculation. See [#701](https://github.com/OpenSourceEconomics/pylcm/issues/701).
- `FactoredGridSearch` reduces the lottery of a nonlinear certainty equivalent as
  `GridSearch` does: it carries each node's probability with its own base-two scale and
  calls `aggregate_scaled`, not `aggregate`. It used to multiply the probabilities into
  one float, so a node whose probability lies below the smallest positive float (for
  example a probability of `2**-540` drawn twice at float64) was dropped: a large prize
  there was lost, and a `-inf` there no longer made the action worth `-inf`. Values
  change on purpose for such models, also for a `PowerMean`; a subclass of
  `LinearExpectation` with its own `aggregate_scaled` now gives what `GridSearch`
  gives.

### A collective regime names its member order

- `CollectiveUtility` takes `tie_order`, the tuple of its members. It is required with
  two or more members and must name each member exactly once; a regime with one member
  may omit it. The member axis of every published array and the tie rule of the
  members' joint choice follow `tie_order`. The order in which the `utilities` keys are
  written no longer means anything.
- `PCOnWeight` takes `increasing_favours`, the member whom an increasing node of the
  Pareto weight state favours, required exactly when `state` is given. `Transfer`
  takes the required `increasing_favours`, the member whom increasing candidate
  transfers favour. Each must name a member of the regime. Both directions used to
  favour the first `utilities` key.

### The simulation planner narrows the agent tile before the action product

- Under a device-memory budget without a pinned `axis_widths["agent"]`, a simulation
  whose whole population does not fit beside the whole action product first narrows the
  inner agent tile and keeps every other axis at its full extent, or at the width a pin
  or ceiling gives it. The tile is found by bisection over the powers of two from 64 up
  to the population, after the 64-agent tile is shown to fit. Only when the narrowest
  such tile is refused does the planner fall back to the conservative map that narrows
  the action product. Splitting agents adds no reduction, while a narrow action block
  reduces the product in many sequential blocks and loses the structure of the action
  grids, which can make a simulation several times slower.

### An argument naming another regime's state or action is refused

- An argument of a regime function, constraint, state law, joint transition, composition
  action function or regime law that names a state or action declared only by other
  regimes of the model became a free parameter without notice. It now raises
  `ModelInitializationError` at model creation, naming the regime, the function, the
  argument and the regimes that declare it, also when `fixed_params` supplies the name.
- The same holds for a Koopmans aggregator, a Pareto weight and the law of a shock group.
  A gate predicate and the projection of its fallback are evaluated on the states of the
  target. They may read these, and are refused if they name a state or action that only
  other regimes have. If the argument is meant as a parameter, give it another name.

### A refusal names every failure

- Refusals about shock declarations, shock parameters, tagged current-IID inputs and
  paths, `shock_paths` names, discrete initial-state codes, joint normal parameters,
  clipped grids read by endogenous-grid solvers, observed shock laws and missing
  gated-edge parameters now name every failing element in one error, in a fixed
  order, instead of only the first one found. A function that reads a continuous
  shock's `_code` is reported once per distinct set of codes it reads.
- The same holds for `InitialNodes` and `ByAge`/`ByPeriod` selectors, borrowing-bound
  and collective-utility collisions in a `Regime`, engine functions that replace a
  declared body, shock conditioning states and scalar law parameter ranks, policy
  lookups off the declared grid, sharded states a regime cannot carry, budgeted
  foreign solutions, artifact authority keys and containers, and NB-EGM liquid laws
  not written through savings. The error type is unchanged.

### Every entry of a mapping or tuple you pass is checked

- The type annotations of `Model`, `Regime`, the declaration classes, `solve`,
  `simulate`, `lookup_policy`, `to_dataframe` and `as_leaf` were enforced only for the
  first entry of a mapping and one entry of a tuple. A wrong entry elsewhere could pass
  unnoticed, as a `LinSpacedGrid` in `derived_categoricals` did, or fail later inside
  pylcm. Every entry is now checked when the object is created or the method is
  called. The error names the argument and the key or position, and has the type the
  entry point already raises, for example `RegimeInitializationError` for a `Regime`.
- `category_with` checks that every key of `columns` is a string and every value a
  NumPy array.
- Every target of a per-target `Transition.law`, also inside `Phased` and in each
  `ByAge` or `ByPeriod` case, must be a `StochasticTransition` or a function. The
  same rule applies to the default, both branches of `until` and every replacement
  returned by `with_mapped_laws`. Another value, such as
  `{"alive": survive, "dead": 0}`, is refused with `RegimeInitializationError` naming
  `law['dead']`; it used to fail later, in `Model`, with an internal type violation.
  Wherever an annotation reads `Phased[S, T]`, each phase's value is now checked
  against its own annotation.
- `JointTransition(support=...)` accepts a writable NumPy array again.
  Literal supports keep named tuples and copy NumPy arrays inside registered
  frozen dataclasses. Mutable records, mutable metadata and callbacks that replace
  frozen children now raise `RegimeInitializationError`. Use a named tuple or a
  frozen dataclass registered with JAX and keep labels immutable.
- `CompositeState.start_codes` is stored as a `frozendict`; a later change to the
  caller's mapping no longer reaches the declaration.
- `as_leaf` holds every entry to the leaf types of a parameter; a string or `None`,
  such as `as_leaf(data={"ok": 1.0, "bad": "typo"})`, is refused with
  `InvalidParamsError` naming `['bad']`. The check covers all sequences and
  the contents of nested parameter leaves.
- Parameter arrays must have boolean, integer or real floating-point dtype. Use
  scalar values in pandas Series cells. For grouped parameters, pass a tuple or
  dict to `as_leaf(data=...)`. Custom subclasses of parameter leaf wrappers now
  raise `InvalidParamsError` with the input path.
- `ConsumptionSavingsRegime` and `NestedConsumptionSavingsRegime` check every entry of
  their regime slots as `Regime` does, and any other subclass of `Regime` is checked
  when it is created.
- Each row of `characteristics(by_category=...)` must be a mapping with string keys. A
  row of pairs, which could drop a repeated key, is refused with
  `CategoricalDefinitionError` naming its category.
- `SolverExecutionCapabilities` accepts a tuple subclass, such as a `NamedTuple`, for
  its axis and program names again, and stores a plain tuple.
- `Model.lookup_policy` holds every entry of `states` and `action_grids` to its type
  before anything else runs; a Python list as an action grid is refused with
  `InvalidSimulationInputError` naming `action_grids['...']` instead of being
  converted. Each replacement grid must be a nonempty one-dimensional array.
  A NaN or infinite value in a continuous action grid is refused as off
  the grid, and every action grid off its grid is named in one refusal.
- `ShockGroup.transform` and `ShockGroup.realise` check every entry of `params` and
  `inputs` before converting any; a list-valued parameter is refused with
  `ShockDeclarationError` naming its key, whatever the order of the keys.
- A lazy artifact entry refuses a read-only view of a writable NumPy array. A later
  write to the underlying array would change the artifact.

### Fan, Seshadri and Taber (2024) and Hurst, Keys, Seru and Vavra (2016) as examples in two regime layouts

- `lcm_examples.fan_seshadri_taber_2024` implements the baseline life-cycle model of
  Fan, Seshadri and Taber (2024): human capital, labor supply, saving and the claim of
  Social Security, with taxes, the earnings test and the benefit formula. It declares
  the same primitives in two layouts: `create_split_model` gives each stage of the
  claim history its own regime, and `create_dense_model` keeps the history as a
  `claim_status` state of one regime. A test solves and simulates both on a small grid
  and checks that values, choices and simulated paths agree.
- `lcm_examples.hurst_keys_seru_vavra_2016` implements the life-cycle housing and
  mortgage model of Hurst, Keys, Seru and Vavra (2016): buying, keeping, refinancing or
  renting a house, voluntary equity and a locked mortgage rate under regional and
  individual earnings risk, with a pension and mortality in retirement. It declares the
  same primitives in two layouts: `create_split_model` gives working and retirement
  their own regimes, and `create_dense_model` keeps them as ages of one regime that
  carries both income states. A test solves and simulates both on a small grid and
  checks that values, choices and simulated paths agree.

### A law for a state that no regime carries is refused

- A `state_transitions` entry for a state that neither its own regime nor any of its
  target regimes carries was dropped without a word. It now raises
  `ModelInitializationError` that names the entry (`state_transitions['<state>']`), its regime and the
  targets that lack the state. The targets are the edges declared in
  `Model(edges=...)`, so a target that a probability fixed at zero removes still
  counts. A law for a state that some targets carry keeps its laws toward those
  targets, as before. A law for one of the regime's own states is still required,
  also where no target carries that state.

### A shock observed through a pass-through is refused by name

- A composition action that enters a pass-through and observes a shock drawn in a later
  stage raised an internal `ValueError` at build; it now raises
  `ModelInitializationError` that names the regime, the shock and the remedy.
- A composition action observes a shock its own regime does not draw only if a
  destination in the stage of the departure, the counterparty under `Consent` included,
  both draws and reads it. A read counts anywhere in that destination's `Regime`, also
  behind `Phased`, but not in its regime transition law alone; such a read raised the
  same internal `ValueError` and is now refused by name too.
- The checks of a regime's shock reads look behind `Phased` and into the laws of
  `ByAge` and `ByPeriod`: a read there of a continuous shock's `<name>_code` raises
  `ShockDeclarationError` as a direct read does.

### Documentation of a composition action into a later stage

- The user guide on periods states that a composition action into a later stage carries
  no commitment across the wait, that the limit of one change of composition holds
  within the step of departure only, and the three limits of such a composition action
  with their remedies. The ADRs and comments that said "at most once per period" are
  corrected.

### A composition action observes a shock its source draws and carries into a later stage

- A model with stages in which a source draws a shock, its composition action observes
  it, and its projection writes it into a state of a destination in a later stage of the
  period raised an internal `KeyError` in `solve`. It now solves and simulates, with the
  same value as the model without stages.

### Endogenous-grid solvers refuse a `LinearAggregator` subclass with its own `__call__`

- A subclass of `lcm.LinearAggregator` that defines its own `__call__` was solved by
  `EGM`, `DCEGM`, and by `NBEGM` and `NNBEGM` without a nonlinear certainty equivalent,
  as `W = utility + discount_factor * CE`, without an error. Building the model raises
  instead; solve such a regime with `GridSearch()`. The same holds for the model-level
  aggregator of a staged model in which a regime's edges land in its period at some ages
  and in the next period at others, and for a subclass of `lcm.CESAggregator` with its
  own `__call__` under `NBEGM` or `NNBEGM` with a nonlinear certainty equivalent, and for
  a subclass of `lcm.PowerMean` with its own `aggregate` or `aggregate_scaled` there. A
  subclass that inherits these methods is accepted as before.

### Every value array ends in a member axis

- Every regime is solved and simulated as a regime of its members. A regime declared
  with a plain utility function has one member, `"self"`. Every value array ends in a
  `member` axis in member order, of length one for such a regime:
  `solution.values[period][regime]`, `SolutionResult.value`, `value_array` and
  `value_frame` (dimension and column `member`, coordinate `"self"`), and the `value`,
  `Q`, `U` and `CE` of `Model.lookup_policy`. Index the last axis, or select
  `member="self"`, where code reads a value without it. The simulated frame has the
  column `value` for the member `"self"` and `value_<member>` for the members of a
  regime with several members.
- `Regime.members` is `("self",)` for a regime declared with a plain utility function.
  No attribute of `Regime` marks a regime with several members; compare
  `Regime.members`.
- Custom solvers: the value a kernel publishes always carries the trailing member axis,
  and `SolverBuildContext.members` names it. `SOLVER_API_VERSION` is 5.
- Formats move together: the saved-solution schema version is 4 and its format version
  4, the component-fragment format version is 3, the model-structure fingerprint tag is
  9 and the chunk-profile tag is 6. Debug snapshots, period captures and period archives
  record format version 2. Solutions, fragments, snapshots and captures written before
  are refused; solve or capture again. Model fingerprints and cached chunk profiles change.
- `SimulationResult.save` records a format version (2), and `SimulationResult.load` and
  `SimulationResult.load_solution` raise `IncompatibleSolutionError` for a directory
  saved without it or under another one; simulate again. The result's metadata records each regime's members as
  `regime_to_members`.
- Endogenous-grid solvers (`EGM`, `DCEGM`, `NBEGM`, `NEGM`, `NNBEGM`) take
  `koopmans_aggregator` and `certainty_equivalent` as one bare value: a slot keyed by
  member raises `RegimeInitializationError` when the regime is declared, also for a
  `CollectiveUtility` with one member.

### Collective rules carry the literature's names

The composition action and its rules carry the names of the literature on collective
models. `PCOnActions` is unilateral divorce with participation constraints on actions,
`PCOnWeight` unilateral divorce with participation constraints on the Pareto weight, and `MutualConsent` mutual consent divorce. `Consent`, formation by consent,
keeps its name. `Unilateral()` without arguments is `PCOnActions()`. An agent is one
person, followed through life. Saved solutions keep format version 4 and component
fragments keep format version 3.

| Old                                                          | New                                                           |
| ------------------------------------------------------------ | ------------------------------------------------------------- |
| `Exit`                                                       | `CompositionAction`                                           |
| `Regime(exit=...)`, `Regime.exit`                            | `Regime(composition_action=...)`, `Regime.composition_action` |
| `Exit(targets=...)`                                          | `CompositionAction(destinations=...)`                         |
| `ExitTarget`                                                 | `Destination`                                                 |
| `Unilateral()`                                               | `PCOnActions()`                                               |
| `Unilateral(compares="optimum")`                             | `PCOnWeight()`                                                |
| `Unilateral(renegotiate=Renegotiate(state=s))`               | `PCOnWeight(state=s)`                                         |
| `MutualConsent(settle=Settlement(...))`                      | `MutualConsent(transfer=Transfer(...))`                       |
| `MutualConsent(compares=...)`                                | removed                                                       |
| module `lcm.exits`                                           | module `lcm.composition_actions`                              |
| params key `"exit"`                                          | params key `"composition_action"`                             |
| `targets` inside the params key `"exit"`                     | `destinations` inside `"composition_action"`                  |
| `settle` inside the params key `"exit"`                      | `transfer` inside `"composition_action"`                      |
| `SimulationResult.n_subjects`, `ComponentJobPlan.n_subjects` | `SimulationResult.n_agents`, `ComponentJobPlan.n_agents`      |
| `SimulationResult(subject_batch_size=...)`                   | `SimulationResult(agent_batch_size=...)`                      |
| result-frame column `subject_id`                             | result-frame column `agent_id`                                |
| `ExecutionConfig(simulation_sharding="subjects")`            | `ExecutionConfig(simulation_sharding="agents")`               |
| `ExecutionConfig(axis_widths={"subject": ...})`              | `ExecutionConfig(axis_widths={"agent": ...})`                 |

### A composition action declares only what the members' rules define

- A formation by `Consent` pays nothing: a `CompositionAction` with a `Consent` rule
  whose destination declares a `utility_adjustment` is refused when it is declared.
- A composition action observes a shock group whole or not at all:
  `CompositionAction(observes=...)` that names some but not all shocks of one group
  raises `ShockDeclarationError` when the model is built, naming the group, the
  observed and the missing shocks.
- The law of a shock that a composition action observes and whose group the source
  draws too is the
  same at the source's state and at the landing state: it reads parameters and states
  that the projection returns unchanged. A law that reads a state the projection changes
  or is not proven to keep raises `ShockDeclarationError` when the model is built,
  naming the regimes, the group, the shock and the state; draw such a shock in the
  source and carry it as a state. A group only the destination draws has its law at the
  landing state and may read any state the projection sets.
- The utility a destination pays on leaving is the same in the solve and in the
  simulation, and so are a transfer's `default` and the composition action's
  `available`: one that reads, directly or through other functions, a function or law
  of motion declared `Phased` or a carried state raises `RegimeInitializationError`
  when the model is built, naming the regime, the destination and the name it reads.
- A `Phased` projection of a destination does not read the transfer of a
  `MutualConsent`: one that does raises `RegimeInitializationError` when the model is
  built, naming the regime, the destination and the transfer.
- `MutualConsent` requires a `transfer`.
- Under `MutualConsent` the rule's `tie` decides every comparison. It also decides
  whether the member who does not want to leave accepts a candidate transfer. Under
  `tie="stay"` that member accepts a candidate only where the value of its outside
  option is above its value of staying. A member indifferent at a candidate passes it
  over for the next one, and a member indifferent at the default does not want to
  leave there.
- A member whose destination has no feasible action at its landing state accepts every
  feasible stay action, whatever the rule's `tie`, also where its own value of staying
  is minus infinity. This holds under `PCOnActions`, under `PCOnWeight` with or without
  a `state`, and under `MutualConsent`.
- Where a separate objective (`Decoupled`) chooses, ties in the objective go to the
  members' stored values; the members' own objectives do not enter. When exactly one
  member has a positive Pareto weight, that member decides, and a tie goes to every
  other member's stored value in member order and then to the deciding member's; with
  several positive Pareto weights, to every member's stored value in member order. The
  solve and the simulation use the same order, without and with taste shocks; with
  taste shocks it picks the continuous actions within each discrete one. Actions that
  are still tied give every member the same value; the first of them in grid order is
  simulated, so the simulated action can depend on that order.

### Several decisions in one period

- `Model(stages=((stage_name, (regime_name, ...)), ...))` declares the decisions taken one
  after another within every period. Every regime is in exactly one stage; agents
  start in their regime's stage, an edge lands at its target's next occurrence, and the
  destination of a composition action lies in its own stage or a later stage of its
  period. A regime
  with one decision per period needs no regime of its own in the other stages: an edge
  reads its value at its next occurrence, and an agent has no row at a step it sits
  out. The stages of a period are linked without discounting; a source whose edges at
  one age both stay in its period and cross into the next one, and a regime whose edges
  land in its period that declares a Koopmans aggregator or uses an endogenous-grid
  solver, are refused. So is a composition action whose destination lies in an earlier
  stage, or one that observes a shock its destination draws later.
- A destination in a later stage is admitted only as one in the source's own stage is,
  solved by `GridSearch` over its whole action grid; one solved by an endogenous-grid
  solver is refused when the model is built.
- A later-stage destination can use the shocks it draws in its own utility and
  constraints.
- A later-stage destination with a composition action of its own is available wherever
  its value at the landing is finite, also where it has no feasible action and only its
  composition action is feasible. A member's value of the outside option was minus
  infinity there.
- An edge into a regime that sits out a stage is a shorthand with limits: a source's
  edges at one age either all stay in its period or all cross into the next one, a
  gated edge skips no stage, and an edge skips no stage of a regime with a continuous
  stochastic process. Where one of these refuses an edge, the error names the regime
  and the stage in which to declare its pass-through explicitly: a regime with the same
  states, no action, no utility and no shock; if its edges cross into the next period,
  its Koopmans aggregator is `LinearAggregator`.
- A regime in a model with stages may be declared without `utility` when, at every age,
  a regime linked to it within the period declares one; it has no utility flow. At an
  age at which its edges cross into the next period, that is a regime whose edges lead
  to it within the period, or whose composition action enters it from its own or an
  earlier stage, at every age. A terminal regime always declares its utility. A regime
  whose edges stay in its period and that declares a utility is refused if a regime it
  reaches within that period crosses into the next period under a Koopmans aggregator
  other than `LinearAggregator`, its own or the model's. A regime without utility whose
  edges cross into the next period under such an aggregator is refused too. Declare the
  period's utility in the regime whose edge crosses into the next period and carry
  earlier choices there as states. To declare an additive aggregator of your own, derive
  it from `LinearAggregator`; a subclass with its own `__call__` is solved with
  `GridSearch`. A regime with several members declares every member's utility.
- `period` and `age` are the period's in user functions, time-indexed parameters are
  indexed by period, and the simulated frame gains a `stage` column. A simulation that
  reaches a state without a feasible action names the period in its
  `NoFeasibleActionError`, not the step.
- `Model.lookup_policy` reads each target's value where its edge lands, as the solve
  and the simulation do. A composite state's start codes enter where its starting
  regime decides, and its member laws read the period of their stage. An `available`
  of a composition action that reads only `period` or `age` is decided at its own
  period, so the parameters of an available composition action stay in the template.
- A period is economic time and a step one stage of one period; every public name says
  which it holds. `Model.n_periods`, `SimulationResult.n_periods`,
  `InitialNodes(by_period=...)` and the `period=` of `Model.lookup_policy`,
  `Model.state_grid` and `Model.initial_state_bounds` are periods; the Model methods
  find the regime's step themselves. The solution, the raw simulation results and
  `Model.reachability` are keyed by step: the new `Model.n_steps` counts steps,
  `Model.step_of(period=..., regime_name=...)`, `Model.period_of_step(step=...)` and
  `Model.stage_of_step(step=...)` convert. Renamed to say step:
  `SolutionResult.value`, `value_array` and `value_frame` and `ValueStore.load_state`
  take `step=`; `SolutionMetadata.n_steps`; `ArtifactRef.step`;
  `ReplayModelContext.step`; `SimulationBuildContext.step` of the solver API;
  `PeriodCandidate.step`; `PeriodCapture.steps`;
  `SimulationResult.step_to_regime_to_V_arr`; `SolveSnapshot` and `SimulateSnapshot`
  `.step_to_regime_to_V_arr`; `ModelDeclarations.regimes_by_step`,
  `original_steps_by_regime`, `value_steps_by_regime` and `query_steps_by_phase`; the
  `step=` of `PhaseReachability.targets`, `has_edge` and `edge_status`, and
  `PhaseReachability.steps_for_edge`; the saved-solution keys `n_steps` and `step` and
  the component-fragment key `step`, within the format versions above. Shock paths have
  one column per step. Messages name the period and, with `stages`, the stage. Without
  `stages` a step is a period, so only the renamed keywords and attributes change.
- A model without `stages` has one stage per period; its programs, parameter templates,
  fingerprints and saved formats are those of a model without the argument.
- See
  [Several decisions in one period](docs/user_guide/period_time.md#several-decisions-in-one-period).

### `StateConditioned` conditions any law parameter of a CDF-binned process

- `StateConditioned` is accepted for `mu` and `sigma` of `NormalIIDProcess`, for `mu`,
  `rho` and `sigma` of `TauchenAR1Process` (also built by `on_nodes`), and for `mu`,
  `rho`, `p1`, `mu1`, `sigma1`, `mu2` and `sigma2` of `TauchenNormalMixtureAR1Process`.
  Several parameters of one process may be conditioned, on the same state and the same
  categories. Each category's law is validated as the unconditioned process is. `n_std`
  stays a scalar.
- The shared nodes run evenly from the lowest to the highest node of any category's own
  law. When one category's nodes span the rest, as with a conditioned `sigma` alone,
  they are that category's nodes, bitwise.
- Two processes that differ only in their conditioned values no longer compare as the
  same law.
- See
  [State-conditioned process parameters](docs/user_guide/continuous_stochastic_processes.md#state-conditioned-process-parameters).

### Every regime has members

- The parties of a regime whose values are tracked are its **members**; the word
  "stakeholder" is gone from the API. `Regime.members` is always a tuple: the
  members of a `CollectiveUtility`, in the order of its `tie_order`, and `("self",)` for a
  regime declared with a plain utility function. `Regime.stakeholders` is removed; read
  `Regime.members`.
- Renamed: `StakeholderRoute` to
  `MemberRoute`, its `target_stakeholder` to `target_member`, the `stakeholder` field of
  `ProjectedRegimeValue` to `member`,
  `Model.stakeholder_names_to_ids` to `Model.member_names_to_ids`, the initial condition
  and published column `own_stakeholder` to `own_member`, and the solver API's
  `AxisRole.STAKEHOLDER` (axis `"stakeholder"`) to `AxisRole.MEMBER` (axis `"member"`).
  Error messages and documentation say "member" throughout.
- `CollectiveUtility` refuses a member named `"self"`, which is reserved for the single
  member of a regime declared with a plain utility function.

### Taste shocks in a regime with one deciding member

- A regime with several members admits `taste_shocks=ExtremeValueTasteShocks()` when
  exactly one member has a positive Pareto weight. That member decides. Its value is
  its own smoothed expected maximum. Every other member's value is its mean action value
  under the deciding member's choice probabilities, at the deciding member's best
  continuous action. Simulation draws the deciding member's choice as the draw of a
  regime with one member. A `CollectiveUtility` with one member and Pareto weight 1
  gives the values and draws of a regime with one member.
- `Model.lookup_policy` on such a regime returns the deciding member's choice
  probabilities, the conditional continuous actions all members share, and every
  member's value.
- Constant Pareto weights with more than one positive entry are refused when the regime
  is constructed. A Pareto weight declared as a function is checked at every solve, at
  every cell. Another regime's composition action reads the members' values as this
  regime's solve publishes them, as its destination or as the counterparty of a
  `Consent`. Such a regime, when it observes current-period `shocks`, takes the deciding
  member's smoothed choice at each shock node and integrates every member's value over
  the nodes.
- A regime with taste shocks has no composition action of its own, under any rule and
  with any number of members: building such a model raises `RegimeInitializationError`.
  Drop `taste_shocks` on that regime, or declare the decision on the composition in a
  regime without taste shocks.
- A cell where every feasible alternative is worth minus infinity to the deciding member
  is worth minus infinity to every member and has no choice probabilities, also with a
  `Decoupled` aggregator. A simulation that reaches it raises `NoFeasibleActionError`,
  as at a cell without a feasible action, also when an agent arrives there by a
  composition action.
- A taste-shock `scale` that is NaN or infinite is refused with `InvalidParamsError`
  before the solve, like a scale that is not strictly positive.
- Values of regimes with several members and without taste shocks are unchanged.

### `ValueDependentConstraint` is removed

- `ValueDependentConstraint` is gone, and with it `Regime.value_constraints` and
  `Regime.same_period_refs`: no predicate reads a member's action value `Q_<s>` or
  another regime's value in the same period. A regime with several members that should
  not continue where a member is better off alone declares that as its
  `CompositionAction`. Its rule (`PCOnActions`, `PCOnWeight` or `MutualConsent`)
  compares each member's value of staying with the value of its outside option. A
  transition that depends only on the landing state is a `Gate`.
  `ProjectedRegimeValue` remains, as the fallback of a gate's route.
- Values, model fingerprints and saved results of models without a
  `ValueDependentConstraint` are unchanged.
- The `ReferenceChainSolve` benchmark is removed with the feature it measured.

### `ParticipationCheck` is removed

- `ParticipationCheck`, `ParticipationRead` and `Transition(participation=...)` are gone,
  with no replacement under those names. A decision on the composition that compares
  values is the `CompositionAction` of the regime that decides:
  - the decision to form a couple is the `CompositionAction` of the single's regime,
    with the couple's regime as its destination and
    `rule=Consent(counterparty=Counterparty(...))`: the single forms the couple when
    both she and the counterparty, read at her projected state, prefer the couple;
  - the decision to stay or to separate is the `CompositionAction` of the couple's
    regime, with `rule=PCOnActions(...)`, `rule=PCOnWeight(...)` or
    `rule=MutualConsent(...)`;
  - a change of composition that depends only on states, or on nothing, is a `Gate`.
- These checks cannot be written: a value compared with a threshold, a parameter or a
  third regime's value; a comparison between the members of one regime; and a read of
  next period's integrated value.
- `lcm_examples.collective_household` forms couples with `Consent` and separates them
  with the couple's `PCOnActions` rule; its values change. Values, model fingerprints
  and saved results of models without a participation check are unchanged. A saved solution
  that holds participation surfaces no longer loads; solve the model again.
- The `bench_collective_household` benchmarks measure the example in this form, so
  their history breaks here: earlier entries measured the participation-check form.

### A composition action lands under its destination grid's `off_grid` rule

- A state a `CompositionAction` projects follows its destination grid's `off_grid`
  rule, as a realised next state does, in the solve and in the simulation alike. Under
  `"clip_state"` the destination's problem is priced, and the member who leaves lands, at
  the state capped to the grid's outer nodes. Under `"raise"` a read the decision on the
  composition evaluates that lands outside the grid raises `OffGridStateError`, even
  where the members then stay. A read where the composition action is unavailable, or
  at a shock node of zero mass, does not raise. `"extrapolate"`, the default, and
  `"clip_lookup"` keep the projected state. This holds for every destination, a
  `Consent` counterparty, and the reads below a couple that a formation by consent
  forms.
- A composition action that projects onto a `"clip_state"` or `"raise"` grid whose
  points are supplied at run time is refused when the model is built.
- Values of models whose composition actions land only on `"extrapolate"` or
  `"clip_lookup"` grids are unchanged.

### A regime declares at most one composition action, with a built-in rule

- `Regime(composition_action=CompositionAction(...))` declares the one composition
  action of a regime. Its rule is one of `PCOnActions()`, `PCOnWeight()`,
  `MutualConsent(transfer=...)` and `Consent(counterparty=...)`. There are no custom
  rules.
- `CompositionAction(nodes=MonteCarlo(...))` or `QuasiMonteCarlo(...)` replaces, in the
  solve, every shock group of the decision on the composition that the regime's own
  stay problem does not read by `n` draws from its law at the current state, shared by
  every row of the groups the stay problem reads. The default `None` integrates over
  the full product. Simulation uses the realized shocks.

### `GridSearch(lottery_contraction=True)` contracts in composition actions and regimes with several members

- With the option on, the eligible draws are summed into the next-period value also in
  regimes with a composition action, which their composition and consent queries solve,
  and in regimes with several members, each member's value on its own. A query builds
  each table once per call, before its loops. Values agree with enumerating the draws
  to rounding: the tests bound the gap by 16 units in the last place at the largest
  value magnitude. Compile time and host memory can rise and device peak can fall. A
  query keeps the draws toward a regime whose `off_grid="raise"` landings it counts,
  and a draw whose probabilities read a current shock, which it binds per row after
  building its tables. A regime with a composition action, whose query reads its own
  kernel, keeps such a draw enumerated there too. With the option off, the default,
  every program is unchanged. See
  [Grid-search lottery contraction](docs/reference/solvers.md#grid-search-lottery-contraction).

### The regime finder keeps regimes with several members, composition actions and Pareto weights apart

- `find_regimes` pools a regime with several members only with regimes of the same
  members, and pools regimes only when their composition actions are equal (rule, tie,
  Pareto weight state, transfer, destinations with roles, observed shocks and
  availability). The normalized cells carry the members, the composition action's
  identity and the states that hold a Pareto weight. The independent source check
  verifies them and the cells' operators.
- Work and storage count one action value and one stored value per member, as the
  solve does.
- The state that holds the Pareto weight of a `PCOnWeight` is an ordinary, always-live
  state of its regime: it is never contracted, split into lanes or carried as a status.
- The independent source check binds each composition action's root relation as the
  regime declares it: the whole composition action as its one callback, in both phases,
  with no support claim. A report whose composition action does not read the states its
  availability reads fails the check.
- The independent layout check also derives what a layout result exports: the lane
  listing, and each block's periods, states with their grids, actions, excluded
  actions and fibres. A report that alters any of them fails the check, even when its
  prices are genuine; the order in which a block lists its fibres is free.
- The relation of a composition action records the shocks it observes. A layout search
  that would
  have to link two cells of one period inside one dense regime ends `UNRESOLVED` with a
  plain reason rather than an internal error. See
  [Check a regime graph](docs/user_guide/regime_checker.md#collective-models).

### Divorce rules compare at the actions or at the optimum; mutual consent shifts a transfer

- Each rule says where each member's value of staying meets the value of its outside
  option. `PCOnActions` (unilateral divorce with participation constraints on actions)
  compares at every stay action. `PCOnWeight` (unilateral divorce with
  participation constraints on the Pareto weight) compares only at the members'
  unconstrained optimum; without a `state` the members separate when any member
  refuses there. `MutualConsent` (mutual consent divorce) always compares at the
  optimum, through its transfer.
- `MutualConsent(transfer=Transfer(name=..., candidates=..., default=...))` shifts a
  division read by the destinations' projections and utility adjustments before the
  pair decides. When exactly one member wants to leave at the default, the pair
  separates at the candidate nearest the default on the other member's side that this
  member accepts, if the member who wants to leave still gains there, and stays
  otherwise. Two members only. See
  [Composition actions](docs/reference/model_and_regime.md#api-current-exits).

### A source with one member enters a regime with several members in a declared role

- `Transition(roles={"couple": "f"})` declares that a row a transition takes from a
  source with one member into the regime `couple`, which has several members, continues
  there as its member `f`. It replaces the hand-written always-open `Gate` with a
  never-taken fallback, solves and simulates identically to it, and refuses a landing
  without a feasible action with `NoFeasibleActionError`, as a plain edge does. A role
  on a target with one member, an unknown role, a role on a source with several
  members, a role on a target the transition never
  reaches, and a role beside a gate on the same target raise
  `ModelInitializationError`. See
  [Regime transitions](docs/reference/transitions.md#api-regime-transitions).
- Two routes of one gate may share a fallback regime when, in each phase, they name the
  same member and the same parameter-free projection function per state, so both
  write the same row; any other sharing is refused as before, the message now naming a
  parameter where only that stands in the way.

### Regimes without a grid of their own solve on several devices

- A grid-search regime with no state or action to stream, which reads the value of a
  regime placed on other devices, moves that value onto its own devices as a streamed
  regime does, instead of failing with incompatible devices. One-device solves are
  unchanged.

### A composition action reads the destination's value without the composition action

- An agent decides on its composition at most once per step. A composition action that
  needs no consent reads its same-stage destination's value without the composition
  action at the landing state. A `Consent` counterparty reads its regime's value without
  the composition action. A formed couple applies its own rule for staying. The values
  of the outside option that this rule compares are again values without the
  composition action. Two regimes may each be the other's destination, and no regime is
  needed only to be read.
- In a solve, a read of the value of the outside option that the build proves to land
  on the destination's grid takes the destination's value without the composition action
  from a table the reader fills once per period. Any other read is evaluated at its exact point. See
  [Composition actions](docs/reference/model_and_regime.md#api-current-exits).
- A composition action whose destination prunes a model-level state builds: the
  projection onto that state is dropped, as a law of motion toward that regime is.
- A composition action whose reader or destination shards a state that keeps its value
  over time solves on several devices, with stored and with point reads, as on one
  device. In a period with a composition action each of the reader's devices computes
  the whole grid of that state and holds every next-period value that carries it
  whole, then keeps its own slice of the reader's value. Other periods compute only
  each device's slice.
- A budgeted simulation of a regime with a composition action and a gated edge builds
  when the gate's fallback regime declares its states in an order other than the sorted
  one.
- When the `available` of a composition action reads only discrete shocks of one group
  that the stay problem ignores, the solve evaluates that group's nodes where the
  composition action is available and one more node that carries the mass of all the
  others at the value of staying, instead of every node. Values agree with the full
  enumeration to rounding; simulation is unchanged.
- Within one step, a rule for staying that is read through another regime's value of
  staying reads only values without the composition action; a longer chain is refused.
  No shipped model has one.

### Participation constraints on a discrete Pareto weight

- `PCOnWeight(state="mu")` holds the Pareto weight in an ordered discrete state. Where
  a member refuses at the optimum, the Pareto weight moves toward the refusing member
  and stops at the first node where both members consent. The members separate when
  the other member refuses there or the path reaches the edge of the grid. The selected
  node, the action and the members' values travel together through solve and
  simulation. Continuing state laws use `fixed_transition`. Continuous indifference and
  unrouted policy lookup are not supported.
- The policy at the outside option of a composition action may carry a gated
  continuation in a later period, including a target that only a policy query uses.
  Its open value components and projected personal fallbacks keep the gate's pointwise
  landing convention.

### Validated configuration records

- The envelope configurations, `DCEGM`'s `refined_grid_factor` and
  `n_constrained_points`, `AdaptiveOuterMesh`, `UniformObservedFixedCost`,
  `WidthSearchPolicy` and `ExecutionConfig` validate every field, and every entry of
  every mapping or tuple field, when they are constructed. PyLCM now depends on
  Pydantic 2.
- A floating option accepts a Python `int` and stores it as a `float`:
  `FUESEnvelope(jump_thresh=2).jump_thresh` is `2.0`, and
  `ExecutionConfig(device_memory_headroom_fraction=0)` is accepted as `0.0`. Booleans,
  strings, NumPy scalars, `Decimal` and `Fraction` are refused; counts accept an exact
  `int` only.
- Invalid field data of `WidthSearchPolicy` and `ExecutionConfig` raises `ValueError`,
  naming each failing field path, in place of a mix of `TypeError`, `ValueError` and
  beartype violations. Invalid data of the envelope, outer-mesh and fixed-cost records
  raises `RegimeInitializationError`. Positional, missing and unexpected arguments
  still raise `TypeError`.

### Process laws are floats

- Every process-law value is a float, however it is written: a stochastic process's
  `mu`, `sigma`, `rho`, `n_std`, `start`/`stop` and mixture parameters,
  `JointNormalIIDProcess`'s `mean`, `cov` and `n_std`, and the values of
  `StateConditioned.by`. An `int` is accepted and stored as a Python `float`, so
  `NormalIIDProcess(mu=1, ...)` and `NormalIIDProcess(mu=1.0, ...)` declare one law,
  with one set of nodes and transition rows. A Boolean is refused with
  `GridInitializationError`.
- The same holds for a law fixed through `Model(fixed_params=...)` and for a
  shock-group coefficient or correlation, fixed or supplied at runtime: an integer
  becomes a float before any integer range check, so `mu=2**31` is a valid law.
- A model whose law was written with integers has the semantic fingerprint of its
  float twin. Solutions saved with an earlier version from such a model do not load;
  solve again.
- `StateConditioned.by` is stored as a read-only mapping of floats; a later change to
  the caller's mapping does not reach it. It pickles through its constructor.

### A parameter's kind follows the slot that reads it

- A params slot read as a float takes an integer value as a float: a library
  coefficient (`discount_factor`, a Koopmans or certainty-equivalent coefficient, a
  taste-shock `scale`, a runtime process law or grid point) and a callback argument
  annotated `float` or with a float array alias such as `ScalarFloat`. This holds for
  ordinary, edge, composition-action and shock-callback parameters, fixed or supplied
  at runtime, and
  for each entry of a `TimeVarying` series. A slot read as an integer, or not
  annotated, keeps the value's kind, and a Boolean always stays Boolean.
- A model that fixes such a slot to an integer has the fingerprint of its float twin,
  which differs from the one an earlier version gave it; solve again.
- One parameter read as a float by one function and as an integer by another raises
  `ModelInitializationError`; give the two readings distinct names. The same Python
  object may feed a float slot and an integer slot; each slot gets its own cast.

### What a user function returns

- A user function may return a Python scalar where an array is read, and an integer
  where a float is read: a utility `return 0`, a transition probability `return 1`, a
  constraint `return True`. The value is converted where the engine receives it, at the
  model's precision.
- Each role's returned dtype is checked when the function is first evaluated in
  `solve()`, and a mismatch raises the new `InvalidFunctionOutputError`, naming the
  function:
  - constraints, gates and the `available` of a composition action return a Boolean.
    An integer `0`/`1`, which gates accepted before, is refused; write the comparison,
    e.g.
    `work == 1`;
  - laws of discrete states, deterministic regime selectors and projections onto a
    discrete state return an integer code, or a Boolean for the codes 0 and 1. A float
    is refused rather than truncated onto a code;
  - utilities, laws of continuous states, transition probabilities, joint-transition
    weights and outputs, the utility adjustments of destinations and borrowing bounds
    return a number.
    A Boolean is refused.
- An integer code of any width or signedness, and an integer a law returns for an
  integer value grid, is converted to `int32` where the engine receives it, at both
  precisions. Values outside the `int32` range are outside the contract and wrap;
  declared codes and grid values are already confined to it.
- A `ByAge` or per-period law is checked case by case, each by the role of the function
  that wrote it, before the cases are combined.
- A parameter read by an edge law takes its numeric role from the laws that are live at
  some age; a declaration no age uses does not change it.
- See [What a function returns](docs/reference/model_and_regime.md#api-function-returns).

### Grid bounds and counts are host numbers

- A continuous grid stores `start` and `stop` as Python `float`s and `n_points` and
  `points_per_segment` as Python `int`s. An `int` bound is converted. A JAX scalar
  bound, and a JAX array as a count, are refused with `GridInitializationError`.
  `dataclasses.replace`, equality and pickling work on the stored values.
- The semantic fingerprint of every model with a linearly, log- or piecewise-spaced grid
  changes, as do those of models with a constant regime law, a deterministic regime
  selector or a stochastic transition. Solutions saved with an
  earlier version do not load; solve again.
- An error or log message prints an age as an integer when it is whole and with two
  decimals otherwise, e.g. `age 25` and `age 25.33`.
- A `ConditionalAction` condition is stored in one numeric kind: as floats if any listed
  value is a float, otherwise as integers.

### Derivatives with respect to model parameters are no longer supported

Gradients of simulated statistics are not meaningful in models with discrete choices,
so the custom derivative rules that existed only for them are removed. Values are
unchanged. The solvers keep the derivative rules they use themselves.

- `TauchenAR1Process.on_nodes(transition_rule="density")` rows, the mixture quantile,
  the certainty-equivalent power means and the Epstein–Zin continuation mean no longer
  carry a custom derivative rule.
- The zero-safe weighted reductions, the balanced and scaled-down products and the hard
  maximum work on the bit pattern of their operands, where plain automatic
  differentiation would return zero. Differentiating through them raises the new
  `lcm.exceptions.UnsupportedDifferentiationError`.
- The native exact-affine reads and query winners carry no derivative rule;
  differentiating through them raises.
- The implicit derivative of a continuous outer optimum
  (`_lcm.optimization.implicit_outer_derivative`) and its Mahler–Yum pilot
  (`lcm_examples.mahler_yum_2024.implicit_pilot`) are removed.
- Semantic fingerprints change for every model; solutions saved with an earlier version
  do not load.

### Public grid, process and condition classes live in `lcm`

- The grids (`LinSpacedGrid`, `LogSpacedGrid`, `IrregSpacedGrid`,
  `PiecewiseLinSpacedGrid`, `PiecewiseLogSpacedGrid`, `GridBreakpoint`, `DiscreteGrid`,
  `ConditionalAction`) are defined in `lcm.grids`, the stochastic processes in
  `lcm.processes`, and `Ref` and `Condition` in `lcm.condition`. `StateConditioned` is
  defined in `lcm.state_conditioned` and re-exported from `lcm.processes`. The engine
  modules under `_lcm` no longer export these classes; import them from `lcm`.
- A class's module path enters the fingerprint of every solution whose model uses it,
  so a solution saved with an earlier version cannot be loaded against a model built
  with this one. Solve again.
- A grid's `start`, `stop` and breakpoint values are converted to `float` at
  construction.
- A number compared with a `ref(...)` is stored as a `float` and a flag as a `bool`, so
  `ref("x") <= 1` and `ref("x") <= 1.0` declare the same condition and both render as
  `x <= 1.0`. An integer literal now works as a case threshold.
- The engine's internal functions check their annotations without the numeric tower: an
  `int` reaching a parameter the engine declares as `float` is an internal error. The
  public `lcm` package keeps the tower, so a public `float` parameter still admits an
  `int`.

### Value storage

- `ExecutionConfig(value_storage=...)` says where a solve keeps solved values once no
  period still to be solved reads them: `"device"` (the default, unchanged), `"host"`
  (pinned host memory, at most three periods' values on the device) or a directory (one
  archive per solve on disk, in the `SolutionResult.save` format). EGM-family simulation
  policies take the same path. Values, policies, reads and simulated panels are bitwise
  those of `"device"`; storage does not reorder the action grid. The budget planner
  counts only the periods on the device, and a refusal caused by stored values names `value_storage`.
- A NaN in the value function is diagnosed at the end of its period, while the values are
  still on the device; the solve no longer reads values back after the loop to report it.
- Off the device, a simulation of several agent chunks runs period by period: each
  period's values and policies are copied once for every chunk, and the next period's
  declared reads are copied while the current period runs. Block-major solves accept
  `"host"` and a directory. A failed copy or write raises the
  new `ValueStorageError`, naming the period, the regime and the target.

### Discrete state transition targets

- A simple discrete-state law is checked against the target regimes retained by its
  solve or simulate graph. A regime outside those targets no longer causes a
  category mismatch. Per-target laws remain explicit mappings, and a simple law
  still cannot cross different category sets on a retained edge.

### Named current shocks, composition actions and addressed draws

- Current IID shocks are declared once, as `ShockGroup`s in `Model(shocks=...)`, and
  each regime that reads a group lists it in `Regime(shocks=...)`. A function reads the
  physical realization by the shock's name; no state grid or stored value axis is
  added. See [IID shock declarations](docs/reference/shocks.md).
- Reading `<shock>_code` of a continuous shock in a `shocks=` group raises
  `ShockDeclarationError`: a physical draw has no quadrature-node position. Category
  codes of `Discrete` shocks stay readable.
- Node rules are `Product`, `MonteCarlo`, `QuasiMonteCarlo` and `UserNodes`; thin a
  group of several shocks with `QuasiMonteCarlo`. `UserNodes` with a negative weight
  raises `ShockDeclarationError` when it is declared.
- `Regime(composition_action=CompositionAction(...))` declares the decision on the
  composition in the current period, before the action. It has one `Destination` per
  member and a `PCOnActions(tie=...)`, `PCOnWeight(tie=...)`, `MutualConsent(tie=...)`
  or `Consent` rule. `tie` says what a member indifferent between staying and leaving
  does: `"stay"` (default) or `"leave"`. Its parameters live under
  `composition_action`. With runtime checks on, a NaN objective of the members at a
  feasible action fails the solve; see
  [Composition actions](docs/reference/model_and_regime.md#api-current-exits).
- `simulate(shock_paths=...)` and tagged entries in mapping-form `initial_conditions`
  override current shocks: `BaseInnovations(values=...)` supplies innovations
  transformed through the current law, `PhysicalValues(values=...)` supplies physical
  realizations. A path supersedes the entry value. See
  [Typed draw inputs](docs/reference/shocks.md#typed-draw-inputs).
- Simulated panels change once. Every draw is addressed by the seed, the agent's
  original row in the initial conditions, the period, and the shock's name and
  component (address version `pylcm.random.v1`). Draws no longer depend on the regime
  path, other shocks, group membership or taste-shock toggles, and one seed gives the
  same base draws across parameter values. Reordering initial-condition rows changes
  which draws an agent receives.

### Post-decision shocks are simulated with continuous draws

- Post-decision shocks are simulated with continuous draws by default; panels change. A
  shock read only as `next_<shock>` is still integrated over its nodes in the solve, but
  simulation now draws it from its law. A `Model(shocks=...)` group always draws
  continuously; an IID process state integrated out this way honours its
  `simulated_draws`, whose default is `"continuous"`, and `simulated_draws="nodes"`
  keeps the node lottery. Process states that carry an axis are unchanged. `NNBEGM` regimes
  now integrate such a shock out as well, instead of keeping a node axis along which the
  value was constant; their solve is cheaper and `repr(model)` lists the shock under
  `integrated=`.

### `simulate_draws` is renamed `simulated_draws`

- Breaking API: the process keyword `simulate_draws=` is now `simulated_draws=`, on
  every IID and AR(1) process and on `TauchenAR1Process.on_nodes`. The values stay
  `"continuous"` and `"nodes"`. Passing the old keyword raises `TypeError`.

### Folded-IID machinery removed

- `lcm.solvers.SolverBuildContext.fold_state_names` is removed. No declaration could
  set it since `fold=` was removed, so it was always empty. A custom solver that read it
  must drop the read.

### EGM regimes refuse fixed-node processes entering utility

- An endogenous-grid regime (`DCEGM`, `NBEGM`, `NEGM`, `NNBEGM`) whose `utility` reads
  a process state (IID or AR(1), such as Tauchen, Rouwenhorst or `on_nodes`) or a
  `shocks=` draw other than through its resources function now raises
  `ModelInitializationError` at `Model(...)`, unless the process state is declared with
  `simulated_draws="nodes"`. Simulation used to blend the bracketing node policies for a
  draw between nodes, an approximation for a process that changes preferences; node
  draws read one node row exactly. Move the process into resources or solve the regime
  with `GridSearch`. Otherwise, declare a process state with `simulated_draws="nodes"`;
  a `shocks=` group has no draw mode of its own, so declare its shock as an IID process
  state with `simulated_draws="nodes"`. See
  [DC-EGM](docs/reference/solvers.md#api-dcegm).

### Dissolution-flag artifact key removed

- `lcm.solver_api.DISSOLUTION_FLAG` and `lcm.solvers.DISSOLUTION_FLAG` are removed, and
  the type id `pylcm.collective.dissolution_flag` is no longer reserved. A collective
  kernel no longer emits the flag on its solve-time channel; simulation recomputes an
  empty feasible set at the realised state. External solvers that imported the key or
  published under it must drop it.

### Consent pricing evaluates observed destination rows once

- A composition action that observes every shock of a destination's group prices that
  group's rows from one representative, and query cells and information rows run as
  batched lanes. Values are unchanged up to floating-point vectorization. Partly
  observed groups keep their rows. Model build refuses an observed continuous caller
  law whose spread can vanish at the caller but not at the destination; see
  [Composition actions](docs/reference/model_and_regime.md#api-current-exits).

### Shock timing is read off the model

- Every stochastic process follows one rule. Reading `x` in a model function reads this
  period's realization, known at the choice; reading `next_x` reads the draw after the
  choice, which the solve integrates in the continuation. AR(1) and Markov states
  already behaved this way.
- A `ShockGroup` listed in `Regime(shocks=...)`, or an IID process declared as a state,
  carries an axis only when some function of the regime reads its current value. A
  shock read only as `next_x` by state transitions has no axis: the solve integrates
  the transitions over its nodes and weights, and simulation draws it from its
  continuous law. An initial value supplied for such a state is dropped.
- Utility and constraints reading `next_x` are refused at model build. A group read both
  as `x` and as `next_x` in one regime is refused; declare the shock as an IID process
  state to carry the realization into the next period.
- `repr(model)` lists, per regime, which shocks carry an axis and which are integrated
  out.
- The `fold=` argument of IID processes is removed and raises `TypeError`. Drop
  `fold=`.

### Gates route on states only

- Value-reading gates, `Gate.references` and the dissolution-flag artifact are
  removed. State-only gate routing keeps its behavior.
- A `Gate` predicate naming `V_target`, `V_target_<s>` or `D_target` raises the new
  `lcm.exceptions.GateReadsValueError` when the gate is declared, and
  `Gate(references=...)` raises `TypeError`. Declare a value comparison made in the
  current period as a `CompositionAction` in `Regime(composition_action=...)`.
- `solve()` no longer publishes a `DISSOLUTION_FLAG` replay artifact, and
  `simulate(solution=...)` reads none. A row of a regime with several members that
  lands in a gated target cell where no action is feasible takes its route's fallback.

### MSS upper envelope removed

- `MSSEnvelope` is no longer part of `lcm.solvers`: a timing study found it dominated
  by `ExactEnvelope`. Select `SegmentEnvelope` (the default), `ExactEnvelope`,
  `FUESEnvelope`, `RFCEnvelope` or `LTMEnvelope` instead.

### Native current-IID EGM route removed

- Named current-IID shocks in `DCEGM`, `NBEGM`, `NEGM` and `NNBEGM` regimes are solved
  only on the node-state axis. The native route that solved them without it (Case-R
  resources rows and banks, Case-U candidate reconstruction and the projected
  continuation) is removed, together with its environment switch.
- `DCEGM(current_iid_projection_capacity=...)` is removed; it sized only the native
  route's projected continuation.

### Stochastic-volatility example

- The shipped example now declares current Normal income with positive base
  Gauss-Hermite quadrature. An explicit `lagged_uncertainty` state preserves the
  original law: next period's income scale depends on this period's uncertainty.
  Initial callers declare both uncertainty states and tag known income with
  `PhysicalValues`; income remains observed before consumption. Current policy
  pricing replaces the former physical income-grid interpolation, so old finite-grid
  values and seeded records are historical evidence rather than new-route baselines.

### Age-specialized grids

- `AgeSpecializedGrid(build=...)` no longer requires `signature`. Without it, ages
  share one compiled program exactly when the grids `build(age)` returns have the same
  class, node dtype and node bytes. An explicit `signature` still works and may be
  coarser. `AgeSpecializedFunction` still requires `signature`.

### Reachable discrete states

- `Model(composite_states={"history": CompositeState(members=..., start_codes=...)})`
  replaces the axes of deterministic discrete member states by one generated discrete
  state over the member tuples reachable from the start codes, so the value function is
  solved and stored on those tuples only. User functions keep reading the members, and
  initial conditions name them. A generated constraint, `<name>_is_reachable`, makes each
  tuple infeasible at the periods it cannot be reached in.
- Member laws must be deterministic and read only discrete variables, the period, the
  age and fixed parameters; a stochastic or phase-specific member law, a law reading
  anything else, a member held on different grids, a member declared by its values,
  and a member law reading a variable declared by its values are refused by name.

### Conditional continuous actions

- `ConditionalAction(grid=..., active_when=..., inactive_value=...)` declares a
  continuous action that is active only where named discrete actions of the regime take
  listed values, and takes a node of its grid everywhere else. It is enforced as the
  equivalent pin constraint, so results equal those of the hand-written constraint.

### Categories with characteristics

- `characteristics(category_class=..., by_category=...)` checks a table that lists
  every category's `int`, `bool` or finite, float32-range `float` characteristics against a categorical class and
  returns read-only arrays indexed by code. `category_with(columns, **characteristics)`
  maps only bool or signed-integer identifying columns back to a category code under `jit` and
  `vmap`, returning the int32 minimum where no category matches. A new user-guide page shows how to declare,
  publish and read such characteristics.

### Discrete grids with numeric values

- A deterministic law of a discrete state that leaves its grid at a cell where some
  choice is feasible raises `InvalidStateTransitionError` before the solve, naming the
  regime, period, law and cell; cells where no choice is feasible never count.
  `Model.validate_transitions` runs this check too. Feasibility here is the ordinary
  constraints, in both phases.
- Behavior change: with `runtime_checks=False`, reading the value function at a code
  outside `0..n-1` gives NaN instead of the value at the nearest end node. This holds
  for category grids as well, which used to clamp silently. An integer value grid has
  no NaN, so a user function reading such a state receives `MISSING_CAT_CODE`, the
  int32 minimum, while the value function there is still NaN.
- `DiscreteGrid(values=jnp.array([0, 20, 40]))` declares a discrete variable by its
  numbers instead of a category class. `values` is a one-dimensional NumPy or JAX
  array of integer or floating dtype; lists, tuples and ranges are refused. Values are
  strictly ascending and finite, integers are stored as int32 and floats at the
  canonical float dtype. Codes stay `0..n-1`;
  `categories` holds the `repr` of each value.
- A user function may read `<name>_code` for any discrete variable `<name>`, state or
  action, in functions, constraints, state transitions and regime-transition laws. For
  a value grid `<name>` is the value (pandas: the category) and `<name>_code` the int32
  position (pandas: the code); for a category class both are the code. A parameter
  array indexed by `<name>_code` takes a `pd.Series` whose level is named `<name>` and
  labelled by the values or category labels, aligned to grid order in any written
  order. Indexing an array by the value of a value grid (`table[experience]`) is
  refused at model build, naming `experience_code` as the fix, and a state, action,
  function or constraint named `<name>_code` for a discrete `<name>` is refused as a
  name collision.
- `IrregSpacedGrid(points=...)` and `TauchenAR1Process.on_nodes(nodes=...)` take only
  a one-dimensional NumPy or JAX array of integer or floating dtype, as
  `DiscreteGrid(values=...)` does; `on_nodes` now accepts arrays, and a list, tuple or
  range is refused with an error that shows the array spelling.
- A float matches a node exactly unless the grid declares an absolute `tolerance`,
  which must lie below half the smallest gap between values; integer grids take
  integers and match them exactly. `grid.encode` maps values to codes (off-grid values
  get the missing-category code), `grid.decode` maps codes to values (an off-grid code
  reads NaN on a float grid), and `grid.nearest` snaps a float to its closest node.
- User functions of a model receive the values of its value grids, and a deterministic
  law of a value-grid state returns a value, which becomes the code of its node. A
  stochastic law reads values and still returns probabilities in the order of
  `values`. Integer values arrive as int32, as codes do. A variable declared with values
  must carry the same values and tolerance in every regime. Regime transition laws,
  gates and their projections, regimes with several members (member utilities and Pareto
  weights), joint transitions
  and carried-state imputations read values too; a projection, a joint output and an
  imputation of a value-grid state return a value. A `functools.partial` reading a
  value grid asks only for the arguments it leaves free. Condition constraints that
  read a value grid, and age-specialized functions, constraints and imputations in a
  regime with value grids, are refused; this includes `Phased` function
  declarations and model-level derived value grids.
- A float value grid holds its values at the precision of the model that uses it,
  so a grid built before x64 is enabled holds float64 values in a float64 model.
  Values that collide at that precision raise when the model is built.
- Breaking: `use_labels` is renamed `use_categorical_codes`, with the opposite meaning,
  in `SimulationResult.to_dataframe`, `SolutionResult.value_array` and
  `SolutionResult.value_frame`; `SimulationResult.save` takes
  `df_use_categorical_codes`. The default `False` keeps categorical columns and
  coordinates; `True` gives integer codes. There is no alias for the old name.
- Behavior change: the user-facing boundaries speak a value grid's values instead of its
  codes. `to_dataframe` gives an ordered numeric Categorical over all of the grid's
  values (cast with `.astype(float)` for arithmetic). Initial conditions, as a mapping or
  a frame, take the values, as numbers or as such a Categorical, whose categories must
  be exactly the grid's values in order; integers match exactly, floats within the
  grid's tolerance, and anything else raises naming the value. A `pd.Series` level in
  `params` takes the values as labels and refuses string spellings. `lookup_policy`
  reads states and `action_grids` in values and returns a value-grid action as an array
  of its values. `value_array` and `value_frame` use the values as coordinates.
  `use_categorical_codes=True` on `solve`, `simulate`, `validate_transitions`,
  `validate_initial_conditions`, `initial_conditions_feasibility` and `lookup_policy`
  switches these inputs and outputs to integer codes, for category-class grids as well.
  `shock_paths` keeps category codes for every discrete state, so a path replays exactly.
  A mapping of initial conditions also accepts pandas Series, and Categoricals for value
  grids.

### Time-inconsistent agents with `Decoupled`

- `Regime(koopmans_aggregator=lcm.Decoupled(objective=..., value=...))` chooses actions
  with `objective(utility, CE, ...)` and stores `value(utility, CE, ...)` at the chosen
  action. `objective` may be `Phased`, so the solve and simulation choose differently;
  with `u + β̃δ·CE` in the solve, `u + βδ·CE` in simulation and `value = u + δ·CE` this
  covers the naive, sophisticated and partially naive beta-delta agents. With
  `ExtremeValueTasteShocks` the objective sets the choice probabilities and the stored
  value is the expected `value` at the noisy choice, including the chosen action's shock.
  Both functions read parameters from
  the `koopmans_aggregator` namespace, where a shared name is one parameter.
  `PolicyLookup.Q_objective` publishes the objective's action values. Only `GridSearch`
  supports it; gated-edge sources and sharded continuous states refuse it. A `Phased`
  Koopmans aggregator is unchanged.
- A regime with a `Decoupled` aggregator has no composition action of its own: building
  such a model raises `RegimeInitializationError`. Drop the separate objective, or let
  the current self choose differently with `koopmans_aggregator=Phased(solve=...,
  simulate=...)`, which such a regime accepts. Another regime's composition action
  reads a `Decoupled` regime as its destination, as the counterparty of its `Consent` or
  as the couple its formation forms, at the values that regime's solve publishes: each
  member's stored value at the action its objective selects, and with taste shocks
  their expectation under the objective's choice probabilities.
- A state or regime-function input read only by a Koopmans aggregator reaches it.

### Choice probabilities in policy lookup with taste shocks

- `Model.lookup_policy` accepts GridSearch regimes with `ExtremeValueTasteShocks`. The
  returned `PolicyLookup` has `actions=None` and adds, per state row and discrete-action
  combination, the conditional value `Qc`, the `choice_probabilities`
  `softmax(Qc / scale)` and the `conditional_actions` attaining `Qc`; `value` is their
  smoothed maximum; `keep_intermediates` adds `Q`, `F`, `U` and `CE` as elsewhere. These
  describe the discrete choice `simulate` draws: `value` equals
  the stored solve value at grid rows to numerical precision when both phases share the
  current utility and Koopmans aggregator and the action grid is the declared one.
  Regimes solved by an EGM-family solver are refused.

### Typed simulation random roots

- `Model.simulate(seed=...)` and `taste_shock_seed=...` accept scalar typed
  `jax.random.key` roots directly, preserving their PRNG implementation and the
  existing integer-seeded streams. Legacy uint32 keys receive guidance naming the
  typed constructor. Budgeted entry accounts for caller key buffers before uploads
  or automatic solving; chunk profiles distinguish the actual implementations.
  Independent taste draws from an RBG or unsafe-RBG root fold and draw each
  agent's key as a scalar, so agent widths and padding do not change them.
- The Mahler initial-population factory accepts the same typed roots with its
  existing positional splits.

### Intermediates in policy lookup

- `Model.lookup_policy(..., keep_intermediates=...)` replaces
  `return_action_values=True`, which is removed. It takes any subset of `"Q"`, `"F"`,
  `"U"` and `"CE"`, in any order, and fills only those fields of `PolicyLookup`; the
  default `()` keeps none and runs the plain decision. `return_action_values=True`
  becomes `keep_intermediates=("Q", "F", "U", "CE")`, or `("Q", "F")` for its former
  output.
- `U` is the flow utility and `CE` the undiscounted certainty-equivalent continuation,
  per state row and action, with the shape of `Q`. `Q == W(utility=U, CE=CE, ...)` for
  every Koopmans aggregator, so `Q == U + discount_factor * CE` under
  `LinearAggregator`; a terminal regime has `CE == 0`. `actions`, `value` and the kept
  intermediates come from one evaluation of the regime's kernel.
- An unknown or repeated name raises `InvalidSimulationInputError`.

### Public `EULER_GAMMA` for location-0 taste shocks

- `lcm.EULER_GAMMA` exports the Euler-Mascheroni constant. Adding
  `scale * EULER_GAMMA` to Bellman utility reproduces location-0 shocks under
  `LinearAggregator` when other uses of the original utility are preserved;
  see the [location-0 recipe](docs/reference/model_and_regime.md#api-euler-gamma).

### Carrying a state to a regime that uses it counts as a use

- A regime-level state that a regime only carries, with `fixed_transition` or any other
  law of motion, toward a target it can reach is used when that target keeps the state.
  Model-level states were already kept this way by broadcast pruning, and the check
  now runs the same closure. Its own rule is stricter than pruning's: the target must
  be reached in the law's own phase, at ages the source occupies, and keep the state on
  its grid in that phase, on an edge where no joint transition produces the state.
  Chains count. A zero-weight read such as `0.0 * skill` is no longer needed to keep
  such a state. The rejection message states the rule and the regimes each phase
  reaches.

### Labelled profiles for age models

- `TimeVarying.from_profile()` accepts `age_to_label`, mapping each model age to a
  source label. The result is labelled by age and serves models on an `AgeGrid`. Give
  exactly one of `period_to_label` and `age_to_label`; the validation is the same for
  both, and age keys must be finite numbers. A non-integer period key, including a
  boolean, raises `InvalidParamsError`, as it does for a `TimeVarying` coordinate.
- A NumPy `TimeVarying` table keeps its dtype until the canonical cast, so an int64
  value outside the int32 range raises the int32 overflow error, and a float64 value
  that float32 cannot hold is reported with its supplied value, also with x64 disabled.

### Independent runtime checks

- `Model.solve()` and `Model.simulate()` accept `runtime_checks=True` independently
  of `log_level`. Enabled numerical checks raise on the first failure at every
  verbosity, including `off`; disable them explicitly with `runtime_checks=False`.
  Construction, parameter schema, initial-condition structure and solution identity
  validation remain active. Infinity-only value warnings retain their existing meaning.

### Labelled value functions

- `SolutionResult.value_array(period=..., regime=...)` returns an xarray `DataArray`
  named `V` with one dimension per state axis, the resolved grid nodes as coordinates,
  discrete states labelled as categoricals in declaration order (`use_categorical_codes=True` for
  integer codes), and the `member` dimension. It wraps the
  stored value without a host copy; `.sel(...)` selects a curve or surface by name before
  any table is built. `SolutionResult.value_frame(...)` returns the same values as a long
  pandas DataFrame with state columns followed by `V`. Both survive saving and loading.
- New dependency: `xarray`.

### Explicit initial nodes and owned declarations

- Declare admissible starts with `InitialNodes(by_age={25: "working"})` or
  `InitialNodes(by_period={0: "working"})`, matching the model's clock. Exactly one
  nonempty mapping is required. This replaces the singular `InitialNode` interface.
  The model returns a normalized immutable `InitialNodes` mapping exact coordinates
  to sorted, unique regime tuples. Code unpacking `model.initial_nodes` must use
  `model.graph.initial_nodes` for expanded pairs. A bare selector mapping is accepted
  in age models as the short form of `by_age`; period models require `by_period`.
- Edge mappings and nested transition-law mappings are copied and frozen at
  construction, including mappings in `ByAge`, `ByPeriod`, and `Phased`. Reusing caller dictionaries
  cannot change a model's published configuration; callable identity is preserved.

### Gates are declared beside the transition law; derived `Transition.targets`

- Breaking API: `ValueDependentTransition` is removed. A value-dependent destination is
  declared as `Transition(law=..., gates={target: Gate(...)})`. The law supplies the
  gated target's probability like any other per-target cell, and `Gate` carries the
  rest: `predicate` (formerly `gate`), `routes`, `references` (formerly
  `gate_references`) and `off_grid`. A law cell
  `tgt: ValueDependentTransition(probability=p, gate=g, routes=r, gate_references=refs)`
  becomes the law cell `tgt: p` plus `gates={tgt: Gate(predicate=g, routes=r,
  references=refs)}`.
- One `Gate` per target holds at every age the target is reached and in both phases; a
  gate is never wrapped in `ByAge` or `Phased`, and only a route's `fallback` may be
  `Phased`. With `Phased` edges, a target reached in both phases carries the equal
  `Gate` in both or none. A gate on a target its `Transition` never reaches is refused.
- Breaking API: the parameter paths of a gated target follow the declaration.
  `params["edges"][source][target]["probability"][arg]` becomes
  `params["edges"][source][target][arg]`, `["gate"][arg]` becomes
  `["predicate"][arg]`, and `["gate_references"][reference][state][arg]` becomes
  `["references"][reference][state][arg]`; route fallback paths are unchanged.
- `Transition.targets` is optional when the law names its targets — a per-target
  mapping, a regime name, or a `ByAge` / `Phased` of those. The destinations are
  derived from the law: each key at the non-final source ages its case covers, and each
  gate's route fallback regimes at the ages of the gated target. Supplied anyway,
  `targets` must equal the derived mapping exactly, or `Model(...)` raises a
  `ModelInitializationError` listing both. A law over all targets — a function, a
  `DeterministicTransition` or a full-vector `StochasticTransition` — still requires
  `targets`.
- Breaking API: `lcm.collective` does not re-export `StochasticTransition`; import it
  from `lcm`.

### Public production period capture

- `Model.solve(period_capture=PeriodCapture(...))` atomically records selected
  ordinary GridSearch entry inputs and appends completed references. A fresh
  `Model.replay_period` binds model/grid/parameter/source identities and validates
  recorded layout, widths, optimized HLO and admission before dispatch. Entry-only
  captures remain inspectable and cannot claim reference parity. See
  [period capture](docs/reference/runtime_and_results.md#api-period-capture).

### Opt-in action-partitioned GridSearch

- `ExecutionConfig(action_partitions={"<regime>": n})` shares a `GridSearch` regime's
  action product over `n` devices. Each device reduces its own contiguous run of action
  blocks with the exact hard maximum, and the devices exchange and merge one compact
  accumulator per state cell instead of any value over actions. Ties, infinities, NaNs
  and signed zeros keep the ordinary route's conventions; at the same action width the
  tested workloads publish values bitwise equal to the ordinary route, alone, with a
  sharded continuous state and with type-local blocks. The default `{}` and a count of
  one leave the solve unchanged. Unsupported requests are refused at model
  construction. See [Share a large action product over
  devices](docs/user_guide/tuning.md).

### A shock read only through its next-period draw stays in the regime

- A law may read the draw `next_<process>` of a process state, for instance costs
  realized after the period's choices and paid out of next period's wealth. A
  persistent process's draw is conditional on the state's current node, so reading it
  is a read of the state: the regime that reads it keeps the state, whether the state is
  declared at model level (broadcast pruning) or at regime level (the unused-variable
  check). An IID process state read only through its draw carries no axis and is
  integrated in the continuation; see
  [Shock timing is read off the model](#shock-timing-is-read-off-the-model).
- Toward a target that does not carry the process, the draw exists only inside the
  transition: it is taken from the source's process at the source's current node, read
  by the target's laws and discarded. A terminal regime valuing only wealth therefore
  carries only wealth. `GridSearch`, `DCEGM`, `NBEGM` and `NNBEGM` solve and simulate
  such edges.
- The same holds for a Markov state (a `DiscreteGrid` with a `StochasticTransition`
  law): reading its draw `next_<state>` keeps the state in the reading regime, and
  toward a target that does not carry it the draw is taken from the source's Markov
  law, with that law's parameters. This requires the law to be declared once for
  every target; a per-target law names no law for a target that lacks the state.
- When a regime law's probabilities do not sum to one because the law has a cell for
  a target that the graph gives no edge at that age, the error names each such
  `(age, source -> target)` cell and says the graph declares no edge for it.
- A state law that reads `next_<state>` toward a target that neither carries the state
  nor receives a draw of it on that edge is refused when the model is built, naming
  the source, the target, the law and the `next_` argument.
- `DCEGM`, `NBEGM` and `NNBEGM` accept a liquid law that reads a draw, persisted or
  local to the edge: the Euler state and its savings derivative are evaluated at every node of the
  draws the law reads. `NBEGM`'s save-to-cliff targets are inverted per node. Under the
  EGM solvers only the liquid law may read a draw; any other law reading one is refused
  at construction.

### Opt-in type-local GridSearch

- `ExecutionConfig(invariant_block_widths={"<state>": 1})` solves every non-terminal
  `GridSearch` regime carrying an invariant discrete state one code at a time. Each code
  runs one shared executable with the code as a runtime operand, and reads every
  continuation carrying the state through that code's block. Blocked and
  unblocked values agree within eight ULP of the working float format, and the sets of
  best actions agree; simulated choices agree wherever the best action is unique.
  Blocking keeps the order of the action grid. The default `{}` leaves the solve
  unchanged. Unsupported or unsafe requests are refused at model construction. See
  [Solve one invariant code at a time](docs/user_guide/tuning.md).
- When the simulate phase also keeps the state fixed, `simulate` groups agents by their
  starting code and reads each typed value through one code's block. Every agent keeps
  its original random draws and output row, and reads the same values, so the panel is
  unchanged; otherwise
  simulation stays ungrouped.
- `ExecutionConfig(invariant_block_schedule=InvariantBlockSchedule.BLOCK_MAJOR)` solves
  each code through all of its periods before the next code, simulates its agents
  while its values are still on the device, then copies them to the host and deletes the
  device buffers, so the device holds one code's values at a time. Every code runs the
  programs the first compiled. The result is complete: each value is assembled from the
  retained codes when read, on the layout the period-major schedule publishes, saves
  from the host, and simulates one code at a time; `values.materialize()` is refused
  when every value cannot fit the device budget. Values and panels equal the default
  period-major schedule's byte for byte. Unsupported requests (no blocked state, a
  regime without it, budgeted or ungrouped simulation, `log_path`) are refused. See
  [Solve, simulate and release one code at a time](docs/user_guide/tuning.md).

### Phase-specific model graphs and transition declarations

- Ordinary per-target `Phased` laws may declare different solve and simulation
  destinations, with state handoffs local to each phase. Every physically visited
  node is valued, together with its recursively required perceived continuations.
- Construction-fixed, exactly zero scalar probability edges are omitted from
  reachability. State, action, age and free-parameter dependencies retain their
  declared edges; invalid all-zero lotteries still raise at execution.
- Breaking API: `Choose` becomes `DeterministicTransition`, `MarkovTransition`
  becomes `StochasticTransition`, and `initial_regimes` becomes `initial_nodes`.
  Both transition wrappers support decorator factories and carry numerical kernels
  only. Plain functions remain deterministic. Required `Model.edges` maps each
  source to destinations and their source-age selectors, optionally through `Phased`.
  `model.graph` provides immutable declared edges, effective reachability and
  fixed-zero pruning reasons.
- `Model(edges=...)` is the only place regime transitions are declared, structure
  and law alike. Breaking API: `Regime` has no `regime_transitions` field.
  - A source with exactly one outgoing edge at every source age can be declared as
    a plain `{target: source_ages}` mapping, with no law: the graph is the law.
    Deterministic schedules such as `"dead"` or
    `ByAge.until(law="working", then="retired")` are expressed by the edges alone.
  - A source with a law is declared as
    `Transition(targets={target: source_ages, ...}, law=...)`; one where some
    source age has several outgoing edges needs one. The law is any form
    `regime_transitions` took: a per-target probability mapping, a selector
    function returning a regime code (a discrete choice), a full-vector
    `StochasticTransition`, a regime name, `ByAge` or `Phased`.
  - A supplied `Transition` law is evaluated at every source age with outgoing
    edges, also where one edge leaves the source; there it must put unit mass on
    that edge. Only an age a `ByAge` law leaves unselected uses its one edge
    instead; a `ByAge` law must select every age with several edges.
  - A regime with no outgoing edges is terminal.
  - A law that differs between the phases is phased inside one `Transition`:
    `Transition(targets=..., law=Phased(solve=..., simulate=...))`. Destinations that
    differ between the phases go in `Model(edges=Phased(solve={...}, simulate={...}))`,
    each phase's mapping with its own `Transition`.
  - `DeterministicTransition` and `StochasticTransition` have no `targets` field.
  - `Regime` carries no law, so `Regime.terminal`, `Regime.gated_edges` and
    `Regime.decomposed_transition` are gone. `model.graph.laws[name]` holds each
    regime's law as the model binds it, with `terminal` (no outgoing edges),
    `gated_edges` and `decomposed_transition`.
  - Parameters of edge-declared callables (the regime-transition law, gates, gate
    references, route fallbacks) live at their declaration path under
    `params["edges"][source]`, and resolve from that path,
    `params["edges"][source][arg]` or the model level. A regime-level value never
    reaches them; `next_regime` and `gate` keys under a regime raise an error naming the
    new path. Per-target state laws keep their paths under the source regime.
  - Names that become parameter-path segments contain no `__` and do not start or end
    with `_`; `edges` is reserved as a regime, function and argument name.
- Probability mass validation is shared by the solver consumers. Compiled validation
  now reliably rejects negative subnormal probabilities at both precisions.

### Required starting problems and keyword-only age-indexed declarations

- `Model(..., initial_nodes=...)` is required and has no default. It maps age
  selectors (exact age, tuple, `range`,
  `AgeRange(start=..., exclusive_stop=...)`) to one regime name or a nonempty
  sequence of names; the resulting pairs are the admissible roots,
  published as `model.graph.initial_nodes`. `model.initial_nodes` is the normalized
  `InitialNodes` declaration. `None`, a bare name, an empty mapping, unknown
  names and off-grid ages raise.
- `AgeGrid.inclusive_stop` includes the final grid age; `AgeRange.exclusive_stop`
  excludes its upper selector bound.
- Solved problems are derived from the roots — physical successors plus declared value
  reads — rather than from transition schedules. `ByAge` selects laws only;
  `ByAge(cases=..., default=law)` fills every unmatched age, including the last.
- A regime is terminal exactly when it has no outgoing edges in `Model(edges=...)`.
- `Model.declared_transitions[phase][source]` is the `Transition` a source declared,
  exactly as declared, with `phase` one of `lcm.typing.Phase` (`"solve"`,
  `"simulate"`). Its `law` is typed `lcm.transition.TransitionLaw`, its `gates` map each
  gated target to its `Gate`, and its `targets` are the declared or derived
  destinations; `model.graph.laws` holds the law as bound to the graph.
- `ByAge`, `ByAge.until`, `AgeRange`, `DeterministicTransition` and `StochasticTransition` take keyword
  arguments only. `ByAge.until(*, stop_age_exclusive, law, then, start_age_inclusive)`
  uses `then` at the last source age below `stop_age_exclusive`.

### Device-memory budget on by default

- `ExecutionConfig.device_memory_bytes` defaults to `"device"`: the budget is the
  smallest selected device's allocator pool limit less `device_memory_headroom_fraction`.
  On GPUs and TPUs, which report a pool limit, the planner now picks the widest widths
  that fit instead of compiling every omitted axis at its bootstrap width. CPUs report no
  limit, so the default stays unbudgeted there. `device_memory_bytes=None` restores the
  unbudgeted planning explicitly; an integer is unchanged.
- Importing pylcm no longer sets `XLA_PYTHON_CLIENT_PREALLOCATE=false`: JAX preallocates
  its default 75% of each GPU again, and the default budget is derived from that pool.
  To allocate on demand, set `XLA_PYTHON_CLIENT_PREALLOCATE=false` yourself and pass an
  explicit `device_memory_bytes` or `None`. With a reported pool limit the default
  refuses an on-demand pool, because the BFC allocator then grows it in separate regions
  and the limit does not promise one contiguous block; the error names the fixes
  (preallocation, `TF_GPU_ALLOCATOR=cuda_malloc_async`, an integer budget or `None`).
- The GPU test tasks and workflows preallocate a per-worker share instead of turning
  preallocation off: `XLA_PYTHON_CLIENT_MEM_FRACTION` is 0.75 for the serial policy
  launcher (`pixi run test`, `gpu32`, `gpu64`) and 0.1875 for the four-worker `tests`
  tasks, so each worker's default budget comes from its own slice.
- Routes that cannot be budgeted --- `enable_jit=False`, forward simulation through host
  gated or replay adapters, and a supplied foreign result with replay payloads --- refuse
  the default budget as they refuse an explicit one; pass `device_memory_bytes=None` to
  run them unbudgeted.
- Budgeted simulation of finite NB-EGM replay on GPU no longer charges the policy copy's
  host-side scratch to the device ceiling, which refused every such simulation with
  "names an unbudgeted device", and a warm budgeted call no longer retraces its process
  grids.
- Every admission refusal names the budget and its source, then lists the remedies:
  raise `device_memory_bytes` or lower `device_memory_headroom_fraction`, cap or fix
  widths with `axis_width_ceilings` / `axis_widths`, shard over more devices with
  `sharded_states` / `devices`, or disable admission with `device_memory_bytes=None`.
- The benchmarks, which run with preallocation off, pass the default budget as an
  explicit one wherever they built a model without a budget (`bench_aca_baseline`,
  `bench_collective_household`, `bench_iskhakov_et_al_2017`, `bench_mahler_yum`,
  `bench_precautionary_savings`, `bench_simulation_dispatch` and the paired GridSearch
  scenarios), so they plan under it and their widths and timings change.
  `lcm_examples.collective_household.get_model` takes an `execution_config`, and
  `lcm_examples.mahler_yum_2024.MAHLER_YUM_MODEL` is built on first access rather than at
  import.

### Initial-condition validation without simulating

- `Model.validate_initial_conditions(initial_conditions=..., params=...)` and
  `Model.initial_conditions_feasibility(initial_conditions=..., params=...)` check a
  population without solving or simulating. Both accept the `simulate` input forms (a
  mapping of arrays or a DataFrame with regime names, ages and categorical labels) and
  ordinary user parameters. The first raises `InvalidInitialConditionsError` with the
  simulation diagnostics; the second returns a one-dimensional boolean mask in caller
  order, `True` exactly for the agents admitting a jointly feasible action combination
  on the declared action grids. Malformed inputs raise from both, and so does a
  collective start without the `own_member` declaration `simulate` demands, so a
  population the methods accept is one `simulate` accepts. The checks take no
  `log_level`; at present they run in one eager pass on one device without device-memory
  admission or agent padding, which does not affect the verdict.
- Agents of a regime without actions are now checked against that regime's state-only
  constraints, in `simulate` as well. Populations that previously simulated from such
  rows raise `InvalidInitialConditionsError` when a state-only constraint fails.
- When a constraint depends on an age-specialized function, each agent's initial
  feasibility is checked against the constraints and functions resolved at its own start
  period, so agents may start at any active age of the regime.
- Coverage now measures the child Python processes the test suite spawns
  (`[tool.coverage.run] patch = ["subprocess"]`), so the execution and sharding code
  those tests exercise is reported as covered instead of missing from every diff.

### Documentation for the execution and certification layers

- `docs/explanations/architecture.md` now describes the execution layer as built:
  ownership and lifetime of device buffers, admission and workspace planning, value
  transfers between regime meshes, and the resolved simulation plan. The development
  pages gain `certification.md`, which explains the candidate certificate, its source
  corridors and the seal check, and `continuous_integration.md` now
  documents the sharded CPU workflow, the workload manifest and its generator. The user
  guide's debugging, tuning and agent-parallel pages cover the log tiers, the budget
  knobs and the sharding routes that landed in this cycle, and every engine module
  carries a module docstring naming what it owns.
- The claim that a `None` device-memory budget queries no device was wrong and is
  corrected everywhere it appeared: an unbudgeted request applies no pool-derived cap,
  but public model construction still reads each visible device's pool statistics once.
- `tests/ci/generate_ci_workloads.py` regenerates the CI workload manifest and checks
  it accounts for every test file.

### Every route charges a transfer operator's own storage on every device it touches

- Budgeted admission now reserves a planned transfer's declared temporary bytes — what
  the operator holds beyond the value it delivers, which for a copy onto another
  regime's mesh is a second whole value — whenever a solve plans a copy, rather than
  only on the route that shards a continuous state. The charge lands on each endpoint
  of the copy, the devices the stored value sits on as well as the reader's, and a
  device that only sources a copy therefore enters the admission maximum on the stored
  shards plus that storage instead of escaping the comparison because no kernel of the
  cell runs there. An endpoint outside the plan's devices has no ceiling to be compared
  against and is refused by name. Both admission comparisons see the complete figure:
  the position gate that decides whether a core is compiled at all, and the
  reservation-plus-residency test that selects its workspace width. A refusal names the
  transfer charge alongside the regime, period, core and resident bytes, so a cell
  refused over a copy it only reads is distinguishable from one refused over its own
  values. Plans whose reads all arrive in their stored layout are unaffected; a plan
  that copies is admitted at a strictly larger, and now complete, footprint, so a
  budget that previously admitted it may refuse it.

### A gated edge may project a sharded state onto the referenced regime's grid

- A gated edge's `ProjectedRegimeValue` — a gate reference or a leg fallback — may now
  have its projection read a discrete state the source declares in
  `ExecutionConfig.sharded_states`. Such a state's device axis is sliced off every
  value array before the continuation is read, so the interpolation places no
  coordinate on it; the projection, however, is evaluated at the point the source lands
  on and consumes the state as a value rather than as an index. The landing coordinate
  was dropped together with the axis, so the solve refused with
  `Expected arguments: [..., 'next_<state>'], missing: {'next_<state>'}`. A coordinate
  the continuation still names is now supplied, which reproduced on a single device as
  well, since the declaration alone co-maps the state. Values and simulated frames are
  unchanged wherever the solve already ran.

### Broadcast pruning closes both phase slices jointly

- Which model-level states and actions a regime keeps is now the least common fixed
  point of the solution-slice and simulation-slice reachability operators, instead of
  one application of each in a fixed order. The two slices feed each other: a target
  regime that keeps a state only because its simulation-side payoff reads it turns the
  *solution* side of the entry law toward that target into a live computation, and
  whatever that law reads has to survive in the source regime. Closing the slices one
  at a time stopped before that hand-over was visible and pruned a retained law's own
  input, which surfaced at solve time as a spurious required parameter named after the
  entry law (`<source>__<target>__next_<state>__<input>`). It also made promoting a
  state from regime level to model level change the retained-state set, contrary to
  the declaration-move guarantee. Models with more than two alternating hops close to
  the end of the chain, a source feeding several targets keeps what every retained
  entry law reads, and the closed set does not depend on which slice is closed first.
  The additional work is build-time dependency traversal only; no warm-call path
  changes.

### A value read across regime meshes is planned from where it is stored

- A regime reading another regime's stored value — a gated edge's
  `ProjectedRegimeValue` fallback is the case that reaches this most often — now has
  that read planned from the layout the value is actually stored on. Two regimes that
  retain differently named sharded states run on meshes with different axis names, and
  the reading core's own partition spec describes its own axes and its own rank, not
  the other regime's; applying it to the stored value refused a solve that is well
  defined, with a bare "source sharding is incompatible with value shape" at solve
  time. Such a value is delivered to the reading core as a replica on that core's mesh
  and classified by the transfer catalogue from the two concrete layouts, so a model
  sharding one discrete state in one group of regimes and another in a second group
  solves. Reads between regimes on one mesh are unchanged, and a pair of meshes that
  overlap without either containing the other — which no single operator serves — is
  refused while planning, naming both regimes and both device axes.

- What such a read costs is stated where the layout is chosen. The replica is charged
  at its own size — the whole value on every device of the reading mesh, not a shard —
  with the stored value still charged on its own devices, the operator's scratch
  charged at the same size again, and every device either end touches named on the
  planned transfer. A device whose budget the reservation exhausts hosts no workspace
  and is refused by regime and period. A partitioned delivery is refused rather than
  chosen even when the reading mesh carries an axis of the stored value's own name and
  extent, because a value read consumes the complete value on every device: an entry
  law puts probability on every category of a discrete axis and interpolation spans the
  whole continuous line, so splitting the value would move the missing pieces into
  compiled work as a collective the plan does not name.

### The resolved simulation execution plan is logged

- `Model.simulate` now reports, once per call, the resolved execution plan: the
  forward route (`legacy`/`agents`), the ordered agent devices and their
  backend, the resolved planner axis widths by regime, the outer chunk count and
  admitted chunk widths, and the budget mode with its effective device-memory
  bytes. A one-line summary logs at `log_level="progress"` and `"debug"`; the
  complete record logs at `"debug"` only. Neither line appears at `"warning"` or
  `"off"`. The record is also exposed as `SimulationResult.plan_summary`
  (`None` after `save`/`load`, diagnostic only). This closes the gap where a
  clean production run carried no evidence of which route actually engaged
  (issue #450). Purely diagnostic: no numerical, RNG, ownership or admission
  behavior changes.

### Gated edges simulate across agent devices

- A model whose regime declares a gated edge — a `Gate` on its transition, such as the
  dissolution edge of a collective regime — may be simulated with
  `ExecutionConfig(simulation_sharding="agents")` on more than one device. The gate
  fold reads and writes regime-level grids and declares no agent axis, so it is
  replicated and the continuations it publishes stay shared operands; the gate route
  recomputes each row's gate at that row's own realized candidate state, follows the leg
  its role selects, and writes its fallback coordinates under an elementwise mask, so
  its population operands are partitioned over the configured devices. The rows
  published are the rows one device publishes.

### Sharding follows pruning, regime by regime

- A state named in `ExecutionConfig.sharded_states` may be dropped from any regime whose
  DAG never reads it, not only from a terminal one. The regimes that read the state
  carry its grid axis and keep the submesh that axis defines; the regimes that prune it
  publish a value without the axis, are placed as single-device regimes, and exchange
  values with the sharded regimes through the existing transfer catalogue. A wage shock
  read through working life and dropped entirely in retirement therefore shards the
  expensive working-life regimes without forcing the retirement regimes to carry it.
  Only a state that every regime prunes is refused, because no grid axis is then left to
  spread over devices; continuous sharding keeps its stricter requirement that the state
  be retained in every regime.

### Entry laws survive broadcast pruning

- A regime that does not read a model-level state keeps the `state_transitions` entry
  through which it hands the state to a regime that does. Pruning drops a keyed entry
  law only for the targets that also prune the state, and an unkeyed law only when no
  reachable target retains it, so promoting a state from regime level to model level no
  longer turns a declared entry law into a "the source does not carry '<state>' and
  defines no entry law" build error.

### Device-memory headroom below the allocator pool

- `ExecutionConfig(device_memory_headroom_fraction=0.15)` keeps a share of each
  selected device's allocator pool out of the admission ceiling, so a caller may pass
  the device's whole pool limit as `device_memory_bytes` without planning against
  memory the pool cannot actually hand out. The effective budget is the smaller of the
  request and every selected device's pool limit less its headroom; an
  already-conservative request is never reduced again, a device that reports no pool
  limit places no cap, and `device_memory_bytes=None` stays unbudgeted and applies no
  pool-derived cap — model construction still reads each visible device's pool
  statistics once. The margin is an operational policy for pressure outside the represented
  accounting — collective buffers, library workspaces, driver context, fragmentation —
  and `0.0` restores planning against the whole pool. A capped budget is logged as a
  warning naming request, per-device limits and effective ceiling, and admission
  refusals name both budgets.

### Execution widths per regime

- `ExecutionConfig(axis_widths=...)` accepts a width per regime. A bare integer under an
  axis name fixes that axis in every regime declaring it; a mapping from
  regime name to width — `axis_widths={"cell": {"cheap": 512, "heavy": 8}}` — fixes it
  only in the regimes it names and leaves the planner free in every other one, so a
  width one regime's shape demands no longer chunks an unrelated regime. The two forms
  may be mixed across axes. A regime name the model does not declare, and a per-regime
  width for an axis only simulation programs declare, are refused at model build with an
  `ExecutionPlanningError` naming the declaration.

### Common taste shocks across counterfactuals

- `Model.simulate(taste_shock_seed=...)` selects an independent Threefry stream for
  EV1 taste shocks. Matching exact ages, initial agent rows and ordered discrete
  action domains share standardized draws across policies and regimes, independently
  of the ordinary seed, horizon endpoints, chunking and padding. Omitting the argument
  preserves the ordinary seeded behavior. Reordering or resizing a discrete action
  domain changes its stream.
- Cached simulation key generation now follows changes to JAX's Threefry partition
  setting between calls, including when an executable has already been compiled.

### Solvers declare their capabilities

- Every solver implements `capabilities`, returning the
  frozen `SolverExecutionCapabilities` exported by `lcm.solver_api` and `lcm.solvers`.
  Its structural requirements, execution axes and supported preference features drive
  the solver reference tables. Concrete model programs remain the authority for
  accepted execution widths. Custom plugins must implement this property and target
  the current `SOLVER_API_VERSION`. Solver identities and model fingerprints change with
  this compatibility version; solution archives of another API version are not
  migrated.
- A core program declares what it publishes to another
  program of the same kernel graph with `InternalOutputSpec`, and a consumer names what
  it reads with `InternalInputRef`; both are published through `lcm.solvers`. The engine
  lowers producers before consumers against the exact shapes, dtypes and weak typing the
  references select, so a consumer no longer runs against a stand-in filled in later.
  NEGM's keeper-to-sweep dependency uses the typed edge.
- A program graph's typed internal edges lower for every admitted shape, not only for
  a dense one-hop edge. A producer's abstract output is computed from the complete
  invocation the engine lowers — its arguments, the internal inputs it reads itself,
  and the widths the execution planner owns — so a chain of producers and a `PLANNED`
  producer both reach their consumers. Weak typing is part of the template a consumer
  is lowered against, since equal shapes and dtypes can still promote differently in a
  consumer: a handed-over leaf whose weak typing departs from what the consumer was
  traced with is refused at dispatch, naming the program and the argument. A producer
  whose published output would change with the selected width — its weak typing
  included — is refused with an `ExecutionPlanningError`.
- `CoreExecutionDisposition.HOST_DRIVEN` declares a program whose host loop dispatches
  it a data-dependent number of times. Like `DENSE` it owns its own width and must carry
  a `disposition_reason`; the engine plans nothing for it.
- A compiled solve executable is keyed by program identity — the durable model
  fingerprint, the regime name, the core name, the engine's per-period signature
  (`SolutionPhase.period_signatures`), and the solver's own period group key
  (`SolutionKernels.period_group_keys`) — instead of the identity of a Python callable.
  Equivalent programs built separately within one solve share one executable, and a
  solver whose published group key is coarser than what it actually specialized is
  refused at build time with an `ExecutionPlanningError` naming both colliding
  programs.
- The value-transfer catalogue names one operator for every stored/required layout pair
  the planner produces: `ALIGNED_LOCAL`, `COPY_TO_SOURCE_LAYOUT`, `ALL_GATHER`,
  `LOCAL_SLICE`, `RESHARD`, and `CROSS_MESH_COPY`. Two device meshes that share devices
  while neither contains the other are the one pair no single collective serves, and are
  refused while the period is planned with an `ExecutionPlanningError` naming both
  device sets.
- A published continuation answers questions about itself. `ContinuationReader` is the
  protocol a parent queries — `value_at`, `marginal_at` in a named state, and `leaves()`
  for the payload's addressable arrays — and `ContinuationCapabilities` is the payload's
  own statement of what it can answer. A parent declares what it needs in
  `Solver.required_continuation_capabilities`; every endogenous-grid solver demands the
  value and the marginal in `EGM_ENDOGENOUS_COORDINATE`, and the shipped `EGMCarry`
  publishes both. A reachable target whose payload is not a reader, or whose reader
  answers less than the parent asks, is refused while the model builds.
- A dense EGM-family core declares the continuation leaves it reads instead of being
  pinned conservatively against every reachable value. Which leaves exist is a fact
  about the target's published template, so a solver names them in the new
  `Solver.declare_continuation_reads`, which the engine calls once per
  continuation-reading regime after every regime is built, with
  `SolverBuildContext.continuation_specs` filled. The default declares nothing; the hook
  may only attach `value_reads` to the programs the kernels already publish, so no
  kernel is built twice. Only the returned container's `period_kernels` are honoured,
  and a hook that moves any other field, or that declares reads for a regime whose
  continuation the engine publishes on the solver's behalf, is refused at model build.
- The engine's gated-edge fold declares the same-period values it reads. Folding one
  edge at one period is a dispatch in its own right, so the target's value and each
  reference regime's value are counted consumers rather than values pinned wholesale
  because nobody had named them.
- Solution archives written under solver API version 1 are rejected with
  `IncompatibleSolutionError`. Compatibility remains exact; pylcm does not migrate an
  archive across a solver API version.
- Backward induction releases every cross-period input after its final consumer and
  donates sole-consumer inputs a program names in `donation_candidates`; the donation
  set is part of the compilation key. Regime values are never released. Under
  `log_level="debug"` every release and donation is logged with the artifact key and
  the closing dispatch.
- On several devices every regime is placed on a submesh before compilation: a
  distributed state of extent three solves on three of four devices, single-device
  regimes fill idle devices, and independent regimes of a period dispatch concurrently.
  Two placements of one model publish values that name the same real number — each
  partition is vectorized at its own width, so they agree to within a few units in
  the last place rather than bit for bit. One device or one regime per period is
  placed as before.
- A streaming width fits when its compiler-reported peak plus accounted external
  residency fits `ExecutionConfig.device_memory_bytes`. Retained owners and
  compiler-eliminated operands remain in residency; only the overlapping spans of
  actual compiler-kept inputs are excluded to avoid counting them twice. Fixed
  model inputs and scheduled transfer copies are included conservatively.

### Execution configuration and solve/simulate memory attribution

- Pass `ExecutionConfig` to `Model(...)` to select devices, sharded states, execution
  widths and a per-device memory budget for both phases. Grids describe economic
  support; their `batch_size` and `distributed` constructor arguments and the
  corresponding solver execution knobs are removed. Explicit `axis_widths` names the
  actual compiled program axes; a flattened state-cell width is not a per-state grid
  width. Execution policy does not enter the durable model fingerprint.
- With a budget, solve planning compiles candidates along a deterministic widest-first
  frontier and selects the first whose compiler peak plus accounted residency fits.
  Without a budget, streamed solve axes use their bootstrap widths unless an explicit
  width is supplied: a reduced axis, whose block is purely temporary, is capped at 64;
  a tiled output axis, whose tiles concatenate into a full-size resident result, is
  capped at up to 1024, the cap shrinking so the product of an unbudgeted candidate's
  widths stays bounded regardless of model size. An omitted width requests planning,
  and zero is not a full-width sentinel in `axis_widths`.
- Budgeted solves wait for earlier compiled work before dispatching another core
  whose execution or transfer devices overlap. Completion retains auxiliary outputs
  and copy witnesses through validation and error cleanup, and runs before eligible
  buffers are deleted or donated. Work with disjoint complete device footprints may
  remain asynchronous. This does not bound compiler autotuning or unprofiled host
  allocations.
- Configure agent chunks with `ExecutionConfig(axis_widths={"agent": width})`;
  `Model.simulate` takes no batch-size keyword. Device alignment can increase
  the outer chunk extent while preserving the requested inner width. With a budget
  and no fixed agent width, complete chunk profiles include retained results,
  numerical programs, RNG, diagnostics, padding and assembly. Chunk boundaries
  preserve each original agent's random stream. The `Model` constructor takes no hint
  of the number of agents and has no concrete-template prewarm route; call-shape runtime
  executors are cached instead, keyed on agent shape, so the first `simulate()` call
  at a given shape compiles it and later calls at that shape reuse it.
- Solve candidate preparation uses shape and layout descriptors instead of allocating
  transfer copies for each width. Budgeted foreign eager solution values use compiled
  copy admission and retain intermediate copies through validation. Native archive
  materialization, artifact copies and mixed-backend foreign copies remain unsupported
  under a budget.
- Budgeted simulation accepts built-in native GridSearch value archives, admitting
  verified uploads and both private copies while retaining the archive cache. Actual
  source devices on the execution backend participate in residency and transfer-scratch
  accounting even when they are outside the selected execution subset.
- Simulation programs whose inputs are all removed by the compiler still run on
  their selected devices, preserving inferred scalar and vector output layouts.
- Eager solve inputs now bind weakly typed values to matching declared strong types,
  preserving compiled type promotion and their actual device layout. Shape and dtype
  mismatches remain errors; normalization copies are shared within each call and
  released with that call.
- Eager solve cores place ordinary inputs on their planned submesh before executing
  the numerical body, including bodies that create constant outputs. Repeated inputs
  share a placement when their complete descriptors match. Equivalent runtime layouts
  are accepted without changing declared transfer or compilation identities. Declared
  producer outputs reach subsequent eager cores with their actual validated layouts.
- Solve operand profiling uses a shared descriptor callable, allowing model disposal
  to release every per-program nested function.
- Finite NNBEGM simulation admits its declared candidate preparation, dropped-candidate
  diagnostics and canonical ranking under the chunk budget. The full candidate bank
  remains owned and counted through ranking, with addressed policy transfers shared
  across both programs.
- Supplied solutions on regime submeshes are accepted by simulation. Forward programs
  and profiled allocation operations recheck current retained inputs and growing
  results at dispatch. Unprofiled eager or host-driven programs fail visibly under a
  budget. These checks do not yet bound every allocation across the whole call or
  memory used during compilation.
- Period captures record the selected tile widths, so `replay_period` and the
  compiler-memory analyzer lower exactly the executable the solve dispatched.
- The ASV GPU-memory series for the ACA baseline and Mahler–Yum rows are split into
  three independently measured phases — automatic solve+simulate,
  `ALL_PERSISTABLE_ARTIFACTS` solve+save, and load+supplied-solution simulate — each in
  a fresh, phase-isolated child process with exact provenance. The combined
  timing/CPU subprocess no longer reports a GPU peak.

### The MSS upper envelope decides its orderings from the stored operands

- The envelope's comparison arithmetic is selectable: `MSSEnvelope(arithmetic=...)` takes
  `"certified"`, the default, or `"ordinary"`. The geometry is the same either way —
  which stored piece covers an interval, which node owns a query, and where two branches
  hand over — so both settle a knot at the root of the pieces covering it, and only the
  comparison changes. The certified arithmetic decides on the stored operands, so an
  ordering the working format cannot separate is still settled and a comparison it cannot
  decide publishes `NaN`; it needs the installed exact-affine payload for the active
  backend, and a regime selecting it is refused at model construction when that payload
  is absent. The ordinary one compares two readings formed in the working format, each a
  slope and then an affine step rather than one correctly rounded value, so a reading
  carries no bound in representable steps: cancellation or a large common level can
  reverse an ordering the correctly rounded values would separate, and candidates whose
  readings coincide are separated by the declared tie order rather than by value. It
  reaches no native kernel, so it is the route available where that payload is absent;
  it trades certified decisions for warm cost, and its values, owners and crossings are
  the caller's to validate for the intended model.
- Which link owns a query is certified rather than read off a rounded comparison:
  every link bracketing that query enters one exact reduction through the integer
  comparator the other envelope paths already use. Links certified level with one
  another are separated right-continuously — the link reaching strictly
  right of the query, then the steeper one, then the earlier stored link — so a
  node where two branches meet is owned by the branch that owns the interval above
  it, and a switch decided by a single representable step is published at the node
  the geometry puts it at rather than lost.
- A query whose owner the exact comparator leaves undecided publishes no value: the
  envelope reads `NaN` there instead of falling back to a rounded comparison, so an
  ordering the arithmetic cannot settle is visible rather than silently chosen.
- Which links compete for a query is decided by their stored spans alone, never by
  whether reading one of them succeeded numerically. A model whose grids and values
  sit near the top or bottom of the working format keeps the owner it should have:
  the reading of the selected owner is range-safe, so an intermediate product that
  leaves the representable range no longer removes a finite winner from the contest.
- A link's value at a query is its own chord's value: the certified reader forms the
  exact rational through the two stored endpoints and rounds it once to the working
  format, without weighted floating products. The reading is the stored value at
  either endpoint exactly and elsewhere does not carry the cancellation of a line
  extrapolated from one far anchor. The published value and policy at a node always
  come from one owner.
- Ownership, support, orientation and node identity are decided from each link's original
  stored coordinates. A link stored as a single point keeps its own abscissa as its
  support instead of acquiring a readable width to the right, so a point and a segment
  that read the same value at a query are separated by the declared right-continuous
  order rather than by whichever carries the wider line. A readable surrogate is still
  used to read a channel, but never to decide who owns the query.
- Two abscissae name one published node exactly when they are the same geometric
  location, decided on the stored encodings: the two spellings of zero are one location,
  while distinct values closer together than the smallest normal remain distinct. The
  same rule orders, orients, admits and coalesces, so no two of those can disagree about
  whether two coordinates coincide.
- A crossing is constructed from the pieces that cover the interval the switch was
  observed in, not from whichever piece owns each of its two nodes. A branch entered at
  the right node is often represented there by the piece continuing above that node,
  whose line says nothing about the interval below it; the piece covering both of the
  interval's abscissae is the one the crossing is solved from, so a kink sits where the
  branches actually meet rather than where a continuation extrapolated backwards would
  meet them. Exact equality at the shared endpoint connects the selected piece to the
  node it hands over at, and a trace that is missing, ambiguous, or disconnected from
  that node publishes `NaN` rather than a plausible abscissa.
- The gap between those two pieces is signed only where both of them are supported, and
  its root is solved from the stored operands themselves, so a switch whose two rounded
  chord readings coincide is still placed at the abscissa the geometry puts it at
  instead of being collapsed onto an interval endpoint, and the policy read on each side
  of it belongs to the branch that owns that side. Its published value is the higher of
  the two chords there, so an emitted kink can never sit below both branches.
- A crossing landing exactly on one of the two query nodes is published rather than
  discarded. That node's own row is one of the two records the switch needs and the
  emission contributes the other: the incoming owner after a crossing at the left
  node, the outgoing owner before a crossing at the right node. Either way the kink
  abscissa carries exactly two rows, outgoing owner first.
- Whether a crossing lies on the envelope is settled by naming the owner at the crossing
  abscissa and requiring it to carry the same value there as the piece the crossing was
  built from, rather than by comparing two readings within a tolerance band. A shared
  branch label is not provenance on its own, so the emission depends on neither a
  declared band nor the working precision, and a crossing whose provenance the exact
  comparator cannot certify is published as `NaN` rather than admitted.

### Engine functions are defined once, not per call

- Every function the engine defines is a module-level function or a frozen dataclass
  with a `__call__`, apart from the five sources named below; no other function
  definition runs inside another function per model build, per solve, per simulate, or
  per trace. pylcm's beartype claw decorates each function definition it sees and
  beartype memoizes every decorated function object for the life of the process, so a
  per-call definition pinned everything it closed over: grids, arrays, tracers,
  compiled kernels, whole models. Building and solving, then dropping, a model of any
  shipped solver family leaves no engine function behind outside those five, and a long
  session or test worker no longer grows with every model it builds.
- Five sources still define a function per call, and the nested-function probe names
  each of them as an exemption: `regime_building/max_Q_over_a.py`,
  `regime_building/collective.py`, `regime_building/processing.py`,
  `solution/negm.py`, and `solution/nnbegm.py`. The last three are converted together
  with the execution work that rewrites the same call sites.

### Complete solution persistence and executable external replay

- `save_solution(solution=..., path=...)` and `SolutionResult.save(path=...)` atomically
  persist a complete labelled solution. `load_solution(path=...)` restores independently
  lazy values and artifacts; each numerical leaf is checksummed together with its
  logical address, shape, and dtype. The versioned archive contains JSON metadata and
  numerical datasets only — no model, plugin class, callable, pickle, or executable
  code. The old bare-mapping writer signature is removed.
- `SolutionMetadata` now carries a durable mathematical model fingerprint plus exact
  solver, replay-route, artifact, solution-schema, and archive-format identities. A
  restored result can replay in a separately constructed compatible model process; an
  in-memory result retains its additional same-instance guard. Compatibility is exact,
  and incompatible versions fail clearly rather than migrating implicitly.
- Persistence is selected per model-built artifact authority. Static or otherwise
  independently model-verifiable artifacts are saved, while a present artifact whose
  authority declares `NOT_PERSISTED` becomes an explicit omission in the restored
  result. The adaptive NNBEGM policy carries its solve-generated outer nodes as the
  candidate axis of its descriptor, so it is model-verifiable and persists: a consuming
  model admits the nodes after checking that they are exact finite floats, strictly
  increasing, within the search's node budget and inside the outer state's domain for
  that period.
- Solver diagnostics are persisted. Each retained `SolverDiagnostics` payload is
  described by a model-verifiable descriptor the solve generates from the payload
  itself; a consuming model admits the descriptor only when it names exactly the
  published fields with the dtypes they carry, and a restored archive reads its
  diagnostics without a model. A diagnostic omission without a descriptor is refused
  on both save and load. An archive of another solution-format version does not load.
- A result restored by `load_solution` can be saved again without a model. Its payloads
  are re-read from the archive they came from and verified against their checksums and
  descriptors before they are written to the new archive.
- A `SolutionResult` is consumed according to its provenance. A result the same model
  instance solved for the same canonical parameters is read by reference, so a simulate
  following a solve copies and re-validates nothing; every other result — restored,
  unpickled, or from another instance — is validated in full and materialized once per
  consuming model and parameter vector, and later simulations from it reuse that view.
  The consumed result stays reachable as `SimulationResult.solution` until the
  simulation result is saved.
- A model is sealed when it is built. `Model(...)` records every global and closure
  binding its declared callables read; rebinding one afterwards makes `solve()` and
  `simulate()` refuse with `ModelSealError` naming the binding, and a model whose
  callables cannot be fingerprinted is refused at build with
  `ModelInitializationError`.
- Every external solver declares how its decision is replayed. `SolutionKernels`
  carries `replay_route`, which is an `ExecutableReplayRoute`,
  `DeclaredReplay.GRID_RECOMPUTATION` (the shipped argmax over the declared action
  grids), or `DeclaredReplay.UNSUPPORTED` (the model solves but refuses to simulate,
  naming the regime and solver). A solver outside the shipped set that leaves the route
  unset is refused at model build. `DeclaredReplay` is exported from `lcm.solvers`.
- `ValueRead`, `ValueArtifactAddress`, `ValueArtifactKind`,
  `ValueConsumerAddress`, and `ValueInputChannel` are public through `lcm.solvers`, so a
  core program that reads next-period stored values can declare each access;
  `SolverBuildContext.solution_reachability.targets(period=..., source=...)` names the
  targets to declare.
- Retention now selects computation per exact artifact address. Replay alternatives and
  additive artifact programs declare `CoreProgram.retained_artifact_keys`; DCEGM,
  NB-EGM, NNBEGM, and external solvers avoid assembling outputs that the selected
  retention will discard.
- `ValueStore` and `ArtifactStore` expose per-entry `LoadState`. Metadata, omissions,
  coordinates, and whole-archive checksum verification do not materialize payloads;
  value-only inspection therefore does not load replay banks.
- `ValueStore`, `ArtifactStore`, and the `omissions` of `SolutionResult` admit a public
  mapping through one item traversal and check every raw address before inserting it:
  a Boolean period alias (`True` for `1`) is refused rather than merged into the exact
  integer coordinate, a repeated logical address is refused rather than contracted, and
  a mapping's key view is never consulted, so flat and nested forms are recognized from
  the items alone.
- The durable model fingerprint and the canonical-parameter digest hash every referenced
  array with its original rank and shape; a scalar array and a length-one vector with
  the same bytes are distinct identities, while memory order does not enter the digest.
  The model-fingerprint record version is 6.
- The model fingerprint is split at the boundary no parameter vector crosses.
  `fingerprint_model_structure` digests what a model fixes at build — topology, names,
  identities, artifact descriptors, per-period state axes, and the declared callables'
  semantics — and `fingerprint_model` combines that digest with the concrete grid
  support and canonical solution parameters read from the parameter vector. A `Model`
  hashes its structure once and reuses it, so an estimation loop no longer walks every
  declared user callable per solve; the walk had been the largest single cost of a warm
  solve, ahead of the solve itself.
- A model function may read an array constant's `shape`, `size`, `ndim` or `dtype` and
  still be fingerprintable. Those four are functions of the array the digest already
  covers, so binding them adds no state the fingerprint misses. The array's own
  descriptor is what earns the exemption rather than the attribute name, and the bound
  value must be the metadata it claims to be, so a `size` property on a type that is
  not an array still fails closed.
- The durable model fingerprint sees through beartype guards that a downstream
  package's own claw wraps around its model functions: such a guard is accepted only
  when beartype regenerates its code from the bound callee with the guard's own
  configuration, and the callee is what enters the identity.
- `SolutionResult.save()` flushes the archive through a writable handle before the
  atomic rename, so publication also succeeds on platforms that refuse to flush a
  read-only one.
- A result nobody references any more releases its arrays. The store constructors and
  the artifact plan walkers keep their working state in explicit arguments rather than
  in per-call closures: pylcm's beartype claw decorates every function definition,
  including one executed inside a call, and beartype memoizes each decorated function
  object for the rest of the process, so a per-call closure would pin the value
  entries or artifact leaves it closed over long after the result was dropped.
- External solvers can declare an `ExecutableReplayRoute` with durable plugin and route
  identities, period-specific artifact requirements, model-built artifact authorities,
  a mathematical preflight, and a JAX-transformable reader returning named
  `ActionOutput`. The engine canonicalizes required restored or caller-supplied entries
  once and passes the same immutable snapshot through validation, reader construction,
  and forward execution.
- An in-repository out-of-tree reference solver imports only public modules. It
  exercises a planner-owned program, a non-EGM continuation, a persistable
  plugin-defined replay PyTree, explicit non-persisted artifacts, lazy restoration into
  a freshly constructed model, custom replay, and fail-closed rejection of invalid
  artifacts.
- An omission names the artifact its solver declared. `SolutionResult.omissions` is
  enumerated from the model's own artifact authority, so a solver that publishes its
  own continuation key sees that key at its own cell under every retention, and no
  key the model never declared appears.
- A continuation published under a key its payload does not claim is refused where the
  producing regime and period are still known, naming both the publication key and the
  payload's own.

### Every built-in kernel on the public execution contract

- Every shipped period kernel — plain EGM, DC-EGM, NEGM, NB-EGM, NNBEGM (finite and
  adaptive), grid search, and the engine's terminal-carry wrapper — publishes a native
  core-program graph and returns a `KernelOutput`. The centralized legacy adapter is
  gone, and with it `require_legacy_kernel_result`, `normalize_kernel_output`,
  `KernelResult`, the `UNPLANNED` layout, and the post-hoc repair that moved a kernel's
  published value onto its template's placement. A value now lands in its declared
  placement or the solve fails.
- NEGM's outer sweep over the durable margin is one compiled program driven by
  `jax.lax.map` rather than a Python chunk loop, with `outer_batch_size` selecting the
  block width. Solved values are invariant to that width to within a few units in the
  last place; the support of the compiled DC-EGM adjuster at float32 is not, because
  each width is a separate XLA kernel, so support identity is asserted under float64
  only.
- NB-EGM reads its continuation once per branch equivalence class rather than once per
  discrete action, and a solve retaining only values never compiles or lowers the replay
  program.

### A public contract for out-of-tree solvers

- A solver can be written against `lcm.solvers`, `lcm.solver_api`, `lcm.typing` and
  `lcm.grids` alone. Those modules now export the execution-contract types a solver
  constructs (`CoreProgram`, `CoreBuildContext`, `CoreExecutionRequirements`,
  `CoreExecutionDisposition`, `ProgramScope`, `StreamableProductAxis`,
  `ReductionSemantics`, `OutputRole`, `StateAxesLeading`, `PeriodKernel`,
  `StateActionSpace`), the continuation types and helpers (`ContinuationSpec`,
  `EGMContinuationSpec`, `EGMContinuationLayout`, `ContinuationArtifact`,
  `period_to_continuation_target`, `target_period_grid`, `union_free_params`,
  `union_fixed_params`), the parameter aliases (`FlatParams`, `FlatRegimeParams`,
  `EconFunction`, `EconFunctionsMapping`), and `ContinuousGrid`. The exact-version
  persistence, replay, and conformance contract is documented in
  [Custom solvers](reference/custom_solvers.md).
- `Solver.requires_continuation` is replaced by `Solver.required_continuation_keys`, a
  frozenset of `ArtifactKey`. Model building matches every declared key against what
  each reachable target publishes and refuses the model, naming both regimes and the
  demanded version, before anything compiles.
- The rolling continuation channel is keyed rather than concrete. A period kernel may
  publish any payload satisfying the `ContinuationArtifact` protocol under its own
  versioned key, and the engine stores and rolls it without reading its fields.
- Every regime declares one replay route, `SimulationPhase.replay_route`, carrying a
  `ReplayMode` of `EXACT_REPLAY`, `VALID_RECOMPUTATION`, or `UNSUPPORTED`, the exact
  payload class it retains, and the reader that consumes it. External routes now supply
  their own model-verifiable authorities, preflight validator, and JAX-transformable
  reader. Forward simulation dispatches on that declaration instead of on the class of
  whatever payload a solve happened to keep.

### Tile-local NB-EGM ride-along execution

- A regime carrying ride-along co-states solves each period in one tile-local `NBEGM`
  core: every cell block's transition-aware continuation read (the complete expectation
  over reachable targets and stochastic nodes, on the savings grid) is consumed by that
  block's envelope solve inside the same compiled body, so the expected-continuation
  stacks over every cell are never a complete array and never a core argument. The
  period kernel publishes a native two-program graph with planned outputs: `main` for a
  values-only solve (the value array and the carry) and `replay` for a solve retaining
  replay artifacts (adding the consumption policy and the conditional branch banks). A
  direct scalar oracle in the test suite, independent of the production expectation and
  envelope code, replaces the split continuation and envelope cores; the compile-only
  fused replay experiment is replaced by a per-period core memory analyzer that lowers
  the production programs.

### Gated edges into targets with disjoint activity windows

- Simulation reads a gated edge's gate references and leg fallbacks only in the periods
  where that edge's target is active. A regime declaring two edges whose targets are
  active over disjoint age windows no longer fails with a `KeyError` for a fallback
  regime the landing period never solved (#434). The per-period reference set is
  recorded on the canonical regime's simulation phase, and both the ahead-of-time
  lowering and the runtime call consult it.

### PR #433 execution planning and result convergence

- `Model.solve()` returns a `SolutionResult` and is the only public solve entry point.
  `solve_result()`, mapping and tuple returns, `return_simulation_policy`, and
  `return_dissolution_flags` are removed; `simulate(solution=...)` consumes the complete
  result, and omitting `solution` solves automatically. The result carries values,
  replay artifacts, metadata, and explicit omission reasons, and the model that produced
  it authenticates every value and replay cell on simulation.
- One native `CoreProgram` graph per `GridSearch` period kernel is the sole authority
  for each core's function, argument builder, execution requirements, value reads,
  output roles, execution disposition, and reason. Eager, JIT, ahead-of-time, liveness,
  output-layout, and period-replay paths resolve the same graph through one seam;
  unmigrated endogenous-grid kernels cross one fail-closed legacy adapter. A kernel
  publishing both a native graph and a legacy declaration is rejected at build.
- Streamed action reduction is planned per program with an explicit disposition and
  reason. Expected-value (EV1) reductions stay dense by disposition: blockwise grouping
  changes the canonical floating-point reduction order. The transition ledger in
  `docs/development/architecture_transition_ledger.md` records each remaining bridge with its retirement condition.
- The fp32/fp64 candidate certificate binds the native graph; what it checks is
  listed in `docs/development/certification.md`.
- The backward-induction diagnostics fold combines per-period scalars across value
  arrays with different device placements: a planned single-device layout is committed,
  and a mesh-sharded neighbour is moved onto the running flag's placement before it is
  combined.
- A gated edge into a stateless target is gated in solve: the source's continuation
  applies the gate and the leg fallbacks to the target's folded channel stack, so a
  closed gate pays the projected fallback. Previously the dense action reduction
  silently reduced over the channel axis and the source always paid the target's own
  value.

### PR #390 maintainer-review follow-up

- `ConsumptionSavingsRegime` and `NestedConsumptionSavingsRegime` declare the DAG roles
  the endogenous-grid solvers need — the liquid state, consumption action, resources
  node, and post-decision node, plus an outer continuous margin for the nested form —
  while retaining an arbitrary regime function DAG. `EGM`, `DCEGM`, and `NEGM` carry
  numerical configuration only and read their role names from the regime that binds
  them, so an endogenous-grid solver on a plain `Regime` is rejected at construction.
  `Regime` with `GridSearch` is unchanged.
- Every solver now participates in model-stage and build-stage validation through the
  common solver contract. Plain `EGM` rejects constraints, discrete/process axes,
  incompatible terminal targets, and a post-decision function that is not resources
  minus the continuous action before solving.
- DC-EGM semantic validation is independent of native exact-kernel presence.
  Exact-backend capability is checked only after the regime satisfies the model
  contract; exact-only tests declare that requirement explicitly, and CI records their
  node IDs and skip reasons on kernel-less platforms.
- Cross-regime endogenous-grid continuation calls preserve target-regime parameter
  identity for both runtime and fixed parameters.
- Upper-envelope selection uses typed backend configurations (`ExactEnvelope`,
  `FUESEnvelope`, `RFCEnvelope`, `LTMEnvelope`, and `MSSEnvelope`). Selecting the exact
  backend requires a loadable native kernel during model construction.
- EGM continuation templates and their static layouts are bundled in one
  `EGMContinuationSpec`, and GridSearch/terminal carries are published only for
  reachable targets that have an incoming endogenous-grid consumer.
- Simulation-policy host copies and retention are demand-driven. When an off-grid policy
  replacement is accepted, the reported value is the canonical value attained by that
  same emitted action.
- NEGM locates its durable carry axis by name rather than declaration order and checks
  utility separability through the complete composed utility DAG.
- Negative Euler targets fail loudly, numerical marginal-utility inversion expands its
  initial bracket, and ordinary one-dimensional continuation reads use nearest-segment
  extrapolation outside support.

### Fixes

- Points supplied through params for `IrregSpacedGrid(n_points=...)` are checked before
  any solve or simulate work: an array that is not one-dimensional, does not hold
  exactly `n_points` values, or is not finite and strictly ascending raises
  `InvalidParamsError` naming `params.<regime>.<name>.points`.

- The marginal a brute (`GridSearch`) child publishes to an endogenous-grid parent is
  one-sided next to a feasibility boundary. A central difference straddling an
  infeasible state said nothing, so the first feasible state above a borrowing
  constraint carried a zero marginal and biased the parent's Euler inversion toward
  over-consumption there.

- A constraint reading an auto-named `next_<state>` (the NEGM budget cut on the next
  durable stock) no longer breaks `simulate()`. The initial-conditions feasibility
  check, its per-constraint diagnostic, and the additional-target pool now resolve that
  name the way the within-period decision does.

- `envelope="mss"`: a value decrease no larger than rounding noise is no longer read as
  a branch boundary. Along a near-linear tail the sign of the difference between
  consecutive candidate values is set by rounding, and splitting there silently dropped
  the top of the published row. A candidate whose value is not finite now costs only its
  own nodes instead of poisoning every node it covers with NaN.

- `envelope="exact"`: a handover between two links the pair's arithmetic cannot separate
  is refused rather than placed at a fabricated abscissa.

- An endogenous-grid regime reads its continuation on the grid the *target* regime
  tabulates at period `t+1`, not on its own period-`t` grid. The two differ whenever the
  target is a different regime whose grid differs, or whenever an `AgeSpecializedGrid`
  moves the nodes with age; before, such a model either raised on the length mismatch or
  published values inverted against the wrong abscissae. A target that does not carry
  the state now raises instead of falling back.

- `EGM` and `TwoAssetEGM` validate their regime when the model is built: the number of
  continuous states, the declared roles, and — for the two-asset solver — the retirement
  boundary target. The errors name the regime's own state names and the field that fixes
  them.

### `EGM` solves the law the regime declares

- `EGM` reads the two quantities the Euler inversion needs — where a level of savings
  lands next period, and how that landing point moves when savings move — off the
  regime's own transition, composed through the post-decision node and differentiated
  there. It previously rebuilt `(1 + r) * savings + income` from two parameters resolved
  by name, so every term the modeller declared outside that form was silently discarded
  and the solver published a policy for a model its user had not written. A per-period
  fixed cost, a means test, or a balance-dependent return now reaches the inversion like
  any other term.

- **Breaking:** `return_param` and `income_param` are gone. `EGM` takes
  `post_decision_function=` in their place, naming the function in `Regime.functions`
  that computes the end-of-period balance the liquid state's transition is written
  through. A model that renames every parameter in its laws now solves with no
  solver-side declaration at all.

- **Breaking:** the borrowing corner is the savings grid's lower bound rather than zero,
  so a household allowed to borrow is no longer solved as one that is not. A grid
  starting at zero reproduces the previous arithmetic exactly.

- Two laws are now refused instead of solved wrongly. A law reaching a state or action
  other than through the post-decision node is not a function of savings, so neither
  reading exists; it is named at model build rather than failing deep inside `dags`. A
  law whose landing points do not ascend strictly with savings breaks the interpolation
  back onto the regular grid, which returns quietly wrong numbers rather than raising —
  a falling law is now told it falls, a flat one that it is flat.

### Solver naming

- The endogenous-grid solvers are named by the problem they solve rather than by the
  dimension count they were built around: `OneAssetEGM` is now `EGM` and `TwoDimEGM` is
  now `TwoAssetEGM`. There are no aliases.

- `TwoAssetEGM` takes the regime's two continuous states by name — `liquid_state=` and
  `pension_state=` — instead of requiring them to be spelled `liquid` and `pension`.

- The refinement argument is `envelope=` on both `TwoAssetEGM` and `DCEGM` (was
  `upper_envelope=`). The `_lcm/egm/upper_envelope/` package keeps its name: it is the
  FUES backend, not the field.

### Platform support

- There is no `metal` / `tests-metal` pixi environment: macOS runs on CPU, and
  Apple-Silicon GPU acceleration is not installable from this project.

### Phase grammar, cross-regime transitions, and model-level regime slots

- `Phased(solve=..., simulate=...)` gives any regime-slot value a per-phase variant; a
  bare value broadcasts to both phases. Carried states —
  `Phased(solve=callable, simulate=Grid)` in `states` — are derived functions during
  backward induction and genuine seeded-and-evolved states in simulation. See the
  [phase grammar](docs/explanations/phase_grammar.ipynb) explanation.

- `fixed_transition(state_name)` marks a fixed state (identity law) in
  `state_transitions`. The `None` spelling for fixed states is removed; a regime-level
  `None` now masks a model-level entry instead.

- Regime transitions take a third form: a per-target dict
  `{target_regime: StochasticTransition(func=prob_func)}` whose key set declares the regime's
  reachable targets — omitted regimes are structurally unreachable. Per-target dicts in
  `state_transitions` hand state values across regime boundaries, including into states
  the source regime does not carry and across grids that differ between regimes.

- A bare callable or bare `StochasticTransition` on `Regime.transition` declares
  conservative support over every regime active in the next period, so every temporally
  compatible candidate must have a valid state handoff (a carried state, a
  deterministic/stochastic law, or an explicit target-local/entry law). Use a per-target
  mapping to declare narrower support instead. Runtime transition probabilities of zero
  do not narrow this topology — only the declared form does.

- Model-level regime slots:
  `Model(functions=..., constraints=..., states=..., state_transitions=..., actions=...)`
  declares shared structure once and merges it into every regime under the
  exactly-one-level rule. Broadcast states and actions are pruned per regime by DAG
  reachability; `model.pruned_variables` records the result.

- `model.user_regimes` holds plain `lcm.regime.Regime` instances, finalized at model
  build (model-level slots merged, the model-level Koopmans aggregator and certainty
  equivalent injected into non-terminal regimes, completeness validated).

### Per-target parameters

- Per-target transition parameters nest under the target regime's name in the params
  template — `template[regime][target][func][param]` — replacing the `to_<target>_…`
  spelling. Param qnames parallel engine function qnames.

- Parameters resolve at four levels, most to least specific: target / function (one
  value broadcasts over the law's targets) / regime / model. Exactly one level per
  parameter; multi-level specifications are ambiguity errors.

- Canonical flat params always key transition-law params per target, every target of a
  broadcast value sharing one leaf object. A coarse regime transition is evaluated once
  and shared, so it takes no per-target parameters.

- Model-level `derived_categoricals` follow the exactly-one-level rule of the other
  model-level slots: a name declared at model level and regime level is an ambiguity
  error, also when the grids match.

### State-conditioned stochastic processes

- A continuous stochastic process may condition its `sigma` on a discrete regime state
  via `sigma=StateConditioned(on="<discrete state>", by={<category>: sigma})`. The
  declaration stands where the scalar would, so which parameter is conditioned is
  explicit and there is no way to give that parameter twice.

  Every category shares one set of nodes, placed from the widest value in `by` — the
  narrowest axis that still covers all of them. The per-category values move no nodes;
  each row is evaluated directly at the from-value with the value for the time-$t$
  category, with no precomputed-row interpolation. This expresses regime-switching
  income risk and stochastic volatility.

  Supported for the CDF-binned `NormalIIDProcess` (`gauss_hermite=False`) and
  `TauchenAR1Process`, whose transition probabilities carry `sigma`. Gauss-Hermite node
  placement and Rouwenhorst are refused when the model is built, their fixed-node
  kernels having no channel to carry it. A `by` whose values are not all finite and
  positive is refused at construction.

  Solving and simulating use the same conditioned law. Every grid parameter must be
  fixed at construction, and the conditioning state must map its categories to the same
  integer codes in every regime that carries it. Current-regime conditioning only. See
  `lcm_examples/stochastic_volatility.py`.

### Perceived versus actual transitions in simulation

- A simulated agent prices its continuation under the law it *believes*, while the world
  it moves through follows the law that is *true*. `Phased` state transitions accept
  `StochasticTransition` laws, so perceived mortality, perceived health or income risk, and
  misread policy rules are expressible: give the `solve` variant the agent's beliefs and
  the `simulate` variant the data-generating process. See the phase-grammar explanation
  in the docs.

  The simulated state-action value is assembled from two halves. Today's payoff and
  feasible set — period utility, constraints, the Koopmans aggregator — come from the
  simulate phase, because they are known when the action is chosen. The continuation —
  next-period kernels, regime-transition probabilities, and every helper they read —
  comes from the solve phase, because the future is only perceived and the value
  function was solved under those beliefs. The realized draw is unchanged and still
  follows the simulate laws.

  The two phases need not agree on whether a law is stochastic: a deterministic law is a
  degenerate kernel, so an agent may perceive risk where there is none, or treat as
  certain a transition that is not.

  Constraints must be phase-invariant through their whole dependency chain. A constraint
  that reaches a `Phased` helper or law of motion is rejected when the model is built,
  because a phase-specific feasible set would let the simulated agent choose actions its
  value function was never computed for.

  **Behaviour change.** A model's numbers are unchanged unless a `Phased` function lies
  in the dependency ancestry of a continuation transition, or of a `next_<state>` read
  by period utility or feasibility. The solve phase is untouched, and for every
  phase-invariant name both phases hold the same function. Models that do have such a
  dependency change by design: the helper was resolved from the wrong phase. That
  pattern was reachable before this release through a `Phased` helper under a
  phase-invariant law, so the correction can move published results.

  Both variants of a `Phased` stochastic law are validated numerically; before, only one
  of them was. A per-target dict inside `Phased` must be per-target in both phases and
  cover the same targets.

### Discrete-continuous choice: DC-EGM, NEGM, and taste shocks

- Adds the DC-EGM solver (Iskhakov, Jørgensen, Rust & Schjerning 2017) as a per-regime
  alternative to grid search: `Regime(solver=lcm.DCEGM(...))`. Euler-equation inversion
  on an exogenous savings grid with a fast upper-envelope scan (Dobrescu & Shanker 2022)
  — no consumption grid enters the solve, and the credit-constrained segment is exact.
  Requires declared `resources`, post-decision, and `inverse_marginal_utility` regime
  functions; the model contract is validated at `Model` construction. Supports discrete
  states and actions, EV1 taste shocks, stochastic processes, and passive continuous
  states. Forward simulation works with grid-restricted consumption (the intrinsic
  budget constraint is applied as a feasibility mask).

- Adds regime-level EV1 taste shocks as a model property:
  `Regime(taste_shocks=lcm.ExtremeValueTasteShocks())` with the scale as the runtime
  param `{"taste_shocks": {"scale": ...}}`. The solve aggregates discrete actions by the
  smoothed expected maximum and simulation draws the discrete action by Gumbel-max —
  identical solutions under either solver.

- Promotes the Iskhakov et al. (2017) retirement model to
  `lcm_examples.iskhakov_et_al_2017` (brute-force and DC-EGM variants) with an
  explanation notebook comparing the two solvers.

- Files and pickles written by an earlier pylcm are not read. `lcm.load_legacy_solution`
  is removed: a value-only HDF5 file is refused like any file without a solution
  manifest. A tuning record (`TunedSettings.from_json`) must carry every field the
  current writer writes. Solution archives, snapshots, period captures, component plans
  and fragments refuse another format version as before. The removed keywords
  `simulate_draws=` and `fold=` of the stochastic processes now fail as any unknown
  keyword does, without a hint naming their replacement.

## 0.0.1

### Initial Release

- First public release of PyLCM.

- Includes core functionality:

  - Specification of finite-horizon discrete-continuous choice models with an arbitrary
    number of discrete and continuous states and actions.

  - Linearly and Log-linearly spaced grids that approximate continuous states and
    actions.

  - Linear interpolation and extrapolation of the value function for continuous states.

  - Grid search (brute-force) for finding the optimal continuous policy.

  - Stochastic state transitions for discrete states which may depend on other discrete
    states and actions.

- Built with contributions from the PyLCM team.

### Contributions

Thanks to everyone who contributed to this release:

- {ghuser}`hmgaudecker`

  Initiated and drove the development agenda for PyLCM, ensuring strategic direction and
  alignment. He actively steered the project, facilitated collaboration, and secured
  funding to support core development. Additionally, he reviewed pull requests and
  provided feedback on the internal and external code structure and design.

- {ghuser}`janosg`

  Designed and implemented the initial prototype of PyLCM, laying the foundation for its
  development. He onboarded {ghuser}`timmens` and played a key role in shaping the
  project's direction. After stepping back from active development, he contributed to
  implementation discussions and later provided guidance on architectural decisions.

- {ghuser}`timmens`

  Took over development of PyLCM, expanding its functionality with key features like the
  simulation function, extrapolation capabilities, and special arguments. He led
  extensive refactoring to improve code clarity, maintainability, and testability,
  making the package easier to develop and extend. His contributions also include
  improved documentation, type annotations, static type checking, and the introduction
  of example and explanation notebooks.

- {ghuser}`mj023`

  Analyzed and optimized PyLCM's performance on the GPU, profiling execution and
  examining the computational graph of JAX-compiled functions. He fine-tuned the `solve`
  function's just-in-time compilation to reduce runtime and improve efficiency.
  Additionally, he compared PyLCM's performance against similar libraries, providing
  insights into its computational efficiency.

- {ghuser}`mo2561057`

  Added tests for the model processing and fully discrete models.

- {ghuser}`MImmesberger`

  Added checks to test PyLCM's results against analytical solutions.

#### Early contributors

- {ghuser}`segsell`

- {ghuser}`ChristianZimpelmann`

- {ghuser}`tobiasraabe`
