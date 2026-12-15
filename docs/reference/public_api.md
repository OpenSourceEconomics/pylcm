---
title: Public API index
---

# Public API index

This curated index covers the names exported from the top-level `lcm` and `lcm.solvers`
namespaces and the explicit public submodule surfaces below. It is a
navigation-completeness check, not an exhaustive semantic specification: constructor
fields, behavioral contracts, and the correctness of destinations require page-specific
documentation and tests.

## Model and economic declarations

| Public name                                                                                          | Canonical documentation                                            |
| ---------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| [`lcm.Model`](model_and_regime.md#api-model)                                                         | Model assembly and execution                                       |
| [`lcm.ModelDeclarations`](runtime_and_results.md#api-model-declarations)                             | Resolved model declarations                                        |
| [`lcm.FunctionDeclaration`](runtime_and_results.md#api-model-declarations)                           | Declared function signature and inputs                             |
| [`lcm.InitialNodes`](model_and_regime.md#api-initial-nodes)                                          | Explicit coordinates of admissible starts                          |
| [`lcm.CompositeState`](model_and_regime.md#api-composite-state)                                      | Reachable tuples of discrete member states                         |
| [`lcm.PeriodCandidate`](model_and_regime.md#api-period-candidate-lowering)                           | Exact primary ranked-width request                                 |
| [`lcm.LoweredPeriodCandidate`](model_and_regime.md#api-period-candidate-lowering)                    | Immutable descriptors and raw unoptimized IR                       |
| [`lcm.Regime`](model_and_regime.md#api-regime)                                                       | General regime                                                     |
| [`lcm.CompositionAction`](model_and_regime.md#api-current-exits)                                     | The members' decision on the composition                           |
| [`lcm.Destination`](model_and_regime.md#api-current-exits)                                           | Destination regime and landing states of a member                  |
| [`lcm.Consent`](model_and_regime.md#api-current-exits)                                               | Formation by consent                                               |
| [`lcm.Counterparty`](model_and_regime.md#api-current-exits)                                          | The other agent at a formation                                     |
| [`lcm.PCOnActions`](model_and_regime.md#api-current-exits)                                           | Unilateral divorce: participation constraints on actions           |
| [`lcm.PCOnWeight`](model_and_regime.md#api-current-exits)                                            | Unilateral divorce: participation constraints on the Pareto weight |
| [`lcm.MutualConsent`](model_and_regime.md#api-current-exits)                                         | Mutual consent divorce                                             |
| [`lcm.Transfer`](model_and_regime.md#api-current-exits)                                              | Divorce transfer the members can shift                             |
| [`lcm.ExecutionConfig`](runtime_and_results.md#execution-configuration)                              | Devices, budget, sharded states, widths, donation                  |
| [`lcm.InvariantBlockSchedule`](runtime_and_results.md#execution-configuration)                       | Period- or block-major invariant schedule                          |
| [`lcm.ConsumptionSavingsRegime`](consumption_savings.md#api-consumption-savings-regime)              | One liquid margin                                                  |
| [`lcm.NestedConsumptionSavingsRegime`](consumption_savings.md#api-nested-consumption-savings-regime) | Liquid plus outer margin                                           |
| [`lcm.LiquidMargin`](consumption_savings.md#api-liquid-margin)                                       | Liquid roles                                                       |
| [`lcm.OuterContinuousMargin`](consumption_savings.md#api-outer-continuous-margin)                    | Outer roles                                                        |
| [`lcm.NetOfAdjustmentCost`](consumption_savings.md#api-liquid-margin)                                | Resources composition                                              |
| [`lcm.post_decision_lower_bound`](consumption_savings.md#api-post-decision-lower-bounds)             | Checkable borrowing bound                                          |
| [`lcm.outer_unchanged`](consumption_savings.md#api-outer-continuous-margin)                          | Identity no-adjustment sentinel                                    |
| [`lcm.cash_on_hand_with_subsidy`](case_pieces.md)                                                    | Supported case-piece fixed form                                    |
| [`lcm.liquid_law_from_resources`](consumption_savings.md)                                            | Conventional liquid law                                            |
| [`lcm.liquid_law_from_savings`](consumption_savings.md)                                              | Conventional savings-written liquid law                            |
| [`lcm.ExtremeValueTasteShocks`](model_and_regime.md#api-extreme-value-taste-shocks)                  | EV1 discrete-choice shocks                                         |
| [`lcm.EULER_GAMMA`](model_and_regime.md#api-euler-gamma)                                             | Mean of a standard Gumbel draw                                     |

## Graph inspection and regime analysis

| Public name                                            | Canonical documentation                                                                                  |
| ------------------------------------------------------ | -------------------------------------------------------------------------------------------------------- |
| `lcm.graphs.digraph`, `Model.to_networkx`              | [Temporal regime graph](runtime_and_results.md#inspecting-the-temporal-regime-graph)                     |
| `lcm.graphs.analyze_regime_structure`                  | [Typed regime-structure analysis](../user_guide/regime_checker.md#check-your-model)                      |
| `lcm.graphs.LinearRegimeCostModel`                     | [Alternative linear objectives](../user_guide/regime_checker.md#which-layout-is-recommended)             |
| `lcm.graphs.RegimeAnalysisResult`                      | [Immutable result, recommendations and report writing](../user_guide/regime_checker.md#check-your-model) |
| `lcm.graphs.RegimeCandidate`, `lcm.graphs.RegimeBlock` | [Direct candidate and computational-block inspection](../user_guide/regime_checker.md#check-your-model)  |
| `lcm.graphs.StatusLane`                                | [Status splitting](../user_guide/regime_checker.md#read-the-result)                                      |
| `lcm.graphs.RegimeCheck`, `lcm.graphs.RegimeCost`      | [Scoped checks and structural costs](../user_guide/regime_checker.md#read-the-result)                    |
| `lcm.graphs.find_regimes`                              | [Dictionary compatibility helper](../user_guide/regime_checker.md#check-your-model)                      |

## Grids, categories, and processes

| Public name                                                                             | Canonical documentation              |
| --------------------------------------------------------------------------------------- | ------------------------------------ |
| [`lcm.shocks`](shocks.md)                                                               | Named IID laws and integration rules |
| [`lcm.AgeGrid`](grids_and_processes.md#api-lifecycle-and-categorical-grids)             | Lifecycle grid                       |
| [`lcm.categorical`](grids_and_processes.md#api-lifecycle-and-categorical-grids)         | Category declaration                 |
| [`lcm.characteristics`](grids_and_processes.md#api-lifecycle-and-categorical-grids)     | Checked category characteristics     |
| [`lcm.category_with`](grids_and_processes.md#api-lifecycle-and-categorical-grids)       | Category code from characteristics   |
| [`lcm.DiscreteGrid`](grids_and_processes.md#api-lifecycle-and-categorical-grids)        | Discrete outcome grid                |
| [`lcm.LinSpacedGrid`](grids_and_processes.md#api-continuous-grids)                      | Linear grid                          |
| [`lcm.LogSpacedGrid`](grids_and_processes.md#api-continuous-grids)                      | Log grid                             |
| [`lcm.IrregSpacedGrid`](grids_and_processes.md#api-continuous-grids)                    | Explicit irregular grid              |
| [`lcm.GridBreakpoint`](grids_and_processes.md#api-continuous-grids)                     | Piecewise-grid boundary              |
| [`lcm.PiecewiseLinSpacedGrid`](grids_and_processes.md#api-continuous-grids)             | Piecewise linear grid                |
| [`lcm.PiecewiseLogSpacedGrid`](grids_and_processes.md#api-continuous-grids)             | Piecewise log grid                   |
| [`lcm.ConditionalAction`](grids_and_processes.md#api-continuous-grids)                  | Action active under some codes       |
| [`lcm.UniformIIDProcess`](grids_and_processes.md#api-stochastic-processes)              | IID uniform process                  |
| [`lcm.NormalIIDProcess`](grids_and_processes.md#api-stochastic-processes)               | IID normal process                   |
| [`lcm.JointNormalIIDProcess`](grids_and_processes.md#api-stochastic-processes)          | Named correlated IID normal shocks   |
| [`lcm.LogNormalIIDProcess`](grids_and_processes.md#api-stochastic-processes)            | IID log-normal process               |
| [`lcm.NormalMixtureIIDProcess`](grids_and_processes.md#api-stochastic-processes)        | IID normal mixture                   |
| [`lcm.TauchenAR1Process`](grids_and_processes.md#api-stochastic-processes)              | Tauchen AR(1)                        |
| [`lcm.RouwenhorstAR1Process`](grids_and_processes.md#api-stochastic-processes)          | Rouwenhorst AR(1)                    |
| [`lcm.TauchenNormalMixtureAR1Process`](grids_and_processes.md#api-stochastic-processes) | Mixture AR(1)                        |
| [`lcm.StateConditioned`](grids_and_processes.md#api-stochastic-processes)               | State-conditioned process parameters |

## Transitions, phases, and structured declarations

| Public name                                                                    | Canonical documentation             |
| ------------------------------------------------------------------------------ | ----------------------------------- |
| [`lcm.StochasticTransition`](transitions.md#api-state-transitions)             | Stochastic transition wrapper       |
| [`lcm.AdditiveShockTransition`](transitions.md#api-additive-shock-transitions) | Additive continuous-state shock law |
| [`lcm.Transition`](transitions.md#api-regime-transitions)                      | Graph edges with their regime law   |
| [`lcm.JointTransition`](transitions.md#api-joint-transitions)                  | Shared-draw joint law               |
| [`lcm.ByAge`](transitions.md#api-dated-regime-transitions)                     | Numerical laws by exact source age  |
| [`lcm.AgeRange`](transitions.md#api-dated-regime-transitions)                  | Half-open age interval              |
| [`lcm.ByPeriod`](transitions.md#api-dated-regime-transitions)                  | Numerical laws by source period     |
| [`lcm.PeriodRange`](transitions.md#api-dated-regime-transitions)               | Half-open period interval           |
| [`lcm.Periods`](transitions.md#api-dated-regime-transitions)                   | Explicit source periods             |
| [`lcm.DeterministicTransition`](transitions.md#api-state-transitions)          | Deterministic transition wrapper    |
| [`lcm.deterministic_transition`](transitions.md#api-state-transitions)         | Deterministic transition decorator  |
| [`lcm.stochastic_transition`](transitions.md#api-state-transitions)            | Stochastic transition decorator     |
| [`lcm.fixed_transition`](transitions.md#api-state-transitions)                 | Identity law                        |
| [`lcm.AgeSpecializedFunction`](transitions.md#api-age-specialization)          | Age-varying function                |
| [`lcm.AgeSpecializedGrid`](transitions.md#api-age-specialization)              | Age-varying grid                    |
| [`lcm.PeriodSpecializedFunction`](../user_guide/period_time.md)                | Period-varying function             |
| [`lcm.PeriodSpecializedGrid`](../user_guide/period_time.md)                    | Period-varying grid                 |
| [`lcm.Phased`](transitions.md#api-solve-and-simulation-phases)                 | Solve/simulate variants             |
| [`lcm.Condition`](conditions.md)                                               | Structured Boolean expression       |
| [`lcm.ref`](conditions.md#api-condition-syntax)                                | Named reference                     |
| [`lcm.implies`](conditions.md#api-condition-syntax)                            | Conditional requirement             |
| [`lcm.case_boundary`](case_pieces.md#api-boundary-predicate)                   | Structured case boundary            |
| [`lcm.piece`](case_pieces.md#api-piece-formulas)                               | Piece decorator                     |
| [`lcm.smooth_helper`](case_pieces.md#api-piece-formulas)                       | Reviewed smooth-helper attestation  |
| [`lcm.affine_breakpoint`](piecewise_affine.md#api-affine-breakpoint)           | Schedule breakpoint                 |
| [`lcm.piecewise_affine`](piecewise_affine.md)                                  | Piecewise-affine schedule           |

## Temporal parameters

| Public name                                                          | Canonical documentation       |
| -------------------------------------------------------------------- | ----------------------------- |
| [`lcm.TimeVarying`](../user_guide/period_time.md)                    | Labelled temporal values      |
| [`lcm.time_varying_params`](../user_guide/period_time.md)            | Managed temporal selection    |
| [`lcm.UnlabelledTimeParameterWarning`](../user_guide/period_time.md) | Unchecked manual time mapping |

## Preferences, results, and persistence

| Public name                                                                     | Canonical documentation          |
| ------------------------------------------------------------------------------- | -------------------------------- |
| [`lcm.LinearAggregator`](../methods/preferences.md)                             | Linear Koopmans form             |
| [`lcm.CESAggregator`](../methods/preferences.md)                                | CES Koopmans form                |
| [`lcm.Decoupled`](../methods/preferences.md)                                    | Choose with one W, store another |
| [`lcm.CertaintyEquivalent`](../methods/preferences.md)                          | Certainty-equivalent contract    |
| [`lcm.LinearExpectation`](../methods/preferences.md)                            | Linear lottery reduction         |
| [`lcm.PowerMean`](../methods/preferences.md)                                    | Power-mean reduction             |
| [`lcm.QuasiArithmeticMean`](../methods/preferences.md)                          | Quasi-arithmetic reduction       |
| [`lcm.SimulationResult`](runtime_and_results.md#api-simulation-result)          | Deferred simulation result       |
| [`lcm.PolicyLookup`](runtime_and_results.md#api-policy-lookup)                  | Per-period policy lookup result  |
| [`lcm.save_solution`](runtime_and_results.md#api-standalone-persistence)        | Save a complete solution         |
| [`lcm.load_solution`](runtime_and_results.md#api-standalone-persistence)        | Load a complete solution lazily  |
| [`lcm.load_legacy_solution`](runtime_and_results.md#api-standalone-persistence) | Read the old value-only format   |
| [`lcm.SolveSnapshot`](runtime_and_results.md#api-standalone-persistence)        | Solve diagnostic snapshot        |
| [`lcm.SimulateSnapshot`](runtime_and_results.md#api-standalone-persistence)     | Simulation diagnostic snapshot   |
| [`lcm.load_snapshot`](runtime_and_results.md#api-standalone-persistence)        | Load diagnostic snapshot         |
| [`lcm.__version__`](public_api.md)                                              | Installed pylcm version          |

## Explicit public submodule surfaces

| Public name                                                                         | Canonical documentation             |
| ----------------------------------------------------------------------------------- | ----------------------------------- |
| [`lcm.persistence.PeriodCapture`](runtime_and_results.md#api-period-capture)        | Selected production period capture  |
| [`lcm.persistence.PeriodCaptureRecord`](runtime_and_results.md#api-period-capture)  | Completed or entry-only evidence    |
| [`lcm.persistence.CapturedPeriodReplay`](runtime_and_results.md#api-period-capture) | Strict replay qualification         |
| [`lcm.persistence.load_period_capture`](runtime_and_results.md#api-period-capture)  | Inspect verified numerical captures |

Most user-facing names are re-exported from `lcm`. These deliberately public submodule
surfaces remain outside that top-level namespace:

| Public name                                                                                                | Canonical documentation                           |
| ---------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| [`lcm.component_jobs.ComponentJobPlan`](../user_guide/component_jobs.md#plan-once)                         | Immutable component campaign manifest             |
| [`lcm.component_jobs.CollectedComponentJobs`](../user_guide/component_jobs.md#collect-the-complete-result) | Complete collected solution and simulation        |
| [`lcm.component_jobs.plan_component_jobs`](../user_guide/component_jobs.md#plan-once)                      | Assign original codes and publish a plan          |
| [`lcm.component_jobs.load_component_job_plan`](../user_guide/component_jobs.md#run-one-worker-per-job)     | Read the shared plan                              |
| [`lcm.component_jobs.run_component_job`](../user_guide/component_jobs.md#run-one-worker-per-job)           | Run one job and atomically publish its fragment   |
| [`lcm.component_jobs.collect_component_jobs`](../user_guide/component_jobs.md#collect-the-complete-result) | Verify fragments and collect the full result      |
| [`lcm.params.MappingLeaf`](../user_guide/parameters.md)                                                    | Mapping parameter leaf                            |
| [`lcm.params.SequenceLeaf`](../user_guide/parameters.md)                                                   | Sequence parameter leaf                           |
| [`lcm.params.UserMappingLeaf`](../user_guide/parameters.md)                                                | User mapping parameter leaf                       |
| [`lcm.params.UserSequenceLeaf`](../user_guide/parameters.md)                                               | Sequence parameter leaf                           |
| [`lcm.params.as_leaf`](../user_guide/parameters.md)                                                        | Explicit parameter-leaf wrapper                   |
| [`lcm.params.TimeVarying`](../user_guide/period_time.md)                                                   | Labelled temporal values                          |
| [`lcm.params.time_varying_params`](../user_guide/period_time.md)                                           | Managed temporal selection                        |
| [`lcm.params.UnlabelledTimeParameterWarning`](../user_guide/period_time.md)                                | Unchecked manual time mapping                     |
| [`lcm.koopmans_aggregation.KoopmansAggregator`](../methods/preferences.md)                                 | Koopmans-form base contract                       |
| [`lcm.solver_api.ResultRetention`](runtime_and_results.md#api-solution-result)                             | Solution result retention                         |
| [`lcm.solver_api.LoadState`](runtime_and_results.md#api-solution-result)                                   | Per-entry materialization state                   |
| [`lcm.solver_api.ValueStore`](runtime_and_results.md#api-solution-result)                                  | Lazy addressed value store                        |
| [`lcm.solver_api.ArtifactKey`](runtime_and_results.md#api-solution-result)                                 | Versioned artifact identity                       |
| [`lcm.solver_api.ArtifactRef`](runtime_and_results.md#api-solution-result)                                 | Period/regime artifact address                    |
| [`lcm.solver_api.ArtifactStore`](runtime_and_results.md#api-solution-result)                               | Immutable artifact store                          |
| [`lcm.solver_api.ArtifactChannel`](custom_solvers.md)                                                      | Artifact semantic channel                         |
| [`lcm.solver_api.ArtifactDescriptor`](custom_solvers.md)                                                   | Descriptive persisted schema                      |
| [`lcm.solver_api.ArtifactAuthority`](custom_solvers.md)                                                    | Model-built artifact authority                    |
| [`lcm.solver_api.TreePath`](custom_solvers.md)                                                             | Stable PyTree leaf/container path                 |
| [`lcm.solver_api.AxisRole`](custom_solvers.md)                                                             | Mathematical artifact-axis role                   |
| [`lcm.solver_api.AxisDescriptor`](custom_solvers.md)                                                       | Descriptive named artifact axis                   |
| [`lcm.solver_api.AxisAuthority`](custom_solvers.md)                                                        | Model-owned axis and coordinates                  |
| [`lcm.solver_api.LeafDescriptor`](custom_solvers.md)                                                       | Descriptive numerical leaf schema                 |
| [`lcm.solver_api.LeafAuthority`](custom_solvers.md)                                                        | Model-owned numerical leaf schema                 |
| [`lcm.solver_api.CategoryDomain`](custom_solvers.md)                                                       | Exact categorical labels and codes                |
| [`lcm.solver_api.PersistencePolicy`](custom_solvers.md)                                                    | Per-artifact persistence policy                   |
| [`lcm.solver_api.KernelOutput`](custom_solvers.md)                                                         | What a period kernel returns                      |
| [`lcm.solver_api.OmissionReason`](runtime_and_results.md#api-solution-result)                              | Recorded reason for absence                       |
| [`lcm.solver_api.SolutionMetadata`](runtime_and_results.md#api-solution-result)                            | Labelled-solution metadata                        |
| [`lcm.solver_api.SolutionResult`](runtime_and_results.md#api-solution-result)                              | Labelled solution result                          |
| [`lcm.solver_api.SolutionSource`](runtime_and_results.md#api-solution-result)                              | In-memory or persisted origin                     |
| [`lcm.solver_api.ValueArraySchema`](runtime_and_results.md#api-solution-result)                            | Named value-array shape/dtype                     |
| [`lcm.solver_api.SIMULATION_POLICY`](runtime_and_results.md#api-solution-result)                           | Replay-policy schema key                          |
| [`lcm.solver_api.EGM_CONTINUATION`](runtime_and_results.md#api-solution-result)                            | Continuation schema key                           |
| [`lcm.solver_api.SOLVER_DIAGNOSTICS`](runtime_and_results.md#api-solution-result)                          | Diagnostics schema key                            |
| [`lcm.solver_api.ContinuationArtifact`](custom_solvers.md)                                                 | Keyed rolling-continuation protocol               |
| [`lcm.solver_api.ContinuationReader`](custom_solvers.md#publishing-a-continuation)                         | What a parent may ask a payload                   |
| [`lcm.solver_api.ContinuationCapabilities`](custom_solvers.md#publishing-a-continuation)                   | What a payload can answer                         |
| [`lcm.solver_api.EGM_ENDOGENOUS_COORDINATE`](custom_solvers.md#publishing-a-continuation)                  | Coordinate EGM rows are read on                   |
| [`lcm.solver_api.ReplayMode`](custom_solvers.md)                                                           | How a regime's decision is obtained               |
| [`lcm.solver_api.ReplayRoute`](custom_solvers.md)                                                          | A regime's declared replay route                  |
| [`lcm.solver_api.ExecutableReplayRoute`](custom_solvers.md)                                                | External replay implementation                    |
| [`lcm.solver_api.DeclaredReplay`](custom_solvers.md)                                                       | Replay declared without a route                   |
| [`lcm.solver_api.ReplayReader`](custom_solvers.md)                                                         | JAX-transformable replay reader                   |
| [`lcm.solver_api.ReplayRouteSnapshot`](custom_solvers.md)                                                  | Validated immutable replay snapshot               |
| [`lcm.solver_api.ReplayModelContext`](custom_solvers.md)                                                   | Period-specific route model view                  |
| [`lcm.solver_api.ReplayRouteRequirements`](custom_solvers.md)                                              | Exact replay artifact dependencies                |
| [`lcm.solver_api.SimulationBuildContext`](custom_solvers.md)                                               | Model-owned replay build context                  |
| [`lcm.solver_api.ActionOutput`](custom_solvers.md)                                                         | Named replayed action arrays                      |
| [`lcm.solver_api.SolverIdentity`](custom_solvers.md)                                                       | Exact plugin compatibility identity               |
| [`lcm.solver_api.SolverExecutionCapabilities`](custom_solvers.md)                                          | Solver prerequisites and potential execution axes |
| [`lcm.solver_api.ReplayRouteIdentity`](custom_solvers.md)                                                  | Exact replay compatibility identity               |
| [`lcm.solver_api.PYLCM_VERSION`](runtime_and_results.md#api-standalone-persistence)                        | Exact pylcm compatibility version                 |
| [`lcm.solver_api.SOLVER_API_VERSION`](custom_solvers.md)                                                   | Public solver-interface version                   |
| [`lcm.solver_api.SOLUTION_SCHEMA_VERSION`](runtime_and_results.md#api-standalone-persistence)              | Labelled-result schema version                    |
| [`lcm.solver_api.SOLUTION_FORMAT_VERSION`](runtime_and_results.md#api-standalone-persistence)              | Durable archive format version                    |

## Collective regimes and value-dependent choice

| Public name                                                                    | Canonical documentation                                  |
| ------------------------------------------------------------------------------ | -------------------------------------------------------- |
| [`lcm.CollectiveUtility`](collective_regimes.md#api-collective-utility)        | One utility per member, one action                       |
| [`lcm.ParetoObjective`](collective_regimes.md#api-pareto-objective)            | Pareto-weighted objective of the members                 |
| [`lcm.Gate`](collective_regimes.md#api-gate)                                   | State-dependent branch on the transition into one target |
| [`lcm.MemberRoute`](collective_regimes.md#api-member-route)                    | One source member's route across it                      |
| [`lcm.ProjectedRegimeValue`](collective_regimes.md#api-projected-regime-value) | Another regime's value, projected                        |

## Solvers and configurations

| Public name                                                                                | Canonical documentation         |
| ------------------------------------------------------------------------------------------ | ------------------------------- |
| [`lcm.solvers.GridSearch`](solvers.md#api-grid-search)                                     | General grid search             |
| [`lcm.solvers.FactoredGridSearch`](solvers.md#api-factored-grid-search)                    | Grid search in factored steps   |
| [`lcm.solvers.EGM`](solvers.md#api-egm)                                                    | Plain endogenous-grid method    |
| [`lcm.solvers.DCEGM`](solvers.md#api-dcegm)                                                | General-resources EGM           |
| [`lcm.solvers.NEGM`](solvers.md#api-negm)                                                  | Nested DCEGM                    |
| [`lcm.solvers.NBEGM`](solvers.md#api-nbegm)                                                | Declared non-convex-budget EGM  |
| [`lcm.solvers.NNBEGM`](solvers.md#api-nnbegm)                                              | Nested NBEGM                    |
| [`lcm.solvers.EnvelopeConfig`](envelopes.md)                                               | DCEGM envelope union            |
| [`lcm.solvers.ExactEnvelope`](envelopes.md#api-exact-envelope-availability)                | Certified envelope              |
| [`lcm.solvers.FUESEnvelope`](envelopes.md#api-approximate-envelope-backends)               | FUES configuration              |
| [`lcm.solvers.RFCEnvelope`](envelopes.md#api-approximate-envelope-backends)                | RFC configuration               |
| [`lcm.solvers.LTMEnvelope`](envelopes.md#api-approximate-envelope-backends)                | LTM configuration               |
| [`lcm.solvers.OuterSearch`](outer_search.md#api-outer-search)                              | Outer-search marker             |
| [`lcm.solvers.FiniteOuterGrid`](outer_search.md#api-finite-outer-grid)                     | Finite search                   |
| [`lcm.solvers.AdaptiveOuterMesh`](outer_search.md#api-adaptive-outer-mesh)                 | Adaptive continuous search      |
| [`lcm.solvers.OuterBranchAggregator`](outer_search.md#api-branch-aggregation)              | Branch-aggregation marker       |
| [`lcm.solvers.DeterministicOuterMaximum`](outer_search.md#api-deterministic-outer-maximum) | Hard maximum                    |
| [`lcm.solvers.UniformObservedFixedCost`](outer_search.md#api-uniform-observed-fixed-cost)  | Analytic fixed-cost integration |
| [`lcm.solvers.BranchAggregateResult`](outer_search.md#api-uniform-observed-fixed-cost)     | Aggregation output              |

The remaining exported solver infrastructure is the out-of-tree solver surface: a solver
can be written against these names without importing anything private. Persistence,
durable identity, executable replay, and the exact-version conformance contract are
documented in [Custom solvers](custom_solvers.md).

| Public name                                                                                | Canonical documentation                           |
| ------------------------------------------------------------------------------------------ | ------------------------------------------------- |
| [`lcm.solvers.Solver`](custom_solvers.md)                                                  | Solver base contract                              |
| [`lcm.solvers.SolverExecutionCapabilities`](custom_solvers.md)                             | Solver prerequisites and potential execution axes |
| [`lcm.solvers.OneMarginSolver`](custom_solvers.md)                                         | One-liquid-margin marker                          |
| [`lcm.solvers.TwoMarginSolver`](custom_solvers.md)                                         | Nested-margin marker                              |
| [`lcm.solvers.SolverBuildContext`](custom_solvers.md)                                      | Per-regime build context                          |
| [`lcm.solvers.SolutionKernels`](custom_solvers.md)                                         | Per-period kernel bundle                          |
| [`lcm.solvers.PeriodKernel`](custom_solvers.md)                                            | One period's execution protocol                   |
| [`lcm.solvers.CoreProgram`](custom_solvers.md)                                             | One declared compiled program                     |
| [`lcm.solvers.CoreBuildContext`](custom_solvers.md)                                        | Argument-builder input                            |
| [`lcm.solvers.SolveBuildContext`](custom_solvers.md)                                       | A solve's argument-builder input                  |
| [`lcm.solvers.solve_context`](custom_solvers.md)                                           | Narrow a build context to a solve                 |
| [`lcm.solvers.TimeAxis`](custom_solvers.md)                                                | A solve context's age axis                        |
| [`lcm.solvers.CoreExecutionRequirements`](custom_solvers.md)                               | Declared execution requirements                   |
| [`lcm.solvers.CoreExecutionDisposition`](custom_solvers.md)                                | Planned, dense, or host-driven                    |
| [`lcm.solvers.InternalOutputSpec`](custom_solvers.md#internal-outputs)                     | Output published within one graph                 |
| [`lcm.solvers.InternalInputRef`](custom_solvers.md#internal-outputs)                       | Argument read from another program                |
| [`lcm.solvers.ValueRead`](custom_solvers.md#reading-a-stored-value)                        | Declared read of a stored value                   |
| [`lcm.solvers.ValueArtifactAddress`](custom_solvers.md#reading-a-stored-value)             | Stored value being read                           |
| [`lcm.solvers.ValueConsumerAddress`](custom_solvers.md#reading-a-stored-value)             | Program input receiving a value                   |
| [`lcm.solvers.ValueArtifactKind`](custom_solvers.md#reading-a-stored-value)                | Kind of stored value artifact                     |
| [`lcm.solvers.ValueInputChannel`](custom_solvers.md#reading-a-stored-value)                | Input channel of a value consumer                 |
| [`lcm.solvers.ValueTransferKind`](custom_solvers.md#reading-a-stored-value)                | Operator one planned transfer runs                |
| [`lcm.solvers.TransferOperationClass`](custom_solvers.md#reading-a-stored-value)           | Local, device copy, or collective                 |
| [`lcm.solvers.TransferCost`](custom_solvers.md#reading-a-stored-value)                     | What one planned transfer occupies                |
| [`lcm.solvers.ProgramScope`](custom_solvers.md)                                            | Retention scope of a program                      |
| [`lcm.solvers.ReducedAxis`](custom_solvers.md)                                             | Declared axis folded by a reduction               |
| [`lcm.solvers.TiledOutputAxis`](custom_solvers.md)                                         | Declared axis whose tiles concatenate             |
| [`lcm.solvers.ACTION_PRODUCT_AXIS`](custom_solvers.md)                                     | Name of the action-product axis                   |
| [`lcm.solvers.STOCHASTIC_NODE_AXIS`](custom_solvers.md)                                    | Name of the stochastic-node axis                  |
| [`lcm.solvers.CELL_AXIS`](custom_solvers.md)                                               | Name of the output state-cell axis                |
| [`lcm.solvers.SAVINGS_POINT_AXIS`](custom_solvers.md)                                      | Name of the savings-node axis                     |
| [`lcm.solvers.EULER_POINT_AXIS`](custom_solvers.md)                                        | Name of the Euler-node axis                       |
| [`lcm.solvers.ENVELOPE_CELL_AXIS`](envelopes.md)                                           | Name of the envelope-cell axis                    |
| [`lcm.solvers.OUTER_CANDIDATE_AXIS`](custom_solvers.md)                                    | Name of the outer-candidate axis                  |
| [`lcm.solvers.INTERVAL_AXIS`](solvers.md#api-nbegm)                                        | Name of the liquid-interval axis                  |
| [`lcm.solvers.BRANCH_AXIS`](solvers.md#api-nbegm)                                          | Name of the discrete-branch axis                  |
| [`lcm.solvers.ReductionDeclaration`](custom_solvers.md)                                    | Contract a reduced axis names                     |
| [`lcm.solvers.ReductionSemantics`](custom_solvers.md)                                      | Declaration carrying its own fold                 |
| [`lcm.solvers.EXACTNESS_VALUES`](custom_solvers.md)                                        | The two published exactness values                |
| [`lcm.solvers.WeightedExpectationReduction`](custom_solvers.md)                            | Weighted sum over stochastic nodes                |
| [`lcm.solvers.HardMaxWithCarryReduction`](custom_solvers.md)                               | Hard max carrying the winner payload              |
| [`lcm.solvers.IntervalEnvelopeReduction`](custom_solvers.md)                               | Upper envelope over intervals                     |
| [`lcm.solvers.INTERVAL_ENVELOPE_REDUCTION`](solvers.md#api-nbegm)                          | Shared interval-envelope declaration              |
| [`lcm.solvers.OutputRole`](custom_solvers.md)                                              | Value and dissolution-flag roles                  |
| [`lcm.solvers.StateAxesLeading`](custom_solvers.md)                                        | Parametrized output-placement role                |
| [`lcm.solvers.StateActionSpace`](custom_solvers.md)                                        | Per-period state and action arrays                |
| [`lcm.solvers.KernelOutput`](custom_solvers.md)                                            | What a period kernel returns                      |
| [`lcm.solvers.ArtifactKey`](custom_solvers.md)                                             | Versioned artifact identity                       |
| [`lcm.solvers.ArtifactRef`](custom_solvers.md)                                             | Period/regime artifact address                    |
| [`lcm.solvers.ArtifactStore`](custom_solvers.md)                                           | Addressed artifact store                          |
| [`lcm.solvers.ArtifactChannel`](custom_solvers.md)                                         | Artifact semantic channel                         |
| [`lcm.solvers.ArtifactDescriptor`](custom_solvers.md)                                      | Descriptive persisted schema                      |
| [`lcm.solvers.ArtifactAuthority`](custom_solvers.md)                                       | Model-built artifact authority                    |
| [`lcm.solvers.TreePath`](custom_solvers.md)                                                | Stable PyTree leaf/container path                 |
| [`lcm.solvers.AxisRole`](custom_solvers.md)                                                | Mathematical artifact-axis role                   |
| [`lcm.solvers.AxisDescriptor`](custom_solvers.md)                                          | Descriptive named artifact axis                   |
| [`lcm.solvers.AxisAuthority`](custom_solvers.md)                                           | Model-owned axis and coordinates                  |
| [`lcm.solvers.LeafDescriptor`](custom_solvers.md)                                          | Descriptive numerical leaf schema                 |
| [`lcm.solvers.LeafAuthority`](custom_solvers.md)                                           | Model-owned numerical leaf schema                 |
| [`lcm.solvers.CategoryDomain`](custom_solvers.md)                                          | Exact categorical labels and codes                |
| [`lcm.solvers.PersistencePolicy`](custom_solvers.md)                                       | Per-artifact persistence policy                   |
| [`lcm.solvers.EGM_CONTINUATION`](custom_solvers.md)                                        | Continuation schema key                           |
| [`lcm.solvers.SIMULATION_POLICY`](custom_solvers.md)                                       | Replay-policy schema key                          |
| [`lcm.solvers.SOLVER_DIAGNOSTICS`](custom_solvers.md)                                      | Diagnostics schema key                            |
| [`lcm.solvers.ContinuationArtifact`](custom_solvers.md)                                    | Keyed rolling-continuation protocol               |
| [`lcm.solvers.ContinuationReader`](custom_solvers.md#publishing-a-continuation)            | What a parent may ask a payload                   |
| [`lcm.solvers.ContinuationCapabilities`](custom_solvers.md#publishing-a-continuation)      | What a payload can answer                         |
| [`lcm.solvers.EGM_ENDOGENOUS_COORDINATE`](custom_solvers.md#publishing-a-continuation)     | Coordinate EGM rows are read on                   |
| [`lcm.solvers.ContinuationSpec`](custom_solvers.md)                                        | Template and key of a continuation                |
| [`lcm.solvers.EGMContinuationSpec`](custom_solvers.md)                                     | EGM carry template and layout                     |
| [`lcm.solvers.EGMContinuationLayout`](custom_solvers.md)                                   | How a reading parent interprets rows              |
| [`lcm.solvers.ReplayMode`](custom_solvers.md)                                              | How a regime's decision is obtained               |
| [`lcm.solvers.ReplayRoute`](custom_solvers.md)                                             | A regime's declared replay route                  |
| [`lcm.solvers.ExecutableReplayRoute`](custom_solvers.md)                                   | External replay implementation                    |
| [`lcm.solvers.DeclaredReplay`](custom_solvers.md)                                          | Replay declared without a route                   |
| [`lcm.solvers.ReplayReader`](custom_solvers.md)                                            | JAX-transformable replay reader                   |
| [`lcm.solvers.ReplayRouteSnapshot`](custom_solvers.md)                                     | Validated immutable replay snapshot               |
| [`lcm.solvers.ReplayModelContext`](custom_solvers.md)                                      | Period-specific route model view                  |
| [`lcm.solvers.ReplayRouteRequirements`](custom_solvers.md)                                 | Exact replay artifact dependencies                |
| [`lcm.solvers.SimulationBuildContext`](custom_solvers.md)                                  | Model-owned replay build context                  |
| [`lcm.solvers.ActionOutput`](custom_solvers.md)                                            | Named replayed action arrays                      |
| [`lcm.solvers.SolverIdentity`](custom_solvers.md)                                          | Exact plugin compatibility identity               |
| [`lcm.solvers.ReplayRouteIdentity`](custom_solvers.md)                                     | Exact replay compatibility identity               |
| [`lcm.solvers.PYLCM_VERSION`](runtime_and_results.md#api-standalone-persistence)           | Exact pylcm compatibility version                 |
| [`lcm.solvers.SOLVER_API_VERSION`](custom_solvers.md)                                      | Public solver-interface version                   |
| [`lcm.solvers.SOLUTION_SCHEMA_VERSION`](runtime_and_results.md#api-standalone-persistence) | Labelled-result schema version                    |
| [`lcm.solvers.SOLUTION_FORMAT_VERSION`](runtime_and_results.md#api-standalone-persistence) | Durable archive format version                    |
| [`lcm.solvers.LoadState`](runtime_and_results.md#api-solution-result)                      | Per-entry materialization state                   |
| [`lcm.solvers.ValueStore`](runtime_and_results.md#api-solution-result)                     | Lazy addressed value store                        |
| [`lcm.solvers.ResultRetention`](runtime_and_results.md#api-solution-result)                | Solution result retention                         |
| [`lcm.solvers.OmissionReason`](runtime_and_results.md#api-solution-result)                 | Recorded reason for absence                       |
| [`lcm.solvers.SolutionMetadata`](runtime_and_results.md#api-solution-result)               | Labelled-solution metadata                        |
| [`lcm.solvers.SolutionResult`](runtime_and_results.md#api-solution-result)                 | Complete labelled solution                        |
| [`lcm.solvers.SolutionSource`](runtime_and_results.md#api-solution-result)                 | In-memory or persisted origin                     |
| [`lcm.solvers.ValueArraySchema`](runtime_and_results.md#api-solution-result)               | Named value-array shape/dtype                     |
| [`lcm.solvers.period_to_continuation_target`](custom_solvers.md)                           | Target a period carries into                      |
| [`lcm.solvers.target_period_grid`](custom_solvers.md)                                      | A target's grid in one period                     |
| [`lcm.solvers.union_free_params`](custom_solvers.md)                                       | Free params of a regime and targets               |
| [`lcm.solvers.union_fixed_params`](custom_solvers.md)                                      | Fixed params of a regime and targets              |
