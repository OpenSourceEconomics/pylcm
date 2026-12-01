# Coverage of pylcm's building blocks by the IR

98 modelling building blocks (of 125 classified names; 27 are tooling or helpers).

| | blocks | share |
| --- | --- | --- |
| native (lowered into the factor graph) | 68 | 69% |
| of which verified on a model | 68 | 69% |
| fallback (pylcm's own kernel) | 28 | 29% |
| unsupported | 2 | 2% |

Every model is solved either way (native or fallback), except models with unsupported blocks.

## By building block

| block | category | status | verified on | note |
| --- | --- | --- | --- | --- |
| `CESAggregator` | aggregation | native | epstein_zin (PowerMean), epstein_zin (QuasiArithmeticMean, CARA) … | Epstein-Zin: W(u, CE) after the continuation |
| `CertaintyEquivalent` | aggregation | native | epstein_zin (user CertaintyEquivalent, entropic) | its own aggregate, in the lottery step |
| `LinearAggregator` | aggregation | native | Phased law, additive shock transition (tests) … | W = u + beta * E[V'] |
| `LinearExpectation` | aggregation | native | Phased law, additive shock transition (tests) … | the weighted expectation |
| `PowerMean` | aggregation | native | epstein_zin (PowerMean) | one lottery step over every node of every target |
| `QuasiArithmeticMean` | aggregation | native | epstein_zin (QuasiArithmeticMean, CARA) | one lottery step over every node of every target |
| `AgeRange` | edge | native | time-varying wage, age_range edges | edge target declaration |
| `ByAge` | edge | native | additive shock transition (tests), mahler_yum_2024 | regime weights (pylcm's resolved transition) |
| `ByPeriod` | edge | native | time-varying wage, by_period edges | regime weights (pylcm's resolved transition) |
| `PeriodRange` | edge | native | time-varying wage, period_range edges | edge target declaration |
| `Periods` | edge | native | time-varying wage, periods edges | edge target declaration |
| `Transition` | edge | native | additive shock transition (tests), collective_household … | regime weights |
| `AgeSpecializedFunction` | function | native | age-specialized grid and function | built per period group (split by its signature) |
| `DAG function` | function | native | Phased law, additive shock transition (tests) … | traced, facts from its body |
| `PeriodSpecializedFunction` | function | native | period-specialized grid and function | built per period group (split by its signature) |
| `affine_breakpoint` | function | native | decorated functions, liquid_law_from_resources, decorated functions, liquid_law_from_savings | part of piecewise_affine |
| `case_boundary` | function | native | medicaid toy, brute (case_boundary, piece) | read from pylcm's finalized functions (pieces composed) |
| `cash_on_hand_with_subsidy` | function | native | decorated functions, liquid_law_from_resources, decorated functions, liquid_law_from_savings | a plain function |
| `liquid_law_from_resources` | function | native | decorated functions, liquid_law_from_resources | a plain law function |
| `liquid_law_from_savings` | function | native | decorated functions, liquid_law_from_savings | a plain law function |
| `piece` | function | native | medicaid toy, brute (case_boundary, piece) | read from pylcm's finalized functions |
| `piecewise_affine` | function | native | decorated functions, liquid_law_from_resources, decorated functions, liquid_law_from_savings | traced like any function |
| `smooth_helper` | function | native | decorated functions, liquid_law_from_resources, decorated functions, liquid_law_from_savings | traced like any function |
| `AgeSpecializedGrid` | grid | native | age-specialized grid and function | built per period group; period grids are program inputs |
| `DiscreteGrid` | grid | native | additive shock transition (tests), decorated functions, liquid_law_from_resources … | codes; one-hot reads off the grid |
| `IrregSpacedGrid` | grid | native | additive shock transition (tests), grid points from the parameters … | get_coordinate + map_coordinates |
| `LinSpacedGrid` | grid | native | Phased law, additive shock transition (tests) … | get_coordinate + map_coordinates |
| `LogSpacedGrid` | grid | native | tiny | get_coordinate + map_coordinates |
| `PeriodSpecializedGrid` | grid | native | period-specialized grid and function | built per period group; period grids are program inputs |
| `PiecewiseLinSpacedGrid` | grid | native | piecewise lin grid | get_coordinate + map_coordinates |
| `PiecewiseLogSpacedGrid` | grid | native | piecewise log grid | get_coordinate + map_coordinates |
| `off_grid clip` | grid | native | off_grid=clip_lookup, off_grid=clip_state | clip_lookup / clip_state: the value is clipped before the coordinate, as GridSearch |
| `AdditiveShockTransition` | law | native | additive shock transition (tests) | post-decision shock: a fed draw inside the expectation |
| `DeterministicTransition` | law | native | decorated functions, liquid_law_from_resources, decorated functions, liquid_law_from_savings … | as a function law |
| `Phased` | law | native | Phased law | the solve variant, from the finalized regime |
| `StochasticTransition` | law | native | additive shock transition (tests), decorated functions, liquid_law_from_resources … | weight factor over the next state |
| `deterministic_transition` | law | native | decorated functions, liquid_law_from_resources, decorated functions, liquid_law_from_savings | decorator producing DeterministicTransition |
| `fixed_transition` | law | native | independent_types (tests), mahler_yum_2024 | identity substitution |
| `function law` | law | native | age-specialized grid and function, current shocks (discrete) … | identity substitution or interpolated read |
| `per-target laws` | law | native | additive shock transition (tests), epstein_zin (PowerMean) … | each target block reads its own finalized laws |
| `stochastic_transition` | law | native | decorated functions, liquid_law_from_resources, decorated functions, liquid_law_from_savings | decorator producing StochasticTransition |
| `TimeVarying` | parameter | native | time-varying wage, age_range edges, time-varying wage, by_period edges … | resolved into flat parameters |
| `time_varying_params` | parameter | native | time-varying wage, age_range edges, time-varying wage, by_period edges … | resolved into flat parameters |
| `LogNormalIIDProcess` | process | native | processes (lognormal), processes, two regimes (lognormal) | weight factor (state') |
| `NormalIIDProcess` | process | native | processes (normal), processes, two regimes (normal) … | weight factor (state') |
| `NormalMixtureIIDProcess` | process | native | normal mixture (iid) | weight factor (state') |
| `RouwenhorstAR1Process` | process | native | mahler_yum_2024, precautionary_savings … | weight factor (state, state') |
| `StateConditioned` | process | native | state-conditioned process (tests), stochastic_volatility | pylcm's weight function / shock realisation reads the state |
| `TauchenAR1Process` | process | native | processes (tauchen), processes, two regimes (tauchen) | weight factor (state, state') |
| `TauchenNormalMixtureAR1Process` | process | native | normal mixture (ar1) | weight factor (state, state') |
| `UniformIIDProcess` | process | native | derived categoricals (tests), mahler_yum_2024 … | weight factor (state'), reads no state |
| `AgeGrid` | regime | native | Phased law, additive shock transition (tests) … | the time axis |
| `Regime` | regime | native | Phased law, additive shock transition (tests) … | the plain regime |
| `Discrete` | shock | native | current shocks (discrete) | shock law |
| `EqualSpaced` | shock | native | current shocks (lognormal) | node rule |
| `EqualSpacedUniform` | shock | native | current shocks (two), current shocks (uniform) | node rule |
| `ExtremeValueTasteShocks` | shock | native | taste_shocks_toy (tests) | log-sum-exp semiring on the discrete actions, after the max over the continuous ones |
| `GaussHermite` | shock | native | current shocks (two), stochastic_volatility | node rule |
| `LogNormal` | shock | native | current shocks (lognormal) | shock law |
| `MonteCarlo` | shock | native | current shocks (mixture) | node rule |
| `Normal` | shock | native | current shocks (qmc), current shocks (two) … | shock law |
| `NormalMixture` | shock | native | current shocks (mixture) | shock law |
| `Product` | shock | native | current shocks (lognormal), current shocks (two) … | node rule |
| `QuasiMonteCarlo` | shock | native | current shocks (qmc) | node rule |
| `ShockGroup` | shock | native | current shocks (discrete), current shocks (lognormal) … | a fed draw summed outside the actions (current) or inside the expectation (post-decision); nodes from pylcm's realise_nodes |
| `Uniform` | shock | native | current shocks (two), current shocks (uniform) | shock law |
| `UserNodes` | shock | native | current shocks (user) | node rule |
| `derived_categoricals` | state | native | derived categoricals (tests) | read from the finalized functions |
| `Decoupled` | aggregation | fallback | - | choose by one objective, store another |
| `CollectiveUtility` | collective | fallback | collective_household | stakeholders |
| `Consent` | collective | fallback | - | exit consent rule |
| `Counterparty` | collective | fallback | - | exit consent rule |
| `Exit` | collective | fallback | collective_household | current-period move |
| `ExitTarget` | collective | fallback | collective_household | part of an exit |
| `MutualConsent` | collective | fallback | - | exit rule |
| `ParetoObjective` | collective | fallback | - | Pareto scalarization |
| `ProjectedRegimeValue` | collective | fallback | collective_household | reads another regime's current value |
| `Renegotiate` | collective | fallback | - | exit rule |
| `Settlement` | collective | fallback | - | exit rule |
| `Unilateral` | collective | fallback | collective_household | exit rule |
| `ValueDependentConstraint` | collective | fallback | - | constraint reading values |
| `ParticipationCheck` | edge | fallback | collective_household | reads a continuation payload |
| `ParticipationRead` | edge | fallback | collective_household | reads a continuation payload |
| `LiquidMargin` | egm | fallback | - | part of an EGM-family regime |
| `NetOfAdjustmentCost` | egm | fallback | - | part of an EGM-family regime |
| `OuterContinuousMargin` | egm | fallback | - | part of an EGM-family regime |
| `outer_unchanged` | egm | fallback | - | part of an EGM-family regime |
| `post_decision_lower_bound` | egm | fallback | - | part of an EGM-family regime |
| `ConditionalAction` | grid | fallback | - | action grid that depends on a discrete action |
| `off_grid raise` | grid | fallback | - | needs GridSearch's landing counts |
| `JointTransition` | law | fallback | - | one lottery shared by several laws |
| `JointNormalIIDProcess` | process | fallback | - | several jointly normal states |
| `ConsumptionSavingsRegime` | regime | fallback | - | EGM-family declaration; solved by its kernel |
| `NestedConsumptionSavingsRegime` | regime | fallback | - | EGM-family declaration |
| `Problem` | regime | fallback | - | an action problem inside a regime |
| `CompositeState` | state | fallback | - | one axis over reachable tuples |
| `Gate` | edge | unsupported | - | gated edges need pylcm's edge fold |
| `StakeholderRoute` | edge | unsupported | collective_household | part of a gated edge |

## Verification models

| model | result | compiled | fallback |
| --- | --- | --- | --- |
| tiny | matches (max rel diff 2.1e-16) | retirement, working_life | - |
| mortality | matches (max rel diff 0.0e+00) | dead, retirement, working_life | - |
| iskhakov_et_al_2017 | matches (max rel diff 0.0e+00) | dead, retirement, working_life | - |
| precautionary_savings | matches (max rel diff 3.2e-16) | alive, dead | - |
| precautionary_savings_health | matches (max rel diff 4.2e-11; target_mixing forced: matches (4.2e-11)) | retirement, working_life | - |
| stochastic_volatility | matches (max rel diff 3.7e-16) | alive, dead | - |
| mahler_yum_2024 | matches (max rel diff 2.4e-15) | dead, retirement, working | - |
| epstein_zin (PowerMean) | matches (max rel diff 0.0e+00) | alive, dead | - |
| epstein_zin (expected utility) | matches (max rel diff 1.9e-16) | alive, dead | - |
| collective_household | matches (max rel diff 0.0e+00) | single_f_terminal, single_m_terminal | couple, couple_terminal, single_f, single_m |
| taste_shocks_toy (tests) | matches (max rel diff 1.2e-16) | alive, done | - |
| epstein_zin (QuasiArithmeticMean, CARA) | matches (max rel diff 0.0e+00) | alive, dead | - |
| epstein_zin (user CertaintyEquivalent, entropic) | matches (max rel diff 0.0e+00) | alive, dead | - |
| piecewise lin grid | matches (max rel diff 0.0e+00) | alive, dead | - |
| piecewise log grid | matches (max rel diff 0.0e+00) | alive, dead | - |
| normal mixture (iid) | matches (max rel diff 3.6e-16) | alive, dead | - |
| normal mixture (ar1) | matches (max rel diff 3.3e-16) | alive, dead | - |
| time-varying wage, periods edges | matches (max rel diff 0.0e+00) | alive, dead | - |
| time-varying wage, period_range edges | matches (max rel diff 0.0e+00) | alive, dead | - |
| time-varying wage, age_range edges | matches (max rel diff 0.0e+00) | alive, dead | - |
| time-varying wage, by_period edges | matches (max rel diff 0.0e+00) | alive, dead | - |
| Phased law | matches (max rel diff 0.0e+00) | alive, dead | - |
| off_grid=clip_lookup | matches (max rel diff 0.0e+00) | alive, dead | - |
| off_grid=clip_state | matches (max rel diff 0.0e+00) | alive, dead | - |
| grid points from the parameters | matches (max rel diff 0.0e+00) | alive, dead | - |
| age-specialized grid and function | matches (max rel diff 0.0e+00) | alive, dead | - |
| period-specialized grid and function | matches (max rel diff 0.0e+00) | alive, dead | - |
| current shocks (lognormal) | matches (max rel diff 0.0e+00) | alive, dead | - |
| current shocks (uniform) | matches (max rel diff 0.0e+00) | alive, dead | - |
| current shocks (mixture) | matches (max rel diff 0.0e+00) | alive, dead | - |
| current shocks (qmc) | matches (max rel diff 0.0e+00) | alive, dead | - |
| current shocks (two) | matches (max rel diff 0.0e+00) | alive, dead | - |
| current shocks (user) | matches (max rel diff 0.0e+00) | alive, dead | - |
| current shocks (discrete) | matches (max rel diff 0.0e+00) | alive, dead | - |
| decorated functions, liquid_law_from_resources | matches (max rel diff 3.5e-16) | alive, dead | - |
| decorated functions, liquid_law_from_savings | matches (max rel diff 3.5e-16) | alive, dead | - |
| medicaid toy, brute (case_boundary, piece) | matches (max rel diff 0.0e+00) | alive, dead | - |
| additive shock transition (tests) | matches (max rel diff 1.2e-15; target_mixing forced: matches (1.4e-15)) | alive, dead | - |
| derived categoricals (tests) | matches (max rel diff 0.0e+00) | dead, live | - |
| state-conditioned process (tests) | matches (max rel diff 0.0e+00) | alive, dead | - |
| processes (uniform) | matches (max rel diff 4.1e-16) | alive, dead | - |
| processes, two regimes (uniform) | matches (max rel diff 6.3e-16) | dead, retire, work | - |
| processes (normal) | matches (max rel diff 1.2e-15) | alive, dead | - |
| processes, two regimes (normal) | matches (max rel diff 2.7e-15) | dead, retire, work | - |
| processes (lognormal) | matches (max rel diff 1.2e-15) | alive, dead | - |
| processes, two regimes (lognormal) | matches (max rel diff 2.7e-15) | dead, retire, work | - |
| processes (tauchen) | matches (max rel diff 3.9e-14; split reads differ by 6.7e-06, joint reads match) | alive, dead | - |
| processes, two regimes (tauchen) | matches (max rel diff 1.5e-10; each period from GridSearch's V' agrees to 2.9e-16, the difference compounds over periods (far extrapolation)) | dead, retire, work | - |
| processes (rouwenhorst) | matches (max rel diff 2.8e-16; split reads differ by 1.1e-09, joint reads match) | alive, dead | - |
| processes, two regimes (rouwenhorst) | matches (max rel diff 4.5e-14; split reads differ by 1.1e-09, joint reads match) | dead, retire, work | - |
| stochastic (tests) | matches (max rel diff 4.1e-16; target_mixing forced: matches (3.2e-16)) | dead, retirement, working_life | - |
| independent_types (tests) | matches (max rel diff 0.0e+00) | terminal, working | - |
| many_actions (tests) | matches (max rel diff 3.3e-16) | dead, working | - |
