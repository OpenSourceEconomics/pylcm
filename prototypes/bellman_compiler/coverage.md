# Coverage of pylcm's building blocks by the IR

96 modelling building blocks (of 123 classified names; 27 are tooling or helpers).

| | blocks | share |
| --- | --- | --- |
| native (lowered into the factor graph) | 40 | 42% |
| of which verified on a model | 20 | 21% |
| fallback (pylcm's own kernel) | 54 | 56% |
| unsupported | 2 | 2% |

Every model is solved either way (native or fallback), except models with unsupported blocks.

## By building block

| block | category | status | verified on | note |
| --- | --- | --- | --- | --- |
| `LinearAggregator` | aggregation | native | independent_types (tests), iskhakov_et_al_2017 … | W = u + beta * E[V'] |
| `LinearExpectation` | aggregation | native | independent_types (tests), iskhakov_et_al_2017 … | the weighted expectation |
| `AgeRange` | edge | native (unverified) | - | edge target declaration |
| `ByAge` | edge | native | mahler_yum_2024 | regime weights (pylcm's resolved transition) |
| `ByPeriod` | edge | native (unverified) | - | regime weights (pylcm's resolved transition) |
| `PeriodRange` | edge | native (unverified) | - | edge target declaration |
| `Periods` | edge | native (unverified) | - | edge target declaration |
| `Transition` | edge | native | collective_household, epstein_zin (PowerMean) … | regime weights |
| `DAG function` | function | native | collective_household, epstein_zin (PowerMean) … | traced, facts from its body |
| `affine_breakpoint` | function | native (unverified) | - | part of piecewise_affine |
| `case_boundary` | function | native (unverified) | - | traced like any function |
| `cash_on_hand_with_subsidy` | function | native (unverified) | - | a plain function |
| `liquid_law_from_resources` | function | native (unverified) | - | a plain law function |
| `liquid_law_from_savings` | function | native (unverified) | - | a plain law function |
| `piece` | function | native (unverified) | - | traced like any function |
| `piecewise_affine` | function | native (unverified) | - | traced like any function |
| `smooth_helper` | function | native (unverified) | - | traced like any function |
| `DiscreteGrid` | grid | native | independent_types (tests), iskhakov_et_al_2017 … | codes; one-hot reads off the grid |
| `IrregSpacedGrid` | grid | native | mahler_yum_2024 | get_coordinate + map_coordinates |
| `LinSpacedGrid` | grid | native | collective_household, epstein_zin (PowerMean) … | get_coordinate + map_coordinates |
| `LogSpacedGrid` | grid | native | tiny | get_coordinate + map_coordinates |
| `PiecewiseLinSpacedGrid` | grid | native (unverified) | - | get_coordinate + map_coordinates |
| `PiecewiseLogSpacedGrid` | grid | native (unverified) | - | get_coordinate + map_coordinates |
| `DeterministicTransition` | law | native | iskhakov_et_al_2017, precautionary_savings … | as a function law |
| `StochasticTransition` | law | native | mahler_yum_2024, mortality … | weight factor over the next state |
| `deterministic_transition` | law | native (unverified) | - | decorator producing DeterministicTransition |
| `fixed_transition` | law | native | independent_types (tests), mahler_yum_2024 | identity substitution |
| `function law` | law | native | independent_types (tests), iskhakov_et_al_2017 … | identity substitution or interpolated read |
| `stochastic_transition` | law | native (unverified) | - | decorator producing StochasticTransition |
| `TimeVarying` | parameter | native (unverified) | - | resolved into flat parameters |
| `time_varying_params` | parameter | native (unverified) | - | resolved into flat parameters |
| `LogNormalIIDProcess` | process | native | processes (lognormal), processes, two regimes (lognormal) | weight factor (state') |
| `NormalIIDProcess` | process | native | processes (normal), processes, two regimes (normal) | weight factor (state') |
| `NormalMixtureIIDProcess` | process | native (unverified) | - | weight factor (state') |
| `RouwenhorstAR1Process` | process | native | mahler_yum_2024, precautionary_savings … | weight factor (state, state') |
| `TauchenAR1Process` | process | native | processes (tauchen), processes, two regimes (tauchen) | weight factor (state, state') |
| `TauchenNormalMixtureAR1Process` | process | native (unverified) | - | weight factor (state, state') |
| `UniformIIDProcess` | process | native | mahler_yum_2024, processes (uniform) … | weight factor (state'), reads no state |
| `AgeGrid` | regime | native | collective_household, epstein_zin (PowerMean) … | the time axis |
| `Regime` | regime | native | collective_household, epstein_zin (PowerMean) … | the plain regime |
| `CESAggregator` | aggregation | fallback | epstein_zin (PowerMean), epstein_zin (expected utility) | Epstein-Zin aggregator |
| `CertaintyEquivalent` | aggregation | fallback | - | user-defined certainty equivalent |
| `Decoupled` | aggregation | fallback | - | choose by one objective, store another |
| `PowerMean` | aggregation | fallback | epstein_zin (PowerMean) | nonlinear certainty equivalent |
| `QuasiArithmeticMean` | aggregation | fallback | - | nonlinear certainty equivalent |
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
| `AgeSpecializedFunction` | function | fallback | - | closure bound per age |
| `PeriodSpecializedFunction` | function | fallback | - | closure bound per period |
| `AgeSpecializedGrid` | grid | fallback | - | grid differs by age |
| `ConditionalAction` | grid | fallback | - | action grid that depends on a discrete action |
| `PeriodSpecializedGrid` | grid | fallback | - | grid differs by period |
| `AdditiveShockTransition` | law | fallback | - | next = base + shock |
| `JointTransition` | law | fallback | - | one lottery shared by several laws |
| `Phased` | law | fallback | - | phase-specific variants |
| `per-target laws` | law | fallback | collective_household, epstein_zin (PowerMean) … | a law of motion per target regime |
| `JointNormalIIDProcess` | process | fallback | - | several jointly normal states |
| `StateConditioned` | process | fallback | stochastic_volatility | process parameter depends on a state |
| `ConsumptionSavingsRegime` | regime | fallback | - | EGM-family declaration; solved by its kernel |
| `NestedConsumptionSavingsRegime` | regime | fallback | - | EGM-family declaration |
| `Problem` | regime | fallback | - | an action problem inside a regime |
| `Discrete` | shock | fallback | - | shock law |
| `EqualSpaced` | shock | fallback | - | node rule |
| `EqualSpacedUniform` | shock | fallback | - | node rule |
| `ExtremeValueTasteShocks` | shock | fallback | taste_shocks_toy (tests) | log-sum-exp over discrete actions |
| `GaussHermite` | shock | fallback | stochastic_volatility | node rule |
| `LogNormal` | shock | fallback | - | shock law |
| `MonteCarlo` | shock | fallback | - | node rule |
| `Normal` | shock | fallback | stochastic_volatility | shock law |
| `NormalMixture` | shock | fallback | - | shock law |
| `Product` | shock | fallback | stochastic_volatility | node rule |
| `QuasiMonteCarlo` | shock | fallback | - | node rule |
| `ShockGroup` | shock | fallback | stochastic_volatility | current-period shocks |
| `Uniform` | shock | fallback | - | shock law |
| `UserNodes` | shock | fallback | - | node rule |
| `CompositeState` | state | fallback | - | one axis over reachable tuples |
| `derived_categoricals` | state | fallback | - | derived categorical states |
| `Gate` | edge | unsupported | - | gated edges need pylcm's edge fold |
| `StakeholderRoute` | edge | unsupported | collective_household | part of a gated edge |

## Verification models

| model | result | compiled | fallback |
| --- | --- | --- | --- |
| tiny | matches (max rel diff 2.1e-16) | retirement, working_life | - |
| mortality | matches (max rel diff 0.0e+00) | dead, retirement, working_life | - |
| iskhakov_et_al_2017 | matches (max rel diff 0.0e+00) | dead, retirement, working_life | - |
| precautionary_savings | matches (max rel diff 3.2e-16) | alive, dead | - |
| precautionary_savings_health | matches (max rel diff 4.2e-11) | retirement, working_life | - |
| stochastic_volatility | matches (max rel diff 0.0e+00) | dead | alive |
| mahler_yum_2024 | matches (max rel diff 2.4e-15) | dead, retirement, working | - |
| epstein_zin (PowerMean) | matches (max rel diff 0.0e+00) | dead | alive |
| epstein_zin (expected utility) | matches (max rel diff 0.0e+00) | dead | alive |
| collective_household | matches (max rel diff 0.0e+00) | single_f_terminal, single_m_terminal | couple, couple_terminal, single_f, single_m |
| taste_shocks_toy (tests) | matches (max rel diff 0.0e+00) | done | alive |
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
| stochastic (tests) | matches (max rel diff 2.7e-16) | dead, retirement, working_life | - |
| independent_types (tests) | matches (max rel diff 0.0e+00) | terminal, working | - |
| many_actions (tests) | matches (max rel diff 3.3e-16) | dead, working | - |
