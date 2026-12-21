---
title: Mahler & Yum (2024)
---

# Mahler & Yum (2024)

Example implementation of the lifecycle model from @mahlerLifestyleBehaviorsWealthHealth2024.

Three regimes represent working life, mandatory retirement from age 65, and death. The
working regime has nine states: wealth, health, productivity shock, lagged effort,
education, productivity type, health type, and discount type, plus phase-specific
derived quantities. Its continuous effort and consumption choices form a nested
EGM-family problem; the paper implementation declares working and retirement as
`NestedConsumptionSavingsRegime` objects. The model features stochastic health and
regime transitions, AR(1) productivity shocks, and discount-factor heterogeneity. It
ships with calibrated data files for survival probabilities and initial distributions.

:::{important} This model is computationally intensive
A GPU is recommended; run it
in a CUDA environment (for example, `pixi run -e cuda13 python your_script.py`).
:::

[View paper-mode source on GitHub](https://github.com/OpenSourceEconomics/pylcm/blob/main/src/lcm_examples/mahler_yum_2024/paper.py)

## Paper-mode usage

```python
from lcm_examples.mahler_yum_2024 import START_PARAMS, create_inputs
from lcm_examples.mahler_yum_2024.paper import (
    adapt_params_to_paper_mode,
    create_mahler_yum_model,
)

model = create_mahler_yum_model(implementation="paper")
model_params, initial_conditions = create_inputs(
    seed=7235,
    n_simulation_agents=1_000,
    params=START_PARAMS,
)
model_params = adapt_params_to_paper_mode(model_params)

result = model.simulate(
    params=model_params,
    initial_conditions=initial_conditions,
    log_level="debug",
    seed=8295,
)
```

This is the principal economic implementation. It uses a continuous outer effort margin
and an inner non-convex-budget EGM solve. See
[Nested endogenous-grid methods](../methods/nested_egm.md) and
[Declared non-convex budgets](../methods/nonconvex_budgets.md) for the two layers.

## Historical grid-search baseline

`MAHLER_YUM_MODEL` remains available for labeled grid-search and historical comparisons:

```python
from lcm_examples.mahler_yum_2024 import MAHLER_YUM_MODEL

grid_search_baseline = MAHLER_YUM_MODEL
```

Its regimes, also exported as `WORKING_REGIME`, `RETIREMENT_REGIME` and `DEAD_REGIME`,
are solved by [`FactoredGridSearch`](../reference/solvers.md#api-factored-grid-search),
which computes the same values as `GridSearch`, to rounding.

Use `create_model(execution_config=execution_config)` from the same module to build
this grid-search model with explicit [execution controls](../reference/runtime_and_results.md).
Calling `create_model()` preserves the exported model's default execution policy.
Both forms use the same regimes, grids, equations, and fixed parameters.

`create_model(solver=GridSearch())` solves every regime with the ordinary solver
instead. Request it when the execution configuration fixes the `cell` width, an axis
only `GridSearch` declares. `create_model(lottery_contraction=True)` also selects it,
as `GridSearch(lottery_contraction=True)`, because `FactoredGridSearch` takes no
lottery contraction.

Do not substitute this baseline when the paper-mode specialized declaration is the
object being studied.
