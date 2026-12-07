---
title: Fan, Seshadri & Taber (2024)
---

# Fan, Seshadri & Taber (2024)

Example implementation of the baseline life-cycle model from
@fanEstimationLifeCycleModel2024.

From age 18 to 80 an agent chooses whether to work, how much working time to invest in
human capital, and how much to save. From 62 on it decides, once, whether to claim
Social Security. Family status, spousal income, a leisure taste shock and a
human-capital innovation are random; the agent's type fixes its permanent leisure taste
and productivity. Taxes, the earnings test and the benefit formula follow the paper's
appendix C. The parameters default to the paper's estimates. The paper does not tabulate
the age profiles of family transitions, spousal income and the AIME threshold, so
`Schedules` holds illustrative placeholders. The default grids are coarse.

[View source on GitHub](https://github.com/OpenSourceEconomics/pylcm/tree/main/src/lcm_examples/fan_seshadri_taber_2024)

## Two layouts of one model

The example declares the same primitives in two layouts:

- `create_split_model` gives each stage of the claim history its own regime: `before62`,
  `unclaimed`, `claimed`, and for the final decision at 80 `terminal_unclaimed` and
  `terminal_claimed`. Each regime carries only the pension state it reads (AIME before a
  claim, the awarded benefit after one), and only the unclaimed regimes carry the claim
  decision.
- `create_dense_model` keeps the claim history as a `claim_status` state of one regime,
  `alive`, followed by `final_year` at 80. Both pension states and the claim decision
  are present at every age, and a constraint admits a claim only from 62 on and only
  once.

Splitting regimes changes how the model is stored, not what it says. The two layouts
solve to the same values on the split regimes' cells, make the same choices there and
simulate the same panel from the same population and seed.
`tests/test_fan_seshadri_taber_2024.py` checks this on a small grid. The split layout
solves a smaller state space: it never carries a pension state that a regime does not
read.

## Usage

```python
from lcm_examples.fan_seshadri_taber_2024 import create_split_model, split

model = create_split_model()
initial_conditions = split.create_initial_conditions(n_agents=1_000, seed=7235)
result = model.simulate(
    params={},
    initial_conditions=initial_conditions,
    log_level="progress",
    seed=8295,
)
```

The parameters are fixed when the model is built, so both layouts solve with
`params={}`. Pass `calibration=Calibration(...)`, `grids=Grids(...)` or
`schedules=Schedules(...)` to the builders to change them, and `first_age` to start
later than 18. `dense.create_initial_conditions` draws the same population for the dense
layout.
