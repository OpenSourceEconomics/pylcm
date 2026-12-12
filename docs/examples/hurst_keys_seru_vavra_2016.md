---
title: Hurst, Keys, Seru & Vavra (2016)
---

# Hurst, Keys, Seru & Vavra (2016)

Example implementation of the life-cycle housing and mortgage model from
@hurstRegionalRedistributionUS2016.

Each year an agent chooses consumption, voluntary equity and one of four housing
choices: buy a new house, keep its house, refinance it at the market rate, or rent.
Earnings and house prices move with regional activity, and the mortgage spread rises
when the region weakens. A kept mortgage keeps its locked rate, and one regional draw
moves both next year's activity and the value of the house. Agents work until
`retirement_age`, then draw a pension set by their final earnings and face mortality.
The parameter defaults are illustrative; the earnings profile, the mortality schedule
and the starting population are placeholders. The model solves on discrete action grids.

[View source on GitHub](https://github.com/OpenSourceEconomics/pylcm/tree/main/src/lcm_examples/hurst_keys_seru_vavra_2016)

## Two layouts of one model

The example declares the same primitives in two layouts:

- `create_split_model` gives each stage of life its own regime: `working`, `retired`,
  `last_year` and `dead`. Each living regime carries only the income state it reads: the
  log earnings shock while working, and earnings of the last working year, which set the
  pension, in retirement.
- `create_dense_model` keeps working and retirement as ages of one regime, `alive`,
  followed by `last_year` and `dead`. Both income states are present at every age, and
  income is earnings before `retirement_age` and the pension from then on.

Splitting regimes changes how the model is stored, not what it says. The two layouts
solve to the same values on the split regimes' cells, make the same choices there and
simulate the same panel from the same population and seed.
`tests/test_hurst_keys_seru_vavra_2016.py` checks this on a small grid. The split layout
solves a smaller state space: it never carries an income state that a regime does not
read.

## Usage

```python
from lcm_examples.hurst_keys_seru_vavra_2016 import create_split_model, split

model = create_split_model()
initial_conditions = split.create_initial_conditions(n_agents=1_000, seed=2016)
result = model.simulate(
    params={},
    initial_conditions=initial_conditions,
    log_level="progress",
    seed=3028,
)
```

The parameters are fixed when the model is built, so both layouts solve with
`params={}`. Pass `calibration=Calibration(...)` or `grids=Grids(...)` to the builders
to change them, and `start_age`, `retirement_age` and `final_age` to change the stages
of life. `dense.create_initial_conditions` draws the same population for the dense
layout. With the default grids a split regime has 585,000 states and the dense `alive`
regime thirteen times as many.
