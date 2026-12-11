"""Fan, Seshadri and Taber (2024): human capital, labor supply and claiming.

Example implementation of the baseline life-cycle model in "Estimation of a Life-Cycle
Model with Human Capital, Labor Supply, and Retirement" (Fan, Seshadri and Taber,
Journal of Political Economy 2024). From 18 to 80 an agent chooses whether to work,
how much working time to invest in human capital, how much to save, and from 62 on,
once, whether to claim Social Security. Family status, spousal income, a leisure
taste shock and a human-capital innovation are random; the agent's type fixes the
permanent leisure taste and productivity. Taxes, the earnings test and the benefit
formula follow the paper's appendix C.

The model comes in two layouts of the same primitives:

- `create_split_model` gives each stage of the claim history its own regime, which
  carries only the pension state and the actions that stage uses.
- `create_dense_model` keeps the claim history as a `claim_status` state of one
  regime, with both pension states and the claim decision everywhere and a
  constraint that admits a claim only from 62 on and only once.

Both solve to the same values and the same choices;
`tests/test_fan_seshadri_taber_2024.py` checks this.

The parameters default to the paper's estimates. The paper does not tabulate the age
profiles of family transitions, spousal income and the AIME threshold; `Schedules`
holds illustrative placeholders for them. The default grids are coarse.

This implementation follows the paper's equations without the authors' code. Two
numerical choices have no counterpart in the paper:

- The saving action is a share of the feasible interval for next year's assets,
  between the borrowing limit and cash on hand minus the consumption floor.
- The borrowing limit sits `bequest_domain_epsilon` above the pole of the bequest
  utility, which keeps the lowest bequest finite but very large in magnitude.
"""

from lcm_examples.fan_seshadri_taber_2024 import dense, split
from lcm_examples.fan_seshadri_taber_2024.dense import create_dense_model
from lcm_examples.fan_seshadri_taber_2024.primitives import (
    Calibration,
    ClaimDecision,
    ClaimStatus,
    FamilyStatus,
    Grids,
    Leisure,
    Schedules,
)
from lcm_examples.fan_seshadri_taber_2024.split import create_split_model

__all__ = [
    "Calibration",
    "ClaimDecision",
    "ClaimStatus",
    "FamilyStatus",
    "Grids",
    "Leisure",
    "Schedules",
    "create_dense_model",
    "create_split_model",
    "dense",
    "split",
]
