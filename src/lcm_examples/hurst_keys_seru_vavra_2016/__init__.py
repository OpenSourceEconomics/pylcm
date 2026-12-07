"""Hurst, Keys, Seru and Vavra (2016): housing, mortgages and regional risk.

Example implementation of the life-cycle model in "Regional Redistribution through the
US Mortgage Market" (Hurst, Keys, Seru and Vavra, American Economic Review 2016). Each
year an agent chooses consumption, voluntary equity and whether to buy a new house,
keep its house, refinance it at the market rate, or rent. Earnings and house prices
move with regional activity, and the mortgage spread rises when the region weakens. A
kept mortgage keeps its locked rate. Agents work until `retirement_age`, then draw a
pension set by their final earnings and face mortality.

The model comes in two layouts of the same primitives:

- `create_split_model` gives working and retirement their own regimes, each carrying
  only the income state it reads.
- `create_dense_model` keeps working and retirement as ages of one regime, which
  carries both income states at every age.

Both solve to the same values and the same choices;
`tests/test_hurst_keys_seru_vavra_2016.py` checks this.

The parameter defaults are illustrative, and the earnings profile, the mortality
schedule and the starting population are placeholders. The pension follows the
projection of average working-life earnings on final earnings and a bracketed
replacement schedule. The model solves on discrete action grids.
"""

from lcm_examples.hurst_keys_seru_vavra_2016 import dense, split
from lcm_examples.hurst_keys_seru_vavra_2016.dense import create_dense_model
from lcm_examples.hurst_keys_seru_vavra_2016.primitives import (
    Calibration,
    Grids,
    HousingAction,
)
from lcm_examples.hurst_keys_seru_vavra_2016.split import create_split_model

__all__ = [
    "Calibration",
    "Grids",
    "HousingAction",
    "create_dense_model",
    "create_split_model",
    "dense",
    "split",
]
