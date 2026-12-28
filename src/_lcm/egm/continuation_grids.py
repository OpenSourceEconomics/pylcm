"""Resolve a period's continuation reads when a target's grids vary by age.

A period-`t` EGM kernel interpolates each continuation target's `V_{t+1}` on the
target's own period-`t+1` grid. With an `AgeSpecializedGrid` those nodes move from
age to age, which puts two obligations on any solver that builds per-period kernels:

- read the interpolation info at `period + 1`, not the representative age's (at a step
  a target sits out, the schedules hold its entry at its next occurrence);
- keep periods whose continuation grids differ in different kernel-sharing groups,
  since one compiled program can only carry one set of nodes.

Both helpers below collapse to the age-invariant answer when the schedule is `None`,
so a model without an age-specialized state pays nothing and traces identically.
"""

from collections.abc import Hashable
from typing import TYPE_CHECKING, Annotated

from beartype.vale import Is

from _lcm.typing import RegimeName
lazy from _lcm.regime_building.V import VInterpolationInfo

if TYPE_CHECKING:
    type RegimeToVInterpolationInfo = frozendict[RegimeName, VInterpolationInfo]
else:
    # Resolve the grid class at call time, after lcm.regime has initialized.
    type RegimeToVInterpolationInfo = frozendict[
        RegimeName,
        Annotated[object, Is[lambda info: isinstance(info, VInterpolationInfo)]],
    ]


def continuation_v_interpolation_info(
    *,
    period: int,
    regime_to_v_interpolation_info: RegimeToVInterpolationInfo,
    period_to_regime_v_interp: (frozendict[int, RegimeToVInterpolationInfo] | None),
) -> RegimeToVInterpolationInfo:
    """Get all-regime interpolation info for `period`'s continuation `V_{t+1}`.

    Args:
        period: The period whose kernel does the reading.
        regime_to_v_interpolation_info: The representative-age info, which is the
            whole answer for every regime without an age-specialized state.
        period_to_regime_v_interp: `SolverBuildContext.period_to_regime_v_interp`,
            or `None` for an age-invariant model.

    Returns:
        Immutable mapping of regime name to the info the reader must use, with each
        age-specialized target resolved at `period + 1`.

    """
    if period_to_regime_v_interp is None:
        return regime_to_v_interpolation_info
    at_target_period = period_to_regime_v_interp.get(period + 1, frozendict({}))
    return frozendict(
        {
            target: at_target_period.get(target, info)
            for target, info in regime_to_v_interpolation_info.items()
        }
    )


def continuation_grid_signature(
    *,
    period: int,
    targets: tuple[RegimeName, ...],
    period_to_regime_grid_signature: (
        frozendict[int, frozendict[RegimeName, Hashable]] | None
    ),
) -> Hashable:
    """Get the continuation targets' declared grid signatures at `period + 1`.

    Args:
        period: The period whose kernel does the reading.
        targets: The continuation targets the kernel reads.
        period_to_regime_grid_signature:
            `SolverBuildContext.period_to_regime_grid_signature`, or `None` for an
            age-invariant model.

    Returns:
        A hashable to fold into a kernel-sharing group key; empty when no target
        has an age-specialized grid, so the grouping is unchanged.

    """
    if period_to_regime_grid_signature is None:
        return ()
    at_target_period = period_to_regime_grid_signature.get(period + 1, {})
    return tuple(
        (target, at_target_period[target])
        for target in targets
        if target in at_target_period
    )
