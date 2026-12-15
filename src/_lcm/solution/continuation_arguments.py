"""Expose one independently owned marginal without duplicating its input locator."""

from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from typing import cast

from _lcm.egm.carry import EGMCarry
from _lcm.egm.query_data import EGMQueryData
from _lcm.execution.core_program import CoreArgumentBuilder, CoreBuildContext, ValueRead
from _lcm.typing import PytreeValue, RegimeName, ShapeDtypePytree
from lcm.typing import FloatND, ReferenceName

# Reserved core operand containing exactly one original continuation leaf.
MARGINAL_ARGUMENT = "__lcm_continuation_marginal__"


@dataclass(frozen=True, kw_only=True)
class MarginalLeafArguments:
    """Move the self carry's marginal into its sole top-level input slot."""

    inner: CoreArgumentBuilder
    target: RegimeName

    def __call__(
        self, context: CoreBuildContext
    ) -> frozendict[ReferenceName, PytreeValue | ShapeDtypePytree]:
        arguments = dict(self.inner(context))
        carries = dict(
            cast(  # noqa: IMM008 - built as a frozendict by the inner builder; PytreeValue cannot say so
                "frozendict[RegimeName, PytreeValue]",
                arguments["next_regime_to_continuation"],
            )
        )
        carry = carries[self.target]
        if not isinstance(carry, EGMCarry):
            raise TypeError("A marginal-leaf program requires an EGMCarry input.")
        carries[self.target] = frozendict(
            {
                field.name: getattr(carry, field.name)
                for field in fields(EGMCarry)
                if field.name != "marginal_utility"
            }
        )
        arguments["next_regime_to_continuation"] = frozendict(carries)
        arguments[MARGINAL_ARGUMENT] = carry.marginal_utility
        return frozendict(arguments)


@dataclass(frozen=True, kw_only=True, eq=False)
class MarginalLeafCore:
    """Rebuild the original carry inside tracing, without copying an array."""

    core: Callable[..., PytreeValue]
    target: RegimeName

    def __call__(self, **arguments: PytreeValue) -> PytreeValue:
        marginal = cast("FloatND", arguments.pop(MARGINAL_ARGUMENT))
        carries = dict(
            cast(  # noqa: IMM008 - jax operand: the frozendict MarginalLeafArguments built, typed PytreeValue
                "frozendict[RegimeName, PytreeValue]",
                arguments["next_regime_to_continuation"],
            )
        )
        residual = cast(  # noqa: IMM008 - jax operand: the residual frozendict MarginalLeafArguments built
            "frozendict[str, FloatND | EGMQueryData | None]", carries[self.target]
        )
        carries[self.target] = EGMCarry(
            endog_grid=cast("FloatND", residual["endog_grid"]),
            value=cast("FloatND", residual["value"]),
            marginal_utility=marginal,
            taste_shock_scale=cast("FloatND", residual["taste_shock_scale"]),
            breakpoints=cast("FloatND | None", residual["breakpoints"]),
            policy=cast("FloatND | None", residual["policy"]),
            query_data=cast("EGMQueryData | None", residual["query_data"]),
        )
        arguments["next_regime_to_continuation"] = frozendict(carries)
        return self.core(**arguments)


def marginal_leaf_reads(reads: tuple[ValueRead, ...]) -> tuple[ValueRead, ...]:
    """Re-address every published leaf to the adapter's actual argument tree."""
    return tuple(
        replace(
            read,
            source=replace(
                read.source,
                argument=(
                    MARGINAL_ARGUMENT
                    if read.target.leaf_path == ("marginal_utility",)
                    else "next_regime_to_continuation"
                ),
                path=()
                if read.target.leaf_path == ("marginal_utility",)
                else read.source.path,
            ),
        )
        for read in reads
    )
