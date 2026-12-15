"""The plan's primitives: one module per step kind, each declaring its rules.

See `registry.py`. `PRIMITIVES` holds every primitive by its step kind. The kernels
the rules call are in `tables.py` (named-axis tables), and the values steps leave
behind in `env.py`.
"""

from _lcm.bellman_compiler.primitives import (
    build,
    combine,
    contract,
    final,
    koopmans,
    lottery,
    mix,
    outer_sum,
    reduce,
    stay_switch,
)
from _lcm.bellman_compiler.primitives.registry import (
    EvalContext,
    Primitive,
    by_kind,
    run_step,
)

PRIMITIVES = by_kind(
    primitives=(
        build.PRIMITIVE,
        combine.PRIMITIVE,
        contract.PRIMITIVE,
        final.PRIMITIVE,
        koopmans.PRIMITIVE,
        lottery.PRIMITIVE,
        mix.PRIMITIVE,
        outer_sum.PRIMITIVE,
        reduce.PRIMITIVE,
        stay_switch.PRIMITIVE,
    )
)

__all__ = ["PRIMITIVES", "EvalContext", "Primitive", "run_step"]
