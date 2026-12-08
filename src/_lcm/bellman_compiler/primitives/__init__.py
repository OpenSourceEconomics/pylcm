"""The plan's primitives: one module per step kind, each registering its rules.

See `registry.py`. Importing this package registers every primitive. The kernels the
rules call are in `tables.py` (named-axis tables), and the values steps leave behind
in `env.py`.
"""

from _lcm.bellman_compiler.primitives import (  # noqa: F401 - registers each primitive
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
    PRIMITIVES,
    Argmax,
    EvalContext,
    Primitive,
    run_step,
)

__all__ = ["PRIMITIVES", "Argmax", "EvalContext", "Primitive", "run_step"]
