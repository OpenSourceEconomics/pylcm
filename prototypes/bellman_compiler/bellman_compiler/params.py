"""Runtime parameters: what the user's functions read while a program is traced.

The emitted program takes pylcm's flat parameters as an input, like GridSearch's
CoreProgram, so one executable serves every parameter vector. The user's functions
keep their signatures; their parameter arguments are filled from the flat parameters
that are current while the program (or a body, for the fact analysis) is traced.
Fixed params are constants, as GridSearch binds them with `with_fixed_params`.
"""

import contextlib
import contextvars

_CURRENT: contextvars.ContextVar = contextvars.ContextVar("bellman_compiler_params")


@contextlib.contextmanager
def runtime(flat_params):
    """Make `flat_params` (regime -> key -> array, plus "edges") current."""
    token = _CURRENT.set(flat_params)
    try:
        yield
    finally:
        _CURRENT.reset(token)


def get(regime: str, key: str):
    """A regime's flat parameter; `regime == "edges/<name>"` reads its edge params."""
    flat = _CURRENT.get()
    if regime.startswith("edges/"):
        return flat["edges"][regime.split("/", 1)[1]][key]
    return flat[regime][key]
