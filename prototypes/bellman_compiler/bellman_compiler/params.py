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


_OVERRIDE: contextvars.ContextVar = contextvars.ContextVar(
    "bellman_compiler_override", default=None
)
_RECORD: contextvars.ContextVar = contextvars.ContextVar(
    "bellman_compiler_record", default=None
)


def current():
    """The current flat parameters, or None outside `runtime`."""
    return _CURRENT.get(None)


@contextlib.contextmanager
def recording():
    """Collect the (regime, key) of every parameter read inside the block."""
    seen: list = []
    token = _RECORD.set(seen)
    try:
        yield seen
    finally:
        _RECORD.reset(token)


@contextlib.contextmanager
def overriding(values: dict):
    """Inside the block, `get(regime, key)` returns `values[(regime, key)]` if present."""
    token = _OVERRIDE.set(values)
    try:
        yield
    finally:
        _OVERRIDE.reset(token)


def get(regime: str, key: str):
    """A regime's flat parameter; `regime == "edges/<name>"` reads its edge params."""
    record = _RECORD.get()
    if record is not None:
        record.append((regime, key))
    override = _OVERRIDE.get()
    if override is not None and (regime, key) in override:
        return override[(regime, key)]
    flat = _CURRENT.get()
    if regime.startswith("edges/"):
        return flat["edges"][regime.split("/", 1)[1]][key]
    return flat[regime][key]


_REALISED: contextvars.ContextVar = contextvars.ContextVar(
    "bellman_compiler_realised_shocks", default=None
)


@contextlib.contextmanager
def realised(values: dict):
    """An agent's realised current shocks: read in place of the shocks' node rows."""
    token = _REALISED.set(values)
    try:
        yield
    finally:
        _REALISED.reset(token)


def realised_shocks():
    """The realised current shocks in effect, or None (the solve: node rows)."""
    return _REALISED.get()
