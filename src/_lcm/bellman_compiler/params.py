"""Runtime parameters: what the user's functions read while a program is traced.

The emitted program takes pylcm's flat parameters as an input, like `GridSearch`'s
`CoreProgram`, so one executable serves every parameter vector. The user's functions
keep their signatures; their parameter arguments are filled from the flat parameters
that are current while the program (or a body, for the fact analysis) is traced.
Fixed params are constants, as `GridSearch` binds them with `with_fixed_params`.
"""

import contextlib
import contextvars
from collections.abc import Generator, Mapping
from typing import cast

from _lcm.typing import ParamsLeaf, QualifiedName
from lcm.typing import FloatND, RegimeName

type FlatParamsLevel = Mapping[
    QualifiedName, ParamsLeaf | Mapping[QualifiedName, ParamsLeaf]
]
"""One regime's flat params, or the edges' (one level deeper, by regime)."""

type FlatParamsView = Mapping[RegimeName, FlatParamsLevel]
"""Every regime's flat params under its name, and the edges' under `"edges"`."""

type ParamAddress = tuple[RegimeName, QualifiedName]
"""A regime (or `"edges/<regime>"` for its edges) and a flat parameter key."""

type ParamValue = ParamsLeaf | Mapping[QualifiedName, ParamsLeaf]

_CURRENT: contextvars.ContextVar[FlatParamsView] = contextvars.ContextVar(
    "bellman_compiler_params"
)
_OVERRIDE: contextvars.ContextVar[Mapping[ParamAddress, ParamValue] | None] = (
    contextvars.ContextVar("bellman_compiler_override", default=None)
)
_RECORD: contextvars.ContextVar[list[ParamAddress] | None] = contextvars.ContextVar(
    "bellman_compiler_record", default=None
)
_REALISED: contextvars.ContextVar[Mapping[str, FloatND] | None] = (
    contextvars.ContextVar("bellman_compiler_realised_shocks", default=None)
)


@contextlib.contextmanager
def runtime(flat_params: FlatParamsView) -> Generator[None]:
    """Make `flat_params` the parameters the user's functions read in the block."""
    token = _CURRENT.set(flat_params)
    try:
        yield
    finally:
        _CURRENT.reset(token)


def current() -> FlatParamsView | None:
    """Return the current flat parameters, or None outside `runtime`."""
    return _CURRENT.get(None)


@contextlib.contextmanager
def recording() -> Generator[list[ParamAddress]]:
    """Collect the address of every parameter read inside the block."""
    seen: list[ParamAddress] = []
    token = _RECORD.set(seen)
    try:
        yield seen
    finally:
        _RECORD.reset(token)


@contextlib.contextmanager
def overriding(values: Mapping[ParamAddress, ParamValue]) -> Generator[None]:
    """Inside the block, `get` returns the value `values` holds for an address."""
    token = _OVERRIDE.set(values)
    try:
        yield
    finally:
        _OVERRIDE.reset(token)


def get(*, regime: RegimeName, key: QualifiedName) -> ParamValue:
    """Return a regime's flat parameter; `regime="edges/<name>"` reads its edges'."""
    record = _RECORD.get()
    if record is not None:
        record.append((regime, key))
    override = _OVERRIDE.get()
    if override is not None and (regime, key) in override:
        return override[(regime, key)]
    flat = _CURRENT.get()
    if regime.startswith("edges/"):
        edges = cast("Mapping[RegimeName, FlatParamsLevel]", flat["edges"])
        return edges[regime.split("/", 1)[1]][key]
    return flat[regime][key]


@contextlib.contextmanager
def realised(values: Mapping[str, FloatND]) -> Generator[None]:
    """Read an agent's realised current shocks in place of the shocks' node rows."""
    token = _REALISED.set(values)
    try:
        yield
    finally:
        _REALISED.reset(token)


def realised_shocks() -> Mapping[str, FloatND] | None:
    """Return the realised current shocks in effect, or None in the solve."""
    return _REALISED.get()
