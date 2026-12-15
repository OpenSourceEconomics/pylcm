"""Runtime parameters: what the user's functions read while a program is traced.

The emitted program takes pylcm's flat parameters as an input, like `GridSearch`'s
`CoreProgram`, so one executable serves every parameter vector. The user's functions
keep their signatures; their parameter arguments are filled from the flat parameters
that are current while the program (or a body, for the fact analysis) is traced.
Fixed params are constants, as `GridSearch` binds them with `with_fixed_params`.
"""

import contextlib
import contextvars
from collections.abc import Generator
from typing import cast

from _lcm.typing import ParamsLeaf, QualifiedName
from lcm.typing import RegimeName

# One regime's flat params, or the edges' (one level deeper, by regime).
type FlatParamsLevel = frozendict[
    QualifiedName, ParamsLeaf | frozendict[QualifiedName, ParamsLeaf]
]

# Every regime's flat params under its name, and the edges' under `"edges"`.
type FlatParamsView = frozendict[RegimeName, FlatParamsLevel]

# A regime (or `"edges/<regime>"` for its edges) and a flat parameter key.
type ParamAddress = tuple[RegimeName, QualifiedName]

# A parameter's value; the value under a regime key in an edge branch.
type ParamValue = ParamsLeaf | frozendict[QualifiedName, ParamsLeaf]

_CURRENT: contextvars.ContextVar[FlatParamsView] = contextvars.ContextVar(
    "bellman_compiler_params"
)
_OVERRIDE: contextvars.ContextVar[frozendict[ParamAddress, ParamValue] | None] = (
    contextvars.ContextVar("bellman_compiler_override", default=None)
)


class Recording:
    """The addresses `get` reads inside a `recording` block, in first-read order."""

    def __init__(self) -> None:
        self._addresses: tuple[ParamAddress, ...] = ()

    @property
    def addresses(self) -> tuple[ParamAddress, ...]:
        """Return every address read so far, each once."""
        return self._addresses

    def add(self, *, address: ParamAddress) -> None:
        """Record one read; a repeated address keeps its first position."""
        if address not in self._addresses:
            self._addresses = (*self._addresses, address)


_RECORD: contextvars.ContextVar[Recording | None] = contextvars.ContextVar(
    "bellman_compiler_record", default=None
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
def recording() -> Generator[Recording]:
    """Collect the address of every parameter read inside the block."""
    seen = Recording()
    token = _RECORD.set(seen)
    try:
        yield seen
    finally:
        _RECORD.reset(token)


@contextlib.contextmanager
def overriding(values: frozendict[ParamAddress, ParamValue]) -> Generator[None]:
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
        record.add(address=(regime, key))
    override = _OVERRIDE.get()
    if override is not None and (regime, key) in override:
        return override[(regime, key)]
    flat = _CURRENT.get()
    if regime.startswith("edges/"):
        edges = cast("FlatParamsView", flat["edges"])
        return edges[regime.split("/", 1)[1]][key]
    return flat[regime][key]
