"""Runtime parameters: what the user's functions read while a program is traced.

The emitted program takes pylcm's flat parameters as an input, like `GridSearch`'s
`CoreProgram`, so one executable serves every parameter vector. The user's functions
keep their signatures; their parameter arguments are filled from the `Params` the
caller hands down: the program's flat parameters, or (for the fact analysis and the
shared-draw keys) those with some values replaced by the inputs of a trace. Fixed
params are constants, as `GridSearch` binds them with `with_fixed_params`.
"""

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, cast, runtime_checkable

from _lcm.typing import ArgumentTree, ParamsLeaf, QualifiedName
from _lcm.utils.containers import unique_in_order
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


@dataclass(frozen=True, kw_only=True)
class Params:
    """The parameters one evaluation reads: handed down, never ambient."""

    flat: FlatParamsView
    """Every regime's flat params; empty when only `replaced` may be read."""

    replaced: frozendict[ParamAddress, ParamValue] = frozendict()
    """Values read instead of `flat`'s: a trace's inputs, by address."""

    def get(self, *, regime: RegimeName, key: QualifiedName) -> ParamValue:
        """Return a regime's flat parameter; `regime="edges/<name>"` reads its edges'.

        Raises:
            KeyError: If neither `replaced` nor `flat` holds the address.
        """
        if (regime, key) in self.replaced:
            return self.replaced[(regime, key)]
        if regime.startswith("edges/"):
            edges = cast("FlatParamsView", self.flat["edges"])
            return edges[regime.split("/", 1)[1]][key]
        return self.flat[regime][key]

    def replacing(self, values: frozendict[ParamAddress, ParamValue]) -> Params:
        """Return the parameters with `values` read at their addresses."""
        return dataclasses.replace(self, replaced=self.replaced | values)


@runtime_checkable
class Parametrized(Protocol):
    """A function of a regime's DAG that reads runtime parameters.

    Called with the parameters first and its declared arguments by keyword. Its
    `__signature__` names the declared arguments only, so the DAG is built from them.
    """

    @property
    def addresses(self) -> tuple[ParamAddress, ...]:
        """Every address a call reads, each once, in the order a call reads them."""
        ...

    def __call__(self, params: Params, /, **kwargs: ArgumentTree) -> ArgumentTree:
        """Return the function's value at `kwargs` under `params`."""
        ...


def call(
    *,
    fn: Callable[..., ArgumentTree],
    params: Params,
    arguments: frozendict[str, ArgumentTree],
) -> ArgumentTree:
    """Call a DAG function; one that reads parameters is handed `params`."""
    if isinstance(fn, Parametrized):
        return fn(params, **arguments)
    return fn(**arguments)


def addresses_of(fn: Callable[..., ArgumentTree]) -> tuple[ParamAddress, ...]:
    """Return the addresses a DAG function reads; none for a user's own function."""
    return fn.addresses if isinstance(fn, Parametrized) else ()


def joined(*parts: tuple[ParamAddress, ...]) -> tuple[ParamAddress, ...]:
    """Return the parts' addresses in order, each at its first position."""
    return unique_in_order(tuple(a for part in parts for a in part))
