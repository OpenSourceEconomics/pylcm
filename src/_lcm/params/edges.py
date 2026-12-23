"""The `edges` parameter namespace.

Parameters of the callables `Model(edges=...)` declares — a source's
regime-transition law, its gates and route fallbacks — live at
their declaration path under `params["edges"][source]`. The engine keeps them
there too: `flat_params["edges"][source]` is a flat mapping whose keys are the
rest of that path joined by `QNAME_DELIMITER`, e.g.

- `n_periods` for a law over all targets;
- `dead__rate` for a per-target cell, gated or not;
- `dead__predicate__min_wealth` for the gate on `dead`;
- `dead__routes__husband__fallback__solve__wealth__scale` for one phase of a
  route fallback.

A source's own kernels evaluate its law and its gated continuations, so they
bind from the union of the regime's own parameters and its edges' parameters
(`regime_kernel_params`), which refuses a key the two share.

A source's continuation also interpolates on its targets' grids and draws from its
targets' processes. A target's grid points and process parameters supplied through the
parameters live under the target, `flat_params["old"]` holding `wealth__points` and
`income__rho`; the source may carry states of the same names with other values. The
source's kernels therefore read them as `_target_grid__old__wealth__points` and
`_target_grid__old__income__rho` (`target_grid_param_name`), entries
`materialize_granular_transition_params` adds to the source's flat params. The leading
underscore reserves this first segment for the engine: a gate or composition callable
may legitimately own the untagged three-segment path.
"""

from collections.abc import Iterator
from typing import cast

from dags.tree import qname_from_tree_path, tree_path_from_qname

from _lcm.typing import (
    FlatEdgeParams,
    FlatParams,
    FlatRegimeParams,
    QualifiedName,
    RegimeName,
    StateName,
)
from lcm.exceptions import InvalidNameError
from lcm.typing import ParameterName

# Root of the edge namespace, in the user's params and in the engine's.
EDGES = "edges"

# Entries of a target's gate: its predicate and routes; and of one route's fallback
# below `ROUTES`.
PREDICATE = "predicate"
ROUTES = "routes"
FALLBACK = "fallback"

# A predicate or route slot sits at least at `<target>__<entry>__<param>`.
_MIN_GATED_SLOT_DEPTH = 3

# Last path segment of a grid's points supplied through the parameters.
POINTS = "points"

_EMPTY: FlatRegimeParams = frozendict({})


def target_grid_param_name(
    *, target: RegimeName, state: StateName, param: ParameterName
) -> QualifiedName:
    """Return the name a source's kernels read a target state's grid parameter under.

    The parameter is a grid's `points`, or one of a process's own, such as `rho`.
    """
    return qname_from_tree_path(("_target_grid", target, state, param))


def process_param_names(
    *,
    state: StateName,
    params: tuple[ParameterName, ...],
    params_regime: RegimeName | None,
) -> tuple[tuple[QualifiedName, ParameterName], ...]:
    """Pair the name a kernel reads each of a process's parameters under with its own.

    Args:
        state: Name of the process state.
        params: The process's parameters supplied at run time.
        params_regime: Regime declaring the process, if the kernel's own regime is
            another one that reaches it, or `None` to read the kernel's own process.

    Returns:
        Tuple of `(name in the flat params, name in the process)` pairs.

    """
    return tuple(
        (
            qname_from_tree_path((state, param))
            if params_regime is None
            else target_grid_param_name(target=params_regime, state=state, param=param),
            param,
        )
        for param in params
    )


def edge_params(
    *,
    flat_params: FlatParams,
    source: RegimeName,
) -> FlatRegimeParams:
    """Return the parameters of the callables `source`'s edges declare.

    Args:
        flat_params: The engine's params, with or without an edge level.
        source: The source regime.

    Returns:
        The flat mapping keyed by the declaration path below
        `params["edges"][source]`; empty for a source owning no slot.

    """
    edges = cast("FlatEdgeParams", flat_params.get(EDGES, _EMPTY))
    return edges.get(source, _EMPTY)


def regime_kernel_params(
    *,
    flat_params: FlatParams,
    regime_name: RegimeName,
) -> FlatRegimeParams:
    """Return everything a regime's own kernels bind by name.

    A source's kernels evaluate its regime-transition law and gate its gated
    continuations, so they read the regime's own parameters and its edges'
    parameters, by key.

    Args:
        flat_params: The engine's params.
        regime_name: The regime whose kernels are being called.

    Returns:
        The regime's own flat params, extended by its edges' flat params.

    Raises:
        InvalidNameError: If a key names both one of the regime's own parameters
            and one of its edges' parameters.

    """
    own = cast("FlatRegimeParams", flat_params.get(regime_name, _EMPTY))
    edges = edge_params(flat_params=flat_params, source=regime_name)
    if not edges:
        return own
    _fail_if_own_and_edge_keys_collide(own=own, edges=edges, regime_name=regime_name)
    return frozendict({**own, **edges})


def _fail_if_own_and_edge_keys_collide(
    *, own: FlatRegimeParams, edges: FlatRegimeParams, regime_name: RegimeName
) -> None:
    """Refuse a key a regime's own parameters and its edges' parameters share."""
    shared = sorted(set(own) & set(edges))
    if shared:
        key = shared[0]
        regime_path = user_path(path=(regime_name, *tree_path_from_qname(key)))
        edge_path = edge_user_path(source=regime_name, key=key)
        raise InvalidNameError(
            f"The parameter key {key!r} names both a parameter of regime "
            f"'{regime_name}' ({regime_path}) and one of its edges ({edge_path}). "
            "Rename the function, target or argument that spells it."
        )


def is_gated_cell_slot(key: str) -> bool:
    """Return whether an edge slot belongs to a gate predicate or route.

    Those slots are bound by the edge fold and the simulate router on the
    target's grid; every other slot belongs to the source's regime-transition
    law.

    Args:
        key: The slot's key in `flat_params["edges"][source]`.

    Returns:
        Whether the slot's second path segment is `predicate` or `routes`, below
        a target.

    """
    path = tree_path_from_qname(key)
    return len(path) >= _MIN_GATED_SLOT_DEPTH and path[1] in (PREDICATE, ROUTES)


def flat_namespaces(
    flat_params: FlatParams,
) -> Iterator[tuple[tuple[str, ...], FlatRegimeParams]]:
    """Yield every flat namespace of the engine's params with its path.

    Args:
        flat_params: The engine's params.

    Yields:
        Pairs of `(regime,)` and the regime's own flat params, and of
        `("edges", source)` and that source's edge slots, in the order of
        their paths: the order of the mapping is not read.

    """
    for name in sorted(flat_params):
        if name == EDGES:
            edges = cast("FlatEdgeParams", flat_params[name])
            for source in sorted(edges):
                yield (EDGES, source), edges[source]
        else:
            yield (name,), cast("FlatRegimeParams", flat_params[name])


def edge_user_path(*, source: RegimeName, key: str) -> str:
    """Spell an edge slot the way a user writes it.

    Args:
        source: The source regime.
        key: The slot's key in `flat_params["edges"][source]`.

    Returns:
        The subscription chain, e.g. `params['edges']['work']['dead']['rate']`.

    """
    return user_path(path=(EDGES, source, *tree_path_from_qname(key)))


def user_path(*, path: tuple[str, ...]) -> str:
    """Spell a params path as the user's nested subscription chain.

    Args:
        path: The path from the params root to a leaf.

    Returns:
        The subscription chain, e.g. `params['edges']['work']['rate']`.

    """
    return "params" + "".join(f"[{segment!r}]" for segment in path)
