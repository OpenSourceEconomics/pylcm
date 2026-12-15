"""shared_draws: target regimes' draws over equal grids share one name.

Every block sums its own draws, so `sum_{d2} f(d2) = sum_{d1} f(d1)`: renaming a draw of
one block to the name of an equal-gridded draw of another is an identity. It is paired
by law and grid, so the factors two targets build from the same law (same object or
same code, the same constants and runtime keys) become identical and the planner builds
and sums them once. Keys come from the traced jaxprs, with the runtime parameters read
recorded: equal keys are equal tables for any params.
"""

from collections.abc import Hashable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from _lcm.bellman_compiler.ir import params
from _lcm.bellman_compiler.ir.graph import (
    BellmanIR,
    Factor,
    FactorFunction,
    Period,
    VarName,
    VarValues,
)
from _lcm.bellman_compiler.ir.params import FlatParamsView
from _lcm.bellman_compiler.rules.base import Decision, GraphRule, GraphTarget
from _lcm.typing import ArgumentTree
from _lcm.utils.containers import unique_in_order
from lcm.exceptions import ModelInitializationError, PyLCMError
from lcm.typing import ScalarInt, ValueND

# Renamed draws a decision lists before eliding the rest.
_SHOWN_RENAMES = 4


def _off(*, target: GraphTarget) -> tuple[Decision, ...]:
    del target
    return (Decision("shared_draws", "disabled", "every target builds its own tables"),)


def _rewrite(*, target: GraphTarget) -> tuple[Decision, ...]:
    ir = target.ir
    blocks = ir.target_order
    rename: dict[VarName, VarName] = {}
    for i, b in enumerate(blocks[1:], 1):
        taken: set[VarName] = set()
        for d2 in ir.blocks[b]:
            v2 = ir.vars[d2]
            for a in blocks[:i]:
                d1 = next(
                    (
                        d
                        for d in ir.blocks[a]
                        if d not in taken
                        and d not in rename
                        and ir.vars[d].law == v2.law
                        and ir.vars[d].size == v2.size
                        and np.array_equal(
                            np.asarray(ir.vars[d].values), np.asarray(v2.values)
                        )
                    ),
                    None,
                )
                if d1 is not None and d1 not in ir.blocks[b]:
                    rename[d2] = d1
                    taken.add(d1)
                    break
    if not rename:
        return (Decision("shared_draws", "not used", "no draws over equal grids"),)
    _rename_draws(ir=ir, rename=frozendict(rename))
    keyed = _key_factors(ir=ir, flat=target.flat)
    shared = sorted({f"{d2} = {d1}" for d2, d1 in rename.items()})
    return (
        Decision(
            "shared_draws",
            "applied",
            f"{len(rename)} draws renamed ({'; '.join(shared[:_SHOWN_RENAMES])}"
            f"{' …' if len(shared) > _SHOWN_RENAMES else ''}); tables shared: "
            + (", ".join(keyed) if keyed else "none"),
        ),
    )


SHARED_DRAWS = GraphRule(
    name="shared_draws",
    statement="sum_{d2} f(d2) = sum_{d1} f(d1) for draws over equal grids",
    rewrite=_rewrite,
    off=_off,
)


@dataclass(frozen=True, eq=False)
class _Injecting:
    """A factor function reading its own draw names, fed from the shared ones."""

    fn: FactorFunction
    local: frozendict[VarName, VarName]

    def __call__(self, *, values: VarValues, period: Period) -> ArgumentTree:
        fed = {d2: values[d1] for d2, d1 in self.local.items() if d1 in values}
        return self.fn(values=frozendict({**values, **fed}), period=period)


def _rename_draws(*, ir: BellmanIR, rename: frozendict[VarName, VarName]) -> None:
    def renamed(names: tuple[VarName, ...]) -> tuple[VarName, ...]:
        return unique_in_order(tuple(rename.get(n, n) for n in names))

    for f in ir.factors:
        if f.block is None:
            continue
        local = frozendict(
            {d2: d1 for d2, d1 in rename.items() if ir.vars[d2].target == f.block}
        )
        f.scope = renamed(f.scope)
        f.out_var = rename.get(f.out_var, f.out_var) if f.out_var else None
        f.read_axes = tuple(rename.get(a, a) for a in f.read_axes)
        f.coords = tuple(
            (c[0], _injecting(fn=c[1], local=local), renamed(c[2]), *c[3:])
            for c in f.coords
        )
        if f.fn is not None and local:
            f.fn = _injecting(fn=f.fn, local=local)
        if f.id in ir.exact_scopes:
            ir.exact_scopes = ir.exact_scopes | {f.id: renamed(ir.exact_scopes[f.id])}
        if f.id in ir.declared_scopes:
            ir.declared_scopes = ir.declared_scopes | {
                f.id: renamed(ir.declared_scopes[f.id])
            }
    ir.axis_order = renamed(ir.axis_order)
    ir.blocks = frozendict({b: renamed(ds) for b, ds in ir.blocks.items()})
    ir.vars = frozendict({v: var for v, var in ir.vars.items() if v not in rename})


def _injecting(
    *, fn: FactorFunction, local: frozendict[VarName, VarName]
) -> FactorFunction:
    return _Injecting(fn=fn, local=local) if local else fn


def _key_factors(*, ir: BellmanIR, flat: FlatParamsView) -> tuple[str, ...]:
    first: dict[Hashable, Factor] = {}
    shared = []
    for f in ir.factors:
        if f.block is None:
            continue
        f.key = _factor_key(ir=ir, factor=f, flat=flat)
        if f.key is None:
            continue
        if f.key in first and first[f.key].block != f.block:
            shared.append(f"{f.id}={first[f.key].id}")
        first.setdefault(f.key, f)
    return tuple(shared)


def _factor_key(
    *, ir: BellmanIR, factor: Factor, flat: FlatParamsView
) -> Hashable | None:
    """Return what makes two factors build the same table, or None if not keyable."""
    f = factor
    if f.fn is None or f.coords or f.kind == "read":
        return None
    scope = ir.order(
        frozenset(
            a
            for a in set(f.scope) | set(ir.exact_scopes.get(f.id, ()))
            if a != f.out_var
        )
    )
    xs = [jnp.asarray(np.asarray(ir.vars[v].values)[0]) for v in scope]
    fn: FactorFunction = f.fn

    def traced(period: ScalarInt, *values: ValueND) -> ArgumentTree:
        return fn(values=frozendict(zip(scope, values, strict=True)), period=period)

    try:
        with params.runtime(flat):
            with params.recording() as seen:
                closed = jax.make_jaxpr(traced)(jnp.asarray(0, jnp.int32), *xs)
            addresses = seen.addresses
            parameter_values = tuple(
                params.get(regime=regime, key=key) for regime, key in addresses
            )

            # keyword-only-exempt: library-callback=jax.make_jaxpr
            def traced_with_parameters(
                period: ScalarInt,
                values: tuple[ValueND, ...],
                runtime_values: tuple[params.ParamValue, ...],
            ) -> ArgumentTree:
                with params.overriding(
                    frozendict(zip(addresses, runtime_values, strict=True))
                ):
                    return traced(period, *values)

            # Runtime parameters must be jaxpr inputs: their build-time zeros
            # do not distinguish different bindings of the same parameter set.
            # A parameter-free factor keeps its already traced expression.
            if addresses:
                closed = jax.make_jaxpr(traced_with_parameters)(
                    jnp.asarray(0, jnp.int32), tuple(xs), parameter_values
                )
            parameter_bindings = tuple(
                (address, jax.tree.structure(value))
                for address, value in zip(addresses, parameter_values, strict=True)
            )
    except PyLCMError:
        raise
    except Exception as error:
        msg = (
            f"Factor {f.id!r} (computing {f.out_var!r}) failed to trace on its "
            f"build-time inputs ({type(error).__name__}: {error}). Every factor is "
            "traced when the model is built; make the functions it calls evaluate on "
            "one grid point of each variable they read."
        )
        raise ModelInitializationError(msg) from error
    consts = tuple(
        (np.shape(c), str(np.asarray(c).dtype), np.asarray(c).tobytes())
        for c in closed.consts
    )
    return (
        f.kind,
        f.interp,
        f.pinned,
        f.out_var,
        scope,
        str(closed.jaxpr),
        consts,
        parameter_bindings,
    )
