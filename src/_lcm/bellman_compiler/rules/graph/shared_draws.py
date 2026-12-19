"""shared_draws: target regimes' draws over equal grids share one name.

Every block sums its own draws, so `sum_{d2} f(d2) = sum_{d1} f(d1)`: renaming a draw of
one block to the name of an equal-gridded draw of another is an identity. It is paired
by law and grid, so the factors two targets build from the same law (same object or
same code, the same constants and runtime keys) become identical and the planner builds
and sums them once. Keys come from the traced jaxprs, with the runtime parameters read
recorded: equal keys are equal tables for any params.
"""

from collections.abc import Hashable
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

from _lcm.bellman_compiler.ir.graph import (
    BellmanIR,
    Factor,
    FactorFunction,
    Period,
    VarName,
    VarValues,
)
from _lcm.bellman_compiler.ir.params import (
    FlatParamsView,
    ParamAddress,
    Params,
    ParamValue,
)
from _lcm.bellman_compiler.rules.base import (
    Decision,
    GraphRule,
    GraphTarget,
    Rewritten,
)
from _lcm.typing import ArgumentTree
from _lcm.utils.containers import unique_in_order
from lcm.exceptions import ModelInitializationError, PyLCMError
from lcm.typing import ScalarInt, ValueND

# Renamed draws a decision lists before eliding the rest.
_SHOWN_RENAMES = 4


def _off(*, target: GraphTarget) -> Rewritten:
    return target.ir, (
        Decision("shared_draws", "disabled", "every target builds its own tables"),
    )


def _rewrite(*, target: GraphTarget) -> Rewritten:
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
        return ir, (Decision("shared_draws", "not used", "no draws over equal grids"),)
    ir, keyed = _key_factors(
        ir=_rename_draws(ir=ir, rename=frozendict(rename)), flat=target.flat
    )
    shared = sorted({f"{d2} = {d1}" for d2, d1 in rename.items()})
    return ir, (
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

    @property
    def addresses(self) -> tuple[ParamAddress, ...]:
        return self.fn.addresses

    def __call__(
        self, *, values: VarValues, period: Period, params: Params
    ) -> ArgumentTree:
        fed = {d2: values[d1] for d2, d1 in self.local.items() if d1 in values}
        return self.fn(
            values=frozendict({**values, **fed}), period=period, params=params
        )


def _rename_draws(*, ir: BellmanIR, rename: frozendict[VarName, VarName]) -> BellmanIR:
    """Return the IR with the draws renamed (the factors of every block, the axes)."""

    def renamed(names: tuple[VarName, ...]) -> tuple[VarName, ...]:
        return unique_in_order(tuple(rename.get(n, n) for n in names))

    def renamed_factor(f: Factor) -> Factor:
        if f.block is None:
            return f
        local = frozendict(
            {d2: d1 for d2, d1 in rename.items() if ir.vars[d2].target == f.block}
        )
        return replace(
            f,
            scope=renamed(f.scope),
            out_var=rename.get(f.out_var, f.out_var) if f.out_var else None,
            read_axes=tuple(rename.get(a, a) for a in f.read_axes),
            coords=tuple(
                (c[0], _injecting(fn=c[1], local=local), renamed(c[2]), *c[3:])
                for c in f.coords
            ),
            fn=_injecting(fn=f.fn, local=local) if f.fn is not None and local else f.fn,
        )

    in_blocks = frozenset(f.id for f in ir.factors if f.block is not None)

    def renamed_scopes(
        scopes: frozendict[str, tuple[VarName, ...]],
    ) -> frozendict[str, tuple[VarName, ...]]:
        return frozendict(
            {k: renamed(v) if k in in_blocks else v for k, v in scopes.items()}
        )

    return replace(
        ir,
        factors=tuple(renamed_factor(f) for f in ir.factors),
        exact_scopes=renamed_scopes(ir.exact_scopes),
        declared_scopes=renamed_scopes(ir.declared_scopes),
        axis_order=renamed(ir.axis_order),
        blocks=frozendict({b: renamed(ds) for b, ds in ir.blocks.items()}),
        vars=frozendict({v: var for v, var in ir.vars.items() if v not in rename}),
    )


def _injecting(
    *, fn: FactorFunction, local: frozendict[VarName, VarName]
) -> FactorFunction:
    return _Injecting(fn=fn, local=local) if local else fn


def _key_factors(
    *, ir: BellmanIR, flat: FlatParamsView
) -> tuple[BellmanIR, tuple[str, ...]]:
    """Return the IR with every block factor keyed, and the tables keys share."""
    keyed = tuple(
        f
        if f.block is None
        else replace(f, key=_factor_key(ir=ir, factor=f, flat=flat))
        for f in ir.factors
    )
    first: dict[Hashable, Factor] = {}
    shared = []
    for f in keyed:
        if f.block is None or f.key is None:
            continue
        if f.key in first and first[f.key].block != f.block:
            shared.append(f"{f.id}={first[f.key].id}")
        first.setdefault(f.key, f)
    return replace(ir, factors=keyed), tuple(shared)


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

    addresses = fn.addresses

    # keyword-only-exempt: library-callback=jax.make_jaxpr
    def traced(
        period: ScalarInt,
        values: tuple[ValueND, ...],
        runtime_values: tuple[ParamValue, ...],
    ) -> ArgumentTree:
        # Runtime parameters must be jaxpr inputs: their build-time zeros do not
        # distinguish different bindings of the same parameter set. The factor
        # reads the parameters it declares and no other: an undeclared read raises.
        return fn(
            values=frozendict(zip(scope, values, strict=True)),
            period=period,
            params=Params(
                flat=frozendict(),
                replaced=frozendict(zip(addresses, runtime_values, strict=True)),
            ),
        )

    try:
        view = Params(flat=flat)
        parameter_values = tuple(
            view.get(regime=regime, key=key) for regime, key in addresses
        )
        closed = jax.make_jaxpr(traced)(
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
