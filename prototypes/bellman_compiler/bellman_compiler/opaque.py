"""The fallback: a regime the IR cannot represent runs pylcm's own period kernel.

The brute-force plan is always legal, so the compiler never needs to refuse a model.
A regime (or period group) whose constructs the IR does not model is solved by the
period kernel GridSearch built for it, as one opaque factor over the regime's states.
It reads the next-period values (and continuation payloads) the rest of the backward
induction produced, compiled plan or fallback alike, so a model mixes both freely.

The kernel is called through the same protocol the engine uses: it receives a
`compiled_cores` mapping and orchestrates its own programs. That covers a single
GridSearch core (Q_and_F, constraints, continuation reads, taste shocks, current-period
shocks, nonlinear certainty equivalents, Decoupled) as well as kernels that are graphs
of programs (collective regimes' policy queries, participation checks).

What the compiler adds: for a single-program core, the widths of its tiled cell axis
and streamed action axis, admitted against the memory budget with XLA's own report.
"""

import dataclasses
import itertools
import logging
from dataclasses import dataclass, field
from types import MappingProxyType

import jax
import jax.numpy as jnp
import numpy as np

from _lcm.execution.core_program import CoreBuildContext
from _lcm.solution.backward_induction import _states_for_period
from _lcm.solution.kernel_output import consume_kernel_output

_LOG = logging.getLogger("bellman_compiler")


@dataclass
class OpaquePeriod:
    """pylcm's period kernel for one regime-period, with the cores it is handed."""

    regime: str
    period: int
    cores: dict  # core name -> callable(**kwargs)
    widths: dict  # chosen widths of a single-program core ({} otherwise)
    need: int | None  # bytes XLA reports for an admitted single-program core
    reason: str
    dropped: list[str] = field(default_factory=list)

    def describe(self) -> str:
        if self.need is None:
            what = f"kernel graph {tuple(self.cores)}, jitted cores"
        else:
            w = ", ".join(
                f"{k.removeprefix('_lcm_')}={v}" for k, v in self.widths.items()
            )
            what = f"GridSearch core [{w or 'no tiled axes'}], XLA {self.need / 2**20:.1f} MiB"
        return f"fallback(regime={self.regime!r}, period={self.period}): {what}; {self.reason}"


class OpaqueRegime:
    """All fallback periods of one regime."""

    def __init__(self, ctx, regime: str, reason: str, budget: int):
        self.ctx = ctx
        self.name = regime
        self.reason = reason
        self.budget = budget
        self.internal = ctx.model._regimes[regime]
        if self.internal.gated_edges:
            raise NotImplementedError(f"{regime}: gated edges need pylcm's edge fold")
        self.flat = ctx.flat
        self.base = self.internal.solution.state_action_space(
            regime_params=ctx.flat[regime]
        )
        self.periods: dict[int, OpaquePeriod] = {}
        self._cache: dict = {}
        # a model whose kernels exchange continuation payloads is compiled lazily
        self.payloads = any(
            r.solution.continuation_spec is not None
            for r in ctx.model._regimes.values()
        )

    def refresh(self, ctx) -> None:
        """Reuse the compiled cores for a new solve: take its parameters and grids."""
        self.ctx = ctx
        self.flat = ctx.flat
        self.base = self.internal.solution.state_action_space(
            regime_params=ctx.flat[self.name]
        )

    def _space(self, period: int):
        return dataclasses.replace(
            self.base,
            states=MappingProxyType(
                dict(
                    _states_for_period(
                        regime=self.internal,
                        state_action_space=self.base,
                        period=period,
                    )
                )
            ),
        )

    def compile(self, period: int, V_specs: dict) -> OpaquePeriod:
        kernel = self.internal.solution.period_kernels[period]
        programs = kernel.core_programs()
        if tuple(programs) == ("main",) and not self.payloads:
            op = self._admit(period, programs["main"], V_specs)
        else:
            cores = {}
            for name, program in programs.items():
                widths = next(_width_candidates(program))
                key = (id(program.function), tuple(sorted(widths.items())))
                if key not in self._cache:
                    self._cache[key] = jax.jit(
                        lambda _f=program.function, _w=widths, **kw: _f(**kw, **_w)
                    )
                cores[name] = self._cache[key]
            op = OpaquePeriod(self.name, period, cores, {}, None, self.reason)
        self.periods[period] = op
        return op

    def _admit(self, period: int, program, V_specs: dict) -> OpaquePeriod:
        """Compile the single core at the widest widths XLA fits in the budget."""
        dummy = {t: jnp.zeros(s.shape, s.dtype) for t, s in V_specs.items()}
        args = dict(
            program.argument_builder(
                CoreBuildContext(
                    state_action_space=self._space(period),
                    next_regime_to_V_arr=dummy,
                    next_regime_to_continuation={},
                    flat_params=self.flat,
                    period=period,
                    ages=self.ctx.model._time,
                )
            )
        )
        specs = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(np.shape(x), jnp.asarray(x).dtype), args
        )
        sig = (
            jax.tree.structure(specs),
            tuple((s.shape, str(s.dtype)) for s in jax.tree.leaves(specs)),
        )
        dropped = []
        for widths in _width_candidates(program):
            key = (id(program.function), tuple(sorted(widths.items())), sig)
            if key not in self._cache:
                fn = jax.jit(lambda a, _w=dict(widths): program.function(**a, **_w))
                compiled = fn.lower(specs).compile()
                mem = compiled.memory_analysis()
                need = (
                    int(mem.temp_size_in_bytes + mem.output_size_in_bytes) if mem else 0
                )
                self._cache[key] = (compiled, need)
            compiled, need = self._cache[key]
            if need <= self.budget:
                return OpaquePeriod(
                    self.name,
                    period,
                    {"main": lambda _c=compiled, **kw: _c(kw)},
                    dict(widths),
                    need,
                    self.reason,
                    dropped,
                )
            dropped.append(
                f"widths {widths}: XLA needs {need / 2**20:.0f} MiB > budget "
                f"{self.budget / 2**20:.0f} MiB"
            )
        msg = (
            f"{self.name} period {period}: no GridSearch width fits\n  "
            + "\n  ".join(dropped)
        )
        raise MemoryError(msg)

    def run(self, period: int, V_next: dict, C_next: dict, same_period: dict):
        """Call the period kernel; return (value, continuation payload or None)."""
        kernel = self.internal.solution.period_kernels[period]
        kw = {}
        if self.internal.same_period_ref_regimes:
            kw["same_period_regime_to_V_arr"] = MappingProxyType(
                {r: same_period[r] for r in self.internal.same_period_ref_regimes}
            )
        out = kernel(
            compiled_cores=MappingProxyType(self.periods[period].cores),
            state_action_space=self._space(period),
            next_regime_to_V_arr=MappingProxyType(V_next),
            next_regime_to_continuation=MappingProxyType(C_next),
            flat_params=self.flat,
            period=period,
            ages=self.ctx.model._time,
            logger=_LOG,
            **kw,
        )
        spec = self.internal.solution.continuation_spec
        key = (
            None
            if spec is None
            or (spec.templates_by_period and period not in spec.templates_by_period)
            else spec.artifact_key
        )
        result = consume_kernel_output(
            output=out,
            continuation_key=key,
            regime_name=self.name,
            period=period,
            artifact_authorities=self.internal.solution.artifact_authorities,
        )
        return result.value, result.continuation


def _width_candidates(program):
    """Widths for the core's planner-visible axes: full first, then halving.

    Each step halves (at least) one axis, alternating, so a budget is met after a few
    compiles even on large grids. Widths are divisors of the extent, respecting the
    axis's minimum width and alignment.
    """
    axes = []
    for a in program.requirements.axes:
        extent = (
            a.extent if hasattr(a, "extent") else int(np.prod(a.coordinate_extents))
        )
        lo = max(1, getattr(a, "minimum_width", 1))
        align = max(1, getattr(a, "alignment", 1))
        ws = sorted(
            {
                w
                for w in range(lo, extent + 1)
                if extent % w == 0 and (w == extent or w % align == 0)
            },
            reverse=True,
        )
        axes.append((a.width_keyword, ws))
    if not axes:
        yield {}
        return
    current = [ws[0] for _, ws in axes]
    yield {k: w for (k, _), w in zip(axes, current, strict=True)}
    for step in itertools.count():
        moved = False
        for j in [(step + i) % len(axes) for i in range(len(axes))]:
            _, ws = axes[j]
            smaller = [w for w in ws if w <= current[j] // 2]
            if smaller:
                current[j] = smaller[0]
                moved = True
                break
        if not moved:
            return
        yield {k: w for (k, _), w in zip(axes, current, strict=True)}
