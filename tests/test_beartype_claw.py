"""The beartype claw is live on the entire `lcm` package.

The claw uses `INTERNAL_CONF`, so type violations in internal helpers
surface as beartype's own `BeartypeCallHintViolation`. User-facing
constructors (`Model`, `Regime`, `StochasticTransition`, every grid and shock,
`@categorical`, `as_leaf`) carry their own explicit `@beartype(conf=...)`
decorators that map violations to the relevant project exception
(`ModelInitializationError`, `RegimeInitializationError`,
`GridInitializationError`, `InvalidParamsError`); those decorators stack
on top of the claw and win at the user boundary.

Each `test_*_with_bad_arg_raises_project_exception` test confirms that an
ill-typed argument to a public constructor surfaces as the project exception,
not as `BeartypeCallHintViolation`.
"""

import ast
import importlib
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from beartype import beartype
from beartype.door import is_bearable
from beartype.roar import BeartypeCallHintParamViolation
from jaxtyping import Int, Scalar

import _lcm
import lcm
from _lcm.optimization.golden_section import maximize_golden_section
from _lcm.regime_building.max_Q_over_a import get_argmax_and_max_Q_over_a
from _lcm.typing import CheckedFrozenDict
from lcm import AgeGrid, LinSpacedGrid, Model
from lcm.exceptions import (
    GridInitializationError,
    ModelInitializationError,
    RegimeInitializationError,
)
from lcm.regime import Regime as UserRegime
from lcm.typing import RegimeName
from tests.single_member import SELF, SELF_PARETO_WEIGHTS, with_member_axis

_LIST_UNDECORATED_FUNCTIONS = """
import importlib
import pkgutil
import warnings

warnings.simplefilter("always")
with warnings.catch_warnings(record=True) as caught:
    import _lcm
    import lcm

    for package in (lcm, _lcm):
        for module in pkgutil.walk_packages(package.__path__, f"{package.__name__}."):
            importlib.import_module(module.name)
for warning in caught:
    if type(warning.message).__name__ == "BeartypeClawDecorWarning":
        print(str(warning.message).split(" in file ")[0])
"""


def test_claw_decorates_every_function_lcm_imports() -> None:
    """Importing every `lcm` and `_lcm` module leaves no function undecorated.

    beartype warns instead of failing when it cannot build a check for a
    function, and the function then runs unchecked; no import may emit such a
    warning. Every module is imported, not just `import lcm`, because modules
    imported only on first use would otherwise escape the check.
    """
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _LIST_UNDECORATED_FUNCTIONS],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout == ""


def test_claw_allows_with_signature_wrapper_over_named_param_function() -> None:
    """A `with_signature` wrapper over a function with named parameters stays
    callable under the package claw.

    `get_argmax_and_max_Q_over_a` returns a `dags.with_signature` wrapper
    around a function whose parameters — `next_regime_to_V_arr` plus the
    `**states_actions_params` it expands — are named explicitly rather than
    being a bare `*args, **kwargs` forwarder. The claw decorates that
    wrapper. The wrapper advertises a permissive forwarder via its
    `__annotations__`, so the claw must enforce nothing against the
    synthetic, annotation-free `__signature__`; otherwise every call fails
    because each parameter is checked against the `inspect.Parameter.empty`
    sentinel.
    """

    def Q_and_F(
        *,
        next_regime_to_V_arr: frozendict[RegimeName, jnp.ndarray],  # noqa: ARG001
        action: jnp.ndarray,
        state: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        return action, action >= state

    argmax_and_max_Q_over_a = get_argmax_and_max_Q_over_a(
        Q_and_F=with_member_axis(Q_and_F),
        action_names=("action",),
        state_names=("state",),
        members=SELF,
        pareto_weights=SELF_PARETO_WEIGHTS,
    )

    argmax, maximum = cast(
        "tuple[jax.Array, jax.Array]",
        argmax_and_max_Q_over_a(
            next_regime_to_V_arr=frozendict({"working": jnp.arange(3.0)}),
            action=jnp.array([0.0, 1.0, 2.0]),
            state=jnp.array(0.0),
        ),
    )

    assert int(argmax) == 2
    assert float(maximum[0]) == 2.0


def _fori_loop_body_index_annotations() -> list[tuple[str, str, str]]:
    """Every `fori_loop` body index annotation in the clawed packages.

    Derived by scanning the packages rather than listed, so a new `fori_loop`
    is covered the day it is written instead of the day someone remembers to
    extend an enumeration.

    Returns `(module, body function, annotation source)` triples. Bodies with an
    unannotated index (bare lambdas) are skipped: there is nothing for the claw
    to enforce against.
    """
    annotations = []
    for package in (_lcm, lcm):
        root = Path(package.__file__).parent
        for path in sorted(root.rglob("*.py")):
            # Explicit encoding: the default is the locale's, which is cp1252 on
            # the Windows runner, and the sources this scans contain UTF-8
            # em-dashes. Without it the test fails with a `UnicodeDecodeError`
            # that has nothing to do with what it is checking.
            tree = ast.parse(path.read_text(encoding="utf-8"))
            bodies = {
                node.name: node
                for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef)
            }
            module = ".".join(
                (package.__name__, *path.relative_to(root).with_suffix("").parts)
            ).removesuffix(".__init__")
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                if not ast.unparse(node.func).endswith("fori_loop"):
                    continue
                # `fori_loop(lower, upper, body, init)` — the body is third.
                body_name = _fori_loop_body_name(node.args[2])
                if body_name is None:
                    continue
                index = bodies[body_name].args.args[0]
                if index.annotation is None:
                    continue
                annotations.append((module, body_name, ast.unparse(index.annotation)))
    return annotations


def _fori_loop_body_name(body_arg: ast.expr) -> str | None:
    """The module-level function a `fori_loop` body argument names, if any.

    A body is either the bare name of a module-level function or a
    `functools.partial` of one that binds the closed-over operands; a lambda or
    any other expression names nothing the claw could annotate.
    """
    if isinstance(body_arg, ast.Name):
        return body_arg.id
    if (
        isinstance(body_arg, ast.Call)
        and ast.unparse(body_arg.func) in {"partial", "functools.partial"}
        and body_arg.args
        and isinstance(body_arg.args[0], ast.Name)
    ):
        return body_arg.args[0].id
    return None


def test_every_fori_loop_body_index_annotation_admits_a_python_int() -> None:
    """A `fori_loop` body must accept the EAGER index, which is a plain `int`.

    `fori_loop` called with static Python-int bounds really loops in Python
    under `jax.disable_jit()` and hands the body an `int`; only under trace is
    the index a tracer. The claw is registered unconditionally, so an
    array-only annotation turns every eager call into a type violation — a
    deterministic failure with no numerical symptom, which is how it survived a
    green suite until a jitted-vs-eager agreement test became the first eager
    caller of the exact-arithmetic kernel in `upper_envelope.query`.

    This is the class, not the witness: the sites are discovered by scanning.
    """
    array_only = Int[Scalar, ""]
    assert not is_bearable(0, array_only), (
        "self-check: the predicate must be able to FAIL, otherwise this test "
        "passes vacuously for every annotation"
    )

    sites = _fori_loop_body_index_annotations()
    assert len(sites) >= 1, (
        f"the scan found {len(sites)} annotated `fori_loop` bodies; the known "
        "one lives in `_lcm.optimization.golden_section`, so a smaller count "
        "means the scan broke, not that the code is clean. The second site, in "
        "`_lcm.egm.upper_envelope.query`, carries arrays through a `lax.scan` "
        "and annotates no loop index at all."
    )

    rejected = []
    for module, body, annotation in sites:
        namespace = vars(importlib.import_module(module))
        hint = eval(annotation, namespace)  # noqa: S307
        if not is_bearable(0, hint):
            rejected.append(f"{module}.{body}: {annotation}")
    assert not rejected, (
        "these `fori_loop` body indices reject the eager Python `int`: "
        + "; ".join(rejected)
    )


def test_golden_section_runs_eagerly() -> None:
    """`maximize_golden_section` is reachable with the claw live and jit off."""
    with jax.disable_jit():
        result = maximize_golden_section(
            objective=lambda x: -((x - 0.25) ** 2),
            lower=jnp.array([0.0, -1.0]),
            upper=jnp.array([1.0, 2.0]),
            iterations=8,
        )
    assert np.allclose(np.asarray(result.x), 0.25, atol=1e-2)


def test_regime_with_bad_arg_raises_project_exception() -> None:
    """A bad `Regime` argument surfaces as `RegimeInitializationError`."""
    with pytest.raises(RegimeInitializationError):
        UserRegime(
            states={"wealth": LinSpacedGrid(start=1.0, stop=10.0, n_points=3)},
            functions="not a mapping",  # ty: ignore[invalid-argument-type]
        )


def test_model_with_bad_arg_raises_project_exception() -> None:
    """A bad `Model` argument surfaces as `ModelInitializationError`."""
    with pytest.raises(ModelInitializationError):
        Model(
            ages=AgeGrid(start=25, inclusive_stop=75, step="Y"),
            regimes="not a mapping",  # ty: ignore[invalid-argument-type]
            regime_id_class=int,  # ty: ignore[invalid-argument-type]
            initial_nodes={25: "n"},
            edges={},
        )


def test_linspaced_grid_with_bad_arg_raises_project_exception() -> None:
    """A bad `LinSpacedGrid` argument surfaces as `GridInitializationError`."""
    with pytest.raises(GridInitializationError):
        LinSpacedGrid(
            start="not a number",  # ty: ignore[invalid-argument-type]
            stop=10.0,
            n_points=3,
        )


@beartype
def _takes_plain_frozendict(value: frozendict[str, int]) -> None:
    """Accept a mapping under beartype's plain `frozendict` hint."""


@beartype
def _takes_checked_frozendict(value: CheckedFrozenDict[str, int]) -> None:
    """Accept a mapping under the entry-checking alias."""


@beartype
def _takes_nested_checked_frozendict(
    value: CheckedFrozenDict[str, CheckedFrozenDict[str, int]],
) -> None:
    """Accept a two-level mapping under the entry-checking alias at both levels."""


# Every entry of each mapping is wrong, so beartype's one sampled entry is always
# a wrong one.
_WRONG_MAPPINGS = [
    pytest.param(frozendict({0: 1, 1: 2}), id="wrong-key-type"),
    pytest.param(frozendict({"a": "b", "c": "d"}), id="wrong-value-type"),
    pytest.param({"a": 1}, id="not-a-frozendict"),
]


@pytest.mark.xfail(
    strict=True,
    raises=pytest.fail.Exception,
    reason=(
        "beartype/beartype#783: beartype checks a `frozendict[K, V]` hint for the "
        "container only. When this test passes, the locked beartype checks entries: "
        "replace `CheckedFrozenDict` in `_lcm.typing` by plain `frozendict[K, V]`."
    ),
)
def test_plain_frozendict_hint_still_skips_its_entries() -> None:
    """Canary for the upstream gap behind `CheckedFrozenDict`."""
    with pytest.raises(BeartypeCallHintParamViolation):
        _takes_plain_frozendict(frozendict({"a": "b"}))  # ty: ignore[invalid-argument-type]


def test_checked_frozendict_accepts_a_frozendict_of_the_named_types() -> None:
    _takes_checked_frozendict(frozendict({"a": 1}))


@pytest.mark.parametrize("value", _WRONG_MAPPINGS)
def test_checked_frozendict_refuses_a_wrong_entry_or_container(
    value: Mapping[str | int, int | str],
) -> None:
    with pytest.raises(BeartypeCallHintParamViolation):
        _takes_checked_frozendict(value)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("value", _WRONG_MAPPINGS)
def test_checked_frozendict_checks_a_nested_level(
    value: Mapping[str | int, int | str],
) -> None:
    """Nested in itself, the alias still checks the inner mapping's entries."""
    _takes_nested_checked_frozendict(frozendict({"a": frozendict({"b": 1})}))
    with pytest.raises(BeartypeCallHintParamViolation):
        _takes_nested_checked_frozendict(
            frozendict({"a": value, "b": value})  # ty: ignore[invalid-argument-type]
        )
