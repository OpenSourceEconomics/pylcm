"""Continuation demand and representation travel through one explicit contract."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

import jax.numpy as jnp
import pytest

from _lcm import engine
from _lcm.continuation import (
    ContinuationSpec,
    EGMContinuationLayout,
    EGMContinuationSpec,
)
from _lcm.egm.carry import EGMCarry
from _lcm.reachability import build_phase_reachability
from _lcm.regime_building.processing import _continuation_demands
from _lcm.solution import contract
from _lcm.typing import RegimeName
from lcm.grids import LinSpacedGrid
from lcm.regime import Regime as UserRegime
from lcm.solver_api import EGM_CONTINUATION, ArtifactKey
from lcm.solvers import EGM, GridSearch
from tests.mock_regime import MockRegime


@dataclass(frozen=True, kw_only=True)
class _WrongKeyContinuation:
    """A numeric-free payload identifying its own continuation schema."""

    artifact_key: ArtifactKey


def _template() -> EGMCarry:
    """Return a finite one-row continuation template."""
    row = jnp.asarray([[0.0, 1.0]])
    return EGMCarry(
        endog_grid=row,
        value=row,
        marginal_utility=jnp.ones_like(row),
        taste_shock_scale=jnp.asarray(0.0),
    )


def test_continuation_payload_alias_has_one_engine_definition() -> None:
    """The engine and solver contract import the same continuation alias."""
    assert engine.ContinuationPayload is contract.ContinuationPayload


def test_solution_kernels_bundle_template_with_its_layout() -> None:
    """A continuation template cannot be published without its interpretation."""
    layout = EGMContinuationLayout(
        retains_discrete_action_rows=False,
        rows_share_state_grid=True,
        n_stacked_candidates=3,
    )
    spec = EGMContinuationSpec(template=_template(), layout=layout)
    kernels = contract.SolutionKernels(
        period_kernels=frozendict(), continuation_spec=spec
    )

    assert kernels.continuation_template is spec.template
    assert cast("EGMContinuationSpec", kernels.continuation_spec).layout is layout


def test_grid_search_declares_the_layout_of_engine_produced_carries() -> None:
    """A brute-force child has shared-grid rows and no discrete-action rows."""
    assert GridSearch().egm_continuation_layout == EGMContinuationLayout(
        retains_discrete_action_rows=False,
        rows_share_state_grid=True,
    )


def test_only_reachable_targets_of_continuation_readers_publish_carries() -> None:
    """Unreachable and value-only targets do not receive an EGM carry artifact."""
    reachability = build_phase_reachability(
        regime_names_by_id=("reader", "value_only", "needed", "unused"),
        n_steps=2,
        active_periods_by_regime=frozendict(
            {"reader": (0,), "value_only": (0,), "needed": (1,), "unused": (1,)}
        ),
        support_by_period=frozendict(
            {
                "reader": frozendict({0: ("needed",)}),
                "value_only": frozendict({0: ("unused",)}),
            }
        ),
        terminal_regimes=frozenset({"needed", "unused"}),
    )
    continuation_reader = EGM(
        savings_grid=LinSpacedGrid(start=0.0, stop=1.0, n_points=4)
    )
    regimes: Mapping[RegimeName, UserRegime] = {
        "reader": MockRegime(terminal=True, solver=continuation_reader),
        "value_only": MockRegime(terminal=True, solver=GridSearch()),
        "needed": MockRegime(terminal=True, solver=GridSearch()),
        "unused": MockRegime(terminal=True, solver=GridSearch()),
    }

    demands = _continuation_demands(
        user_regimes=frozendict(regimes),
        phase_reachability=reachability,
    )
    assert frozenset(target for _source, target, _key in demands) == frozenset(
        {"needed"}
    )


def test_a_spec_accepts_a_template_that_carries_the_declared_key() -> None:
    """Template and declaration agreeing is what makes a spec constructible."""
    spec = ContinuationSpec(template=_template(), artifact_key=EGM_CONTINUATION)

    assert spec.artifact_key == EGM_CONTINUATION


def test_a_template_carrying_another_key_than_the_declared_one_is_refused() -> None:
    """Constructing the spec names the template's key and the declared one."""
    declared = ArtifactKey(type_id="example_solver.euler_residuals", schema_version=2)

    with pytest.raises(ValueError, match="not the declared") as excinfo:
        ContinuationSpec(template=_template(), artifact_key=declared)

    message = str(excinfo.value)
    assert "pylcm.egm.continuation" in message
    assert "example_solver.euler_residuals" in message


def test_period_continuation_schema_uses_the_actual_producer_date() -> None:
    """A terminal producer need not retain the nonterminal producer's operands."""
    first, terminal = _template(), _template()
    declarations = {1: first, 2: terminal}
    spec = ContinuationSpec(
        template=first,
        artifact_key=EGM_CONTINUATION,
        templates_by_period=frozendict(declarations),
    )
    declarations[1] = terminal
    assert spec.template_at(period=1) is first
    assert spec.template_at(period=2) is terminal
    with pytest.raises(ValueError, match="step 0"):
        spec.template_at(period=0)


def test_constant_continuation_schema_preserves_its_template() -> None:
    """A producer with one schema shares that same object at every date."""
    template = _template()
    spec = ContinuationSpec(template=template, artifact_key=EGM_CONTINUATION)
    assert spec.template_at(period=0) is template
    assert spec.template_at(period=2) is template


def test_period_continuation_schema_requires_its_declared_artifact_key() -> None:
    """A dated payload cannot change the artifact's represented object."""
    declared = ArtifactKey(type_id="example_solver.participation", schema_version=1)
    with pytest.raises(ValueError, match="step 1"):
        ContinuationSpec(
            template=_template(),
            artifact_key=EGM_CONTINUATION,
            templates_by_period=frozendict(
                {
                    1: _WrongKeyContinuation(artifact_key=declared),
                }
            ),
        )
