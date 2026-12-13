"""The ledger counts every declared read and pins exactly the undeclared ones.

What the ledger retains is what the selected retention keeps in the solve
result: every regime value, and — under persistence-oriented retention — every
leaf of every continuation payload it selects. A dense program's declared reads
are counted like a planned program's. Two reads remain undeclared — the EGM
family's host read of the target's `breakpoints` leaf, and every read of a
program that declares none — and those are pinned so no release can free them.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest

from _lcm.continuation import ContinuationSpec
from _lcm.execution.core_program import (
    CoreExecutionDisposition,
    ProgramScope,
    ValueRead,
    core_program_graph,
    core_program_order,
)
from _lcm.execution.value_transfer import (
    ResolvedValueTransfer,
    ValueArtifactAddress,
    ValueArtifactKind,
    ValueTransferKind,
)
from _lcm.solution.backward_induction import (
    _build_planned_input_liveness,
    _classify_dispatch_value_artifacts,
    _ProgramExecutionMetadata,
)
from _lcm.solution.continuation_reads import published_continuation_template
from _lcm.solution.undeclared_reads import (
    HOST_READ_CONTINUATION_LEAVES,
    undeclared_read_pins,
)
from _lcm.typing import RegimeName
from lcm import LinSpacedGrid, Model
from lcm.solver_api import EGM_CONTINUATION, ArtifactRef
from lcm.solvers import EGM, NNBEGM
from tests.simulation.test_nnbegm_split_workflow_parity import _MESH
from tests.solution.test_egm_solver import _SAVINGS_GRID
from tests.solution.test_egm_solver import _model as _egm_model
from tests.solution.test_gated_edge_fold_reads import _model as _gated_model
from tests.solution.test_gated_edge_fold_reads import _program_metadata
from tests.test_models import nbegm_jump_ride_along_toy as _jump_ride_along_toy
from tests.test_models import taste_shocks_toy
from tests.test_models.n_nbegm_toy import build_model as _build_nnbegm_model


def _metadata(*, model: Model) -> dict[tuple[str, int, str], _ProgramExecutionMetadata]:
    """Every declared program's metadata, with an aligned one-device plan."""
    sharding = jax.sharding.make_single_device_sharding(jax.devices()[0])
    result: dict[tuple[str, int, str], _ProgramExecutionMetadata] = {}
    for regime_name, regime in model._regimes.items():
        for period, kernel in regime.solution.period_kernels.items():
            for core_key, program in core_program_graph(kernel=kernel).items():
                plan = tuple(
                    _aligned(read=read, sharding=sharding)
                    for read in program.requirements.value_reads
                )
                result[(regime_name, period, core_key)] = _ProgramExecutionMetadata(
                    requirements=program.requirements,
                    disposition=program.disposition,
                    scope=ProgramScope.ANY,
                    input_transfer_plan=(
                        plan
                        if program.disposition is CoreExecutionDisposition.PLANNED
                        else ()
                    ),
                )
    return result


def _aligned(
    *, read: ValueRead, sharding: jax.sharding.Sharding
) -> ResolvedValueTransfer:
    return ResolvedValueTransfer(
        target=read.target,
        source=read.source,
        kind=ValueTransferKind.ALIGNED_LOCAL,
        stored_sharding=sharding,
        source_sharding=sharding,
        expected_shape=(1,),
        expected_dtype=jnp.float64,
    )


def test_every_regime_value_is_retained() -> None:
    """The solve result keeps every regime's value of every active period."""
    model = _egm_model(solver=EGM(savings_grid=_SAVINGS_GRID))
    ledger = _build_planned_input_liveness(
        regimes=model._regimes,
        program_metadata=frozendict(_metadata(model=model)),
        persistable_artifact_refs=frozenset(),
    )

    assert ledger.retained_artifacts == frozenset(
        ValueArtifactAddress(
            kind=ValueArtifactKind.REGIME_VALUE, period=period, regime=name
        )
        for name, regime in model._regimes.items()
        for period in regime.active_periods
    )


def test_a_persisted_continuation_payload_is_retained_leaf_by_leaf() -> None:
    """Persistence-oriented retention keeps every leaf of the payload it selects."""
    model = _egm_model(solver=EGM(savings_grid=_SAVINGS_GRID))
    reference = ArtifactRef(step=3, regime="done", key=EGM_CONTINUATION)
    ledger = _build_planned_input_liveness(
        regimes=model._regimes,
        program_metadata=frozendict(_metadata(model=model)),
        persistable_artifact_refs=frozenset({reference}),
    )
    continuation_specs: frozendict[RegimeName, ContinuationSpec] = frozendict(
        {
            name: regime.solution.continuation_spec
            for name, regime in model._regimes.items()
            if regime.solution.continuation_spec is not None
        }
    )

    assert ledger.retained_artifacts >= frozenset(
        ValueArtifactAddress(
            kind=ValueArtifactKind.CONTINUATION_LEAF,
            period=reference.step,
            regime=reference.regime,
            artifact_key=reference.key,
            leaf_path=path,
        )
        for path in _published_leaf_paths(
            continuation_specs=continuation_specs, target=reference.regime
        )
    )


def test_a_payload_no_retention_selected_is_not_retained() -> None:
    """Value-only retention keeps no continuation leaf on device."""
    model = _egm_model(solver=EGM(savings_grid=_SAVINGS_GRID))
    ledger = _build_planned_input_liveness(
        regimes=model._regimes,
        program_metadata=frozendict(_metadata(model=model)),
        persistable_artifact_refs=frozenset(),
    )

    assert not any(
        artifact.kind is ValueArtifactKind.CONTINUATION_LEAF
        for artifact in ledger.retained_artifacts
    )


def _declared_read_consumer_counts(
    *,
    model: Model,
    metadata: frozendict[tuple[str, int, str], _ProgramExecutionMetadata],
    disposition: CoreExecutionDisposition,
) -> set[int]:
    """Count the consumers the ledger gives every read declared at `disposition`."""
    ledger = _build_planned_input_liveness(
        regimes=model._regimes,
        program_metadata=metadata,
        persistable_artifact_refs=frozenset(),
    )
    return {
        ledger.remaining_counts[read.target]
        for entry in metadata.values()
        if entry.disposition is disposition
        for read in entry.requirements.value_reads
    }


def test_a_dense_program_s_declared_leaf_read_is_a_counted_consumer() -> None:
    """A dense program's continuation-leaf read counts, so it can close.

    A one-cell EV1 model keeps a dense program that declares its reads, which is
    what pins the rule that counting follows the declaration rather than the
    disposition. A leaf carries as many consumers as read it; what matters is
    that none carries zero. `min` on an empty set raises, so a model that
    declared no dense read would fail this rather than pass it vacuously.
    """
    toy = taste_shocks_toy.get_model()
    model = Model(
        regimes={
            name: regime.replace(
                states={"wealth": LinSpacedGrid(start=1.0, stop=3.0, n_points=1)}
            )
            for name, regime in toy.user_regimes.items()
        },
        ages=toy.ages,
        regime_id_class=taste_shocks_toy.ToyRegimeId,
        initial_nodes={40: "alive"},
        edges=toy.edges,
    )

    assert (
        min(
            _declared_read_consumer_counts(
                model=model,
                metadata=frozendict(_metadata(model=model)),
                disposition=CoreExecutionDisposition.DENSE,
            )
        )
        >= 1
    )


def test_a_planned_program_s_declared_leaf_read_is_a_counted_consumer() -> None:
    """A planned EGM program's continuation-leaf read counts, so it can close."""
    model = _egm_model(solver=EGM(savings_grid=_SAVINGS_GRID))

    assert _declared_read_consumer_counts(
        model=model,
        metadata=frozendict(_metadata(model=model)),
        disposition=CoreExecutionDisposition.PLANNED,
    ) == {1}


def test_the_breakpoints_host_read_is_pinned_wherever_a_target_publishes_one() -> None:
    """The leaf the EGM builder reads on the host cannot be declared; it is pinned.

    `n_nbegm_toy` declares no case-piece or schedule boundary, so no variant of
    it ever publishes a `breakpoints` leaf; the ride-along jump-schedule toy
    does, and its `alive` regime is both the source and the self-target — a
    plain NB-EGM regime read by an EGM-family source.
    """
    model = _jump_ride_along_toy.build_model(
        variant="nbegm",
        n_liquid=8,
        liquid_max=30.0,
        n_savings=10,
        savings_max=28.0,
        n_consumption=6,
    )
    ledger = _build_planned_input_liveness(
        regimes=model._regimes,
        program_metadata=frozendict(_metadata(model=model)),
        persistable_artifact_refs=frozenset(),
    )
    pinned = [
        artifact
        for artifact in ledger.remaining_counts
        if artifact.kind is ValueArtifactKind.CONTINUATION_LEAF
        and artifact.leaf_path == ("breakpoints",)
    ]

    assert (
        bool(pinned),
        all(not ledger.is_release_eligible(artifact=artifact) for artifact in pinned),
    ) == (True, True)


def test_host_read_leaves_name_exactly_the_egm_breakpoints_row() -> None:
    """The one host read the EGM family keeps is the target's `breakpoints`."""
    assert dict(HOST_READ_CONTINUATION_LEAVES) == {
        EGM_CONTINUATION: (("breakpoints",),)
    }


def _nested_source_and_period(*, model: Model) -> tuple[RegimeName, int]:
    """Return the nested regime and its middle active period, which reaches a next."""
    source = next(
        name
        for name, regime in model.user_regimes.items()
        if isinstance(regime.solver, NNBEGM)
    )
    active = model._regimes[source].active_periods
    return source, active[len(active) // 2]


def test_planned_accesses_follow_the_kernel_program_order() -> None:
    """Distinct reads of two programs retain their positions after a keyed rebuild."""
    model = _build_nnbegm_model(variant="n_nbegm", outer_search=_MESH)
    source, period = _nested_source_and_period(model=model)
    kernel = model._regimes[source].solution.period_kernels[period]
    order = core_program_order(kernel=kernel)
    programs = _metadata(model=model)
    keys = [(source, period, name) for name in order]
    readers = [key for key in keys if programs[key].requirements.value_reads]
    assert len(readers) >= 2
    selected = {}
    expected = []
    for key in readers[:2]:
        program = programs[key]
        read = program.requirements.value_reads[len(expected)]
        expected.append(read.target)
        selected[key] = replace(
            program,
            requirements=replace(program.requirements, value_reads=(read,)),
            input_transfer_plan=tuple(
                transfer
                for transfer in program.input_transfer_plan
                if transfer.source == read.source
            ),
        )
    assert expected[0] != expected[1]
    ledger = _build_planned_input_liveness(
        regimes=model._regimes,
        program_metadata=frozendict(
            {key: selected[key] for key in reversed(readers[:2])}
        ),
        persistable_artifact_refs=frozenset(),
    )
    assert ledger.accesses_of(dispatch=(period, source)) == tuple(expected)


def _nested_dispatch_programs(
    *, model: Model, scope_suffix: str
) -> tuple[tuple[str, _ProgramExecutionMetadata], ...]:
    """Return one nested regime-period's programs of one dispatch scope."""
    source, period = _nested_source_and_period(model=model)
    kernel = model._regimes[source].solution.period_kernels[period]
    metadata = _metadata(model=model)
    return tuple(
        (key, metadata[source, period, key])
        for key in core_program_order(kernel=kernel)
        if key.endswith(f":{scope_suffix}")
    )


def test_the_adaptive_nested_dispatch_has_no_undeclared_reader() -> None:
    """Every program of the adaptive nested node declares the leaves it reads.

    The keeper and the host-driven adjuster both name their targets' published
    carry leaves, so the node's ledger pins the declared set instead of falling
    back to every reachable leaf.
    """
    model = _build_nnbegm_model(variant="n_nbegm", outer_search=_MESH)

    _, declares_no_reads = _classify_dispatch_value_artifacts(
        programs=_nested_dispatch_programs(model=model, scope_suffix="main")
    )

    assert declares_no_reads is False


def test_the_adaptive_nested_dispatch_pins_no_undeclared_leaf() -> None:
    """A fully declared node's ledger pins nothing beyond what its programs name.

    `n_nbegm_toy` declares no boundary, so none of its targets publishes the
    `breakpoints` row the EGM builder reads on the host, and the undeclared-read
    pin set of the node is empty.
    """
    model = _build_nnbegm_model(variant="n_nbegm", outer_search=_MESH)
    source, period = _nested_source_and_period(model=model)
    _, declares_no_reads = _classify_dispatch_value_artifacts(
        programs=_nested_dispatch_programs(model=model, scope_suffix="main")
    )

    assert (
        undeclared_read_pins(
            regimes=model._regimes,
            regime_name=source,
            period=period,
            declares_no_reads=declares_no_reads,
        )
        == ()
    )


def test_a_program_declaring_no_reads_pins_every_reachable_continuation_leaf() -> None:
    """An undeclared reader pins its targets' values, continuations and leaves."""
    model = _build_nnbegm_model(variant="n_nbegm")
    regimes = model._regimes
    source = next(
        name
        for name, regime in model.user_regimes.items()
        if isinstance(regime.solver, NNBEGM)
    )
    period = regimes[source].active_periods[0]
    pins = undeclared_read_pins(
        regimes=regimes, regime_name=source, period=period, declares_no_reads=True
    )
    targets = regimes[source].solution.reachability.targets(step=period, source=source)
    leaf_pins = {
        (artifact.regime, artifact.leaf_path)
        for artifact in pins
        if artifact.kind is ValueArtifactKind.CONTINUATION_LEAF
    }
    continuation_specs: frozendict[RegimeName, ContinuationSpec] = frozendict(
        {
            name: r.solution.continuation_spec
            for name, r in regimes.items()
            if r.solution.continuation_spec is not None
        }
    )

    assert leaf_pins == {
        (target, path)
        for target in targets
        for path in _published_leaf_paths(
            continuation_specs=continuation_specs, target=target
        )
    }


def _published_leaf_paths(
    *,
    continuation_specs: frozendict[RegimeName, ContinuationSpec],
    target: RegimeName,
) -> tuple[tuple[str, ...], ...]:
    """Return the leaf paths `target`'s continuation publishes, or none."""
    template = published_continuation_template(
        continuation_specs=continuation_specs, target=target
    )
    return () if template is None else tuple(template.leaves())


@pytest.mark.parametrize("declares_no_reads", [True, False])
def test_the_last_period_pins_nothing(*, declares_no_reads: bool) -> None:
    """At the last period there is no next period to read."""
    model = _egm_model(solver=EGM(savings_grid=_SAVINGS_GRID))
    regimes = model._regimes
    name, regime = next(iter(regimes.items()))
    last = regime.solution.reachability.n_steps - 1

    assert (
        undeclared_read_pins(
            regimes=regimes,
            regime_name=name,
            period=last,
            declares_no_reads=declares_no_reads,
        )
        == ()
    )


def test_a_rolled_gated_continuation_aliases_the_same_edge_one_period_later() -> None:
    """An edge that does not fold at a period keeps the later period's buffer."""
    model = _gated_model()
    ledger = _build_planned_input_liveness(
        regimes=model._regimes,
        program_metadata=frozendict(_program_metadata(model=model)),
        persistable_artifact_refs=frozenset(),
    )

    assert all(
        source.kind is target.kind
        and target.period == source.period + 1
        and source.regime == target.regime
        and source.target_regime == target.target_regime
        for source, target in ledger.aliases.items()
    )
