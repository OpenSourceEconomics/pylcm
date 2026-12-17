"""A period kernel's native core-program graph is its only execution authority."""

import ast
import dataclasses
import inspect
import textwrap
from collections.abc import Callable, Mapping
from typing import cast

import jax
import jax.numpy as jnp
import pytest
from beartype.roar import BeartypeCallHintViolation

from _lcm.execution.core_program import (
    CoreArguments,
    CoreBuildContext,
    CoreExecutionDisposition,
    CoreExecutionRequirements,
    CoreProgram,
    CoreProgramGraphAware,
    ProgramScope,
    core_program_graph,
    materialize_core_program,
    resolve_core_program,
    select_programs,
    solve_context,
)
from _lcm.execution.output_layout import VALUE
from _lcm.solution import backward_induction, period_replay
from _lcm.solution.backward_induction import _resolve_program_for_execution
from _lcm.typing import PytreeValue
from lcm.exceptions import ExecutionPlanningError
from lcm.solver_api import ArtifactKey
from lcm.solvers import (
    ValueArtifactAddress,
    ValueArtifactKind,
    ValueConsumerAddress,
    ValueInputChannel,
    ValueRead,
)


def _identity(*, value: PytreeValue) -> PytreeValue:
    return value


def _double(*, value: PytreeValue) -> PytreeValue:
    return value


def _context() -> CoreBuildContext:
    return CoreBuildContext(
        next_regime_to_V_arr=frozendict({}),
        next_regime_to_continuation=frozendict({}),
        flat_params=frozendict({}),
        period=0,
    )


def _read() -> ValueRead:
    """One next-period regime-value read of a `working` source at period 3."""
    return ValueRead(
        target=ValueArtifactAddress(
            kind=ValueArtifactKind.REGIME_VALUE, period=4, regime="retired"
        ),
        source=ValueConsumerAddress(
            source_period=3,
            source_regime="working",
            core_key="main",
            channel=ValueInputChannel.NEXT_REGIME_VALUE,
            path=("retired",),
        ),
    )


def test_a_core_declares_its_value_reads_under_the_public_name() -> None:
    """A solver names what it reads across a regime-period boundary as
    `value_reads`, and the record type is public."""
    requirements = CoreExecutionRequirements(value_reads=(_read(),))

    assert isinstance(requirements.value_reads[0], ValueRead)


def test_a_core_no_longer_carries_the_engine_private_declaration_name() -> None:
    """`value_reads` is the only name a core declares its reads under."""
    assert not hasattr(CoreExecutionRequirements(), "target_value_accesses")


class _NativeKernel:
    def __init__(
        self, *, graph: Mapping[str, CoreProgram], order: tuple[str, ...] = ()
    ) -> None:
        self.graph = graph
        self.order = order

    def core_programs(self) -> frozendict[str, CoreProgram]:
        return frozendict(self.graph)

    def core_program_order(self) -> tuple[str, ...]:
        return self.order


def _native_program(
    *, name: str = "main", reason: str = "test_dense_route"
) -> CoreProgram:
    return CoreProgram(
        name=name,
        function=_identity,
        argument_builder=lambda _context: frozendict({"value": jnp.asarray(1.0)}),
        requirements=CoreExecutionRequirements(),
        output_roles=VALUE,
        disposition=CoreExecutionDisposition.DENSE,
        disposition_reason=reason,
    )


def test_compiler_options_survive_materialization_and_resolution() -> None:
    """Compiler metadata survives planning without entering numerical kwargs."""
    options = (("scan_unroll", 1),)
    declaration = dataclasses.replace(_native_program(), compiler_options=options)
    materialized = materialize_core_program(program=declaration, context=_context())
    resolved = resolve_core_program(program=materialized, tile_widths=frozendict({}))
    assert (
        materialized.compiler_options,
        resolved.compiler_options,
        tuple(resolved.arguments),
        dict(resolved.static_kwargs),
    ) == (options, options, ("value",), {})


@pytest.mark.parametrize(
    "options",
    [
        (("", 1),),
        (("scan_unroll", 1), ("scan_unroll", 2)),
    ],
    ids=["empty-name", "duplicate-name"],
)
def test_compiler_options_refuse_ambiguous_metadata(
    options: tuple[tuple[str, int], ...],
) -> None:
    """Compile identity requires uniquely and non-emptily named options."""
    with pytest.raises((TypeError, ValueError), match="compiler_options"):
        dataclasses.replace(_native_program(), compiler_options=options)


def test_native_graph_is_snapshotted_and_materialized_through_one_builder() -> None:
    declaration = _native_program()
    source = {"main": declaration}
    kernel = _NativeKernel(graph=source)

    assert isinstance(kernel, CoreProgramGraphAware)
    graph = core_program_graph(kernel=kernel)
    source["other"] = _native_program(name="other")

    assert tuple(graph) == ("main",)
    with pytest.raises(TypeError):
        cast("dict[str, CoreProgram]", graph)["injected"] = declaration

    materialized = materialize_core_program(program=graph["main"], context=_context())
    resolved = resolve_core_program(program=materialized, tile_widths=frozendict({}))

    assert resolved.name == "main"
    assert resolved.function is declaration.function
    assert resolved.disposition is CoreExecutionDisposition.DENSE
    assert resolved.disposition_reason == "test_dense_route"
    assert resolved.output_roles is VALUE
    assert tuple(resolved.arguments) == ("value",)


def test_shared_resolver_preserves_the_entire_native_program_contract() -> None:
    declaration = _native_program()

    resolved_by_mode = {
        mode: _resolve_program_for_execution(
            program=materialize_core_program(
                program=declaration,
                context=_context(),
            ),
            tile_widths=frozendict(),
            source_value_template=jnp.asarray(0.0),
            source=("source", 0, "main"),
        )
        for mode in ("eager", "aot", "period-replay")
    }

    reference = resolved_by_mode["eager"]
    for resolved in resolved_by_mode.values():
        assert resolved.function is declaration.function
        assert resolved.requirements is declaration.requirements
        assert resolved.output_roles is declaration.output_roles
        assert resolved.disposition is declaration.disposition
        assert resolved.disposition_reason == declaration.disposition_reason
        assert resolved.specialization_key == reference.specialization_key
        assert tuple(resolved.arguments) == tuple(reference.arguments)
        assert jnp.array_equal(
            cast("jax.Array", resolved.arguments["value"]),
            cast("jax.Array", reference.arguments["value"]),
        )


def test_eager_aot_and_replay_entry_paths_cross_the_same_resolution_seam() -> None:
    """Eager and AOT resolve through the structural blueprint, replay directly.

    A warm solve may bind a stored blueprint instead of building one, so the
    seam is pinned where every blueprint comes from: the builder is the only
    place one is constructed, and it is the only place the solve route
    materializes a program or resolves its candidates.
    """
    compile_tree = _function_tree(backward_induction._compile_all_functions)
    prepare_tree = _function_tree(backward_induction._prepare_solve_programs)
    collect_tree = _function_tree(
        backward_induction._resolve_output_layouts_and_lowering_keys
    )
    build_tree = _function_tree(backward_induction._build_structural_blueprint)
    replay_tree = _function_tree(period_replay._compile_cores_for_one_period)

    compile_calls = _direct_call_lines(compile_tree)
    prepare_calls = _direct_call_lines(prepare_tree)
    collect_calls = _direct_call_lines(collect_tree)
    build_calls = _direct_call_lines(build_tree)
    replay_calls = _direct_call_lines(replay_tree)
    module_calls = _direct_call_lines(ast.parse(inspect.getsource(backward_induction)))

    assert len(compile_calls["_prepare_solve_programs"]) == 1
    assert len(prepare_calls["_select_period_programs"]) == 1
    assert len(prepare_calls["_resolve_output_layouts_and_lowering_keys"]) == 1
    assert len(collect_calls["_build_structural_blueprint"]) == 1
    assert len(collect_calls["_bind_structural_blueprint"]) == 1
    assert "materialize_core_program" not in collect_calls
    assert "resolve_core_program_candidates" not in collect_calls
    assert len(build_calls["materialize_core_program"]) == 1
    assert len(build_calls["resolve_core_program_candidates"]) == 1
    assert len(build_calls["_StructuralBlueprint"]) == 1
    assert len(module_calls["_StructuralBlueprint"]) == 1
    assert len(module_calls["_build_structural_blueprint"]) == 1
    assert len(module_calls["materialize_core_program"]) == 1
    resolver_calls = _direct_call_lines(_function_tree(resolve_core_program))
    assert len(resolver_calls["resolve_core_program_candidates"]) == 1
    assert len(replay_calls["core_program_graph"]) == 1
    assert len(replay_calls["materialize_core_program"]) == 1
    assert len(replay_calls["_resolve_program_for_execution"]) == 1

    eager_branch = next(
        node
        for node in ast.walk(compile_tree)
        if isinstance(node, ast.If) and _is_not_enable_jit(node.test)
    )
    assert compile_calls["_prepare_solve_programs"][0] < eager_branch.lineno
    assert (
        prepare_calls["_select_period_programs"][0]
        < prepare_calls["_resolve_output_layouts_and_lowering_keys"][0]
    )


def _function_tree[Result](function: Callable[..., Result]) -> ast.FunctionDef:
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    function_node = tree.body[0]
    assert isinstance(function_node, ast.FunctionDef)
    return function_node


def _direct_call_lines(tree: ast.AST) -> dict[str, list[int]]:
    """Lines calling each plain name; `functools.partial(name, ...)` counts as one."""
    calls: dict[str, list[int]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            calls.setdefault(node.func.id, []).append(node.lineno)
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "partial"
            and node.args
            and isinstance(node.args[0], ast.Name)
        ):
            calls.setdefault(node.args[0].id, []).append(node.lineno)
    return calls


def _is_not_enable_jit(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.Not)
        and isinstance(node.operand, ast.Name)
        and node.operand.id == "enable_jit"
    )


def test_dense_reason_is_part_of_resolved_specialization_identity() -> None:
    context = _context()
    first = _resolve_program_for_execution(
        program=materialize_core_program(
            program=_native_program(reason="first_dense_reason"), context=context
        ),
        tile_widths=frozendict(),
        source_value_template=jnp.asarray(0.0),
        source=("source", 0, "main"),
    )
    second = _resolve_program_for_execution(
        program=materialize_core_program(
            program=_native_program(reason="second_dense_reason"), context=context
        ),
        tile_widths=frozendict(),
        source_value_template=jnp.asarray(0.0),
        source=("source", 0, "main"),
    )

    assert first.specialization_key != second.specialization_key


def test_native_graph_key_and_declared_name_must_match() -> None:
    kernel = _NativeKernel(graph={"wrong": _native_program(name="main")})

    with pytest.raises(ValueError, match="key must equal"):
        core_program_graph(kernel=kernel)


@pytest.mark.parametrize(
    "method_name",
    [
        "cores",
        "core",
        "unwrapped_core",
        "streamed_core",
        "build_lower_args",
        "build_core_program",
        "value_reads",
        "output_roles",
        "core_for_output_layout",
    ],
)
def test_native_graph_rejects_every_parallel_declaration_seam(
    method_name: str,
) -> None:
    kernel = _NativeKernel(graph={"main": _native_program()})
    setattr(kernel, method_name, lambda **_kwargs: None)

    with pytest.raises(TypeError, match="duplicate execution authorities"):
        core_program_graph(kernel=kernel)


@pytest.mark.parametrize(
    ("disposition", "reason", "message"),
    [
        pytest.param(
            CoreExecutionDisposition.DENSE,
            None,
            "must declare a non-empty",
            id="dense-without-reason",
        ),
        pytest.param(
            CoreExecutionDisposition.PLANNED,
            "unexpected",
            "cannot declare a reason",
            id="planned-with-reason",
        ),
        pytest.param(
            CoreExecutionDisposition.HOST_DRIVEN,
            None,
            "must declare a non-empty",
            id="host-driven-without-reason",
        ),
    ],
)
def test_native_graph_rejects_incoherent_disposition_reason(
    *,
    disposition: CoreExecutionDisposition,
    reason: str | None,
    message: str,
) -> None:
    program = CoreProgram(
        name="main",
        function=_identity,
        argument_builder=lambda _context: frozendict({"value": jnp.asarray(1.0)}),
        requirements=CoreExecutionRequirements(),
        output_roles=VALUE,
        disposition=disposition,
        disposition_reason=reason,
    )

    with pytest.raises(ValueError, match=message):
        core_program_graph(kernel=_NativeKernel(graph={"main": program}))


def test_every_disposition_is_planned_dense_or_host_driven() -> None:
    """The engine plans a program, runs it deliberately dense, or lets a host
    driver dispatch it a data-dependent number of times; nothing else."""
    assert {member.value for member in CoreExecutionDisposition} == {
        "planned",
        "dense",
        "host_driven",
    }


def test_materialization_rejects_unknown_donation_candidate() -> None:
    declaration = CoreProgram(
        name="main",
        function=_identity,
        argument_builder=lambda _context: frozendict({"value": jnp.asarray(1.0)}),
        requirements=CoreExecutionRequirements(),
        output_roles=VALUE,
        disposition=CoreExecutionDisposition.DENSE,
        donation_candidates=("missing",),
        disposition_reason="test_dense_route",
    )

    with pytest.raises(ValueError, match="absent"):
        materialize_core_program(program=declaration, context=_context())


def _scoped_program(
    *, name: str, scope: ProgramScope, replaces_program: str | None = None
) -> CoreProgram:
    retained_artifact_keys = (
        (ArtifactKey(type_id=f"tests.core_program.{name}"),)
        if scope in {ProgramScope.REPLAY, ProgramScope.ARTIFACT}
        else ()
    )
    retained_artifact_payload_types = frozendict.fromkeys(
        retained_artifact_keys, jax.Array
    )
    return CoreProgram(
        name=name,
        function=_identity,
        argument_builder=lambda _context: frozendict({"value": jnp.asarray(1.0)}),
        requirements=CoreExecutionRequirements(),
        output_roles=VALUE,
        disposition=CoreExecutionDisposition.DENSE,
        disposition_reason="test_dense_route",
        scope=scope,
        retained_artifact_keys=retained_artifact_keys,
        retained_artifact_payload_types=retained_artifact_payload_types,
        replaces_program=(
            "values"
            if scope is ProgramScope.REPLAY and replaces_program is None
            else replaces_program
        ),
    )


def test_native_program_scope_defaults_to_any() -> None:
    assert _native_program().scope is ProgramScope.ANY


def test_retained_artifact_payload_types_must_be_a_frozendict() -> None:
    key = ArtifactKey(type_id="tests.core_program.typed")
    with pytest.raises(TypeError, match="frozendict"):
        dataclasses.replace(
            _scoped_program(name="typed", scope=ProgramScope.ARTIFACT),
            retained_artifact_keys=(key,),
            retained_artifact_payload_types={key: dict},
        )


def test_retained_artifact_payload_types_must_name_retained_keys() -> None:
    declaration = dataclasses.replace(
        _native_program(),
        retained_artifact_payload_types=frozendict(
            {ArtifactKey(type_id="tests.core_program.typed"): dict}
        ),
    )

    with pytest.raises(ValueError, match="does not retain"):
        core_program_graph(kernel=_NativeKernel(graph={"main": declaration}))


def test_retained_artifact_requires_a_payload_type_declaration() -> None:
    declaration = dataclasses.replace(
        _scoped_program(name="typed", scope=ProgramScope.ARTIFACT),
        retained_artifact_payload_types=frozendict({}),
    )

    with pytest.raises(ValueError, match="without declaring their payload types"):
        core_program_graph(kernel=_NativeKernel(graph={"typed": declaration}))


def test_missing_payload_type_diagnostic_is_deterministically_sorted() -> None:
    left = ArtifactKey(type_id="tests.core_program.a")
    right = ArtifactKey(type_id="tests.core_program.z")
    declaration = dataclasses.replace(
        _scoped_program(name="typed", scope=ProgramScope.ARTIFACT),
        retained_artifact_keys=(right, left),
        retained_artifact_payload_types=frozendict({}),
    )

    with pytest.raises(
        ValueError,
        match=r"tests\.core_program\.a.*tests\.core_program\.z",
    ):
        core_program_graph(kernel=_NativeKernel(graph={"typed": declaration}))


def test_unretained_payload_type_diagnostic_is_deterministically_sorted() -> None:
    left = ArtifactKey(type_id="tests.core_program.a")
    right = ArtifactKey(type_id="tests.core_program.z")
    declaration = dataclasses.replace(
        _native_program(),
        retained_artifact_payload_types=frozendict({right: tuple, left: dict}),
    )

    with pytest.raises(
        ValueError,
        match=r"tests\.core_program\.a.*tests\.core_program\.z",
    ):
        core_program_graph(kernel=_NativeKernel(graph={"main": declaration}))


def test_core_program_graph_rejects_conflicting_producer_payload_types() -> None:
    key = ArtifactKey(type_id="tests.core_program.typed")
    kernel = _NativeKernel(
        graph={
            name: dataclasses.replace(
                _scoped_program(name=name, scope=ProgramScope.ARTIFACT),
                retained_artifact_keys=(key,),
                retained_artifact_payload_types=frozendict({key: payload_type}),
            )
            for name, payload_type in (("right", tuple), ("left", dict))
        },
        order=("left", "right"),
    )

    with pytest.raises(ValueError, match="disagree on the payload type"):
        core_program_graph(kernel=kernel)


def test_program_scope_is_part_of_resolved_specialization_identity() -> None:
    context = _context()
    resolved = {
        scope: _resolve_program_for_execution(
            program=materialize_core_program(
                program=_scoped_program(name="main", scope=scope), context=context
            ),
            tile_widths=frozendict(),
            source_value_template=jnp.asarray(0.0),
            source=("source", 0, "main"),
        )
        for scope in ProgramScope
    }

    assert all(program.scope is scope for scope, program in resolved.items())
    keys = [program.specialization_key for program in resolved.values()]
    assert len(set(keys)) == len(keys)


@pytest.mark.parametrize(
    ("retain_replay", "expected"),
    [
        pytest.param(False, ("main", "values"), id="values-only"),
        pytest.param(True, ("main", "replay"), id="replay"),
    ],
)
def test_select_programs_keeps_any_plus_exactly_the_dispatched_scope(
    *, retain_replay: bool, expected: tuple[str, ...]
) -> None:
    graph = core_program_graph(
        kernel=_NativeKernel(
            graph={
                "replay": _scoped_program(name="replay", scope=ProgramScope.REPLAY),
                "values": _scoped_program(
                    name="values", scope=ProgramScope.VALUES_ONLY
                ),
                "main": _scoped_program(name="main", scope=ProgramScope.ANY),
            },
            order=("main", "values", "replay"),
        )
    )

    selected = select_programs(graph=graph, retain_replay=retain_replay)

    assert tuple(selected) == expected
    assert all(selected[name] is graph[name] for name in expected)


def test_select_programs_uses_exact_artifact_keys_for_persistence_retention() -> None:
    graph = core_program_graph(
        kernel=_NativeKernel(
            graph={
                "aux": _scoped_program(name="aux", scope=ProgramScope.ARTIFACT),
                "dynamic-bank": _scoped_program(
                    name="dynamic-bank",
                    scope=ProgramScope.REPLAY,
                    replaces_program="values-b",
                ),
                "values-b": _scoped_program(
                    name="values-b", scope=ProgramScope.VALUES_ONLY
                ),
                "policy": _scoped_program(
                    name="policy",
                    scope=ProgramScope.REPLAY,
                    replaces_program="values-a",
                ),
                "values-a": _scoped_program(
                    name="values-a", scope=ProgramScope.VALUES_ONLY
                ),
            },
            order=("values-a", "policy", "values-b", "dynamic-bank", "aux"),
        )
    )

    selected = select_programs(
        graph=graph,
        retain_replay=False,
        selected_artifact_keys=frozenset(
            {
                ArtifactKey(type_id="tests.core_program.policy"),
                ArtifactKey(type_id="tests.core_program.aux"),
            }
        ),
    )

    assert tuple(selected) == ("policy", "values-b", "aux")


def test_additive_artifact_program_keeps_values_variant() -> None:
    graph = core_program_graph(
        kernel=_NativeKernel(
            graph={
                "aux": _scoped_program(name="aux", scope=ProgramScope.ARTIFACT),
                "values": _scoped_program(
                    name="values", scope=ProgramScope.VALUES_ONLY
                ),
            },
            order=("values", "aux"),
        )
    )

    selected = select_programs(
        graph=graph,
        retain_replay=False,
        selected_artifact_keys=frozenset(
            {ArtifactKey(type_id="tests.core_program.aux")}
        ),
    )

    assert tuple(selected) == ("values", "aux")


def test_select_programs_fails_closed_when_nothing_is_dispatched() -> None:
    graph = core_program_graph(
        kernel=_NativeKernel(
            graph={"aux": _scoped_program(name="aux", scope=ProgramScope.ARTIFACT)}
        )
    )

    with pytest.raises(ValueError, match="No core program"):
        select_programs(graph=graph, retain_replay=False)


def test_native_graph_rejects_replay_without_a_values_alternative() -> None:
    replay = _scoped_program(
        name="replay",
        scope=ProgramScope.REPLAY,
        replaces_program="missing",
    )

    with pytest.raises(ValueError, match="VALUES_ONLY"):
        core_program_graph(kernel=_NativeKernel(graph={"replay": replay}))


def test_native_graph_rejects_two_replays_replacing_one_values_program() -> None:
    graph = {
        "replay-b": _scoped_program(name="replay-b", scope=ProgramScope.REPLAY),
        "replay-a": _scoped_program(name="replay-a", scope=ProgramScope.REPLAY),
        "values": _scoped_program(name="values", scope=ProgramScope.VALUES_ONLY),
    }

    with pytest.raises(ValueError, match="share replacement"):
        core_program_graph(
            kernel=_NativeKernel(graph=graph, order=("values", "replay-a", "replay-b"))
        )


@pytest.mark.parametrize("names", [("replay-a", "replay-b"), ("replay-b", "replay-a")])
def test_native_graph_names_every_replay_without_a_values_alternative(
    names: tuple[str, str],
) -> None:
    """Two failing replays give one error naming both, whatever the graph's order."""
    graph = {
        name: _scoped_program(
            name=name, scope=ProgramScope.REPLAY, replaces_program=f"missing-{name}"
        )
        for name in names
    }

    with pytest.raises(ValueError, match="VALUES_ONLY") as error:
        core_program_graph(kernel=_NativeKernel(graph=graph, order=names))

    message = str(error.value)
    assert message.index("'replay-a'") < message.index("'replay-b'")
    assert message.count("VALUES_ONLY") == 2


# Each mapping below is wrong in every entry, so beartype's one sampled entry is
# always a wrong one and the refusal does not depend on which entry it samples.


def _arguments_keyed_by_position(_context: CoreBuildContext) -> CoreArguments:
    return cast("CoreArguments", frozendict({0: jnp.asarray(1.0)}))


def _arguments_holding_text(_context: CoreBuildContext) -> CoreArguments:
    return cast("CoreArguments", frozendict({"value": "not an argument tree"}))


@pytest.mark.parametrize(
    "builder",
    [_arguments_keyed_by_position, _arguments_holding_text],
    ids=["wrong-key-type", "wrong-value-type"],
)
def test_materialization_checks_the_entries_a_builder_returns(
    builder: Callable[[CoreBuildContext], CoreArguments],
) -> None:
    """A builder's arguments are checked entry-wise, not only as a container."""
    program = dataclasses.replace(_native_program(), argument_builder=builder)

    with pytest.raises(BeartypeCallHintViolation):
        materialize_core_program(program=program, context=_context())


@pytest.mark.parametrize(
    ("graph", "error", "match"),
    [
        (frozendict({0: _native_program()}), TypeError, "non-empty string"),
        (frozendict({"main": "not a program"}), TypeError, "is not a CoreProgram"),
    ],
    ids=["wrong-key-type", "wrong-value-type"],
)
def test_native_graph_refuses_wrongly_typed_entries(
    *, graph: frozendict[str, CoreProgram], error: type[Exception], match: str
) -> None:
    """The engine's own graph check refuses each entry before anything reads it."""
    with pytest.raises(error, match=match):
        core_program_graph(kernel=_NativeKernel(graph=graph))


@pytest.mark.parametrize(
    ("payload_types", "match"),
    [
        (frozendict({"tests.core_program.main": jax.Array}), "exact ArtifactKey"),
        (
            frozendict({ArtifactKey(type_id="tests.core_program.main"): "Array"}),
            "must be types",
        ),
    ],
    ids=["wrong-key-type", "wrong-value-type"],
)
def test_retained_payload_types_refuse_wrongly_typed_entries(
    *, payload_types: frozendict[ArtifactKey, type[jax.Array]], match: str
) -> None:
    """The engine's own declaration check refuses each payload-type entry."""
    program = dataclasses.replace(
        _scoped_program(name="main", scope=ProgramScope.ARTIFACT),
        retained_artifact_payload_types=payload_types,
    )

    with pytest.raises(TypeError, match=match):
        core_program_graph(kernel=_NativeKernel(graph={"main": program}))


def test_solve_context_refuses_a_context_that_is_not_a_solve() -> None:
    """A solve builder never receives a forward simulation's context."""
    context = CoreBuildContext(
        next_regime_to_V_arr=frozendict({}),
        next_regime_to_continuation=frozendict({}),
        flat_params=frozendict({}),
        period=3,
    )
    with pytest.raises(ExecutionPlanningError, match=r"CoreBuildContext \(period 3\)"):
        solve_context(context)
