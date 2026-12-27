"""Semantic controls for regime-transition producer admission.

The simulation memory is a value: a check that charges it takes the memory as it
stands and returns the next one. A charge therefore exists only where the returned
memory is bound and passed on, so the controls pin the binding beside the call. A
check that raises returns no memory, and the caller still holds the memory from
before the outputs were charged: the failure path releases by construction.
"""

# Exact production and mutation snippets intentionally preserve long source lines.
# ruff: noqa: E501

import ast
from pathlib import Path

import pytest

type PythonSource = str


_ROOT = Path(__file__).parents[1]
_TRANSITION_CHECKS = "src/_lcm/transition_checks.py"


def _definition(*, tree: ast.Module, name: str) -> ast.FunctionDef | ast.ClassDef:
    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name
    ]
    assert len(matches) == 1, name
    return matches[0]


def _calls(*, node: ast.AST, name: str) -> list[ast.Call]:
    return [
        child
        for child in ast.walk(node)
        if isinstance(child, ast.Call)
        and (
            (isinstance(child.func, ast.Name) and child.func.id == name)
            or (isinstance(child.func, ast.Attribute) and child.func.attr == name)
        )
    ]


def _keyword(*, call: ast.Call, name: str) -> str | None:
    values = [ast.unparse(item.value) for item in call.keywords if item.arg == name]
    assert len(values) <= 1
    return values[0] if values else None


def _mutate_definition(*, source: PythonSource, name: str, old: str, new: str) -> str:
    """Replace one exact expression inside one named function or class."""
    tree = ast.parse(source)
    node = _definition(tree=tree, name=name)
    lines = source.splitlines(keepends=True)
    start = node.lineno - 1
    end = node.end_lineno
    definition_source = "".join(lines[start:end])
    assert definition_source.count(old) == 1
    lines[start:end] = [definition_source.replace(old, new)]
    return "".join(lines)


def _receiver(*, node: ast.AST, call: ast.Call) -> str | None:
    """Name what takes the value of `call`: a target, `return`, or nothing."""
    for statement in ast.walk(node):
        if isinstance(statement, ast.Assign) and statement.value is call:
            (target,) = statement.targets
            return ast.unparse(target)
        if isinstance(statement, ast.Return) and (
            statement.value is call
            or (
                isinstance(statement.value, ast.Tuple)
                and statement.value.elts[-1] is call
            )
        ):
            return "return"
    return None


def _carries_memory(*, node: ast.AST, call: ast.Call) -> bool:
    """Whether the memory `call` returns is bound to `memory` or returned."""
    receiver = _receiver(node=node, call=call)
    return receiver is not None and (
        receiver in ("memory", "return") or receiver.endswith(", memory)")
    )


def _summary_holds_memory(*, tree: ast.Module) -> bool:
    """Whether the summary declares a memory or any code reads one off an object."""
    (summary,) = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "_ValidationSummary"
    ]
    declared = any(
        isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "memory"
        for node in summary.body
    )
    read = any(
        isinstance(node, ast.Attribute) and node.attr == "memory"
        for node in ast.walk(tree)
    )
    return declared or read


def _summary_charges(*, tree: ast.Module, check: ast.AST) -> bool:
    """Whether the summary's reductions in `check` charge the threaded memory."""
    (summary,) = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "_ValidationSummary"
    ]
    (append,) = [
        node
        for node in summary.body
        if isinstance(node, ast.FunctionDef) and node.name == "append"
    ]
    admitted = _calls(node=append, name="run_simulation_operation")
    reductions = [
        call
        for call in _calls(node=check, name="append")
        if ast.unparse(call.func) == "summary.append"
    ]
    return (
        len(admitted) == 1
        and _keyword(call=admitted[0], name="memory") == "memory"
        and _receiver(node=append, call=admitted[0]) == "(flag, memory)"
        and bool(reductions)
        and all(
            _keyword(call=call, name="memory") == "memory"
            and _carries_memory(node=check, call=call)
            for call in reductions
        )
    )


def _regime_transition_admission_errors(  # noqa: C901, PLR0912, PLR0915
    *, source: PythonSource
) -> list[str]:
    tree = ast.parse(source)
    errors: list[str] = []

    sequence = _definition(tree=tree, name="_validate_transition_sequence")
    calls = _calls(node=sequence, name="validate_regime_transition_probs_all_periods")
    if (
        len(calls) != 1
        or _keyword(call=calls[0], name="memory") != "memory"
        or not _carries_memory(node=sequence, call=calls[0])
    ):
        errors.append("transition sequence must forward memory to regime validation")
    if _summary_holds_memory(tree=tree):
        errors.append(
            "the threaded memory must be the only one for regime laws: "
            "the summary holds none"
        )

    all_periods = _definition(
        tree=tree, name="validate_regime_transition_probs_all_periods"
    )
    calls = _calls(node=all_periods, name="_validate_regime_transition_single")
    if (
        len(calls) != 1
        or _keyword(call=calls[0], name="memory") != "memory"
        or not _carries_memory(node=all_periods, call=calls[0])
    ):
        errors.append("period sweep must forward memory to each regime law")

    single = _definition(tree=tree, name="_validate_regime_transition_single")
    single_source = ast.unparse(single)
    required_single = {
        "completed regime law must enter its owner": (
            "_check_and_release_regime_probability("
        ),
    }
    for message, expression in required_single.items():
        if expression not in single_source:
            errors.append(message)
    law_calls = _calls(node=single, name="_evaluate_regime_probability_law")
    if len(law_calls) != 1 or _keyword(call=law_calls[0], name="memory") != "memory":
        errors.append("regime law must receive current memory")
    owner_calls = _calls(node=single, name="_check_and_release_regime_probability")
    if (
        len(owner_calls) != 1
        or _keyword(call=owner_calls[0], name="memory") != "memory"
        or not _carries_memory(node=single, call=owner_calls[0])
    ):
        errors.append("completed regime law must receive current memory owner")

    evaluator = _definition(tree=tree, name="_evaluate_regime_probability_law")
    evaluator_source = ast.unparse(evaluator)
    for message, expression in {
        "regime evaluator must bind the complete producer": (
            "function = partial(_regime_probability_law, "
            "grid_names=tuple((name for name in inspect.signature(func).parameters if name in grid_args)), func=func)"
        ),
        "budgeted regime evaluator must use admitted producer": (
            "_evaluate_admitted_transition_producer(function=function, "
            "arguments=arguments, memory=memory)"
        ),
        "regime evaluator must preserve every output mapping": (
            "return (frozendict(probabilities), frozendict(point))"
        ),
    }.items():
        if expression not in evaluator_source:
            errors.append(message)

    law = _definition(tree=tree, name="_regime_probability_law")
    law_source = ast.unparse(law)
    if (
        "jnp.meshgrid(" not in law_source
        or "indexing='ij'" not in law_source
        or "jax.vmap(" not in law_source
        or "dict(zip(grid_names, flat_arrays, strict=True))" not in law_source
    ):
        errors.append(
            "Cartesian regime production and diagnostic order must remain fused"
        )

    producer = _definition(tree=tree, name="_evaluate_admitted_transition_producer")
    producer_source = ast.unparse(producer)
    required_producer = {
        "transition producer operands must be placed": "place_simulation_arguments(",
        "transition producer buffers must be measured": (
            "measure_buffer_footprint(tree=placed)"
        ),
        "transition producer residency must be unioned": "union_buffer_footprints(",
        "transition producer external residency must be measured": (
            "resident_bytes_by_device("
        ),
        "transition output must use first selected agent device": (
            "output_sharding = simulation_value_sharding("
            "stored_sharding=jax.sharding.make_single_device_sharding("
            "memory.agent_devices[0]), devices=(memory.agent_devices[0],))"
        ),
        "transition compiler reservation must govern admission": (
            "memory.producers.admit_producer("
        ),
        "largest transition residency must be charged": (
            "resident_bytes=max(external.values())"
        ),
        "only admitted transition producer may dispatch": (
            "jax.block_until_ready(executable(**placed))"
        ),
    }
    for message, expression in required_producer.items():
        if expression not in producer_source:
            errors.append(message)

    owner = _definition(tree=tree, name="_check_and_release_regime_probability")
    ownership = _calls(node=owner, name="_set_transition_outputs")
    observed_outputs = {
        (
            _keyword(call=call, name="memory"),
            _keyword(call=call, name="outputs"),
            _receiver(node=owner, call=call),
        )
        for call in ownership
    }
    if (
        "memory",
        "(regime_transition_probs, state_action_values)",
        "memory",
    ) not in observed_outputs:
        errors.append("regime outputs must become temporary owners")
    if ("memory", "()", "return") not in observed_outputs:
        errors.append("temporary regime outputs must be released")
    validation_calls = _calls(node=owner, name="_validate_regime_transition_probs")
    if (
        len(validation_calls) != 1
        or _keyword(call=validation_calls[0], name="memory") != "memory"
        or not _carries_memory(node=owner, call=validation_calls[0])
    ):
        errors.append("regime validation must receive current memory")

    setter = _definition(tree=tree, name="_set_transition_outputs")
    setter_source = ast.unparse(setter)
    normalizer = _definition(tree=tree, name="_transition_owner_tree")
    normalizer_source = ast.unparse(normalizer)
    if (
        "return memory.with_derived(tree=_transition_owner_tree(outputs))"
        not in setter_source
        or "if isinstance(tree, Mapping):" not in normalizer_source
        or "return frozendict({key: _transition_owner_tree(value) for key, value in "
        "tree.items()})"
        not in normalizer_source
    ):
        errors.append("regime mapping owners must expose every array leaf")

    feasible_calls = _calls(node=single, name="_validate_regime_law_on_feasible_rows")
    if (
        len(feasible_calls) != 1
        or _keyword(call=feasible_calls[0], name="memory") != "memory"
        or not _carries_memory(node=single, call=feasible_calls[0])
    ):
        errors.append("feasible-row regime check must receive current memory")

    feasible_owner = _definition(
        tree=tree, name="_validate_regime_law_on_feasible_rows"
    )
    feasible_evaluations = _calls(
        node=feasible_owner, name="_evaluate_on_feasible_rows"
    )
    shared_evaluations = _calls(
        node=_definition(tree=tree, name="_evaluate_on_feasible_rows"),
        name="_evaluate_feasible_rows",
    )
    if (
        len(feasible_evaluations) != 1
        or _keyword(call=feasible_evaluations[0], name="memory") != "memory"
        or len(shared_evaluations) != 1
        or _keyword(call=shared_evaluations[0], name="memory") != "memory"
    ):
        errors.append("feasible-row regime law must receive current memory")
    if (
        len(shared_evaluations) != 1
        or _keyword(call=shared_evaluations[0], name="grid_names") != "grid_names"
        or "grid_names = _grid_names_read(functions=(law, feasibility), grids=grids)"
        not in ast.unparse(_definition(tree=tree, name="_evaluate_on_feasible_rows"))
    ):
        errors.append("feasibility axes must follow law and constraint signatures")
    feasible_outputs = {
        (
            _keyword(call=call, name="memory"),
            _keyword(call=call, name="outputs"),
            _receiver(node=feasible_owner, call=call),
        )
        for call in _calls(node=feasible_owner, name="_set_transition_outputs")
    }
    if (
        "memory",
        "(regime_transition_probs, feasible, point)",
        "memory",
    ) not in feasible_outputs:
        errors.append("feasible-row outputs must become temporary owners")
    if ("memory", "()", "return") not in feasible_outputs:
        errors.append("temporary feasible-row outputs must be released")
    feasible_validations = _calls(
        node=feasible_owner, name="_validate_regime_transition_probs"
    )
    if (
        len(feasible_validations) != 1
        or _keyword(call=feasible_validations[0], name="memory") != "memory"
        or _keyword(call=feasible_validations[0], name="rows") != "feasible"
        or not _carries_memory(node=feasible_owner, call=feasible_validations[0])
    ):
        errors.append("feasible-row diagnostics must count only feasible rows")

    feasible_evaluator = _definition(tree=tree, name="_evaluate_feasible_rows")
    feasible_evaluator_source = ast.unparse(feasible_evaluator)
    for message, expression in {
        "feasible-row evaluator must bind the complete producer": (
            "function = partial(_feasible_rows_law, grid_names=grid_names, "
            "law=law, feasibility=feasibility)"
        ),
        "budgeted feasible-row evaluator must use admitted producer": (
            "_evaluate_admitted_transition_producer(function=function, "
            "arguments=arguments, memory=memory)"
        ),
    }.items():
        if expression not in feasible_evaluator_source:
            errors.append(message)

    feasible_law = ast.unparse(_definition(tree=tree, name="_feasible_rows_law"))
    if (
        "jnp.meshgrid(" not in feasible_law
        or "indexing='ij'" not in feasible_law
        or "jax.vmap(" not in feasible_law
        or "dict(zip(grid_names, flat_arrays, strict=True))" not in feasible_law
    ):
        errors.append(
            "Cartesian feasible-row production and diagnostic order must remain fused"
        )

    validator = _definition(tree=tree, name="_validate_regime_transition_probs")
    if not _summary_charges(tree=tree, check=validator):
        errors.append("summary reductions must charge the threaded memory")
    admitted = _calls(node=validator, name="run_simulation_operation")
    if (
        len(admitted) != 1
        or _keyword(call=admitted[0], name="memory") != "memory"
        or _keyword(call=admitted[0], name="function") != "regime_probability_flags"
        or _receiver(node=validator, call=admitted[0]) != "(flags, memory)"
    ):
        errors.append("serial regime diagnostics must use admitted flags")
    return errors


def test_regime_transition_admission_contract_is_complete() -> None:
    """The checked-in regime-law route obeys its reviewed admission contract."""
    errors = _regime_transition_admission_errors(
        source=(_ROOT / _TRANSITION_CHECKS).read_text()
    )
    assert not errors, errors


@pytest.mark.parametrize(
    ("definition", "old", "new", "expected"),
    [
        (
            "_evaluate_on_feasible_rows",
            "functions=(law, feasibility)",
            "functions=(feasibility, law)",
            "feasibility axes must follow law and constraint signatures",
        ),
        (
            "_evaluate_regime_probability_law",
            "name for name in inspect.signature(func).parameters if name in grid_args",
            "name for name in grid_args",
            "regime evaluator must bind the complete producer",
        ),
        (
            "_validate_transition_sequence",
            "        process_grid_resolver=process_grid_resolver,\n        memory=memory,\n    )\n    memory = validate_state_transitions_all_periods(",
            "        process_grid_resolver=process_grid_resolver,\n        memory=None,\n    )\n    memory = validate_state_transitions_all_periods(",
            "transition sequence must forward memory to regime validation",
        ),
        (
            "_validate_transition_sequence",
            "    memory = validate_regime_transition_probs_all_periods(",
            "    validate_regime_transition_probs_all_periods(",
            "transition sequence must forward memory to regime validation",
        ),
        (
            "validate_regime_transition_probs_all_periods",
            "                        process_grid_resolver=process_grid_resolver,\n                        memory=memory,",
            "                        process_grid_resolver=process_grid_resolver,\n                        memory=None,",
            "period sweep must forward memory to each regime law",
        ),
        (
            "validate_regime_transition_probs_all_periods",
            "                    memory = _validate_regime_transition_single(",
            "                    _validate_regime_transition_single(",
            "period sweep must forward memory to each regime law",
        ),
        (
            "_ValidationSummary",
            "    _flags: tuple[jax.Array, ...] = ()\n",
            "    memory: SimulationMemory | None = None\n    _flags: tuple[jax.Array, ...] = ()\n",
            "the threaded memory must be the only one for regime laws: the summary holds none",
        ),
        (
            "_validate_regime_transition_single",
            "        memory=memory,\n    )\n    try:\n        return _check_and_release_regime_probability(",
            "        memory=None,\n    )\n    try:\n        return _check_and_release_regime_probability(",
            "regime law must receive current memory",
        ),
        (
            "_validate_regime_transition_single",
            "            summary=summary,\n            memory=memory,\n        )\n    except InvalidRegimeTransitionProbabilitiesError:",
            "            summary=summary,\n            memory=None,\n        )\n    except InvalidRegimeTransitionProbabilitiesError:",
            "completed regime law must receive current memory owner",
        ),
        (
            "_validate_regime_transition_single",
            "        return _check_and_release_regime_probability(",
            "        _check_and_release_regime_probability(",
            "completed regime law must receive current memory owner",
        ),
        (
            "_check_and_release_regime_probability",
            "        memory=memory, outputs=(regime_transition_probs, state_action_values)",
            "        memory=memory, outputs=()",
            "regime outputs must become temporary owners",
        ),
        (
            "_check_and_release_regime_probability",
            "    memory = _set_transition_outputs(\n        memory=memory, outputs=(regime_transition_probs, state_action_values)",
            "    _set_transition_outputs(\n        memory=memory, outputs=(regime_transition_probs, state_action_values)",
            "regime outputs must become temporary owners",
        ),
        (
            "_check_and_release_regime_probability",
            "    return _set_transition_outputs(memory=memory, outputs=())",
            "    return _set_transition_outputs(memory=memory, outputs=regime_transition_probs)",
            "temporary regime outputs must be released",
        ),
        (
            "_check_and_release_regime_probability",
            "    return _set_transition_outputs(memory=memory, outputs=())",
            "    return memory",
            "temporary regime outputs must be released",
        ),
        (
            "_transition_owner_tree",
            "    if isinstance(tree, Mapping):",
            "    if False:",
            "regime mapping owners must expose every array leaf",
        ),
        (
            "_evaluate_admitted_transition_producer",
            "        resident_bytes=max(external.values()),\n    )\n    return jax.block_until_ready(executable(**placed))",
            "        resident_bytes=0,\n    )\n    return jax.block_until_ready(executable(**placed))",
            "largest transition residency must be charged",
        ),
        (
            "_evaluate_admitted_transition_producer",
            "        devices=(memory.agent_devices[0],),\n    )\n    executable = memory.producers.admit_producer(\n        function=function,",
            "        devices=(jax.devices()[0],),\n    )\n    executable = memory.producers.admit_producer(\n        function=function,",
            "transition output must use first selected agent device",
        ),
        (
            "_evaluate_admitted_transition_producer",
            "return jax.block_until_ready(executable(**placed))",
            "return executable(**placed)",
            "only admitted transition producer may dispatch",
        ),
        (
            "_validate_regime_transition_probs",
            "            memory=memory,\n            function=regime_probability_flags,",
            "            memory=None,\n            function=regime_probability_flags,",
            "serial regime diagnostics must use admitted flags",
        ),
        (
            "_validate_regime_transition_probs",
            "            arguments=frozendict(flag_arguments),\n            memory=memory,\n            static_arguments=static_arguments,\n        )\n    if memory is None:",
            "            arguments=frozendict(flag_arguments),\n            memory=None,\n            static_arguments=static_arguments,\n        )\n    if memory is None:",
            "summary reductions must charge the threaded memory",
        ),
        (
            "_validate_regime_transition_probs",
            "        flags, memory = run_simulation_operation(",
            "        flags, _ = run_simulation_operation(",
            "serial regime diagnostics must use admitted flags",
        ),
        (
            "_validate_regime_transition_single",
            "            ages=ages,\n            memory=memory,\n        )",
            "            ages=ages,\n            memory=None,\n        )",
            "feasible-row regime check must receive current memory",
        ),
        (
            "_validate_regime_law_on_feasible_rows",
            (
                "        scalar_kwargs=frozendict({**regime_params, **scalar_kwargs}),\n"
                "        memory=memory,"
            ),
            (
                "        scalar_kwargs=frozendict({**regime_params, **scalar_kwargs}),\n"
                "        memory=None,"
            ),
            "feasible-row regime law must receive current memory",
        ),
        (
            "_validate_regime_law_on_feasible_rows",
            "        memory=memory, outputs=(regime_transition_probs, feasible, point)",
            "        memory=memory, outputs=()",
            "feasible-row outputs must become temporary owners",
        ),
        (
            "_validate_regime_law_on_feasible_rows",
            "    memory = _set_transition_outputs(\n        memory=memory, outputs=(regime_transition_probs, feasible, point)",
            "    _set_transition_outputs(\n        memory=memory, outputs=(regime_transition_probs, feasible, point)",
            "feasible-row outputs must become temporary owners",
        ),
        (
            "_validate_regime_law_on_feasible_rows",
            "    return _set_transition_outputs(memory=memory, outputs=())",
            "    return _set_transition_outputs(memory=memory, outputs=feasible)",
            "temporary feasible-row outputs must be released",
        ),
        (
            "_validate_regime_law_on_feasible_rows",
            "        rows=feasible,",
            "        rows=None,",
            "feasible-row diagnostics must count only feasible rows",
        ),
        (
            "_evaluate_feasible_rows",
            "            function=function, arguments=arguments, memory=memory",
            "            function=function, arguments=arguments, memory=None",
            "budgeted feasible-row evaluator must use admitted producer",
        ),
        (
            "_feasible_rows_law",
            'mesh = jnp.meshgrid(*(grid_args[name] for name in grid_names), indexing="ij")',
            'mesh = jnp.meshgrid(*(grid_args[name] for name in grid_names), indexing="xy")',
            "Cartesian feasible-row production and diagnostic order must remain fused",
        ),
        (
            "_regime_probability_law",
            'mesh = jnp.meshgrid(*(grid_args[name] for name in grid_names), indexing="ij")',
            'mesh = jnp.meshgrid(*(grid_args[name] for name in grid_names), indexing="xy")',
            "Cartesian regime production and diagnostic order must remain fused",
        ),
    ],
)
def test_regime_transition_admission_mutation_is_rejected(
    *, definition: str, old: str, new: str, expected: str
) -> None:
    """Every independently named regime admission weakening is rejected."""
    source = (_ROOT / _TRANSITION_CHECKS).read_text()
    mutated = _mutate_definition(source=source, name=definition, old=old, new=new)
    errors = _regime_transition_admission_errors(source=mutated)
    assert expected in errors
