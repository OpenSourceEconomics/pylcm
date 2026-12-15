"""Semantic controls for regime-transition producer admission."""

# Exact production and mutation snippets intentionally preserve long source lines.
# ruff: noqa: E501

import ast
from pathlib import Path

import pytest

type PythonSource = str


_ROOT = Path(__file__).parents[1]
_TRANSITION_CHECKS = "src/_lcm/transition_checks.py"


def _definition(*, tree: ast.Module, name: str) -> ast.FunctionDef:
    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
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
    """Replace one exact expression inside one named function."""
    tree = ast.parse(source)
    node = _definition(tree=tree, name=name)
    lines = source.splitlines(keepends=True)
    start = node.lineno - 1
    end = node.end_lineno
    definition_source = "".join(lines[start:end])
    assert definition_source.count(old) == 1
    lines[start:end] = [definition_source.replace(old, new)]
    return "".join(lines)


def _regime_transition_admission_errors(  # noqa: C901, PLR0912, PLR0915
    *, source: PythonSource
) -> list[str]:
    tree = ast.parse(source)
    errors: list[str] = []

    sequence = _definition(tree=tree, name="_validate_transition_sequence")
    calls = _calls(node=sequence, name="validate_regime_transition_probs_all_periods")
    if len(calls) != 1 or _keyword(call=calls[0], name="memory") != "memory":
        errors.append("transition sequence must forward memory to regime validation")

    all_periods = _definition(
        tree=tree, name="validate_regime_transition_probs_all_periods"
    )
    calls = _calls(node=all_periods, name="_validate_regime_transition_single")
    if len(calls) != 1 or _keyword(call=calls[0], name="memory") != "memory":
        errors.append("period sweep must forward memory to each regime law")

    single = _definition(tree=tree, name="_validate_regime_transition_single")
    single_source = ast.unparse(single)
    required_single = {
        "summary memory must remain authoritative for regime laws": (
            "current_memory = summary.memory if summary is not None and "
            "summary.memory is not None else memory"
        ),
        "completed regime law must enter its owner": (
            "_check_and_release_regime_probability("
        ),
    }
    for message, expression in required_single.items():
        if expression not in single_source:
            errors.append(message)
    law_calls = _calls(node=single, name="_evaluate_regime_probability_law")
    if (
        len(law_calls) != 1
        or _keyword(call=law_calls[0], name="memory") != "current_memory"
    ):
        errors.append("regime law must receive current memory")
    owner_calls = _calls(node=single, name="_check_and_release_regime_probability")
    if (
        len(owner_calls) != 1
        or _keyword(call=owner_calls[0], name="memory") != "current_memory"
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
        (_keyword(call=call, name="memory"), _keyword(call=call, name="outputs"))
        for call in ownership
    }
    if (
        "memory",
        "(regime_transition_probs, state_action_values)",
    ) not in observed_outputs:
        errors.append("regime outputs must become temporary owners")
    if ("memory", "()") not in observed_outputs:
        errors.append("temporary regime outputs must be released")
    validation_calls = _calls(node=owner, name="_validate_regime_transition_probs")
    if (
        len(validation_calls) != 1
        or _keyword(call=validation_calls[0], name="memory") != "memory"
    ):
        errors.append("regime validation must receive current memory")

    setter = _definition(tree=tree, name="_set_transition_outputs")
    setter_source = ast.unparse(setter)
    normalizer = _definition(tree=tree, name="_transition_owner_tree")
    normalizer_source = ast.unparse(normalizer)
    if (
        "memory.set_derived(_transition_owner_tree(outputs))" not in setter_source
        or "if isinstance(tree, Mapping):" not in normalizer_source
        or "return frozendict({key: _transition_owner_tree(value) for key, value in "
        "tree.items()})"
        not in normalizer_source
    ):
        errors.append("regime mapping owners must expose every array leaf")

    feasible_calls = _calls(node=single, name="_validate_regime_law_on_feasible_rows")
    if (
        len(feasible_calls) != 1
        or _keyword(call=feasible_calls[0], name="memory") != "current_memory"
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
        or _keyword(call=shared_evaluations[0], name="grid_names")
        != "unique_in_order(tuple((name for function in (law, feasibility) for name in inspect.signature(function).parameters if name in grids)))"
    ):
        errors.append("feasibility axes must follow law and constraint signatures")
    feasible_outputs = {
        (_keyword(call=call, name="memory"), _keyword(call=call, name="outputs"))
        for call in _calls(node=feasible_owner, name="_set_transition_outputs")
    }
    if ("memory", "(regime_transition_probs, feasible, point)") not in feasible_outputs:
        errors.append("feasible-row outputs must become temporary owners")
    if ("memory", "()") not in feasible_outputs:
        errors.append("temporary feasible-row outputs must be released")
    feasible_validations = _calls(
        node=feasible_owner, name="_validate_regime_transition_probs"
    )
    if (
        len(feasible_validations) != 1
        or _keyword(call=feasible_validations[0], name="memory") != "memory"
        or _keyword(call=feasible_validations[0], name="rows") != "feasible"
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
    admitted = _calls(node=validator, name="run_simulation_operation")
    if (
        len(admitted) != 1
        or _keyword(call=admitted[0], name="memory") != "memory"
        or _keyword(call=admitted[0], name="function") != "regime_probability_flags"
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
            "for function in (law, feasibility)",
            "for function in (feasibility, law)",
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
            "        process_grid_resolver=process_grid_resolver,\n        memory=memory,\n    )\n    validate_state_transitions_all_periods(",
            "        process_grid_resolver=process_grid_resolver,\n        memory=None,\n    )\n    validate_state_transitions_all_periods(",
            "transition sequence must forward memory to regime validation",
        ),
        (
            "validate_regime_transition_probs_all_periods",
            "                        process_grid_resolver=process_grid_resolver,\n                        memory=memory,",
            "                        process_grid_resolver=process_grid_resolver,\n                        memory=None,",
            "period sweep must forward memory to each regime law",
        ),
        (
            "_validate_regime_transition_single",
            "summary.memory if summary is not None and summary.memory is not None else memory",
            "summary.memory if summary is not None and False else memory",
            "summary memory must remain authoritative for regime laws",
        ),
        (
            "_validate_regime_transition_single",
            "        memory=current_memory,\n    )\n    try:\n        _check_and_release_regime_probability(",
            "        memory=None,\n    )\n    try:\n        _check_and_release_regime_probability(",
            "regime law must receive current memory",
        ),
        (
            "_check_and_release_regime_probability",
            "        memory=memory, outputs=(regime_transition_probs, state_action_values)",
            "        memory=memory, outputs=()",
            "regime outputs must become temporary owners",
        ),
        (
            "_check_and_release_regime_probability",
            "        _set_transition_outputs(memory=memory, outputs=())",
            "        _set_transition_outputs(memory=memory, outputs=regime_transition_probs)",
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
            "_validate_regime_transition_single",
            "            ages=ages,\n            memory=current_memory,\n        )",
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
            "        _set_transition_outputs(memory=memory, outputs=())",
            "        _set_transition_outputs(memory=memory, outputs=feasible)",
            "temporary feasible-row outputs must be released",
        ),
        (
            "_validate_regime_law_on_feasible_rows",
            "            rows=feasible,",
            "            rows=None,",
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
