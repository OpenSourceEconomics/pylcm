"""Semantic controls for stochastic-state transition entry admission.

The simulation memory is a value: a check that charges it takes the memory as it
stands and returns the next one. A charge therefore exists only where the returned
memory is bound and passed on, so the controls pin the binding beside the call. A
check that raises returns no memory, and the caller still holds the memory from
before the law's output was charged: the failure path releases by construction.
"""

import ast
from pathlib import Path

import pytest

_ROOT = Path(__file__).parents[1]
_INITIAL_CONDITIONS = "src/_lcm/simulation/initial_conditions.py"
_TRANSITION_CHECKS = "src/_lcm/transition_checks.py"
_HOST_OPERATIONS = "src/_lcm/simulation/host_operations.py"


def _definition(*, tree: ast.Module, name: str) -> ast.FunctionDef:
    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    assert len(matches) == 1, name
    return matches[0]


def _method(*, tree: ast.Module, class_name: str, name: str) -> ast.FunctionDef:
    classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    ]
    assert len(classes) == 1, class_name
    matches = [
        node
        for node in classes[0].body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    assert len(matches) == 1, f"{class_name}.{name}"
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


def _state_transition_admission_errors(  # noqa: C901, PLR0912
    *, initial_conditions: str, transition_checks: str, host_operations: str
) -> list[str]:
    initial_tree = ast.parse(initial_conditions)
    transition_tree = ast.parse(transition_checks)
    host_tree = ast.parse(host_operations)
    errors: list[str] = []

    entry = _definition(tree=initial_tree, name="validate_simulation_inputs")
    serial_calls = [
        call
        for call in _calls(node=entry, name="_validate_transition_sequence")
        if _keyword(call=call, name="summary") == "None"
    ]
    if (
        len(serial_calls) != 1
        or _keyword(call=serial_calls[0], name="simulation_memory") != "memory"
        or not _carries_memory(node=entry, call=serial_calls[0])
    ):
        errors.append("serial transition replay must retain simulation memory")

    sequence = _definition(tree=transition_tree, name="_validate_transition_sequence")
    sequence_source = ast.unparse(sequence)
    if (
        _summary_holds_memory(tree=transition_tree)
        or "memory = simulation_memory" not in sequence_source
    ):
        errors.append(
            "the threaded memory must be the only one: the summary holds none"
        )
    state_calls = _calls(node=sequence, name="validate_state_transitions_all_periods")
    if (
        len(state_calls) != 1
        or _keyword(call=state_calls[0], name="memory") != "memory"
        or not _carries_memory(node=sequence, call=state_calls[0])
    ):
        errors.append("transition sequence must forward simulation memory")

    single = _definition(tree=transition_tree, name="_validate_state_transition_single")
    single_source = ast.unparse(single)
    required_single = {
        "completed state law must enter its owner": (
            "memory = _check_and_release_state_probability(probs=probs, "
            "transition=transition, regime_name=regime_name, age=age, "
            "summary=summary, memory=memory, source_codes=source_codes, "
            "fixed_of_code=fixed_of_code)"
        ),
    }
    for message, expression in required_single.items():
        if expression not in single_source:
            errors.append(message)
    law_calls = _calls(node=single, name="_evaluate_state_probability_law")
    if len(law_calls) != 1 or _keyword(call=law_calls[0], name="memory") != "memory":
        errors.append("state law must receive current memory")

    ownership = _definition(
        tree=transition_tree, name="_check_and_release_state_probability"
    )
    ownership_source = ast.unparse(ownership)
    required_ownership = {
        "state probabilities must become a temporary owner": (
            "memory = memory.with_derived(tree=probs)"
        ),
        "state probability checks must receive current memory": (
            "memory = _check_state_probs(probs=probs, transition=transition, "
            "regime_name=regime_name, age=age, summary=summary, memory=memory, "
            "source_codes=source_codes, fixed_of_code=fixed_of_code)"
        ),
        "temporary state probabilities must be released": (
            "return None if memory is None else memory.with_derived(tree=())"
        ),
    }
    for message, expression in required_ownership.items():
        if expression not in ownership_source:
            errors.append(message)

    producer = _definition(tree=transition_tree, name="_evaluate_state_probability_law")
    producer_source = ast.unparse(producer)
    required_producer = {
        "producer operands must be placed": "place_simulation_arguments(",
        "placed operand buffers must be measured": (
            "measure_buffer_footprint(tree=placed)"
        ),
        "caller and placed buffers must be unioned": "union_buffer_footprints(",
        "external residency must be measured": "resident_bytes_by_device(",
        "compiler reservation must govern admission": (
            "memory.producers.admit_producer("
        ),
        "largest device residency must be charged": (
            "resident_bytes=max(external.values())"
        ),
        "only the admitted program may dispatch": (
            "executable(**placed).block_until_ready()"
        ),
        "state law output must use the first selected agent device": (
            "output_sharding = simulation_value_sharding("
            "stored_sharding=jax.sharding.make_single_device_sharding("
            "memory.agent_devices[0]), devices=(memory.agent_devices[0],))"
        ),
        "selected output placement must enter compiler admission": (
            "output_sharding=output_sharding"
        ),
    }
    for message, expression in required_producer.items():
        if expression not in producer_source:
            errors.append(message)

    law = _definition(tree=transition_tree, name="_state_probability_law")
    law_source = ast.unparse(law)
    if "jnp.meshgrid(" not in law_source or "jax.vmap(" not in law_source:
        errors.append("Cartesian state-law production must remain inside the producer")

    admit = _method(
        tree=host_tree, class_name="ProfiledSimulationOperations", name="admit_producer"
    )
    compile_calls = _calls(
        node=_definition(tree=host_tree, name="_lower_operation"), name="jit"
    )
    if (
        "output_sharding=output_sharding" not in ast.unparse(admit)
        or len(compile_calls) != 2
        or any(
            _keyword(call=call, name="keep_unused") != "True" for call in compile_calls
        )
        or [_keyword(call=call, name="out_shardings") for call in compile_calls]
        != [None, "output_sharding"]
    ):
        errors.append("transition compiler must retain inputs and place every output")

    check = _definition(tree=transition_tree, name="_check_state_probs")
    if not _summary_charges(tree=transition_tree, check=check):
        errors.append("summary reductions must charge the threaded memory")
    admitted_checks = _calls(node=check, name="run_simulation_operation")
    if (
        len(admitted_checks) != 1
        or _keyword(call=admitted_checks[0], name="memory") != "memory"
        or _keyword(call=admitted_checks[0], name="function")
        != "_state_probability_flags"
        or _receiver(node=check, call=admitted_checks[0]) != "(flags, memory)"
    ):
        errors.append("serial probability diagnostics must use admitted reduction")
    return errors


def test_state_transition_admission_contract_is_complete() -> None:
    """The checked-in entry route obeys the reviewed admission contract."""
    errors = _state_transition_admission_errors(
        initial_conditions=(_ROOT / _INITIAL_CONDITIONS).read_text(),
        transition_checks=(_ROOT / _TRANSITION_CHECKS).read_text(),
        host_operations=(_ROOT / _HOST_OPERATIONS).read_text(),
    )
    assert not errors, errors


@pytest.mark.parametrize(
    ("path", "old", "new", "expected"),
    [
        (
            _INITIAL_CONDITIONS,
            (
                "            summary=None,\n"
                "            process_grid_resolver=process_grid_resolver,\n"
                "            simulation_memory=memory,\n"
                "            simulation_producers=producers,\n        )\n"
                "        with contextlib.closing("
            ),
            (
                "            summary=None,\n"
                "            process_grid_resolver=process_grid_resolver,\n"
                "            simulation_memory=None,\n"
                "            simulation_producers=producers,\n        )\n"
                "        with contextlib.closing("
            ),
            "serial transition replay must retain simulation memory",
        ),
        (
            _INITIAL_CONDITIONS,
            (
                "        memory = _validate_transition_sequence(\n"
                "            regimes=regimes,\n"
                "            flat_params=flat_params,\n"
                "            ages=ages,\n"
                "            logger=logger,\n"
                "            summary=None,"
            ),
            (
                "        _validate_transition_sequence(\n"
                "            regimes=regimes,\n"
                "            flat_params=flat_params,\n"
                "            ages=ages,\n"
                "            logger=logger,\n"
                "            summary=None,"
            ),
            "serial transition replay must retain simulation memory",
        ),
        (
            _TRANSITION_CHECKS,
            (
                "        memory=memory,\n    )\n    "
                "memory = validate_joint_transitions_all_periods("
            ),
            (
                "        memory=None,\n    )\n    "
                "memory = validate_joint_transitions_all_periods("
            ),
            "transition sequence must forward simulation memory",
        ),
        (
            _TRANSITION_CHECKS,
            "    memory = validate_state_transitions_all_periods(",
            "    validate_state_transitions_all_periods(",
            "transition sequence must forward simulation memory",
        ),
        (
            _TRANSITION_CHECKS,
            (
                "        memory=memory,\n    )\n    "
                "memory = _check_and_release_state_probability("
            ),
            (
                "        memory=None,\n    )\n    "
                "memory = _check_and_release_state_probability("
            ),
            "state law must receive current memory",
        ),
        (
            _TRANSITION_CHECKS,
            (
                "    process_grid_resolver: ProcessGridResolver | None = None\n"
                "    _flags: tuple[jax.Array, ...] = ()\n"
            ),
            (
                "    process_grid_resolver: ProcessGridResolver | None = None\n"
                "    memory: SimulationMemory | None = None\n"
                "    _flags: tuple[jax.Array, ...] = ()\n"
            ),
            "the threaded memory must be the only one: the summary holds none",
        ),
        (
            _TRANSITION_CHECKS,
            "    memory = simulation_memory\n",
            "    memory = None\n",
            "the threaded memory must be the only one: the summary holds none",
        ),
        (
            _TRANSITION_CHECKS,
            "        memory = memory.with_derived(tree=probs)\n    memory = _check",
            "        memory = memory.with_derived(tree=())\n    memory = _check",
            "state probabilities must become a temporary owner",
        ),
        (
            _TRANSITION_CHECKS,
            "        memory = memory.with_derived(tree=probs)\n    memory = _check",
            "        memory.with_derived(tree=probs)\n    memory = _check",
            "state probabilities must become a temporary owner",
        ),
        (
            _TRANSITION_CHECKS,
            (
                "        fixed_of_code=fixed_of_code,\n    )\n"
                "    return None if memory is None else memory.with_derived(tree=())"
            ),
            (
                "        fixed_of_code=fixed_of_code,\n    )\n"
                "    return None if memory is None else memory.with_derived(tree=probs)"
            ),
            "temporary state probabilities must be released",
        ),
        (
            _TRANSITION_CHECKS,
            (
                "        resident_bytes=max(external.values()),\n    )\n"
                '    return cast("FloatND", executable(**placed).block_until_ready())'
            ),
            (
                "        resident_bytes=0,\n    )\n"
                '    return cast("FloatND", executable(**placed).block_until_ready())'
            ),
            "largest device residency must be charged",
        ),
        (
            _TRANSITION_CHECKS,
            "executable(**placed).block_until_ready()",
            "executable(**placed)",
            "only the admitted program may dispatch",
        ),
        (
            _TRANSITION_CHECKS,
            (
                "            function=_state_probability_flags,\n"
                "            arguments=frozendict(arguments),\n"
                "            memory=memory,\n        )\n    if memory is None:"
            ),
            (
                "            function=_state_probability_flags,\n"
                "            arguments=frozendict(arguments),\n"
                "            memory=None,\n        )\n    if memory is None:"
            ),
            "summary reductions must charge the threaded memory",
        ),
        (
            _TRANSITION_CHECKS,
            "        flag, memory = run_simulation_operation(",
            "        flag, _ = run_simulation_operation(",
            "summary reductions must charge the threaded memory",
        ),
        (
            _HOST_OPERATIONS,
            "jax.jit(bound, keep_unused=True, out_shardings=output_sharding)",
            "jax.jit(bound, keep_unused=False, out_shardings=output_sharding)",
            "transition compiler must retain inputs and place every output",
        ),
        (
            _HOST_OPERATIONS,
            "jax.jit(bound, keep_unused=True, out_shardings=output_sharding)",
            "jax.jit(bound, keep_unused=True, out_shardings=None)",
            "transition compiler must retain inputs and place every output",
        ),
        (
            _TRANSITION_CHECKS,
            (
                "        devices=(memory.agent_devices[0],),\n    )\n"
                "    executable = memory.producers.admit_producer(\n"
                "        function=partial(\n            _state_probability_law,"
            ),
            (
                "        devices=(jax.devices()[0],),\n    )\n"
                "    executable = memory.producers.admit_producer(\n"
                "        function=partial(\n            _state_probability_law,"
            ),
            "state law output must use the first selected agent device",
        ),
        (
            _TRANSITION_CHECKS,
            (
                "        flags, memory = run_simulation_operation(\n"
                "            memory=memory,\n"
                "            function=_state_probability_flags,"
            ),
            (
                "        flags, memory = run_simulation_operation(\n"
                "            memory=memory,\n"
                "            function=lambda probabilities: probabilities,"
            ),
            "serial probability diagnostics must use admitted reduction",
        ),
        (
            _TRANSITION_CHECKS,
            (
                "        flags, memory = run_simulation_operation(\n"
                "            memory=memory,\n"
                "            function=_state_probability_flags,"
            ),
            (
                "        flags, _ = run_simulation_operation(\n"
                "            memory=memory,\n"
                "            function=_state_probability_flags,"
            ),
            "serial probability diagnostics must use admitted reduction",
        ),
    ],
)
def test_state_transition_admission_mutation_is_rejected(
    *, path: str, old: str, new: str, expected: str
) -> None:
    """Each independently named weakening is rejected by the structural verifier."""
    sources = {
        _INITIAL_CONDITIONS: (_ROOT / _INITIAL_CONDITIONS).read_text(),
        _TRANSITION_CHECKS: (_ROOT / _TRANSITION_CHECKS).read_text(),
        _HOST_OPERATIONS: (_ROOT / _HOST_OPERATIONS).read_text(),
    }
    assert sources[path].count(old) == 1
    sources[path] = sources[path].replace(old, new, 1)

    errors = _state_transition_admission_errors(
        initial_conditions=sources[_INITIAL_CONDITIONS],
        transition_checks=sources[_TRANSITION_CHECKS],
        host_operations=sources[_HOST_OPERATIONS],
    )
    assert expected in errors
