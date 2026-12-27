"""Semantic controls for joint transition producer admission.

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


def _joint_transition_admission_errors(  # noqa: C901, PLR0912, PLR0915
    *, source: PythonSource
) -> list[str]:
    tree = ast.parse(source)
    errors: list[str] = []

    sequence = _definition(tree=tree, name="_validate_transition_sequence")
    calls = _calls(node=sequence, name="validate_joint_transitions_all_periods")
    if (
        len(calls) != 1
        or _keyword(call=calls[0], name="memory") != "memory"
        or not _carries_memory(node=sequence, call=calls[0])
    ):
        errors.append("transition sequence must forward memory to joint validation")

    sweep = _definition(tree=tree, name="validate_joint_transitions_all_periods")
    sweep_source = ast.unparse(sweep)
    if _summary_holds_memory(tree=tree):
        errors.append(
            "the threaded memory must be the only one for joint laws: "
            "the summary holds none"
        )
    weight_calls = _calls(node=sweep, name="_evaluate_joint_weights")
    if (
        len(weight_calls) != 1
        or _keyword(call=weight_calls[0], name="memory") != "memory"
    ):
        errors.append("joint weights must receive current memory")
    law_calls = _calls(node=sweep, name="_validate_joint_laws")
    if (
        len(law_calls) != 1
        or _keyword(call=law_calls[0], name="memory") != "memory"
        or _receiver(node=sweep, call=law_calls[0]) != "(support_schemas, memory)"
    ):
        errors.append("joint owners must receive current memory")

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
        errors.append("joint mapping owners must expose every array leaf")

    laws = _definition(tree=tree, name="_validate_joint_laws")
    laws_source = ast.unparse(laws)
    # The owner of the temporary outputs is the memory `_validate_joint_laws`
    # threads: the weights before the first law, weights and support from a law's
    # support to its probability check, the weights again after it, and nothing
    # in the memory it returns.
    set_weights = "memory = _set_transition_outputs(memory=memory, outputs=weights)"
    set_owned = "memory = _set_transition_outputs(memory=memory, outputs=owned)"
    co_owned = "owned = weights if support is None else (weights, support)"
    loops = [node for node in laws.body if isinstance(node, ast.For)]
    assert len(loops) == 1
    opening = [ast.unparse(node) for node in laws.body[: laws.body.index(loops[0])]]
    per_law = [ast.unparse(node) for node in loops[0].body]
    if any(
        _keyword(call=call, name="memory") != "memory"
        or not _carries_memory(node=laws, call=call)
        for call in _calls(node=laws, name="_set_transition_outputs")
    ):
        errors.append("temporary joint outputs must become owners")
    if set_weights not in opening:
        errors.append("weight mapping must remain owned through all joint checks")
    if (
        co_owned not in per_law
        or set_owned not in per_law
        or per_law.index(co_owned) > per_law.index(set_owned)
    ):
        errors.append("support pytree must be co-owned with its weight mapping")
    probability_checks = [
        index
        for index, statement in enumerate(per_law)
        if statement.startswith("memory = _validate_joint_probabilities(")
    ]
    support_checks = [
        index
        for index, statement in enumerate(per_law)
        if "_validate_joint_support(" in statement
    ]
    owner_updates = [
        index
        for index, statement in enumerate(per_law)
        if "_set_transition_outputs(" in statement
    ]
    if (
        set_owned not in per_law
        or len(probability_checks) != 1
        or len(support_checks) != 1
        or len(owner_updates) != 2
        or owner_updates[0] != per_law.index(set_owned)
        or not (
            owner_updates[0]
            < support_checks[0]
            < probability_checks[0]
            < owner_updates[1]
        )
    ):
        errors.append("support ownership must span probability admission")
    if (
        set_weights not in per_law
        or len(probability_checks) != 1
        or per_law.index(set_weights) < probability_checks[0]
        or ast.unparse(laws.body[-1])
        != "return (support_schemas, _set_transition_outputs(memory=memory, outputs=()))"
    ):
        errors.append("temporary joint outputs must restore their prior owner")
    if "del owned, support" not in per_law:
        errors.append("completed support locals must release after their last use")
    for name, message in (
        ("_evaluate_joint_support", "support producer must receive current memory"),
        ("_validate_joint_support", "support checks must receive current memory"),
        (
            "_validate_joint_probabilities",
            "weight checks must receive current memory",
        ),
    ):
        calls = _calls(node=laws, name=name)
        if (
            len(calls) != 1
            or _keyword(call=calls[0], name="memory") != "memory"
            or (
                name != "_evaluate_joint_support"
                and not _carries_memory(node=laws, call=calls[0])
            )
        ):
            errors.append(message)
    if laws_source.index("_validate_joint_support(") > laws_source.index(
        "_check_joint_support_schema("
    ):
        errors.append("support validity must precede static schema publication")

    support = _definition(tree=tree, name="_evaluate_joint_support")
    admitted = _calls(node=support, name="_evaluate_admitted_transition_producer")
    if (
        len(admitted) != 1
        or _keyword(call=admitted[0], name="function") != "func"
        or _keyword(call=admitted[0], name="arguments") != "frozendict(kwargs)"
        or _keyword(call=admitted[0], name="memory") != "memory"
    ):
        errors.append("complete support provider must use admitted producer")

    support_check = _definition(tree=tree, name="_validate_joint_support")
    if any(
        _keyword(call=call, name="tree") == "support"
        for call in _calls(node=support_check, name="with_held")
    ):
        errors.append("completed support must not survive its synchronous reduction")
    if not _summary_charges(tree=tree, check=support_check):
        errors.append("summary reductions must charge the threaded memory")
    admitted = _calls(node=support_check, name="run_simulation_operation")
    if (
        len(admitted) != 1
        or _keyword(call=admitted[0], name="memory") != "memory"
        or _keyword(call=admitted[0], name="function") != "_support_finiteness_flags"
        or _receiver(node=support_check, call=admitted[0]) != "(flags, memory)"
    ):
        errors.append("serial support finiteness must use admitted reduction")

    probability_check = _definition(tree=tree, name="_validate_joint_probabilities")
    if any(
        _keyword(call=call, name="tree") == "probs"
        for call in _calls(node=probability_check, name="with_held")
    ):
        errors.append("completed weights must not survive their synchronous reduction")
    if not _summary_charges(tree=tree, check=probability_check):
        errors.append("summary reductions must charge the threaded memory")
    admitted = _calls(node=probability_check, name="run_simulation_operation")
    if (
        len(admitted) != 1
        or _keyword(call=admitted[0], name="memory") != "memory"
        or _keyword(call=admitted[0], name="function") != "_joint_probability_flags"
        or _receiver(node=probability_check, call=admitted[0]) != "(flags, memory)"
    ):
        errors.append("serial joint weights must use admitted reduction")

    if "del evaluated, weights" not in sweep_source:
        errors.append("completed weight locals must release after their last use")

    weights = _definition(tree=tree, name="_evaluate_joint_weights")
    weights_source = ast.unparse(weights)
    if (
        "grid_names = tuple((name for name in inspect.signature(func).parameters if name in grid_args))"
        not in weights_source
        or "function = partial(_joint_weight_law, grid_names=grid_names, func=func)"
        not in weights_source
    ):
        errors.append("joint weight evaluator must bind its complete producer")
    admitted = _calls(node=weights, name="_evaluate_admitted_transition_producer")
    if len(admitted) != 1 or _keyword(call=admitted[0], name="memory") != "memory":
        errors.append("joint weight mapping must use admitted producer")
    if (
        "return (produced, _n_rows(block_args) if block_args else None, memory)"
        not in weights_source
    ):
        errors.append("joint source-cell count must derive from declared grid shapes")

    weight_law = _definition(tree=tree, name="_joint_weight_law")
    weight_law_source = ast.unparse(weight_law)
    if (
        "jnp.meshgrid(" not in weight_law_source
        or "indexing='ij'" not in weight_law_source
        or "jax.vmap(" not in weight_law_source
    ):
        errors.append("joint Cartesian weight production must preserve ij order")
    return errors


def test_joint_transition_admission_contract_is_complete() -> None:
    """The checked-in joint producer route obeys its reviewed admission contract."""
    errors = _joint_transition_admission_errors(
        source=(_ROOT / _TRANSITION_CHECKS).read_text()
    )
    assert not errors, errors


@pytest.mark.parametrize(
    ("definition", "old", "new", "expected"),
    [
        (
            "_evaluate_joint_weights",
            "name for name in inspect.signature(func).parameters if name in grid_args",
            "name for name in grid_args",
            "joint weight evaluator must bind its complete producer",
        ),
        (
            "_validate_transition_sequence",
            "    memory = validate_joint_transitions_all_periods(\n        producers=simulation_producers,\n        regimes=regimes,\n        flat_params=flat_params,\n        ages=ages,\n        logger=logger,\n        summary=summary,\n        process_grid_resolver=process_grid_resolver,\n        memory=memory,\n    )",
            "    memory = validate_joint_transitions_all_periods(\n        producers=simulation_producers,\n        regimes=regimes,\n        flat_params=flat_params,\n        ages=ages,\n        logger=logger,\n        summary=summary,\n        process_grid_resolver=process_grid_resolver,\n        memory=None,\n    )",
            "transition sequence must forward memory to joint validation",
        ),
        (
            "_validate_transition_sequence",
            "    memory = validate_joint_transitions_all_periods(",
            "    validate_joint_transitions_all_periods(",
            "transition sequence must forward memory to joint validation",
        ),
        (
            "_ValidationSummary",
            "    _flags: tuple[jax.Array, ...] = ()\n",
            "    memory: SimulationMemory | None = None\n    _flags: tuple[jax.Array, ...] = ()\n",
            "the threaded memory must be the only one for joint laws: the summary holds none",
        ),
        (
            "validate_joint_transitions_all_periods",
            "                        memory=memory,\n                    )\n                    if evaluated is None:",
            "                        memory=None,\n                    )\n                    if evaluated is None:",
            "joint weights must receive current memory",
        ),
        (
            "validate_joint_transitions_all_periods",
            "                            support_schemas=support_schemas,\n                            memory=memory,\n                        )",
            "                            support_schemas=support_schemas,\n                            memory=None,\n                        )",
            "joint owners must receive current memory",
        ),
        (
            "validate_joint_transitions_all_periods",
            "                        support_schemas, memory = _validate_joint_laws(",
            "                        support_schemas, _ = _validate_joint_laws(",
            "joint owners must receive current memory",
        ),
        (
            "_validate_joint_laws",
            "        memory = _set_transition_outputs(memory=memory, outputs=owned)",
            "        _set_transition_outputs(memory=memory, outputs=owned)",
            "temporary joint outputs must become owners",
        ),
        (
            "_validate_joint_laws",
            "        memory = _set_transition_outputs(memory=memory, outputs=weights)\n        del owned, support",
            "        memory = _set_transition_outputs(memory=memory, outputs=owned)\n        del owned, support",
            "temporary joint outputs must restore their prior owner",
        ),
        (
            "_validate_joint_laws",
            "    return support_schemas, _set_transition_outputs(memory=memory, outputs=())",
            "    return support_schemas, _set_transition_outputs(memory=memory, outputs=weights)",
            "temporary joint outputs must restore their prior owner",
        ),
        (
            "_transition_owner_tree",
            "    if isinstance(tree, Mapping):",
            "    if False:",
            "joint mapping owners must expose every array leaf",
        ),
        (
            "_validate_joint_laws",
            "    memory = _set_transition_outputs(memory=memory, outputs=weights)\n    for kernel_name, law in joint_laws:",
            "    memory = _set_transition_outputs(memory=memory, outputs=())\n    for kernel_name, law in joint_laws:",
            "weight mapping must remain owned through all joint checks",
        ),
        (
            "_validate_joint_laws",
            "        owned = weights if support is None else (weights, support)",
            "        owned = weights",
            "support pytree must be co-owned with its weight mapping",
        ),
        (
            "_validate_joint_laws",
            "        memory = _set_transition_outputs(memory=memory, outputs=weights)\n        del owned, support",
            "        memory = _set_transition_outputs(memory=memory, outputs=())\n        del owned, support",
            "temporary joint outputs must restore their prior owner",
        ),
        (
            "_validate_joint_laws",
            "        memory = _set_transition_outputs(memory=memory, outputs=owned)",
            "        memory = _set_transition_outputs(memory=memory, outputs=weights)",
            "support ownership must span probability admission",
        ),
        (
            "_validate_joint_laws",
            "        del owned, support",
            "        del owned",
            "completed support locals must release after their last use",
        ),
        (
            "validate_joint_transitions_all_periods",
            "                        del evaluated, weights",
            "                        del evaluated",
            "completed weight locals must release after their last use",
        ),
        (
            "_evaluate_joint_support",
            "        memory=memory,\n    )",
            "        memory=None,\n    )",
            "complete support provider must use admitted producer",
        ),
        (
            "_validate_joint_support",
            "    if summary is not None:\n        return True, summary.append(",
            "    if summary is not None:\n        memory = memory.with_held(tree=support)\n        return True, summary.append(",
            "completed support must not survive its synchronous reduction",
        ),
        (
            "_validate_joint_support",
            '            arguments=frozendict({"leaves": tuple(leaves)}),\n            memory=memory,\n        )',
            '            arguments=frozendict({"leaves": tuple(leaves)}),\n            memory=None,\n        )',
            "summary reductions must charge the threaded memory",
        ),
        (
            "_validate_joint_support",
            "            flags, memory = run_simulation_operation(",
            "            flags, _ = run_simulation_operation(",
            "serial support finiteness must use admitted reduction",
        ),
        (
            "_validate_joint_support",
            "                memory=memory,\n                function=_support_finiteness_flags,",
            "                memory=None,\n                function=_support_finiteness_flags,",
            "serial support finiteness must use admitted reduction",
        ),
        (
            "_validate_joint_probabilities",
            "    if summary is not None:\n        return summary.append(",
            "    if summary is not None:\n        memory = memory.with_held(tree=probs)\n        return summary.append(",
            "completed weights must not survive their synchronous reduction",
        ),
        (
            "_validate_joint_probabilities",
            '            arguments=frozendict({"probabilities": probs}),\n            memory=memory,\n        )\n    if memory is None:',
            '            arguments=frozendict({"probabilities": probs}),\n            memory=None,\n        )\n    if memory is None:',
            "summary reductions must charge the threaded memory",
        ),
        (
            "_validate_joint_probabilities",
            "        flags, memory = run_simulation_operation(",
            "        flags, _ = run_simulation_operation(",
            "serial joint weights must use admitted reduction",
        ),
        (
            "_validate_joint_probabilities",
            "            memory=memory,\n            function=_joint_probability_flags,",
            "            memory=None,\n            function=_joint_probability_flags,",
            "serial joint weights must use admitted reduction",
        ),
        (
            "_evaluate_joint_weights",
            "            memory=memory,\n        )",
            "            memory=None,\n        )",
            "joint weight mapping must use admitted producer",
        ),
        (
            "_evaluate_joint_weights",
            "_n_rows(block_args) if block_args else None",
            "0 if block_args else None",
            "joint source-cell count must derive from declared grid shapes",
        ),
        (
            "_joint_weight_law",
            'mesh = jnp.meshgrid(*(grid_args[name] for name in grid_names), indexing="ij")',
            'mesh = jnp.meshgrid(*(grid_args[name] for name in grid_names), indexing="xy")',
            "joint Cartesian weight production must preserve ij order",
        ),
    ],
)
def test_joint_transition_admission_mutation_is_rejected(
    *, definition: str, old: str, new: str, expected: str
) -> None:
    """Every independently named joint admission weakening is rejected."""
    source = (_ROOT / _TRANSITION_CHECKS).read_text()
    mutated = _mutate_definition(source=source, name=definition, old=old, new=new)
    errors = _joint_transition_admission_errors(source=mutated)
    assert expected in errors
