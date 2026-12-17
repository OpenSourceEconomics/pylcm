"""Original-source adapter tests; expected graphs never enter adapter inputs."""

import pytest
import ast
from collections.abc import Callable, Mapping
import copy
import json
import operator
from pathlib import Path
import shutil
import tempfile
from typing import Any

from _lcm_regime_finder.source_adapter import (
    adapt_manifest,
    adapt_source,
    SourceAdapterError,
)
from _lcm_regime_finder import find_regimes, verify_certificate
from _lcm_regime_finder.facts import Record
from lcm.typing import ActionName, StateName


from .source_data import source_fixture_project

PROJECT = source_fixture_project()

# The oracle evaluates source expressions dynamically; a value has no static type.
type ScalarValue = Any  # noqa: PAN002 - value of a dynamically evaluated expression
type PredicateNode = str | list[PredicateNode] | Record
type ProgramNode = Record | list[ProgramNode] | str | int | float | bool | None


def known_scalar(text: str, env: Mapping[str, int]) -> ScalarValue:
    """Small independent test oracle: unknown names remain unknown."""

    def visit(node: ast.expr) -> ScalarValue:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return env.get(node.id)
        if isinstance(node, ast.BinOp):
            a, b = visit(node.left), visit(node.right)
            if a is None or b is None:
                return None
            return {
                ast.Div: operator.truediv,
                ast.Add: operator.add,
                ast.Sub: operator.sub,
                ast.Mult: operator.mul,
            }[type(node.op)](a, b)  # ty: ignore[invalid-argument-type] - an unlisted operator raises by design
        if isinstance(node, ast.Compare):
            vals = [visit(node.left)] + [visit(x) for x in node.comparators]
            if any(v is None for v in vals):
                return None
            ops: Mapping[type[ast.cmpop], Callable[..., bool]] = {
                ast.Lt: operator.lt,
                ast.LtE: operator.le,
                ast.Gt: operator.gt,
                ast.GtE: operator.ge,
                ast.Eq: operator.eq,
                ast.NotEq: operator.ne,
            }
            return all(
                ops[type(op)](a, b) for op, a, b in zip(node.ops, vals, vals[1:])
            )
        raise AssertionError(ast.dump(node))

    return visit(ast.parse(text, mode="eval").body)


def predicate_value(node: PredicateNode, env: Mapping[str, int]) -> ScalarValue:
    if isinstance(node, str):
        return known_scalar(node, env)
    if isinstance(node, list):
        vals = [predicate_value(x, env) for x in node]
        return False if False in vals else (None if None in vals else True)
    if "opaque" in node:
        return None
    if "not" in node:
        v = predicate_value(node["not"], env)
        return None if v is None else not v
    if "and" in node:
        return predicate_value(node["and"], env)
    vals = [predicate_value(x, env) for x in node["or"]]
    return True if True in vals else (None if None in vals else False)


def all_reads(node: ProgramNode) -> set[str]:
    if isinstance(node, dict):
        return set(node.get("reads", [])) | set().union(
            *(all_reads(v) for v in node.values())
        )
    if isinstance(node, list):
        return set().union(*(all_reads(x) for x in node))
    return set()


def test_fetter_full_decision_structure_and_dead_type() -> None:
    fetter = adapt_manifest(PROJECT / "examples/fetter-source.json")
    programs = {x["id"]: x for x in fetter["programs"]}
    assert (programs["working_life"]["declared_actions"]) == (
        ["labor_supply", "consumption"]
    )
    assert (programs["retirement"]["declared_actions"]) == (["consumption"])
    assert ("disutility") in (programs["working_life"]["reward"]["reads"])
    retired = programs["retirement"]
    assert ("disutility") not in (all_reads([retired["reward"], retired["feasible"]]))
    assert (retired["transitions"][0]["updates"]["disutility"]["reads"]) == (
        ["disutility"]
    )
    assert ("disutility") not in (
        retired["transitions"][0]["updates"]["assets"]["reads"]
    )
    assert (fetter["external_report_tags"]) == (["disutility"])
    assert (programs["dead"]["declared_states"]) == ([])
    assert (programs["dead"]["declared_actions"]) == ([])


def test_adda_forced_action_comes_from_original_constraint() -> None:
    adda = adapt_manifest(PROJECT / "examples/adda-source.json")
    working = next(p for p in adda["programs"] if p["id"] == "working")
    assert (predicate_value(working["feasible"], {"age": 91, "conceive": 1})) is None
    assert not (predicate_value(working["feasible"], {"age": 92, "conceive": 1}))
    assert not (predicate_value(working["feasible"], {"age": 118, "conceive": 1}))
    assert (predicate_value(working["feasible"], {"age": 92, "conceive": 0})) is None
    assert ("family") in (working["reward"]["reads"])
    assert ("family") in (all_reads(working["feasible"]))
    assert ("conceive") in (working["transitions"][0]["updates"]["family"]["reads"])
    assert not (adda["states"]["fecundity"]["solve_axis"])
    assert adda["states"]["fecundity"]["simulation_axis"]


def test_source_and_filename_renaming_does_not_encode_the_answer() -> None:
    adda = adapt_manifest(PROJECT / "examples/adda-source.json")
    config = json.loads((PROJECT / "examples/adda-source.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        source = PROJECT / "examples/source_inputs/adda"
        shutil.copyfile(source / "model.py", tmp / "arbitrary_filename.py")
        shutil.copyfile(source / "calibration.py", tmp / "calibration.py")
        actual = adapt_source(tmp / "arbitrary_filename.py", config)
    assert (actual["ages"]) == (adda["ages"])

    # Strip source anchors only; masks and read sets must remain identical.
    def strip(x: ProgramNode) -> ProgramNode:
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k != "source_anchor"}
        if isinstance(x, list):
            return [strip(v) for v in x]
        return x

    assert (strip(actual["programs"])) == (strip(adda["programs"]))


def test_mutating_original_constant_moves_discovered_restriction() -> None:
    config = json.loads((PROJECT / "examples/adda-source.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        source = PROJECT / "examples/source_inputs/adda"
        shutil.copyfile(source / "model.py", tmp / "model.py")
        before = (source / "calibration.py").read_text()
        after = before.replace("AGE_INFERTILE = 46.0", "AGE_INFERTILE = 48.0")
        assert (before) != (after)
        (tmp / "calibration.py").write_text(after)
        actual = adapt_source(tmp / "model.py", config)
    feasible = next(p for p in actual["programs"] if p["id"] == "working")["feasible"]
    assert (predicate_value(feasible, {"age": 94, "conceive": 1})) is None
    assert not (predicate_value(feasible, {"age": 96, "conceive": 1}))


def test_new_retired_payoff_consumer_is_retained() -> None:
    config = json.loads((PROJECT / "examples/fetter-source.json").read_text())
    source = PROJECT / "examples/source_inputs/fetter/model.py"
    tree = ast.parse(source.read_text())
    fn = next(
        x
        for x in tree.body
        if isinstance(x, ast.FunctionDef) and x.name == "utility_retired"
    )
    fn.args.args.append(ast.arg(arg="disutility"))
    ret = next(x for x in fn.body if isinstance(x, ast.Return))
    assert ret.value is not None
    ret.value = ast.BinOp(
        left=ret.value, op=ast.Add(), right=ast.Name(id="disutility", ctx=ast.Load())
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.py"
        path.write_text(ast.unparse(ast.fix_missing_locations(tree)))
        actual = adapt_source(path, config)
    retired = next(x for x in actual["programs"] if x["id"] == "retirement")
    assert ("disutility") in (retired["reward"]["reads"])


def test_mutable_coordinate_cannot_be_claimed_immutable_report_tag() -> None:
    config = json.loads((PROJECT / "examples/fetter-source.json").read_text())
    text = (PROJECT / "examples/source_inputs/fetter/model.py").read_text()
    changed = text.replace("    return disutility\n", "    return disutility + 1\n")
    assert (changed) != (text)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.py"
        path.write_text(changed)
        with pytest.raises(SourceAdapterError):
            adapt_source(path, config)


def test_bound_constructor_inputs_participate_in_grid_identity() -> None:
    fetter = adapt_manifest(PROJECT / "examples/fetter-source.json")
    config = json.loads((PROJECT / "examples/fetter-source.json").read_text())
    config["symbols"]["assets_max"] = 30.0
    actual = adapt_source(PROJECT / "examples/source_inputs/fetter/model.py", config)
    assert (
        (actual["states"]["assets"]["grid_id"])
        != (fetter["states"]["assets"]["grid_id"])
    )
    assert (actual["states"]["assets"]["size"]) == (fetter["states"]["assets"]["size"])


def test_reject_answer_bearing_fields() -> None:
    config = json.loads((PROJECT / "examples/fetter-source.json").read_text())
    config["boundaries"] = [65]
    with pytest.raises(SourceAdapterError):
        adapt_source(PROJECT / "examples/source_inputs/fetter/model.py", config)


def test_unsupported_value_consumer_root_cannot_be_silently_omitted() -> None:
    config = json.loads((PROJECT / "examples/fetter-source.json").read_text())
    tree = ast.parse((PROJECT / "examples/source_inputs/fetter/model.py").read_text())
    tree.body.append(
        ast.parse("def pending_bill(disutility):\n    return disutility > 0\n").body[0]
    )
    constructor = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "create_model"
    )
    assignment = next(
        n
        for n in constructor.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "retirement" for t in n.targets)
    )
    assert isinstance(assignment.value, ast.Call)
    assignment.value.keywords.append(
        ast.keyword(
            arg="value_constraints",
            value=ast.Dict(
                keys=[ast.Constant("pending_bill")],
                values=[ast.Name(id="pending_bill", ctx=ast.Load())],
            ),
        )
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.py"
        path.write_text(ast.unparse(ast.fix_missing_locations(tree)))
        with pytest.raises(
            SourceAdapterError, match="Unsupported Regime keywords/consumer roots"
        ):
            adapt_source(path, config)


def test_state_dependent_solve_imputation_is_explicitly_unsupported() -> None:
    source = PROJECT / "source_fixtures/phased_imputation_reads_x.py"
    with pytest.raises(SourceAdapterError, match="Phased.solve imputation"):
        adapt_source(source, {"discount_factor": "0.97"})


def test_conditional_constructor_consumer_mutation_is_not_ignored() -> None:
    config = json.loads((PROJECT / "examples/fetter-source.json").read_text())
    tree = ast.parse((PROJECT / "examples/source_inputs/fetter/model.py").read_text())
    original = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "utility_retired"
    )
    changed = copy.deepcopy(original)
    changed.name = "conditional_retired_utility"
    changed.args.args.append(ast.arg(arg="disutility"))
    ret = next(n for n in changed.body if isinstance(n, ast.Return))
    assert ret.value is not None
    ret.value = ast.BinOp(
        left=ret.value, op=ast.Add(), right=ast.Name(id="disutility", ctx=ast.Load())
    )
    tree.body.append(changed)
    constructor = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "create_model"
    )
    original_declaration = next(
        n
        for n in constructor.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "retirement" for t in n.targets)
    )
    mutation = copy.deepcopy(original_declaration)
    assert isinstance(mutation.value, ast.Call)
    functions = next(k.value for k in mutation.value.keywords if k.arg == "functions")
    assert isinstance(functions, ast.Dict)
    for i, key in enumerate(functions.keys):
        if isinstance(key, ast.Constant) and key.value == "utility":
            functions.values[i] = ast.Name(
                id="conditional_retired_utility", ctx=ast.Load()
            )
    index = constructor.body.index(original_declaration) + 1
    constructor.body.insert(
        index, ast.If(test=ast.Constant(True), body=[mutation], orelse=[])
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.py"
        path.write_text(ast.unparse(ast.fix_missing_locations(tree)))
        with pytest.raises(
            SourceAdapterError, match="constructor control flow/consumer mutation"
        ):
            adapt_source(path, config)


def test_native_execution_and_unsupported_scope_are_explicit() -> None:
    fetter = adapt_manifest(PROJECT / "examples/fetter-source.json")
    adda = adapt_manifest(PROJECT / "examples/adda-source.json")
    for problem in (fetter, adda):
        assert (problem["source_adapter"]["status"]) == ("SUPPORTED_STATIC")
        assert (problem["source_adapter"]["native_model_execution"]) == ("NOT_RUN")
        assert problem["source_adapter"]["no_oracle_inputs"]
        assert problem["source_adapter"]["limitations"]
        for state in problem["states"].values():
            if state["kind"] != "DiscreteGrid":
                assert ("values") not in (state)


def test_external_parameter_declarations_have_original_signature_witnesses() -> None:
    fetter = adapt_manifest(PROJECT / "examples/fetter-source.json")
    adda = adapt_manifest(PROJECT / "examples/adda-source.json")
    for problem in (fetter, adda):
        external = set(problem["external_parameters"])
        assert (external) == (
            set(problem["source_adapter"]["external_parameter_declarations"])
        )
        allowed = set(problem["states"]) | set(problem["actions"]) | external | {"age"}
        assert (all_reads(problem["programs"])) <= (allowed)
        for parameter, witnesses in problem["source_adapter"][
            "external_parameter_declarations"
        ].items():
            assert witnesses
            for witness in witnesses:
                path = Path(witness["source_anchor"]["path"])
                functions = {
                    n.name: n
                    for n in ast.walk(ast.parse(path.read_text()))
                    if isinstance(n, ast.FunctionDef)
                }
                assert (witness["function"]) in (functions)
                fn = functions[witness["function"]]
                assert (parameter) in (
                    {
                        a.arg
                        for a in fn.args.args + fn.args.posonlyargs + fn.args.kwonlyargs
                    }
                )


# Exercise the real source bridge, finder and regenerated certificate together.


def _check_analysis(problem: Record) -> Record:
    result = find_regimes(problem)
    assert (result["status"]) == ("OPTIMAL"), result
    check = verify_certificate(problem, result)
    assert (check["status"]) == ("PASS"), check
    return result


def _get_layout(
    result: Record,
) -> list[tuple[list[int], list[StateName], list[StateName], list[ActionName], Record]]:
    return [
        (
            s["ages"],
            s["allocated_state_axes"],
            s.get("simulation_state_axes", []),
            s["allocated_action_axes"],
            s["cost"],
        )
        for s in result["recommended"]["regimes"]
    ]


def test_original_source_optima_and_certificates() -> None:
    problems = {
        n: adapt_manifest(PROJECT / f"examples/{n}-source.json")
        for n in ("fetter", "adda")
    }
    results = {n: find_regimes(p) for n, p in problems.items()}
    for name, result in results.items():
        assert (result["status"]) == ("OPTIMAL")
        assert (verify_certificate(problems[name], result)["status"]) == ("PASS")
    fetter = results["fetter"]["recommended"]
    retired = next(
        s for s in fetter["regimes"] if s["original_labels"] == ["retirement"]
    )
    assert ("disutility") not in (retired["allocated_state_axes"])
    assert (fetter["external_report_tags"]) == (["disutility"])
    adda = results["adda"]["recommended"]["regimes"]
    infertile = next(s for s in adda if s["ages"][0] == 92)
    assert ("conceive") not in (infertile["allocated_action_axes"])
    assert ("family") in (infertile["allocated_state_axes"])
    assert ("fecundity") in (infertile["simulation_state_axes"])
    assert ("fecundity") not in (infertile["allocated_state_axes"])


def test_original_constant_mutation_moves_the_optimal_cut() -> None:
    config = json.loads((PROJECT / "examples/adda-source.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        source = PROJECT / "examples/source_inputs/adda"
        shutil.copyfile(source / "model.py", tmp / "model.py")
        before = (source / "calibration.py").read_text()
        after = before.replace("AGE_INFERTILE = 46.0", "AGE_INFERTILE = 48.0")
        assert (before) != (after)
        (tmp / "calibration.py").write_text(after)
        result = _check_analysis(adapt_source(tmp / "model.py", config))
    starts = [s["ages"][0] for s in result["recommended"]["regimes"]]
    assert (96) in (starts)
    assert (92) not in (starts)
    late = next(s for s in result["recommended"]["regimes"] if s["ages"][0] == 96)
    assert ("family") in (late["allocated_state_axes"])
    assert ("conceive") not in (late["allocated_action_axes"])


def test_original_filename_and_labels_are_not_discovery_keys() -> None:
    problems = {
        n: adapt_manifest(PROJECT / f"examples/{n}-source.json")
        for n in ("fetter", "adda")
    }
    results = {n: find_regimes(p) for n, p in problems.items()}
    config = json.loads((PROJECT / "examples/adda-source.json").read_text())
    source = PROJECT / "examples/source_inputs/adda"

    class RenameLabels(ast.NodeTransformer):
        def visit_Constant(self, node: ast.Constant) -> ast.Constant:
            if node.value in ("working", "retired", "terminal"):
                return ast.copy_location(ast.Constant("renamed_" + node.value), node)  # ty: ignore[unsupported-operator] - only the str labels above reach this line
            return node

        def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AnnAssign:
            # The regime_id_class fields carry the same labels.
            if isinstance(node.target, ast.Name) and node.target.id in (
                "working",
                "retired",
                "terminal",
            ):
                node.target.id = "renamed_" + node.target.id
            return node

    tree = RenameLabels().visit(ast.parse((source / "model.py").read_text()))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "unrelated_filename.py").write_text(
            ast.unparse(ast.fix_missing_locations(tree))
        )
        shutil.copyfile(source / "calibration.py", tmp / "calibration.py")
        result = _check_analysis(adapt_source(tmp / "unrelated_filename.py", config))
    assert (_get_layout(result)) == (_get_layout(results["adda"]))
    assert all(
        label.startswith("renamed_")
        for s in result["recommended"]["regimes"]
        for label in s["original_labels"]
    )


def test_new_original_payoff_consumer_prevents_state_deletion() -> None:
    config = json.loads((PROJECT / "examples/fetter-source.json").read_text())
    tree = ast.parse((PROJECT / "examples/source_inputs/fetter/model.py").read_text())
    fn = next(
        x
        for x in tree.body
        if isinstance(x, ast.FunctionDef) and x.name == "utility_retired"
    )
    fn.args.args.append(ast.arg(arg="disutility"))
    ret = next(x for x in fn.body if isinstance(x, ast.Return))
    assert ret.value is not None
    ret.value = ast.BinOp(
        left=ret.value, op=ast.Add(), right=ast.Name(id="disutility", ctx=ast.Load())
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.py"
        path.write_text(ast.unparse(ast.fix_missing_locations(tree)))
        result = _check_analysis(adapt_source(path, config))
    retired = next(
        s
        for s in result["recommended"]["regimes"]
        if s["original_labels"] == ["retirement"]
    )
    assert ("disutility") in (retired["allocated_state_axes"])
    assert (result["recommended"]["external_report_tags"]) == (["disutility"])


def test_original_argument_rebinding_preserves_earlier_alias_dependency() -> None:
    config = json.loads((PROJECT / "examples/fetter-source.json").read_text())
    tree = ast.parse((PROJECT / "examples/source_inputs/fetter/model.py").read_text())
    fn = next(
        x
        for x in tree.body
        if isinstance(x, ast.FunctionDef) and x.name == "utility_retired"
    )
    fn.args.args.append(ast.arg(arg="disutility"))
    ret = next(x for x in fn.body if isinstance(x, ast.Return))
    before = fn.body.index(ret)
    fn.body[before:before] = ast.parse(
        "captured_type = disutility\ndisutility = 0\n"
    ).body
    assert ret.value is not None
    ret.value = ast.BinOp(
        left=ret.value, op=ast.Add(), right=ast.Name(id="captured_type", ctx=ast.Load())
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.py"
        path.write_text(ast.unparse(ast.fix_missing_locations(tree)))
        problem = adapt_source(path, config)
        retired = next(p for p in problem["programs"] if p["id"] == "retirement")
        assert ("disutility") in (retired["reward"]["reads"])
        result = _check_analysis(problem)
    retired = next(
        s
        for s in result["recommended"]["regimes"]
        if s["original_labels"] == ["retirement"]
    )
    assert ("disutility") in (retired["allocated_state_axes"])


def test_finder_static_tables_are_immutable() -> None:
    from _lcm_regime_finder import current_api_contract, graph_scope, production_render
    from _lcm_regime_finder import source_adapter

    assert isinstance(current_api_contract._AUTHORITIES, frozendict)
    assert isinstance(graph_scope.ALLOCATION, frozendict)
    assert isinstance(graph_scope.IID_TYPES, frozenset)
    assert isinstance(graph_scope.AR1_TYPES, frozenset)
    assert isinstance(source_adapter._CONSTRUCTORS, frozenset)
    assert isinstance(source_adapter._SUPPORTED_KEYWORDS, frozendict)
    assert all(
        isinstance(keys, frozenset)
        for keys in source_adapter._SUPPORTED_KEYWORDS.values()
    )
    for table in (
        production_render.COLORS,
        production_render.KIND_NAMES,
        production_render.STATUS_NAMES,
        production_render.LAYER_NAMES,
        production_render._FONT_ROWS,
        production_render.FONT,
    ):
        assert isinstance(table, frozendict)
    assert all(isinstance(rows, tuple) for rows in production_render.FONT.values())


@pytest.mark.parametrize("slot", ["regimes", "targets"])
def test_mapping_order_does_not_change_source_programs(
    monkeypatch: pytest.MonkeyPatch, slot: str
) -> None:
    from _lcm_regime_finder.source_adapter import Declaration

    manifest = PROJECT / "examples/fetter-source.json"
    expected = adapt_manifest(manifest)
    keyword = Declaration.keyword

    def reversed_keyword(
        declaration: Declaration, name: str, default: Record | None = None
    ) -> ProgramNode:
        value = keyword(declaration, name, default)
        if name == slot and isinstance(value, dict):
            return dict(reversed(value.items()))
        return value

    monkeypatch.setattr(Declaration, "keyword", reversed_keyword)
    assert adapt_manifest(manifest) == expected


def test_regime_ids_bind_source_modes_to_categorical_codes() -> None:
    problem = adapt_manifest(PROJECT / "examples/fetter-source.json")
    assert {
        row["program"]: row["status"]["source_mode"] for row in problem["starts"]
    } == {"working_life": 0, "retirement": 1}


@pytest.mark.parametrize("regime_id_class", ["", "regime_id_class=NewsRegimeId,"])
def test_source_without_matching_regime_id_class_is_refused(
    tmp_path: Path, regime_id_class: str
) -> None:
    config = json.loads((PROJECT / "examples/fetter-source.json").read_text())
    path = PROJECT / "examples" / config["source"]
    source = path.read_text().replace("regime_id_class=RegimeId,", regime_id_class)
    revised = tmp_path / "model.py"
    revised.write_text(source)
    shutil.copyfile(path.with_name("calibration.py"), tmp_path / "calibration.py")
    with pytest.raises(SourceAdapterError, match="regime_id_class"):
        adapt_source(revised, config)


def test_positional_discrete_grid_is_refused(tmp_path: Path) -> None:
    config = json.loads((PROJECT / "examples/fetter-source.json").read_text())
    path = PROJECT / "examples" / config["source"]
    source = path.read_text()
    assert "DiscreteGrid(category_class=LaborSupply)" in source
    revised = tmp_path / "model.py"
    revised.write_text(
        source.replace(
            "DiscreteGrid(category_class=LaborSupply)", "DiscreteGrid(LaborSupply)"
        )
    )
    shutil.copyfile(path.with_name("calibration.py"), tmp_path / "calibration.py")
    with pytest.raises(SourceAdapterError, match="Unsupported positional DiscreteGrid"):
        adapt_source(revised, config)


def test_initial_node_pairs_are_refused(tmp_path: Path) -> None:
    config = json.loads((PROJECT / "examples/adda-source.json").read_text())
    path = PROJECT / "examples" / config["source"]
    source = path.read_text()
    assert 'initial_nodes={18: "working"},' in source
    revised = tmp_path / "model.py"
    revised.write_text(
        source.replace(
            'initial_nodes={18: "working"},', 'initial_nodes=((18, "working"),),'
        )
    )
    shutil.copyfile(path.with_name("calibration.py"), tmp_path / "calibration.py")
    with pytest.raises(SourceAdapterError, match="mapping from exact ages"):
        adapt_source(revised, config)


_ADAPTER_CLI_SCRIPT = """
import sys
import tempfile
from pathlib import Path

from _lcm_regime_finder import source_adapter
from tests.regime_finder.source_data import source_fixture_project

project = source_fixture_project()
with tempfile.TemporaryDirectory() as directory:
    output = Path(directory) / "problem.json"
    manifest = project / "examples/adda-source.json"
    sys.argv = ["source_adapter", str(manifest), "--output", str(output)]
    source_adapter.main()
    report(output.read_text().replace(str(project), "<project>"))
"""


def test_the_adapter_command_writes_the_same_file_under_every_hash_seed() -> None:
    """The written problem file has one text, whatever the interpreter's hash seed."""
    from tests.hash_seed import run_with_hash_seed

    texts = [
        run_with_hash_seed(script=_ADAPTER_CLI_SCRIPT, hash_seed=seed)
        for seed in (0, 1, 2, 3)
    ]

    assert all(text == texts[0] for text in texts[1:])
