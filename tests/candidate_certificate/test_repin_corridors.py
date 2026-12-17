"""The corridor re-pin tool rewrites named drift and refuses everything else.

Each case runs against a throwaway copy of the certified sources and the
verifier, so a run that rewrites a pin cannot touch the checkout.
"""

import ast
import importlib.util
import shutil
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tests.candidate_certificate.repin_corridors import CorridorPin

import pytest

_REPO_ROOT = Path(__file__).parents[2]
_DIRECT_FLOW = "tests/candidate_certificate/direct_flow.py"
_CERTIFICATE = "tests/test_grid_search_candidate_certificate.py"
_DIGIT_NAMED_SOURCE = "src/_lcm/processes/ar1.py"


def _load_by_path(*, name: str, path: Path) -> ModuleType:
    """Load a module by path; `tests/candidate_certificate` is not a package."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_tool() -> ModuleType:
    """Load the corridor re-pin tool under test."""
    return _load_by_path(
        name="_repin_corridors_under_test",
        path=_REPO_ROOT / "tests/candidate_certificate/repin_corridors.py",
    )


repin_corridors = _load_tool()
check_seals = _load_by_path(
    name="_check_seals_under_test",
    path=_REPO_ROOT / "tests/candidate_certificate/check_seals.py",
)
direct_flow = _load_by_path(
    name="_direct_flow_under_test", path=_REPO_ROOT / _DIRECT_FLOW
)


@pytest.fixture
def certificate_root(tmp_path: Path) -> Path:
    """Return a throwaway tree holding the certified sources and the verifier."""
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(_REPO_ROOT / "src", tmp_path / "src")
    shutil.copytree(
        _REPO_ROOT / "tests/candidate_certificate",
        tmp_path / "tests/candidate_certificate",
        ignore=ignore,
    )
    (tmp_path / "tests" / _CERTIFICATE.rsplit("/", maxsplit=1)[-1]).write_bytes(
        (_REPO_ROOT / _CERTIFICATE).read_bytes()
    )
    return tmp_path


def _collect_pins(*, repo_root: Path) -> tuple[repin_corridors.CorridorPin, ...]:
    """Return every corridor pin in the store of the tree at `repo_root`."""
    return repin_corridors.collect_pins(
        tree=ast.parse((repo_root / _DIRECT_FLOW).read_text(encoding="utf-8")),
        module=repin_corridors._load_direct_flow(root=repo_root),
    )


def _first_callable_pin(*, repo_root: Path) -> CorridorPin:
    """Return the first callable pin in the certificate's pin store."""
    return next(
        pin for pin in _collect_pins(repo_root=repo_root) if pin.kind == "callable"
    )


def _other_digest(digest: str) -> str:
    return "b" * 64 if digest != "b" * 64 else "c" * 64


def test_repin_floor_source_digest_authenticates_exact_overloads(
    certificate_root: Path,
) -> None:
    """Recompute the runtime body digest beside its exact typing overloads."""
    module = repin_corridors._load_direct_flow(root=certificate_root)
    pins = tuple(
        pin
        for pin in _collect_pins(repo_root=certificate_root)
        if pin.source == module.DYNAMIC_BOUND_SOURCE
        and pin.kind == "callable"
        and pin.name == "get_floor_source"
    )
    assert len(pins) == 1
    pin = pins[0]
    tree = ast.parse((certificate_root / pin.source).read_text(encoding="utf-8"))
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "get_floor_source"
    ]
    assert len(functions) == 3
    expected_overloads = ast.parse(
        "@overload\n"
        "def get_floor_source(*, function: UserFunction) -> UserFunction: ...\n"
        "@overload\n"
        "def get_floor_source(*, function: None) -> None: ...\n"
    ).body
    assert [ast.dump(node) for node in functions[:2]] == [
        ast.dump(node) for node in expected_overloads
    ]
    assert functions[-1].decorator_list == []
    assert module._relevant_imports(tree=tree, names={"overload"}) == [
        "from typing import Literal, no_type_check, overload"
    ]
    bindings = module._scope_binding_counts(tree.body)
    assert bindings["overload"] == 1
    assert bindings["get_floor_source"] == 3
    expected = "dae108673b302265cd2f43bf9b92bddc9ce8316f79e170486ae186e1e89c092d"
    assert pin.pinned == expected
    assert module._callable_ast_sha256(functions[-1]) == expected

    digest = repin_corridors._recompute(pin=pin, tree=tree, module=module)

    assert digest == expected


def test_each_corridor_pin_stands_once_in_the_certificate() -> None:
    """No source, kind and name is pinned at two places in `direct_flow.py`."""
    pins = _collect_pins(repo_root=_REPO_ROOT)

    assert len(pins) == len({(pin.source, pin.kind, pin.name) for pin in pins})


def test_every_stored_pin_is_selected_by_a_certificate_family() -> None:
    """A pin no family selects would be checked by nothing, so none exists."""
    assert direct_flow._unselected_pins() == ()


def test_a_family_selection_returns_the_stored_digests() -> None:
    """Selecting one callable yields the stored module surface and callable digest."""
    source, (surface, callables) = next(iter(direct_flow._CORRIDOR_PINS.items()))
    name, digest = next(iter(callables.items()))

    assert direct_flow._contracts({source: (name,)}) == {
        source: (surface, {name: digest})
    }


def test_a_family_selecting_an_unpinned_callable_is_refused() -> None:
    """A selection naming a callable the store does not pin raises, naming it."""
    source = next(iter(direct_flow._CORRIDOR_PINS))

    with pytest.raises(ValueError, match="no_such_callable"):
        direct_flow._callable_pins(source=source, names=("no_such_callable",))


def test_a_name_pinned_twice_in_the_store_is_refused(certificate_root: Path) -> None:
    """One name denoting two digests is re-pinned by hand, never by this tool."""
    pin = _first_callable_pin(repo_root=certificate_root)
    path = certificate_root / _DIRECT_FLOW
    lines = path.read_text(encoding="utf-8").split("\n")
    duplicate = lines[pin.line - 1].replace(pin.pinned, _other_digest(pin.pinned))
    lines.insert(pin.line, duplicate)
    path.write_text("\n".join(lines), encoding="utf-8")

    outcome = repin_corridors.evaluate(
        repo_root=certificate_root, changed_sources=frozenset({pin.source})
    )

    assert any(pin.name in message for message in outcome.ambiguous)


def test_a_digest_shared_by_two_sources_is_rewritten_for_the_named_one_only(
    certificate_root: Path,
) -> None:
    """Re-pinning one source leaves an identical digest owned by another in place.

    Two certified sources can hold callables with identical bodies, so their
    digests coincide. Editing one of them and naming it re-pins that entry; the
    other source's entry still matches its own, unchanged tree.
    """
    pins = _collect_pins(repo_root=certificate_root)
    by_digest: dict[str, list[CorridorPin]] = {}
    for pin in pins:
        by_digest.setdefault(pin.pinned, []).append(pin)
    edited = next(
        group[0]
        for group in by_digest.values()
        if len({pin.source for pin in group}) > 1 and "." not in group[0].name
    )
    source_path = certificate_root / edited.source
    source_lines = source_path.read_text(encoding="utf-8").split("\n")
    function = next(
        node
        for node in ast.parse("\n".join(source_lines)).body
        if isinstance(node, ast.FunctionDef) and node.name == edited.name
    )
    indent = " " * function.body[-1].col_offset
    source_lines.insert(function.end_lineno or 0, f"{indent}pass")
    source_path.write_text("\n".join(source_lines), encoding="utf-8")

    repin_corridors.main(
        [
            "--repo-root",
            str(certificate_root),
            "--changed-source",
            edited.source,
        ]
    )

    assert (
        repin_corridors.evaluate(
            repo_root=certificate_root, changed_sources=frozenset()
        ).foreign
        == ()
    )


def test_drift_in_a_source_that_was_not_named_is_reported_as_foreign(
    certificate_root: Path,
) -> None:
    """A pin the caller did not claim must still match the tree."""
    pin = _collect_pins(repo_root=certificate_root)[0]
    path = certificate_root / _DIRECT_FLOW
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace(pin.pinned, _other_digest(pin.pinned)), encoding="utf-8"
    )

    outcome = repin_corridors.evaluate(
        repo_root=certificate_root, changed_sources=frozenset()
    )

    assert [drifted.name for drifted, _ in outcome.foreign] == [pin.name]


def test_an_unnamed_drifted_pin_blocks_the_rewrite(certificate_root: Path) -> None:
    """The run exits non-zero and leaves the stale digest standing."""
    pin = _collect_pins(repo_root=certificate_root)[0]
    path = certificate_root / _DIRECT_FLOW
    stale = _other_digest(pin.pinned)
    original = path.read_text(encoding="utf-8")
    path.write_text(original.replace(pin.pinned, stale), encoding="utf-8")

    repin_corridors.main(["--repo-root", str(certificate_root)])

    assert stale in path.read_text(encoding="utf-8")


def test_one_intentional_drift_is_rewritten_to_the_recomputed_digest(
    certificate_root: Path,
) -> None:
    """Naming the source the pin belongs to restores the digest the tree implies."""
    pin = _collect_pins(repo_root=certificate_root)[0]
    path = certificate_root / _DIRECT_FLOW
    original = path.read_text(encoding="utf-8")
    path.write_text(
        original.replace(pin.pinned, _other_digest(pin.pinned)), encoding="utf-8"
    )

    repin_corridors.main(
        [
            "--repo-root",
            str(certificate_root),
            "--changed-source",
            pin.source,
        ]
    )

    assert path.read_text(encoding="utf-8") == original


def test_check_mode_leaves_the_pin_file_untouched(certificate_root: Path) -> None:
    """`--check` reports drift without writing, so it is safe in a hook."""
    pin = _collect_pins(repo_root=certificate_root)[0]
    path = certificate_root / _DIRECT_FLOW
    drifted_text = path.read_text(encoding="utf-8").replace(
        pin.pinned, _other_digest(pin.pinned)
    )
    path.write_text(drifted_text, encoding="utf-8")

    repin_corridors.main(
        [
            "--repo-root",
            str(certificate_root),
            "--changed-source",
            pin.source,
            "--check",
        ]
    )

    assert path.read_text(encoding="utf-8") == drifted_text


def test_check_mode_exits_non_zero_on_named_drift(certificate_root: Path) -> None:
    """A stale corridor pin is a failure, not a silent repair opportunity."""
    pin = _collect_pins(repo_root=certificate_root)[0]
    path = certificate_root / _DIRECT_FLOW
    path.write_text(
        path.read_text(encoding="utf-8").replace(pin.pinned, _other_digest(pin.pinned)),
        encoding="utf-8",
    )

    status = repin_corridors.main(
        [
            "--repo-root",
            str(certificate_root),
            "--changed-source",
            pin.source,
            "--check",
        ]
    )

    assert status == 1


def test_an_undrifted_tree_reports_nothing_to_re_pin(certificate_root: Path) -> None:
    """Every attributed pin in the committed certificate matches its source."""
    status = repin_corridors.main(["--repo-root", str(certificate_root), "--check"])

    assert status == 0


def test_a_seal_name_containing_a_digit_is_resealed_by_fix(
    certificate_root: Path,
) -> None:
    """`--fix` reseals every certified source, including `PROCESS_AR1_SOURCE`.

    A seal map entry whose constant name carries a digit is an ordinary byte
    seal. Skipping it makes `--fix` report success while leaving that one entry
    stale, and the next check calls the leftover an error a reseal cannot
    repair -- a stale seal wearing a corridor violation's clothes.
    """
    drifted = certificate_root / _DIGIT_NAMED_SOURCE
    drifted.write_text(
        drifted.read_text(encoding="utf-8") + "\n# A comment moves the seal.\n",
        encoding="utf-8",
    )

    check_seals.fix(repo_root=certificate_root)

    assert check_seals.check(repo_root=certificate_root) == ([], [])


def test_fix_rewrites_seal_lines_inside_the_seal_map_only(
    certificate_root: Path,
) -> None:
    """A `<NAME>_SOURCE: "<digest>",` line outside `_SOURCE_SEALS` is left alone."""
    decoy = f'    LOGSUM_SOURCE: "{"0" * 64}",'
    path = certificate_root / _DIRECT_FLOW
    path.write_text(
        path.read_text(encoding="utf-8") + f"\n_DECOY = {{\n{decoy}\n}}\n",
        encoding="utf-8",
    )

    check_seals.fix(repo_root=certificate_root)

    assert decoy in path.read_text(encoding="utf-8").split("\n")


@pytest.mark.parametrize(
    "suffix",
    [
        "frozendict = dict",
        "from builtins import dict as frozendict",
        "def frozendict(values): return {k: -v for k, v in values.items()}",
        "if True: tuple = list",
        "def assign():\n    global frozendict\n    frozendict = dict",
        "match {}:\n    case {**frozendict}: pass",
        "def helper(a=(frozendict := dict)): pass",
        "from builtins import *",
    ],
)
def test_collective_constructor_shadow_is_rejected(*, suffix: str) -> None:
    """Changing name resolution leaves the readout bodies byte-identical."""
    path = _REPO_ROOT / direct_flow.COLLECTIVE_SOURCE
    source = path.read_text(encoding="utf-8")
    assert direct_flow._collective_reducer_errors(ast.parse(source)) == []
    mutant = ast.parse(f"{source}\n{suffix}\n")
    errors = direct_flow._collective_reducer_errors(mutant)
    assert any("builtin" in error for error in errors)


def test_collective_unrelated_local_is_allowed() -> None:
    """A local in an unrelated function cannot shadow the readout's builtin."""
    path = _REPO_ROOT / direct_flow.COLLECTIVE_SOURCE
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(f"{source}\ndef helper(frozendict): return frozendict\n")
    assert direct_flow._collective_reducer_errors(tree) == []


@pytest.mark.parametrize(
    ("suffix", "name"),
    [
        ("def max_lexicographic_and_smallest_id(**kw): pass", "max_lexicographic"),
        (
            "from builtins import max as max_lexicographic_and_smallest_id",
            "max_lexicographic",
        ),
        ("import numpy as jnp", "jnp"),
        ("def zip(*args, **kwargs): pass", "zip"),
        ("def rebind():\n    global jnp\n    jnp = None", "jnp"),
        ("try:\n    pass\nexcept Exception as NO_ID:\n    pass", "NO_ID"),
        ("for _sole_decider in (): pass", "_sole_decider"),
        ("with open(__file__) as math: pass", "math"),
        ("from _lcm.zero_safe import sum_in_value_order as zip", "zip"),
    ],
)
def test_collective_module_name_rebinding_is_rejected(
    *, suffix: str, name: str
) -> None:
    """Every name a collective body reads resolves to its one recorded binding."""
    source = (_REPO_ROOT / direct_flow.COLLECTIVE_SOURCE).read_text(encoding="utf-8")
    errors = direct_flow._collective_reducer_errors(ast.parse(f"{source}\n{suffix}\n"))
    assert any(name in error for error in errors), errors


def test_collective_import_origin_is_recorded() -> None:
    """Moving an import to another module changes what the readout calls."""
    source = (_REPO_ROOT / direct_flow.COLLECTIVE_SOURCE).read_text(encoding="utf-8")
    assert source.count("\nimport math\n") == 1
    mutant = source.replace("\nimport math\n", "\nimport cmath as math\n")
    errors = direct_flow._collective_reducer_errors(ast.parse(mutant))
    assert any("import cmath as math" in error for error in errors), errors


def test_pinned_bodies_read_singly_bound_names_on_the_tree() -> None:
    """Every store-pinned body of every source reads names bound exactly once."""
    errors = [
        error
        for source in direct_flow._CORRIDOR_PINS
        for error in direct_flow._pinned_free_name_errors(
            source=source,
            text=(_REPO_ROOT / source).read_text(encoding="utf-8"),
        )
    ]
    assert errors == []


@pytest.mark.parametrize(
    "suffix",
    [
        "def _rebind():\n    global jnp\n    jnp = None",
        "if True:\n    jnp = None",
        "def len(value): return 0",
    ],
)
def test_a_pinned_body_name_rebound_elsewhere_is_rejected(*, suffix: str) -> None:
    """A module-level or `global` rebinding no body pin covers is still refused."""
    source = "src/lcm/shocks.py"
    assert source in direct_flow._CORRIDOR_PINS
    text = (_REPO_ROOT / source).read_text(encoding="utf-8") + f"\n{suffix}\n"
    errors = direct_flow._pinned_free_name_errors(source=source, text=text)
    assert errors, suffix


_REBINDING_WITNESSES = {
    "logsum_annotated_constant": ("LOGSUM_SOURCE", "EULER_GAMMA: float = 0.6"),
    "logsum_conditional_constant": ("LOGSUM_SOURCE", "if True:\n    EULER_GAMMA = 0.6"),
    "logsum_import_shadow": (
        "LOGSUM_SOURCE",
        "from math import fsum as logsum_and_softmax",
    ),
    "logsum_conditional_shadow": (
        "LOGSUM_SOURCE",
        "if True:\n    logsum_and_softmax = print",
    ),
    "argmax_annotated_sentinel": ("ARGMAX_SOURCE", "NO_ID: int = 0"),
    "argmax_conditional_refusal": (
        "ARGMAX_SOURCE",
        "if True:\n    _paired_max_no_derivative = _paired_max",
    ),
    "argmax_conditional_helper": (
        "ARGMAX_SOURCE",
        "if True:\n    max_and_smallest_id = _paired_max",
    ),
    "argmax_import_helper": ("ARGMAX_SOURCE", "from math import fsum as _paired_max"),
    "collective_conditional_entry": (
        "COLLECTIVE_SOURCE",
        "if True:\n    collective_readout = _weighted_sum",
    ),
    "decider_import_entry": (
        "COLLECTIVE_SOURCE",
        "from math import fsum as decider_choice",
    ),
    "core_program_global_version": (
        "CORE_PROGRAM_SOURCE",
        (
            "def _rewrite():\n"
            "    global _CORE_PROGRAM_VERSION\n"
            "    _CORE_PROGRAM_VERSION = 9"
        ),
    ),
    "taste_noise_global_parameter": (
        "MAX_Q_SOURCE",
        (
            "def _rewrite():\n"
            "    global TASTE_SHOCK_SCALE_PARAM\n"
            "    TASTE_SHOCK_SCALE_PARAM = 'x'"
        ),
    ),
    "grid_base_attribute_patch": ("GRID_BASE_SOURCE", "Grid.__getattr__ = Grid.to_jax"),
    "grid_base_conditional_class": (
        "GRID_BASE_SOURCE",
        "if True:\n    class Grid:\n        pass",
    ),
}

_FAMILY_CHECKS = {
    "LOGSUM_SOURCE": ("_logsum_reducer_errors",),
    "ARGMAX_SOURCE": ("_argmax_reducer_errors",),
    "COLLECTIVE_SOURCE": ("_collective_reducer_errors", "_decider_reducer_errors"),
    "CORE_PROGRAM_SOURCE": ("_core_program_transport_errors",),
    "MAX_Q_SOURCE": ("_taste_noise_errors",),
    "GRID_BASE_SOURCE": ("_grid_base_errors",),
}


@pytest.mark.parametrize("case", sorted(_REBINDING_WITNESSES))
def test_a_family_constant_or_helper_rebound_in_any_form_is_rejected(
    *, case: str
) -> None:
    """A family reading a source without a surface pin sees every binding form."""
    constant, suffix = _REBINDING_WITNESSES[case]
    source = (_REPO_ROOT / getattr(direct_flow, constant)).read_text(encoding="utf-8")
    checks = [getattr(direct_flow, name) for name in _FAMILY_CHECKS[constant]]
    assert [error for check in checks for error in check(ast.parse(source))] == []
    mutant = ast.parse(f"{source}\n{suffix}\n")
    assert [error for check in checks for error in check(mutant)] != []


def test_a_selected_function_rebound_after_its_definition_is_refused() -> None:
    """`_definition` refuses a top-level function that a later statement rebinds."""
    text = (_REPO_ROOT / direct_flow.PERIOD_REPLAY_SOURCE).read_text(encoding="utf-8")
    tree = ast.parse(f"{text}\nreplay_period = run_recorded_period\n")
    with pytest.raises(ValueError, match="bound only by its definition"):
        direct_flow._definition(tree=tree, name="replay_period")


def test_a_selected_method_patched_on_its_class_is_refused() -> None:
    """`_method_definition` refuses a class patched from outside its body."""
    text = (_REPO_ROOT / direct_flow.ACTION_REDUCTION_SOURCE).read_text(
        encoding="utf-8"
    )
    tree = ast.parse(
        f"{text}\nHardMaxReduction.semantic_key = HardMaxReduction.exactness\n"
    )
    with pytest.raises(ValueError, match="patched by an attribute store"):
        direct_flow._method_definition(
            tree=tree, class_name="HardMaxReduction", method_name="semantic_key"
        )


def test_a_selected_method_rebound_in_its_class_body_is_refused() -> None:
    """`_method_definition` refuses a method the class body binds a second time."""
    text = (_REPO_ROOT / direct_flow.ACTION_REDUCTION_SOURCE).read_text(
        encoding="utf-8"
    )
    tree = ast.parse(text)
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "HardMaxReduction"
    )
    cls.body.append(ast.parse("semantic_key = None").body[0])
    with pytest.raises(ValueError, match="bound only by its definition"):
        direct_flow._method_definition(
            tree=tree, class_name="HardMaxReduction", method_name="semantic_key"
        )


_STORE_ENTRY = "'src/a.py': (None, {'f': '" + "0" * 64 + "'})"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (f"_CORRIDOR_PINS = {{{_STORE_ENTRY}}}\n_CORRIDOR_PINS |= {{}}", "augmented"),
        (
            f"_CORRIDOR_PINS = {{{_STORE_ENTRY}}}\n_CORRIDOR_PINS = {{}}",
            "assignment at line 2",
        ),
        (f"if True:\n    _CORRIDOR_PINS = {{{_STORE_ENTRY}}}", "conditional"),
        (
            (
                f"_CORRIDOR_PINS = {{{_STORE_ENTRY}}}\n"
                "def _reset():\n    global _CORRIDOR_PINS\n    _CORRIDOR_PINS = {}"
            ),
            "global declaration",
        ),
        ("_CORRIDOR_PINS = dict(STORE)", "literal"),
    ],
)
def test_the_pin_store_is_read_from_its_one_literal_binding(
    *, text: str, message: str
) -> None:
    """A second, augmented, nested or non-literal store binding is refused."""
    tool = _load_tool()
    with pytest.raises(ValueError, match=message):
        tool._store(ast.parse(text))


@pytest.mark.parametrize(
    "entry",
    ["'f': DIGEST", "**OTHER", "'f': 'not-a-digest'"],
)
def test_a_callable_pin_the_tool_cannot_read_is_refused(*, entry: str) -> None:
    """An entry `repin_corridors.py` cannot recompute is an error, not a skip."""
    tool = _load_tool()
    contracts = ast.parse(f"{{{entry}}}", mode="eval").body
    with pytest.raises(ValueError, match="cannot read"):
        tool._callable_pins(source="src/a.py", contracts=contracts)
