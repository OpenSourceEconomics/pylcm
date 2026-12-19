#!/usr/bin/env python3
"""Check that both candidate-certificate seal files match the tree, or repair them.

It also checks the file digests the regime finder pins beside each native class
source in `current_api_contract.py`. These are byte digests, because the finder
compares the file bytes at run time, so a comment edit in such a file makes them
stale too; `--fix` updates a stale one when the class source itself is unchanged.

The certificate seals every certified source twice: the generated inventory
`sources.json` and the `_SOURCE_SEALS` map in `direct_flow.py`; `--fix` rewrites both.
A seal is the digest of the file's code (`generate_sources.sha256_code`), so
comments, docstrings and layout leave it unchanged. A code edit in a certified
source leaves both stale, and the certificate tests then fail on every CI
platform. This check takes a few seconds, so it runs as a pre-commit hook on any
change under `src/` or to the certificate files.

Exit codes:

- `0` ⇒ both files agree with the tree
- `1` ⇒ a seal drifted: code in a certified source changed. Each offending source
  is printed with its expected and actual digest; look at the diff, then `--fix`
  regenerates the inventory (keeping each profile's hand-set exclusions) and
  rewrites the seal map
- `2` ⇒ the direct-flow verifier reports an error that is not a seal: a statement
  or declaration check failed, and a reseal cannot repair it
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import re
import sys
import uuid
from pathlib import Path
from types import ModuleType
from typing import cast

try:
    from generate_sources import (
        INVENTORY_PATH,
        build_inventory,
        canonical_json,
        sha256_code,
    )
    from module_bindings import binding_statements, single_assignment
except ModuleNotFoundError:  # Imported as tests.candidate_certificate.check_seals.
    from tests.candidate_certificate.generate_sources import (
        INVENTORY_PATH,
        build_inventory,
        canonical_json,
        sha256_code,
    )
    from tests.candidate_certificate.module_bindings import (
        binding_statements,
        single_assignment,
    )

DIRECT_FLOW_PATH = "tests/candidate_certificate/direct_flow.py"
_SEAL_MISMATCH = re.compile(r"^(?P<path>[^:]+): source seal mismatch: ")


def _load_direct_flow(*, root: Path, text: str | None = None) -> ModuleType:
    """Load the seal map and verifier from the tree under check, not this script's.

    The map is read fresh on every call, so a check after `--fix` sees the rewritten
    digests, and a tree other than this checkout is verified against its own map.
    """
    path = (root / DIRECT_FLOW_PATH).resolve()
    name = "_certificate_direct_flow_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    missing = object()
    previous = sys.modules.get(name, missing)
    sys.modules[name] = module
    completed = False
    try:
        if text is None:
            text = path.read_text(encoding="utf-8")
        code = compile(text, str(path), "exec", dont_inherit=True)
        exec(code, vars(module))  # noqa: S102 - Execute the checked source without a bytecode cache.
        if Path(cast("str", module.__file__)).resolve() != path:
            raise ImportError(f"loaded verifier origin differs from {path}")
        completed = True
        return module
    finally:
        if not completed:
            if previous is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = cast("ModuleType", previous)


def _read_source_seals(*, root: Path) -> tuple[str, ast.Dict]:
    """Require one explicit store before checking or rewriting any file."""
    original = (root / DIRECT_FLOW_PATH).read_text(encoding="utf-8")
    store = single_assignment(
        tree=ast.parse(original), name="_SOURCE_SEALS", path=DIRECT_FLOW_PATH
    )
    if not isinstance(store, ast.Dict) or not store.keys:
        raise ValueError("_SOURCE_SEALS must be one explicit nonempty dictionary")
    return original, store


def check(*, repo_root: Path) -> tuple[list[str], list[str]]:
    """Return the seal mismatches and every other verifier error, as messages."""
    root = repo_root.resolve()
    try:
        original, _store = _read_source_seals(root=root)
    except (OSError, SyntaxError, ValueError) as error:
        return [], [str(error)]
    direct_flow = _load_direct_flow(root=root, text=original)
    seal_errors: list[str] = []
    other_errors: list[str] = []

    inventory_path = root / INVENTORY_PATH
    generated = build_inventory(root)
    try:
        committed = json.loads(inventory_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        committed = None
        seal_errors.append(f"{INVENTORY_PATH}: unreadable: {error}")
    if committed is not None and committed != generated:
        committed_digests = {
            item["path"]: item["sha256"] for item in committed.get("sources", [])
        }
        for item in generated["sources"]:
            expected = committed_digests.get(item["path"])
            if expected != item["sha256"]:
                seal_errors.append(
                    f"{item['path']}: inventory seal mismatch: expected {expected}, "
                    f"got {item['sha256']}"
                )
        if not seal_errors:
            seal_errors.append(
                f"{INVENTORY_PATH}: differs from the generated inventory"
            )

    result = direct_flow.verify_direct_candidate_flow(repo_root=root)
    for error in result["errors"]:
        (seal_errors if _SEAL_MISMATCH.match(error) else other_errors).append(error)
    pin_errors, unrepairable, _replacements = check_authority_pins(repo_root=root)
    return seal_errors + pin_errors, other_errors + unrepairable


CONTRACT_PATH = "src/_lcm_regime_finder/current_api_contract.py"
type _Pinned = str | tuple[_Pinned, ...]


def _pinned_value(*, node: ast.expr, tree: ast.Module) -> _Pinned:
    """Evaluate a pin literal: a string, a tuple of pins, or a module constant.

    A constant must be bound once, by a plain module-level assignment.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Tuple):
        return tuple(_pinned_value(node=item, tree=tree) for item in node.elts)
    if isinstance(node, ast.Name):
        value = single_assignment(tree=tree, name=node.id, path=CONTRACT_PATH)
        return _pinned_value(node=value, tree=tree)
    raise ValueError(f"{CONTRACT_PATH}: an authority pin is not a literal")


def _authority_table(tree: ast.Module) -> ast.Dict:
    """Return the dict literal of the one `_AUTHORITIES = frozendict({...})`.

    Every other binding form, an empty table and a constructor other than the
    builtin `frozendict` are refused.
    """
    value = single_assignment(tree=tree, name="_AUTHORITIES", path=CONTRACT_PATH)
    if "frozendict" in binding_statements(tree=tree):
        raise ValueError(f"{CONTRACT_PATH}: `frozendict` is rebound in the module")
    if not (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id == "frozendict"
        and len(value.args) == 1
        and not value.keywords
        and isinstance(value.args[0], ast.Dict)
    ):
        raise ValueError(
            f"{CONTRACT_PATH}: `_AUTHORITIES` must be one frozendict({{...}}) literal"
        )
    table = value.args[0]
    if not table.keys:
        raise ValueError(f"{CONTRACT_PATH}: the authority table is empty")
    return table


def _authority_pins(*, text: str) -> dict[str, _Pinned]:
    """Read `_AUTHORITIES` without importing the regime finder."""
    tree = ast.parse(text)
    table = _authority_table(tree)
    pins: dict[str, _Pinned] = {}
    for key, item in zip(table.keys, table.values, strict=True):
        if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
            raise ValueError(f"{CONTRACT_PATH}: an authority name is not a string")
        if key.value in pins:
            raise ValueError(f"{CONTRACT_PATH}: duplicate authority {key.value}")
        pins[key.value] = _pinned_value(node=item, tree=tree)
    return pins


def _class_digests(*, root: Path, name: str) -> tuple[str, str] | None:
    """The digests `inspect_authority` takes: class source and its whole file."""
    parts = name.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        path = (root / "src").joinpath(*parts[:cut]).with_suffix(".py")
        if path.is_file():
            break
    else:
        return None
    data = path.read_bytes().replace(b"\r\n", b"\n")
    text = data.decode("utf-8")
    body = ast.parse(text).body
    node: ast.ClassDef | None = None
    for part in parts[cut:]:
        node = next(
            (n for n in body if isinstance(n, ast.ClassDef) and n.name == part), None
        )
        if node is None:
            return None
        body = node.body
    if node is None or node.end_lineno is None:
        return None
    start = min([node.lineno, *(item.lineno for item in node.decorator_list)])
    source = "".join(text.splitlines(keepends=True)[start - 1 : node.end_lineno])
    return (
        hashlib.sha256(source.strip().encode()).hexdigest(),
        hashlib.sha256(data).hexdigest(),
    )


def check_authority_pins(
    *, repo_root: Path
) -> tuple[list[str], list[str], dict[str, str]]:
    """Check the regime finder's class authority pins against the tree.

    Return the file-pin mismatches, the errors a reseal cannot repair, and the
    replacements `--fix` applies: a stale file digest, pinned alone beside an
    unchanged class source, becomes the file's current digest.
    """
    root = repo_root.resolve()
    seal_errors: list[str] = []
    other_errors: list[str] = []
    replacements: dict[str, str] = {}
    try:
        pins = _authority_pins(text=(root / CONTRACT_PATH).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError) as error:
        return [], [str(error)], {}
    for name in sorted(pins):
        entry = pins[name]
        variants = (entry,) if isinstance(entry[0], str) else entry
        digests = _class_digests(root=root, name=name)
        if digests is None:
            other_errors.append(f"{CONTRACT_PATH}: {name}: no such class in the tree")
            continue
        source, file = digests
        matching = [variant for variant in variants if variant[0] == source]
        if not matching:
            other_errors.append(
                f"{CONTRACT_PATH}: {name}: class source changed to {source}; "
                "review its native contract and repin it by hand"
            )
            continue
        if any(file in variant[1] for variant in matching):
            continue
        seal_errors.append(
            f"{CONTRACT_PATH}: authority file pin mismatch for {name}: "
            f"expected one of {sorted(matching[0][1])}, got {file}"
        )
        pinned = matching[0][1]
        if len(matching) == 1 and len(pinned) == 1:
            stale = pinned[0]
            if not isinstance(stale, str):
                msg = f"{CONTRACT_PATH}: {name}: a file pin is not a digest"
                raise TypeError(msg)
            replacements[stale] = file
        else:
            other_errors.append(
                f"{CONTRACT_PATH}: {name}: several file pins; add {file} by hand"
            )
    return seal_errors, other_errors, replacements


def _source_seal_key(
    *, key: ast.expr | None, direct_flow: ModuleType
) -> tuple[str, str]:
    """Resolve the store's declared source names and literal repository paths."""
    if isinstance(key, ast.Name):
        source = getattr(direct_flow, key.id)
        if not isinstance(source, str):
            raise ValueError("A source seal name must identify one repository path")
        return source, key.id
    if isinstance(key, ast.Constant) and isinstance(key.value, str):
        return key.value, json.dumps(key.value)
    raise ValueError("Source seals require declared names or literal paths")


def _with_current_source_seals(
    *, original: str, store: ast.Dict, direct_flow: ModuleType, root: Path
) -> str:
    """Refresh every stored code seal and add each explicitly certified source."""
    entries = [_source_seal_key(key=key, direct_flow=direct_flow) for key in store.keys]
    present = {source for source, _key in entries}
    entries.extend(
        (source, json.dumps(source))
        for source in direct_flow._CERTIFIED_CORRIDOR_SOURCES
        if source not in present
    )
    replacement = (
        "{\n"
        + "".join(
            f'    {key}: "{sha256_code(root / source)}",\n' for source, key in entries
        )
        + "}"
    )
    lines = original.splitlines(keepends=True)
    start = sum(map(len, lines[: store.lineno - 1])) + store.col_offset
    if store.end_lineno is None or store.end_col_offset is None:
        raise ValueError("The source seal store has no complete AST span")
    end = sum(map(len, lines[: store.end_lineno - 1])) + store.end_col_offset
    return original[:start] + replacement + original[end:]


def fix(*, repo_root: Path) -> list[str]:
    """Regenerate the inventory and rewrite the seal map; return the rewritten files."""
    root = repo_root.resolve()
    original, store = _read_source_seals(root=root)
    direct_flow = _load_direct_flow(root=root, text=original)
    seal_map_path = root / DIRECT_FLOW_PATH
    updated = _with_current_source_seals(
        original=original, store=store, direct_flow=direct_flow, root=root
    )
    rewritten: list[str] = [CONTRACT_PATH] if fix_authority_pins(repo_root=root) else []

    inventory_path = root / INVENTORY_PATH
    inventory = canonical_json(build_inventory(root))
    if inventory_path.read_text(encoding="utf-8") != inventory:
        inventory_path.write_text(inventory, encoding="utf-8")
        rewritten.append(INVENTORY_PATH)

    if updated != original:
        seal_map_path.write_text(updated, encoding="utf-8")
        rewritten.append(DIRECT_FLOW_PATH)

    return rewritten


def _table_literals(*, node: ast.expr, tree: ast.Module) -> list[ast.Constant]:
    """The string literals a pin is read from, through its named constants."""
    if isinstance(node, ast.Constant):
        return [node]
    if isinstance(node, ast.Tuple):
        return [
            literal
            for item in node.elts
            for literal in _table_literals(node=item, tree=tree)
        ]
    if isinstance(node, ast.Name):
        value = single_assignment(tree=tree, name=node.id, path=CONTRACT_PATH)
        return _table_literals(node=value, tree=tree)
    raise ValueError(f"{CONTRACT_PATH}: an authority pin is not a literal")


def fix_authority_pins(*, repo_root: Path) -> bool:
    """Replace each stale authority file digest; return whether the file changed.

    A digest is replaced only where the table reads it. A stale digest that
    also stands anywhere else in the file pins something else, so the run is
    refused before anything is written.
    """
    root = repo_root.resolve()
    _pin_errors, _unrepairable, replacements = check_authority_pins(repo_root=root)
    if not replacements:
        return False
    contract_path = root / CONTRACT_PATH
    contract = contract_path.read_text(encoding="utf-8")
    tree = ast.parse(contract)
    read = {
        id(literal)
        for item in _authority_table(tree).values
        for literal in _table_literals(node=item, tree=tree)
    }
    for stale in sorted(replacements):
        outside = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and node.value == stale
            and id(node) not in read
        ]
        if outside:
            raise ValueError(
                f"{CONTRACT_PATH}: stale digest {stale} also stands outside the "
                f"authority table, at lines {outside}; repin it by hand"
            )
    for stale in sorted(replacements):
        contract = contract.replace(f"'{stale}'", f"'{replacements[stale]}'")
    contract_path.write_text(contract, encoding="utf-8")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="repository root (default: derived from this script's location)",
    )
    parser.add_argument(
        "--fix",
        action="store_true",
        help="regenerate the inventory and rewrite the seal map, then re-check",
    )
    args = parser.parse_args()

    if args.fix:
        try:
            rewritten = fix(repo_root=args.repo_root)
        except ValueError as error:
            print(f"refusing to fix: {error}")
            return 2
        for path in rewritten:
            print(f"rewrote {path}")

    seal_errors, other_errors = check(repo_root=args.repo_root)
    if not seal_errors and not other_errors:
        print("candidate certificate seals match the tree")
        return 0
    for error in seal_errors + other_errors:
        print(error)
    if seal_errors:
        print(
            "\nA certified source changed. Reseal both files with\n"
            "    pixi run python tests/candidate_certificate/check_seals.py --fix\n"
            "and stage the rewritten inventory and seal map."
        )
        return 1
    print(
        "\nThe direct-flow verifier reports an error a reseal cannot repair: a "
        "statement or declaration check of the analysis failed.\n"
        "Read the message: either the changed code breaks what the check proves, "
        "or the check's reviewed\n"
        "statement shape or declaration needs a reviewed edit in direct_flow.py.\n"
        "See docs/development/certification.md. Never widen a check to make "
        "a changed route green."
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
