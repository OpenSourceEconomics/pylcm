#!/usr/bin/env python3
"""Generate the candidate certificate's exact source inventory from its AST.

The inventory lists each certified source once, under `sources`. Each profile in
`derived_policy.profiles` references that list by name and carries one explicit
override slot, `exclude_sources`; `profile_sources` resolves the effective set of
every profile.
"""

import argparse
import ast
import hashlib
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TypedDict

type SourceRecord = dict[str, str]
type SourcePath = str
type ProfileName = str


class ProfileEntry(TypedDict, total=False):
    inventory: str
    exclude_sources: list[SourcePath]


class DerivedPolicy(TypedDict):
    profiles: dict[ProfileName, ProfileEntry]


class Inventory(TypedDict, total=False):
    schema_version: str
    certificate: str
    generation_rule: str
    sources: list[SourceRecord]
    source_inventory_sha256: str
    derived_policy: DerivedPolicy


CERTIFICATE_PATH = "tests/test_grid_search_candidate_certificate.py"
INVENTORY_PATH = "tests/candidate_certificate/sources.json"
REQUIRED_PROFILES = ("fast", "certified")
SCHEMA_VERSION = "2"
# The top-level key holding the canonical source list every profile references.
INVENTORY_KEY = "sources"


def sha256_file(path: Path) -> str:
    """Hash UTF-8 text with checkout-independent LF newlines."""
    canonical = path.read_text(encoding="utf-8").encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class UnsealableSourceError(ValueError):
    """A certified source that does not parse has no code to seal."""


type _WithBody = ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef


def body_without_docstring(node: _WithBody) -> list[ast.stmt]:
    """Return the statements of a module, class or function, without its docstring."""
    body = list(node.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body.pop(0)
    return body


def ast_key(node: ast.AST) -> str:
    """Return a location-independent structural representation."""
    return ast.dump(node, annotate_fields=True, include_attributes=False)


def sha256_code(path: Path) -> str:
    """Hash a Python source's code: its parsed module without any docstring.

    Comments, docstrings and layout leave the digest unchanged; any code edit
    anywhere in the file changes it.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError as error:
        msg = f"{path}: cannot seal a source that does not parse: {error}"
        raise UnsealableSourceError(msg) from error
    return code_seal(tree)


def _docstring_owners(node: ast.AST) -> Iterator[_WithBody]:
    """Yield the module, classes and functions; only statements can contain them."""
    if isinstance(
        node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    ):
        yield node
    for field in ("body", "orelse", "finalbody", "handlers", "cases"):
        for child in getattr(node, field, ()):
            if isinstance(child, (ast.stmt, ast.excepthandler, ast.match_case)):
                yield from _docstring_owners(child)


def code_seal(tree: ast.Module) -> str:
    """Hash a parsed module without its docstrings, leaving the tree as it was.

    The verifier parses each certified source once and reads the same tree for
    its checks, some of which look at docstrings.
    """
    bodies = [(node, node.body) for node in _docstring_owners(tree)]
    for node, _ in bodies:
        node.body = body_without_docstring(node)
    try:
        return hashlib.sha256(ast_key(tree).encode("utf-8")).hexdigest()
    finally:
        for node, body in bodies:
            node.body = body


def _call_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def derive_source_paths(certificate: Path) -> tuple[str, ...]:
    """Derive unique repo-relative sources from literal ``_parse`` obligations."""
    tree = ast.parse(certificate.read_text(encoding="utf-8"), filename=str(certificate))
    paths: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _call_name(node.func) != "_parse":
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant):
            continue
        value = node.args[0].value
        if isinstance(value, str):
            paths.append(Path(value).as_posix())
    unique = tuple(sorted(set(paths)))
    if not unique:
        raise ValueError("certificate contains no literal _parse source obligations")
    return unique


def inventory_digest(sources: list[dict[str, str]]) -> str:
    """Hash the canonical ordered source-record representation."""
    payload = json.dumps(sources, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def profile_sources(payload: Inventory) -> dict[str, list[SourceRecord]]:
    """Resolve each required profile's candidate sources from the one inventory.

    A profile entry is `{"inventory": "sources", "exclude_sources": [...]}`: it
    references the canonical list by name and drops the paths its override slot
    names. An override naming a path absent from the inventory, or naming one
    twice, is refused rather than ignored.
    """
    version = payload.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ValueError(
            f"inventory schema_version {version!r} is not {SCHEMA_VERSION!r}; "
            "regenerate it with generate_sources.py --write"
        )
    sources = payload.get(INVENTORY_KEY)
    if not isinstance(sources, list):
        raise ValueError(f"inventory has no {INVENTORY_KEY!r} list")
    policy = payload.get("derived_policy")
    profiles = policy.get("profiles") if isinstance(policy, dict) else None
    if not isinstance(profiles, dict):
        raise ValueError("inventory has no derived_policy profiles object")
    paths = [item.get("path") for item in sources]
    resolved: dict[str, list[dict[str, str]]] = {}
    for profile in REQUIRED_PROFILES:
        entry = profiles.get(profile)
        if not isinstance(entry, dict):
            raise ValueError(f"inventory has no derived policy profile {profile!r}")
        reference = entry.get("inventory")
        if reference != INVENTORY_KEY:
            raise ValueError(
                f"profile {profile!r} references {reference!r}, not {INVENTORY_KEY!r}"
            )
        excluded = entry.get("exclude_sources")
        if not isinstance(excluded, list) or not all(
            isinstance(path, str) for path in excluded
        ):
            raise ValueError(f"profile {profile!r} exclude_sources is not a path list")
        repeated = sorted({path for path in excluded if excluded.count(path) > 1})
        unknown = sorted(set(excluded) - set(paths))
        if repeated or unknown:
            raise ValueError(
                f"profile {profile!r} exclude_sources names paths twice {repeated} "
                f"or outside the inventory {unknown}"
            )
        resolved[profile] = [item for item in sources if item["path"] not in excluded]
    return resolved


def _committed_overrides(root: Path) -> dict[str, list[str]]:
    """Read each profile's hand-set exclusions from the committed inventory.

    The override slot is the one hand-maintained part of the inventory, so
    regeneration carries it forward. A missing or unreadable inventory has no
    overrides; one in another schema is refused.
    """
    try:
        committed = json.loads((root / INVENTORY_PATH).read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return {}
    if not isinstance(committed, dict):
        return {}
    version = committed.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ValueError(
            f"inventory schema_version {version!r} is not {SCHEMA_VERSION!r}"
        )
    profiles = committed["derived_policy"]["profiles"]
    return {
        profile: list(entry.get("exclude_sources", []))
        for profile, entry in profiles.items()
    }


def build_inventory(repo_root: Path) -> Inventory:
    """Build the canonical inventory from certificate obligations and source code."""
    root = repo_root.resolve()
    certificate = root / CERTIFICATE_PATH
    sources = [
        {"path": relative, "sha256": sha256_code(root / relative)}
        for relative in derive_source_paths(certificate)
    ]
    overrides = _committed_overrides(root)
    return {
        "schema_version": SCHEMA_VERSION,
        "certificate": CERTIFICATE_PATH,
        "generation_rule": (
            "unique sorted literal _parse(<repo-relative path>) call arguments "
            "in the certificate AST"
        ),
        INVENTORY_KEY: sources,
        "source_inventory_sha256": inventory_digest(sources),
        "derived_policy": {
            "profiles": {
                profile: {
                    "inventory": INVENTORY_KEY,
                    "exclude_sources": overrides.get(profile, []),
                }
                for profile in REQUIRED_PROFILES
            }
        },
    }


def canonical_json[PayloadValue](payload: Mapping[str, PayloadValue]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    root = args.repo_root.resolve()
    generated = build_inventory(root)
    inventory_path = root / INVENTORY_PATH

    if args.write:
        inventory_path.parent.mkdir(parents=True, exist_ok=True)
        inventory_path.write_text(canonical_json(generated), encoding="utf-8")

    if args.check:
        try:
            committed = json.loads(inventory_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            result = {
                "schema_version": "1",
                "result": "fail",
                "inventory": INVENTORY_PATH,
                "error": str(error),
            }
            print(canonical_json(result), end="")
            return 1
        matches = committed == generated
        result = {
            "schema_version": "1",
            "result": "pass" if matches else "fail",
            "inventory": INVENTORY_PATH,
            "certificate": CERTIFICATE_PATH,
            "derived_source_paths": [item["path"] for item in generated["sources"]],
            "source_inventory_sha256": generated["source_inventory_sha256"],
            "matches_generated_inventory": matches,
        }
        print(canonical_json(result), end="")
        return 0 if matches else 1

    rendered = canonical_json(generated)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
