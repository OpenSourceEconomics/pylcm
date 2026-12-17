#!/usr/bin/env python3
"""Re-anchor the certificate's AST corridor pins to a reviewed source edit.

`check_seals.py --fix` repairs the two *byte* seals — the generated inventory and
`_SOURCE_SEALS`. It cannot repair the semantic pins in `direct_flow.py`: the
per-callable AST digests and the per-module transport surfaces. Those are what
exit code 2 reports, and this tool is the named next step for them.

Every pin stands once, in the `_CORRIDOR_PINS` store of `direct_flow.py`, keyed
by the certified source it describes; the certificate families select their
subsets from that store by name. The contract is narrow on purpose: only pins
owned by the sources named on the command line are rewritten, each at its own
entry in the store.

- a pin owned by a source that was **not** named must still match the tree; if
  one drifted, an unintended edit reached a certified source and the run is
  refused without writing anything;
- a name stored twice with *different* digests is refused rather than guessed
  at;
- field tuples, enum bodies, binding counts and `expected_imports` entries are
  reviewable prose, so they are never rewritten. A remaining verifier error is
  reported by name for a hand edit.

Digests are recomputed with `direct_flow.py`'s own helpers, never with a local
reimplementation, so a change to how the certificate hashes a callable cannot
silently disagree with how this tool re-pins it.

A pin is identified by its source and name; the line it stands on is read
afresh on every run, because line numbers in `direct_flow.py` move whenever a
seal is added.

Exit codes:

- `0` ⇒ nothing to do, or (without `--check`) the named sources' pins were
  rewritten
- `1` ⇒ drift outside the named sources, an ambiguous pin, or — under `--check`
  — drift the named sources own
"""

import argparse
import ast
import importlib.util
import sys
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import cast

try:
    from module_bindings import single_assignment
except ModuleNotFoundError:  # Imported as tests.candidate_certificate.repin_corridors.
    from tests.candidate_certificate.module_bindings import single_assignment

type SourcePath = str


DIRECT_FLOW_PATH = "tests/candidate_certificate/direct_flow.py"
_DIGEST_LENGTH = 64
_STORE = "_CORRIDOR_PINS"


@dataclass(frozen=True)
class CorridorPin:
    """One recomputable anchor in the pin store of `direct_flow.py`."""

    source: SourcePath
    """Repository-relative path of the certified source this pin describes."""

    kind: str
    """Either `"module surface"` or `"callable"`."""

    name: str
    """Qualified callable name, or the source path for a module surface."""

    pinned: str
    """The digest literal currently written in `direct_flow.py`."""

    line: int
    """1-based line of the digest literal in `direct_flow.py`, read on this run."""

    column: int
    """0-based offset of the literal's opening quote on that line."""


@dataclass(frozen=True)
class RepinOutcome:
    """What one run found, and what it would write."""

    drifted: tuple[tuple[CorridorPin, str], ...]
    """In-scope pins whose recomputed digest differs, with the new digest."""

    foreign: tuple[tuple[CorridorPin, str], ...]
    """Out-of-scope pins that drifted; any entry refuses the run."""

    ambiguous: tuple[str, ...]
    """Messages naming pins this tool refuses to touch."""


def collect_pins(*, tree: ast.Module, module: ModuleType) -> tuple[CorridorPin, ...]:
    """Return every corridor pin in the store, attributed to its source.

    The store is `{source: (surface or None, {qualname: digest})}`; the source key
    is a module-level `*_SOURCE` constant, resolved against the loaded module
    rather than guessed.

    Args:
        tree: The parsed `direct_flow.py`.
        module: The same file, loaded.

    """
    store = _store(tree)
    pins: list[CorridorPin] = []
    for key_node, value_node in zip(store.keys, store.values, strict=True):
        source = _resolve_source_key(node=key_node, module=module)
        surface_node, inner_node = (
            value_node.elts
            if isinstance(value_node, ast.Tuple) and len(value_node.elts) == 2
            else (None, None)
        )
        if (
            source is None
            or surface_node is None
            or not isinstance(inner_node, ast.Dict)
        ):
            raise ValueError(
                f"{DIRECT_FLOW_PATH}:{value_node.lineno}: cannot read a store entry "
                "as `<source>: (<surface digest or None>, {<name>: <digest>})`"
            )
        surface = _digest_literal(surface_node)
        if surface is None and not (
            isinstance(surface_node, ast.Constant) and surface_node.value is None
        ):
            raise ValueError(
                f"{DIRECT_FLOW_PATH}:{surface_node.lineno}: cannot read the module "
                f"surface pin of {source}"
            )
        if surface is not None:
            pins.append(
                CorridorPin(
                    source=source,
                    kind="module surface",
                    name=source,
                    pinned=surface,
                    line=surface_node.lineno,
                    column=surface_node.col_offset,
                )
            )
        pins.extend(_callable_pins(source=source, contracts=inner_node))
    return tuple(pins)


def evaluate(
    *, repo_root: Path, changed_sources: frozenset[SourcePath]
) -> RepinOutcome:
    """Recompute every pin and split the drift into in-scope and out-of-scope.

    `direct_flow.py` is read once per evaluation, so the pins and the helpers
    that recompute them come from one snapshot of the file.
    """
    module = _load_direct_flow(root=repo_root)
    direct_flow_tree = ast.parse(
        (repo_root / DIRECT_FLOW_PATH).read_text(encoding="utf-8")
    )
    trees: dict[str, ast.Module] = {}
    drifted: list[tuple[CorridorPin, str]] = []
    foreign: list[tuple[CorridorPin, str]] = []
    ambiguous: list[str] = []

    for pin, conflicting in _distinct_pins(
        collect_pins(tree=direct_flow_tree, module=module)
    ):
        if conflicting:
            ambiguous.append(
                f"{pin.source}::{pin.name}: pinned to {len(conflicting)} different "
                "digests; one name must denote one fact, so re-pin it by hand"
            )
            continue
        try:
            tree = _source_tree(repo_root=repo_root, source=pin.source, cache=trees)
            recomputed = _recompute(pin=pin, tree=tree, module=module)
        except (OSError, SyntaxError, ValueError) as error:
            ambiguous.append(f"{pin.source}::{pin.name}: cannot recompute: {error}")
            continue
        if recomputed == pin.pinned:
            continue
        if pin.source in changed_sources:
            drifted.append((pin, recomputed))
        else:
            foreign.append((pin, recomputed))

    return RepinOutcome(
        drifted=tuple(drifted), foreign=tuple(foreign), ambiguous=tuple(ambiguous)
    )


def _distinct_pins(
    pins: Sequence[CorridorPin],
) -> list[tuple[CorridorPin, tuple[str, ...]]]:
    """Flag a name stored twice with two different digests.

    A dict literal can repeat a key. Two *different* digests under one name
    denote two facts, and this tool refuses them rather than picking one.
    """
    grouped: dict[tuple[str, str, str], list[CorridorPin]] = {}
    for pin in pins:
        grouped.setdefault((pin.source, pin.kind, pin.name), []).append(pin)
    collapsed: list[tuple[CorridorPin, tuple[str, ...]]] = []
    for group in grouped.values():
        values = sorted({pin.pinned for pin in group})
        collapsed.append((group[0], () if len(values) == 1 else tuple(values)))
    return collapsed


def rewrite(*, repo_root: Path, outcome: RepinOutcome) -> int:
    """Replace each drifted digest at its own store entry; return the pins rewritten.

    Two sources can pin callables with identical bodies, so one digest may stand
    under several names. Rewriting by position touches only the drifted entry.
    """
    path = repo_root / DIRECT_FLOW_PATH
    lines = path.read_text(encoding="utf-8").split("\n")
    for pin, recomputed in outcome.drifted:
        line = lines[pin.line - 1]
        start = pin.column + 1
        if line[start : start + _DIGEST_LENGTH] != pin.pinned:
            raise ValueError(
                f"{DIRECT_FLOW_PATH}:{pin.line}: expected {pin.pinned} for "
                f"{pin.source}::{pin.name}"
            )
        lines[pin.line - 1] = line[:start] + recomputed + line[start + _DIGEST_LENGTH :]
    path.write_text("\n".join(lines), encoding="utf-8")
    return len(outcome.drifted)


def format_table(outcome: RepinOutcome) -> str:
    """Render the before/after table for the pins this run rewrites."""
    if not outcome.drifted:
        return "no corridor pin owned by the named sources drifted"
    header = f"{'source':<52} {'kind':<15} {'name':<45} before -> after"
    rows = [header]
    for pin, recomputed in sorted(
        outcome.drifted, key=lambda item: (item[0].source, item[0].name)
    ):
        rows.append(
            f"{pin.source:<52} {pin.kind:<15} {pin.name:<45} "
            f"{pin.pinned[:12]}... -> {recomputed[:12]}..."
        )
    return "\n".join(rows)


def main(argv: Sequence[str] | None = None) -> int:
    """Re-pin the named sources' corridors, or report drift under `--check`."""
    args = _parser().parse_args(argv)
    repo_root = args.repo_root.resolve()
    if args.closure:
        print(format_closure(closure(repo_root=repo_root)))
        return 0
    changed_sources = frozenset(args.changed_source)

    unknown = sorted(s for s in changed_sources if not (repo_root / s).is_file())
    if unknown:
        print(f"no such source under {repo_root}: {unknown}")
        return 1

    outcome = evaluate(repo_root=repo_root, changed_sources=changed_sources)

    for message in outcome.ambiguous:
        print(f"ambiguous: {message}")
    for pin, recomputed in outcome.foreign:
        print(
            f"unnamed source drifted: {pin.source}::{pin.name} "
            f"({pin.pinned[:12]}... -> {recomputed[:12]}...)"
        )
    if outcome.ambiguous or outcome.foreign:
        print(
            "\nRefusing to write. Name every source you intended to change, or "
            "revert the unintended edit. Never widen a pin to make a changed "
            "route green."
        )
        return 1

    print(format_table(outcome))
    if args.check:
        return 1 if outcome.drifted else 0
    if outcome.drifted:
        rewritten = rewrite(repo_root=repo_root, outcome=outcome)
        print(f"\nrewrote {rewritten} corridor pin(s) in {DIRECT_FLOW_PATH}")
    _report_hand_edits(repo_root=repo_root)
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="repository root (default: derived from this script's location)",
    )
    parser.add_argument(
        "--changed-source",
        action="append",
        default=[],
        metavar="PATH",
        help=(
            "repository-relative path of a source whose edit is intended; "
            "repeat once per source. A pin owned by any other source must "
            "still match the tree."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="report drift and exit non-zero without writing",
    )
    parser.add_argument(
        "--closure",
        action="store_true",
        help=(
            "list every unpinned project function a pinned body reaches, with "
            "its size and the pinned bodies reaching it; writes nothing"
        ),
    )
    return parser


def _load_direct_flow(*, root: Path) -> ModuleType:
    """Load the verifier from the tree under repair, not from this script's."""
    path = (root / DIRECT_FLOW_PATH).resolve()
    name = "_certificate_repin_flow_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    missing = object()
    previous = sys.modules.get(name, missing)
    sys.modules[name] = module
    completed = False
    try:
        spec.loader.exec_module(module)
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


def _source_tree(
    *, repo_root: Path, source: SourcePath, cache: dict[str, ast.Module]
) -> ast.Module:
    if source not in cache:
        text = (repo_root / source).read_text(encoding="utf-8")
        cache[source] = ast.parse(text, filename=source)
    return cache[source]


def _recompute(*, pin: CorridorPin, tree: ast.Module, module: ModuleType) -> str:
    """Recompute one pin with the certificate's own hashing helpers."""
    if pin.kind == "module surface":
        return str(module._transport_module_surface(tree))
    return str(
        module._callable_ast_sha256(_pinned_node(pin=pin, tree=tree, module=module))
    )


def _pinned_node(
    *, pin: CorridorPin, tree: ast.Module, module: ModuleType
) -> ast.FunctionDef:
    """Select the definition one callable pin digests, as the certificate does."""
    if pin.source == module.DYNAMIC_BOUND_SOURCE and pin.name == "get_floor_source":
        node = module._floor_source_implementation(tree=tree)
    elif (
        pin.source == module.ASSOCIATED_SAVING_SOURCE
        and pin.name in module._ASSOCIATED_SAVING_OVERLOAD_COUNTS
    ):
        node = module._associated_saving_implementation(tree=tree, name=pin.name)
    elif (
        pin.source == module._NB_PRODUCER_SOURCE
        and pin.name in module._NB_PRODUCER_OVERLOAD_COUNTS
    ):
        node = module._nb_producer_implementation(tree=tree, name=pin.name)
    elif (
        pin.source == module._NB_PRODUCER_SOURCE
        and pin.name == "_IntervalWinnerStep.__call__"
    ):
        node = module._select_interval_winner_call(tree=tree, checker=module)
    elif (
        pin.source == "src/_lcm/egm/nbegm_query.py"
        and pin.name == "NBEGMQuery.read_choices"
    ):
        node = module._select_nbegm_query_read_choices(tree=tree, checker=module)
    elif (
        pin.source == "src/_lcm/egm/upper_envelope/segment_envelope.py"
        and pin.name == "refine_envelope_exact"
    ):
        node = module._select_refine_envelope_exact(tree=tree, checker=module)
    elif "." in pin.name:
        class_name, method_name = pin.name.split(".", maxsplit=1)
        _, node = module._method_definition(
            tree=tree, class_name=class_name, method_name=method_name
        )
    else:
        node = module._definition(tree=tree, name=pin.name)
    return node


def _digest_literal(node: ast.expr | None) -> str | None:
    """Return the SHA-256 hex string this node spells, or None."""
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        return None
    value = node.value
    if len(value) != _DIGEST_LENGTH:
        return None
    return value if all(c in "0123456789abcdef" for c in value) else None


def _store(tree: ast.Module) -> ast.Dict:
    """Return the literal dict of the one binding of the pin store."""
    value = single_assignment(
        tree=tree, name=_STORE, path=DIRECT_FLOW_PATH, allow_annotation=True
    )
    if not isinstance(value, ast.Dict):
        raise ValueError(f"{DIRECT_FLOW_PATH}: {_STORE} is not one literal dict")
    return value


def _resolve_source_key(*, node: ast.expr | None, module: ModuleType) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value if node.value.endswith(".py") else None
    if isinstance(node, ast.Name):
        value = getattr(module, node.id, None)
        return value if isinstance(value, str) and value.endswith(".py") else None
    return None


def _callable_pins(*, source: SourcePath, contracts: ast.Dict) -> list[CorridorPin]:
    pins: list[CorridorPin] = []
    for key_node, value_node in zip(contracts.keys, contracts.values, strict=True):
        digest = _digest_literal(value_node)
        if (
            not (isinstance(key_node, ast.Constant) and isinstance(key_node.value, str))
            or digest is None
        ):
            raise ValueError(
                f"{DIRECT_FLOW_PATH}:{value_node.lineno}: cannot read a callable pin "
                f"of {source} as `<name>: <digest literal>`"
            )
        pins.append(
            CorridorPin(
                source=source,
                kind="callable",
                name=key_node.value,
                pinned=digest,
                line=value_node.lineno,
                column=value_node.col_offset,
            )
        )
    return pins


# A project function: repository-relative file and qualified name.
type Callee = tuple[SourcePath, str]


@dataclass(frozen=True)
class ClosureReport:
    """The project functions pinned bodies reach, split by whether they are pinned."""

    unpinned: tuple[tuple[Callee, int, tuple[Callee, ...]], ...]
    """Each unpinned callee, its body's line count and the pinned bodies reaching it."""

    pinned_count: int
    """Callable pins whose bodies were followed."""

    unresolved: tuple[str, ...]
    """Pins whose definition could not be selected, by message."""


def _module_file(*, repo_root: Path, module: str) -> SourcePath | None:
    """The source file of a project module under `src/`, or None outside it."""
    if module.split(".", maxsplit=1)[0] not in {"_lcm", "lcm"}:
        return None
    base = Path("src", *module.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if (repo_root / candidate).is_file():
            return candidate.as_posix()
    return None


def _absolute_module(*, source: SourcePath, node: ast.ImportFrom) -> str:
    """Resolve a possibly relative `from ... import` against its source file."""
    if not node.level:
        return node.module or ""
    # `src/_lcm/a/b.py` and `src/_lcm/a/__init__.py` both sit in package `_lcm.a`.
    package = list(Path(source).with_suffix("").parts[1:-1])
    package = package[: len(package) - (node.level - 1)]
    return ".".join([*package, *([node.module] if node.module else [])])


def _definitions(tree: ast.Module) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    """Top-level functions and class methods by qualified name; the last one wins."""
    found: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for statement in tree.body:
        if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef):
            found[statement.name] = statement
        elif isinstance(statement, ast.ClassDef):
            for item in statement.body:
                if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
                    found[f"{statement.name}.{item.name}"] = item
    return found


def _imports(
    *, source: SourcePath, tree: ast.Module
) -> dict[str, tuple[str, str | None]]:
    """Map each module-level imported name to `(module, attribute or None)`."""
    found: dict[str, tuple[str, str | None]] = {}
    for statement in tree.body:
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                if alias.asname:
                    found[alias.asname] = (alias.name, None)
        elif isinstance(statement, ast.ImportFrom):
            module = _absolute_module(source=source, node=statement)
            for alias in statement.names:
                found[alias.asname or alias.name] = (module, alias.name)
    return found


class _ProjectIndex:
    """Parsed project sources, read lazily; resolves a call to a project function."""

    def __init__(self, *, repo_root: Path) -> None:
        self.repo_root = repo_root
        self.trees: dict[SourcePath, ast.Module] = {}

    def tree(self, source: SourcePath) -> ast.Module:
        if source not in self.trees:
            self.trees[source] = ast.parse(
                (self.repo_root / source).read_text(encoding="utf-8"), filename=source
            )
        return self.trees[source]

    def resolve_name(
        self, *, source: SourcePath, name: str, depth: int = 0
    ) -> Callee | None:
        """Follow a module-level name to the project function it binds."""
        tree = self.tree(source)
        if name in _definitions(tree):
            return (source, name)
        imported = _imports(source=source, tree=tree).get(name)
        if imported is None or depth > 8:
            return None
        module, attribute = imported
        if attribute is None:
            return None
        target = _module_file(repo_root=self.repo_root, module=module)
        if target is None:
            return None
        return self.resolve_name(source=target, name=attribute, depth=depth + 1)

    def resolve_module(self, *, source: SourcePath, name: str) -> SourcePath | None:
        """The project file a module-level name imports as a module."""
        imported = _imports(source=source, tree=self.tree(source)).get(name)
        if imported is None:
            return None
        module, attribute = imported
        full = module if attribute is None else f"{module}.{attribute}"
        return _module_file(repo_root=self.repo_root, module=full)

    def callees(self, *, callee: Callee) -> set[Callee]:
        """The project functions one body calls directly."""
        source, qualname = callee
        node = _definitions(self.tree(source)).get(qualname)
        if node is None:
            return set()
        owner = qualname.split(".")[0] if "." in qualname else None
        found: set[Callee] = set()
        for call in ast.walk(node):
            if not isinstance(call, ast.Call):
                continue
            target: Callee | None = None
            match call.func:
                case ast.Name(id=name):
                    target = self.resolve_name(source=source, name=name)
                case ast.Attribute(value=ast.Name(id="self" | "cls"), attr=attr) if (
                    owner
                ):
                    method = f"{owner}.{attr}"
                    if method in _definitions(self.tree(source)):
                        target = (source, method)
                case ast.Attribute(value=ast.Name(id=name), attr=attr):
                    module_file = self.resolve_module(source=source, name=name)
                    if module_file is not None:
                        target = self.resolve_name(source=module_file, name=attr)
                    elif f"{name}.{attr}" in _definitions(self.tree(source)):
                        target = (source, f"{name}.{attr}")
            if target is not None and target != callee:
                found.add(target)
        return found


def closure(*, repo_root: Path) -> ClosureReport:
    """Follow every pinned body through the project functions it calls.

    Calls are resolved by AST: a module-level name through its imports (and
    re-exports) to a definition under `src/_lcm` or `src/lcm`, `self.`/`cls.`
    methods of the enclosing class, and `module.function` attributes. Calls
    through other values, constructors and dynamic dispatch are not followed.
    """
    module = _load_direct_flow(root=repo_root)
    tree = ast.parse((repo_root / DIRECT_FLOW_PATH).read_text(encoding="utf-8"))
    pins = [
        pin for pin in collect_pins(tree=tree, module=module) if pin.kind == "callable"
    ]
    index = _ProjectIndex(repo_root=repo_root)
    pinned = {(pin.source, pin.name) for pin in pins}
    reached_by: dict[Callee, set[Callee]] = {}
    unresolved: list[str] = []
    for pin in pins:
        root = (pin.source, pin.name)
        try:
            _pinned_node(pin=pin, tree=index.tree(pin.source), module=module)
        except (OSError, SyntaxError, ValueError) as error:
            unresolved.append(f"{pin.source}::{pin.name}: {error}")
            continue
        seen: set[Callee] = {root}
        frontier = [root]
        while frontier:
            for callee in index.callees(callee=frontier.pop()):
                if callee in seen:
                    continue
                seen.add(callee)
                frontier.append(callee)
                if callee not in pinned:
                    reached_by.setdefault(callee, set()).add(root)
    rows = []
    for callee in sorted(reached_by):
        node = _definitions(index.tree(callee[0]))[callee[1]]
        size = (node.end_lineno or node.lineno) - node.lineno + 1
        rows.append((callee, size, tuple(sorted(reached_by[callee]))))
    return ClosureReport(
        unpinned=tuple(rows), pinned_count=len(pins), unresolved=tuple(unresolved)
    )


def format_closure(report: ClosureReport) -> str:
    """One tab-separated line per unpinned callee: file, name, size, reaching pins."""
    lines = [
        (
            f"# {len(report.unpinned)} unpinned project functions reached from "
            f"{report.pinned_count} pinned bodies; "
            f"{len(report.unresolved)} pins unresolved"
        )
    ]
    lines.extend(f"# unresolved: {message}" for message in report.unresolved)
    lines.append("file\tqualname\tbody_lines\treached_from")
    lines.extend(
        f"{source}\t{qualname}\t{size}\t" + ",".join(f"{a}::{b}" for a, b in reached_by)
        for (source, qualname), size, reached_by in report.unpinned
    )
    return "\n".join(lines)


def _report_hand_edits(*, repo_root: Path) -> None:
    """Name the verifier errors no recomputation can repair."""
    module = _load_direct_flow(root=repo_root)
    result = module.verify_direct_candidate_flow(repo_root=repo_root)
    remaining = [
        error for error in result["errors"] if "source seal mismatch" not in error
    ]
    if not remaining:
        return
    print(
        "\nThe verifier still reports errors no recomputation can repair. Each "
        "one is a field tuple, enum body, binding count or import list that a "
        "reviewer edits by hand:"
    )
    for error in remaining:
        print(f"  {error}")


if __name__ == "__main__":
    sys.exit(main())
