"""Check that no positions are taken from a mapping's key order.

A mapping carries names and no order: JAX flattens a `dict` or `frozendict` in
sorted key order, so a mapping that passes through a compiled call comes back
key-sorted. Wherever positions are needed, the order comes from an explicit
tuple of names. The rules report a mapping view (`.values()`, `.items()` or
`.keys()`, called without arguments) that feeds a positional consumer:

- `MOR001`: the view splatted into a call;
- `MOR002`: the view passed directly to `tuple(...)` or `list(...)`;
- `MOR003`: the view anywhere inside the arguments of an array constructor
  (`stack`, `concatenate`, `array`, `meshgrid`, ...);
- `MOR004`: the view passed directly to `enumerate(...)`;
- `MOR005`: a `# noqa` naming a code of this check that its line does not report.

A view gets one finding: the code of its direct consumer, else `MOR003`.

The check is syntactic. Whether a bare name is a mapping is not decidable
from the source, so `tuple(m)`, `list(m)` and `tuple(x for x in m)` are not
reported, nor is a loop over a view.

A deliberate finding takes `# noqa: MORxxx - <reason>` on the line of the
view. A code without a reason suppresses nothing.
"""

import ast
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TypeIs

from tests.ci.precise_annotations import _comments, _noqa_reason

type SourceText = str

_VIEWS = frozenset({"values", "items", "keys"})
_SEQUENCES = frozenset({"tuple", "list"})
_ARRAY_CONSTRUCTORS = frozenset(
    {
        "array",
        "asarray",
        "broadcast_arrays",
        "column_stack",
        "concatenate",
        "hstack",
        "ix_",
        "meshgrid",
        "ravel_multi_index",
        "stack",
        "unravel_index",
        "vstack",
    }
)
_REMEDY = "take the values by an explicit tuple of names"


@dataclass(frozen=True, kw_only=True)
class MappingOrderViolation:
    """One mapping view whose key order becomes positions."""

    path: Path
    line: int
    code: str
    construct: str
    detail: str


@dataclass(frozen=True, kw_only=True)
class _Finding:
    line: int
    code: str
    construct: str
    detail: str


def find_mapping_order_violations(
    *, paths: Iterable[Path]
) -> tuple[MappingOrderViolation, ...]:
    """Return the violations in the `.py` files among `paths`.

    Findings keep the order of `paths`, and within a file are sorted by line
    and code.
    """
    return tuple(
        MappingOrderViolation(
            path=path,
            line=finding.line,
            code=finding.code,
            construct=finding.construct,
            detail=finding.detail,
        )
        for path in paths
        if path.suffix == ".py"
        for finding in _findings_for_source(source=path.read_text())
    )


def main(*, paths: Iterable[Path]) -> int:
    """Print every violation and a count per rule; return the exit status."""
    violations = find_mapping_order_violations(paths=paths)
    if not violations:
        return 0
    for violation in violations:
        sys.stdout.write(
            f"{violation.path}:{violation.line}: {violation.code} "
            f"{violation.construct}: {violation.detail}\n"
        )
    counts = Counter(violation.code for violation in violations)
    per_code = ", ".join(f"{code} {counts[code]}" for code in sorted(counts))
    files = len({violation.path for violation in violations})
    sys.stdout.write(f"{len(violations)} findings in {files} files: {per_code}\n")
    return 1


def _findings_for_source(*, source: SourceText) -> list[_Finding]:
    comments = _comments(source=source)
    raw = _view_findings(tree=ast.parse(source))
    reported = {(finding.line, finding.code) for finding in raw}
    findings = [
        _Finding(
            line=line,
            code="MOR005",
            construct="noqa",
            detail=f"`# noqa: {code}` matches no finding on this line; remove it",
        )
        for line, (comment, _) in comments.items()
        for code in _noqa_reason(comment=comment)
        if code.startswith("MOR") and (line, code) not in reported  # codespell:ignore
    ]
    for finding in raw:
        reason = _noqa_reason(comment=comments.get(finding.line, ("", False))[0]).get(
            finding.code
        )
        if reason is None:
            findings.append(finding)
        elif not reason:
            findings.append(
                replace(
                    finding,
                    detail=f"{finding.detail}; `# noqa: {finding.code}` needs a "
                    f"reason: `# noqa: {finding.code} - <why>`",
                )
            )
    return sorted(findings, key=lambda finding: (finding.line, finding.code))


def _view_findings(*, tree: ast.Module) -> list[_Finding]:
    parents = {
        child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
    }
    findings = []
    for view in ast.walk(tree):
        if not _is_view(view):
            continue
        consumer = _consumer(view=view, parents=parents)
        if consumer is None:
            continue
        code, construct, callee = consumer
        spelled = f"`{ast.unparse(view)}`"
        detail = (
            f"{spelled} splatted into a call"
            if code == "MOR001"
            else f"{spelled} passed to `{callee}`"
        )
        findings.append(
            _Finding(
                line=view.lineno,
                code=code,
                construct=construct,
                detail=f"{detail}; {_REMEDY}",
            )
        )
    return findings


def _consumer(
    *, view: ast.Call, parents: dict[ast.AST, ast.AST]
) -> tuple[str, str, str] | None:
    """Return the code, construct and consumer name of a positional consumer."""
    parent = parents.get(view)
    if isinstance(parent, ast.Starred) and isinstance(parents.get(parent), ast.Call):
        return ("MOR001", "splat", "")
    if isinstance(parent, ast.Call) and parent.args[:1] == [view]:
        name = _callee_name(parent)
        if name in _SEQUENCES and len(parent.args) == 1:
            return ("MOR002", name, name)
        if name == "enumerate":
            return ("MOR004", "enumerate", name)
    node: ast.AST = view
    while (ancestor := parents.get(node)) is not None and not isinstance(
        ancestor, ast.stmt
    ):
        if (
            isinstance(ancestor, ast.Call)
            and node is not ancestor.func
            and _callee_name(ancestor) in _ARRAY_CONSTRUCTORS
        ):
            return ("MOR003", "array", _callee_name(ancestor) or "")
        node = ancestor
    return None


def _is_view(node: ast.AST) -> TypeIs[ast.Call]:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _VIEWS
        and not node.args
        and not node.keywords
    )


def _callee_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


if __name__ == "__main__":
    raise SystemExit(main(paths=[Path(argument) for argument in sys.argv[1:]]))
