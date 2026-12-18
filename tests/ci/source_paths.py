"""Expand the path arguments of the static gates into the source files they check.

pre-commit hands a gate file paths; a person or an agent often hands it a
directory. Either way every argument must name at least one source file: a
directory is walked for them, and an argument that names none (an empty
directory, a path that does not exist, a file of another kind) is a usage error
rather than a clean run.
"""

import sys
from collections.abc import Iterable
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def repository_parts(*, path: Path, repository_root: Path) -> tuple[str, ...]:
    """Identify a file within one checkout, granting no exemptions outside it."""
    resolved = path.resolve()
    if not resolved.is_relative_to(repository_root):
        return ()
    return resolved.relative_to(repository_root).parts


class SourcePathError(ValueError):
    """An argument of a gate names no source file it checks."""


def expand_source_paths(
    *, paths: Iterable[Path], suffixes: frozenset[str]
) -> tuple[Path, ...]:
    """Return the source files the arguments name, each directory walked in order.

    Raises:
        SourcePathError: If an argument names no file with one of `suffixes`.

    """
    expanded: list[Path] = []
    for path in paths:
        if path.is_dir():
            found = sorted(
                child
                for child in path.rglob("*")
                if child.suffix in suffixes and child.is_file()
            )
        elif path.is_file() and path.suffix in suffixes:
            found = [path]
        else:
            found = []
        if not found:
            msg = f"{path}: names no {'/'.join(sorted(suffixes))} file to check"
            raise SourcePathError(msg)
        expanded.extend(found)
    return tuple(expanded)


def usage_error(error: SourcePathError) -> int:
    """Report a usage error on stderr and return its exit status."""
    sys.stderr.write(f"{error}\n")
    return 2
