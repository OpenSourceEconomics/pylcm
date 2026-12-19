"""Canonical loaders preserve callback identity and reseal every certified owner."""

import ast
import os
import py_compile
import shutil
from pathlib import Path
from types import ModuleType

import pytest

from tests.candidate_certificate import (
    check_seals,
    runner_replay,
    verify,
)
from tests.candidate_certificate.generate_sources import sha256_code

_ROOT = Path(__file__).parents[2]
_CHECKER = "tests/candidate_certificate/direct_flow.py"
_CERTIFICATE = "tests/test_grid_search_candidate_certificate.py"
_LITERAL_OWNER = "src/_lcm/egm/asset_row.py"


@pytest.mark.parametrize("tool", [check_seals])
def test_loaded_verifier_callbacks_resolve_the_requested_module_identity(
    *, tool: ModuleType, tmp_path: Path
) -> None:
    """A checker loaded from a requested tree can pass its own module to callbacks."""
    path = tmp_path / _CHECKER
    path.parent.mkdir(parents=True)
    path.write_text(
        "import sys\n\ndef current_module():\n    return sys.modules[__name__]\n",
        encoding="utf-8",
    )
    loaded = tool._load_direct_flow(root=tmp_path)
    assert Path(loaded.__file__).resolve() == path.resolve()
    assert loaded.current_module() is loaded


@pytest.fixture
def certificate_root(tmp_path: Path) -> Path:
    """Copy the actual canonical certificate and source owners into a private tree."""
    shutil.copytree(_ROOT / "src", tmp_path / "src")
    shutil.copytree(
        _ROOT / "tests/candidate_certificate",
        tmp_path / "tests/candidate_certificate",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (tmp_path / _CERTIFICATE).write_bytes((_ROOT / _CERTIFICATE).read_bytes())
    return tmp_path


def test_fix_refreshes_a_literal_path_source_seal(*, certificate_root: Path) -> None:
    """A source whose seal uses a literal path receives its actual current digest."""
    source = certificate_root / _LITERAL_OWNER
    source.write_text(
        source.read_text(encoding="utf-8") + "\n_SEAL_ONLY_SOURCE_PROBE = 0\n",
        encoding="utf-8",
    )
    expected = sha256_code(source)
    check_seals.fix(repo_root=certificate_root)
    actual = check_seals._load_direct_flow(root=certificate_root)
    assert actual._SOURCE_SEALS[_LITERAL_OWNER] == expected


def _source_key(*, key: ast.expr | None, module: ModuleType) -> str:
    """Resolve only an explicit string path or its existing declared source name."""
    if isinstance(key, ast.Constant):
        assert isinstance(key.value, str)
        return key.value
    assert isinstance(key, ast.Name)
    value = getattr(module, key.id)
    assert isinstance(value, str)
    return value


@pytest.mark.parametrize("owner", [_LITERAL_OWNER, "src/_lcm/processes/ar1.py"])
def test_fix_creates_a_missing_seal_for_an_already_certified_owner(
    *, certificate_root: Path, owner: str
) -> None:
    """Every explicitly certified source obtains exactly one truthful code seal."""
    module = check_seals._load_direct_flow(root=certificate_root)
    assert owner in module._CERTIFIED_CORRIDOR_SOURCES
    assert owner in module._SOURCE_SEALS
    initially_missing = set(module._CERTIFIED_CORRIDOR_SOURCES) - set(
        module._SOURCE_SEALS
    )
    assert not set(module._SOURCE_SEALS) - set(module._CERTIFIED_CORRIDOR_SOURCES)
    checker = certificate_root / _CHECKER
    original = checker.read_text(encoding="utf-8")
    tree = ast.parse(original)
    store = next(
        statement.value
        for statement in tree.body
        if isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name)
        and statement.targets[0].id == "_SOURCE_SEALS"
    )
    assert isinstance(store, ast.Dict)
    matches = [
        (key, value)
        for key, value in zip(store.keys, store.values, strict=True)
        if _source_key(key=key, module=module) == owner
    ]
    assert len(matches) == 1
    key, value = matches[0]
    assert key is not None
    assert key.lineno == value.end_lineno
    lines = original.splitlines(keepends=True)
    del lines[key.lineno - 1]
    checker.write_text("".join(lines), encoding="utf-8")
    expected = sha256_code(certificate_root / owner)
    check_seals.fix(repo_root=certificate_root)
    actual = check_seals._load_direct_flow(root=certificate_root)
    assert actual._SOURCE_SEALS[owner] == expected
    assert len(actual._SOURCE_SEALS) == len(set(actual._SOURCE_SEALS))
    # Existing union holes are separate from this test's one removed owner.
    assert set(actual._SOURCE_SEALS) | initially_missing == set(
        actual._CERTIFIED_CORRIDOR_SOURCES
    )


def test_certificate_text_io_names_its_encoding() -> None:
    """Seal digests are over UTF-8 text, so no certificate file decodes by locale.

    A locale-dependent `read_text()` decodes the non-ASCII sources as cp1252 on
    Windows and hashes different bytes than the UTF-8 seal tools do.
    """
    implicit = [
        f"{path.relative_to(_ROOT)}:{node.lineno}"
        for path in sorted((_ROOT / "tests/candidate_certificate").rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _TEXT_IO_ENCODING_POSITION
        and len(node.args) <= _TEXT_IO_ENCODING_POSITION[node.func.attr]
        and not any(keyword.arg == "encoding" for keyword in node.keywords)
    ]
    assert implicit == []


# Position of `encoding` among each `Path` text method's positional parameters.
_TEXT_IO_ENCODING_POSITION = {"read_text": 0, "write_text": 1}


def test_self_test_workers_route_direct_flow_controls_through_the_pool(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--workers N` runs the actual aggregate runner over an N-process pool."""
    started: list[int] = []

    class _Replay:
        def __init__(self, *, processes: int) -> None:
            started.append(processes)

        def run(self, *, repo_root: Path) -> dict[str, bool]:
            assert repo_root == _ROOT
            return {"all_rejected": True}

    def _serial(*, repo_root: Path) -> None:
        raise AssertionError(repo_root)

    monkeypatch.setattr(runner_replay, "DirectFlowControlsReplay", _Replay)
    monkeypatch.setattr(verify, "run_direct_flow_mutation_controls", _serial)
    verify._self_tests(repo_root=_ROOT, workers=3)
    assert started == [3]


@pytest.mark.parametrize(
    ("suffix", "message"),
    [
        ("_RANK_VECTORS += ((0,),)", "_RANK_VECTORS must be assigned"),
        (
            "if True:\n    _NONEMPTY_FEASIBILITY_MASKS = ((True,),)",
            "_NONEMPTY_FEASIBILITY_MASKS must be assigned",
        ),
        (
            "def _reset():\n    global _RANK_VECTORS\n    _RANK_VECTORS = ()",
            "_RANK_VECTORS must be assigned",
        ),
        ("CERTIFIED_SOURCES = ('src/_lcm/logsum.py',)", "CERTIFIED_SOURCES must be"),
        (
            "if True:\n    CERTIFIED_SOURCES = tuple(['src/_lcm/logsum.py'])",
            "CERTIFIED_SOURCES must be",
        ),
    ],
)
def test_a_certificate_matrix_or_source_rebound_in_any_form_is_refused(
    *, tmp_path: Path, suffix: str, message: str
) -> None:
    """The certificate's generated matrices and source list are bound once only."""
    certificate = tmp_path / "certificate.py"
    text = (_ROOT / _CERTIFICATE).read_text(encoding="utf-8")
    certificate.write_text(text, encoding="utf-8")
    assert verify._certificate_matrix_errors(certificate)[0] == []
    certificate.write_text(f"{text}\n{suffix}\n", encoding="utf-8")

    errors, _offending = verify._certificate_matrix_errors(certificate)

    assert any(message in error for error in errors), errors


def test_rebound_seal_store_prevents_check_and_repair(
    *, certificate_root: Path
) -> None:
    """A second binding is ambiguous even if both maps hold the same digests."""
    checker = certificate_root / _CHECKER
    with checker.open("a", encoding="utf-8") as stream:
        stream.write("\n_SOURCE_SEALS = _SOURCE_SEALS.copy()\n")
    inventory = certificate_root / "tests/candidate_certificate/sources.json"

    drift, errors = check_seals.check(repo_root=certificate_root)
    assert any("_SOURCE_SEALS" in error for error in errors)
    assert not drift
    unchanged = inventory.read_bytes() + b"\n"
    inventory.write_bytes(unchanged)
    with pytest.raises(ValueError, match="_SOURCE_SEALS"):
        check_seals.fix(repo_root=certificate_root)
    assert inventory.read_bytes() == unchanged


def test_check_reads_equal_size_seal_edits(*, certificate_root: Path) -> None:
    """A timestamp cache hit cannot hide a changed seal."""
    checker = certificate_root / _CHECKER
    stamp = checker.stat().st_mtime_ns
    py_compile.compile(
        str(checker),
        doraise=True,
        invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
    )
    digest = sha256_code(certificate_root / _LITERAL_OWNER)
    source = checker.read_text(encoding="utf-8")
    assert source.count(digest) == 1
    checker.write_text(source.replace(digest, "0" * len(digest)), encoding="utf-8")
    os.utime(checker, ns=(stamp, stamp))

    drift, errors = check_seals.check(repo_root=certificate_root)
    assert not errors
    assert any(_LITERAL_OWNER in message for message in drift)
