"""The candidate certificate's two seal files are checked, and repaired, in one step.

The certificate pins every certified source by digest twice: in the generated
`sources.json` inventory and in the hand-maintained seal map of `direct_flow.py`.
An edit to a certified source leaves both stale, and the drift is otherwise visible
only as a test failure. `check_seals.py` reports the drift in a few seconds,
names the file and both digests, and `--fix` regenerates the inventory and rewrites
the seal map so the certificate tests pass again.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.candidate_certificate import check_seals
from tests.candidate_certificate.generate_sources import (
    UnsealableSourceError,
    sha256_code,
    sha256_file,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO_ROOT / "tests" / "candidate_certificate" / "check_seals.py"
_DRIFTED_SOURCE = "src/_lcm/logsum.py"
_AUTHORITY_SOURCE = "src/_lcm/output_roles.py"
_SOLE_PIN_AUTHORITY_SOURCE = "src/_lcm/utils/functools.py"
_CONTRACT = "src/_lcm_regime_finder/current_api_contract.py"


def _run(*args: str, repo_root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [sys.executable, str(_SCRIPT), "--repo-root", str(repo_root), *args],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def certified_tree(tmp_path: Path) -> Path:
    """A copy of everything the certificate reads, with one certified source edited."""
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(_REPO_ROOT / "src", tmp_path / "src", ignore=ignore)
    shutil.copytree(
        _REPO_ROOT / "tests" / "candidate_certificate",
        tmp_path / "tests" / "candidate_certificate",
        ignore=ignore,
    )
    certificate = "tests/test_grid_search_candidate_certificate.py"
    shutil.copy(_REPO_ROOT / certificate, tmp_path / certificate)
    drifted = tmp_path / _DRIFTED_SOURCE
    drifted.write_text(
        drifted.read_text(encoding="utf-8") + "\n_SEAL_PROBE = 0\n",
        encoding="utf-8",
    )
    return tmp_path


def test_the_committed_tree_passes_the_seal_check() -> None:
    """Both seal files agree with the checked-in sources."""
    result = _run(repo_root=_REPO_ROOT)

    assert result.returncode == 0, result.stdout + result.stderr


def test_a_drifted_source_is_named_with_both_digests(certified_tree: Path) -> None:
    """An edited certified source fails the check, naming the file and digests."""
    result = _run(repo_root=certified_tree)

    assert result.returncode == 1
    assert _DRIFTED_SOURCE in result.stdout
    assert sha256_code(certified_tree / _DRIFTED_SOURCE) in result.stdout
    assert "--fix" in result.stdout


def test_fix_reseals_both_files_so_the_check_passes(certified_tree: Path) -> None:
    """`--fix` rewrites the inventory and the seal map to the edited source's digest."""
    digest = sha256_code(certified_tree / _DRIFTED_SOURCE)

    fixed = _run("--fix", repo_root=certified_tree)

    assert fixed.returncode == 0, fixed.stdout + fixed.stderr
    assert _run(repo_root=certified_tree).returncode == 0
    inventory = json.loads(
        (certified_tree / "tests/candidate_certificate/sources.json").read_text()
    )
    assert {
        item["sha256"]
        for item in inventory["sources"]
        if item["path"] == _DRIFTED_SOURCE
    } == {digest}
    seal_map = (
        certified_tree / "tests/candidate_certificate/direct_flow.py"
    ).read_text()
    assert f'LOGSUM_SOURCE: "{digest}",' in seal_map


def test_fix_leaves_a_clean_tree_untouched() -> None:
    """On a tree that already passes, `--fix` rewrites nothing."""
    before = {
        path: path.read_bytes()
        for path in (
            _REPO_ROOT / "tests/candidate_certificate/sources.json",
            _REPO_ROOT / "tests/candidate_certificate/direct_flow.py",
            _REPO_ROOT / _CONTRACT,
        )
    }

    result = _run("--fix", repo_root=_REPO_ROOT)

    assert result.returncode == 0, result.stdout + result.stderr
    assert {path: path.read_bytes() for path in before} == before


def test_a_stale_authority_file_pin_fails_and_fix_repins_it(
    certified_tree: Path,
) -> None:
    """A regime-finder class pin beside an edited file fails, and `--fix` repins it."""
    edited = certified_tree / _SOLE_PIN_AUTHORITY_SOURCE
    edited.write_text(
        edited.read_text(encoding="utf-8") + "\n# A comment moves the file pin.\n",
        encoding="utf-8",
    )
    digest = sha256_file(edited)

    result = _run(repo_root=certified_tree)

    assert result.returncode == 1
    assert (
        "authority file pin mismatch for _lcm.utils.functools._WrappedCallable"
        in result.stdout
    )
    assert digest in result.stdout

    fixed = _run("--fix", repo_root=certified_tree)

    assert fixed.returncode == 0, fixed.stdout + fixed.stderr
    assert f"'{digest}'" in (certified_tree / _CONTRACT).read_text(encoding="utf-8")


def test_a_changed_authority_class_source_is_not_resealed(
    certified_tree: Path,
) -> None:
    """An edit inside a pinned class needs review, so `--fix` leaves it failing."""
    edited = certified_tree / _SOLE_PIN_AUTHORITY_SOURCE
    text = edited.read_text(encoding="utf-8")
    edited.write_text(
        text.replace(
            "class _WrappedCallable[R]:", "class _WrappedCallable[R]:  # reviewed", 1
        ),
        encoding="utf-8",
    )

    fixed = _run("--fix", repo_root=certified_tree)

    assert fixed.returncode == 2
    assert "_lcm.utils.functools._WrappedCallable: class source changed" in fixed.stdout


def _contract_with(*, root: Path, text: str) -> None:
    contract = root / _CONTRACT
    contract.parent.mkdir(parents=True)
    contract.write_text(text, encoding="utf-8")


def test_a_plain_authority_table_detects_drift(*, tmp_path: Path) -> None:
    """The one accepted table form reads every pin, so a stale file pin is named."""
    target = tmp_path / "src/demo.py"
    target.parent.mkdir(parents=True)
    target.write_text("class Role: pass", encoding="utf-8")
    digest = sha256_file(target)
    _contract_with(
        root=tmp_path,
        text=f"ENTRY = ('{digest}', ('{digest}',))\n"
        "_AUTHORITIES = frozendict({'demo.Role': ENTRY})\n",
    )
    assert check_seals.check_authority_pins(repo_root=tmp_path) == ([], [], {})
    target.write_text("class Role: pass\n# drift\n", encoding="utf-8")
    errors, other, fixes = check_seals.check_authority_pins(repo_root=tmp_path)
    assert len(errors) == 1
    assert not other
    assert fixes == {digest: sha256_file(target)}


_TABLE = "_AUTHORITIES = frozendict({'a': ('x', ('y',))})"


@pytest.mark.parametrize(
    ("store", "form"),
    [
        ("unrelated = 1", "not bound"),
        ("_AUTHORITIES = frozendict({})", "empty"),
        ("_AUTHORITIES = frozendict({'a': 'x', 'a': 'y'})", "duplicate"),
        (f"{_TABLE}\n_AUTHORITIES = frozendict({{'b': 'y'}})", "assignment at line 2"),
        (
            (
                "_AUTHORITIES: dict[str, tuple[str, tuple[str, ...]]] = "
                "frozendict({'a': ('x', ('y',))})"
            ),
            "annotated assignment",
        ),
        (f"{_TABLE}\n_AUTHORITIES |= frozendict({{'b': 'y'}})", "augmented assignment"),
        (f"if True:\n    {_TABLE}", "conditional or nested binding"),
        (f"try:\n    {_TABLE}\nexcept Exception:\n    pass", "conditional or nested"),
        (
            f"{_TABLE}\ndef reset():\n    global _AUTHORITIES\n    _AUTHORITIES = {{}}",
            "global declaration or walrus inside reset",
        ),
        (f"{_TABLE}\nfrom elsewhere import _AUTHORITIES", "import"),
        (f"{_TABLE}\ndef _AUTHORITIES(): pass", "function definition"),
        (f"{_TABLE}\nfrom elsewhere import *", "wildcard"),
        ("_AUTHORITIES = dict({'a': ('x', ('y',))})", "frozendict"),
        (f"frozendict = dict\n{_TABLE}", "frozendict"),
        ("_AUTHORITIES = frozendict({'a': ENTRY})", "`ENTRY` is not bound"),
        (
            (
                "ENTRY = ('x', ('y',))\nENTRY = ('z', ('y',))\n"
                "_AUTHORITIES = frozendict({'a': ENTRY})"
            ),
            "ENTRY",
        ),
        (
            "ENTRY: tuple = ('x', ('y',))\n_AUTHORITIES = frozendict({'a': ENTRY})",
            "annotated assignment",
        ),
        ("_AUTHORITIES = frozendict({'a': pins()})", "not a literal"),
        ("_AUTHORITIES = frozendict({**OTHER})", "not a string"),
    ],
)
def test_an_authority_table_in_any_other_form_is_refused(
    *, tmp_path: Path, store: str, form: str
) -> None:
    """A table the parser cannot read whole fails, naming the binding it found."""
    _contract_with(root=tmp_path, text=store + "\n")
    errors, other, fixes = check_seals.check_authority_pins(repo_root=tmp_path)
    assert not errors
    assert not fixes
    assert len(other) == 1
    assert form in other[0], other


def test_fix_refuses_a_stale_digest_written_outside_the_table(
    *, tmp_path: Path
) -> None:
    """A stale file digest that also stands outside the table is not replaced blind."""
    target = tmp_path / "src/demo.py"
    target.parent.mkdir(parents=True)
    target.write_text("class Role: pass", encoding="utf-8")
    source = sha256_file(target)
    _contract_with(
        root=tmp_path,
        text=(
            "_AUTHORITIES = frozendict("
            f"{{'demo.Role': ('{source}', ('{source}',))}})\n"
            f"_OTHER = ('{source}',)\n"
        ),
    )
    target.write_text("class Role: pass\n# drift\n", encoding="utf-8")
    before = (tmp_path / _CONTRACT).read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="outside the authority table"):
        check_seals.fix_authority_pins(repo_root=tmp_path)

    assert (tmp_path / _CONTRACT).read_text(encoding="utf-8") == before


def test_fix_refuses_a_file_pin_shared_with_the_native_call_sources(
    certified_tree: Path,
) -> None:
    """`output_roles.py`'s digest also pins a native call body, so it is hand work.

    The digest stands in `_NATIVE_CALL_SOURCES` beside a body digest this tool
    does not check; replacing it there would vouch for a body nobody compared.
    """
    edited = certified_tree / _AUTHORITY_SOURCE
    edited.write_text(
        edited.read_text(encoding="utf-8") + "\n# A comment moves the file pin.\n",
        encoding="utf-8",
    )
    before = (certified_tree / _CONTRACT).read_bytes()

    fixed = _run("--fix", repo_root=certified_tree)

    assert fixed.returncode == 2
    assert "also stands outside the authority table" in fixed.stdout
    assert (certified_tree / _CONTRACT).read_bytes() == before


# The seal hashes a file's code, not its bytes: comments, docstrings and layout
# leave it unchanged, and any code edit anywhere in the file changes it.
_UNREAD_SOURCE = "src/_lcm/constraints/processed.py"
_CODE = '''"""Module docstring."""

import math


class Box:
    """Class docstring."""

    def area(self, width: float, height: float) -> float:
        """Method docstring."""
        return math.prod((width, height))


def scaled(value: float, *, factor: float = 2.0) -> float:
    """Function docstring."""
    return value * factor
'''


def _seal(*, tmp_path: Path, text: str) -> str:
    path = tmp_path / "module.py"
    path.write_text(text, encoding="utf-8")
    return sha256_code(path)


def test_a_comment_edit_leaves_the_seal_equal(tmp_path: Path) -> None:
    commented = _CODE.replace(
        "    return value * factor",
        "    # Scale it.\n    return value * factor  # noqa: X",
    )

    assert _seal(tmp_path=tmp_path, text=commented) == _seal(
        tmp_path=tmp_path, text=_CODE
    )


def test_a_docstring_edit_leaves_the_seal_equal(tmp_path: Path) -> None:
    edited = (
        _CODE.replace('"""Module docstring."""', '"""Another module text."""')
        .replace('"""Class docstring."""', '"""Another class text."""')
        .replace('"""Method docstring."""', '"""Another method text."""')
        .replace('"""Function docstring."""', '"""Another function text."""')
    )

    assert _seal(tmp_path=tmp_path, text=edited) == _seal(tmp_path=tmp_path, text=_CODE)


def test_a_reformat_leaves_the_seal_equal(tmp_path: Path) -> None:
    reformatted = _CODE.replace(
        "def scaled(value: float, *, factor: float = 2.0) -> float:",
        "def scaled(\n    value: float,\n    *,\n    factor: float = 2.0,\n) -> float:",
    ).replace(
        "return math.prod((width, height))", "return (math.prod( ( width,height ) ))"
    )

    assert _seal(tmp_path=tmp_path, text=reformatted) == _seal(
        tmp_path=tmp_path, text=_CODE
    )


def test_a_one_token_edit_in_a_function_no_check_reads_changes_the_seal(
    tmp_path: Path,
) -> None:
    source = (_REPO_ROOT / _UNREAD_SOURCE).read_text(encoding="utf-8")
    old = "        raise TypeError(msg)\n    return declaration\n"
    assert source.count(old) == 1
    edited = source.replace(old, old.replace("TypeError", "ValueError"))

    assert _seal(tmp_path=tmp_path, text=edited) != sha256_code(
        _REPO_ROOT / _UNREAD_SOURCE
    )


def test_a_file_that_does_not_parse_is_refused_by_name(tmp_path: Path) -> None:
    path = tmp_path / "broken.py"
    path.write_text("def broken(:\n", encoding="utf-8")

    with pytest.raises(UnsealableSourceError, match=r"broken\.py"):
        sha256_code(path)
