"""Run a script in a child process whose string hashing is seeded.

The iteration order of a set of strings depends on the interpreter's hash seed,
which is fixed at start-up: only another process can show what a different seed
does to an order.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

from tests.conftest import DECIMAL_PRECISION, X64_ENABLED

type Json = dict[str, Json] | list[Json] | str | int | float | bool | None

_MARKER = "HASH_SEED_RESULT="


def run_with_hash_seed(
    *, script: str, hash_seed: int, env: dict[str, str] | None = None
) -> Json:
    """Return what `script` reports when run under `PYTHONHASHSEED=hash_seed`.

    The script reports by calling `report(value)` once, with a JSON value.

    Args:
        script: Python source; `report` is defined for it.
        hash_seed: The child's `PYTHONHASHSEED`.
        env: Further environment variables of the child.

    Returns:
        The reported value.
    """
    root = Path(__file__).resolve().parents[1]
    prelude = (
        f"import json\ndef report(value):\n    print({_MARKER!r} + json.dumps(value))\n"
    )
    completed = subprocess.run(  # noqa: S603 - fixed, repository-owned test script
        [sys.executable, "-c", prelude + script],
        cwd=root,
        env={
            **os.environ,
            "PYTHONHASHSEED": str(hash_seed),
            "JAX_PLATFORMS": "cpu",
            "JAX_ENABLE_X64": str(X64_ENABLED).lower(),
            "TEST_DECIMAL_PRECISION": str(DECIMAL_PRECISION),
            "PYTHONPATH": os.pathsep.join((str(root / "src"), str(root))),
            **({} if env is None else env),
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    (line,) = (
        line for line in completed.stdout.splitlines() if line.startswith(_MARKER)
    )
    return json.loads(line.removeprefix(_MARKER))
