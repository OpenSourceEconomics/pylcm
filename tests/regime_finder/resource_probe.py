"""Measure a small subprocess tree independently of the test runner's imports."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from _lcm_regime_finder import resources


def main() -> None:
    with TemporaryDirectory() as directory:
        ready = Path(directory) / "ready"
        sampled = Path(directory) / "sampled"
        allocate = """
from pathlib import Path
import sys
import time

allocation = bytearray(16 * 1024**2)
Path(sys.argv[1]).touch()
sampled = Path(sys.argv[2])
while not sampled.exists():
    time.sleep(0.01)
"""
        command = [
            sys.executable,
            "-c",
            "import subprocess, sys; subprocess.run(sys.argv[1:], check=True)",
            sys.executable,
            "-c",
            allocate,
            str(ready),
            str(sampled),
        ]
        measure = resources._tree_rss

        def sample(pid: int) -> tuple[int, int]:
            # A /proc scan may outlast a fixed sleep on a busy host. Keep the
            # allocation live for one whole scan, regardless of its result.
            allocated = ready.exists()
            result = measure(pid)
            if allocated:
                sampled.touch()
            return result

        with patch.object(resources, "_tree_rss", sample):
            code = resources.run_bounded(
                command, output=directory, seconds=3, host_gib=0.5
            )
        record = json.loads((Path(directory) / "resource.json").read_text())
        print(json.dumps({"exit_code": code, "resource": record}))


if __name__ == "__main__":
    main()
