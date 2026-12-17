"""Check that every registered mutation anchor still resolves once in its source.

The certificate campaign rewrites one literal snippet per mutation into a copy of
the certified sources and expects the corridor to reject the result. A snippet
that no longer occurs, or occurs more than once, makes the whole campaign error
at fixture setup rather than fail one case, so this check runs at commit time
where the source edit happens. It reads the same registries the campaign reads
and never executes a corridor.

Exit status:
- 0: every anchor occurs exactly once
- 1: at least one anchor is missing or ambiguous (each is named)
"""

# ruff: noqa: E402  (the repository root must be importable before the registries are)

import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tests import test_simulation_candidate_program_certificate as campaign
from tests.candidate_certificate import direct_flow

_CHECKED_REGISTRIES = (
    "_RANDOM_HELPER_MUTATIONS",
    "_PROFILED_HELPER_MUTATIONS",
    "_FINITE_POLICY_MUTATIONS",
    "_COMBINED_INPUT_MUTATIONS",
    "_EAGER_PLACEMENT_MUTATIONS",
    "_FINITE_BUDGET_MUTATIONS",
    "_SOLVE_READINESS_MUTATIONS",
)


def unchecked_registries() -> list[str]:
    """Name each mutation registry of the campaign this check does not read."""
    return sorted(
        name
        for name, value in vars(campaign).items()
        if name.endswith("_MUTATIONS")
        and isinstance(value, dict)
        and name not in _CHECKED_REGISTRIES
    )


# A direct-flow mutation-spec builder: `repo_root` in, specs by mutation name out.
type SpecBuilder = Callable[..., dict[str, dict[str, str]]]


def direct_flow_builders() -> dict[str, SpecBuilder]:
    """Every direct-flow mutation-spec builder; each raises on a lost anchor."""
    return {
        name: value
        for name, value in vars(direct_flow).items()
        if name.endswith("_mutation_specs")
        and not name.startswith("_")
        and callable(value)
    }


def collect_anchors() -> dict[str, tuple[str, str]]:
    """Return `{mutation name: (repo-relative path, literal snippet)}`."""
    anchors: dict[str, tuple[str, str]] = {}
    for name, (old, _new) in campaign._RANDOM_HELPER_MUTATIONS.items():
        anchors[name] = ("src/_lcm/simulation/random.py", old)
    registries = (
        campaign._PROFILED_HELPER_MUTATIONS,
        campaign._FINITE_POLICY_MUTATIONS,
        campaign._COMBINED_INPUT_MUTATIONS,
        campaign._EAGER_PLACEMENT_MUTATIONS,
        campaign._FINITE_BUDGET_MUTATIONS,
        campaign._SOLVE_READINESS_MUTATIONS,
    )
    for registry in registries:
        for name, (relative, old, _new) in registry.items():
            anchors[name] = (relative, old)
    return anchors


def main() -> int:
    """Report every anchor whose occurrence count is not one."""
    defects: list[str] = []
    for name, (relative, old) in collect_anchors().items():
        path = ROOT / relative
        count = path.read_text(encoding="utf-8").count(old) if path.exists() else -1
        if count != 1:
            defects.append(
                f"{name}: {relative} holds the anchor {count} times (need 1)"
            )
    defects.extend(
        f"{name}: a campaign mutation registry this check does not read"
        for name in unchecked_registries()
    )
    # The direct-flow registries build their specs from the live tree and raise
    # on a lost anchor themselves; building every one of them is the check.
    for name, build in sorted(direct_flow_builders().items()):
        try:
            build(repo_root=ROOT)
        except (AssertionError, ValueError) as error:
            defects.append(f"direct-flow registry {name}: {error}")
    for line in defects:
        print(line, file=sys.stderr)
    return 1 if defects else 0


if __name__ == "__main__":
    raise SystemExit(main())
