"""Post benchmark results as a PR comment via ``gh``.

Usage: pixi run asv-pr-comment

Compares HEAD against the merge-base with main (if local or published results
exist for it) and posts a formatted markdown comment on the current pull
request. If no merge-base results are available, posts raw HEAD numbers
instead.

The comment uses the ``<!-- benchmark-check -->`` marker so the CI workflow
can verify that benchmarks have been run.

Comparison is done by parsing both ASV result JSON files directly (not by
parsing ``asv compare`` text output). That way every benchmark present in
both files gets a filled before/ratio cell; benchmarks present only in HEAD
(e.g. a newly added one) fall through with empty before/ratio.
"""

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Literal,
    NamedTuple,
    Protocol,
    TypedDict,
    Unpack,
    overload,
)
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

if TYPE_CHECKING:
    from _lcm.typing import JSONValue


class _AsvResultEntry(Protocol):
    """The value and parameter slots of an ASV result record."""

    def __len__(self) -> int: ...

    @overload
    def __getitem__(self, index: Literal[0], /) -> list[float | None] | None: ...

    @overload
    def __getitem__(self, index: Literal[1], /) -> list[list[str]]: ...


class _AsvResultData(TypedDict, total=False):
    results: dict[str, _AsvResultEntry]
    commit_hash: str


class _GhRunKwargs(TypedDict, total=False):
    check: bool
    capture_output: bool
    text: bool


type NaturalSortKey = tuple[tuple[int, float] | tuple[int, str], ...]
type GroupSortKey = tuple[int, str, NaturalSortKey]


_REPO_URL = "https://github.com/OpenSourceEconomics/pylcm"
_SITE_CONTENTS_API = (
    "https://api.github.com/repos/OpenSourceEconomics/"
    "OpenSourceEconomics.github.io/contents"
)
_SITE_RESULTS_SUBDIR = "pylcm-benchmarks/results"

_MARKER = "<!-- benchmark-check -->"
_RESULTS_DIR = Path(".asv/results")

_CLASS_DISPLAY = {
    "AcaBaseline": "ACA (reduced)",
    "AcaBaselineDebugLog": "ACA (reduced, debug logging)",
    "AcaBaselineSolveFactored": "ACA (reduced) - FactoredGridSearch Solve",
    "MahlerYum": "Mahler-Yum",
    "MahlerYumGpuPeakMem": "Mahler-Yum",
    "MahlerYumBudgetedGpu": "Mahler-Yum",
    "MahlerYumBudgetedGpuPeakMem": "Mahler-Yum",
    "MahlerYumBudgetedGpuSolveFactored": "Mahler-Yum - FactoredGridSearch Solve",
    "PrecautionarySavingsSolve": "Precautionary Savings - Solve",
    "PrecautionarySavingsSolveFactored": (
        "Precautionary Savings - FactoredGridSearch Solve"
    ),
    "PrecautionarySavingsSimulate": "Precautionary Savings - Simulate",
    "PrecautionarySavingsSimulateGpuPeakMem": "Precautionary Savings - Simulate",
    "PrecautionarySavingsSimulateWithSolve": (
        "Precautionary Savings - Solve & Simulate"
    ),
    "PrecautionarySavingsSimulateWithSolveGpuPeakMem": (
        "Precautionary Savings - Solve & Simulate"
    ),
    "PrecautionarySavingsSimulateWithSolveIrreg": (
        "Precautionary Savings - Solve & Simulate (irreg)"
    ),
    "PrecautionarySavingsSimulateWithSolveIrregGpuPeakMem": (
        "Precautionary Savings - Solve & Simulate (irreg)"
    ),
    "IskhakovEtAl2017Solve": "Iskhakov et al. (2017) - GridSearch Solve",
    "IskhakovEtAl2017SolveGpuPeakMem": ("Iskhakov et al. (2017) - GridSearch Solve"),
    "IskhakovEtAl2017SolveFactored": (
        "Iskhakov et al. (2017) - FactoredGridSearch Solve"
    ),
    "IskhakovEtAl2017DCEGMSolve": "Iskhakov et al. (2017) - DC-EGM Solve",
    "IskhakovEtAl2017Simulate": "Iskhakov et al. (2017) - GridSearch Simulate",
    "IskhakovEtAl2017SimulateGpuPeakMem": (
        "Iskhakov et al. (2017) - GridSearch Simulate"
    ),
    "IskhakovEtAl2017DCEGMSimulate": "Iskhakov et al. (2017) - DC-EGM Simulate",
    "IskhakovEtAl2017DCEGMSimulateGpuPeakMem": (
        "Iskhakov et al. (2017) - DC-EGM Simulate"
    ),
    "CollectiveHouseholdConstruct": "Collective Household - Construct",
    "CollectiveHouseholdSolve": "Collective Household - Solve",
    "CollectiveHouseholdSolveFactored": (
        "Collective Household - FactoredGridSearch Solve"
    ),
    "CollectiveHouseholdSimulate": "Collective Household - Simulate",
    "CollectiveHouseholdSimulateGpuPeakMem": "Collective Household - Simulate",
    "ReferenceChainSolve": "Reference Chain - Solve",
}

# GPU wrappers have no ASV parameter axis. Record the concrete largest case
# selected by their benchmark class so their statistic joins the matching row.
_CLASS_FIXED_PARAMS = {
    "CollectiveHouseholdSimulateGpuPeakMem": "100000",
    "ReferenceChainSolveGpuPeakMem": "8",
}

_METHOD_ALIASES = {
    "track_execution_time": "time_execution",
    "track_peak_cpu_mem": "peakmem_execution",
}

_METHOD_DISPLAY = {
    "time_execution": "execution time",
    "track_gpu_peak_mem": "peak GPU mem",
    "track_peak_gpu_mem_automatic_solve_simulate": (
        "peak GPU mem: automatic solve + simulate"
    ),
    "track_peak_gpu_mem_solve_save_all_persistable": (
        "peak GPU mem: solve + save all persistable artifacts"
    ),
    "track_peak_gpu_mem_load_supplied_solution_simulate": (
        "peak GPU mem: load saved solution + simulate"
    ),
    "track_host_ms_per_period_regime": (
        "warm simulation time per period and regime (ms)"
    ),
    "track_second_call_compiles": "backend compile requests on second simulation call",
    "track_compilation_time": "first call (including compilation)",
    "peakmem_execution": "peak CPU mem",
}

_CLASS_METHOD_DISPLAY = {
    ("AcaBaseline", "time_execution"): ("warm solve + simulate (reuses compiled code)"),
    ("AcaBaseline", "track_compilation_time"): (
        "cold solve + simulate (first run, includes compilation)"
    ),
    ("AcaBaselineDebugLog", "time_execution"): (
        "warm solve + simulate (reuses compiled code)"
    ),
    ("AcaBaselineDebugLog", "track_compilation_time"): (
        "cold solve + simulate (first run, includes compilation)"
    ),
    ("MahlerYumBudgetedGpu", "time_execution"): (
        "warm solve + simulate (reuses compiled code)"
    ),
    ("MahlerYumBudgetedGpu", "track_compilation_time"): (
        "cold solve + simulate (first run, includes compilation)"
    ),
    ("MahlerYumBudgetedGpuSolveFactored", "time_execution"): (
        "warm solve (reuses compiled code)"
    ),
    ("MahlerYumBudgetedGpuSolveFactored", "track_compilation_time"): (
        "cold solve (first run, includes compilation)"
    ),
    ("AcaBaselineSolveFactored", "time_execution"): (
        "warm solve (reuses compiled code)"
    ),
    ("AcaBaselineSolveFactored", "track_compilation_time"): (
        "cold solve (first run, includes compilation)"
    ),
}

_METHOD_SORT = {
    name: i
    for i, name in enumerate(
        (
            "time_execution",
            "track_gpu_peak_mem",
            "track_compilation_time",
            "peakmem_execution",
        )
    )
}

_DISPLAY_SORT = {
    display: i for i, display in enumerate(dict.fromkeys(_CLASS_DISPLAY.values()))
}

_ALERT_RATIO = 1.10

_BENCH_NAME_RE = re.compile(r"(?:\w+\.)*(\w+)\.(\w+)(?:\(([^)]*)\))?$")
_NATURAL_SORT_RE = re.compile(r"(\d+(?:\.\d+)?)")
_BASELINE_FETCH_ATTEMPTS = 3


class _BenchmarkRow(NamedTuple):
    class_name: str
    method_name: str
    params: str
    before_value: str
    after_value: str
    ratio: float | None


class _BaselineLookup(NamedTuple):
    path: Path | None
    note: str | None


class _BaselineFetchError(RuntimeError):
    """Published benchmark results could not be retrieved."""


def post_pr_comment() -> None:
    """Post benchmark comparison (or raw results) as a PR comment."""
    head_sha_full = _get_full_hash("HEAD")
    head_sha = head_sha_full[:8]

    machine_dir = _find_machine_dir(_RESULTS_DIR)
    if machine_dir is None:
        print("No machine directory found in .asv/results — nothing to post.")
        sys.exit(1)

    head_result_file = _ensure_head_result(
        machine_dir=machine_dir, head_sha=head_sha, head_sha_full=head_sha_full
    )
    baseline = _find_baseline_file(machine_dir)
    base_file = baseline.path

    if base_file is not None:
        rows = _build_comparison_rows(base_file=base_file, head_file=head_result_file)
        if rows:
            base_sha = _get_commit_hash(base_file)[:8]
            body = _format_comparison_comment(
                head_sha=head_sha, base_sha=base_sha, rows=rows
            )
        else:
            body = _format_raw_comment(
                head_sha=head_sha,
                raw_md=_format_raw_results(
                    result_file=head_result_file, head_sha=head_sha
                ),
            )
    else:
        body = _format_raw_comment(
            head_sha=head_sha,
            raw_md=_format_raw_results(result_file=head_result_file, head_sha=head_sha),
            baseline_note=baseline.note,
        )

    _upsert_pr_comment(body)
    print(f"Benchmark comment posted for {head_sha}.")


def _find_baseline_file(machine_dir: Path) -> _BaselineLookup:
    """Return the merge-base result file, fetching from the published site if needed."""
    try:
        base_sha_full = subprocess.run(
            ["git", "merge-base", "main", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except subprocess.CalledProcessError:
        return _BaselineLookup(
            path=None,
            note="Could not determine the merge-base; see the job log.",
        )

    base_sha = base_sha_full[:8]
    base_file = _find_result_file(machine_dir=machine_dir, short_hash=base_sha)
    if base_file is None:
        try:
            base_file = _fetch_baseline_from_site(
                machine_dir=machine_dir, base_sha=base_sha
            )
        except _BaselineFetchError as error:
            print(error)
            return _BaselineLookup(
                path=None,
                note=(
                    f"Baseline retrieval failed for merge-base `{base_sha}`; "
                    "see the job log."
                ),
            )
    if base_file is None:
        print(f"No results for merge-base {base_sha} — posting raw numbers instead.")
        return _BaselineLookup(
            path=None,
            note=(
                f"No published benchmark results found for merge-base `{base_sha}`. "
                "Run benchmarks on main first for a comparison."
            ),
        )
    return _BaselineLookup(path=base_file, note=None)


def _build_comparison_rows(
    *,
    base_file: Path,
    head_file: Path,
) -> list[_BenchmarkRow]:
    """Build rows by diffing parsed base and HEAD JSON result files.

    For every (class, method, params) entry in HEAD that corresponds to a
    tracked display name, look up the same key in base. If present, compute
    the ratio and format both before and after. Otherwise, emit an entry
    with empty before/ratio — a head-only benchmark.
    """
    base_raw = _parse_raw_values(base_file)
    head_raw = _parse_raw_values(head_file)

    rows: list[_BenchmarkRow] = []
    for (class_name, method_name, params), head_value in head_raw.items():
        if class_name not in _CLASS_DISPLAY and method_name not in _METHOD_DISPLAY:
            continue
        after_formatted = _format_value(bench_name=method_name, value=head_value)
        base_value = base_raw.get((class_name, method_name, params))
        if base_value is not None and base_value != 0:
            before_formatted = _format_value(bench_name=method_name, value=base_value)
            ratio: float | None = head_value / base_value
        else:
            before_formatted = ""
            ratio = None
        rows.append(
            _BenchmarkRow(
                class_name=class_name,
                method_name=method_name,
                params=params,
                before_value=before_formatted,
                after_value=after_formatted,
                ratio=ratio,
            )
        )
    return rows


def _format_comparison_comment(
    *,
    head_sha: str,
    base_sha: str,
    rows: list[_BenchmarkRow],
) -> str:
    """Format the full PR comment body for a comparison."""
    base_link = f"[`{base_sha}`]({_REPO_URL}/commit/{base_sha})"
    head_link = f"[`{head_sha}`]({_REPO_URL}/commit/{head_sha})"
    return "\n".join(
        [
            _MARKER,
            f"<!-- head-sha:{head_sha} -->",
            "",
            "### Benchmark comparison (main \u2192 HEAD)",
            "",
            f"Comparing {base_link} (main) \u2192 {head_link} (HEAD)",
            "",
            _build_grouped_table(rows),
        ]
    )


def _build_grouped_table(rows: list[_BenchmarkRow]) -> str:
    """Build a grouped markdown table from benchmark rows."""
    groups: dict[tuple[str, str], list[_BenchmarkRow]] = {}
    for row in rows:
        key = (
            _CLASS_DISPLAY.get(row.class_name, row.class_name),
            _CLASS_FIXED_PARAMS.get(row.class_name, row.params),
        )
        groups.setdefault(key, []).append(row)

    for group_rows in groups.values():
        group_rows.sort(
            key=lambda r: _METHOD_SORT.get(r.method_name, len(_METHOD_SORT))
        )

    sorted_keys = sorted(groups, key=_group_sort_key)

    lines = [
        "| Benchmark | Statistic | before | after | Ratio | Alert |",
        "|---|---|---|---|---|---|",
    ]

    for display_name, params in sorted_keys:
        label = f"{display_name} ({params})" if params else display_name

        for i, row in enumerate(groups[(display_name, params)]):
            bench_col = label if i == 0 else ""
            stat_col = _method_display_name(
                class_name=row.class_name, method_name=row.method_name
            )
            if row.ratio is not None:
                ratio_col = f"{row.ratio:.2f}"
                alert = "\u274c" if row.ratio > _ALERT_RATIO else ""
            else:
                ratio_col = ""
                alert = ""
            lines.append(
                f"| {bench_col} | {stat_col} "
                f"| {row.before_value} | {row.after_value} "
                f"| {ratio_col} | {alert} |"
            )

    return "\n".join(lines)


def _format_raw_results(*, result_file: Path, head_sha: str) -> str:
    """Extract a grouped summary from an ASV results JSON file."""
    entries = _parse_raw_entries(result_file)

    if not entries:
        return "No benchmark results found."

    groups: dict[tuple[str, str], list[tuple[str, str, str]]] = {}
    for class_name, method_name, params, value in entries:
        display = _CLASS_DISPLAY.get(class_name, class_name)
        effective_params = _CLASS_FIXED_PARAMS.get(class_name, params)
        groups.setdefault((display, effective_params), []).append(
            (class_name, method_name, value)
        )

    for group in groups.values():
        group.sort(key=lambda x: _METHOD_SORT.get(x[1], len(_METHOD_SORT)))

    sorted_keys = sorted(groups, key=_group_sort_key)

    lines = [
        f"| Benchmark ({head_sha}) | Statistic | Value |",
        "|---|---|---|",
    ]

    for display_name, params in sorted_keys:
        label = f"{display_name} ({params})" if params else display_name

        for i, (class_name, method_name, value) in enumerate(
            groups[(display_name, params)]
        ):
            bench_col = label if i == 0 else ""
            stat_col = _method_display_name(
                class_name=class_name, method_name=method_name
            )
            lines.append(f"| {bench_col} | {stat_col} | {value} |")

    return "\n".join(lines)


def _method_display_name(*, class_name: str, method_name: str) -> str:
    """Return the class-specific method label when its workload is verified."""
    return _CLASS_METHOD_DISPLAY.get(
        (class_name, method_name), _METHOD_DISPLAY.get(method_name, method_name)
    )


def display_names(benchmark_name: str) -> tuple[str, str]:
    """Return the labels the comparison table gives an ASV benchmark.

    Args:
        benchmark_name: ASV benchmark name, `module.Class.method`.

    Returns:
        The table's benchmark label and statistic label.

    """
    class_name, method_name = _canonical_names(benchmark_name)
    return (
        _CLASS_DISPLAY.get(class_name, class_name),
        _method_display_name(class_name=class_name, method_name=method_name),
    )


def display_sort_key(benchmark_name: str) -> tuple[int, str, NaturalSortKey, int, str]:
    """Return a key that orders ASV benchmarks as the comparison table orders rows.

    Args:
        benchmark_name: ASV benchmark name, `module.Class.method`.

    Returns:
        A key ordering by benchmark label, then statistic, then name.

    """
    class_name, method_name = _canonical_names(benchmark_name)
    return (
        *_group_sort_key((_CLASS_DISPLAY.get(class_name, class_name), "")),
        _METHOD_SORT.get(method_name, len(_METHOD_SORT)),
        benchmark_name,
    )


def _canonical_names(benchmark_name: str) -> tuple[str, str]:
    """Return the class and method a benchmark name is tabulated under."""
    class_name, method_name = benchmark_name.split(".")[-2:]
    return class_name, _METHOD_ALIASES.get(method_name, method_name)


def _group_sort_key(group: tuple[str, str]) -> GroupSortKey:
    """Sort known families canonically and parameters by their numeric value."""
    display_name, params = group
    return (
        _DISPLAY_SORT.get(display_name, len(_DISPLAY_SORT)),
        display_name.casefold(),
        _natural_sort_key(params),
    )


def _natural_sort_key(value: str) -> NaturalSortKey:
    """Return a key that orders embedded numbers numerically, not lexically."""
    return tuple(
        (0, float(part)) if _NATURAL_SORT_RE.fullmatch(part) else (1, part.casefold())
        for part in _NATURAL_SORT_RE.split(value)
        if part
    )


def _parse_raw_entries(
    result_file: Path,
) -> list[tuple[str, str, str, str]]:
    """Parse an ASV result JSON into (class, method, params, formatted_value) tuples."""
    return [
        (
            class_name,
            method_name,
            params,
            _format_value(bench_name=method_name, value=value),
        )
        for (class_name, method_name, params), value in _parse_raw_values(
            result_file
        ).items()
    ]


def _parse_raw_values(
    result_file: Path,
) -> dict[tuple[str, str, str], float]:
    """Parse an ASV result JSON into a (class, method, params) → raw value dict."""
    data: _AsvResultData = json.loads(result_file.read_text(encoding="utf-8"))
    results: dict[str, _AsvResultEntry] = data.get("results", {})

    values_by_key: dict[tuple[str, str, str], float] = {}

    for bench_name, values in results.items():
        if not values or values[0] is None:
            continue

        name_match = _BENCH_NAME_RE.match(bench_name)
        if not name_match:
            continue

        class_name, method_name, _ = name_match.groups()
        method_name = _METHOD_ALIASES.get(method_name, method_name)
        raw_values = values[0]
        params_list = values[1] if len(values) > 1 else []

        if params_list:
            for idx, combo_str in enumerate(_expand_params(params_list)):
                if idx < len(raw_values):
                    value = raw_values[idx]
                    if value is not None:
                        values_by_key[(class_name, method_name, combo_str)] = value
        elif (
            isinstance(raw_values, list)
            and len(raw_values) == 1
            and raw_values[0] is not None
        ):
            values_by_key[(class_name, method_name, "")] = raw_values[0]

    return values_by_key


def _get_commit_hash(result_file: Path) -> str:
    """Return the full commit hash stored in an ASV result file."""
    data: _AsvResultData = json.loads(result_file.read_text(encoding="utf-8"))
    return data.get("commit_hash", "unknown")


def _expand_params(params: list[list[str]]) -> list[str]:
    """Expand parameter lists into comma-separated combination strings."""
    if not params:
        return []
    if len(params) == 1:
        return [str(v) for v in params[0]]
    combos = [str(v) for v in params[0]]
    for dim in params[1:]:
        combos = [f"{c}, {v}" for c in combos for v in dim]
    return combos


def _format_value(*, bench_name: str, value: float) -> str:
    """Format benchmark values with compact units and rounded durations."""
    method_name = bench_name.rsplit(".", 1)[-1]
    metric_formats = {
        "track_host_ms_per_period_regime": "{:.3g} ms",
        "track_second_call_compiles": "{:.0f}",
    }
    if method_name in metric_formats:
        return metric_formats[method_name].format(value)
    if (
        "peakmem" in bench_name
        or "gpu_peak_mem" in bench_name
        or "track_peak_gpu_mem" in bench_name
    ):
        return f"{value / 1e9:.3g} GB" if abs(value) >= 1e9 else f"{value / 1e6:.3g} MB"
    if not math.isfinite(value) or not value:
        return f"{value:.3g} s"
    rounded_magnitude = float(f"{abs(value):.3g}")
    if rounded_magnitude >= 60:
        minutes, seconds = divmod(round(abs(value)), 60)
        sign = "-" if value < 0 else ""
        return f"{sign}{minutes}:{seconds:02d} min"
    if rounded_magnitude >= 1:
        scale, unit = 1, "s"
    elif rounded_magnitude >= 0.001:
        scale, unit = 1000, "ms"
    else:
        scale, unit = 1e6, "µs"
    return f"{value * scale:.3g} {unit}"


def _format_raw_comment(
    *,
    head_sha: str,
    raw_md: str,
    baseline_note: str | None = None,
) -> str:
    """Format the full PR comment body for raw results (no baseline)."""
    retrieval_failed = baseline_note is not None and "retrieval failed" in baseline_note
    heading = (
        "### Benchmark results (HEAD only — baseline retrieval failed)"
        if retrieval_failed
        else "### Benchmark results (HEAD only — no baseline comparison available)"
    )
    note = baseline_note or (
        "No merge-base results found locally. "
        "Run benchmarks on main first for a comparison."
    )
    return "\n".join(
        [
            _MARKER,
            f"<!-- head-sha:{head_sha} -->",
            "",
            heading,
            "",
            raw_md,
            "",
            f"*{note}*",
        ]
    )


def _upsert_pr_comment(body: str) -> None:
    """Create or update the benchmark PR comment via ``gh``."""
    pr_number = _get_current_pr_number()
    if pr_number is None:
        print("No open PR found for the current branch. Skipping comment.")
        sys.exit(0)

    existing_id = _find_marker_comment(pr_number)

    if existing_id is not None:
        _run_gh(
            [
                "gh",
                "api",
                "--method",
                "PATCH",
                f"repos/{{owner}}/{{repo}}/issues/comments/{existing_id}",
                "-f",
                f"body={body}",
            ],
            check=True,
        )
    else:
        _run_gh(
            [
                "gh",
                "pr",
                "comment",
                str(pr_number),
                "--body",
                body,
            ],
            check=True,
        )


def _run_gh(
    cmd: list[str],
    **kwargs: Unpack[_GhRunKwargs],
) -> subprocess.CompletedProcess[str | bytes]:
    """Run a ``gh`` CLI command, raising a clear error if gh is missing."""
    try:
        return subprocess.run(cmd, **kwargs)
    except FileNotFoundError:
        print(
            "The GitHub CLI (gh) is not installed. "
            "Install it from https://cli.github.com/ and run `gh auth login`."
        )
        sys.exit(1)


def _get_current_pr_number() -> int | None:
    """Return the PR number for the current branch, or None.

    Checks the ``GITHUB_PR_NUMBER`` environment variable first (set by the
    benchmark-pr workflow), falling back to ``gh pr view`` for local use.
    """
    env_number = os.environ.get("GITHUB_PR_NUMBER")
    if env_number:
        try:
            return int(env_number)
        except ValueError:
            pass

    result = _run_gh(
        [
            "gh",
            "pr",
            "view",
            "--json",
            "number",
            "--jq",
            ".number",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    try:
        return int(result.stdout.strip())
    except ValueError:
        return None


def _find_marker_comment(pr_number: int) -> int | None:
    """Find the comment ID with our marker on the given PR, or None."""
    result = _run_gh(
        [
            "gh",
            "api",
            f"repos/{{owner}}/{{repo}}/issues/{pr_number}/comments",
            "--paginate",
            "--jq",
            f'[.[] | select(.body | contains("{_MARKER}"))][0].id',
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return None
    try:
        return int(result.stdout.strip())
    except ValueError:
        return None


def _get_full_hash(ref: str) -> str:
    """Return the full hash for a git ref."""
    return subprocess.run(
        ["git", "rev-parse", ref],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _find_machine_dir(results_dir: Path) -> Path | None:
    """Return the first machine directory under results_dir, or None."""
    if not results_dir.is_dir():
        return None
    for path in results_dir.iterdir():
        if path.is_dir():
            return path
    return None


def _find_result_file(
    *,
    machine_dir: Path,
    short_hash: str,
) -> Path | None:
    """Return the first result file matching the short hash, or None."""
    matches = [
        p for p in machine_dir.glob(f"{short_hash}*.json") if "-compare" not in p.name
    ]
    return matches[0] if matches else None


def _find_latest_result_file(machine_dir: Path) -> Path | None:
    """Return the most recently modified result file, or None.

    Fallback when ``--set-commit-hash`` did not produce a file matching
    HEAD. ASV may store results under a different commit hash depending
    on how it resolves the configured branches.
    """
    candidates = [
        p
        for p in machine_dir.glob("*.json")
        if p.name != "machine.json" and "-compare" not in p.name
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _ensure_head_result(
    *,
    machine_dir: Path,
    head_sha: str,
    head_sha_full: str,
) -> Path:
    """Ensure a result file exists under HEAD's hash.

    ASV ignores ``--set-commit-hash`` when iterating over configured
    branches, storing results under the main-branch commit instead.
    When no file matches HEAD, copy the most recent result file and
    retag it so downstream tools can find two distinct commits.
    """
    existing = _find_result_file(machine_dir=machine_dir, short_hash=head_sha)
    if existing is not None:
        return existing

    latest = _find_latest_result_file(machine_dir)
    if latest is None:
        print("No ASV results found. Run `asv-run` first.")
        sys.exit(1)

    old_prefix = latest.name.split("-", 1)[0]
    new_path = latest.parent / latest.name.replace(old_prefix, head_sha, 1)

    data: dict[str, JSONValue] = json.loads(latest.read_text(encoding="utf-8"))
    data["commit_hash"] = head_sha_full
    new_path.write_text(json.dumps(data, indent=4), encoding="utf-8")

    return new_path


def _fetch_baseline_from_site(
    *,
    machine_dir: Path,
    base_sha: str,
) -> Path | None:
    """Download merge-base results from the published benchmark site.

    The main-branch workflow publishes ASV results to the github.io repo.
    This function discovers the matching file through GitHub's public contents
    API and downloads it into the local ``.asv/results/`` directory. Public
    HTTP avoids coupling this read to cross-repository Git credentials.

    Args:
        machine_dir: Local ASV machine results directory.
        base_sha: Short (8-char) hash of the merge-base commit.

    Returns:
        Path to the copied result file, or None if not found.

    """
    machine_name = machine_dir.name
    print(f"Fetching baseline results for {base_sha} from published benchmarks...")
    machine_url = (
        f"{_SITE_CONTENTS_API}/{_SITE_RESULTS_SUBDIR}/{quote(machine_name, safe='')}"
    )
    listing_bytes = _fetch_public_url(url=machine_url, description="result listing")
    try:
        listing: JSONValue = json.loads(listing_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise _BaselineFetchError(
            f"Published benchmark result listing was not valid JSON: {error}"
        ) from error

    if not isinstance(listing, list):
        raise _BaselineFetchError(
            "Published benchmark result listing had an unexpected response shape."
        )

    matches = sorted(
        (
            entry
            for entry in listing
            if isinstance(entry, dict)
            and isinstance(entry.get("name"), str)
            and entry["name"].startswith(base_sha)
            and entry["name"].endswith(".json")
            and "-compare" not in entry["name"]
            and isinstance(entry.get("download_url"), str)
        ),
        key=lambda entry: entry["name"],
    )
    if not matches:
        print(f"No result file for {base_sha} on published site.")
        return None

    match = matches[0]
    result_bytes = _fetch_public_url(
        url=match["download_url"],
        description=f"result file {match['name']}",
    )
    dst = machine_dir / match["name"]
    dst.write_bytes(result_bytes)
    print(f"Downloaded baseline {match['name']} to {machine_dir}")
    return dst


def _fetch_public_url(*, url: str, description: str) -> bytes:
    """Fetch a public benchmark-site URL, retrying with observable errors."""
    if urlsplit(url).scheme != "https":
        raise _BaselineFetchError(f"Refusing non-HTTPS published benchmark URL: {url}")

    last_error = ""
    request = Request(  # noqa: S310 - scheme is restricted to HTTPS above.
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "pylcm-benchmark-comment",
        },
    )
    for attempt in range(1, _BASELINE_FETCH_ATTEMPTS + 1):
        try:
            with urlopen(  # noqa: S310 - request URL is validated above.
                request, timeout=30
            ) as response:
                return response.read()
        except OSError as error:
            last_error = str(error)
            print(
                f"Published-baseline {description} attempt "
                f"{attempt}/{_BASELINE_FETCH_ATTEMPTS} failed: {last_error}"
            )

    raise _BaselineFetchError(
        f"Could not retrieve published benchmark {description} after "
        f"{_BASELINE_FETCH_ATTEMPTS} attempts: {last_error}"
    )


if __name__ == "__main__":
    post_pr_comment()
