"""The host record of one regime-period that backward induction reports on.

Its own module so that the solve's result type can name it without importing
the diagnostics, which import that type.
"""

from dataclasses import dataclass
from typing import Literal

from _lcm.solution.feasibility import ContinuationReadCounts, FeasibilityCounts
from _lcm.typing import RegimeName
from lcm.typing import BoolND


@dataclass(frozen=True)
class _DiagnosticRow:
    """Metadata captured during the backward-induction loop.

    Native scalar counters and the NaN/Inf flags become host metadata at the
    period barrier, so completed rows retain no device buffers. State-action
    space, regime params and the `compute_intermediates` closure are
    reconstructed on the failure path from `regimes` and `flat_params`, at the
    barrier of the first period with a NaN row.
    """

    regime_name: RegimeName
    """Name of the regime whose V-array this row summarises."""
    period: int
    """Period index in the backward-induction loop."""
    age: float
    """Internal time coordinate, read from exact host values."""
    time_kind: Literal["age", "period"] = "age"
    """Meaning of the coordinate in reports."""

    feasibility_counts: FeasibilityCounts | tuple[int, int] | None = None
    """Native counts, moved to host metadata at the period's existing barrier."""
    continuation_read_counts: ContinuationReadCounts | tuple[int, int] | None = None
    """One paired-read summary, copied once at the period barrier."""
    has_nan: BoolND | bool | None = None
    """Whether the row's V holds a NaN; a host bool once the barrier has passed."""
    has_inf: BoolND | bool | None = None
    """Whether the row's V holds an Inf; a host bool once the barrier has passed."""
