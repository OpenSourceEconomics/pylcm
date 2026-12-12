"""Immutable requests and results for a production candidate's unoptimized IR."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated

from beartype import beartype
from beartype.vale import IsInstance

from _lcm.beartype_conf import MODEL_CONF
from _lcm.typing import JSONValue, LoweringDescriptor
from lcm.exceptions import ExecutionPlanningError
from lcm.typing import RegimeName

# Execution-axis widths by axis name, as a `frozendict`.
type CandidateWidths = Annotated[Mapping[str, int], IsInstance[frozendict]]


@beartype(conf=MODEL_CONF)
@dataclass(frozen=True, kw_only=True)
class PeriodCandidate:
    """Select an exact primary width candidate from the production ranked frontier."""

    regime: RegimeName
    """Regime name in the model's solve graph."""
    step: int
    """Zero-based step of the solve; see `Model.step_of`."""
    core: str
    """Named core selected by the solve's retention policy."""
    widths: CandidateWidths
    """Exact execution-axis widths, by axis name."""

    def __post_init__(self) -> None:
        if type(self.step) is not int or self.step < 0:
            raise ExecutionPlanningError(
                "Candidate step must be a nonnegative integer."
            )
        if not self.regime or not self.core:
            raise ExecutionPlanningError("Candidate regime and core must be nonempty.")
        if any(type(width) is not int or width <= 0 for width in self.widths.values()):
            raise ExecutionPlanningError("Candidate widths must be positive integers.")


@dataclass(frozen=True, kw_only=True)
class LoweredPeriodCandidate:
    """Own unoptimized IR bytes and immutable facts, without a live JAX program.

    Lowering does not establish compiler memory, admission or physical residency.
    Current preparation may initialize a backend and allocate zero templates.
    """

    manifest: frozendict[str, LoweringDescriptor | JSONValue]
    """Copied descriptor facts, including explicit unavailable measurements.

    Construction freezes every value into a read-only `LoweringDescriptor`.
    """
    stablehlo: bytes
    """Exact UTF-8 StableHLO text, with no normalization of source locations."""

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "manifest",
            frozendict(
                {key: _freeze_descriptor(value) for key, value in self.manifest.items()}
            ),
        )
        if type(self.stablehlo) is not bytes:
            raise ExecutionPlanningError("StableHLO must be owned immutable bytes.")


def _freeze_descriptor(value: LoweringDescriptor | JSONValue) -> LoweringDescriptor:
    """Copy immutable descriptor containers and reject every live payload type."""
    if value is None or (
        isinstance(value, str | int | bytes) and type(value) in (str, bool, int, bytes)
    ):
        return value
    if isinstance(value, Mapping):
        return frozendict(
            {
                _freeze_descriptor(key): _freeze_descriptor(child)
                for key, child in value.items()
            }
        )
    if isinstance(value, tuple):
        return tuple(_freeze_descriptor(child) for child in value)
    if isinstance(value, frozenset):
        return frozenset(_freeze_descriptor(child) for child in value)
    raise ExecutionPlanningError(f"Unsupported live descriptor payload: {type(value)}")
