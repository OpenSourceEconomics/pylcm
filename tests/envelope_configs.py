"""Typed upper-envelope configurations used by parametrized model fixtures."""

from typing import Literal

from lcm.solvers import (
    EnvelopeConfig,
    ExactEnvelope,
    FUESEnvelope,
    LTMEnvelope,
    RFCEnvelope,
    SegmentEnvelope,
)

type EnvelopeName = Literal["segment", "exact", "fues", "rfc", "ltm"]


def envelope_config(value: EnvelopeName | EnvelopeConfig) -> EnvelopeConfig:
    """Return the typed configuration denoted by a compact fixture name."""
    if not isinstance(value, str):
        return value
    constructors = {
        "segment": SegmentEnvelope,
        "exact": ExactEnvelope,
        "fues": FUESEnvelope,
        "rfc": RFCEnvelope,
        "ltm": LTMEnvelope,
    }
    return constructors[value]()
