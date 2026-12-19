"""The base of the IID processes `lcm.processes` exposes.

`UniformIIDProcess`, `NormalIIDProcess`, `LogNormalIIDProcess` and
`NormalMixtureIIDProcess` each discretize a distribution whose draw does not
depend on the current node; `_IIDProcess` is what they share.
"""

from abc import abstractmethod
from dataclasses import dataclass

from _lcm.processes.base import (
    _ContinuousStochasticProcess,
)
from _lcm.typing import PRNGKeyND
from lcm.typing import ScalarFloat


@dataclass(frozen=True, kw_only=True)
class _IIDProcess(_ContinuousStochasticProcess):
    """Base for IID processes — draw does not depend on previous value."""

    @abstractmethod
    def draw_shock(
        self, *, params: frozendict[str, ScalarFloat], key: PRNGKeyND
    ) -> ScalarFloat: ...
