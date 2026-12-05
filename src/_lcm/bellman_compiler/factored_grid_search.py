"""`FactoredGridSearch`: grid search, compiled into a plan of small dense steps."""

from dataclasses import dataclass

from _lcm.solution.contract import SolutionKernels, SolverBuildContext
from _lcm.solution.grid_search import GridSearch


@dataclass(frozen=True, kw_only=True)
class FactoredGridSearch(GridSearch):
    """Grid search whose Bellman step is factored into small dense steps.

    The solver computes the same values as `GridSearch`, to rounding. It lowers each
    regime to a factor graph of the regime's functions, rewrites it with exact rules
    (narrower scopes, split sums, expectations taken before the maximizations they do
    not depend on), and compiles the cheapest plan whose memory fits the budget.
    Simulation decides with the solve's own plan.

    A regime using a construct the compiler does not support raises
    `lcm.exceptions.UnsupportedModelError` when the model is built; it is never solved
    by another solver. A regime no plan fits the memory budget for raises it at its
    first solve.
    """

    memory_budget: int = 4 * 2**30
    """Device memory, in bytes, one period's program may use."""

    verbose: bool = False
    """Whether to print each regime's planning and admission while solving."""

    def build_period_kernels(self, *, context: SolverBuildContext) -> SolutionKernels:
        """Build the regime's factored period kernels.

        Raises:
            UnsupportedModelError: If the regime uses a construct the compiler does not
                support.
        """
        # the compiler's modules import pylcm's solver contract: load them on use
        from _lcm.bellman_compiler.pylcm_solver import (  # noqa: PLC0415
            build_factored_kernels,
        )

        return build_factored_kernels(
            build=context,
            memory_budget=self.memory_budget,
            verbose=self.verbose,
            identity=self.identity,
        )
