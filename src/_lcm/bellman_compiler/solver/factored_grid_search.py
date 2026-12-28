"""`FactoredGridSearch`: grid search, compiled into a plan of small dense steps."""

from dataclasses import dataclass

from _lcm.solution.contract import SolutionKernels, SolverBuildContext
from _lcm.solution.grid_search import GridSearch
from lcm._solver_api.capabilities import SolverExecutionCapabilities


@dataclass(frozen=True, kw_only=True)
class FactoredGridSearch(GridSearch):
    """Grid search whose Bellman step is factored into small dense steps.

    The solver computes the same values as `GridSearch`, to rounding. It lowers each
    regime to a factor graph of the regime's functions, rewrites it with exact rules
    (narrower scopes, split sums, expectations taken before the maximizations they do
    not depend on), and compiles the cheapest plan whose memory fits the per-device
    budget of the model's `ExecutionConfig` (`device_memory_bytes`); when that
    budgets nothing, the first plan is taken. The plan depends on the budget and the
    device, so values can differ by rounding between them. Simulation recomputes each
    agent's choice from the stored values, as for `GridSearch`; at a near-tie the
    simulated choice can differ from the solve's argmax.

    A regime using a construct the compiler does not support raises
    `lcm.exceptions.UnsupportedModelError`; it is never solved by another solver.
    Constructs visible in the declaration (the source of a gated edge, action
    partitions, sharded states, the composition refusals) are refused when the model
    is built. The functions are lowered from the parameters' shapes, so a refusal
    that depends on what a function computes, and a regime no plan fits the memory
    budget for, arrive at the first solve.
    """

    verbose: bool = False
    """Whether to log each regime's planning and admission (`lcm` logger, INFO)."""

    def __post_init__(self) -> None:
        if self.action_refinement_steps:
            msg = (
                "FactoredGridSearch does not take `action_refinement_steps`: its "
                "plan evaluates the actions on their grids only. Use GridSearch to "
                "improve continuous actions between the grid's points."
            )
            raise ValueError(msg)
        if self.lottery_contraction:
            # the plan takes expectations where the rules allow: GridSearch's
            # contraction has no effect on the solve
            msg = (
                "FactoredGridSearch does not take `lottery_contraction`: its plan "
                "already sums each draw where the arithmetic allows."
            )
            raise ValueError(msg)

    @property
    def capabilities(self) -> SolverExecutionCapabilities:
        """Describe this configured solver without building numerical kernels."""
        return SolverExecutionCapabilities(
            required_declaration="Regime or a specialized regime",
            problem_shape="General discrete-continuous action product",
            prerequisites=(
                "Constructs the IR lowers (`UnsupportedModelError` names any other); "
                "EV1 taste shocks with one member; several members with constant "
                "Pareto weights; transition-local joint lotteries; composition "
                "actions under PCOnActions, PCOnWeight without a state, or Consent"
            ),
            main_tradeoff=(
                "Narrow tables and early expectations from exact rewrites; the "
                "first solve plans and compiles every period group"
            ),
            reduced_axes=("action_product",),
            supports_ev1_taste_shocks=True,
            supports_nonlinear_certainty_equivalent=True,
            supports_several_members=True,
        )

    def build_period_kernels(self, *, context: SolverBuildContext) -> SolutionKernels:
        """Build the regime's factored period kernels.

        Raises:
            UnsupportedModelError: If the regime uses a construct the compiler does not
                support.
        """
        # the compiler's modules import pylcm's solver contract: load them on use
        from _lcm.bellman_compiler.solver.adapter import (  # noqa: PLC0415
            build_factored_kernels,
        )

        return build_factored_kernels(
            build=context,
            verbose=self.verbose,
        )
