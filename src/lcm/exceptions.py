"""Every project-specific exception, all deriving from `PyLCMError`.

They split into initialization errors, which map a beartype violation on a
user-facing constructor onto a project-typed error, and runtime errors, which
fire from the transition, value, params, execution-planning and
solution-archive checks. Reach them through `lcm.exceptions`; the top-level
package does not re-export them.
"""

import functools
from collections.abc import Mapping
from typing import TYPE_CHECKING

# `_lcm.typing` imports this module (through `_lcm.beartype_conf`), and no
# runtime check reads the exception attributes, so the alias is imported for
# type checking only.
if TYPE_CHECKING:
    from _lcm.typing import JSONValue, PeriodToRegimeToVArr
    from lcm.typing import RegimeName


class PyLCMError(Exception):
    """Base class for all PyLCM exceptions."""


class InvalidValueFunctionError(PyLCMError):
    """Raised when the value function array is invalid.

    Attributes:
        partial_solution: Value function arrays for periods that completed
            before the error. Attached by `validate_V` so callers can save
            debug snapshots.
        diagnostics: Per-intermediate NaN fraction summary, attached by
            `validate_V` when diagnostic functions are available.
        regime_name: Regime whose value function holds the NaN, attached by
            `validate_V`.

    """

    partial_solution: PeriodToRegimeToVArr | None = None
    diagnostics: Mapping[str, JSONValue] | None = None
    regime_name: RegimeName | None = None


class InvalidRegimeTransitionProbabilitiesError(PyLCMError):
    """Raised when the regime transition probabilities are invalid."""


class InvalidStateTransitionProbabilitiesError(PyLCMError):
    """Raised when a stochastic state transition produces invalid probabilities.

    Covers a `StochasticTransition` function whose output has the wrong outcome-axis
    size, values outside [0, 1], rows that don't sum to 1, or `probs_array[…]`
    subscripts that don't match the signature parameter order.
    """


class InvalidStateTransitionError(PyLCMError):
    """Raised when a deterministic law of a discrete state leaves its grid.

    Reported for a cell where some choice is feasible: the law returns a code
    outside `0..n-1`, or a value on no node of a `DiscreteGrid(values=...)`.
    """


class OffGridStateError(PyLCMError):
    """Raised when an explicitly guarded continuous state leaves its grid."""


class InvalidInitialConditionsError(PyLCMError):
    """Raised when the initial conditions (states or regimes) are invalid."""


class NoFeasibleActionError(InvalidInitialConditionsError):
    """Raised when a simulated agent's state admits no feasible action."""


class InvalidSimulationInputError(PyLCMError):
    """Raised when caller-supplied solve artifacts cannot drive simulation.

    Covers:

    - A missing value-function array for a solution-graph continuation target.
    - A missing or mismatched replay policy where the solver's decision cannot
      be reconstructed from value functions alone.
    """


class ModelSealError(PyLCMError):
    """Raised when a name one of the model's callables reads was rebound after build.

    A model captures its callables and the globals and closure cells they read
    when it is built; its durable identity describes that captured code. A solve
    or simulation refuses to run against a rebinding rather than produce a
    result the identity would accept for the wrong model.
    """


class SolutionIntegrityError(PyLCMError):
    """Raised when a persisted solution archive fails an integrity check."""


class IncompatibleSolutionError(PyLCMError):
    """Raised when a solution uses an unsupported schema or plugin version."""


class ValueStorageError(PyLCMError):
    """Raised when solved values cannot be copied or written to their value storage."""


class ExecutionPlanningError(PyLCMError):
    """Raised when the requested execution policy cannot produce a valid plan."""


class SolverAPITypeError(PyLCMError, TypeError):
    """Raised when a solver-API boundary receives or returns a wrongly typed value."""


class UnsupportedOperationError(PyLCMError):
    """Raised when a valid model requests an unsupported runtime operation."""


class UnsupportedModelError(PyLCMError):
    """Raised when `FactoredGridSearch` cannot solve a regime of the model.

    The regime is refused rather than solved by another solver, so a model always runs
    on the solvers it declares. The message names the regime, the construct the
    factored solver does not support, and what to do instead.
    """

    def __init__(
        self, *, regime: RegimeName, reason: str, hint: str | None = None
    ) -> None:
        reason = reason.removeprefix(f"{regime}: ")
        self.regime = regime
        self.reason = reason
        self.hint = hint
        hint = hint or (
            "Declare this regime with `solver=GridSearch()`, or change the model so "
            "the regime uses only supported building blocks."
        )
        super().__init__(
            f"FactoredGridSearch does not support regime {regime!r}: {reason}. {hint}"
        )

    def __reduce__(self) -> tuple[functools.partial[UnsupportedModelError], tuple[()]]:
        """Pickle by the keyword arguments: the constructor takes no positional ones."""
        return (
            functools.partial(
                UnsupportedModelError,
                regime=self.regime,
                reason=self.reason,
                hint=self.hint,
            ),
            (),
        )


class InvalidParamsError(PyLCMError):
    """Raised when the params structure does not match the params template."""


class InvalidNameError(PyLCMError):
    """Raised when names are invalid (e.g., contain separator or are not disjoint)."""


class InvalidAdditionalTargetsError(PyLCMError):
    """Raised when the additional targets are invalid."""


class InvalidFunctionOutputError(PyLCMError):
    """Raised when a user function returns a value of the wrong kind.

    A predicate (constraint, gate or composition action availability) returns a
    Boolean, a discrete state's law an integer code, and a utility, continuous
    law or probability a number. Only the returned dtype is checked.
    """


class ModelInitializationError(PyLCMError):
    """Raised when there is an error in the model initialization."""


class ShockDeclarationError(ModelInitializationError):
    """Raised when shock laws, node rules or their readers are invalid."""


class RegimeInitializationError(ModelInitializationError):
    """Raised when there is an error in the regime initialization.

    A regime is a component of a model and is validated both at its own
    construction and again when a model finalizes it, so the same defect
    surfaces from either call. Catching `ModelInitializationError` catches
    both.
    """


class GateReadsValueError(RegimeInitializationError):
    """Raised when a `Gate` predicate reads a value of its target regime.

    A gate routes on the target's states and parameters. A decision on the
    composition that compares values is a `CompositionAction` of the regime that
    decides.
    """


class OffGridPolicyError(ModelInitializationError):
    """Raised when a solver cannot honour a state grid's declared `off_grid` rule."""


class GridInitializationError(PyLCMError):
    """Raised when there is an error in the grid initialization."""


class CategoricalDefinitionError(PyLCMError):
    """Raised when an `@categorical`-decorated class fails the contract.

    `@categorical` requires every field to be annotated as `ScalarInt`
    (the 0-d `jnp.int32` scalar pylcm produces for category codes).
    Violations are caught at decoration time, before any grid, regime,
    or derived-categorical mapping is built.
    """


class FunctionDispatchError(PyLCMError):
    """Raised when there is an error during the function dispatch."""


class OuterSearchConvergenceError(PyLCMError):
    """Raised when an adaptive outer mesh cannot resolve within its budget.

    Inference-grade continuous-outer solves must fail closed: reaching the
    node or round budget while validation-marked intervals remain raises
    instead of silently degrading the solution.
    """


class NBEGMCaseError(PyLCMError):
    """Raised when a NBEGM case-boundary or formula-piece declaration is invalid.

    Covers three families of checks:

    - Invalid boundary/piece declarations: a case split that is not one ordered
      structured comparison, a piece referencing a boundary absent from the
      function mapping, or a duplicate/missing `when`/`otherwise` side.
    - The AST/JAXPR smoothness gate: hidden branching (a Python `if`, a bare
      comparison, a piecewise primitive inside a helper) in a case's economic
      nodes.
    - The case-piece scope gate: a non-`'subsidy'` split output, a
      state-dependent piece, a non-`'jump'` boundary kind, or a boundary that
      does not compare the liquid state with a state-independent threshold.
    """


class ExactAffineKernelUnavailableError(PyLCMError):
    """Raised when a certified exact-affine operation cannot load its kernel.

    DCEGM's `ExactEnvelope` and NBEGM's `"certified"` ownership mode use exact
    arithmetic to determine which candidate delivers the highest value. The compiled
    exact-affine kernel ships as part of pylcm. If the compatible CPU or CUDA payload
    is missing or cannot be loaded for the active JAX backend, pylcm raises this error
    instead of silently using approximate floating-point comparisons.
    """


class UnsupportedDifferentiationError(PyLCMError):
    """Raised when differentiating through an operation that states no derivative.

    Some reductions work on the bit pattern of their operands so that tiny
    probabilities and huge values combine without overflow. Automatic differentiation
    reads such an operation as a constant. pylcm raises this error instead of
    returning zero, which could incorrectly suggest that an objective is locally flat.
    Derivatives of a solution or a simulation with respect to model parameters are
    not supported.
    """


class UnrepresentableOuterCandidateError(PyLCMError):
    """Raised when replay cannot reconstruct an outer candidate the solve kept.

    N-NB-EGM recovers the outer action from the post-decision target the solve
    retained. At a realized state the recovered action can reach a stock outside
    the outer state's declared domain, where no value function exists. Such a
    candidate is dropped from that agent's choice set rather than published,
    and this reports how many were dropped.
    """
