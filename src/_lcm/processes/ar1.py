"""The base and the numerical machinery of the AR(1) processes `lcm.processes` exposes.

`TauchenAR1Process`, `RouwenhorstAR1Process` and
`TauchenNormalMixtureAR1Process` each pair a node grid with the transition
matrix its discretization implies; `_AR1Process` is what they share, and the
scaled-density and innovation-quadrature helpers serve the supplied-node rules.
"""

from abc import abstractmethod
from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Int

from _lcm.dtypes import canonical_float_dtype
from _lcm.grids.base import UserVector, fail_if_not_a_numeric_vector
from _lcm.processes.base import (
    _ContinuousStochasticProcess,
    sealed,
)
from _lcm.typing import PRNGKeyND
from lcm.exceptions import GridInitializationError
from lcm.state_conditioned import StateConditioned
from lcm.typing import (
    Float1D,
    FloatND,
    IntND,
    ParameterName,
    ScalarFloat,
)

type _ScalarIntArray = Int[jax.Array, ""]

type TransitionRule = Literal["midpoint", "innovation_quadrature", "density"]


@dataclass(frozen=True, kw_only=True)
class _AR1Process(_ContinuousStochasticProcess):
    """Base for AR(1) processes — draw depends on previous value."""

    rho: float | StateConditioned | None = None
    """Persistence parameter of the stationary AR(1) process."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.rho, float):
            self.fail_if_nonstationary_rho(rho=self.rho)

    def fail_if_nonstationary_rho(self, *, rho: float | FloatND) -> None:
        """Reject persistence that cannot place a stationary grid at entry."""
        values = np.asarray(rho)
        if not np.all((values > -1) & (values < 1)):
            msg = (
                f"{type(self).__name__} with rho={rho} has no stationary distribution "
                "to place a grid on: unit-root or explosive persistence requires "
                "a process on user-supplied nodes."
            )
            raise GridInitializationError(msg)

    def _fail_if_invalid_values(
        self,
        *,
        label: str,
        law: frozendict[ParameterName, float | FloatND | IntND],
    ) -> None:
        """Also refuse an innovation that is certain, if the grid cannot hold it."""
        super()._fail_if_invalid_values(label=label, law=law)
        if self._innovation_is_certain(law):
            self._fail_with_certain_innovation(label=label)

    def _innovation_is_certain(
        self, law: frozendict[ParameterName, float | FloatND | IntND]
    ) -> bool:
        """Whether the parameters known so far give an innovation without variance."""
        return "sigma" in law and bool(np.any(np.asarray(law["sigma"]) == 0))

    def _fail_with_certain_innovation(self, *, label: str) -> None:
        """Raise, because every node of a stationary grid lies at the long-run mean."""
        msg = (
            f"{label}: the innovation has a standard deviation of zero "
            f"({self._scale_names}). All nodes then lie at the long-run mean, and no "
            "other value of the process can be represented. Use a small positive "
            "standard deviation, or `TauchenAR1Process.on_nodes(...)` with "
            '`transition_rule="innovation_quadrature"`, whose nodes do not depend '
            "on it."
        )
        raise GridInitializationError(msg)

    @property
    def _scale_names(self) -> str:
        """The standard deviations of the law, for error messages."""
        return ", ".join(
            f"`{name}`" for name in self._param_field_names if name.startswith("sigma")
        )

    @abstractmethod
    def draw_shock(
        self,
        *,
        params: frozendict[str, ScalarFloat],
        key: PRNGKeyND,
        current_value: ScalarFloat,
    ) -> ScalarFloat: ...


def _rounded_sum_with_error(
    *, left: FloatND, right: FloatND
) -> tuple[FloatND, FloatND]:
    """Two-sum with explicit rounding boundaries, also under XLA reassociation."""
    total = sealed(left + right)
    right_part = sealed(total - left)
    left_error = sealed(left - sealed(total - right_part))
    right_error = sealed(right - right_part)
    return total, sealed(left_error + right_error)


type _ScaledFloat = tuple[FloatND, IntND]
# A normalized mantissa and an unrestricted binary exponent.


def _scaled_float(value: FloatND) -> _ScaledFloat:
    """Decompose stored finite bits without flushing subnormal inputs.

    Arithmetic acts only on normal mantissas. In particular, a product's low
    word need not be representable in the physical units of the state axis.
    """
    info = jnp.finfo(value.dtype)
    integer = jnp.dtype(f"uint{info.bits}")
    bits = jax.lax.bitcast_convert_type(value, integer)
    fraction = bits & integer.type(2**info.nmant - 1)
    exponent = (bits >> info.nmant) & integer.type(
        2 ** (info.bits - info.nmant - 1) - 1
    )
    negative = (bits >> (info.bits - 1)) != 0
    normal = 0.5 + fraction.astype(value.dtype) * 2.0 ** -(info.nmant + 1)
    subnormal, subnormal_exponent = jnp.frexp(fraction.astype(value.dtype))
    mantissa = jnp.where(exponent != 0, normal, subnormal)
    power = jnp.where(
        exponent != 0,
        exponent.astype(jnp.int32) - (info.maxexp - 2),
        subnormal_exponent + info.minexp - info.nmant,
    )
    mantissa = jnp.where(negative, -mantissa, mantissa)
    return mantissa, jnp.where(mantissa != 0, power, -100_000)


def _normalize_scaled(*, mantissa: FloatND, exponent: IntND) -> _ScaledFloat:
    """Normalize arithmetic on ordinary-sized mantissas, keeping true zeros."""
    normalized, shift = jnp.frexp(mantissa)
    return normalized, jnp.where(normalized != 0, exponent + shift, -100_000)


def _scaled_two_sum(
    *, left: _ScaledFloat, right: _ScaledFloat
) -> tuple[_ScaledFloat, _ScaledFloat]:
    """Return exact high/low words without scaling a small term out of range.

    Disjoint significands are already an expansion and stay separate. When
    they overlap, aligning by at most one precision plus two bits keeps every
    TwoSum intermediate normal; the returned words are normalized separately.
    """
    left_m, left_e = left
    right_m, right_e = right
    left_is_larger = left_e >= right_e
    high_m = jnp.where(left_is_larger, left_m, right_m)
    high_e = jnp.maximum(left_e, right_e)
    low_m = jnp.where(left_is_larger, right_m, left_m)
    low_e = jnp.minimum(left_e, right_e)
    limit = jnp.finfo(high_m.dtype).nmant + 3
    distance = high_e - low_e
    power = -jnp.minimum(distance, limit)
    info = jnp.finfo(high_m.dtype)
    integer = jnp.dtype(f"int{info.bits}")
    factor = jax.lax.bitcast_convert_type(
        (power.astype(integer) + info.maxexp - 1) << info.nmant, high_m.dtype
    )
    total, error = _rounded_sum_with_error(left=high_m, right=sealed(low_m * factor))
    total_m, total_e = _normalize_scaled(mantissa=total, exponent=high_e)
    error_m, error_e = _normalize_scaled(mantissa=error, exponent=high_e)
    separated = distance > limit
    return (
        (jnp.where(separated, high_m, total_m), jnp.where(separated, high_e, total_e)),
        (jnp.where(separated, low_m, error_m), jnp.where(separated, low_e, error_e)),
    )


def _scaled_sum(terms: tuple[_ScaledFloat, ...]) -> _ScaledFloat:
    """Grow an exact, fixed-length nonoverlapping floating expansion.

    Each insertion retains every TwoSum residual. Only after all cancellation
    do we round to its largest nonzero word. Its sign is the sign of the exact
    sum; the omitted nonoverlapping tail is below working relative precision.
    The number of terms is bounded by the affine formula, independent of grid
    size and exponent range. No integer accumulator or arbitrary precision is
    used in production.
    """
    expansion: tuple[_ScaledFloat, ...] = (terms[0],)
    for term in terms[1:]:
        carry = term
        residuals: tuple[_ScaledFloat, ...] = ()
        for component in expansion:
            carry, error = _scaled_two_sum(left=carry, right=component)
            residuals = (*residuals, error)
        expansion = (*residuals, carry)
    largest = expansion[0]
    for mantissa, exponent in expansion[1:]:
        largest = (
            jnp.where(mantissa != 0, mantissa, largest[0]),
            jnp.where(mantissa != 0, exponent, largest[1]),
        )
    return largest


def _scaled_product_words(
    *, left: FloatND, right: FloatND
) -> tuple[_ScaledFloat, _ScaledFloat]:
    """Retain the product residual on normalized mantissas (Dekker).

    All splitting and error products stay normal even when the physical
    product or its low word would overflow or underflow. Rounding barriers
    prevent contraction/reassociation from deleting the error word.
    """
    left_m, left_e = _scaled_float(left)
    right_m, right_e = _scaled_float(right)
    factor = 2.0 ** ((jnp.finfo(left.dtype).nmant + 2) // 2) + 1.0
    left_split = sealed(left_m * factor)
    left_high = sealed(left_split - sealed(left_split - left_m))
    left_low = sealed(left_m - left_high)
    right_split = sealed(right_m * factor)
    right_high = sealed(right_split - sealed(right_split - right_m))
    right_low = sealed(right_m - right_high)
    product = sealed(left_m * right_m)
    error = sealed(sealed(left_high * right_high) - product)
    error = sealed(error + sealed(left_high * right_low))
    error = sealed(error + sealed(left_low * right_high))
    error = sealed(error + sealed(left_low * right_low))
    return (
        _normalize_scaled(mantissa=product, exponent=left_e + right_e),
        _normalize_scaled(mantissa=error, exponent=left_e + right_e),
    )


def _scaled_to_float(value: _ScaledFloat) -> FloatND:
    """Round only the final result, including subnormals, from its IEEE bits.

    Integer round-to-nearest/even avoids an intermediate subnormal float being
    flushed before its last power-of-two scaling on an accelerator.
    """
    mantissa, exponent = value
    info = jnp.finfo(mantissa.dtype)
    integer = jnp.dtype(f"uint{info.bits}")
    bits = jax.lax.bitcast_convert_type(mantissa, integer)
    sign = bits & integer.type(1 << (info.bits - 1))
    fraction = bits & integer.type(2**info.nmant - 1)
    significand = fraction | integer.type(1 << info.nmant)
    shift = jnp.clip(info.minexp + 1 - exponent, 1, info.nmant + 1).astype(integer)
    truncated = significand >> shift
    mask = (integer.type(1) << shift) - integer.type(1)
    lost = significand & mask
    halfway = integer.type(1) << (shift - integer.type(1))
    rounded = truncated + (
        (lost > halfway) | ((lost == halfway) & ((truncated & 1) != 0))
    ).astype(integer)
    normal = (
        (
            jnp.clip(exponent, info.minexp + 1, info.maxexp).astype(integer)
            + integer.type(info.maxexp - 2)
        )
        << info.nmant
    ) | fraction
    magnitude = jnp.where(exponent <= info.minexp, rounded, normal)
    infinity = integer.type((2 ** (info.bits - info.nmant - 1) - 1) << info.nmant)
    magnitude = jnp.where(exponent > info.maxexp, infinity, magnitude)
    magnitude = jnp.where(
        (exponent < info.minexp - info.nmant) | (mantissa == 0),
        integer.type(0),
        magnitude,
    )
    return jax.lax.bitcast_convert_type(sign | magnitude, mantissa.dtype)


def _scaled_density_ratio_words(
    *, left: _ScaledFloat, right: _ScaledFloat, sigma: _ScaledFloat, factor: float
) -> _ScaledFloat:
    """Retain a coefficient in scaled form until its directional product."""
    left_m, left_e = left
    right_m, right_e = right
    sigma_m, sigma_e = sigma
    return _normalize_scaled(
        mantissa=factor * left_m * right_m / sigma_m**2,
        exponent=left_e + right_e - 2 * sigma_e,
    )


def _density_contrasts_and_gap(
    operands: tuple[Float1D, FloatND, FloatND, FloatND, FloatND],
) -> tuple[Float1D, _ScaledFloat, _ScaledFloat, _ScalarIntArray]:
    """Center on the exact nearest node and retain the complete affine residual."""
    nodes, location, rho, source, sigma = operands
    product_high, product_low = _scaled_product_words(left=rho, right=source)
    mean_terms = (_scaled_float(location), product_high, product_low)
    negative_mean_terms = tuple((-m, e) for m, e in mean_terms)
    node_m, node_e = _scaled_float(nodes)
    offsets = _scaled_sum(((node_m, node_e), *negative_mean_terms))
    # Stored subnormal nodes can compare as zero in accelerator arithmetic.
    # Compare normal expansion signs, and keep the selected identity as an index.
    above = offsets[0] >= 0
    first_above = jnp.where(jnp.any(above), jnp.argmax(above), len(nodes) - 1)
    upper = jnp.clip(first_above, 1, len(nodes) - 1)
    lower = upper - 1
    low_m, low_e = _scaled_float(nodes[lower])
    high_m, high_e = _scaled_float(nodes[upper])
    midpoint_residual = _scaled_sum(
        ((low_m, low_e - 1), (high_m, high_e - 1), *negative_mean_terms)
    )
    center_index = jnp.where(midpoint_residual[0] < 0, upper, lower)
    center = nodes[center_index]
    center_m, center_e = _scaled_float(center)
    half_gap = _scaled_sum(((node_m, node_e - 1), (-center_m, center_e - 1)))
    residual = _scaled_sum(
        ((node_m, node_e - 1), (center_m, center_e - 1), *negative_mean_terms)
    )
    contrast_words = _scaled_density_ratio_words(
        left=half_gap, right=residual, sigma=_scaled_float(sigma), factor=-2.0
    )
    is_reference = jnp.arange(len(nodes)) == center_index
    contrast_words = (
        jnp.where(is_reference, 0.0, contrast_words[0]),
        contrast_words[1],
    )
    contrasts = _scaled_to_float(contrast_words)
    return contrasts, half_gap, contrast_words, center_index


def _normal_density_row(
    operands: tuple[Float1D, FloatND, FloatND, FloatND, FloatND],
) -> Float1D:
    """Evaluate the preserved represented-input density row."""
    return jax.nn.softmax(_density_contrasts_and_gap(operands)[0])


def _prepare_innovation_quadrature(
    *,
    transition_rule: TransitionRule,
    n_quadrature: int | None,
    innovation_nodes: UserVector | None,
    innovation_weights: UserVector | None,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Validate the rule's inputs and freeze a standardized innovation measure."""
    supplied = innovation_nodes is not None or innovation_weights is not None
    if transition_rule != "innovation_quadrature":
        if n_quadrature is not None or supplied:
            raise GridInitializationError(
                "Quadrature inputs require innovation_quadrature."
            )
        return (), ()
    if supplied:
        if (
            innovation_nodes is None
            or innovation_weights is None
            or n_quadrature is not None
        ):
            raise GridInitializationError(
                "Supply both innovation arrays, or n_quadrature."
            )
        for name, value in (
            ("innovation_nodes", innovation_nodes),
            ("innovation_weights", innovation_weights),
        ):
            fail_if_not_a_numeric_vector(
                value=value, argument=name, example=f"{name}=jnp.array([0.0])"
            )
        points = np.asarray(innovation_nodes, dtype=canonical_float_dtype())
        weights = np.asarray(innovation_weights, dtype=canonical_float_dtype())
    else:
        count = 9 if n_quadrature is None else n_quadrature
        if isinstance(count, bool) or count < 1:
            raise GridInitializationError("n_quadrature must be a positive integer.")
        points, weights = np.polynomial.hermite_e.hermegauss(count)
        points = points.astype(canonical_float_dtype())
        weights = weights.astype(canonical_float_dtype())
    if (
        not len(points)
        or points.shape != weights.shape
        or not np.isfinite(points).all()
        or not np.isfinite(weights).all()
        or not np.all(weights >= 0)
        or not np.any(weights > 0)
    ):
        raise GridInitializationError(
            "Innovation nodes and nonnegative weights must be finite, nonempty, "
            "equal-length vectors with positive total mass."
        )
    # Scaling first avoids overflow when finite relative weights have a large total.
    weights = weights / weights.max()
    weights = weights / weights.sum()
    return tuple(float(x) for x in points), tuple(float(x) for x in weights)
