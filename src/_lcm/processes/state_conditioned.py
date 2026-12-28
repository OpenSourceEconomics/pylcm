"""Direct-CDF transition rows for state-conditioned process parameters.

The transition kernel is discretized on fixed common nodes, which span every
category's own nodes, while the per-category parameter values enter only the
transition CDF. Each row is evaluated directly at the actual time-$t$ value.

Interpolating precomputed node rows instead is wrong by an amount that does not shrink
as the grid refines: for a `sigma` small relative to the cell width, essentially all of
the conditional mass sits inside a single cell, and a row read off the neighbouring
nodes and blended puts mass where the true kernel has none.

Supported families are the CDF-binned IID normal, Tauchen AR(1) and Tauchen
normal-mixture AR(1), whose rows are a CDF evaluated on nodes that any law can be
binned on. Rouwenhorst is excluded: its transition matrix belongs to its own nodes.

Evaluated at a node with every category holding the same values, these builders
reproduce the `NormalIIDProcess(gauss_hermite=False)`, `TauchenAR1Process` and
`TauchenNormalMixtureAR1Process` rows exactly.
"""

from typing import Literal

import jax.numpy as jnp
from jax.scipy.stats.norm import cdf

from _lcm.processes.base import _standardized, sealed
from lcm.grids import DiscreteGrid
from lcm.typing import Float1D, FloatND, ScalarFloat, ScalarInt

__all__ = [
    "Family",
    "conditioned_row",
    "equal_step_normal_row",
    "gather_sigma",
    "iid_normal_row",
    "sigma_array_by_code",
    "tauchen_mixture_row",
    "tauchen_row",
]


# Process families whose row is a CDF binned on nodes any law can use. Rouwenhorst
# is absent: its transition matrix belongs to its own nodes.
type Family = Literal["iid_normal", "tauchen", "tauchen_mixture"]

# A law parameter as declared, or as the canonical 0-d array a runtime binding holds.
type _Scalar = float | ScalarFloat


def sigma_array_by_code(
    *, cond_grid: DiscreteGrid, by: frozendict[str, float]
) -> Float1D:
    """Order one parameter's per-category values by the categorical's integer **code**.

    Stacking by `Mapping` insertion order silently permutes categories whenever the code
    order differs from the insertion order; indexing the returned array by the
    conditioning state's code is therefore correct by construction. `by` must name
    exactly the categories of `cond_grid` — an extra key is a typo or a stale category,
    never a no-op.
    """
    cats, codes = cond_grid.categories, cond_grid.codes
    missing = set(cats) - set(by)
    if missing:
        msg = f"StateConditioned.by is missing categories {sorted(missing)}"
        raise ValueError(msg)
    extra = set(by) - set(cats)
    if extra:
        msg = (
            f"StateConditioned.by has categories {sorted(extra)} that are not in the "
            f"conditioning grid {sorted(cats)}"
        )
        raise ValueError(msg)
    # Runtime indexing (`gather_sigma`) uses the conditioning state's code directly,
    # which is safe because `@categorical` assigns contiguous 0..n-1 codes and
    # `DiscreteGrid` accepts only such classes — so position == code here.
    ordered = sorted(zip(codes, cats, strict=True))  # by integer code
    return jnp.asarray([by[name] for _code, name in ordered])


def conditioned_row(
    *,
    family: Family,
    nodes: Float1D,
    sigma: _Scalar,
    from_value: _Scalar,
    mu: _Scalar,
    rho: _Scalar | None = None,
) -> Float1D:
    """Dispatch to the direct-CDF row builder for the given process `family`.

    `nodes` are the fixed common nodes; `sigma`, `mu` and `rho` are the values the
    conditioning state selects, already gathered by code, or the process's own where
    a parameter is not conditioned. `mu` is the location (IID mean, AR(1) intercept)
    — dropping it misplaces the entire row. `rho` is required for Tauchen.
    """
    if family == "iid_normal":
        return iid_normal_row(nodes=nodes, mu=mu, sigma=sigma)
    if family == "tauchen":
        if rho is None:
            msg = "conditioned_row(family='tauchen') requires rho"
            raise ValueError(msg)
        return tauchen_row(
            nodes=nodes, rho=rho, sigma=sigma, from_value=from_value, mu=mu
        )
    msg = f"unsupported family {family!r} (v1: 'iid_normal' | 'tauchen')"
    raise ValueError(msg)


def gather_sigma(*, sigma_by_code: Float1D, code: int | ScalarInt) -> ScalarFloat:
    """Select the value the time-$t$ conditioning state selects, by its code."""
    return sigma_by_code[code]


def _row_from_edge_cdf(cdf_at_edges: Float1D) -> Float1D:
    """Assemble an `(n,)` probability row from CDF values at the `(n-1)` bin edges.

    First bin is the lower tail, last bin the upper tail, interior bins the CDF diffs —
    the same binning pylcm uses, so the row sums to one by construction. A single node
    has no edges and takes all probability.
    """
    dtype = cdf_at_edges.dtype
    return jnp.diff(
        cdf_at_edges, prepend=jnp.zeros(1, dtype), append=jnp.ones(1, dtype)
    )


def iid_normal_row(*, nodes: Float1D, mu: _Scalar, sigma: _Scalar) -> Float1D:
    r"""CDF-binned $N(\mu, \sigma_{s_t}^2)$ on the fixed `nodes`.

    IID: the row does not depend on the time-$t$ value. Binned on the midpoints of the
    fixed common nodes, never on nodes that move with the selected `sigma`.
    """
    return _row_from_edge_cdf(
        cdf(_standardized_midpoints(nodes=nodes, location=mu, shift=0.0, sigma=sigma))
    )


def tauchen_row(
    *,
    nodes: Float1D,
    rho: _Scalar,
    sigma: _Scalar,
    from_value: _Scalar,
    mu: _Scalar = 0.0,
) -> Float1D:
    r"""Conditional AR(1) row for $y_{t+1} = \mu + \rho y_t + \varepsilon_{t+1}$.

    With $\varepsilon_{t+1} \sim N(0, \sigma_{s_t}^2)$, evaluated directly at
    `from_value` — the time-$t$ value — rather than by interpolating node rows. The
    denominator is the innovation `sigma`, the conditional std of $y_{t+1} \mid y_t$,
    matching `TauchenAR1Process.compute_transition_probs`.

    `nodes` and `from_value` are in physical units: the axis
    `TauchenAR1Process.compute_gridpoints` returns, centred on $\mu/(1-\rho)$, so the
    conditional mean is $\mu + \rho y_t$. Stock pylcm builds the same row in demeaned
    coordinates, where the intercept vanishes. Here it does not, and dropping it
    misplaces every row unless $\mu = 0$.
    """
    shift = sealed(jnp.asarray(rho) * from_value)
    return _row_from_edge_cdf(
        cdf(_standardized_midpoints(nodes=nodes, location=mu, shift=shift, sigma=sigma))
    )


def tauchen_mixture_row(
    *,
    nodes: Float1D,
    from_value: float | ScalarFloat,
    mu: float | ScalarFloat,
    rho: float | ScalarFloat,
    p1: float | ScalarFloat,
    mu1: float | ScalarFloat,
    sigma1: float | ScalarFloat,
    mu2: float | ScalarFloat,
    sigma2: float | ScalarFloat,
) -> Float1D:
    r"""Conditional AR(1) row with two-component normal-mixture innovations.

    Each node's bin reaches to the midpoints with its neighbours, the first and
    last bins open, as in `tauchen_row`. The bins of the two components are the
    same, so the row is the average of their rows.
    """
    shift = sealed(jnp.asarray(rho) * from_value)
    below1, below2 = (
        cdf(
            _standardized_midpoints(
                nodes=nodes,
                location=mu,
                shift=shift,
                innovation_mean=innovation_mean,
                sigma=sigma,
            )
        )
        for innovation_mean, sigma in ((mu1, sigma1), (mu2, sigma2))
    )
    return _row_from_edge_cdf(p1 * below1 + (1 - p1) * below2)


def equal_step_normal_row(*, n_points: int, n_std: _Scalar) -> Float1D:
    """Normal probabilities of the bins around equally spaced nodes.

    The nodes span `n_std` standard deviations to either side of the mean, so the
    probabilities depend neither on the mean nor on the standard deviation. They
    remain valid at a standard deviation of zero, where all nodes coincide.
    """
    nodes, step = jnp.linspace(-n_std, n_std, n_points, retstep=True)
    return _row_from_edge_cdf(cdf(nodes[:-1] + 0.5 * step))


def _standardized_midpoints(
    *,
    nodes: Float1D,
    location: _Scalar,
    shift: _Scalar,
    sigma: _Scalar,
    innovation_mean: _Scalar = 0.0,
) -> Float1D:
    r"""Standardize each adjacent-node midpoint against the conditional mean.

    Return $((a + b)/2 - \mu - s - m) / \sigma$ for each adjacent node pair $(a, b)$,
    with location $\mu$, shift $s$ (the already-rounded $\rho y_t$ for an AR(1)) and
    innovation mean $m$ (nonzero for a mixture component). The physical midpoint is
    never rounded on its own: next to a nonzero offset, the exact midpoint of two
    adjacent representable nodes is not representable, and rounding it first moves a
    bin edge by half a cell — which, for an innovation scale comparable to the
    spacing, is an O(1) change in probability. Each sum therefore carries its exact
    rounding error, and the errors re-enter only after the large terms have cancelled.
    Halving before adding keeps the midpoint finite whenever both nodes are, and is
    exact for nodes in the normal range.

    When the centred distance itself overflows, the error terms are dropped and
    the boundary saturates the CDF.
    """
    halves = nodes * 0.5
    midpoint, midpoint_error = _sum_with_error(left=halves[:-1], right=halves[1:])
    mean, mean_error = _sum_with_error(
        left=jnp.asarray(location, dtype=halves.dtype),
        right=jnp.asarray(shift, dtype=halves.dtype),
    )
    mean, innovation_error = _sum_with_error(
        left=mean, right=jnp.asarray(innovation_mean, dtype=halves.dtype)
    )
    centred, centred_error = _sum_with_error(left=midpoint, right=-mean)
    correction = (centred_error + midpoint_error) - (mean_error + innovation_error)
    return _standardized(
        distance=centred + jnp.where(jnp.isfinite(centred), correction, 0.0),
        sigma=sigma,
    )


def _sum_with_error(*, left: FloatND, right: FloatND) -> tuple[FloatND, FloatND]:
    """Return the rounded sum and its exact rounding error (Knuth's two-sum)."""
    total = left + right
    right_part = total - left
    error = (left - (total - right_part)) + (right - right_part)
    return total, error
