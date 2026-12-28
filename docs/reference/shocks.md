---
title: IID shock declarations
---

# IID shock declarations

Use `ShockGroup` to describe shocks that occur together. For example, suppose a worker's
income and bonus have a correlation of 0.4. The example below uses five integration
points for income and three for the bonus.

For two or more shocks, list each name once in `order`. PyLCM uses this order for the
columns of the draws, the rows and columns of the correlation matrix, and the columns of
the `Product` rule. Here income comes first, even though the dictionary lists the bonus
first. For one shock you can omit `order`. An incomplete or invalid order raises
`ShockDeclarationError`.

```python
from lcm import shocks as sh

joint = sh.ShockGroup(
    shocks={
        "bonus": sh.Normal(mu=0.0, sigma=0.1),
        "income": sh.Normal(mu=0.0, sigma=0.2),
    },
    order=("income", "bonus"),
    nodes=sh.Product(income=sh.GaussHermite(5), bonus=sh.GaussHermite(3)),
    correlation=((1.0, 0.4), (0.4, 1.0)),
)
```

```python
from lcm import shocks as sh

wage = sh.ShockGroup(
    shocks={"eps": sh.Normal(mu=0.0, sigma=None)},
    nodes=sh.Product(eps=sh.GaussHermite(5)),
)
nodes = wage.resolve_nodes(group_name="wage", age=40)
realised = wage.realise(nodes=nodes, params={"eps__sigma": 0.2})
realised.raise_if_invalid()
```

`params` here is the group-local namespace. A model registry supplies the enclosing
group namespace, giving `params["wage"]["eps__sigma"]`. A fixed parameter is numeric;
`None` requests a runtime parameter. A callable receives named current-state, time and
parameter inputs. `validate_dependencies` walks the caller's function DAG and refuses an
action, realised shock, next-state, choice or downstream value dependency, including
indirect dependencies. The caller supplies every group's shock names and downstream node
vocabulary so an unknown dependency cannot conceal one of these roles.

`StateConditioned(on=..., by=...)` is a category lookup for any law parameter. Bind it
with `bind_conditioning(state_grids=...)` before evaluation; lookup order follows the
conditioning grid's category codes. The mapping must name exactly those categories.

## Laws and base coordinates

- `Normal(mu, sigma)` uses one standard-normal base coordinate. Scale is nonnegative;
  zero gives a deterministic law.
- `LogNormal(mu, sigma)` exponentiates a normal variable. Its parameters describe the
  logarithm, and its scale may be zero. A nonfinite physical value is invalid.
- `Uniform(start, stop)` transforms a unit-uniform coordinate affinely. Equal endpoints
  are deterministic; reversed endpoints are refused.
- `NormalMixture(p1, mu1, sigma1, mu2, sigma2)` maps one normal-base coordinate through
  the mixture quantile. The first component has probability `p1`. Active components
  require positive scales; an inactive component may have zero scale. This contract
  excludes active point masses.
- `Discrete(categories, probs)` uses a pylcm categorical class. Fixed probabilities are
  a vector in category-code order; runtime or callable probabilities may have leading
  cell axes. Solve enumeration retains every category and multiplies its probability
  into the joint weights. A realised uniform uses half-open CDF cells and skips zero
  probabilities, including exact cutpoints and the terminal zero plateau.

Every law parameter is finite in the evaluated cell. Resolved parameter shapes must
broadcast to that cell's physical values. Probability vectors are nonnegative, have the
category count on the final axis, and sum to unity within the active dtype tolerance.
Validation never silently normalizes a malformed vector.

The mixture solver brackets a quantile between the component quantiles at its common
base probability. Log-CDF and log-survival equations retain both tails. A capacity or
floating-point failure produces an invalid status rather than an unchecked quantile. The
quantile carries no derivative rule.

Omitted `correlation` means independent base coordinates. Explicit `correlation=None`
requests runtime `corr` in the group namespace. A matrix fixes Gaussian correlation in
the shock order that `order` names. It is restricted to normal-base continuous shocks;
there is no copula or cross-group realised-draw conditioning declaration. Exact
represented PSD validation retains singular support. For a compiled runtime-correlation
call, first use `bind_correlation` to prepare its exact pivot support. This binds the
support, retaining matrix values as traced runtime parameters and preserving their
interior derivatives. The host boundary must call `validate_runtime_correlation` for
each invocation; support changes require rebinding. An unprepared traced matrix is
refused. Rounded Schur residuals cannot certify an exact zero pivot, so the exact host
check owns singular support. The rounded matrix is also checked at the active precision
before its factor is formed.

## Integration rules

`Product(**rules)` supplies one compatible rule per continuous shock, keyed by name. The
group's `order` determines columns; the last coordinate varies fastest in the tensor
product. Discrete variables are independently enumerated exactly beside the continuous
rule.

- `GaussHermite(n)` integrates the standard-normal measure. Hermite coordinates are
  multiplied by `sqrt(2)` and weights divided by `sqrt(pi)`; its analytic polynomial
  exactness is through degree `2*n-1`, subject to floating-point representation.
- `EqualSpaced(n, n_std)` has normal-base support `[-n_std, n_std]`, midpoint CDF bins
  and edge bins containing both tails. It requires adjacent endpoints.
- `EqualSpacedUniform(n)` uses the midpoints of `n` equal cells of the unit interval,
  `(i + 0.5) / n`, with equal weights.
- `MonteCarlo(n, seed)` uses equal-weight PCG64 uniforms.
- `QuasiMonteCarlo(n, seed, sequence="sobol")` uses scrambled Sobol LMS+shift points
  with a fixed bit budget and a power-of-two sample count. It retains every point in
  sequence order. Unit endpoints are opened before inverse-normal transformation. It is
  the rule for thinning a group of several shocks, whose `Product` tensor grows
  exponentially with the number of shocks.
- `UserNodes(nodes, weights)` owns a finite `(K,d)` base-coordinate matrix and `(K,)`
  weights. It preserves point order and copies mutable input arrays. Uniform coordinates
  lie in the unit interval. It cannot replace exact category enumeration.

`UserNodes` weights must be nonnegative. Negative weights raise `ShockDeclarationError`
when the rule is declared, because pylcm takes the max over shocks and samples nodes by
weight, both of which need probability weights.

MC and QMC regenerate per exact age or explicitly labelled period from a canonical
versioned seed, time-coordinate and group-name encoding. Parameters do not enter that
encoding. Their solve seed is independent of simulation randomness. Fingerprints retain
rule declarations, group and column order, exact time, numerical algorithm and library
versions, endpoint handling and the resolved point/weight bytes. Physical-law identity
is separate from node-rule identity: `has_same_laws_as` ignores the node declaration.
Joint-law comparison conservatively retains the column order named in `order` and
fingerprints callable captured semantics; a reorder cannot reinterpret correlation rows
silently.

## Typed draw inputs

`BaseInnovations(values=array)` identifies independent named coordinates before
correlation and the physical law. Normal-base coordinates must be finite; Uniform's
forward support is `[0, 1]`, and categorical bases use `[0, 1)`.
`PhysicalValues(values=array)` identifies values to invert under the producing law and
its current context. The tags retain their arrays as dynamic JAX pytree leaves; they do
not copy them into declaration metadata. Base coordinates require floating-point arrays.
Physical values use the producing law's active float dtype or int32 categorical codes.
The constructors reject integer or floating-point narrowing before JAX tracing can erase
the input dtype.

Independent physical inputs support normal, lognormal, uniform, normal-mixture and
categorical laws. Categorical physical inputs are integer category codes with positive
source probability. Their latent uniform uses the addressed residual within the source
CDF interval; it is neither a midpoint nor the category code. An interval or continuous
inverse that cannot be resolved at the active precision is invalid. Compatible
deterministic independent inputs retain the original addressed base. Independent and
full-rank continuous observations retain their supplied physical bits. The draw frame
records signed `recovery_error` in physical units: the producing forward value at the
recovered base minus the supplied observation. This describes inverse precision, not
mathematical support. Finite/support/resolution checks remain mandatory; ordinary
external values need not be exact images of a native quantile evaluation.

Correlated physical inputs require the complete physical frame alone. Partial frames and
mixed physical/base forms are refused. Complete informative frames use the same admitted
factor as the forward law, retaining addressed null coordinates. Singular joint-frame
consistency requires an exact represented forward witness for the complete supplied
frame; a rounded inverse without that witness remains unresolved. An EPS proximity check
does not establish external support. Wholly deterministic compatible frames retain all
addressed coordinates. Complete frames mixing informative and constant marginals use a
canonical producing-coordinate witness. Free coordinates retain their addressed bits;
the recovered coordinates are not a conditional latent draw. The original forward law
must reproduce every supplied physical bit, or recovery remains unresolved. A seedless
support check returns physical values and status without exporting latent coordinates.
Named base overrides use the forward transform. Supplying a value never makes it
observed by a policy.

An explicit fixed or admitted runtime correlation matrix that is exactly identity uses
the independent rules. The proof uses the current represented matrix, without an
epsilon, and is checked again when runtime correlation changes. A genuinely nonidentity
group, including a block-diagonal group, retains the complete-group physical-input
restriction; this interface does not perform component completion.

For an ordinary GridSearch simulation, `shock_paths` maps a named current shock to one
of these records. Its array has shape `(steps,)` for a common path, or `(agents, steps)`
in original initial-condition row order, one step per period in a model without
`stages`. Mapping-form `initial_conditions` can include tagged `(agents,)` entry values
on current-shock names. An entry value applies at that agent's starting step, which
includes the starting regime's stage. Subsequent draws use the seeded stream unless a
path supplies them. A path supersedes the entry value and its tag for the same name.
Current shocks in DataFrame inputs require the tagged mapping form. Untagged
current-shock arrays receive an explicit migration error. Ordinary persistent states and
transition-local state paths retain their own input interpretation.

Shape and dtype are checked at the boundary. Law support and correlated completeness are
enforced on the cells actually consumed; values before entry and unread tail cells do
not condition a draw. This does not introduce a missing-value convention. Input records
retain their original buffers through memory admission; only the current original-row
chunk is uploaded as draw operands. Native profiles carry array-free tag/dtype
prototypes, and changing a tag or value cannot reuse a stale interpretation.

Entry checks validate an explicitly observed target-only frame at the original agent's
mapped producing context, with current parameters and the resolved clock. Fixed edge
leaves survive runtime overrides of other slots; current-call values take precedence
when both bind the same slot. An unavailable producer does not evaluate its numerical
physical law. Hidden target-only inputs remain hidden during entry feasibility and are
validated by the actual final actor when consumed. Seedless feasibility helpers do not
select a policy to determine a hidden input's first producer; they explicitly refuse
that unresolved producer context.

The scalar draw producer returns exact supplied physical bits, addressed and held
independent bases, producing parameters/inputs, recovery errors and mandatory validity.
Cross-regime routing and EGM replay must preserve that producing context and bind their
own information/reconstruction contracts; a supplied input does not authorize policy
conditioning on a hidden value.

Simulation rows name the final acting regime after the decision on the composition. They
retain the period-entry regime's realized current shocks, including the inputs its
composition action observes, on that same row. A shock read by the final actor keeps its
unqualified column name; when the period-entry regime also realized that name,
`source__<name>` reports its original value on rows whose regime changed in the decision
on the composition. Source-only names keep their unqualified names. In dataframes,
missing observations and later periods without that realization contain NaN. Discrete
reports use the declared labels, or category codes with `use_categorical_codes=True`.
Raw categorical report arrays retain their integer dtype and use `-1` for missing codes.

`shock_paths` supplies draws rather than recovering a missing observation. Tagged
`BaseInnovations` hold the underlying innovation when the decision on the composition
changes the regime; a state-dependent law can turn it into different source and target
physical values. Tagged `PhysicalValues` bind the producing frame and transport its
recovered base to the target law. These reporting columns do not alter choices,
transition inputs or draws.

(current-iid-refusals)=

### Combinations not yet composed with current shocks

A group read only by `GridSearch` regimes stays on the integrated current-IID route.
`Model(...)` raises `UnsupportedOperationError` ("Current IID in regime ... is not yet
composed with ...") when a regime reading such a group also uses:

- action partitions above one (`ExecutionConfig(action_partitions=...)`);
- a `Decoupled` decision;
- invariant state blocks (`ExecutionConfig(invariant_block_widths=...)`);
- a gated value channel: gated edges out of or into the regime;
- a sharded discrete state whose law is the identity (a co-mapped state).

`Model(...)` also raises `UnsupportedOperationError` if a regime with a nonlinear
certainty equivalent leads into a regime that reads such a group. The value of the
regime that reads the group is already averaged over the shock, so the certainty
equivalent could not act on this risk. Declare the shock as an IID process state
instead, for example `NormalIIDProcess`; the certainty equivalent then reads the value
at each node. A group that the regime reads only as `next_<shock>` is not affected.

`Model.lookup_policy` raises `UnsupportedOperationError` for such a regime: a current
shock needs an explicit observation or conditional query, which the lookup does not
take. A group that an endogenous-grid regime reads is solved on the node-state axis
instead; see
[Named current-IID shocks in endogenous-grid regimes](solvers.md#current-iid-egm).

## Validity

`Realisation` is a JAX-compatible tuple of physical values, joint weights and a scalar
`valid` channel. Every consumer must enforce that status at its runtime boundary.
`raise_if_invalid()` performs this check eagerly. Compiled callers carry the channel
into their runtime checks; they must never use an invalid value or silently replace it
with a finite placeholder.

For exact categorical enumeration, `NodeSet.weights` repeats continuous weights;
`realise` multiplies the cell's categorical probabilities before integration. The
completed `Realisation.weights` is the joint integration operator.

## Model registry and compatibility

`Model(shocks={"wage": wage})` snapshots named groups as the immutable `model.shocks`
mapping. `Regime(shocks=("wage",))` references that shared declaration. Group namespaces
cannot alias regime or edge parameter roots. State, action and function names live in
separate namespaces and can also name a group. Physical shock names cannot collide with
model inputs or be redeclared by competing groups. Base address identity is the
immutable physical shock name and component, independent of group membership and node
rules. Physical values, category codes and local quadrature indices do not identify it.

The registry records each consumer phase's current-state law dependencies and domains
before broadcast pruning. Runtime slots such as `eps__sigma`, callable parameters and
`corr` remain group-local metadata; they are not added to `Model.get_params_template()`
as ordinary regime parameters. Integrated execution must explicitly project those slots
from `params[group]`, bind correlation support and enforce per-invocation exact host
correlation admission and numerical validity.

Timing is read off the regime's functions. A regime whose functions read a group's shock
`x` sees this period's realization, known at the choice. A regime that reads the group
only as `next_<shock>`, from its state transitions, sees the draw after the choice: the
group carries no axis there, and the solve integrates the transitions over its nodes and
weights. Simulation draws each agent's value from the shock's continuous law, addressed
like every other draw: the nodes serve only the solve's integration, and the draw enters
only next period's state law. Utility and constraints may not read `next_<shock>`, and a
regime reading both `x` and `next_x` of one group is refused; an IID process state
carries a realization into the next period. Each post-decision shock lowers to one fixed
node set, so the group needs continuous laws with fixed parameters, independent shocks
and a deterministic unsigned rule. A group read as a value in one regime and only as a
draw in another is refused. A `shock_paths` entry for a post-decision shock is a plain
array of physical values on or off the nodes. A transition consumes the column for its
destination's step, which includes the destination regime's stage. `repr(model)` lists,
per regime, which groups carry an axis and which are integrated out.

Registry declarations can be inspected and persisted. Ordinary GridSearch consumers bind
the current law inside their node decision and fresh simulation draw. A group that an
endogenous-grid regime reads is solved on the node-state axis instead, for every reader
of the group; `model.shocks` still lists it, published values integrate its nodes, and
simulation draws and overrides keep the rules above. See
[Named current-IID shocks in endogenous-grid regimes](solvers.md#current-iid-egm) for
the supported laws and rules. Other solver/query intersections require their
corresponding integrated producer and otherwise refuse explicitly. An unlowered physical
shock cannot silently become a free parameter.

Legacy IID state processes retain their public classes, state layouts, phase-specific
laws, transition timing and simulation draw modes. Compatibility records retain the
original joint declaration and physical-grid rule. In particular, legacy normal-mixture
CDF bins on a physical equally spaced grid are not a standard-normal base rule
transformed through mixture quantiles. Persistent processes and transition-local state
laws keep their existing consumers. An empty registry and empty regime references leave
feature-free durable fingerprints unchanged.

(phase-specific-shock-laws)=

## Different laws in the solution and in simulation

An agent can solve under a perceived law while simulated draws follow the actual law.
Give the law parameter a named function that reads a regime function declared with
`Phased(solve=..., simulate=...)`:

```python
import jax.numpy as jnp

from lcm import DiscreteGrid, InitialNodes, Model, Phased, Regime, categorical
from lcm.shocks import Discrete, GaussHermite, Normal, Product, ShockGroup
from lcm.typing import DiscreteAction, FloatND, IntND, ScalarInt


@categorical(ordered=False)
class Status:
    alive: ScalarInt


@categorical(ordered=False)
class Luck:
    bad: ScalarInt
    good: ScalarInt


@categorical(ordered=False)
class Work:
    no: ScalarInt
    yes: ScalarInt


def utility(*, work: DiscreteAction, luck: IntND, eps: FloatND) -> FloatND:
    return jnp.where(luck == Luck.good, 2.0, -1.0) * work + eps


def p_good_perceived() -> FloatND:
    return jnp.asarray(0.3)


def p_good_actual() -> FloatND:
    return jnp.asarray(0.8)


def luck_probs(*, p_good: FloatND) -> FloatND:
    return jnp.stack([1.0 - p_good, p_good], axis=-1)


def eps_location(*, eps_mean: FloatND) -> FloatND:
    return eps_mean


def eps_mean_perceived() -> FloatND:
    return jnp.asarray(0.0)


def eps_mean_actual() -> FloatND:
    return jnp.asarray(0.5)


model = Model(
    n_periods=1,
    regime_id_class=Status,
    regimes={
        "alive": Regime(
            actions={"work": DiscreteGrid(category_class=Work)},
            functions={
                "utility": utility,
                "p_good": Phased(solve=p_good_perceived, simulate=p_good_actual),
                "eps_mean": Phased(solve=eps_mean_perceived, simulate=eps_mean_actual),
            },
            shocks=("fortune", "noise"),
        )
    },
    shocks={
        "fortune": ShockGroup(
            shocks={"luck": Discrete(categories=Luck, probs=luck_probs)}
        ),
        "noise": ShockGroup(
            shocks={"eps": Normal(mu=eps_location, sigma=1.0)},
            nodes=Product(eps=GaussHermite(5)),
        ),
    },
    initial_nodes=InitialNodes(by_period={0: "alive"}),
    edges={},
)
solution = model.solve(params={}, log_level="off")
result = model.simulate(
    params={},
    solution=solution,
    initial_conditions={
        "period": jnp.zeros(1_000, dtype=jnp.int32),
        "regime_id": jnp.full(
            1_000, model.regime_names_to_ids["alive"], dtype=jnp.int32
        ),
    },
    seed=0,
    log_level="off",
)
```

`model.solve` integrates over `luck` and `eps` with the `solve` laws: good luck has
probability 0.3 and `eps` has mean 0. `model.simulate` draws them from the `simulate`
laws: good luck has probability 0.8 and `eps` has mean 0.5. A composition action's
`observes=` sees the simulated draw, so it follows the `simulate` law too.

Two forms are refused:

- `Phased` directly on a group (`Model(shocks={"g": Phased(...)})`) or on a law
  coefficient (`Discrete(probs=Phased(...))`, `Normal(mu=Phased(...))`). Each raises a
  `ModelInitializationError` at construction. Put `Phased` on a regime function instead.
- Different runtime law parameters. A `None` parameter takes its value from
  `params[group]`, which solve and simulate share. Simulating a stored solution with
  other values raises `InvalidSimulationInputError`.
