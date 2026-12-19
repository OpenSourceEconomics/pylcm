---
title: Migrating a model to Python 3.15
---

# Migrating a model to Python 3.15

Use Python 3.15 or later. Start with a small version of your model. Build it, solve it,
then simulate a few periods. Construction checks the declarations. Some errors, such as
a function returning a mutable mapping, appear only when that function runs.

## Tell PyLCM what each argument represents

Keep the economic calculation. Change the annotations of arguments that read a state or
an action. Choose the type by the grid and the role of the variable.

| Variable                                | State             | Action             |
| --------------------------------------- | ----------------- | ------------------ |
| A choice or outcome on a `DiscreteGrid` | `DiscreteState`   | `DiscreteAction`   |
| A variable on a continuous grid         | `ContinuousState` | `ContinuousAction` |

For example, a worker can choose a quarter or three quarters of full-time hours. The
choice is discrete even though each value is a floating-point number. With `values=`,
utility receives the hours themselves. With `category_class=`, it receives the integer
category code.

```python
import numpy as np

from lcm import DiscreteGrid
from lcm.typing import DiscreteAction, FloatND

hours_grid = DiscreteGrid(values=np.array([0.25, 0.75]))


def earnings(*, hours: DiscreteAction, wage: float) -> FloatND:
    return hours * wage
```

A state supplied by a stochastic process takes `ContinuousState`. If income follows a
continuous process during work and takes three discrete values in retirement, give each
regime its own function. Both functions can call the same calculation.

```python
from lcm.typing import ContinuousState, DiscreteState, FloatND


def disposable_income(*, amount: FloatND, tax_rate: float) -> FloatND:
    return amount * (1 - tax_rate)


def working_income(*, income: ContinuousState, tax_rate: float) -> FloatND:
    return disposable_income(amount=income, tax_rate=tax_rate)


def pension_income(*, income: DiscreteState, tax_rate: float) -> FloatND:
    return disposable_income(amount=income.astype(float), tax_rate=tax_rate)
```

A union of the two state types cannot replace the two functions. Check each phase and
each age-specific function. Use named functions for model inputs. For large projects,
follow the [annotation tool instructions](defining_models.md) and review the resulting
changes.

For a composition action, use the state and action types of the source regime in the
functions that check availability, adjust utility or calculate transfers. Use the same
types in projections to a destination or counterparty. A gate and its route projections
read the target regime. For a shock probability or coefficient, check the types in each
regime that uses the shock. Check both the objective that selects the action and the
function that gives its value if you supply them separately.

## Make model functions pure

For the same inputs, a function must give the same result and leave its inputs and the
rest of the model unchanged. Pass parameters such as wages as arguments. Keep any fixed
values used from outside the function constant throughout the run.

Return a built-in `frozendict` wherever a model function returns a mapping, including
mappings inside tuples or other mappings. For example, replace
`return {"net": net, "tax": tax}` with `return frozendict(net=net, tax=tax)`. You can
still use a dictionary to supply declarations to the model.

Use a set to test membership. The model fingerprint records the members of a captured
set. It ignores their iteration order. If you pair wages with probabilities by position,
store the wages in a tuple. Iterating over a set can pair a wage with the wrong
probability without invalidating the saved solution.

PyLCM refuses a set of objects that Python compares by identity, such as `Phased`
objects. Two functions could otherwise get the same model identifier even when they give
different results. Represent membership by stable names or codes instead.

Use names or integer codes as keys in lookup tables that a model function reads. PyLCM
rejects NumPy record types in these tables. Store the fields in separate numeric arrays
and use the field names as keys.

PyLCM rejects a transition table that you can also call as a function. To use the
entries of such a table, pass `dict(rates)` in place of `rates`.

Use `lcm.params.as_leaf` to store a collection of parameters as one input. PyLCM copies
NumPy arrays and pandas Series when you call `as_leaf` or supply `fixed_params` to a
model. Pass a tuple or dictionary to `as_leaf`. PyLCM rejects custom subclasses of its
parameter containers. Store one number per Series cell. For example, use `1.0` in place
of `np.array(1.0)`.

If you use `copy=False` to share a NumPy array with a pandas category index, leave that
array unchanged. Keep the stored values unchanged as well. To change a fixed parameter,
build a new model.

For a joint transition with a fixed set of possible outcomes, put each variable in an
array with one entry per outcome. If you group the arrays in a record, use a named tuple
or a frozen dataclass registered with JAX. Register the arrays as children and keep the
metadata immutable. If a fixed label is a tuple, use a plain tuple such as `('EUR',)`.
PyLCM rejects a named tuple such as `Unit('EUR')` for this label.

## Declare the order that affects the model

| Where                                   | What to specify                                                                                                            |
| --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Regimes                                 | Put the fields of `regime_id_class` in the desired order.                                                                  |
| Several stages in one period            | Supply a tuple of pairs in time order, such as `stages=(("earn", ("working",)), ("spend", ("spending",)))`.                |
| States, actions and constraints         | When you specify an order, include each name exactly once.                                                                 |
| A joint transition with several outputs | Set `output_order` to a tuple of the output names.                                                                         |
| A group of several shocks               | Set `order` to match the rows and columns of the correlation matrix. Preserve the order used to build the original matrix. |
| Several members deciding together       | Set `tie_order` to the order in which members break ties. It also gives the member axis of the value function.             |

For a model that starts at age 25, replace `initial_nodes=((25, "working"),)` with
`initial_nodes={25: "working"}`. Use `InitialNodes(by_period={0: "working"})` for a
model indexed by period. Put all possible starting regimes at one age in one entry.

Check fallback rules within each period. Two regimes cannot refer an agent back to each
other in the same period. A regime can refer the agent back to itself.

## Update calls and saved results

- Write `DiscreteGrid(category_class=Health)` for a grid of named categories.
- Pass `model=` to graph functions such as `digraph` and `find_regimes`. Use `phase=`
  for `Regime.get_all_functions` and `report=` for `result_from_report`.
- For `lookup_policy`, supply replacement action grids as arrays of real numbers. PyLCM
  checks integer values against the grid limits before rounding. Read
  `PolicyLookup.action_names` to identify the action axes.
- Rebuild pickled models. Solve and simulate again before reusing saved results.
  Function annotations contribute to the model identifier. A change to an annotation can
  invalidate a saved solution even when the economic calculation stays the same.
- Select simulation columns by name. Their order follows the declarations. Check the
  member codes in initial conditions if you change the regime or member order.
- `result.save(...)` leaves the result usable. Delete the result when you finish using
  its device arrays.

## Check the first results

Compare choices, regime names and values at the same states. A different order of
addition can change the last bits of a continuation value. If two actions are nearly
tied, compare their values before you interpret a change in the chosen action.

Check choices near a threshold if a small change in expected utility triggers a large
bonus or penalty. When very large gains and losses nearly cancel, rounding can also
change the best choice even if the final values appear far apart.

With the same device memory budget, PyLCM may select a different batch size. It now
counts the memory needed to update retained states and sizes a missing initial state
like the age column. It can save memory by reusing JAX arrays that already have the
required type and device placement. A transition that can change a distributed discrete
state can also require extra memory to read values from other devices.

If you supply a solver, follow the [custom solver guide](../reference/custom_solvers.md)
for solver API version 6. Give kernels with several programs an explicit
`core_program_order()`. Return a floating-point JAX array for the value function. Return
a JAX array for each action, including constant actions such as
`jax.numpy.asarray(0.5)`.
