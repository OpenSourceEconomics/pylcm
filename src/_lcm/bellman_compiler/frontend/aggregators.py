"""Koopmans aggregators as functions of the regime's DAG.

`W(utility, CE, ...)` reads its other arguments as `GridSearch` hands them over: a
regime function of that name, else a state, an action, the age or the period, else a
parameter qualified by `koopmans_aggregator`. `bound` binds the parameters. An
aggregator `utility + weight * CE` is recognised from its traced body
(`is_discounted_sum`) and lowered as its weight (`Weight`); any other one is evaluated
as it is, its arguments built as factors (`Argument` for those no function computes).
"""

import inspect
from collections.abc import Callable

import jax.numpy as jnp
from dags import get_free_arguments

from _lcm.bellman_compiler.frontend.binding import Bound, bind
from _lcm.bellman_compiler.frontend.context import ModelContext
from _lcm.bellman_compiler.ir.facts import InputSpec, NodeShape, analyze
from _lcm.bellman_compiler.ir.params import ParamAddress, Params
from _lcm.typing import ArgumentTree
from lcm.typing import FloatND, FunctionName, ReferenceName

# What every aggregator is handed directly: the period utility and the continuation.
_TERMS = frozenset({"utility", "CE"})


def bound(
    *,
    aggregator: Callable[..., FloatND],
    ctx: ModelContext,
    functions: frozenset[FunctionName],
) -> Bound:
    """Return the aggregator with its parameters bound, qualified as pylcm does."""
    return bind(
        fn=aggregator,
        name="koopmans_aggregator",
        ctx=ctx,
        dag_names=functions | _TERMS,
    )


def arguments(aggregator: Bound) -> tuple[ReferenceName, ...]:
    """Return what the bound aggregator reads besides utility and continuation."""
    return tuple(
        name
        for name in get_free_arguments(aggregator, return_immutables=True)
        if name not in _TERMS
    )


def is_discounted_sum(
    *, aggregator: Bound, dtypes: frozendict[ReferenceName, InputSpec], params: Params
) -> bool:
    """Return whether the aggregator is `utility + weight * CE`, from its body.

    The weight may read any other argument. The traced body must be a sum of the
    utility itself and of products of the continuation with weights that read neither;
    a body the facts cannot decompose is not a discounted sum.
    """
    facts = analyze(
        name="koopmans_aggregator",
        fn=aggregator,
        inputs=_TERMS,
        dtypes=dtypes,
        params=params,
    )
    if facts.terms is None or not set(facts.signature) >= _TERMS:
        return False
    # A structured argument occupies one jaxpr input per leaf. Only the two
    # scalar terms are compared below; advance over every other argument whole.
    inputs = {}
    position = 0
    for name in facts.signature:
        spec = dtypes.get(name)
        if name in _TERMS:
            inputs[name] = facts.closed.jaxpr.invars[position]
        position += len(spec.leaves) if isinstance(spec, NodeShape) else 1
    utility = [t for t in facts.terms if t.ref is inputs["utility"]]
    continuation = [t for t in facts.terms if t.ref is inputs["CE"]]
    return (
        len(utility) == 1
        and utility[0].sign == 1
        and not utility[0].coefs
        and len(continuation) >= 1
        and len(facts.terms) == 1 + len(continuation)
    )


class Weight:
    """The weight of the continuation in an aggregator that is a discounted sum.

    The aggregator is `utility + weight * CE`, so its value at a utility of zero and a
    continuation of one is the weight.
    """

    def __init__(self, aggregator: Bound) -> None:
        self.aggregator = aggregator
        self.__signature__ = _signature(arguments(aggregator))

    @property
    def addresses(self) -> tuple[ParamAddress, ...]:
        return self.aggregator.addresses

    def __call__(self, params: Params, /, **kwargs: ArgumentTree) -> ArgumentTree:
        return self.aggregator(params, utility=jnp.zeros(()), CE=jnp.ones(()), **kwargs)


class Argument:
    """An aggregator's argument that no regime function computes: a state, the age."""

    def __init__(self, name: ReferenceName) -> None:
        self.name = name
        self.__signature__ = _signature((name,))

    @property
    def addresses(self) -> tuple[ParamAddress, ...]:
        return ()

    def __call__(self, params: Params, /, **kwargs: ArgumentTree) -> ArgumentTree:
        del params
        return kwargs[self.name]


def _signature(names: tuple[ReferenceName, ...]) -> inspect.Signature:
    return inspect.Signature(
        [inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY) for name in names]
    )
