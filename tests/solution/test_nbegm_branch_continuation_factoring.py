"""The ride-along core reads one continuation per continuation-equivalence class.

A discrete action's branches share a continuation whenever the action reaches
nothing the continuation read consumes. The channels that can make the read
branch-dependent are the regime transition, a stateful target's law of motion
(including the regime's own law the save-to-cliff targets invert), a stochastic
state's transition weights, a child's resources, the discount factor, and, on a
per-interval read, a schedule variable the breakpoints are derived from. Branches
that agree on every action reaching
one of those channels form one class; the core evaluates the continuation once
per class and gathers it per branch, so an action that only shifts the current
budget and utility costs one continuation read however many branches it
declares. The class partition is a build-time static, visible on the kernel, and
the factored read agrees with the scalar oracle on every branch route.

The routes are read at the first period of the ride-along toy, where both the
continuing and the terminal target are reachable; at the last active period only
the terminal target is, and a co-state law toward the continuing target is not a
channel the read consumes.
"""

import inspect
from collections.abc import Callable
from typing import TypedDict, Unpack

import numpy as np
import pytest

from _lcm.solution import nbegm as nbegm_module
from _lcm.solution.nbegm import _RideAlongNBEGMPeriodKernel
from _lcm.typing import ArgumentTree
from lcm import Model
from lcm.typing import ActionName, ReferenceName, RegimeName, UserParams
from tests.solution._nbegm_direct_oracle import (
    ChildPeriodContext,
    OracleContext,
    child_period_context,
    ride_along_kernel,
    run_production_kernel,
)
from tests.solution.test_nbegm_direct_oracle import (
    _assert_kernel_agrees_with_oracle,
)
from tests.test_models import nbegm_multi_discrete_toy, nbegm_ride_discrete_toy


class _Variants(TypedDict, total=False):
    action_in_costate: bool
    action_in_liquid_law: bool
    action_in_utility: bool
    action_in_regime_transition: bool
    action_in_health_transition: bool
    action_in_schedule_variable: bool
    action_in_discount: bool
    jump_schedule: bool
    costate_reads_liquid: bool


class _Sizes(TypedDict):
    n_liquid: int
    n_savings: int
    n_consumption: int


type _SignatureLaw = Callable[..., dict[ReferenceName, ArgumentTree]]


class _ChannelInputs(TypedDict):
    regime_transition: _SignatureLaw
    target_laws: frozendict[RegimeName, tuple[_SignatureLaw, ...]]
    target_weight_laws: frozendict[RegimeName, _SignatureLaw | None]
    target_resources_arg_names: frozendict[RegimeName, frozenset[str]]
    discount_factor_dag: _SignatureLaw
    interval_schedule_dags: tuple[_SignatureLaw, ...]


class _ChannelOverrides(TypedDict, total=False):
    regime_transition: _SignatureLaw
    target_laws: frozendict[RegimeName, tuple[_SignatureLaw, ...]]
    target_weight_laws: frozendict[RegimeName, _SignatureLaw | None]
    target_resources_arg_names: frozendict[RegimeName, frozenset[str]]
    discount_factor_dag: _SignatureLaw
    interval_schedule_dags: tuple[_SignatureLaw, ...]


_SMALL: _Sizes = {"n_liquid": 12, "n_savings": 16, "n_consumption": 24}
_PERIOD = 0

type _Route = tuple[Callable[[], Model], Callable[[], UserParams]]

_PARAMS_FLAGS = frozenset(
    {
        "jump_schedule",
        "action_in_liquid_law",
        "action_in_schedule_variable",
        "action_in_discount",
    }
)


def _ride_discrete(**variant: Unpack[_Variants]) -> _Route:
    """Model and params builders for one variant of the ride-along discrete toy."""
    params_flags: dict[str, bool] = {}
    for name, on in variant.items():
        if name in _PARAMS_FLAGS:
            assert isinstance(on, bool)
            params_flags[name] = on
    return (
        lambda: nbegm_ride_discrete_toy.build_model(
            variant="nbegm", n_periods=3, **_SMALL, **variant
        ),
        lambda: nbegm_ride_discrete_toy.build_params(**params_flags),
    )


_BUDGET_ONLY: dict[str, _Route] = {
    "ride_discrete": _ride_discrete(),
    "action_in_utility": _ride_discrete(action_in_utility=True),
    "jump_schedule": _ride_discrete(jump_schedule=True),
    "action_in_schedule_variable": _ride_discrete(action_in_schedule_variable=True),
    "multi_discrete": (
        lambda: nbegm_multi_discrete_toy.build_model(
            variant="nbegm", n_actions=2, n_periods=3, **_SMALL
        ),
        lambda: nbegm_multi_discrete_toy.build_params(n_actions=2),
    ),
}

_CONTINUATION_FEEDING: dict[str, _Route] = {
    "action_in_regime_transition": _ride_discrete(action_in_regime_transition=True),
    "action_in_costate": _ride_discrete(action_in_costate=True),
    "action_in_liquid_law": _ride_discrete(action_in_liquid_law=True),
    "action_in_stochastic_weight": _ride_discrete(action_in_health_transition=True),
    "action_in_discount": _ride_discrete(action_in_discount=True),
    "action_in_interval_schedule_variable": _ride_discrete(
        action_in_schedule_variable=True, costate_reads_liquid=True
    ),
}


def _kernel(
    route: _Route,
) -> tuple[_RideAlongNBEGMPeriodKernel, OracleContext, ChildPeriodContext | None]:
    build_model, build_params = route
    model = build_model()
    kernel, context = ride_along_kernel(
        model=model,
        params=build_params(),
        regime_name="alive",
        period=_PERIOD,
    )
    assert isinstance(kernel, _RideAlongNBEGMPeriodKernel)
    return kernel, context, child_period_context(model=model, context=context)


@pytest.mark.parametrize("route", list(_BUDGET_ONLY))
def test_budget_only_actions_share_one_continuation_class(*, route: str) -> None:
    kernel, *_ = _kernel(_BUDGET_ONLY[route])
    statics = kernel.statics

    assert statics.n_action_branches > 1
    assert statics.continuation_action_names == ()
    assert len(statics.continuation_representatives) == 1
    assert statics.continuation_representatives == (0,)
    assert statics.continuation_class_of_branch == (0,) * statics.n_action_branches


@pytest.mark.parametrize("route", list(_CONTINUATION_FEEDING))
def test_an_action_reaching_the_continuation_splits_the_classes(*, route: str) -> None:
    kernel, *_ = _kernel(_CONTINUATION_FEEDING[route])
    statics = kernel.statics

    assert statics.continuation_action_names == ("buy_private",)
    assert len(statics.continuation_representatives) == statics.n_action_branches == 2
    assert statics.continuation_representatives == (0, 1)
    assert statics.continuation_class_of_branch == (0, 1)


def _reads(*names: ReferenceName) -> _SignatureLaw:
    """A callable whose signature names exactly `names`, keyword-only."""
    parameters = [
        inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY) for name in names
    ]

    def func(**kwargs: ArgumentTree) -> dict[ReferenceName, ArgumentTree]:
        return kwargs

    func.__signature__ = inspect.Signature(parameters)  # ty: ignore[missing-attribute]
    return func


_QUIET: _ChannelInputs = {
    "regime_transition": _reads("age"),
    "target_laws": frozendict(
        {
            "alive": (_reads("savings", "kind"),),
            "dead": (_reads("savings"),),
        }
    ),
    "target_weight_laws": frozendict({"alive": _reads("age"), "dead": None}),
    "target_resources_arg_names": frozendict(
        {
            "alive": frozenset({"liquid", "income"}),
            "dead": frozenset({"liquid"}),
        }
    ),
    "discount_factor_dag": _reads("kind"),
    "interval_schedule_dags": (_reads("liquid", "kind"),),
}

_CHANNEL_CASES: dict[str, _ChannelOverrides] = {
    "regime_transition": {"regime_transition": _reads("age", "work")},
    "target_law": {
        "target_laws": frozendict(
            {
                **_QUIET["target_laws"],
                "dead": (_reads("savings", "work"),),
            }
        ),
    },
    "cliff_target_map": {
        "target_laws": frozendict(
            {
                **_QUIET["target_laws"],
                "alive": (_reads("savings", "kind", "work"),),
            }
        ),
    },
    "stochastic_state_weight": {
        "target_weight_laws": frozendict(
            {
                **_QUIET["target_weight_laws"],
                "alive": _reads("age", "work"),
            }
        ),
    },
    "child_resources": {
        "target_resources_arg_names": frozendict(
            {
                **_QUIET["target_resources_arg_names"],
                "alive": frozenset({"liquid", "income", "work"}),
            }
        ),
    },
    "discount_factor": {"discount_factor_dag": _reads("kind", "work")},
    "interval_schedule_variable": {
        "interval_schedule_dags": (_reads("liquid", "kind", "work"),),
    },
}


def _classify(overrides: _ChannelOverrides) -> tuple[ActionName, ...]:
    channels: _ChannelInputs = {**_QUIET, **overrides}
    # Signature-only stand-ins return their input mappings instead of numeric laws.
    return nbegm_module._continuation_action_names(
        **channels,  # ty: ignore[invalid-argument-type]
        action_names=("work", "claim"),
    )


def test_an_action_reaching_no_channel_is_not_a_continuation_action() -> None:
    assert _classify({}) == ()


@pytest.mark.parametrize("channel", list(_CHANNEL_CASES))
def test_each_channel_makes_the_action_a_continuation_action(*, channel: str) -> None:
    assert _classify(_CHANNEL_CASES[channel]) == ("work",)


_PAYOFF_BEARING_ROUTES = (
    "action_in_regime_transition",
    "action_in_costate",
    "action_in_liquid_law",
    "action_in_stochastic_weight",
)


@pytest.mark.parametrize("route", _PAYOFF_BEARING_ROUTES)
def test_ignoring_the_channels_makes_the_core_disagree_with_the_oracle(
    *, route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Positive control: the factoring is load-bearing on every feeding route.

    The classification is a reachability statement, so it also splits the
    per-interval schedule route; there the toy's tracker law switches at a liquid
    level both branches' interval midpoints sit on the same side of, so the rows
    the two branches read coincide and sharing them is not observable. The
    routes here carry the action into the payoff: the survival probability, the
    streak the utility pays on, the health lottery the child utility pays on, and
    the next liquid the terminal value reads. The discount route is not here:
    the discount factor multiplies a branch's rows after they are gathered, so
    sharing the undiscounted rows is not observable on it; its own control is
    below.
    """
    monkeypatch.setattr(
        nbegm_module, "_continuation_action_names", lambda **_kwargs: ()
    )
    kernel, context, child = _kernel(_CONTINUATION_FEEDING[route])
    assert len(kernel.statics.continuation_representatives) == 1

    with pytest.raises(AssertionError):
        _assert_kernel_agrees_with_oracle(kernel=kernel, context=context, child=child)


def test_the_discount_factor_binds_per_branch_not_per_cell() -> None:
    """Positive control: a beta evaluated once per cell would be observable.

    A discount factor reading the discrete action gives each branch its own
    beta. Evaluating it once per cell with the first branch's code would make
    every branch discount at that branch's beta, which is exactly the model
    whose discount factor is that constant; the branch-bound solve must differ
    from it and agree with the oracle.
    """
    kernel, context, child = _kernel(_CONTINUATION_FEEDING["action_in_discount"])
    shared_kernel, shared_context, _ = _kernel(
        (
            lambda: nbegm_ride_discrete_toy.build_model(
                variant="nbegm", n_periods=3, **_SMALL
            ),
            lambda: nbegm_ride_discrete_toy.build_params(discount_factor=0.90),
        )
    )
    branch_bound = run_production_kernel(kernel=kernel, context=context)
    cell_shared = run_production_kernel(kernel=shared_kernel, context=shared_context)

    assert kernel.statics.discount_action_names == ("buy_private",)
    assert not np.isnan(np.asarray(branch_bound[0])).any()
    assert not np.isnan(np.asarray(cell_shared[0])).any()
    assert not np.allclose(np.asarray(branch_bound[0]), np.asarray(cell_shared[0]))
    _assert_kernel_agrees_with_oracle(kernel=kernel, context=context, child=child)


@pytest.mark.parametrize("route", [*_BUDGET_ONLY, *_CONTINUATION_FEEDING])
def test_the_factored_read_matches_the_direct_oracle_on_every_branch_route(
    *, route: str
) -> None:
    kernel, context, child = _kernel({**_BUDGET_ONLY, **_CONTINUATION_FEEDING}[route])

    _assert_kernel_agrees_with_oracle(kernel=kernel, context=context, child=child)


def test_the_class_partition_is_derived_from_the_continuation_actions_alone() -> None:
    """The partition keys each branch by its continuation actions' codes only."""
    kernel, *_ = _kernel(_BUDGET_ONLY["multi_discrete"])
    statics = kernel.statics
    continuation_positions = tuple(
        statics.discrete_action_names.index(name)
        for name in statics.continuation_action_names
    )
    keys = [
        tuple(codes[position] for position in continuation_positions)
        for codes in statics.discrete_action_codes
    ]
    distinct = list(dict.fromkeys(keys))

    assert len(statics.continuation_representatives) == len(distinct)
    assert statics.continuation_class_of_branch == tuple(
        distinct.index(key) for key in keys
    )
    assert statics.continuation_representatives == tuple(
        keys.index(key) for key in distinct
    )
