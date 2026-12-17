"""A gated edge's `Wbar` topology is the target's, so it is built per target.

`Wbar` lands on the target regime's state grid, and both the params-completed
state-action space and the sharding plan that shape it belong to the target
alone. Several sources reaching one target therefore describe the same
topology, and completing the target's runtime grids once per source repeats
work whose result cannot differ.

The count is the observable here, not a duration: a memo either fires or it
does not, and a timing on a build step this small would measure the box.
"""

import dataclasses

import jax
import jax.numpy as jnp
import pytest

from _lcm.engine import (
    Regime,
    StateActionSpace,
    _RegimeSharding,
    placed_devices_for_ids,
)
from _lcm.grids import Grid
from _lcm.processes.grid_resolution import ProcessGridResolver
from _lcm.regime_building.gated_edges import EdgeChannels
from _lcm.solution import backward_induction
from _lcm.solution.backward_induction import _iter_edge_topologies
from _lcm.typing import FlatRegimeParams
from lcm.typing import RegimeName, StateName, StateOrActionName


@dataclasses.dataclass(frozen=True)
class _MockSolutionPhase:
    """The solve-phase attributes `_iter_edge_topologies` reads."""

    states: frozendict[str, jnp.ndarray]
    """State grids, sized to give the target's `Wbar` its axes."""

    state_names: tuple[StateName, ...] = ()

    grids: frozendict[StateOrActionName, Grid] = frozendict({})
    """Grid objects the sharding plan is built from; empty means unsharded."""

    submesh_device_ids: tuple[int, ...] = ()
    """No placement, so the mock target's nodes run on every visible device."""

    sharded_state_names: frozenset[StateName] = frozenset()
    """No state is assigned a device axis in this topology-reuse fixture."""
    action_partitions: int = 1
    """No regime's actions are shared over devices."""

    def placed_devices(self) -> tuple[jax.Device, ...]:
        return placed_devices_for_ids(submesh_device_ids=self.submesh_device_ids)

    def state_action_space(
        self,
        *,
        regime_params: FlatRegimeParams,
        process_grid_resolver: ProcessGridResolver | None = None,
    ) -> StateActionSpace:
        del regime_params, process_grid_resolver
        return StateActionSpace(
            discrete_actions=frozendict({}),
            continuous_actions=frozendict({}),
            states=self.states,
            state_and_discrete_action_names=self.state_names,
        )


class _MockRegime(Regime):
    """A `Regime` carrying only what the topology iterator reads."""

    def __init__(
        self,
        *,
        regime_id: int,
        solution: _MockSolutionPhase,
        gated_edges: frozendict[RegimeName, _MockEdge],
        members: tuple[str, ...] = ("self",),
    ) -> None:
        object.__setattr__(self, "regime_id", regime_id)
        object.__setattr__(self, "solution", solution)
        object.__setattr__(self, "gated_edges", gated_edges)
        object.__setattr__(self, "members", members)


@dataclasses.dataclass(frozen=True)
class _MockEdge:
    """A gated edge carrying only the channel layout the iterator reads."""

    channels: EdgeChannels


def _edge(*, n_components: int = 1) -> _MockEdge:
    """An edge whose continuation stacks `n_components` channels."""
    return _MockEdge(
        channels=EdgeChannels(
            component_names=tuple(f"V_target_{i}" for i in range(n_components))
        )
    )


def _two_sources_one_target() -> frozendict[str, Regime]:
    """Two source regimes whose gated edges both land on `shared_target`."""
    target_states = frozendict({"wealth": jnp.arange(4.0)})
    stateless = frozendict({})
    return frozendict(
        {
            "source_a": _MockRegime(
                regime_id=0,
                solution=_MockSolutionPhase(states=stateless),
                gated_edges=frozendict({"shared_target": _edge()}),
            ),
            "source_b": _MockRegime(
                regime_id=1,
                solution=_MockSolutionPhase(states=stateless),
                gated_edges=frozendict({"shared_target": _edge()}),
            ),
            "shared_target": _MockRegime(
                regime_id=2,
                solution=_MockSolutionPhase(
                    states=target_states, state_names=("wealth",)
                ),
                gated_edges=frozendict({}),
            ),
        }
    )


@pytest.fixture
def sharding_plan_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> list[frozendict[StateOrActionName, Grid]]:
    """Record the target names `_iter_edge_topologies` builds a plan for."""
    calls: list[frozendict[StateOrActionName, Grid]] = []
    original = backward_induction._build_regime_sharding

    def counting(
        *,
        state_order: tuple[StateName, ...],
        grids: frozendict[StateOrActionName, Grid],
        sharded_state_names: frozenset[StateName],
        devices: tuple[jax.Device, ...],
        action_partitions: int = 1,
    ) -> _RegimeSharding | None:
        calls.append(grids)
        return original(
            state_order=state_order,
            grids=grids,
            sharded_state_names=sharded_state_names,
            devices=devices,
            action_partitions=action_partitions,
        )

    monkeypatch.setattr(backward_induction, "_build_regime_sharding", counting)
    return calls


def test_one_target_reached_twice_is_described_once(
    sharding_plan_calls: list[frozendict[StateOrActionName, Grid]],
) -> None:
    """Two sources into one target build that target's topology a single time."""
    regimes = _two_sources_one_target()
    flat_params = frozendict(dict.fromkeys(regimes, frozendict({})))

    list(_iter_edge_topologies(regimes=regimes, flat_params=flat_params))

    assert len(sharding_plan_calls) == 1


@pytest.mark.usefixtures("sharding_plan_calls")
def test_both_edges_still_get_their_topology() -> None:
    """Sharing the work does not drop an edge: both sources are still yielded."""
    regimes = _two_sources_one_target()
    flat_params = frozendict(dict.fromkeys(regimes, frozendict({})))

    got = list(_iter_edge_topologies(regimes=regimes, flat_params=flat_params))

    assert [(source, target) for source, target, _ in got] == [
        ("source_a", "shared_target"),
        ("source_b", "shared_target"),
    ]


@pytest.mark.usefixtures("sharding_plan_calls")
def test_a_shared_target_gives_both_edges_the_same_shape() -> None:
    """The shared topology is the target's grid plus each edge's channel axis.

    Both edges here stack one target component, so both read `(4, 1)`: the
    target's four nodes, and one operand per node. A leg fallback is not an
    operand here — it projects onto another regime's grid and is read where the
    source lands, so it never joins the target-grid stack.
    """
    regimes = _two_sources_one_target()
    flat_params = frozendict(dict.fromkeys(regimes, frozendict({})))

    shapes = {
        topology.shape
        for _, _, topology in _iter_edge_topologies(
            regimes=regimes, flat_params=flat_params
        )
    }

    assert shapes == {(4, 1)}


@pytest.mark.usefixtures("sharding_plan_calls")
def test_the_trailing_axis_is_the_edges_own_channel_count() -> None:
    """Each edge's trailing axis counts ITS operands, not the source's roles.

    The continuation array holds the operands the gate and the branches are
    built from, so the source reads them at its landing point and gates them
    there. A collective source's two roles are produced by that gate, not
    stored: the edge below stacks two target components and so reads `(4, 2)`,
    while the singleton edge beside it stays at `(4, 1)`.
    """
    regimes = dict(_two_sources_one_target())
    regimes["source_a"] = _MockRegime(
        regime_id=0,
        solution=_MockSolutionPhase(states=frozendict({})),
        gated_edges=frozendict({"shared_target": _edge(n_components=2)}),
        members=("f", "m"),
    )
    frozen = frozendict(regimes)
    flat_params = frozendict(dict.fromkeys(frozen, frozendict({})))

    shapes = {
        source: topology.shape
        for source, _, topology in _iter_edge_topologies(
            regimes=frozen, flat_params=flat_params
        )
    }

    assert shapes == {"source_a": (4, 2), "source_b": (4, 1)}
