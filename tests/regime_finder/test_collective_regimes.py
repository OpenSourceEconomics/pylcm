"""The regime finder on collective models: pooling, counts, renegotiation and composition actions.

Every model is a constructed `Model` from the collective, composition action, renegotiation and
gate tests, or a few-line model of the same kind. The certificate
tests alter a genuine report the way an unsound finder would write it and check that
the independent replay rejects it.
"""

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import replace
from functools import cache, partial
from math import prod

import jax
import numpy as np
import pytest

import _lcm.solution.action_streaming as action_streaming
from _lcm.typing import QAndFArg
from _lcm_regime_finder import find_regimes, verify_certificate
from _lcm_regime_finder.declarations import normalize_declarations
from _lcm_regime_finder.facts import FactsBackendName, Record, make_facts
from _lcm_regime_finder.layout_search import LayoutProblem, search_layouts
from _lcm_regime_finder.model_snapshot import read_model
from _lcm_regime_finder.records import JSONValue
from lcm import (
    CollectiveUtility,
    Consent,
    Counterparty,
    DiscreteGrid,
    ExecutionConfig,
    CompositionAction,
    Destination,
    InitialNodes,
    LinSpacedGrid,
    Model,
    Periods,
    Regime,
    PCOnActions,
    PCOnWeight,
    categorical,
    fixed_transition,
)
from lcm.composition_actions import CompositionRule
from lcm.shocks import GaussHermite, Normal, Product, ShockGroup
from lcm.typing import (
    ActionName,
    BoolND,
    ContinuousState,
    DiscreteState,
    FloatND,
    ReferenceName,
    RegimeName,
    ScalarInt,
)
from tests import test_transition_roles as transition_roles
from tests.collective_fixtures import make_two_member_model
from tests.regime_building import test_gate_shared_fallback as gate_fallback
from tests.regime_finder import native_conditional_current_shocks as observed_offer
from tests.solution import test_mutual_consent_transfer as transfer
from tests.solution import test_renegotiation as renegotiation

BACKENDS: tuple[FactsBackendName, ...] = ("dense", "metadata")

type Report = Record


@categorical(ordered=True)
class _Binary:
    no: ScalarInt
    yes: ScalarInt


@categorical(ordered=False)
class _RoleRegimes:
    single: ScalarInt
    couple: ScalarInt


def _wife(x: DiscreteState) -> FloatND:
    return 1.0 + x


def _husband() -> float:
    return 1.0


def _stay() -> float:
    return 0.5


def _carry(w: DiscreteState) -> DiscreteState:
    return w


def _role_model() -> Model:
    """A single who may join a couple as its wife, whose value alone reads `x`."""
    return Model(
        regimes={
            "single": Regime(
                states={"w": DiscreteGrid(category_class=_Binary)},
                functions={"utility": _stay},
                composition_action=CompositionAction(
                    destinations={
                        "self": Destination(
                            regime="couple", role="f", projection={"x": _carry}
                        )
                    },
                    rule=PCOnActions(),
                ),
            ),
            "couple": Regime(
                states={"x": DiscreteGrid(category_class=_Binary)},
                functions={
                    "utility": CollectiveUtility(
                        utilities={"f": _wife, "m": _husband}, tie_order=("f", "m")
                    )
                },
            ),
        },
        n_periods=1,
        regime_id_class=_RoleRegimes,
        initial_nodes=InitialNodes(by_period={0: ("single", "couple")}),
        edges={},
        enable_jit=False,
    )


@categorical(ordered=True)
class _Skill:
    low: ScalarInt
    high: ScalarInt


@categorical(ordered=False)
class _Household:
    couple_u: ScalarInt
    couple_m: ScalarInt
    single_f: ScalarInt
    single_m: ScalarInt
    couple_end: ScalarInt
    single_end: ScalarInt


def _twin_wife(*, wealth: ContinuousState, match: FloatND) -> FloatND:
    return 3.0 * wealth + match


def _twin_husband(*, wealth: ContinuousState, skill: DiscreteState) -> FloatND:
    return wealth + skill


def _twin_outside(wealth: ContinuousState) -> FloatND:
    return 2.0 * wealth


def _twin_regimes() -> dict[RegimeName, Regime]:
    """Two couples that differ only in the rule of their composition action, and their singles.

    One couple keeps an indifferent member, the other lets it leave. The couples
    read a current shock and the model-level state
    `skill`; every regime moves on to a terminal regime of its kind.
    """

    def couple(*, last: bool, rule: CompositionRule | None) -> Regime:
        return Regime(
            states={"wealth": LinSpacedGrid(start=1.0, stop=2.0, n_points=2)},
            state_transitions={} if last else {"wealth": fixed_transition("wealth")},
            functions={
                "utility": CollectiveUtility(
                    utilities={"f": _twin_wife, "m": _twin_husband},
                    tie_order=("f", "m"),
                )
            },
            shocks=("match",),
            composition_action=None
            if rule is None
            else CompositionAction(
                rule=rule,
                destinations={
                    member: Destination(
                        regime=f"single_{member}",
                        projection={
                            "wealth": fixed_transition("wealth"),
                            "skill": fixed_transition("skill"),
                        },
                    )
                    for member in ("f", "m")
                },
            ),
        )

    def single(*, last: bool) -> Regime:
        return Regime(
            states={"wealth": LinSpacedGrid(start=1.0, stop=2.0, n_points=2)},
            state_transitions={} if last else {"wealth": fixed_transition("wealth")},
            functions={"utility": _twin_outside},
        )

    return {
        "couple_u": couple(last=False, rule=PCOnActions()),
        "couple_m": couple(last=False, rule=PCOnActions(tie="leave")),
        "single_f": single(last=False),
        "single_m": single(last=False),
        "couple_end": couple(last=True, rule=None),
        "single_end": single(last=True),
    }


def _twin_model(regimes: Mapping[RegimeName, Regime]) -> Model:
    """Build the two-period couples model with the model-level state `skill`."""
    return Model(
        regimes=regimes,
        states={"skill": DiscreteGrid(category_class=_Skill)},
        state_transitions={"skill": fixed_transition("skill")},
        shocks={
            "match": ShockGroup(
                shocks={"match": Normal(mu=0.0, sigma=0.5)},
                nodes=Product(match=GaussHermite(n=2)),
            )
        },
        n_periods=2,
        regime_id_class=_Household,
        initial_nodes=InitialNodes(by_period={0: ("couple_u", "couple_m")}),
        edges={
            source: {target: Periods(values=(0,))}
            for source, target in (
                ("couple_u", "couple_end"),
                ("couple_m", "couple_end"),
                ("single_f", "single_end"),
                ("single_m", "single_end"),
            )
        },
        execution_config=ExecutionConfig(device_memory_bytes=None),
    )


@categorical(ordered=True)
class _Three:
    no: ScalarInt
    maybe: ScalarInt
    yes: ScalarInt


def _renegotiating_wife(
    *, wealth: ContinuousState, match: FloatND, theta: DiscreteState
) -> FloatND:
    return wealth + match + theta


def _renegotiating_couples(*, grid_m: type[_Binary | _Three]) -> Model:
    """The twin couples renegotiating over `theta`, on `_Three` and on `grid_m`."""
    regimes = _twin_regimes()
    couple = regimes["couple_u"]
    assert couple.composition_action is not None
    for name, grid in (("couple_u", _Three), ("couple_m", grid_m)):
        regimes[name] = replace(
            couple,
            state_order=(*couple.state_order, "theta"),
            states={**couple.states, "theta": DiscreteGrid(category_class=grid)},
            functions={
                "utility": CollectiveUtility(
                    utilities={"f": _renegotiating_wife, "m": _twin_husband},
                    tie_order=("f", "m"),
                )
            },
            state_transitions={
                **couple.state_transitions,
                "theta": fixed_transition("theta"),
            },
            composition_action=replace(
                couple.composition_action,
                rule=PCOnWeight(state="theta", increasing_favours="f"),
            ),
        )
    return _twin_model(regimes)


@categorical(ordered=False)
class _ValueReaderRegimes:
    source: ScalarInt
    formation: ScalarInt
    counterparty: ScalarInt
    done: ScalarInt
    couple_done: ScalarInt
    target: ScalarInt


def _one() -> float:
    return 1.0


def _three() -> float:
    return 3.0


def _five() -> float:
    return 5.0


def _seven() -> float:
    return 7.0


def _eight() -> float:
    return 8.0


def _ten() -> float:
    return 10.0


def _twenty() -> float:
    return 20.0


def _value_reader_model() -> Model:
    """A single forms a couple under `Consent`, reading the couple's member values."""
    return Model(
        regimes={
            "source": Regime(
                functions={"utility": _one},
                composition_action=CompositionAction(
                    destinations={
                        "self": Destination(regime="formation", role="f", projection={})
                    },
                    rule=Consent(
                        counterparty=Counterparty(
                            regime="counterparty", role="m", projection={}
                        )
                    ),
                ),
            ),
            "formation": Regime(
                functions={
                    "utility": CollectiveUtility(
                        utilities={"f": _eight, "m": _seven}, tie_order=("f", "m")
                    )
                }
            ),
            "counterparty": Regime(functions={"utility": _three}),
            "done": Regime(functions={"utility": _five}),
            "couple_done": Regime(
                functions={
                    "utility": CollectiveUtility(
                        utilities={"f": _ten, "m": _twenty}, tie_order=("f", "m")
                    )
                }
            ),
            "target": Regime(functions={"utility": _five}),
        },
        n_periods=2,
        regime_id_class=_ValueReaderRegimes,
        initial_nodes=InitialNodes(by_period={0: "source"}),
        edges={
            "source": {"done": Periods(values=(0,))},
            "formation": {"couple_done": Periods(values=(0,))},
            "counterparty": {"target": Periods(values=(0,))},
        },
    )


_MODELS: dict[str, Callable[[], Model]] = {
    "roles": lambda: transition_roles.build_model(edge_form="roles"),
    "plain": lambda: transition_roles.build_model(edge_form="plain"),
    "exact_gate": lambda: transition_roles.build_model(edge_form="exact_gate"),
    "hand_gate": lambda: transition_roles.build_model(edge_form="hand_gate"),
    "twin": lambda: _twin_model(_twin_regimes()),
    "equal_lists": partial(_renegotiating_couples, grid_m=_Three),
    "unequal_lists": partial(_renegotiating_couples, grid_m=_Binary),
    "renegotiate_1p": lambda: renegotiation._model(values=renegotiation._VALUES),
    "renegotiate_2p": lambda: renegotiation._model(
        values=renegotiation._VALUES, n_periods=2
    ),
    "two_member": lambda: make_two_member_model()[0],
    "role": _role_model,
    "observed_offer": observed_offer.model,
    "transfer": lambda: transfer._transfer_model(division="transfer"),
    "survivor_gate": lambda: gate_fallback.build_model(route_form="survivor"),
    "shared_fallback": lambda: gate_fallback.build_model(route_form="both_phases"),
    "value_reader": lambda: _value_reader_model(),
}


@cache
def _model(label: str) -> Model:
    return _MODELS[label]()


@cache
def _captured(label: str) -> Report:
    """The model's captured declarations, which a report and its replay share."""
    return read_model(_model(label))


@cache
def _report(label: str, backend: FactsBackendName) -> Report:
    return find_regimes(_captured(label), facts_backend=backend)


def _named(report: Report, cell_id: str) -> str:
    cells = {c["id"]: c for c in report["analysis"]["declarations"]["cells"]}
    return f"{cells[cell_id]['regime']}@{cells[cell_id]['period']}"


def _pooled(report: Report, *regimes: str) -> bool:
    return any(
        set(regimes) <= set(group) for group in report["layouts"]["dense_regimes"]
    )


def _layouts_without(report: Report, *, key: str, contract: bool = True) -> Report:
    """Search the report's declarations again with `key` removed from every cell."""
    declarations = deepcopy(report["analysis"]["declarations"])
    for cell in declarations["cells"]:
        cell.pop(key, None)
    return _search(report, declarations, contract=contract)


def _search(report: Report, declarations: Record, *, contract: bool = True) -> Report:
    """Search `declarations` with the report's facts backend."""
    limits = {"seconds": 60, "metadata_categories": 100_000}
    facts = make_facts(report["facts_backend"], declarations, limits, lambda: None)
    if contract:
        return search_layouts(declarations, facts, limits, lambda: None)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(LayoutProblem, "_inert_statuses", lambda _: frozenset())
        return search_layouts(declarations, facts, limits, lambda: None)


def _verify_altered(
    label: str, backend: FactsBackendName, *, layouts: dict[str, JSONValue]
) -> Report:
    altered = deepcopy(_report(label, backend))
    altered["layouts"] = layouts
    return verify_certificate(_captured(label), altered)


def _verify_with_cells(
    label: str,
    backend: FactsBackendName,
    *,
    regime: RegimeName,
    key: str,
    value: JSONValue,
) -> Report:
    altered = deepcopy(_report(label, backend))
    for cell in altered["analysis"]["declarations"]["cells"]:
        if cell["regime"] == regime:
            cell[key] = value
    return verify_certificate(_captured(label), altered)


@pytest.mark.parametrize("backend", BACKENDS)
def test_collective_regime_does_not_pool_with_a_single_agent_regime(
    backend: FactsBackendName,
) -> None:
    """The couple of `Transition(roles=...)` stays apart from the single."""
    assert not _pooled(_report("roles", backend), "couple", "single")


@pytest.mark.parametrize("backend", BACKENDS)
def test_single_agent_regimes_of_one_kind_still_pool(
    backend: FactsBackendName,
) -> None:
    """Without members, the same couple and single pool as one dense regime."""
    assert _pooled(_report("plain", backend), "couple", "single")


@pytest.mark.parametrize("backend", BACKENDS)
def test_regimes_with_different_composition_actions_do_not_pool(
    backend: FactsBackendName,
) -> None:
    """A unilateral and a mutual-consent couple stay apart."""
    assert not _pooled(_report("twin", backend), "couple_m", "couple_u")


@pytest.mark.parametrize("backend", BACKENDS)
def test_regimes_pool_only_on_equal_renegotiation_lists(
    backend: FactsBackendName,
) -> None:
    """Couples with one member tuple and one composition action pool iff their lists are equal."""
    assert (
        _pooled(_report("unequal_lists", backend), "couple_m", "couple_u"),
        _pooled(_report("equal_lists", backend), "couple_m", "couple_u"),
    ) == (False, True)


def test_certificate_rejects_a_layout_that_pools_unequal_renegotiation_lists() -> None:
    """A layout searched as if both couples renegotiated over one list fails the check."""
    report = _report("unequal_lists", "dense")
    declarations = deepcopy(report["analysis"]["declarations"])
    grids = {c["regime"]: c["states"].get("theta") for c in declarations["cells"]}
    domains = declarations["domains"]
    domains[grids["couple_m"]]["values"] = domains[grids["couple_u"]]["values"]
    layouts = _search(report, declarations)
    genuine = verify_certificate(_captured("unequal_lists"), report)
    altered = _verify_altered("unequal_lists", "dense", layouts=layouts)
    assert (
        genuine["layout_check"]["status"],
        _pooled({"layouts": layouts}, "couple_m", "couple_u"),
        altered["layout_check"]["status"],
    ) == ("PASS", True, "FAIL")


def test_normalized_cells_carry_their_members() -> None:
    """Each cell names its regime's members, `None` for a single agent."""
    cells = _report("roles", "dense")["analysis"]["declarations"]["cells"]
    assert {c["regime"]: c.get("members", "absent") for c in cells} == {
        "single": None,
        "couple": ["f", "m"],
        "single_end": None,
        "couple_end": ["f", "m"],
    }


@pytest.mark.parametrize(
    ("label", "key", "regimes"),
    [
        ("roles", "members", ("couple", "single")),
        ("twin", "composition_action_identity", ("couple_m", "couple_u")),
    ],
)
def test_certificate_rejects_a_layout_that_pools_unequal_regimes(
    label: str, key: str, regimes: tuple[str, ...]
) -> None:
    """A layout curve searched without the regimes' kind fails the layout check."""
    genuine = verify_certificate(_captured(label), _report(label, "dense"))
    layouts = _layouts_without(_report(label, "dense"), key=key)
    altered = _verify_altered(label, "dense", layouts=layouts)
    assert (
        genuine["layout_check"]["status"],
        any(set(regimes) <= set(group) for group in layouts["dense_regimes"]),
        altered["layout_check"]["status"],
    ) == ("PASS", True, "FAIL")


@pytest.mark.parametrize(
    ("label", "regime", "key", "value"),
    [
        ("roles", "couple", "members", None),
        ("twin", "couple_m", "composition_action_identity", None),
        ("renegotiate_2p", "couple", "renegotiated_states", []),
    ],
)
def test_certificate_rejects_cells_that_lose_their_kind(
    label: str, regime: RegimeName, key: str, value: JSONValue
) -> None:
    """The source check rejects cells whose members, composition action or renegotiation changed."""
    genuine = verify_certificate(_captured(label), _report(label, "dense"))
    verified = _verify_with_cells(label, "dense", regime=regime, key=key, value=value)
    assert (
        genuine["source_semantics"]["status"] == "FAIL",
        verified["source_semantics"]["status"],
    ) == (False, "FAIL")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("label", ["renegotiate_1p", "renegotiate_2p"])
def test_renegotiation_state_is_never_a_status(
    label: str, backend: FactsBackendName
) -> None:
    """The renegotiated weight is neither contracted, nor split, nor carried as a status."""
    layouts = _report(label, backend)["layouts"]
    lane_statuses = {
        name
        for lanes in layouts["lanes"]
        for lane in lanes
        for name in lane["statuses"]
    }
    assert ("mu" in layouts["inert_statuses"], "mu" in lane_statuses) == (False, False)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("label", ["renegotiate_1p", "renegotiate_2p"])
def test_renegotiation_state_is_live_and_kept_whole(
    label: str, backend: FactsBackendName
) -> None:
    """Every couple cell keeps `mu`, and every block holding the couple stores all its codes."""
    report = _report(label, backend)
    live = {
        _named(report, c): "mu" in v
        for c, v in report["analysis"]["dependency_closure"].items()
        if _named(report, c).startswith("couple")
    }
    grids = {
        str(block["states"].get("mu"))
        for point in report["layouts"]["curve"]
        for group in point["layout"]
        if "couple" in group["dense_regime"]
        for block in group["blocks"]
    }
    assert (set(live.values()), grids) == ({True}, {"4"})


def test_certificate_rejects_a_layout_that_splits_the_renegotiation_state() -> None:
    """Lanes split by the renegotiated weight fail the layout check."""
    report = _report("renegotiate_2p", "dense")
    genuine = verify_certificate(_captured("renegotiate_2p"), report)
    layouts = _layouts_without(report, key="renegotiated_states", contract=False)
    altered = _verify_altered("renegotiate_2p", "dense", layouts=layouts)
    split = any(
        "mu" in lane["statuses"] for lanes in layouts["lanes"] for lane in lanes
    )
    assert (
        genuine["layout_check"]["status"],
        split,
        altered["layout_check"]["status"],
    ) == (
        "PASS",
        True,
        "FAIL",
    )


def _engine_counts() -> tuple[int, int]:
    """Solve the two-member model; return its stored values and action values.

    The household stream enumerates the action product once per state node of
    each regime-period, every action carrying each member's value; the stored
    value carries the state axes and a trailing member axis.
    """
    n_actions: list[int] = []
    prepare = action_streaming._prepare_action_call

    def recording(
        *,
        action_names: tuple[ActionName, ...],
        kwargs: frozendict[ReferenceName, QAndFArg],
    ) -> tuple[
        tuple[jax.Array, ...], frozendict[ReferenceName, QAndFArg], tuple[int, ...], int
    ]:
        prepared = prepare(action_names=action_names, kwargs=kwargs)
        n_actions.append(prepared[-1])
        return prepared

    model, params = make_two_member_model()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(action_streaming, "_prepare_action_call", recording)
        values = model.solve(params=params, log_level="off").values
    shapes = [
        np.asarray(v).shape for regimes in values.values() for v in regimes.values()
    ]
    assert len(n_actions) == len(shapes) and len(set(n_actions)) == 1
    stored = sum(prod(shape) for shape in shapes)
    return stored, stored * n_actions[0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_storage_counts_the_member_axis(backend: FactsBackendName) -> None:
    """The finder's stored values of the model as written equal the solve's."""
    stored, _ = _engine_counts()
    report = _report("two_member", backend)
    assert (
        report["original_cost"]["storage"],
        report["layouts"]["curve"][0]["storage"],
    ) == (stored, stored)


@pytest.mark.parametrize("backend", BACKENDS)
def test_evaluations_count_the_member_axis(backend: FactsBackendName) -> None:
    """The finder's evaluations of the model as written equal the solve's action values."""
    _, evaluated = _engine_counts()
    report = _report("two_member", backend)
    assert (report["original_cost"]["work"], report["layouts"]["original_count"]) == (
        evaluated,
        evaluated,
    )


def test_the_rule_and_its_tie_enter_the_composition_action_identity() -> None:
    """Two rules with two ties each give four composition action identities."""
    identities = set()
    for rule in (PCOnActions, PCOnWeight):
        for tie in ("stay", "leave"):
            model = transfer._comparison_model(rule=rule(tie=tie))
            cells = normalize_declarations(read_model(model))["cells"]
            identities |= {
                c.get("composition_action_identity")
                for c in cells
                if c["regime"] == "couple"
            }
    assert len(identities - {None}) == 4


@pytest.mark.parametrize("backend", BACKENDS)
def test_composition_action_role_keeps_the_projected_state_live_and_is_reported(
    backend: FactsBackendName,
) -> None:
    """A single joining a couple as `f` keeps `w`, and its composition action names the role."""
    report = _report("role", backend)
    closure = {
        _named(report, c): v
        for c, v in report["analysis"]["dependency_closure"].items()
    }
    roles = {
        r.get("member")
        for r in report["analysis"]["declarations"]["relations"]
        if r["kind"] == "composition_action" and r["targets"]
    }
    assert (closure["single@0"], roles) == (["w"], {"f"})


@pytest.mark.parametrize("backend", BACKENDS)
def test_composition_action_observes_keeps_the_law_state_live_and_is_reported(
    backend: FactsBackendName,
) -> None:
    """An observed offer whose law reads the history keeps it, and the composition action names it."""
    report = _report("observed_offer", backend)
    closure = {
        _named(report, c): v
        for c, v in report["analysis"]["dependency_closure"].items()
    }
    observed = [
        r.get("observes")
        for r in report["analysis"]["declarations"]["relations"]
        if r["kind"] == "composition_action" and not r["targets"]
    ]
    assert (closure["source@0"], observed) == (["lagged_school"], [["offer"]])


@pytest.mark.parametrize("backend", BACKENDS)
def test_transfer_reads_stay_live(backend: FactsBackendName) -> None:
    """The transfer's default and projections keep the case they read."""
    report = _report("transfer", backend)
    closure = {
        _named(report, c): v
        for c, v in report["analysis"]["dependency_closure"].items()
    }
    assert closure["couple@0"] == ["case"]


@pytest.mark.parametrize("label", ["survivor_gate", "shared_fallback"])
def test_gates_with_legs_and_shared_fallbacks_stay_complete(label: str) -> None:
    """A gate with member legs and fallbacks, one of them shared, is checked."""
    report = _report(label, "dense")
    fallbacks = [
        r
        for r in report["analysis"]["declarations"]["relations"]
        if r["kind"] == "fallback"
    ]
    assert (
        report["status"],
        bool(fallbacks),
        all(r["ownership"].get("leg") for r in fallbacks),
    ) == (
        "COMPLETE",
        True,
        True,
    )


def _reversed(node: JSONValue, keys: tuple[str, ...]) -> JSONValue:
    """Return `node` with the mappings and lists under `keys` in reverse order."""
    if isinstance(node, list):
        return [_reversed(child, keys) for child in node]
    if not isinstance(node, dict):
        return node
    flipped = {key: _reversed(child, keys) for key, child in node.items()}
    return {
        key: (
            dict(reversed(value.items()))
            if isinstance(value, dict)
            else value[::-1]
            if isinstance(value, list)
            else value
        )
        if key in keys
        else value
        for key, value in flipped.items()
    }


@pytest.mark.parametrize("label", ["survivor_gate", "twin"])
@pytest.mark.parametrize(
    "keys", [("legs", "destinations"), ("nodes", "visited_nodes")], ids=str
)
def test_relations_follow_declared_orders_not_the_input(
    label: str, keys: tuple[str, ...]
) -> None:
    """Gate legs and composition destinations are numbered in the regime's member
    order, cells in the order of dates and regime ids; writing the input in
    reverse changes no relation."""
    captured = _captured(label)
    declared, reversed_ = (
        normalize_declarations(snapshot)["relations"]
        for snapshot in (captured, _reversed(captured, keys))
    )

    assert declared == reversed_


def test_roles_equal_their_lowered_gate() -> None:
    """`Transition(roles=...)` and its hand-lowered exact gate give one layout curve."""
    curves = [
        [
            (p["blocks"], p["evaluations"], p["storage"])
            for p in _report(label, "dense")["layouts"]["curve"]
        ]
        for label in ("roles", "exact_gate")
    ]
    assert curves[0] == curves[1]


def test_readers_of_a_collective_value_stay_unresolved() -> None:
    """A reader of a collective value keeps an open obligation."""
    assert _report("value_reader", "dense")["status"] == "UNRESOLVED"


def test_gate_whose_fallback_is_its_source_shows_no_internal_error() -> None:
    """A hand-written gate falling back to the source regime reports no engine exception."""
    report = _report("hand_gate", "dense")
    assert "NotImplementedError" not in str(report.get("error", ""))
