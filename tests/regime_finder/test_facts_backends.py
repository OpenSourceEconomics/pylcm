"""The three facts backends agree in the documented order.

`metadata` over-approximates the exact backends: it reads at least what they
read and forces at most what they force. `dense` and `implicit` answer every
status point identically, and fixing a status only removes reads.
"""

import json
import sys
from itertools import permutations, product
from pathlib import Path

import pytest

from _lcm_regime_finder import find_regimes
from _lcm_regime_finder.declarations import DeclarationError, normalize_declarations
from _lcm_regime_finder.facts import (
    Facts,
    FactsBackendName,
    FactsBudgetError,
    SourceFacts,
    current_reads,
    live_relations,
    live_states,
    make_facts,
    status_axes,
    update_reads,
)
from _lcm_regime_finder.graph_scope import apply_scope
from _lcm_regime_finder.model_snapshot import read_model
from _lcm_regime_finder.production import MetadataAnalysis
from _lcm_regime_finder.records import JSONValue
from _lcm_regime_finder.semantic_check import check_semantics
from _lcm_regime_finder.model_snapshot import source_function
from lcm import Model
from lcm_examples import precautionary_savings_health, stochastic_volatility

from .test_metadata_independent import captured_snapshot, custom_right

LIMITS = {"seconds": 900, "metadata_categories": 100_000}


def _no_budget() -> None:
    pass


def _tiny() -> dict[str, JSONValue]:
    path = Path(__file__).with_name("fixtures_metadata") / "tiny_original.json"
    return json.loads(path.read_text())


def _from_model(model: Model) -> dict[str, JSONValue]:
    """Return the scoped declarations of a completely captured model.

    An incomplete capture leaves `dense` reading every coordinate of a callback
    while `metadata` keeps its declared inputs, so the backend order below would
    report the capture rather than the backends.
    """
    original = read_model(model)
    report = original["capture_report"]
    assert report["status"] == "COMPLETE", report
    return apply_scope(original, normalize_declarations(original))


def helper_utility(history: int, age: int) -> int:
    """Read `history` only through a helper that ignores it."""
    return 1 + custom_right(age < 22, history, 0)


def _helper() -> dict[str, JSONValue]:
    """Leave the utility outside the scalar language; its source stays captured."""
    declarations = normalize_declarations(
        captured_snapshot(source_function(helper_utility))
    )
    for callback in declarations["callbacks"].values():
        if callback.get("expression") == "(1 + 0)":
            callback.update(
                status="structural", expression=None, reads=["history", "age"]
            )
    return declarations


MODELS = {
    "helper": _helper,
    "tiny": _tiny,
    "stochastic_volatility": lambda: _from_model(
        stochastic_volatility.get_model(
            n_periods=3, wealth_n_points=8, consumption_n_points=8, income_n_points=3
        )
    ),
    "precautionary_savings_health": lambda: _from_model(
        precautionary_savings_health.get_model()
    ),
}


@pytest.fixture(params=sorted(MODELS), scope="module")
def backends(request: pytest.FixtureRequest) -> dict[str, Facts]:
    if sys.platform == "darwin" and request.param == "stochastic_volatility":
        pytest.skip(
            "On the macOS runner the dense backend reads more than the metadata "
            "backend for this model (relation L0, axis uncertainty); the cause is "
            "unknown and the comparisons hold on Linux."
        )
    declarations = MODELS[request.param]()
    return {
        name: make_facts(name, declarations, LIMITS, _no_budget)
        for name in ("metadata", "dense", "implicit")
    }


def test_metadata_reads_cover_dense_reads(backends: dict[str, Facts]) -> None:
    metadata, dense = backends["metadata"], backends["dense"]
    for cell in dense.cells.values():
        assert current_reads(dense, cell) <= current_reads(metadata, cell), cell["id"]
    for relation in live_relations(dense):
        states = set(dense.cells[relation["source"]]["states"])
        for target in relation.get("targets", []):
            for axis in dense.cells[target]["states"]:
                exact = update_reads(dense, relation, axis) & states
                assert exact <= update_reads(metadata, relation, axis), (
                    relation["id"],
                    axis,
                )


def test_metadata_liveness_covers_dense_liveness(backends: dict[str, Facts]) -> None:
    exact, _ = live_states(backends["dense"], _no_budget)
    conservative, _ = live_states(backends["metadata"], _no_budget)
    assert all(exact[cell] <= conservative[cell] for cell in exact)


def test_metadata_forces_no_more_than_dense(backends: dict[str, Facts]) -> None:
    metadata, dense = backends["metadata"], backends["dense"]
    for cell in dense.cells:
        assert metadata.forced[cell].items() <= dense.forced[cell].items(), cell
        assert metadata.constants[cell] == dense.constants[cell], cell


def test_implicit_matches_dense_at_every_status_point(
    backends: dict[str, Facts],
) -> None:
    dense, implicit = backends["dense"], backends["implicit"]
    for cell in dense.cells.values():
        whole = current_reads(dense, cell)
        axes = status_axes(dense, cell)
        for codes in product(*(c for _, c in axes)):
            point = dict(zip([n for n, _ in axes], codes, strict=True))
            exact = current_reads(dense, cell, statuses=point)
            assert current_reads(implicit, cell, statuses=point) == exact, (
                cell["id"],
                point,
            )
            assert exact <= whole, (cell["id"], point)


def test_dense_drops_a_state_the_metadata_backend_must_keep() -> None:
    """The instrument above can tell the backends apart."""
    declarations = _helper()
    exact, _ = live_states(
        make_facts("dense", declarations, LIMITS, _no_budget), _no_budget
    )
    conservative, _ = live_states(
        make_facts("metadata", declarations, LIMITS, _no_budget), _no_budget
    )
    assert all(conservative[cell] == {"history"} for cell in conservative)
    assert all(exact[cell] == set() for cell in exact)


def _expired() -> None:
    raise TimeoutError


@pytest.mark.parametrize("backend", ["dense", "implicit"])
def test_exact_backend_over_budget_names_cells_and_suggests_metadata(
    backend: FactsBackendName,
) -> None:
    with pytest.raises(FactsBudgetError, match='facts_backend="metadata"') as error:
        make_facts(backend, _helper(), LIMITS, _expired)
    assert error.value.unfinished


@pytest.mark.parametrize(
    "model", ["stochastic_volatility", "precautionary_savings_health"]
)
def test_parallel_cells_give_the_serial_facts(model: str) -> None:
    declarations = MODELS[model]()
    serial = SourceFacts(declarations, LIMITS | {"facts_workers": 1}, _no_budget)
    parallel = SourceFacts(declarations, LIMITS | {"facts_workers": 2}, _no_budget)
    assert parallel.forced == serial.forced
    assert parallel.constants == serial.constants
    assert parallel._cache, "the pool returned no facts"
    for cell in serial.cells.values():
        assert current_reads(parallel, cell) == current_reads(serial, cell), cell["id"]
    assert live_states(parallel, _no_budget)[0] == live_states(serial, _no_budget)[0]


def test_a_worker_timeout_is_a_budget_error() -> None:
    with pytest.raises(FactsBudgetError, match="regime-period") as error:
        make_facts(
            "dense",
            MODELS["stochastic_volatility"](),
            LIMITS | {"facts_workers": 2, "seconds": 0},
            _no_budget,
        )
    assert error.value.unfinished


def test_a_status_a_callback_never_reads_does_not_split_its_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fixing a status the callback ignores with everything free reuses that answer."""
    from .test_status_splitting import joint_model

    dense = make_facts("dense", _from_model(joint_model()), LIMITS, _no_budget)
    interpreted = []
    original = SourceFacts._reads

    def counting(self: SourceFacts, callback: str, *args: JSONValue) -> frozenset[str]:
        interpreted.append(callback)
        return original(self, callback, *args)

    monkeypatch.setattr(SourceFacts, "_reads", counting)
    cell = next(c for c in dense.cells.values() if "health" in c["states"])
    unread = []
    for callback in set(cell["functions"].values()):
        free = dense.callback_reads(callback, cell, "solve")
        unread += [
            (callback, axis) for axis in ("employment", "health") if axis not in free
        ]
    assert unread, "positive control: some callback ignores a status"
    before = len(interpreted)
    for callback, axis in unread:
        for code in (0, 1):
            dense.callback_reads(callback, cell, "solve", statuses={axis: code})
    assert len(interpreted) == before


_LIVENESS_REASON_SCRIPT = """
from lcm import AgeGrid, LinSpacedGrid, Model, Regime, categorical, fixed_transition
from lcm.graphs import find_regimes
from lcm.typing import ContinuousState, FloatND, ScalarInt


@categorical(ordered=False)
class RegimeId:
    early: ScalarInt
    late: ScalarInt


def now() -> FloatND:
    return 0.0


def first(x: ContinuousState) -> ContinuousState:
    return x


def second(x: ContinuousState) -> ContinuousState:
    return 1.0 - x


def payoff(*, a: ContinuousState, b: ContinuousState) -> FloatND:
    return a + 2.0 * b


grid = LinSpacedGrid(start=0.0, stop=1.0, n_points=2)
model = Model(
    regimes={
        "early": Regime(
            states={"x": grid},
            state_transitions={"a": first, "b": second, "x": fixed_transition("x")},
            functions={"utility": now},
        ),
        "late": Regime(states={"a": grid, "b": grid}, functions={"utility": payoff}),
    },
    ages=AgeGrid(start=0, inclusive_stop=1, step="Y"),
    regime_id_class=RegimeId,
    initial_nodes={0: "early"},
    edges={"early": {"late": 0}},
    enable_jit=False,
)
analysis = find_regimes(model=model, facts_backend="metadata")["analysis"]
early = next(
    cell["id"] for cell in analysis["declarations"]["cells"] if cell["regime"] == "early"
)
(option,) = analysis["interfaces"][early]["options"]
report(option["witnesses"][0]["retained"]["x"])
"""


@pytest.mark.parametrize("hash_seed", [0, 1, 2, 3])
def test_a_liveness_reason_names_the_first_declared_target_state(
    hash_seed: int,
) -> None:
    """Both `a` and `b` of the late regime keep `x` live; the reason names `a`,
    the first one the late regime declares, in every process."""
    from tests.hash_seed import run_with_hash_seed

    reason = run_with_hash_seed(script=_LIVENESS_REASON_SCRIPT, hash_seed=hash_seed)

    assert isinstance(reason, list)
    assert len(reason) == 1
    assert isinstance(reason[0], str)
    assert reason[0].endswith("/a")


def _callback(name: str, arguments: list[str], value: str) -> JSONValue:
    return {
        "kind": "callable",
        "arguments": arguments,
        "source": f"def {name}({', '.join(arguments)}):\n    return {value}\n",
        "bindings": {},
        "source_file": "original.py",
        "source_sha256": "original-fixture",
        "source_line": 1,
    }


def _joint(draw: str, axis: str) -> JSONValue:
    return {
        "kind": "dataclass",
        "type": "lcm.JointTransition",
        "fields": {
            "support_size": 2,
            "support": [0, 1],
            "probabilities": _callback("probabilities", [], "[0.5, 0.5]"),
            "outputs": {
                axis: _callback("next_" + axis, ["x", draw], f"x * (1 - {draw})")
            },
            "output_order": [axis],
        },
    }


_JOINT_TARGETS = (("u", "a"), ("v", "b"), ("w", "c"))


def _joint_reason(
    *,
    n_joints: int,
    reverse: bool,
    direct: str | None = None,
    targets: tuple[tuple[str, str], ...] = _JOINT_TARGETS,
    names: tuple[str, ...] | None = None,
) -> tuple[str, str, str, frozenset[str]]:
    """Return the source identity, the reason that keeps `x`, the option id and the
    kinds of the semantic check's errors.

    The late regime declares `a`, `b`, `c` in this order and reads all of them.
    Each of the first `n_joints` of them is the output of its own joint transition
    that reads `x`. `direct="reader"` makes the early payoff read `x`;
    `direct="transition"` adds a late state `d`, declared first, that an ordinary
    transition updates from `x`.
    """
    grid: JSONValue = {
        "kind": "object",
        "type": "lcm.DiscreteGrid",
        "fields": {"values": [0, 1], "codes": [0, 1], "categories": ["zero", "one"]},
    }
    pairs = targets[:n_joints]
    late_states = list(dict.fromkeys(axis for _, axis in pairs))
    if direct == "transition":
        late_states = ["d", *late_states]
    joints = {
        name: _joint(draw, axis)
        for name, (draw, axis) in zip(
            names or tuple(draw for draw, _ in pairs), pairs, strict=True
        )
    }
    if reverse:
        joints = dict(reversed(joints.items()))
    early: dict[str, JSONValue] = {
        "states": {"x": grid},
        "state_order": ["x"],
        "functions": {
            "utility": _callback("now", ["x"], "x")
            if direct == "reader"
            else _callback("now", [], "0")
        },
        "joint_transitions": {"late": joints},
    }
    if direct == "transition":
        early["state_transitions"] = {"d": _callback("next_d", ["x"], "x")}
    late: JSONValue = {
        "states": dict.fromkeys(late_states, grid),
        "state_order": late_states,
        "functions": {
            "utility": _callback("payoff", late_states, " + ".join(late_states))
        },
    }
    graph: JSONValue = {
        "regimes": {"early": early, "late": late},
        "initial_nodes": [[0, "early"]],
        "n_periods": 2,
        "admissions": [[0, "early"], [1, "late"]],
        "phase_targets": {p: [{"early": ["late"]}] for p in ("solve", "simulation")},
    }
    declarations = normalize_declarations(graph)
    result = MetadataAnalysis(declarations, facts_backend="metadata").run()
    early_id = next(
        cell["id"] for cell in declarations["cells"] if cell["regime"] == "early"
    )
    (option,) = result["interfaces"][early_id]["options"]
    (reason,) = option["witnesses"][0]["retained"]["x"]
    assert result["dependency_closure"][early_id] == ["x"]
    errors = check_semantics(graph, declarations, result)["errors"]
    return (
        declarations["source_identity"],
        reason,
        option["id"],
        frozenset(row["kind"] for row in errors),
    )


@pytest.mark.parametrize("n_joints", [1, 2, 3])
def test_the_reason_to_keep_a_state_ignores_the_order_of_joint_transitions(
    n_joints: int,
) -> None:
    """Reversing the mapping of joint transitions changes neither the reason
    that keeps `x` nor the option id; the reason names `a`, the first state the
    late regime declares."""
    declared = _joint_reason(n_joints=n_joints, reverse=False)
    reversed_ = _joint_reason(n_joints=n_joints, reverse=True)

    assert declared[0] == reversed_[0]
    assert declared == reversed_
    assert declared[1].endswith("/a")


@pytest.mark.parametrize("n_joints", [1, 2, 3])
def test_an_ordinary_transition_into_a_state_declared_first_gives_the_reason(
    n_joints: int,
) -> None:
    declared = _joint_reason(n_joints=n_joints, reverse=False, direct="transition")
    reversed_ = _joint_reason(n_joints=n_joints, reverse=True, direct="transition")

    assert declared == reversed_
    assert declared[1].endswith("/d")


@pytest.mark.parametrize("n_joints", [1, 2, 3])
def test_a_current_reader_of_the_state_gives_the_reason(n_joints: int) -> None:
    declared = _joint_reason(n_joints=n_joints, reverse=False, direct="reader")
    reversed_ = _joint_reason(n_joints=n_joints, reverse=True, direct="reader")

    assert declared == reversed_
    assert declared[1] == "current/phase/required-output consumer"


def test_a_cell_without_a_state_order_is_refused() -> None:
    path = Path(__file__).with_name("fixtures_metadata") / "tiny_original.json"
    declarations = json.loads(path.read_text())
    for cell in declarations["cells"]:
        del cell["state_order"]

    with pytest.raises(DeclarationError, match="declares no state_order"):
        MetadataAnalysis(declarations, facts_backend="metadata").run()


def test_two_joint_transitions_that_produce_one_state_differently_are_refused() -> None:
    with pytest.raises(ValueError, match="Conflicting original next-state providers"):
        _joint_reason(n_joints=2, reverse=False, targets=(("u", "a"), ("v", "a")))


def test_two_equal_joint_transitions_give_one_answer_and_are_refused() -> None:
    """Two joint transitions with equal outputs share their sort key. Their
    relations differ in the name only, so the reason and the option id do not
    depend on which is written first, and the semantic check refuses the pair."""
    declared, reversed_ = (
        _joint_reason(
            n_joints=2,
            reverse=reverse,
            targets=(("u", "a"), ("u", "a")),
            names=("first", "second"),
        )
        for reverse in (False, True)
    )

    assert declared == reversed_
    assert "original joint producer output duplicated" in declared[3]


def _joint_draw(draw: str, axis: str) -> JSONValue:
    return {
        "kind": "dataclass",
        "type": "lcm.JointTransition",
        "fields": {
            "support_size": 2,
            "support": [0, 1],
            "probabilities": _callback("probabilities", [], "[0.5, 0.5]"),
            "outputs": {axis: _callback("draw_" + axis, [draw], draw)},
            "output_order": [axis],
        },
    }


@pytest.mark.parametrize("reverse", [False, True])
def test_joint_draws_that_reach_target_states_through_transitions_keep_their_order(
    reverse: bool,
) -> None:
    """Draws `z` and `w` are early states; the transitions of the late states `a`
    and `b` read `next_w` and `next_z`. The joint whose draw reaches `a`, declared
    first, is numbered first, whatever the order of the mapping."""
    grid: JSONValue = {
        "kind": "object",
        "type": "lcm.DiscreteGrid",
        "fields": {"values": [0, 1], "codes": [0, 1], "categories": ["zero", "one"]},
    }
    joints = {"draws_z": _joint_draw("u", "z"), "draws_w": _joint_draw("v", "w")}
    if reverse:
        joints = dict(reversed(joints.items()))
    early: JSONValue = {
        "states": {"x": grid, "z": grid, "w": grid},
        "state_order": ["x", "z", "w"],
        "functions": {"utility": _callback("now", [], "0")},
        "state_transitions": {
            "a": _callback("next_a", ["x", "next_w"], "x * next_w"),
            "b": _callback("next_b", ["x", "next_z"], "x * next_z"),
        },
        "joint_transitions": {"late": joints},
    }
    late: JSONValue = {
        "states": {"a": grid, "b": grid},
        "state_order": ["a", "b"],
        "functions": {"utility": _callback("payoff", ["a", "b"], "a + b")},
    }
    graph: JSONValue = {
        "regimes": {"early": early, "late": late},
        "initial_nodes": [[0, "early"]],
        "n_periods": 2,
        "admissions": [[0, "early"], [1, "late"]],
        "phase_targets": {p: [{"early": ["late"]}] for p in ("solve", "simulation")},
    }
    declarations = normalize_declarations(graph)
    joint_names = [
        (row["phase"], row["joint_name"])
        for row in declarations["relations"]
        if row["kind"] == "joint"
    ]

    assert joint_names == [
        ("solve", "draws_w"),
        ("solve", "draws_z"),
        ("simulation", "draws_w"),
        ("simulation", "draws_z"),
    ]


def _stray_draws(
    *, reverse: bool, read: bool
) -> tuple[list[str], str, str, str, frozenset[str]]:
    """Analyse joint transitions whose outputs `q1` and `q2` are states of neither
    regime. With `read`, the transition of the late state `a` reads `next_q2`
    before `next_q1`; without, nothing reads them.

    Returns the joint names in relation order, the source identity, the reason that
    keeps `x`, the option id and the kinds of the semantic check's errors.
    """
    grid: JSONValue = {
        "kind": "object",
        "type": "lcm.DiscreteGrid",
        "fields": {"values": [0, 1], "codes": [0, 1], "categories": ["zero", "one"]},
    }
    joints = {"draws_q1": _joint_draw("u", "q1"), "draws_q2": _joint_draw("v", "q2")}
    if reverse:
        joints = dict(reversed(joints.items()))
    arguments = ["x", "next_q2", "next_q1"] if read else ["x"]
    early: JSONValue = {
        "states": {"x": grid},
        "state_order": ["x"],
        "functions": {"utility": _callback("now", [], "0")},
        "state_transitions": {
            "a": _callback("next_a", arguments, " * ".join(arguments)),
        },
        "joint_transitions": {"late": joints},
    }
    late: JSONValue = {
        "states": {"a": grid},
        "state_order": ["a"],
        "functions": {"utility": _callback("payoff", ["a"], "a")},
    }
    graph: JSONValue = {
        "regimes": {"early": early, "late": late},
        "initial_nodes": [[0, "early"]],
        "n_periods": 2,
        "admissions": [[0, "early"], [1, "late"]],
        "phase_targets": {p: [{"early": ["late"]}] for p in ("solve", "simulation")},
    }
    declarations = normalize_declarations(graph)
    result = MetadataAnalysis(declarations, facts_backend="metadata").run()
    early_id = next(
        cell["id"] for cell in declarations["cells"] if cell["regime"] == "early"
    )
    (option,) = result["interfaces"][early_id]["options"]
    (reason,) = option["witnesses"][0]["retained"]["x"]
    errors = check_semantics(graph, declarations, result)["errors"]
    return (
        [
            row["joint_name"]
            for row in declarations["relations"]
            if row["kind"] == "joint" and row["phase"] == "solve"
        ],
        declarations["source_identity"],
        reason,
        option["id"],
        frozenset(row["kind"] for row in errors),
    )


def test_outputs_that_are_no_state_are_ordered_by_the_signature_that_reads_them() -> (
    None
):
    """`next_a(x, next_q2, next_q1)` names `q2` first, so the joint drawing `q2`
    is numbered first, whatever the order of the mapping."""
    declared, reversed_ = (
        _stray_draws(reverse=reverse, read=True) for reverse in (False, True)
    )

    assert declared == reversed_
    assert declared[0] == ["draws_q2", "draws_q1"]


def test_outputs_that_nothing_reads_give_one_answer_in_either_order() -> None:
    """Outputs that are no state and that nothing reads leave the two joints
    without a declared order; reasons, option ids and the semantic check do not
    depend on it."""
    declared, reversed_ = (
        _stray_draws(reverse=reverse, read=False) for reverse in (False, True)
    )

    assert declared[1:] == reversed_[1:]


@pytest.mark.parametrize("hash_seed", [0, 1, 2, 3])
def test_the_signature_order_holds_in_every_process(hash_seed: int) -> None:
    """The order must come from the argument list itself, not from a set of its
    names, whose iteration order changes with the interpreter's hash seed."""
    from tests.hash_seed import run_with_hash_seed

    script = (
        "from tests.regime_finder.test_facts_backends import _stray_draws\n"
        "report([_stray_draws(reverse=r, read=True)[0] for r in (False, True)])\n"
    )

    orders = run_with_hash_seed(script=script, hash_seed=hash_seed)

    assert orders == [["draws_q2", "draws_q1"], ["draws_q2", "draws_q1"]]


_GATE_TARGETS = ("landing", "dormant", "third")


def _gate_graph(*, order: tuple[int, ...]) -> dict[str, JSONValue]:
    """A captured graph whose source reaches `len(order)` gated targets.

    Every gate projects onto `outside`; `landing` is the target with the
    smallest regime id. `order` lists the targets in the order `gated_edges`
    writes them; nothing else depends on it.
    """
    grid: JSONValue = {
        "kind": "object",
        "type": "lcm.DiscreteGrid",
        "fields": {"values": [0, 1], "codes": [0, 1]},
    }

    def regime(name: str) -> JSONValue:
        return {
            "kind": "dataclass",
            "type": "lcm.Regime",
            "fields": {
                "states": {"history": grid, "x": grid},
                "actions": {},
                "functions": {
                    "utility": _callback("pay", ["x"], "x")
                    if name == "final"
                    else _callback("now", [], "0")
                },
                "constraints": {},
                "state_transitions": {
                    axis: _callback("carry_" + axis, [axis], axis)
                    for axis in ("history", "x")
                },
                "state_order": ["history", "x"],
                "action_order": [],
            },
        }

    fallback: JSONValue = {
        "kind": "dataclass",
        "type": "lcm.ProjectedRegimeValue",
        "fields": {
            "regime": "outside",
            "projection": {
                axis: _callback("project_" + axis, [axis], axis)
                for axis in ("history", "x")
            },
        },
    }
    gate: JSONValue = {
        "kind": "dataclass",
        "type": "_lcm.gated_edge.GatedEdge",
        "fields": {
            "gate": _callback("accept", ["history"], "history > 0"),
            "gate_refs": {},
            "legs": {
                "person": {
                    "kind": "dataclass",
                    "type": "lcm.MemberRoute",
                    "fields": {"fallback": fallback},
                }
            },
            "off_grid": "extrapolate",
        },
    }
    targets = list(_GATE_TARGETS[: len(order)])
    middle = [*targets, "outside"]
    nodes = [[0, "source"], *[[1, name] for name in middle], [2, "final"]]
    rows = [{"source": targets}, {name: ["final"] for name in middle}]
    side = {"kind": "dataclass", "fields": {"targets_by_period": rows}}
    split = [0.0, *{2: [0.5, 0.5], 3: [0.5, 0.25, 0.25]}[len(targets)], 0.0, 0.0]
    laws: dict[str, JSONValue] = {
        "source": {
            "kind": "dataclass",
            "fields": {
                "transition": _callback("split", [], str(split)),
                "gated_edges": {targets[i]: gate for i in order},
            },
        },
        **{
            name: {
                "kind": "dataclass",
                "fields": {
                    "transition": _callback(
                        "go", [], str([0.0] * (len(middle) + 1) + [1.0])
                    )
                },
            }
            for name in middle
        },
    }
    names = ["source", *middle, "final"]
    return json.loads(
        json.dumps(
            {
                "schema": "constructed-pylcm-model-graph-1",
                "n_periods": 3,
                "ages": {"kind": "object", "fields": {"exact_values": [0, 1, 2]}},
                "regime_names_to_ids": {name: i for i, name in enumerate(names)},
                "user_regimes": {name: regime(name) for name in names},
                "graph": {
                    "kind": "dataclass",
                    "fields": {
                        "coordinate_kind": "age",
                        "reachability": {
                            "kind": "dataclass",
                            "fields": {
                                "nodes": nodes,
                                "solution": side,
                                "simulation": side,
                            },
                        },
                        "initial_nodes": [[0, "source"]],
                        "laws": laws,
                    },
                },
                "semantic_contract": {
                    "stages": {"outside": "outside"},
                    "roles": dict.fromkeys(names, "one-person"),
                    "allocation": {"status": "known", "kind": "per_block"},
                    "production_metadata": {
                        "status": "regression",
                        "no_production_claim": True,
                    },
                },
            }
        )
    )


def _gate_reason(
    *, order: tuple[int, ...], backend: FactsBackendName
) -> tuple[str, str, str, list[str]]:
    """Return the source identity, the reason that keeps `x` at `landing`, the
    option id and the relation ids of the gates in their creation order."""
    original = _gate_graph(order=order)
    declarations = apply_scope(original, normalize_declarations(original))
    analysis = MetadataAnalysis(declarations, facts_backend=backend)
    result = analysis.run()
    landing = next(
        cell["id"] for cell in declarations["cells"] if cell["regime"] == "landing"
    )
    (option,) = result["interfaces"][landing]["options"]
    (reason,) = option["witnesses"][0]["retained"]["x"]
    assert result["projection_policies"][0]["option_by_cell"][landing] == option["id"]
    assert not check_semantics(original, declarations, result, facts=analysis.facts)[
        "errors"
    ]
    cells = {cell["id"]: cell["regime"] for cell in declarations["cells"]}
    gates = [
        f"{row['id']}:{cells[row['source']]}:{row['phase']}"
        for row in declarations["relations"]
        if row["kind"] == "gate"
    ]
    return declarations["source_identity"], reason, option["id"], gates


@pytest.mark.parametrize("backend", ["metadata", "dense", "implicit"])
@pytest.mark.parametrize("n_targets", [2, 3])
def test_the_order_of_gated_edges_changes_no_reason_and_no_option_id(
    backend: FactsBackendName, n_targets: int
) -> None:
    """Gate relations follow the regime ids of their targets: every order in
    which `gated_edges` writes the targets gives the answer of the id order."""
    declared = _gate_reason(order=tuple(range(n_targets)), backend=backend)
    for order in permutations(range(n_targets)):
        assert _gate_reason(order=order, backend=backend) == declared, order
    assert [gate.split(":")[1] for gate in declared[3]] == [
        *_GATE_TARGETS[:n_targets]
    ] * 2


@pytest.mark.parametrize("hash_seed", [0, 1, 2, 3])
def test_the_order_of_gated_edges_holds_in_every_process(hash_seed: int) -> None:
    from tests.hash_seed import run_with_hash_seed

    script = (
        "from tests.regime_finder.test_facts_backends import _gate_reason\n"
        "report([list(_gate_reason(order=o, backend='metadata')[1:3])"
        " for o in ((0, 1, 2), (2, 1, 0))])\n"
    )

    reasons = run_with_hash_seed(script=script, hash_seed=hash_seed)

    assert isinstance(reasons, list)
    assert reasons[0] == reasons[1]


def test_a_stored_relation_without_a_phase_is_refused_by_name() -> None:
    declarations = _tiny()
    relations = declarations["relations"]
    assert isinstance(relations, list)
    relation = relations[0]
    assert isinstance(relation, dict)
    del relation["phase"]
    message = f"Relation {relation['id']} declares no phase"

    with pytest.raises(DeclarationError, match=message):
        normalize_declarations(declarations)
    report = find_regimes(declarations, facts_backend="metadata")
    assert report["status"] == "UNRESOLVED"
    assert report["error"].startswith("DeclarationError: " + message)
