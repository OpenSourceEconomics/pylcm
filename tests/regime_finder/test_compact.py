"""Independent legacy materialization and exhaustive oracle checks of compact scores."""

from copy import deepcopy
import pytest

from _lcm_regime_finder import find_regimes, verify_certificate
from _lcm_regime_finder import core
from _lcm_regime_finder.compact import SegmentIndex
from . import fixtures


def _create_problems() -> list[fixtures.Problem]:
    return list(fixtures.named_cases().values()) + [
        fixtures.generated(seed) for seed in range(12)
    ]


def test_every_interval_matches_original_materialized_segment() -> None:
    for problem in _create_problems():
        model = core.prepare(problem)
        for lane in model["lanes"].values():
            index = SegmentIndex(problem, model, lane)  # ty: ignore[invalid-argument-type] - the finder reads a Problem as its untyped dict record
            for i in range(len(lane)):
                for j, cost in index.from_start(i):
                    original, _ = core.segment(problem, model, lane, i, j)
                    assert (cost) == (original["cost"] if original else None)


def test_optimum_layout_and_ties_match_legacy_search() -> None:
    for original in _create_problems():
        expected = find_regimes(original)
        problem = deepcopy(original)
        problem.setdefault("implementation", {})["compact_search"] = True
        result = find_regimes(problem)
        assert (result["status"]) == (expected["status"])
        assert (result["recommended"]) == (expected["recommended"])
        checked = verify_certificate(problem, result)
        assert (checked["status"]) == ("PASS"), checked


def test_budget_and_forged_lower_bound() -> None:
    problem = fixtures.generated(4)
    problem.setdefault("implementation", {})["compact_search"] = True
    incomplete = find_regimes(problem, {"candidate_segments": 0})
    assert (incomplete["status"]) == ("INCOMPLETE")
    assert not (verify_certificate(problem, incomplete)["optimum_verified"])
    complete = find_regimes(problem)
    forged = deepcopy(complete)
    first = next(iter(forged["certificate"]["potentials"].values()))
    first[0][0] += 1
    assert (verify_certificate(problem, forged)["status"]) == ("FAIL")
    forged = deepcopy(complete)
    forged["certificate"]["family_sha256"] = "0" * 64
    assert (verify_certificate(problem, forged)["status"]) == ("FAIL")


def test_sparse_admission_masks_do_not_create_new_dates() -> None:
    problem = {
        "schema_version": 1,
        "name": "alternating original stages",
        "ages": [0, 1, 2, 3, 4],
        "states": {"x": [0, 1]},
        "actions": {},
        "implementation": {"allow_sparse_admission": True},
        "programs": [
            {
                "id": "A",
                "channel": "choice",
                "when": "age in [0,2,4]",
                "reward": "x",
                "discount": 1,
                "transitions": [
                    {
                        "target": "B",
                        "when": "age in [0,2]",
                        "probability": 1,
                        "updates": {"x": "x"},
                    }
                ],
            },
            {
                "id": "B",
                "channel": "consume",
                "when": "age in [1,3]",
                "reward": "x",
                "discount": 1,
                "transitions": [
                    {"target": "A", "probability": 1, "updates": {"x": "x"}}
                ],
            },
        ],
    }
    expected = find_regimes(problem)
    problem["implementation"]["compact_search"] = True
    result = find_regimes(problem)
    assert (result["recommended"]) == (expected["recommended"])
    assert (result["recommended"]["cost"]["work"]) == (18)
    assert (result["recommended"]["cost"]["blocks"]) == (2)
    assert (
        sorted(
            age for regime in result["recommended"]["regimes"] for age in regime["ages"]
        )
    ) == ([0, 1, 2, 3, 4])
    assert (verify_certificate(problem, result)["status"]) == ("PASS")


def test_mapping_order_does_not_change_lane_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from _lcm_regime_finder import certificate
    from _lcm_regime_finder.facts import Record

    problem = fixtures.observed_status()
    expected = find_regimes(problem)
    budget = {"candidate_segments": 1}
    partial = find_regimes(problem, budget)
    prepare = core.prepare

    def permuted(source: fixtures.Problem) -> Record:
        model = prepare(source)
        model["lanes"] = dict(reversed(model["lanes"].items()))
        return model

    monkeypatch.setattr(certificate, "prepare", permuted)
    assert verify_certificate(problem, expected)["status"] == "PASS"
    monkeypatch.setattr(core, "prepare", permuted)
    assert find_regimes(problem, budget)["search"] == partial["search"]
    assert find_regimes(problem)["recommended"] == expected["recommended"]


def test_mapping_order_does_not_change_layer_presentation() -> None:
    from _lcm_regime_finder.render import markdown

    problem = fixtures.observed_status()
    report = find_regimes(problem)
    expected = markdown(problem, report)
    report["layers"] = dict(reversed(report["layers"].items()))
    assert markdown(problem, report) == expected
