"""Tests for conservative planned-input liveness accounting."""

import pytest

from _lcm.execution.liveness import PlannedInputLiveness
from lcm.exceptions import ExecutionPlanningError


def test_remaining_consumers_reach_eligibility_only_at_zero() -> None:
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict(
            {
                "first-node": ("target-V",),
                "second-node": ("target-V",),
            }
        ),
    )

    assert ledger.remaining_counts["target-V"] == 2
    assert not ledger.is_release_eligible(artifact="target-V")

    ledger, closed = ledger.with_committed(dispatch="first-node")

    assert not closed
    assert ledger.remaining_counts["target-V"] == 1
    assert not ledger.is_release_eligible(artifact="target-V")

    ledger, closed = ledger.with_committed(dispatch="second-node")

    assert closed == ("target-V",)
    assert ledger.remaining_counts["target-V"] == 0
    assert ledger.is_release_eligible(artifact="target-V")


def test_multiple_artifacts_commit_atomically() -> None:
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict(
            {
                "joint-node": ("first", "second"),
                "last-node": ("first",),
            }
        ),
    )

    ledger, closed = ledger.with_committed(dispatch="joint-node")

    assert closed == ("second",)
    assert ledger.remaining_counts == {"first": 1, "second": 0}


def test_unknown_successful_dispatch_is_rejected_without_partial_decrement() -> None:
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"known-node": ("known",)})
    )

    with pytest.raises(KeyError, match="unknown planned ID"):
        ledger.with_committed(dispatch="unknown-node")

    assert ledger.remaining_counts["known"] == 1
    assert ledger.pending_dispatches == frozenset({"known-node"})
    with pytest.raises(KeyError, match="Unknown planned input artifact"):
        ledger.is_retained(artifact="unknown")


def test_duplicate_artifact_in_one_planned_dispatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate artifact"):
        PlannedInputLiveness.declared(
            dispatch_accesses=frozendict({"node": ("target-V", "target-V")}),
        )


def test_duplicate_dispatch_cannot_mask_peer_with_identical_accesses() -> None:
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict(
            {
                "first-node": ("target-V",),
                "second-node": ("target-V",),
            }
        ),
    )

    ledger, _ = ledger.with_committed(dispatch="first-node")
    with pytest.raises(RuntimeError, match="already committed"):
        ledger.with_committed(dispatch="first-node")

    assert ledger.remaining_counts["target-V"] == 1
    assert ledger.pending_dispatches == frozenset({"second-node"})
    with pytest.raises(RuntimeError, match="second-node"):
        ledger.assert_solve_complete()

    ledger, _ = ledger.with_committed(dispatch="second-node")
    ledger.assert_solve_complete()


def test_empty_access_dispatch_is_still_required_for_solve_closure() -> None:
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"empty-node": ()})
    )

    with pytest.raises(RuntimeError, match="empty-node"):
        ledger.assert_solve_complete()

    ledger, closed = ledger.with_committed(dispatch="empty-node")

    assert not closed
    ledger.assert_solve_complete()


def test_unplanned_consumer_pin_prevents_release_eligibility() -> None:
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"planned-node": ("mixed-route-V",)}),
        pinned_artifacts=("mixed-route-V", "legacy-only-V"),
    )

    assert ledger.remaining_counts["legacy-only-V"] == 0
    assert not ledger.is_release_eligible(artifact="legacy-only-V")

    ledger, closed = ledger.with_committed(dispatch="planned-node")

    assert not closed
    assert ledger.remaining_counts["mixed-route-V"] == 0
    assert not ledger.is_release_eligible(artifact="mixed-route-V")


def test_failed_dispatch_has_no_liveness_side_effect() -> None:
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"target-node": ("target-V",)})
    )

    def dispatch(*, fail: bool) -> None:
        if fail:
            msg = "core failed"
            raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="core failed"):
        dispatch(fail=True)

    # The runtime commits only after the core returns successfully.
    assert ledger.remaining_counts["target-V"] == 1
    assert ledger.pending_dispatches == frozenset({"target-node"})
    dispatch(fail=False)
    ledger, _ = ledger.with_committed(dispatch="target-node")
    assert ledger.remaining_counts["target-V"] == 0


def test_successful_solve_rejects_uncommitted_planned_dispatch() -> None:
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict(
            {
                "first-node": ("first",),
                "second-node": ("first", "second"),
            }
        ),
    )
    ledger, _ = ledger.with_committed(dispatch="first-node")

    with pytest.raises(RuntimeError, match=r"Successful solve.*second-node"):
        ledger.assert_solve_complete()

    ledger, _ = ledger.with_committed(dispatch="second-node")
    ledger.assert_solve_complete()


def test_a_retained_artifact_never_becomes_release_eligible() -> None:
    """Closing every planned consumer of a retained artifact releases nothing."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"only-node": ("kept",)}),
        retained_artifacts=("kept",),
    )

    ledger, _ = ledger.with_committed(dispatch="only-node")

    assert not ledger.is_release_eligible(artifact="kept")


def test_a_commit_reports_no_retained_artifact_as_newly_eligible() -> None:
    """The commit's newly-eligible set excludes retained artifacts."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"only-node": ("kept", "free")}),
        retained_artifacts=("kept",),
    )

    ledger, closed = ledger.with_committed(dispatch="only-node")

    assert closed == ("free",)


def test_is_retained_reads_the_declared_retention_obligation() -> None:
    """Retention is a declared fact of the artifact, not of its count."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"node": ("kept",)}), retained_artifacts=("kept",)
    )

    assert ledger.is_retained(artifact="kept")


@pytest.mark.parametrize(
    ("committed", "eligible"),
    [
        (("first-node",), False),
        (("first-node", "second-node"), True),
    ],
)
def test_an_aliased_pair_is_eligible_only_when_both_counts_close(
    *, committed: tuple[str, ...], eligible: bool
) -> None:
    """Two keys on one buffer release together, after the later count closes."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict(
            {
                "first-node": ("later-key",),
                "second-node": ("earlier-key",),
            }
        ),
        aliases=frozendict({"earlier-key": "later-key"}),
    )
    for dispatch in committed:
        ledger, _ = ledger.with_committed(dispatch=dispatch)

    assert ledger.is_release_eligible(artifact="later-key") is eligible


def test_alias_group_is_the_transitive_closure_of_the_alias_map() -> None:
    """A key rolled twice belongs to one group with both of its later keys."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"node": ("t0", "t1", "t2")}),
        aliases=frozendict({"t0": "t1", "t1": "t2"}),
    )

    assert ledger.alias_group(artifact="t0") == frozenset({"t0", "t1", "t2"})


def test_an_alias_target_outside_the_plan_is_added_with_a_zero_count() -> None:
    """A rolled buffer's home key is known to the ledger even when nobody reads it."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"node": ("t0",)}),
        aliases=frozendict({"t0": "t1"}),
    )

    assert ledger.remaining_counts["t1"] == 0


def test_a_commit_reports_the_whole_group_when_the_last_count_closes() -> None:
    """Closing the last key of a group reports every key of the group."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict(
            {
                "first-node": ("later-key",),
                "second-node": ("earlier-key",),
            }
        ),
        aliases=frozendict({"earlier-key": "later-key"}),
    )
    ledger, _ = ledger.with_committed(dispatch="first-node")

    ledger, closed = ledger.with_committed(dispatch="second-node")

    assert closed == ("earlier-key", "later-key")


@pytest.mark.parametrize(
    ("accesses", "dispatch", "expected"),
    [
        ({"a": ("x",)}, "a", True),
        ({"a": ("x",), "b": ("x",)}, "a", False),
        ({"a": ("y",)}, "a", False),
    ],
)
def test_has_sole_remaining_consumer_names_the_one_dispatch_left(
    *,
    accesses: dict[str, tuple[str, ...]],
    dispatch: str,
    expected: bool,
) -> None:
    """A dispatch is the sole remaining consumer when it is the last reader."""
    ledger = PlannedInputLiveness.declared(dispatch_accesses=frozendict(accesses))

    assert ledger.has_sole_remaining_consumer(artifact="x", dispatch=dispatch) is (
        expected
    )


def test_has_sole_remaining_consumer_is_false_after_that_dispatch_committed() -> None:
    """A committed dispatch does not count as a remaining consumer."""
    ledger = PlannedInputLiveness.declared(dispatch_accesses=frozendict({"a": ("x",)}))
    ledger, _ = ledger.with_committed(dispatch="a")

    assert not ledger.has_sole_remaining_consumer(artifact="x", dispatch="a")


def test_is_known_distinguishes_planned_from_foreign_artifacts() -> None:
    """The ledger answers membership without raising."""
    ledger = PlannedInputLiveness.declared(dispatch_accesses=frozendict({"a": ("x",)}))

    assert (ledger.is_known(artifact="x"), ledger.is_known(artifact="y")) == (
        True,
        False,
    )


def test_a_pinned_artifact_pins_its_whole_alias_group() -> None:
    """A group with one pinned key is never eligible."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"a": ("t0",)}),
        pinned_artifacts=("t1",),
        aliases=frozendict({"t0": "t1"}),
    )
    ledger, _ = ledger.with_committed(dispatch="a")

    assert not ledger.is_release_eligible(artifact="t0")


def test_is_pinned_reads_the_declared_pin() -> None:
    """A pinned artifact says so without exposing the pin set."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"a": ("x",)}), pinned_artifacts=("x",)
    )

    assert ledger.is_pinned(artifact="x")


def test_is_pinned_is_false_for_a_planned_artifact_no_pin_names() -> None:
    """An artifact every consumer declares is not pinned."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"a": ("x",)}), pinned_artifacts=("y",)
    )

    assert not ledger.is_pinned(artifact="x")


def test_accesses_of_returns_the_declared_accesses_in_declaration_order() -> None:
    """A dispatch's planned accesses read back exactly as declared."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"a": ("second", "first")})
    )

    assert ledger.accesses_of(dispatch="a") == ("second", "first")


def test_accesses_of_is_unchanged_by_committing_the_dispatch() -> None:
    """Reading the plan is a pure query, so a commit does not empty it."""
    ledger = PlannedInputLiveness.declared(dispatch_accesses=frozendict({"a": ("x",)}))
    ledger, _ = ledger.with_committed(dispatch="a")

    assert ledger.accesses_of(dispatch="a") == ("x",)


def test_accesses_of_does_not_commit_the_dispatch() -> None:
    """Reading a dispatch's accesses leaves it pending."""
    ledger = PlannedInputLiveness.declared(dispatch_accesses=frozendict({"a": ("x",)}))
    ledger.accesses_of(dispatch="a")

    assert ledger.pending_dispatches == frozenset({"a"})


def test_accesses_of_an_unknown_dispatch_names_the_dispatch() -> None:
    """A dispatch outside the plan is refused with its own ID in the message."""
    ledger = PlannedInputLiveness.declared(dispatch_accesses=frozendict({"a": ("x",)}))

    with pytest.raises(ExecutionPlanningError, match="'missing'"):
        ledger.accesses_of(dispatch="missing")


def test_a_commit_lists_the_closed_keys_in_declared_access_order() -> None:
    """Each closed access comes first, then the rest of its group by `repr`."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"node": ("z", "a", "m")}),
        aliases=frozendict({"y": "z", "b": "z"}),
    )

    _, closed = ledger.with_committed(dispatch="node")

    assert closed == ("z", "b", "y", "a", "m")


def test_a_commit_lists_a_key_two_accesses_close_once() -> None:
    """Two accesses of one alias group name each key of the group once."""
    ledger = PlannedInputLiveness.declared(
        dispatch_accesses=frozendict({"node": ("y", "z")}),
        aliases=frozendict({"y": "z"}),
    )

    _, closed = ledger.with_committed(dispatch="node")

    assert closed == ("y", "z")
