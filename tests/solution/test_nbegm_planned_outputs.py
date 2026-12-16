"""A ride-along NB-EGM period's outputs are born in their planned layouts.

With a distributed ride state, the value array, every carry row, and the policy
leave the compiled program on the placement the engine lowered it for, so the
solve loop publishes them without re-placing anything: the value's placement is
asserted, and the continuation roll places every carry leaf on a template
sharding it already has. The check runs on two forced host devices.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]

_SCRIPT = textwrap.dedent(
    """
    import jax

    assert jax.device_count() == 2, jax.devices()

    from _lcm.execution import value_transfer
    from _lcm.solution import backward_induction
    from _lcm.solution import nbegm as solvers
    from tests.test_models import nbegm_ride_along_toy as toy

    original_match = backward_induction._match_continuation_template_sharding

    def match_is_identity(*, continuation, template):
        placed = original_match(continuation=continuation, template=template)
        for got, want in zip(
            jax.tree.leaves(placed), jax.tree.leaves(continuation), strict=True
        ):
            assert got is want, "a carry leaf was re-placed on its template"
        return placed

    recorded = []
    original_call = solvers._RideAlongArgumentBuilder.__call__

    def record_arguments(self, context):
        arguments = original_call(self, context)
        recorded.append(arguments)
        return arguments

    delivered = []
    original_transfer = value_transfer.apply_value_transfer

    def record_transfer(*, value, transfer, on_materialized=None):
        copied = original_transfer(
            value=value, transfer=transfer, on_materialized=on_materialized
        )
        if transfer.source.source_regime == "alive":
            delivered.append((transfer, copied))
        return copied

    backward_induction._match_continuation_template_sharding = match_is_identity
    value_transfer.apply_value_transfer = record_transfer
    solvers._RideAlongArgumentBuilder.__call__ = record_arguments

    model = toy.build_model(
        variant="nbegm", n_periods=4, n_liquid=24, n_savings=32, distributed_kind=True
    )
    solution = model.solve(params=toy.build_params(), log_level="debug")
    alive_values = [
        regime_to_value["alive"]
        for regime_to_value in solution.values.values()
        if "alive" in regime_to_value
    ]
    assert len(alive_values) == 3, sorted(solution.values)
    for value in alive_values:
        assert isinstance(value.sharding, jax.NamedSharding), value.sharding
        assert "kind" in tuple(value.sharding.spec), value.sharding.spec

    assert recorded, "no ride-along program was lowered or run"
    mesh = recorded[0]["kind"].sharding.mesh
    moved = {
        (transfer.target.regime, transfer.target.leaf_path)
        for transfer, copied in delivered
        if transfer.target.kind is value_transfer.ValueArtifactKind.CONTINUATION_LEAF
    }
    for transfer, copied in delivered:
        assert isinstance(copied.sharding, jax.NamedSharding), copied.sharding
        assert copied.sharding.mesh == mesh
    for arguments in recorded:
        assert arguments["kind"].sharding.mesh == mesh
        for name, carry in arguments["next_regime_to_continuation"].items():
            for path, leaf in carry.leaves().items():
                on_mesh = (
                    isinstance(leaf.sharding, jax.NamedSharding)
                    and leaf.sharding.mesh == mesh
                )
                assert on_mesh or (name, path) in moved, (name, path, leaf.sharding)
    # The terminal regime's carry is born on one device: the instrument fires.
    assert any(name == "dead" for name, _ in moved), sorted(moved)
    print("PLANNED-OUTPUTS-OK", len(recorded))
    """
)


def test_ride_along_outputs_are_published_without_any_placement_repair() -> None:
    """Value, carry, and policy leave the program on their planned placement.

    The legacy value repair is never reached, the continuation roll finds every
    carry leaf already on its template's sharding, every published value array of
    the ride-along regime is sharded over `kind`, and every carry leaf the builder
    hands the program off the co-map mesh reaches it through a planned transfer.
    """
    env = {
        **os.environ,
        "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
        "JAX_PLATFORMS": "cpu",
    }
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _SCRIPT],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        env=env,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert "PLANNED-OUTPUTS-OK" in result.stdout, result.stdout[-2000:]
