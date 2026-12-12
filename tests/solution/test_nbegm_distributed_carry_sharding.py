"""The ride-along carry template carries the regime's device sharding.

The compiled ride-along cores accept one carry pytree layout across every
period. The envelope core publishes carries whose ride axes inherit the
regime's state sharding, so the template — the compile-time sample and the
terminal-period input — must be placed on the same sharding: a replicated
template would compile the cores for replicated carries and reject every
later period's sharded inputs. The check runs in a subprocess with two forced
host devices so a genuinely sharded mesh exists on CPU.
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
    import jax.numpy as jnp

    assert jax.device_count() == 2, jax.devices()

    from lcm.grids import DiscreteGrid
    from _lcm.solution.nbegm import (
        _build_ride_along_carry_template,
        _shard_ride_carry_template,
    )
    from tests.test_models.nbegm_ride_along_toy import ConsumerKind

    grids = frozendict({"kind": DiscreteGrid(category_class=ConsumerKind)})
    liquid_grid = jnp.linspace(0.1, 30.0, 24)
    template = _build_ride_along_carry_template(
        liquid_grid=liquid_grid,
        ride_shape=(2,),
        n_breakpoints=1,
        carry_policy=False,
    )
    sharded = _shard_ride_carry_template(
        state_order=("kind",),
        template=template,
        grids=grids,
        sharded_state_names=frozenset({"kind"}),
        ride_along_state_names=("kind",),
        submesh_device_ids=(),
    )

    spec = sharded.value.sharding.spec
    assert spec == jax.P("kind"), spec
    assert sharded.endog_grid.sharding.spec == jax.P("kind")
    assert sharded.breakpoints.sharding.spec == jax.P("kind")
    # The scalar taste-shock slot replicates across the mesh.
    assert sharded.taste_shock_scale.sharding.spec == jax.P()
    # Each device holds one `kind` slice.
    assert not sharded.value.sharding.is_fully_replicated

    # Without a distributed ride state the template is returned unchanged.
    plain = _shard_ride_carry_template(
        state_order=("kind",),
        template=template,
        grids=grids,
        sharded_state_names=frozenset(),
        ride_along_state_names=("kind",),
        submesh_device_ids=(),
    )
    assert plain is template

    # The policy-carrying branch shards identically: the policy leaf must be
    # laid out like the other rows, or a distributed ride-along solve would lower
    # against a template whose policy shard disagrees with the runtime carry.
    with_policy = _build_ride_along_carry_template(
        liquid_grid=liquid_grid,
        ride_shape=(2,),
        n_breakpoints=1,
        carry_policy=True,
    )
    assert with_policy.policy is not None
    sharded_with_policy = _shard_ride_carry_template(
        state_order=("kind",),
        template=with_policy,
        grids=grids,
        sharded_state_names=frozenset({"kind"}),
        ride_along_state_names=("kind",),
        submesh_device_ids=(),
    )
    assert sharded_with_policy.policy.sharding.spec == jax.P("kind")
    assert sharded_with_policy.value.sharding.spec == jax.P("kind")
    assert not sharded_with_policy.policy.sharding.is_fully_replicated

    # The engine-side templates (living-brute and terminal-wealth children)
    # shard the same way: leading discrete + passive axes, unsharded rows.
    from _lcm.egm.carry import build_template_egm_carry, shard_carry_template
    from lcm.grids import LinSpacedGrid

    child = shard_carry_template(
        state_order=("kind", "aime", "liquid"),
        template=build_template_egm_carry(n_rows=24, leading_shape=(2, 7)),
        grids=frozendict(
            {
                "kind": DiscreteGrid(category_class=ConsumerKind),
                "aime": LinSpacedGrid(start=0.0, stop=1.0, n_points=7),
                "liquid": LinSpacedGrid(start=0.1, stop=30.0, n_points=24),
            }
        ),
        leading_axis_names=("kind", "aime"),
        sharded_state_names=frozenset({"kind"}),
        devices=tuple(jax.devices()),
    )
    assert child.value.sharding.spec == jax.P("kind", None), child.value.sharding
    assert not child.value.sharding.is_fully_replicated
    assert child.endog_grid.sharding.spec == jax.P("kind", None)
    print("SHARDING-OK")
    """
)


def test_ride_carry_template_is_sharded_like_the_distributed_ride_state() -> None:
    """With a distributed ride state, every carry row array shards its ride
    axis across the mesh while scalars replicate; without one, the template
    passes through untouched."""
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
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert "SHARDING-OK" in result.stdout
