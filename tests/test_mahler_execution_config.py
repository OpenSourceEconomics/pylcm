"""Execution configuration of the public Mahler and Yum model builder."""

from lcm import ExecutionConfig
from lcm.solvers import FactoredGridSearch, GridSearch
from lcm_examples import mahler_yum_2024


def test_create_model_applies_explicit_execution_configuration() -> None:
    """The builder configures the action and cell widths and memory budget.

    The cell width is an axis of `GridSearch`, so the test requests that solver.
    """
    builder = getattr(mahler_yum_2024, "create_model", None)
    assert callable(builder), "The Mahler example needs a configurable model builder."
    model = builder(
        execution_config=ExecutionConfig(
            axis_widths={"action_product": 64, "cell": 4096},
            device_memory_bytes=2**30,
        ),
        solver=GridSearch(),
    )

    assert (
        dict(model._execution.axis_widths),
        model._execution.device_memory_bytes,
    ) == ({"action_product": 64, "cell": 4096}, 2**30)


def test_create_model_preserves_default_execution_configuration() -> None:
    """Omitted controls keep the device-derived budget and automatic widths."""
    model = mahler_yum_2024.create_model()

    assert (
        dict(model._execution.axis_widths),
        model._execution.budget_source != "explicit",
        model._execution.donate_buffers,
        model.execution_devices,
    ) == (
        {},
        True,
        True,
        mahler_yum_2024.MAHLER_YUM_MODEL.execution_devices,
    )


def test_create_model_execution_configuration_preserves_economic_identity() -> None:
    """An explicit width and a budget preserve the exported model's economics."""
    model = mahler_yum_2024.create_model(
        execution_config=ExecutionConfig(
            axis_widths={"action_product": 64},
            device_memory_bytes=2**30,
        )
    )

    assert (
        model._model_structure_fingerprint
        == mahler_yum_2024.MAHLER_YUM_MODEL._model_structure_fingerprint
    )


def test_mahler_regimes_default_to_factored_grid_search() -> None:
    """The exported regimes and default model use the factored solver."""
    regimes = (
        mahler_yum_2024.WORKING_REGIME,
        mahler_yum_2024.RETIREMENT_REGIME,
        mahler_yum_2024.DEAD_REGIME,
        *mahler_yum_2024.MAHLER_YUM_MODEL.user_regimes.values(),
    )
    assert {regime.solver for regime in regimes} == {FactoredGridSearch()}


def test_mahler_accepts_explicit_grid_search() -> None:
    """Callers can still request the ordinary grid solver."""
    model = mahler_yum_2024.create_model(solver=GridSearch())
    assert {regime.solver for regime in model.user_regimes.values()} == {GridSearch()}
