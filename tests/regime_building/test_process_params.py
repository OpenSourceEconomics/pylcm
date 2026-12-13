"""Tests for process_params function."""

from collections.abc import Mapping

import pytest

from _lcm.engine import Regime
from _lcm.params.processing import create_params_template
from _lcm.typing import ParamsTemplate, RegimeName
from _lcm.utils.containers import ensure_containers_are_immutable
from lcm.exceptions import InvalidNameError, InvalidParamsError
from tests.params._process_params import as_template, process_params

type _TemplateNode = str | Mapping[str, _TemplateNode]


def _expected_flat_keys(
    *, params_template: ParamsTemplate, regime: RegimeName
) -> set[str]:
    return {
        f"{func}__{arg}"
        for func, func_params in params_template[regime].items()
        for arg in func_params
    }


@pytest.fixture
def params_template() -> ParamsTemplate:
    """Fixture providing a params_template with two regimes and two functions each."""
    return as_template(
        {
            "regime_0": {
                "fun_0": {"arg_0": "float", "arg_1": "float"},
                "fun_1": {"arg_0": "float", "arg_1": "float"},
            },
            "regime_1": {
                "fun_0": {"arg_0": "float", "arg_1": "float"},
                "fun_1": {"arg_0": "float", "arg_1": "float"},
            },
        }
    )


def test_params_at_function_level(params_template: ParamsTemplate) -> None:
    """Test 1: Passing params at the function level (same structure as template)."""
    params = {
        "regime_0": {
            "fun_0": {"arg_0": 0.0, "arg_1": 1.0},
            "fun_1": {"arg_0": 0.0, "arg_1": 1.0},
        },
        "regime_1": {
            "fun_0": {"arg_0": 0.0, "arg_1": 1.0},
            "fun_1": {"arg_0": 0.0, "arg_1": 1.0},
        },
    }
    flat_params = process_params(params=params, params_template=params_template)

    # Check that output has regime-level keys
    assert set(flat_params.keys()) == set(params_template.keys())
    # Check that output is flat per regime (function__param format)
    for regime in params_template:
        assert set(flat_params[regime].keys()) == _expected_flat_keys(
            params_template=params_template, regime=regime
        )


def test_params_at_regime_level(params_template: ParamsTemplate) -> None:
    """Test 2: Passing parameters for a regime at the regime level."""
    params = {
        "regime_0": {"arg_0": 0.0, "arg_1": 1.0},
        "regime_1": {
            "fun_0": {"arg_0": 0.0, "arg_1": 1.0},
            "fun_1": {"arg_0": 0.0, "arg_1": 1.0},
        },
    }
    flat_params = process_params(params=params, params_template=params_template)

    # Check that output has regime-level keys with flat format
    assert set(flat_params.keys()) == set(params_template.keys())
    for regime in params_template:
        assert set(flat_params[regime].keys()) == _expected_flat_keys(
            params_template=params_template, regime=regime
        )


def test_params_mixed_regime_function_level(params_template: ParamsTemplate) -> None:
    """Test 3: Passing parameters as a mix of regime/function level."""
    params = {
        "regime_0": {
            "arg_0": 0.0,
            "fun_0": {"arg_1": 1.0},
            "fun_1": {"arg_1": 1.0},
        },
        "regime_1": {
            "fun_0": {"arg_0": 0.0, "arg_1": 1.0},
            "fun_1": {"arg_0": 0.0, "arg_1": 1.0},
        },
    }
    flat_params = process_params(params=params, params_template=params_template)

    # Check that output has regime-level keys with flat format
    assert set(flat_params.keys()) == set(params_template.keys())
    for regime in params_template:
        assert set(flat_params[regime].keys()) == _expected_flat_keys(
            params_template=params_template, regime=regime
        )


def test_params_at_model_level(params_template: ParamsTemplate) -> None:
    """Test 4: Passing all parameters at the model level."""
    params = {"arg_0": 0.0, "arg_1": 1.0}
    flat_params = process_params(params=params, params_template=params_template)

    # Check that output has regime-level keys with flat format
    assert set(flat_params.keys()) == set(params_template.keys())
    for regime in params_template:
        assert set(flat_params[regime].keys()) == _expected_flat_keys(
            params_template=params_template, regime=regime
        )


def test_ambiguous_regime_function_level(params_template: ParamsTemplate) -> None:
    """Test 5: Passing ambiguously at regime/function level should raise error."""
    params = {
        "regime_0": {
            "arg_0": 0.0,  # arg_0 at regime level
            "fun_0": {"arg_0": 0.0, "arg_1": 1.0},  # arg_0 also in fun_0
            "fun_1": {"arg_1": 1.0},
        },
        "regime_1": {
            "fun_0": {"arg_0": 0.0, "arg_1": 1.0},
            "fun_1": {"arg_0": 0.0, "arg_1": 1.0},
        },
    }
    with pytest.raises(InvalidNameError):
        process_params(params=params, params_template=params_template)


def test_ambiguous_model_function_level(params_template: ParamsTemplate) -> None:
    """Test 6: Passing ambiguously at model/function level should raise error."""
    params = {
        "arg_0": 0.0,  # arg_0 at model level
        "regime_0": {
            "fun_0": {"arg_0": 0.0, "arg_1": 1.0},  # arg_0 also in fun_0
            "fun_1": {"arg_1": 1.0},
        },
        "regime_1": {
            "fun_0": {"arg_0": 0.0, "arg_1": 1.0},
            "fun_1": {"arg_0": 0.0, "arg_1": 1.0},
        },
    }
    with pytest.raises(InvalidNameError):
        process_params(params=params, params_template=params_template)


def test_ambiguous_model_regime_level(params_template: ParamsTemplate) -> None:
    """Test 7: Passing ambiguously at model/regime level should raise error."""
    params = {
        "arg_0": 0.0,  # arg_0 at model level
        "regime_0": {
            "arg_0": 0.0,  # arg_0 also at regime level
            "fun_0": {"arg_1": 1.0},
            "fun_1": {"arg_1": 1.0},
        },
        "regime_1": {
            "fun_0": {"arg_0": 0.0, "arg_1": 1.0},
            "fun_1": {"arg_0": 0.0, "arg_1": 1.0},
        },
    }
    with pytest.raises(InvalidNameError):
        process_params(params=params, params_template=params_template)


class MockRegime(Regime):
    """Mock Regime exposing only `regime_params_template`.

    Inherits from `Regime` so `isinstance(x, Regime)`
    holds at `create_params_template`'s beartype-checked perimeter, but
    bypasses `Regime.__init__` to keep test fixtures minimal —
    `create_params_template` only reads `regime_params_template` and
    `active_periods`.

    """

    def __init__(self, regime_params_template: Mapping[str, _TemplateNode]) -> None:
        object.__setattr__(
            self,
            "regime_params_template",
            ensure_containers_are_immutable(regime_params_template),
        )
        object.__setattr__(self, "active_periods", (0,))


def test_function_params_no_qname_separator() -> None:
    """Function parameters should not contain the qname separator."""
    regimes = {
        "regime_0": MockRegime(
            {"fun_0": {"arg__0": "float"}}  # Invalid: contains '__'
        ),
    }
    with pytest.raises(InvalidNameError):
        create_params_template(regimes=frozendict(regimes))


def test_regime_name_no_qname_separator() -> None:
    """Regime names should not contain the qname separator."""
    regimes = {
        "regime__0": MockRegime(  # Invalid: contains '__'
            {"fun_0": {"arg_0": "float"}}
        ),
    }
    with pytest.raises(InvalidNameError):
        create_params_template(regimes=frozendict(regimes))


def test_function_name_no_qname_separator() -> None:
    """Function names should not contain the qname separator."""
    regimes = {
        "regime_0": MockRegime(
            {"fun__0": {"arg_0": "float"}}  # Invalid: contains '__'
        ),
    }
    with pytest.raises(InvalidNameError):
        create_params_template(regimes=frozendict(regimes))


def test_regime_function_names_disjoint() -> None:
    """Regime names and function names must be disjoint."""
    # Case: function name same as regime name
    regimes = {
        "regime_0": MockRegime(
            {"regime_0": {"arg_0": "float"}}  # Invalid: function name = regime name
        ),
    }
    with pytest.raises(InvalidNameError):
        create_params_template(regimes=frozendict(regimes))


def test_regime_argument_names_disjoint() -> None:
    """Regime names and argument names must be disjoint."""
    # Case: argument name same as regime name
    regimes = {
        "regime_0": MockRegime(
            {"fun_0": {"regime_0": "float"}}  # Invalid: arg name = regime name
        ),
    }
    with pytest.raises(InvalidNameError):
        create_params_template(regimes=frozendict(regimes))


def test_missing_parameter_raises_error(params_template: ParamsTemplate) -> None:
    """Test that missing required parameters raise InvalidParamsError."""
    # Only provide arg_0, but arg_1 is also required in the template
    params = {"arg_0": 0.0}
    with pytest.raises(InvalidParamsError, match="Missing required parameter"):
        process_params(params=params, params_template=params_template)


def test_unknown_keys_raises_error(params_template: ParamsTemplate) -> None:
    """Test that unknown parameter keys raise InvalidParamsError."""
    params = {
        "arg_0": 0.0,
        "arg_1": 1.0,
        "unknown_arg": 2.0,  # Not in template
    }
    with pytest.raises(InvalidParamsError, match="Unknown keys"):
        process_params(params=params, params_template=params_template)


def test_passing_same_params_to_regimes_with_different_templates() -> None:
    """Test that passing same params dict to regimes with different templates fails.

    This documents expected behavior when:
    1. A non-terminal regime (e.g., 'alive') has many functions with parameters
    2. A terminal regime (e.g., 'dead') has only a simple utility function
    3. The user attempts to pass the same params dict to both regimes

    The terminal regime's params_template is empty because terminal regimes have no
    transitions, constraints, auxiliary functions, or H.

    When the user does: params={"alive": shared_params, "dead": shared_params}

    The process_params function correctly rejects the extra keys in the 'dead' part
    as "Unknown keys" because they don't exist in the dead regime's template.

    """
    # Template for a non-terminal regime with functions that have parameters
    alive_template = {
        "koopmans_aggregator": {"discount_factor": "float"},
        "utility": {"beta_mean": "float", "beta_std": "float"},
        "cons_util": {"sigma": "float", "bb": "float", "kappa": "float"},
        "next_health": {"probs_array": "float"},
    }

    # Template for a terminal regime - empty (no H, no transitions)
    dead_template: dict[str, dict[str, str]] = {}

    params_template = as_template(
        {
            "alive": alive_template,
            "dead": dead_template,
        }
    )

    # User's shared params dict - has all parameters for the alive regime
    shared_params = {
        "discount_factor": 1.0,
        "utility": {"beta_mean": 0.95, "beta_std": 0.02},
        "cons_util": {"sigma": 2.0, "bb": 13.0, "kappa": 0.87},
        "next_health": {"probs_array": 0.5},
    }

    # This is what the user might do - pass same params to both regimes
    # This fails because dead regime doesn't expect cons_util, utility, etc.
    params = {
        "alive": shared_params,
        "dead": shared_params,  # This has keys not in dead's template
    }

    # InvalidParamsError is raised because dead__cons_util__*, dead__utility__*,
    # etc. are not in the template
    with pytest.raises(InvalidParamsError, match="Unknown keys"):
        process_params(params=params, params_template=params_template)


def test_process_params_via_regular_params() -> None:
    """Test that stochastic-process params can be passed via regular params.

    ShockGrid discretization parameters now appear in the params_template under the
    state name (e.g., "adjustment_cost"), so users can pass them via regular params.
    """
    # Template includes ShockGrid params under the state name
    params_template = as_template(
        {
            "working_life": {
                "koopmans_aggregator": {"discount_factor": "float"},
                "utility": {"param": "float"},
                "adjustment_cost": {"start": "float", "stop": "float"},
            },
        }
    )

    params = {
        "working_life": {
            "discount_factor": 1.0,
            "utility": {"param": 0.5},
            "adjustment_cost": {
                "start": 0,
                "stop": 1,
            },
        },
    }

    result = process_params(params=params, params_template=params_template)
    assert result["working_life"]["adjustment_cost__start"] == 0
    assert result["working_life"]["adjustment_cost__stop"] == 1
