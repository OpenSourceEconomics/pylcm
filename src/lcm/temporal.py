"""Explicit temporal parameter declarations, independent of the model clock."""

import inspect
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import wraps
from typing import SupportsFloat, cast, no_type_check

import jax
import jax.numpy as jnp
import numpy as np
from beartype import beartype

from _lcm.beartype_conf import PARAMS_CONF
from _lcm.entry_validation import check_fields_first
from lcm.exceptions import InvalidParamsError
from lcm.typing import AgeLabel, PeriodLabel, ValueND
lazy from _lcm.typing import EconFunctionArg, frozen_host_array, read_only_host_array
lazy from lcm.typing import Period

# The static labels of a `TimeVarying`: its periods and its ages, one of them set.
type _Labels = tuple[tuple[PeriodLabel, ...] | None, tuple[AgeLabel, ...] | None]


@check_fields_first(fields=("periods", "ages"), error=InvalidParamsError)
@beartype(conf=PARAMS_CONF)
@dataclass(frozen=True, kw_only=True)
class TimeVarying:
    """Values with a leading time axis and exactly one set of static labels.

    `periods` are computational indices; `ages` are actual age labels.
    Surplus labels are silently discarded. Selected duplicates and missing
    coordinates a consumer can read are errors. Values remain JAX pytree leaves.
    """

    values: ValueND | np.ndarray
    """Numeric values whose leading dimension matches the supplied coordinates.

    A NumPy array is stored as a read-only copy, even if it already refuses writes.
    """

    # Coordinates are validated deterministically in preflight, including rows
    # outside the model grid; the type check samples one entry of each tuple.
    periods: tuple[PeriodLabel, ...] | None = None
    """Integer computational coordinates, mutually exclusive with ages."""

    ages: tuple[AgeLabel, ...] | None = None
    """Finite numeric age coordinates, mutually exclusive with periods."""

    def __post_init__(self) -> None:
        if self.periods is not None and self.ages is None:
            labels: tuple[PeriodLabel | AgeLabel, ...] = self.periods
        elif self.ages is not None and self.periods is None:
            labels = self.ages
        else:
            raise ValueError(
                "TimeVarying requires exactly one of periods and ages coordinates."
            )
        if self.values.ndim == 0 or self.values.shape[0] != len(labels):
            raise ValueError(
                "TimeVarying leading axis length must match its coordinate labels."
            )
        if isinstance(self.values, np.ndarray):
            object.__setattr__(self, "values", read_only_host_array(value=self.values))

    @classmethod
    def from_profile[P: PeriodLabel, A: AgeLabel](
        cls,
        *,
        values: ValueND | np.ndarray,
        labels: Sequence[Hashable],
        period_to_label: Mapping[P, Hashable] | None = None,
        age_to_label: Mapping[A, Hashable] | None = None,
    ) -> TimeVarying:
        """Gather an economic profile by an explicit time-to-label mapping.

        Give exactly one mapping:

        - `period_to_label` returns a period-labelled table, which serves period
          models;
        - `age_to_label` returns an age-labelled table, which serves age models.
          Age keys must be finite numbers.

        Several periods or ages may share a source label, so a table read at the
        next age can map the last age to its own row. Unused source rows are
        ignored. A mapped label missing from `labels` is an error, and so is a
        selected label that appears more than once in `labels`.
        """
        if period_to_label is not None and age_to_label is None:
            periods = _profile_coordinates(
                mapping=frozendict(period_to_label), kind="period"
            )
            ages = None
            selected = tuple(period_to_label[period] for period in periods)
        elif age_to_label is not None and period_to_label is None:
            periods = None
            ages = _profile_coordinates(mapping=frozendict(age_to_label), kind="age")
            selected = tuple(age_to_label[age] for age in ages)
        else:
            raise ValueError(
                "Profile requires exactly one of period_to_label and age_to_label."
            )
        if values.ndim == 0 or values.shape[0] != len(labels):
            raise ValueError("Profile leading axis length must match its labels.")
        required = set(selected)
        positions: dict[Hashable, int] = {}
        for index, label in enumerate(labels):
            if label not in required:
                continue
            if label in positions:
                raise ValueError(f"Profile has duplicate selected label {label!r}.")
            positions[label] = index
        missing = required - positions.keys()
        if missing:
            # Sorted at the message boundary; labels may mix types, hence by repr.
            shown = sorted(missing, key=repr)[:8]  # noqa: MOR006 - message; repr order
            raise ValueError(f"Profile is missing mapped labels {shown}.")
        indices = np.asarray(
            [positions[label] for label in selected],
            dtype=np.intp,
        )
        # A NumPy profile keeps its dtype, so model validation sees the exact values.
        # A fresh NumPy gather is marked read-only here, so the record stores it
        # without a second copy.
        gathered = (
            frozen_host_array(np.take(values, indices, axis=0))
            if isinstance(values, np.ndarray)
            else jnp.take(values, indices, axis=0)
        )
        return cls(values=gathered, periods=periods, ages=ages)


def _profile_coordinates[T: AgeLabel](
    *, mapping: frozendict[T, Hashable], kind: str
) -> tuple[T, ...]:
    """Check all coordinates before comparing them in chronological order."""
    _validate_time_labels(labels=tuple(mapping), kind=kind, name="Profile")  # noqa: MOR002 - validation checks every coordinate before sorting
    return tuple(sorted(mapping))


class UnlabelledTimeParameterWarning(UserWarning):
    """A manually indexed array has no labels with which to check its mapping."""


def _flatten(value: TimeVarying) -> tuple[tuple[ValueND | np.ndarray], _Labels]:
    return (value.values,), (value.periods, value.ages)


# keyword-only-exempt: library-callback=jax.tree_util.register_pytree_node
def _unflatten(labels: _Labels, values: Iterable[ValueND | np.ndarray]) -> TimeVarying:  # noqa: IMM001 - JAX passes the children of a pytree node as any iterable
    (value,) = values
    return TimeVarying(values=value, periods=labels[0], ages=labels[1])


jax.tree_util.register_pytree_node(TimeVarying, _flatten, _unflatten)


@dataclass(frozen=True, kw_only=True)
class _TemporalDecorator:
    names: tuple[str, ...]

    def __call__[R](self, func: Callable[..., R]) -> Callable[..., R]:
        original = inspect.signature(func)
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("time_varying_params requires distinct parameter names.")
        if set(self.names) - set(original.parameters) or set(self.names) & {
            "period",
            "age",
        }:
            raise ValueError(
                "time_varying_params must name actual parameter arguments, "
                "excluding age and period."
            )
        parameters = [
            p.replace(kind=inspect.Parameter.KEYWORD_ONLY)
            for p in original.parameters.values()  # noqa: MOR002 - signature order
        ]
        if "period" not in original.parameters:
            parameters.append(
                inspect.Parameter(
                    "period", inspect.Parameter.KEYWORD_ONLY, annotation=Period
                )
            )
        names = self.names
        parameter_names = tuple(p.name for p in parameters)
        defaults = tuple(
            (p.name, p.default)
            for p in parameters
            if p.default is not inspect.Parameter.empty
        )
        passes_period = "period" in original.parameters
        # Read here: the durable identity refuses a wrapper that uses `func` other than
        # by calling it.
        label = getattr(func, "__name__", type(func).__name__)

        # Outer instrumentation binds away callable-object metadata; keep a function.
        @no_type_check
        @wraps(func)
        def consume(*args: EconFunctionArg, **kwargs: EconFunctionArg) -> R:
            arguments = dict(defaults)
            arguments.update(zip(parameter_names[: len(args)], args, strict=True))
            arguments.update(kwargs)
            # A missing argument stays missing: the call of `func` reports it.
            for name in names:
                if name not in arguments or np.ndim(arguments[name]) == 0:
                    continue
                if "period" not in arguments:
                    msg = (
                        f"{label}() is missing the argument 'period'. It is "
                        "decorated with `time_varying_params` and needs `period` to "
                        f"select the current value of {name!r}. Pass `period` when "
                        "you call the function yourself. In a model, another "
                        f"function can take `{label}` as an argument instead of "
                        "calling it."
                    )
                    raise TypeError(msg)
                arguments[name] = arguments[name][arguments["period"]]
            if not passes_period:
                arguments.pop("period", None)
            return func(**arguments)

        object.__setattr__(
            consume, "__signature__", original.replace(parameters=parameters)
        )
        if not passes_period:
            # dags reads `__annotations__`, not `__signature__`, so `period` must
            # carry the type other regime functions annotate it with.
            object.__setattr__(
                consume,
                "__annotations__",
                {**inspect.get_annotations(func), "period": Period},
            )
        object.__setattr__(consume, "__lcm_time_params__", names)
        return consume


def time_varying_params(*names: str) -> _TemporalDecorator:
    """Declare temporal parameter slots before DAG compilation.

    Supply ``TimeVarying`` or a Series with named time coordinates. The consumer
    receives the current time slice. A scalar is a constant at every time.
    The decorated function takes `period` in addition to its own arguments. A
    direct call may leave it out if all temporal parameters are scalars and the
    function itself does not read `period`.
    States and other DAG nodes cannot be marked as temporal parameters.
    """
    return _TemporalDecorator(names=names)


def _validate_time_labels(
    *, labels: tuple[Hashable, ...], kind: str, name: str
) -> None:
    """Validate the schema before surplus observations can be discarded."""
    if kind == "period" and any(
        isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
        for v in labels
    ):
        raise InvalidParamsError(
            f"{name}: period coordinates must be integers, excluding booleans."
        )
    if kind == "age":
        # Any label may arrive here; one that `float` rejects is not numeric.
        try:
            finite = all(
                not isinstance(v, (bool, np.bool_, str))
                and np.isfinite(float(cast("SupportsFloat", v)))
                for v in labels
            )
        except TypeError, ValueError:
            finite = False
        if not finite:
            raise InvalidParamsError(
                f"{name}: age coordinates must be finite numeric labels."
            )
