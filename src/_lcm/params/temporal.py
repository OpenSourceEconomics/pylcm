"""Static time alignment and declared temporal-consumer metadata."""

import inspect

import jax.numpy as jnp
import numpy as np

from _lcm.dtypes import CanonicalArrayWriter, canonical_float_dtype
from _lcm.time import TimeAxis, coordinate_kind, step_count
from _lcm.utils.ast_inspection import time_index_names
from lcm.exceptions import InvalidParamsError, ModelInitializationError
from lcm.temporal import TimeVarying, _validate_time_labels
from lcm.typing import TimeLabel, UserAge, UserFunction, ValueND


def temporal_parameter_names(func: UserFunction | None) -> frozenset[str]:
    """Read declarations through normal wrappers and scheduled sources."""
    if func is None:
        return frozenset()
    own = frozenset(getattr(func, "__lcm_time_params__", ()))
    if own:
        return own
    sources = getattr(func, "__lcm_sources__", ())
    if sources:
        return frozenset().union(
            *(temporal_parameter_names(source) for source in sources)
        )
    unwrapped = getattr(func, "__wrapped__", func)
    return temporal_parameter_names(unwrapped) if unwrapped is not func else frozenset()


def validate_temporal_variants(
    *, functions: tuple[UserFunction, ...], name: str
) -> frozenset[str]:
    """Require one temporal meaning for every parameter shared by variants."""
    names = frozenset().union(*(temporal_parameter_names(func) for func in functions))
    # Which parameter is refused first: sorted at the message boundary.
    for param in sorted(names):
        for func in functions:
            if param in temporal_parameter_names(func) and time_index_names(
                func=func, array_param_name=param
            ):
                raise ModelInitializationError(
                    f"{name}.{param}: a managed temporal parameter is already sliced "
                    "at the current period; remove its age/period indexing."
                )
            if param in inspect.signature(
                func
            ).parameters and param not in temporal_parameter_names(func):
                raise ModelInitializationError(
                    f"{name}.{param}: shared parameter mixes managed temporal "
                    "and unmanaged consumers. Use distinct parameter names."
                )
    return names


def time_gather_indices(
    *,
    labels: tuple[TimeLabel, ...],
    kind: str,
    ages: TimeAxis,
    required_periods: tuple[int, ...],
    name: str,
    check_duplicates: bool = True,
) -> tuple[int, ...]:
    """Validate all labels, discard surplus rows, then check selected coverage."""
    if kind != coordinate_kind(ages):
        raise InvalidParamsError(
            f"{name}: {kind} coordinates supplied to a {coordinate_kind(ages)} model."
        )
    _validate_time_labels(labels=labels, kind=kind, name=name)
    wanted: dict[UserAge | float, int] = {
        label: step for step, label in enumerate(ages.exact_values)
    }
    # Fraction labels have an exact public identity; support the AgeGrid's float
    # representation too, as existing named-Series input does.
    if kind == "age":
        wanted.update(
            {float(label): step for step, label in enumerate(ages.exact_values)}
        )
    positions: dict[int, int] = {}
    for index, label in enumerate(labels):
        step = wanted.get(label)
        if step is None:
            continue
        if check_duplicates and step in positions:
            raise InvalidParamsError(
                f"{name}: duplicate selected {kind} key {label!r}."
            )
        positions[step] = index
    missing = [ages.exact_values[p] for p in required_periods if p not in positions]
    if missing:
        raise InvalidParamsError(
            f"{name}: missing required {kind} coordinates {missing[:8]}."
        )
    return tuple(positions.get(step, -1) for step in range(step_count(ages)))


def align_time_varying[W: CanonicalArrayWriter | None](
    *,
    value: TimeVarying,
    ages: TimeAxis,
    required_periods: tuple[int, ...],
    name: str,
    array_writer: W,
) -> tuple[ValueND | np.ndarray, W]:
    """Gather static coordinates while keeping numeric values differentiable.

    A NumPy table stays NumPy with its own dtype, so the canonical cast range-checks
    the supplied values rather than values JAX already narrowed. The allocation
    owner comes back holding the array it placed; `None` places nothing.
    """
    # Exactly one of the two is set; `TimeVarying` refuses anything else.
    labels = value.periods if value.periods is not None else (value.ages or ())
    indices = time_gather_indices(
        labels=labels,
        kind="period" if value.periods is not None else "age",
        ages=ages,
        required_periods=required_periods,
        name=name,
    )
    if array_writer is not None:
        host = np.zeros(
            (step_count(ages), *value.values.shape[1:]), dtype=canonical_float_dtype()
        )
        selected = np.asarray(indices) >= 0
        host[selected] = np.asarray(value.values)[np.asarray(indices)[selected]]
        return array_writer.with_written(value=host, dtype=host.dtype, name=name)
    # Only structurally unread slots receive zeros. No required observation is
    # synthesized; coverage was checked before constructing a numeric array.
    if isinstance(value.values, np.ndarray):
        host = np.zeros(
            (step_count(ages), *value.values.shape[1:]), dtype=value.values.dtype
        )
        selected = np.asarray(indices) >= 0
        host[selected] = value.values[np.asarray(indices)[selected]]
        return host, array_writer
    values = jnp.asarray(value.values)
    if not values.shape[0]:
        return (
            jnp.zeros((step_count(ages), *values.shape[1:]), dtype=values.dtype),
            array_writer,
        )
    gather = tuple(i if i >= 0 else values.shape[0] for i in indices)
    return (
        jnp.take(values, jnp.asarray(gather), axis=0, mode="fill", fill_value=0),
        array_writer,
    )
