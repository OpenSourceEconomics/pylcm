"""How a stored value function is read back at an arbitrary query point.

`create_v_interpolation_info` records the axis order, grids and category guards
of a regime's `V_arr`, and `get_V_interpolator` builds the callable the
continuation evaluates against it — process-aware, so an entered process node
is looked up rather than interpolated.
"""

import dataclasses
import functools
import inspect
import operator
from collections.abc import Callable
from typing import no_type_check

import jax
import jax.numpy as jnp
from dags import concatenate_functions
from dags.tree import qname_from_tree_path

from _lcm.grids import ContinuousGrid
from _lcm.grids.continuous import _clip_grid_value
from _lcm.grids.coordinates import get_irreg_coordinate, get_process_coordinate
from _lcm.grids.discrete import read_at_codes
from _lcm.params.edges import POINTS, process_param_names, target_grid_param_name
from _lcm.processes import _ContinuousStochasticProcess
from _lcm.regime_building.ndimage import map_coordinates
from _lcm.typing import ArrayTree, RegimeName, StateName
from _lcm.utils.functools import all_as_kwargs
from _lcm.variables import from_regime, get_grids
from lcm.grids import DiscreteGrid, IrregSpacedGrid
from lcm.regime import Regime as UserRegime
from lcm.typing import (
    BoolND,
    Float1D,
    FloatND,
    IntND,
    OffGrid,
    ReferenceName,
    ScalarFloat,
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class VInterpolationInfo:
    """Information to work with the output of a function evaluated on a state space.

    An example is the value function array, which is the output of the value function
    evaluated on the state space.

    """

    state_names: tuple[StateName, ...]
    """Tuple of state variable names."""

    discrete_states: frozendict[StateName, DiscreteGrid | _ContinuousStochasticProcess]
    """Immutable mapping of discrete state names to their grids."""

    continuous_states: frozendict[StateName, ContinuousGrid]
    """Immutable mapping of continuous state names to their grids."""


def create_v_interpolation_info(
    *, user_regime: UserRegime, sharded_state_names: frozenset[StateName] = frozenset()
) -> VInterpolationInfo:
    """Create state space info for V-function interpolation.

    Args:
        user_regime: User-form `Regime` instance.
        sharded_state_names: States assigned a device axis by the model.

    Returns:
        State space information for the regime.

    """
    variables = from_regime(
        user_regime=user_regime, sharded_state_names=sharded_state_names
    )
    grids = get_grids(user_regime=user_regime, sharded_state_names=sharded_state_names)

    discrete_states = {name: grids[name] for name in variables.discrete_state_names}
    continuous_states = {name: grids[name] for name in variables.continuous_state_names}

    return VInterpolationInfo(
        state_names=variables.state_names,
        # `variables.{discrete,continuous}_state_names` filter on
        # topology/process; ty can't see through that to narrow grid types.
        discrete_states=frozendict(discrete_states),  # ty: ignore[invalid-argument-type]
        continuous_states=frozendict(continuous_states),  # ty: ignore[invalid-argument-type]
    )


def get_V_interpolator(
    *,
    v_interpolation_info: VInterpolationInfo,
    state_prefix: str,
    V_arr_name: str,
    co_map_state_names: tuple[StateName, ...] = (),
    interpolate_process_axes: bool = False,
    entered_process_names: tuple[StateName, ...] = (),
    points_regime: RegimeName | None = None,
) -> Callable[..., FloatND]:
    """Create a function representation of a value function array.

    Generate a function that looks up discrete values and interpolates values for
    continuous variables on the value function array. The arguments of the resulting
    function can be split in two categories:

    1. The original arguments of the function that was used to pre-calculate the
       value function on the state space grid.
    2. Auxiliary arguments, such as information about the grids, which are needed
       for the interpolation.

    After partialling in all helper arguments, the resulting function behaves like
    an analytical function, i.e. it can be evaluated on points that do not lie on
    the grid points of the state variables. In particular, it can also be jitted,
    differentiated, and vmapped with JAX.

    Internally, the resulting function roughly does the following steps:

    - It looks up values at discrete variable positions (integer codes index directly
      into the array).
    - It translates values of continuous variables into coordinates needed for
      interpolation via jax.scipy.ndimage.map_coordinates.
    - It performs the interpolation.

    Depending on the grid, only a subset of these steps is relevant. The chosen
    implementation of each step is also adjusted to the type of grid. In particular we
    try to avoid searching for neighboring values on a grid and instead exploit
    structure in the grid to calculate where those entries are. The order in which the
    functions are called is determined by a DAG.

    Args:
        v_interpolation_info: Class containing all information needed to interpret the
            pre-calculated values of a function.
        state_prefix: Prefix that will be added to all argument names of the resulting
            function, except for the helper arguments.
        V_arr_name: The name of the argument via which the pre-calculated values, that
            have been evaluated on the state-space grid, will be passed into the
            resulting function.
        co_map_state_names: Tuple of discrete state names whose axes the caller has
            already sliced off `V_arr` (one device-local slice per value, via the
            backward-induction co-map). Their coordinates are dropped from the lookup
            so the interpolation reads the sliced array directly. Only fixed discrete
            states qualify. The remaining axes keep their target order.
        interpolate_process_axes: When `True`, build a PROCESS-AWARE interpolator
            (`_get_V_interpolator_process_aware`) instead of the ordinary
            integer-lookup / trailing-continuous-axes interpolator. A non-folded
            process axis (otherwise classified `discrete_states` for the ordinary
            Markov-chain solve path) is then interpolated rather than indexed,
            and the axes are handled in native `state_names` order, so it
            sidesteps `_fail_if_interpolation_axes_are_not_last`. Use this only
            for a reader that may receive an off-grid VALUE for a process axis (a
            `ProjectedRegimeValue` projection / gated-edge fallback); the ordinary
            continuation-value path always feeds a process axis its exact
            on-grid Markov-chain index and must keep using the fast integer
            lookup, so leave this `False` there.
        entered_process_names: Tuple of stochastic-process state names the caller
            enters at one declared physical value rather than drawing. Their axes
            are interpolated at that value instead of indexed, so the caller passes
            the value itself and the cost is one interpolation rather than the
            process's whole node axis.
        points_regime: Regime whose value the array holds, if the caller's parameters
            are another regime's: grid points supplied through the parameters are
            then read under that regime's name (`target_grid_param_name`).

    Returns:
        A callable that lets you treat the result of pre-calculating a function on the
            state space as an analytical function.

    Raises:
        ValueError: If `interpolate_process_axes` and `entered_process_names` are
            both given. The two ask for different treatment of a value outside a
            process's node range — clamping to the nearest node, and poisoning the
            read — so a reader that wants the second cannot get it from the first.

    """
    if interpolate_process_axes and entered_process_names:
        named = ", ".join(f"'{name}'" for name in entered_process_names)
        msg = (
            "get_V_interpolator takes either `interpolate_process_axes=True` or "
            f"`entered_process_names` ({named}), not both: the process-aware "
            "reader clamps an out-of-range value to the nearest node, while an "
            "entered process poisons a value the target cannot represent."
        )
        raise ValueError(msg)

    if interpolate_process_axes:
        return _get_V_interpolator_process_aware(
            v_interpolation_info=v_interpolation_info,
            state_prefix=state_prefix,
            V_arr_name=V_arr_name,
            co_map_state_names=co_map_state_names,
        )

    _fail_if_interpolation_axes_are_not_last(v_interpolation_info)
    _need_interpolation = bool(v_interpolation_info.continuous_states) or bool(
        entered_process_names
    )

    funcs: dict[
        str,
        Callable[..., ScalarFloat] | Callable[..., FloatND],
    ] = {}

    _discrete_axes = tuple(
        state_prefix + var
        for var in v_interpolation_info.state_names
        if var in v_interpolation_info.discrete_states and var not in co_map_state_names
    )

    _out_name = "__interpolation_data__" if _need_interpolation else "__fval__"
    funcs[_out_name] = _get_lookup_function(
        array_name=V_arr_name,
        axis_names=_discrete_axes,
        retained_axis_names=frozenset(
            state_prefix + var for var in entered_process_names
        ),
    )

    if _need_interpolation:
        for var in entered_process_names:
            process = v_interpolation_info.discrete_states[var]
            funcs[f"__{var}_coord__"] = _get_entered_process_coordinate_finder(
                in_name=state_prefix + var,
                process=process,
                param_names=process_param_names(
                    state=var,
                    params=process.params_to_pass_at_runtime,
                    params_regime=points_regime,
                )
                if isinstance(process, _ContinuousStochasticProcess)
                else (),
            )
        for var, grid_spec in v_interpolation_info.continuous_states.items():
            funcs[f"__{var}_coord__"] = _get_coordinate_finder(
                in_name=state_prefix + var,
                grid=grid_spec,
                points_regime=points_regime,
            )

        # An entered process keeps its axis in the array, and the lookup removes
        # every indexed axis ahead of it, so the axes left to interpolate are the
        # entered processes in state order followed by the continuous states.
        _continuous_axes = tuple(
            f"__{var}_coord__"
            for var in v_interpolation_info.state_names
            if var in entered_process_names
            or var in v_interpolation_info.continuous_states
        )
        funcs["__fval__"] = _get_interpolator(
            name_of_values_on_grid="__interpolation_data__",
            axis_names=_continuous_axes,
        )

    return concatenate_functions(
        functions=funcs,
        targets="__fval__",
        set_annotations=True,
    )


def _get_V_interpolator_process_aware(
    *,
    v_interpolation_info: VInterpolationInfo,
    state_prefix: str,
    V_arr_name: str,
    co_map_state_names: tuple[StateName, ...],
) -> Callable[..., FloatND]:
    """Read `V_arr` through one `map_coordinates` call, pinning categorical axes.

    Companion to `get_V_interpolator` (`interpolate_process_axes=True`).
    Unlike the ordinary path — integer fancy-indexing for `discrete_states`,
    then `map_coordinates` over the trailing `continuous_states` — this
    builds ONE coordinate per axis, in `v_interpolation_info.state_names`
    (i.e. `V_arr`'s actual axis) order, and reads the whole array at once:

    - A genuine `DiscreteGrid` axis (in `discrete_states`, not a process):
      the incoming value IS the integer node index already, so it is passed
      through unchanged and its axis is PINNED — read at that one node
      instead of between two. The dropped corner carries weight zero, so the
      answer is the one an unpinned read gives; what changes is that the
      interpolation box no longer doubles per categorical axis.
    - A process axis (`discrete_states`, `_ContinuousStochasticProcess`):
      the incoming value is treated as a genuine VALUE in the process's own
      units (not a node index) and mapped to a fractional coordinate via
      `grid.get_coordinate`, clamped to the node range (see
      `_get_process_coordinate_finder`) so an off-grid projection degrades to
      clamped linear extrapolation instead of `map_coordinates`' unclamped
      linear extrapolation.
    - A `continuous_states` axis: the existing `_get_coordinate_finder`.

    Doing every axis through the same `map_coordinates` call sidesteps
    `_fail_if_interpolation_axes_are_not_last`: axis order here is simply
    `V_arr`'s own axis order, independent of which axes are "discrete" vs.
    "continuous" in the ordinary path's sense.

    Args:
        v_interpolation_info: Class containing all information needed to interpret the
            pre-calculated values of a function.
        state_prefix: Prefix added to all argument names of the resulting function.
        V_arr_name: The name of the argument via which `V_arr` is passed in.
        co_map_state_names: State names whose axes are already sliced off `V_arr`
            by the caller; dropped from the coordinate list (see
            `get_V_interpolator`).

    Returns:
        A callable that lets you treat the result of pre-calculating a function on the
            state space as an analytical function.

    """
    funcs: dict[str, Callable[..., FloatND]] = {}
    axis_coord_names: list[str] = []
    categorical_axes: list[_CategoricalAxis] = []

    for var in v_interpolation_info.state_names:
        if var in co_map_state_names:
            continue
        coord_name = f"__{var}_coord__"
        if var in v_interpolation_info.continuous_states:
            funcs[coord_name] = _get_coordinate_finder(
                in_name=state_prefix + var,
                grid=v_interpolation_info.continuous_states[var],
            )
        else:
            grid_or_process = v_interpolation_info.discrete_states[var]
            if isinstance(grid_or_process, _ContinuousStochasticProcess):
                funcs[coord_name] = _get_process_coordinate_finder(
                    in_name=state_prefix + var,
                    grid=grid_or_process,
                )
            else:
                funcs[coord_name] = _get_identity_coordinate(in_name=state_prefix + var)
                categorical_axes.append(
                    _CategoricalAxis(
                        coord_name=coord_name,
                        value_name=state_prefix + var,
                        n_categories=len(grid_or_process.codes),
                    )
                )
        axis_coord_names.append(coord_name)

    read_name = "__read__" if categorical_axes else "__fval__"
    if axis_coord_names:
        funcs[read_name] = _get_interpolator(
            name_of_values_on_grid=V_arr_name,
            axis_names=tuple(axis_coord_names),
            pinned_axis_names=frozenset(axis.coord_name for axis in categorical_axes),
        )
    else:
        # A stateless value (or a fully co-mapped value) is already a scalar.
        # Use the ordinary reader's lookup rather than a zero-dimensional stencil.
        funcs[read_name] = _get_lookup_function(
            array_name=V_arr_name,
            axis_names=(),
        )
    if categorical_axes:
        funcs["__fval__"] = _get_named_category_guard(
            read_name=read_name,
            categorical_axes=tuple(categorical_axes),
        )

    return concatenate_functions(
        functions=funcs,
        targets="__fval__",
        set_annotations=True,
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _CategoricalAxis:
    """One genuine `DiscreteGrid` axis of a process-aware V read."""

    coord_name: str
    """Name of the DAG node holding the axis value once checked for integrality."""

    value_name: str
    """Name of the argument through which the axis value arrives."""

    n_categories: int
    """Number of categories of the grid, i.e. the length of the axis."""


def _get_named_category_guard(
    *,
    read_name: str,
    categorical_axes: tuple[_CategoricalAxis, ...],
) -> Callable[..., FloatND]:
    """Create a function that discards a read whose axes named no category.

    A category code lies in `[0, n_categories - 1]`, and a value outside that
    range names no more of a state than one strictly between two codes does.
    Neither can be read, so both are refused the same way:

    - Evaluated on a concrete value (outside a JAX trace), it raises and names
      the axis.
    - Under a trace the value is not available to a Python conditional, so the
      read is replaced by NaN, leaving it reportable as NaN rather than
      readable as the nearest category's value.

    Args:
        read_name: Name of the DAG node holding the value read off `V_arr`.
        categorical_axes: Tuple of the genuine `DiscreteGrid` axes the read
            selected.

    Returns:
        A callable with keyword-only arguments `[read_name, *coord names]`
        returning the read, or NaN where an axis named no category.

    """
    return _NamedCategoryGuard(read_name=read_name, categorical_axes=categorical_axes)


def _fail_if_code_is_off_the_axis(
    *,
    axis: _CategoricalAxis,
    coordinate: FloatND | IntND,
    on_axis: BoolND,
) -> None:
    """Fail if a concrete categorical value lies outside its grid's codes.

    Args:
        axis: The categorical axis the value was read on.
        coordinate: The value read on that axis.
        on_axis: Whether the value is one of the axis's codes.

    Raises:
        ValueError: If the value is known to lie outside the axis. Under a JAX
            trace it is not, and the caller poisons the read instead.

    """
    try:
        every_code_on_axis = bool(jnp.all(on_axis))
    except jax.errors.ConcretizationTypeError:
        return
    if not every_code_on_axis:
        msg = (
            f"Categorical state '{axis.value_name}' was read at a code outside "
            f"its `DiscreteGrid`, which names no category: {coordinate}. A "
            f"categorical value must be one of the {axis.n_categories} integer "
            "codes of its grid."
        )
        raise ValueError(msg)


def _get_process_coordinate_finder(
    *,
    in_name: str,
    grid: _ContinuousStochasticProcess,
) -> Callable[..., FloatND]:
    """Create a function that maps a process VALUE to a clamped node coordinate.

    Unlike the ordinary `_get_coordinate_finder` (whose generic branch also
    calls `grid.get_coordinate` for a `_ContinuousStochasticProcess`, but is
    only ever reached for a genuine `continuous_states` axis, never a process
    one), this clamps the result to `[0, n_points - 1]`. Both
    `get_irreg_coordinate` (inside `grid.get_coordinate`) and
    `map_coordinates` extrapolate linearly beyond the node range on their
    own; left uncomposed, a projected shock value far outside the process's
    discretized support would extrapolate TWICE, so clamping here keeps an
    out-of-range projection a graceful (bounded) read of the nearest node
    instead of a silent blow-up.

    Args:
        in_name: Name via which the value to be translated into a coordinate will be
            passed into the resulting function.
        grid: The continuous stochastic process whose node axis the
            value is translated onto.

    Returns:
        A callable with keyword-only argument [in_name] that translates a process
        value into a clamped coordinate on its node axis.

    """
    return _ProcessCoordinateFinder(in_name=in_name, grid=grid)


def _get_identity_coordinate(*, in_name: str) -> Callable[..., FloatND]:
    """Create a function that places a genuine discrete axis value on its own axis.

    Used by `_get_V_interpolator_process_aware` for a genuine (non-process)
    `discrete_states` axis: the incoming value is the exact integer node
    index, so it is the coordinate on that axis directly — no translation
    needed.

    Each node of such an axis is a category, and nothing lies between two of
    them, so a coordinate strictly between two nodes names no state at all.
    A linear interpolation would happily return the weighted blend of the two
    categories' values, which is why a non-integral coordinate is refused
    here rather than interpolated:

    - Evaluated on a concrete value (outside a JAX trace), it raises and
      names the axis.
    - Under a trace the value is not available to a Python conditional, so
      the coordinate is poisoned to NaN instead, which carries through the
      interpolation and leaves the read reportable as NaN rather than
      readable as a blend.

    Args:
        in_name: Name via which the value is passed into the resulting function.

    Returns:
        A callable with keyword-only argument [in_name] that returns that argument
        as a coordinate, refusing a value that names no category.

    """

    return _IdentityCoordinate(in_name=in_name)


def _get_lookup_function(
    *,
    array_name: str,
    axis_names: tuple[str, ...],
    retained_axis_names: frozenset[str] = frozenset(),
) -> Callable[..., FloatND]:
    """Create a function that emulates indexing into an array via named axes.

    Args:
        array_name: The name of the array into which the function indexes.
        axis_names: Tuple of strings with names for each axis in the array.
        retained_axis_names: Names among `axis_names` to keep rather than index —
            an axis to be interpolated afterwards. It takes a full slice, so the
            axes left over are the retained ones in their own order followed by
            whatever trailed them.

    Returns:
        A callable with the keyword-only arguments `[*axis_names]` minus the
        retained ones, that looks up values from an array called `array_name`.

    """
    return _LookupWrapper(
        array_name=array_name,
        axis_names=axis_names,
        retained_axis_names=retained_axis_names,
    )


def _get_entered_process_coordinate_finder(
    *,
    in_name: str,
    process: DiscreteGrid | _ContinuousStochasticProcess,
    param_names: tuple[tuple[str, str], ...] = (),
) -> Callable[..., FloatND]:
    """Create a function placing a declared entry value on a process's node axis.

    A declared entry names one physical value, and the target holds its value
    function on the process's nodes. The coordinate of that value on those nodes
    is what the interpolation needs, and interpolating there is the same number
    the node basis expresses — at the cost of one interpolation rather than the
    whole node axis.

    Args:
        in_name: Name via which the declared physical value arrives.
        process: The target grid holding the landing value.
        param_names: Each live argument paired with its process field.

    Returns:
        A coordinate reader that poisons unsupported landings.

    Raises:
        ValueError: If the reader would lack a required process field.

    """
    if (
        isinstance(process, _ContinuousStochasticProcess)
        and not process.is_fully_specified
    ):
        if (
            tuple(field for _, field in param_names)
            != process.params_to_pass_at_runtime
        ):
            msg = f"Incomplete process parameters for entry through {in_name!r}"
            raise ValueError(msg)
        return _EnteredProcessCoordinateFinder(
            in_name=in_name, gridpoints=process, param_names=param_names
        )
    return _EnteredProcessCoordinateFinder(in_name=in_name, gridpoints=process.to_jax())


def _get_coordinate_finder(
    *,
    in_name: str,
    grid: ContinuousGrid,
    points_regime: RegimeName | None = None,
) -> Callable[..., FloatND]:
    """Create a function that translates a value into coordinates on a grid.

    The resulting coordinates can be used to do linear interpolation via
    jax.scipy.ndimage.map_coordinates.

    Args:
        in_name: Name via which the value to be translated into coordinates will be
            passed into the resulting function.
        grid: The continuous grid on which the value is to be translated into
            coordinates.
        points_regime: Regime whose name qualifies points supplied through the
            parameters, or `None` to read them under the state's name alone.

    Returns:
        A callable with keyword-only argument [in_name] that translates a value into
        coordinates on a grid.

    """
    if isinstance(grid, IrregSpacedGrid):
        if grid.pass_points_at_runtime:
            state_name = in_name.removeprefix("next_")
            points_param = (
                qname_from_tree_path((state_name, POINTS))
                if points_regime is None
                else target_grid_param_name(
                    target=points_regime, state=state_name, param=POINTS
                )
            )
            return _RuntimePointsIrregCoordinateFinder(
                in_name=in_name, points_param=points_param, off_grid=grid.off_grid
            )
        return _FixedPointsIrregCoordinateFinder(
            in_name=in_name, points=grid.to_jax(), off_grid=grid.off_grid
        )

    # All other grid types (LinSpaced, LogSpaced, Piecewise*,
    # _ContinuousStochasticProcess)
    return _GridCoordinateFinder(
        in_name=in_name,
        grid=grid,
        clip_points=(
            grid.to_jax() if grid.off_grid in ("clip_lookup", "clip_state") else None
        ),
    )


def _get_interpolator(
    *,
    name_of_values_on_grid: str,
    axis_names: tuple[str, ...],
    pinned_axis_names: frozenset[str] = frozenset(),
) -> Callable[..., FloatND]:
    """Create a function interpolator via named axes.

    Args:
        name_of_values_on_grid: The name of the argument via which the pre-calculated
            values, that have been evaluated on a grid, will be passed into the
            resulting function.
        axis_names: Names of the axes in the data array.
        pinned_axis_names: Names among `axis_names` whose coordinate names a
            node exactly, so the axis is read at that one node rather than
            between two.

    Returns:
        A callable that interpolates a function via named axes.

    """
    return _Interpolator(
        name_of_values_on_grid=name_of_values_on_grid,
        axis_names=axis_names,
        pinned_axes=tuple(
            axis for axis, var in enumerate(axis_names) if var in pinned_axis_names
        ),
    )


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _NamedCategoryGuard:
    """Discard a read whose categorical axes named no category."""

    read_name: str
    """Name of the DAG node holding the value read off `V_arr`."""
    categorical_axes: tuple[_CategoricalAxis, ...]
    """The genuine `DiscreteGrid` axes the read selected."""

    def __post_init__(self) -> None:
        _publish_signature(
            target=self,
            args=tuple((arg, "FloatND") for arg in self.arg_names),
            return_annotation="FloatND",
            name="guard_named_categories",
        )

    @property
    def arg_names(self) -> tuple[str, ...]:
        """The read's name followed by each categorical coordinate name."""
        return (self.read_name, *(axis.coord_name for axis in self.categorical_axes))

    # The kernel is traced with whatever leaves its caller supplies -- tracers,
    # Python scalars, arrays of either integer width -- so its annotations
    # document the contract and are not enforced at call time.
    @no_type_check
    def __call__(self, *args: FloatND, **kwargs: FloatND) -> FloatND:
        kwargs = all_as_kwargs(
            args=args, kwargs=frozendict(kwargs), arg_names=self.arg_names
        )
        on_axes = []
        for axis in self.categorical_axes:
            coordinate = kwargs[axis.coord_name]
            on_axis = (coordinate >= 0) & (coordinate <= axis.n_categories - 1)
            _fail_if_code_is_off_the_axis(
                axis=axis, coordinate=coordinate, on_axis=on_axis
            )
            on_axes.append(on_axis)
        # The caller builds this guard only for a read with at least one
        # categorical axis, so there is always a mask to reduce.
        names_a_category = functools.reduce(operator.and_, on_axes)
        return jnp.where(names_a_category, kwargs[self.read_name], jnp.nan)


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _ProcessCoordinateFinder:
    """Map a process VALUE to a coordinate clamped onto its node axis."""

    in_name: str
    """Name under which the value arrives."""
    grid: _ContinuousStochasticProcess
    """The process whose node axis the value is translated onto."""

    def __post_init__(self) -> None:
        _publish_signature(
            target=self,
            args=((self.in_name, "FloatND"),),
            return_annotation="FloatND",
            name="find_process_coordinate",
        )

    @no_type_check
    def __call__(self, *args: FloatND, **kwargs: FloatND) -> FloatND:
        kwargs = all_as_kwargs(
            args=args, kwargs=frozendict(kwargs), arg_names=(self.in_name,)
        )
        coordinate = self.grid.get_coordinate(kwargs[self.in_name])
        return jnp.clip(coordinate, 0.0, self.grid.n_points - 1)


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _IdentityCoordinate:
    """Place a genuine discrete axis value on its own axis, refusing a non-code."""

    in_name: str
    """Name under which the value arrives."""

    def __post_init__(self) -> None:
        _publish_signature(
            target=self,
            args=((self.in_name, "FloatND"),),
            return_annotation="FloatND",
            name="identity_coordinate",
        )

    @no_type_check
    def __call__(self, *args: FloatND, **kwargs: FloatND) -> FloatND:
        kwargs = all_as_kwargs(
            args=args, kwargs=frozendict(kwargs), arg_names=(self.in_name,)
        )
        value = kwargs[self.in_name]
        if jnp.issubdtype(jnp.asarray(value).dtype, jnp.integer):
            # An integer code is a category by construction, and returning it
            # untouched keeps the coordinate's dtype the caller's own.
            return value
        names_a_category = value == jnp.round(value)
        try:
            all_name_a_category = bool(jnp.all(names_a_category))
        except jax.errors.ConcretizationTypeError:
            return jnp.where(names_a_category, value, jnp.nan)
        if not all_name_a_category:
            msg = (
                f"Categorical state '{self.in_name}' was read at a coordinate that "
                "lies strictly between two of its categories, which names no "
                f"category: {value}. A categorical value must be one of the "
                "integer codes of its `DiscreteGrid`."
            )
            raise ValueError(msg)
        return value


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _LookupWrapper:
    """Index into an array via named axes, keeping the retained ones whole."""

    array_name: str
    """Name of the array argument."""
    axis_names: tuple[str, ...]
    """Names of the array's axes, in order."""
    retained_axis_names: frozenset[str]
    """Axes that take a full slice instead of an index."""

    def __post_init__(self) -> None:
        _publish_signature(
            target=self,
            args=tuple((arg, "FloatND | IntND") for arg in self.arg_names),
            return_annotation="FloatND",
            name="lookup_wrapper",
        )

    @property
    def arg_names(self) -> tuple[str, ...]:
        """The indexed axis names followed by the array name."""
        indexed = (
            var for var in self.axis_names if var not in self.retained_axis_names
        )
        return (*indexed, self.array_name)

    @no_type_check
    def __call__(self, *args: FloatND | IntND, **kwargs: FloatND | IntND) -> FloatND:
        kwargs = all_as_kwargs(
            args=args, kwargs=frozendict(kwargs), arg_names=self.arg_names
        )
        positions = tuple(
            slice(None) if var in self.retained_axis_names else kwargs[var]
            for var in self.axis_names
        )
        return read_at_codes(array=kwargs[self.array_name], positions=positions)


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _EnteredProcessCoordinateFinder:
    """Place a declared entry value on a process's node axis, NaN off its support."""

    in_name: str
    """Name under which the declared physical value arrives."""
    gridpoints: Float1D | _ContinuousStochasticProcess
    """Fixed nodes or a process completed at evaluation."""
    param_names: tuple[tuple[str, str], ...] = ()
    """Runtime arguments paired with the process fields they supply."""

    def __post_init__(self) -> None:
        _publish_signature(
            target=self,
            args=(
                (self.in_name, "FloatND"),
                *((name, "FloatND") for name, _ in self.param_names),
            ),
            return_annotation="FloatND",
            name="find_entered_process_coordinate",
        )

    @no_type_check
    def __call__(self, *args: FloatND, **kwargs: FloatND) -> FloatND:
        kwargs = all_as_kwargs(
            args=args,
            kwargs=frozendict(kwargs),
            arg_names=(self.in_name, *(name for name, _ in self.param_names)),
        )
        value = kwargs[self.in_name]
        points = self.gridpoints
        if isinstance(points, _ContinuousStochasticProcess):
            points = points.compute_gridpoints(
                **points.params,
                **{field: kwargs[name] for name, field in self.param_names},
            )
        coordinate = get_process_coordinate(value=value, nodes=points)
        # The interpolation extrapolates outside the node range rather than
        # refusing, and the target has no representation out there, so an entry
        # naming such a value is poisoned here and the solve-time check names the
        # regime and period.
        #
        # The test is on the physical value, not its coordinate. A coordinate only
        # stands in for the value where the map is invertible, which it is not on
        # a support of one node: there every value shares the sole index, so a
        # coordinate test would accept the whole real line.
        on_support = (value >= points[0]) & (value <= points[-1])
        return jnp.where(on_support, coordinate, jnp.nan)


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _RuntimePointsIrregCoordinateFinder:
    """Translate a value into a coordinate on an irregular grid supplied at runtime."""

    in_name: str
    """Name under which the value arrives."""
    points_param: str
    """Qualified name of the runtime parameter carrying the grid points."""
    off_grid: OffGrid = dataclasses.field(
        default="extrapolate", metadata={"fingerprint_omit_if_default": True}
    )
    """The declared policy for exterior lookup values."""

    def __post_init__(self) -> None:
        _publish_signature(
            target=self,
            args=((self.in_name, "FloatND"), (self.points_param, "FloatND")),
            return_annotation="FloatND",
            name="find_irreg_coordinate",
        )

    @no_type_check
    def __call__(self, *args: FloatND, **kwargs: FloatND) -> FloatND:
        kwargs = all_as_kwargs(
            args=args,
            kwargs=frozendict(kwargs),
            arg_names=(self.in_name, self.points_param),
        )
        points = kwargs[self.points_param]
        value = kwargs[self.in_name]
        if self.off_grid in ("clip_lookup", "clip_state"):
            value = _clip_grid_value(value=value, points=points)
        return get_irreg_coordinate(value=value, points=points)


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _FixedPointsIrregCoordinateFinder:
    """Translate a value into a coordinate on an irregular grid with fixed points."""

    in_name: str
    """Name under which the value arrives."""
    points: Float1D
    """The grid's points."""
    off_grid: OffGrid = dataclasses.field(
        default="extrapolate", metadata={"fingerprint_omit_if_default": True}
    )
    """The declared policy for exterior lookup values."""

    def __post_init__(self) -> None:
        _publish_signature(
            target=self,
            args=((self.in_name, "FloatND"),),
            return_annotation="FloatND",
            name="find_irreg_coordinate",
        )

    @no_type_check
    def __call__(self, *args: FloatND, **kwargs: FloatND) -> FloatND:
        kwargs = all_as_kwargs(
            args=args, kwargs=frozendict(kwargs), arg_names=(self.in_name,)
        )
        value = kwargs[self.in_name]
        if self.off_grid in ("clip_lookup", "clip_state"):
            value = _clip_grid_value(value=value, points=self.points)
        return get_irreg_coordinate(value=value, points=self.points)


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _GridCoordinateFinder:
    """Translate a value into a coordinate via the grid's own `get_coordinate`."""

    in_name: str
    """Name under which the value arrives."""
    grid: ContinuousGrid
    """The grid the value is placed on."""
    clip_points: Float1D | None = dataclasses.field(
        default=None, metadata={"fingerprint_omit_if_default": True}
    )
    """Concrete clipping nodes, resolved before tracing coordinate lookup."""

    def __post_init__(self) -> None:
        _publish_signature(
            target=self,
            args=((self.in_name, "FloatND"),),
            return_annotation="FloatND",
            name="find_coordinate",
        )

    @no_type_check
    def __call__(self, *args: FloatND, **kwargs: FloatND) -> FloatND:
        kwargs = all_as_kwargs(
            args=args, kwargs=frozendict(kwargs), arg_names=(self.in_name,)
        )
        value = kwargs[self.in_name]
        if self.clip_points is not None:
            # Clip physical values before a logarithmic coordinate can become NaN.
            value = _clip_grid_value(value=value, points=self.clip_points)
        return self.grid.get_coordinate(value)


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _Interpolator:
    """Interpolate values on a grid via named coordinate axes."""

    name_of_values_on_grid: str
    """Name of the argument carrying the values evaluated on the grid."""
    axis_names: tuple[str, ...]
    """Names of the axes in the data array."""
    pinned_axes: tuple[int, ...]
    """Axes read at exactly one node rather than between two."""

    def __post_init__(self) -> None:
        _publish_signature(
            target=self,
            args=tuple((arg, "FloatND") for arg in self.arg_names),
            return_annotation="FloatND",
            name="interpolate",
        )

    @property
    def arg_names(self) -> tuple[str, ...]:
        """The values name followed by the axis names."""
        return (self.name_of_values_on_grid, *self.axis_names)

    @no_type_check
    def __call__(self, *args: FloatND, **kwargs: FloatND) -> FloatND:
        kwargs = all_as_kwargs(
            args=args, kwargs=frozendict(kwargs), arg_names=self.arg_names
        )
        coordinates = jnp.array([kwargs[var] for var in self.axis_names])
        return map_coordinates(
            input=kwargs[self.name_of_values_on_grid],
            coordinates=coordinates,
            pinned_axes=self.pinned_axes,
        )


def _publish_signature(
    *,
    target: Callable[..., ArrayTree],
    args: tuple[tuple[ReferenceName, str], ...],
    return_annotation: str,
    name: str,
) -> None:
    """Publish a DAG-facing signature, annotations, and name on a callable instance.

    The instance is a frozen dataclass, so the attributes go through
    `object.__setattr__`. `args` pairs each argument name with its annotation
    string, in signature order; the DAG reads both the signature and
    `__annotations__`.
    """
    signature = inspect.Signature(
        [
            inspect.Parameter(
                arg, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=annotation
            )
            for arg, annotation in args
        ],
        return_annotation=return_annotation,
    )
    object.__setattr__(target, "__signature__", signature)
    object.__setattr__(
        target, "__annotations__", {**dict(args), "return": return_annotation}
    )
    object.__setattr__(target, "__name__", name)


def _fail_if_interpolation_axes_are_not_last(
    v_interpolation_info: VInterpolationInfo,
) -> None:
    """Fail if the continuous variables are not the last elements in var_names.

    Args:
        v_interpolation_info: Class containing all information needed to interpret the
            precalculated values of a function.

    Raises:
        ValueError: If the continuous variables are not the last elements in var_names.

    """
    common = set(v_interpolation_info.continuous_states) & set(
        v_interpolation_info.state_names
    )

    if common:
        n_common = len(common)
        if sorted(common) != sorted(v_interpolation_info.state_names[-n_common:]):
            msg = "Continuous variables need to be the last entries in var_names."
            raise ValueError(msg)
