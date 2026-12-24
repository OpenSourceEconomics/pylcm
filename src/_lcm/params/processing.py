"""Process user-provided params into internal params.

`broadcast_to_template` resolves user-supplied parameters against the
model's template, and `cast_params_to_canonical_dtypes` then runs a
boundary-cast pass that normalises every numeric leaf to a canonical pylcm
dtype:

- Python `bool` (and `np.bool_` arrays) cast to `jnp.bool_`.
- Python `int` and typed integer arrays cast to `jnp.int32`. Out-of-
  range values surface as `ValueError`. In a slot whose numeric role is
  `NumericRole.FLOAT` they cast to `canonical_float_dtype()` instead.
- Python `float` and typed float arrays cast to `canonical_float_dtype()`.
  Down-cast overflow surfaces as `OverflowError`.
- `UserMappingLeaf` / `UserSequenceLeaf` containers (covering both the
  user-input variant and the canonical narrow variant) recurse, always
  emitting a canonical `MappingLeaf` / `SequenceLeaf`.

The pass runs as the *last* step over `flat_params` — `pd.Series`
leaves are reshaped to JAX arrays via `convert_series_in_params`
beforehand, so by the time the cast walks the tree, every numeric leaf
is either a JAX array, a numpy array, or a Python scalar.

Anything else (`pd.Series` (defensive), strings, complex/object arrays,
custom objects) raises `InvalidParamsError` with the offending leaf's
qualified name.
"""

from collections.abc import Mapping
from typing import Protocol, cast, runtime_checkable

import jax
import jax.core
import jax.numpy as jnp
import numpy as np
import pandas as pd
from dags.tree import QNAME_DELIMITER, qname_from_tree_path, tree_path_from_qname
from jax import Array

from _lcm.dtypes import (
    CanonicalArrayWriter,
    safe_to_float_dtype_with_writer,
    safe_to_int_dtype_with_writer,
)
from _lcm.entry_validation import fail_if_mistyped
from _lcm.params.edges import EDGES, user_path
from _lcm.params.mapping_leaf import MappingLeaf
from _lcm.params.numeric_roles import NumericRole
from _lcm.params.sequence_leaf import SequenceLeaf
from _lcm.typing import (
    EdgeParamsTemplate,
    FlatEdgeParams,
    FlatParams,
    FlatRegimeParams,
    ParamsLeaf,
    ParamsTemplate,
    QualifiedName,
    RegimeName,
    RegimeParamsTemplate,
    RegimeParamsTemplateNode,
)
from _lcm.utils.containers import ensure_containers_are_immutable, in_message_order
from _lcm.utils.error_messages import format_messages, path_segment_name_errors
from _lcm.utils.namespace import ParamsQnameDepth, flatten_regime_namespace
from lcm.exceptions import InvalidNameError, InvalidParamsError
from lcm.params import LeafEntry, UserMappingLeaf, UserSequenceLeaf
from lcm.typing import (
    FunctionName,
    IntND,
    ParameterName,
    ReferenceName,
    UserParams,
    UserParamsLeaf,
)


def broadcast_to_template(
    *,
    params: UserParams,
    template: ParamsTemplate,
    required: bool = True,
    already_consumed: frozenset[str] = frozenset(),
) -> FlatParams:
    """Broadcast user params to template shape via most-to-least-specific resolution.

    For each template qname, search for a matching user value at:

    1. Exact match: `regime__function__param`, or for per-target transition
       params `regime__target__function__param`
    2. Coarse function level (per-target qnames only):
       `regime__function__param` — one value broadcasts over the targets
    3. Regime level: `regime__param`
    4. Model level: `param`

    Returns the resolved structure with leaves left as the user supplied
    them; dtype canonicalisation is a separate step
    (`cast_params_to_canonical_dtypes`).

    Args:
        params: User-provided values at any nesting depth.
        template: Target structure defining all valid keys.
        required: If True, raise when any template key has no match.
        already_consumed: Flat keys an earlier stage resolved and acted on, so
            that a value which pinned something no longer in the template is not
            reported as unknown. A process law bound into its grid is the case:
            binding removes its slot, and a broadcast that bound it may serve
            other slots too, so the key stays in the params it is passed here.

    Returns:
        Immutable mapping from regime name to mapping of `func__param`
        keys to resolved values. All regime keys from the template are
        present (possibly with empty inner mappings when `required` is
        False).

    Raises:
        InvalidParamsError: On missing required keys or unknown user keys.
        InvalidNameError: On ambiguous multi-level specification.

    """
    fail_if_mistyped(
        label="params", value=params, hint=UserParams, error=InvalidParamsError
    )
    template_flat = flatten_regime_namespace(template)
    params_flat = flatten_regime_namespace(params)

    # User values, unvalidated until `cast_params_to_canonical_dtypes`.
    result: dict[RegimeName, dict[QualifiedName, UserParamsLeaf]] = {
        name: {} for name in template if name != EDGES
    }
    edge_result: dict[RegimeName, dict[QualifiedName, UserParamsLeaf]] = {
        source: {} for source in template.get(EDGES, {})
    }
    used_keys: set[str] = set()
    missing: list[str] = []

    for qname in template_flat:
        candidates = find_param_candidates(qname=qname, params_flat=params_flat)

        if len(candidates) > 1:
            raise InvalidNameError(
                f"Ambiguous parameter specification for {qname!r}. "
                f"Found values at: {candidates}"
            )

        path = tree_path_from_qname(qname)
        if candidates:
            chosen = candidates[0]
            regime, remainder = path[0], qname_from_tree_path(path[1:])
            if regime == EDGES:
                source, slot = path[1], qname_from_tree_path(path[2:])
                edge_result[source][slot] = params_flat[chosen]
            else:
                result[regime][remainder] = params_flat[chosen]
            used_keys.add(chosen)
        elif required:
            missing.append(user_path(path=path) if path[0] == EDGES else qname)

    unknown = frozenset(params_flat) - used_keys - already_consumed
    if missing or unknown:
        messages = []
        if missing:
            messages.append(f"Missing required parameter(s): {missing}")
        if unknown:
            messages.append(f"Unknown keys: {sorted(unknown)}")
            messages.extend(
                _edge_slot_hints(unknown=unknown, template_flat=template_flat)
            )
        raise InvalidParamsError(" ".join(messages))

    frozen: dict[
        RegimeName,
        frozendict[QualifiedName, UserParamsLeaf]
        | frozendict[RegimeName, frozendict[QualifiedName, UserParamsLeaf]],
    ] = {k: frozendict(v) for k, v in result.items()}
    if EDGES in template:
        frozen[EDGES] = frozendict(
            {source: frozendict(v) for source, v in edge_result.items()}
        )
    return cast("FlatParams", frozendict(frozen))


def _edge_slot_hints(
    *, unknown: frozenset[str], template_flat: frozendict[str, str]
) -> tuple[str, ...]:
    """Point each unknown key written under a source regime at its edge slots.

    A value written under a regime never reaches a callable `Model(edges=...)`
    declares. When an unknown key under a regime ends in an argument name that
    an edge slot of that source reads, the slot's own path is what was meant.

    Args:
        unknown: The user's flat keys no template slot consumed.
        template_flat: The flattened template.

    Returns:
        One message per unknown key with matching edge slots, in key order.

    """
    slots: dict[tuple[RegimeName, ParameterName], list[str]] = {}
    for qname in sorted(template_flat):
        path = tree_path_from_qname(qname)
        if path[0] == EDGES:
            slots.setdefault((path[1], path[-1]), []).append(user_path(path=path))
    hints = []
    for key in sorted(unknown):
        path = tree_path_from_qname(key)
        matches = slots.get((path[0], path[-1]), []) if len(path) > 1 else []
        if matches:
            hints.append(
                f"{key!r} is written under the regime {path[0]!r}, which feeds "
                "only that regime's own functions. A parameter of a callable "
                "declared in `Model(edges=...)` lives at its declaration path "
                f"({', '.join(matches)}), once for every callable of the source "
                f"at {user_path(path=(EDGES, path[0], path[-1]))}, or at the "
                "model level."
            )
    return tuple(hints)


def materialize_granular_transition_params(
    *,
    flat_params: FlatParams,
    expansions: frozendict[RegimeName, frozendict[str, tuple[str, ...]]],
    target_grid_params: frozendict[RegimeName, frozenset[QualifiedName]],
) -> FlatParams:
    """Spell what a regime reads per target with the target's name.

    Canonical flat params always key transition-law params per target
    (`<target>__<law>__<param>`), matching the engine's target-prefixed
    function qnames. A coarse user spelling resolves against the coarse
    template key first; this pass replaces each such entry with one entry
    per granular prefix, every target sharing the same leaf object —
    bit-identical arithmetic and no per-target copies.

    A regime also interpolates on its targets' grids and draws from their processes,
    so it gets the grid points and process parameters supplied for them under a tagged
    target key, again sharing the leaf.

    Args:
        flat_params: Template-shaped output of `broadcast_to_template`
            (after dtype canonicalisation).
        expansions: Per regime, mapping of coarse law key to its granular
            qname prefixes (`Regime.granular_param_expansions`).
        target_grid_params: Per regime, the names of its targets' supplied grid
            parameters (`Regime.target_grid_params`). A name without a value in
            `flat_params` is left out: fixed and call-time params hold different
            parts.

    Returns:
        New immutable mapping with coarse transition-law entries replaced
        by their granular spellings and the targets' grid parameters added.

    """
    result: dict[RegimeName, FlatRegimeParams | FlatEdgeParams] = {}
    for regime_name, leaves in flat_params.items():
        if regime_name == EDGES:
            result[EDGES] = leaves
            continue
        regime_expansions = expansions.get(regime_name, {})
        materialized: dict[QualifiedName, ParamsLeaf] = {}
        for param_qname, value in cast("FlatRegimeParams", leaves).items():
            path = tree_path_from_qname(param_qname)
            prefixes = regime_expansions.get(path[0])
            if len(path) == ParamsQnameDepth.REGIME__FUNC__PARAM - 1 and prefixes:
                for prefix in prefixes:
                    materialized[qname_from_tree_path((prefix, path[1]))] = value
            else:
                materialized[param_qname] = value
        result[regime_name] = frozendict(materialized)
    for regime_name, names in target_grid_params.items():
        supplied = {
            name: value
            for name in names
            if (value := _target_leaf(flat_params=flat_params, name=name)) is not None
        }
        if supplied:
            own = cast("FlatRegimeParams", result.get(regime_name, frozendict({})))
            result[regime_name] = frozendict({**own, **supplied})
    return frozendict(result)


def _target_leaf(*, flat_params: FlatParams, name: QualifiedName) -> ParamsLeaf | None:
    """Resolve a key built by target_grid_param_name in the owner's partition."""
    _, target, state, field = tree_path_from_qname(name)
    leaves = cast("FlatRegimeParams", flat_params.get(target, frozendict({})))
    return leaves.get(qname_from_tree_path((state, field)))


def cast_params_to_canonical_dtypes[W: CanonicalArrayWriter | None](
    *,
    flat_params: FlatParams,
    array_writer: W,
    roles: frozendict[QualifiedName, NumericRole] = frozendict({}),
) -> tuple[FlatParams, W]:
    """Cast every numeric leaf of `flat_params` to its canonical pylcm dtype.

    Runs as a separate pass so the orchestrator can interpose
    `convert_series_in_params` between broadcast and cast — by the time
    this pass walks the tree, no `pd.Series` leaf should remain.

    Args:
        flat_params: Output of `broadcast_to_template`, optionally
            after `convert_series_in_params`.
        array_writer: Owner admitting each validated canonical leaf before its
            device upload, or `None` for plain JAX constructors; traversal and
            top-level identity memo are the same either way.
        roles: Mapping of each slot's full qualified name — `regime__func__param`,
            or `edges__source__...__param` — to its numeric role. A slot it does not
            name keeps the kind of its value.

    Returns:
        New immutable mapping with every leaf cast to its canonical dtype, and
        the owner holding every leaf it placed.

    """
    # One cast per distinct input object and conversion: a value broadcast into
    # several slots of one role (e.g. a coarse value resolved into per-target
    # template slots) stays one shared leaf, so downstream consumers can
    # deduplicate by identity and large array leaves are not copied per slot. The
    # same object read as a float and as an integer gets one leaf per reading.
    # The memo and the partial results are local to this loop.
    memo: dict[tuple[int, bool], ParamsLeaf] = {}
    cast_params: dict[RegimeName, FlatRegimeParams | FlatEdgeParams] = {}
    for regime, leaves in flat_params.items():
        groups = (
            (
                (source, source_leaves, f"{EDGES}{QNAME_DELIMITER}{source}")
                for source, source_leaves in cast("FlatEdgeParams", leaves).items()
            )
            if regime == EDGES
            else ((regime, cast("FlatRegimeParams", leaves), regime),)
        )
        cast_groups: dict[RegimeName, FlatRegimeParams] = {}
        for group, group_leaves, prefix in groups:
            cast_leaves: dict[QualifiedName, ParamsLeaf] = {}
            for param_qname, value in group_leaves.items():
                name = f"{prefix}{QNAME_DELIMITER}{param_qname}"
                to_float = roles.get(name, NumericRole.AS_GIVEN).converts_to_float
                # The role enters the key only for a value holding integers, the one
                # case in which it changes the cast, so a float shared by float and
                # as-given slots stays one leaf.
                key = (id(value), to_float and _holds_integers(value))
                if key not in memo:
                    memo[key], array_writer = _cast_leaves_to_canonical_dtype(
                        value=value,
                        name=name,
                        array_writer=array_writer,
                        to_float=to_float,
                    )
                cast_leaves[param_qname] = memo[key]
            cast_groups[group] = frozendict(cast_leaves)
        cast_params[regime] = (
            frozendict(cast_groups) if regime == EDGES else cast_groups[regime]
        )
    return frozendict(cast_params), array_writer


def _holds_integers(value: LeafEntry) -> bool:
    """Whether a params leaf holds a non-Boolean integer, scalar or array."""
    if isinstance(value, UserMappingLeaf):
        return any(_holds_integers(inner) for inner in value.data.values())
    if isinstance(value, UserSequenceLeaf):
        return any(_holds_integers(inner) for inner in value.data)
    if isinstance(value, (Array, np.ndarray)):
        return value.dtype.kind in ("i", "u")
    return isinstance(value, int) and not isinstance(value, bool)


def _cast_integer[W: CanonicalArrayWriter | None](
    *,
    value: int | Array | np.ndarray,
    name: str,
    array_writer: W,
) -> tuple[IntND, W]:
    """Cast an integer param to `int32`; an overflow says how to make it a float.

    A slot keeps its value's integer kind unless the argument reading it is
    annotated as a float, so an out-of-range integer meant as a float is refused
    here, and the message names the annotation that would convert it.
    """
    try:
        return safe_to_int_dtype_with_writer(
            value=value, name=name, array_writer=array_writer
        )
    except ValueError as error:
        msg = (
            f"{error} If `{name}` is meant to be a float, annotate the argument "
            "that reads it `float` or `FloatND`."
        )
        raise ValueError(msg) from error


def _cast_leaves_to_canonical_dtype[W: CanonicalArrayWriter | None](  # noqa: C901, PLR0911, PLR0912
    *,
    value: LeafEntry,
    name: str,
    array_writer: W,
    to_float: bool = False,
) -> tuple[ParamsLeaf, W]:
    """Cast a single params leaf to its canonical pylcm dtype.

    Strict whitelist — every code path either casts or raises.

    Casts:

    - `UserMappingLeaf` / `UserSequenceLeaf` (covers both wide user and
      canonical narrow variants): recurse on contents, always emit the
      canonical `MappingLeaf` / `SequenceLeaf`.
    - Python `bool`: `jnp.bool_(value)` (must come before `int` —
      `True` is a Python `int` subclass).
    - Python `int`: `safe_to_int_dtype(value)` → `jnp.int32`, or
      `safe_to_float_dtype(float(value))` when `to_float`.
    - Python `float`: `safe_to_float_dtype(value)` → canonical float.
    - JAX or numpy array, dispatch on `dtype.kind`:
      - `"b"` (bool) → `jnp.asarray(..., dtype=jnp.bool_)`.
      - `"i"` / `"u"` (signed/unsigned int) → `safe_to_int_dtype`, or
        `safe_to_float_dtype` when `to_float`.
      - `"f"` (float) → `safe_to_float_dtype`.

    Raises `InvalidParamsError` for:

    - `pd.Series`: defensive — the orchestrator must run
      `convert_series_in_params` before this pass.
    - Array dtypes other than bool/int/float (e.g. complex, object,
      string).
    - Anything else (`str`, `None`, `dict`, lists, custom objects).

    """
    # `UserMappingLeaf` covers both user (wide) and canonical (`MappingLeaf`)
    # variants — recursing always emits a canonical `MappingLeaf`.
    if isinstance(value, UserMappingLeaf):
        cast_entries: dict[str, ParamsLeaf] = {}
        for k, v in value.data.items():
            cast_entries[k], array_writer = _cast_leaves_to_canonical_dtype(
                value=v,
                name=f"{name}.{k}",
                array_writer=array_writer,
                to_float=to_float,
            )
        return MappingLeaf(frozendict(cast_entries)), array_writer
    if isinstance(value, UserSequenceLeaf):
        cast_items: list[ParamsLeaf] = []
        for i, v in enumerate(value.data):  # noqa: MOR004 - UserSequenceLeaf.data is a sequence
            cast_item, array_writer = _cast_leaves_to_canonical_dtype(
                value=v,
                name=f"{name}[{i}]",
                array_writer=array_writer,
                to_float=to_float,
            )
            cast_items.append(cast_item)
        return SequenceLeaf(tuple(cast_items)), array_writer
    if isinstance(value, pd.Series):
        msg = (
            f"{name!r}: pd.Series leaf reached the dtype cast — "
            f"`convert_series_in_params` must run between "
            f"`broadcast_to_template` and `cast_params_to_canonical_dtypes`."
        )
        raise InvalidParamsError(msg)
    # `bool` before `int` — `True` is a Python `int` subclass.
    if isinstance(value, bool):
        if array_writer is not None:
            return array_writer.with_written(
                value=np.asarray(value), dtype=np.dtype(np.bool_), name=name
            )
        return jnp.bool_(value), array_writer
    if isinstance(value, float) or (isinstance(value, int) and to_float):
        return safe_to_float_dtype_with_writer(
            value=float(value), name=name, array_writer=array_writer
        )
    if isinstance(value, int):
        return _cast_integer(value=value, name=name, array_writer=array_writer)
    if isinstance(value, (Array, np.ndarray)):
        kind = value.dtype.kind
        if kind == "b":
            if array_writer is not None:
                return array_writer.with_written(
                    value=value, dtype=np.dtype(np.bool_), name=name
                )
            return jnp.asarray(value, dtype=jnp.bool_), array_writer
        if kind in ("i", "u") and not to_float:
            return _cast_integer(value=value, name=name, array_writer=array_writer)
        if kind in ("i", "u", "f"):
            return safe_to_float_dtype_with_writer(
                value=value, name=name, array_writer=array_writer
            )
        msg = (
            f"{name!r}: array dtype {value.dtype} not supported "
            f"(expected bool / int / float)."
        )
        raise InvalidParamsError(msg)
    msg = (
        f"{name!r}: unsupported leaf type {type(value).__name__} "
        f"(expected bool / int / float / numpy or JAX array / "
        f"UserMappingLeaf / UserSequenceLeaf)."
    )
    raise InvalidParamsError(msg)


def fail_if_params_are_traced(params: FlatParams) -> None:
    """Refuse parameters without a value, as inside `jax.grad` or `jax.jit`."""
    for path, leaf in jax.tree_util.tree_leaves_with_path(params):
        if isinstance(leaf, jax.core.Tracer):
            name = jax.tree_util.keystr(path, simple=True, separator=".")
            msg = (
                f"The parameter {name!r} has no value yet, because the model is solved "
                "or simulated inside a JAX transformation such as `jax.grad`, "
                "`jax.jit` or `jax.vmap`. This is not supported. Call `solve` and "
                "`simulate` outside the transformation, with numbers or arrays."
            )
            raise InvalidParamsError(msg)


def find_param_candidates(
    *,
    qname: QualifiedName,
    params_flat: frozendict[QualifiedName, UserParamsLeaf],
) -> tuple[QualifiedName, ...]:
    """Find candidate matches for a template qname, most to least specific.

    This is the project's one resolution rule. Every consumer that asks where a
    user wrote a value calls it — the params template and the process-law binder
    alike — so a spelling one accepts cannot be a spelling another refuses.

    Resolution levels of a regime function's slot:

    1. Exact match: `regime__function__param`, or for per-target transition
       params `regime__target__function__param`
    2. Coarse function level (per-target qnames only):
       `regime__function__param` — one value broadcasts over the targets
    3. Regime level: `regime__param`
    4. Model level: `param`

    Resolution levels of an edge slot, `edges__source__<declaration path>__param`:

    1. Exact match
    2. Source level: `edges__source__param` — one value for every callable the
       source's edges declare
    3. Model level: `param`

    A regime-level value never fills an edge slot, and the coarse function level
    does not apply to one: its second segment is a source regime, not a target.

    Args:
        qname: Qualified name of the template slot to fill.
        params_flat: Flattened user params, keyed by qualified name.

    Returns:
        The matching keys of `params_flat`, most specific first. More
        than one entry means the user wrote the value at several levels, which
        the caller reports as ambiguous.

    """
    tree_path = tree_path_from_qname(qname)
    param_name = tree_path[-1]
    candidates: list[str] = []

    if qname in params_flat:
        candidates.append(qname)

    if tree_path[0] == EDGES:
        source_level_qname = qname_from_tree_path((EDGES, tree_path[1], param_name))
        if source_level_qname != qname and source_level_qname in params_flat:
            candidates.append(source_level_qname)
        if param_name in params_flat:
            candidates.append(param_name)
        return tuple(candidates)

    if len(tree_path) == ParamsQnameDepth.REGIME__TARGETREGIME__FUNC__PARAM:
        coarse_qname = qname_from_tree_path((tree_path[0], *tree_path[2:]))
        if coarse_qname in params_flat:
            candidates.append(coarse_qname)

    if len(tree_path) >= ParamsQnameDepth.REGIME__FUNC__PARAM:
        regime_level_qname = qname_from_tree_path((tree_path[0], param_name))
        if regime_level_qname in params_flat:
            candidates.append(regime_level_qname)

    if param_name in params_flat:
        candidates.append(param_name)

    return tuple(candidates)


@runtime_checkable
class ParameterTemplateSource(Protocol):
    """Metadata read by template validation; no compiled phase is required."""

    @property
    def active_periods(self) -> tuple[int, ...]: ...

    @property
    def regime_params_template(self) -> RegimeParamsTemplate: ...

    @property
    def edge_params_template(self) -> EdgeParamsTemplate: ...


def create_params_template(  # noqa: C901, PLR0912 - validate ordinary and composition action namespaces
    *,
    regimes: frozendict[RegimeName, ParameterTemplateSource],
    query_periods_by_phase: frozendict[
        str, frozendict[RegimeName, tuple[int, ...]]
    ] = frozendict({}),
) -> ParamsTemplate:
    """Create params_template from internal regimes and validate name uniqueness.

    This function validates that regime names, function names, and argument names
    are disjoint sets to enable unambiguous parameter propagation, and that none
    of them is `edges`, the root of the edge namespace. The template holds one
    branch per regime and, when any source's edges declare a parameter, an
    `edges` branch keyed by source regime.

    Args:
        regimes: Immutable mapping of regime names to Regime
            instances.
        query_periods_by_phase: Actual solve and simulation query demand, distinct
            from stored Full value periods and unused canonical kernels.

    Returns:
        The parameter template.

    Raises:
        InvalidNameError: If entries are malformed, then if names are not
            disjoint, contain the separator, or name the edge namespace. One error
            names every malformed entry, in message order.

    """
    template: dict[
        RegimeName,
        dict[FunctionName | RegimeName, frozendict[str, RegimeParamsTemplateNode]],
    ] = {}
    regime_names: set[RegimeName] = set(regimes)
    function_names: set[FunctionName] = set()
    arg_names = _edge_arg_names(regimes)
    for name, regime in regimes.items():
        # Query-only canonical contexts read parameters without publishing Full.
        template[name] = (
            dict(regime.regime_params_template)
            if regime.active_periods
            or any(periods.get(name) for periods in query_periods_by_phase.values())
            else {}
        )

    # Every malformed entry is collected and named by one error, in name order;
    # the names are collected into sets, so the order does not reach them.
    errors: list[str] = []
    for name in in_message_order(frozenset(template)):
        regime_template = template[name]
        for key in in_message_order(frozenset(regime_template)):
            val = regime_template[key]
            if not isinstance(val, (dict, Mapping)):
                errors.append(
                    f"Parameter {key!r} in regime {name!r} must be nested under "
                    f"a function name, e.g., {{'function_name': {{'{key}': type}}}}"
                )
                continue
            if key == "composition_action":
                for path in sorted(_leaf_paths(val)):
                    if path_errors := path_segment_name_errors(
                        kind="Composition action parameter", names=path
                    ):
                        errors += path_errors
                        continue
                    arg_names |= frozenset((path[-1],))
            elif key in regime_names:
                # A target branch: per-target transition params nested under
                # the target regime's name.
                for func_key in in_message_order(frozenset(val)):
                    func_val = val[func_key]
                    if not isinstance(func_val, frozendict):
                        errors.append(
                            f"{key!r} in regime {name!r} is a regime name, so "
                            f"its entries must be per-target transition "
                            f"functions with nested params; {func_key!r} maps "
                            f"to a bare leaf."
                        )
                        continue
                    function_names.add(func_key)
                    nested_roles = {
                        role
                        for role, role_val in func_val.items()
                        if isinstance(role_val, Mapping)
                    }
                    if nested_roles:
                        role_branches = {
                            role: role_val
                            for role, role_val in func_val.items()
                            if isinstance(role_val, frozendict)
                        }
                        if set(role_branches) != {"support", "probabilities"} or (
                            len(role_branches) != len(func_val)
                        ):
                            errors.append(
                                f"Joint transition kernel {func_key!r} in regime "
                                f"{name!r} must contain exactly 'support' and "
                                "'probabilities' role mappings."
                            )
                            continue
                        for role in ("support", "probabilities"):
                            errors += _arg_name_errors(
                                func_name=f"{func_key}.{role}",
                                params=role_branches[role],
                                regime_name=name,
                            )
                            arg_names |= frozenset(role_branches[role])
                    else:
                        errors += _arg_name_errors(
                            func_name=func_key, params=func_val, regime_name=name
                        )
                        arg_names |= frozenset(func_val)
            else:
                function_names.add(key)
                errors += _arg_name_errors(func_name=key, params=val, regime_name=name)
                arg_names |= frozenset(val)

    if errors:
        raise InvalidNameError(format_messages(tuple(errors)))
    _fail_if_template_names_invalid(
        regime_names=frozenset(regime_names),
        function_names=frozenset(function_names),
        arg_names=arg_names,
    )

    return cast(
        "ParamsTemplate",
        ensure_containers_are_immutable(template | _edges_branch(regimes)),
    )


def _edge_arg_names(
    regimes: frozendict[RegimeName, ParameterTemplateSource],
) -> frozenset[ParameterName]:
    """Return the argument names every source's edge slots read."""
    return frozenset(
        path[-1]
        for regime in regimes.values()
        for path in _leaf_paths(regime.edge_params_template)
    )


def _edges_branch(
    regimes: frozendict[RegimeName, ParameterTemplateSource],
) -> frozendict[str, frozendict[RegimeName, EdgeParamsTemplate]]:
    """Return the template's `edges` branch, or nothing when no source has a slot."""
    sources = {
        name: regime.edge_params_template
        for name, regime in regimes.items()
        if regime.edge_params_template
    }
    return frozendict({EDGES: frozendict(sources)} if sources else {})


def _leaf_paths(
    branch: frozendict[str, RegimeParamsTemplateNode],
) -> frozenset[tuple[str, ...]]:
    """Return the key paths of all leaves below a nested template branch."""
    return frozenset(
        (name, *path)
        for name, value in branch.items()
        for path in (_leaf_paths(value) if isinstance(value, frozendict) else ((),))
    )


def _arg_name_errors(
    *,
    func_name: FunctionName,
    params: frozendict[str, RegimeParamsTemplateNode],
    regime_name: RegimeName,
) -> tuple[str, ...]:
    """Name each malformed argument of a function entry, in name order.

    Argument names must be valid parameter-path segments and map to bare leaves
    — a nested mapping at this depth means the user nested params one level too
    deep.
    """
    return (
        *path_segment_name_errors(
            kind=f"{func_name!r} argument", names=in_message_order(params)
        ),
        *(
            f"Parameter {arg_name!r} in regime {regime_name!r} is nested too deeply."
            for arg_name in in_message_order(params)
            if isinstance(params[arg_name], Mapping)
        ),
    )


def _fail_if_template_names_invalid(
    *,
    regime_names: frozenset[RegimeName],
    function_names: frozenset[FunctionName],
    arg_names: frozenset[ReferenceName],
) -> None:
    """Validate the form and disjointness of template name sets.

    Regime and function names must be valid parameter-path segments, and
    regime names must be disjoint from both function and argument names so
    parameter propagation stays unambiguous. Function names CAN overlap with
    argument names across regimes — a function output in one regime may be a
    parameter in another (e.g. `labor_income` is a function in `working` but
    a param in `retired`).
    """
    for kind, names in (
        ("Regime", regime_names),
        ("Function", function_names),
        ("Argument", arg_names),
    ):
        if EDGES in names:
            raise InvalidNameError(
                f"{kind} name {EDGES!r} is reserved: `params[{EDGES!r}]` holds the "
                "parameters of the callables `Model(edges=...)` declares. Rename it."
            )

    if errors := [
        *path_segment_name_errors(kind="Regime", names=tuple(sorted(regime_names))),
        *path_segment_name_errors(kind="Function", names=tuple(sorted(function_names))),
    ]:
        raise InvalidNameError(errors[0])

    regime_func_overlap = regime_names & function_names
    if regime_func_overlap:
        raise InvalidNameError(
            f"Regime names and function names must be disjoint. "
            f"Overlap: {sorted(regime_func_overlap)}"
        )

    regime_arg_overlap = regime_names & arg_names
    if regime_arg_overlap:
        raise InvalidNameError(
            f"Regime names and argument names must be disjoint. "
            f"Overlap: {sorted(regime_arg_overlap)}"
        )


def get_flat_param_names(
    regime_params_template: frozendict[str, RegimeParamsTemplateNode],
) -> frozenset[QualifiedName]:
    """Get all flat parameter names from a regime params template.

    Converts nested template entries like `{"utility": {"risk_aversion": type}}`
    to flat names like `utility__risk_aversion`; per-target branches like
    `{"retired": {"next_wealth": {"exit_tax": type}}}` yield
    `retired__next_wealth__exit_tax`.

    """
    return frozenset(
        name
        for key, value in regime_params_template.items()
        for name in _collect_flat_param_names(prefix=(key,), node=value)
    )


def _collect_flat_param_names(
    *, prefix: tuple[str, ...], node: RegimeParamsTemplateNode
) -> frozenset[QualifiedName]:
    """Return the qualified name of every leaf under `node`."""
    if not isinstance(node, Mapping):
        return frozenset({qname_from_tree_path(prefix)})
    return frozenset(
        qname
        for name, child in node.items()
        for qname in _collect_flat_param_names(prefix=(*prefix, name), node=child)
    )
