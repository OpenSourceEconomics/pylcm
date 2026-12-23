"""Solution metadata, artifact-contract comparison, and the labelled solution result."""

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Self,
    TypeGuard,
)

import numpy as np
import pandas as pd
import xarray as xr
from beartype import beartype

from lcm._solver_api.authority import (
    ArtifactAuthority,
)
from lcm._solver_api.beartype_conf import SOLVER_API_CONF
from lcm._solver_api.contract import (
    ArtifactRef,
    OmissionReason,
    SolutionMetadata,
)
from lcm._solver_api.shared_cache import SharedCache
from lcm._solver_api.stores import (
    ArtifactStore,
    ArtifactStoreBoundary,
    ValueStore,
    _require_exact_artifact_ref,
    _traverse_public_mapping_items,
)
from lcm.typing import FloatND, RegimeName
lazy from lcm.persistence import save_solution

if TYPE_CHECKING:
    from _lcm.solution.artifacts import OwnedSolutionView
    from lcm.model import _ResolvedSolution

    type _EngineView = OwnedSolutionView
    type _ConsumedViews = SharedCache[tuple[str, str], _ResolvedSolution]
    type _SolutionValuesInput = (
        frozendict[int, frozendict[RegimeName, FloatND]] | ValueStore
    )
    type _SolutionOmissionsInput = frozendict[ArtifactRef, OmissionReason]
else:
    # Beartype evaluates dataclass fields even with init=False. Importing the
    # engine or model here would re-enter the partially initialized solver API.
    type _EngineView = object  # noqa: PAN001 - runtime fallback, explained in the comment above
    type _ConsumedViews = object  # noqa: PAN001 - runtime fallback, explained in the comment above
    # Inspect the exact container before a type checker can read a lazy value or
    # hash an unvalidated omission key.
    type _SolutionValuesInput = object  # noqa: PAN001 - runtime fallback, explained in the comment above
    type _SolutionOmissionsInput = object  # noqa: PAN001 - runtime fallback, explained in the comment above


def _is_value_table(
    values: _SolutionValuesInput,
) -> TypeGuard[frozendict[int, frozendict[RegimeName, FloatND]]]:
    """Return whether `values` is exactly the nested table form of the input.

    `ValueStore` is a `Mapping`, so the checker cannot rule it out of an exact
    `frozendict` check by itself.
    """
    return type(values) is frozendict


# Name of the attribute under which a result published without node axes carries
# the node-axis result it replays. Not a field: a copy does not carry it.
_NODE_AXIS_SOLUTION = "_lcm_node_axis_solution"


@beartype(conf=SOLVER_API_CONF)
@dataclass(frozen=True, kw_only=True)
class SolutionResult:
    """Labelled value functions, retained artifacts, and omission records."""

    values: _SolutionValuesInput
    """Value function of every solved cell, keyed by step then regime.

    A step is one stage of one period: `step = period * n_stages + position of
    the regime's stage`. `Model.period_of_step` and `Model.stage_of_step` give
    the period and stage of a step, and `Model.step_of` the step of a period and
    regime. Without `stages` the step is the period.
    """
    metadata: SolutionMetadata
    """Identity, retention, and schema facts of the solve."""
    retained_continuations: ArtifactStoreBoundary = field(default_factory=ArtifactStore)
    """Continuation payloads kept for persistence, addressed by cell and key."""
    replay_artifacts: ArtifactStoreBoundary = field(default_factory=ArtifactStore)
    """Payloads simulation replays decisions from, addressed by cell and key."""
    auxiliary_artifacts: ArtifactStoreBoundary = field(default_factory=ArtifactStore)
    """Additional solver-published payloads, addressed by cell and key."""
    omissions: _SolutionOmissionsInput = frozendict({})
    """Why each accounted-for artifact that is absent was left out."""
    diagnostics: ArtifactStoreBoundary = field(default_factory=ArtifactStore)
    """Solver diagnostics kept according to the solve's log level."""
    _artifact_authority: frozendict[ArtifactRef, ArtifactAuthority] = field(
        default=frozendict({}),
        init=False,
        repr=False,
        compare=False,
    )
    _engine_view: _EngineView | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )
    """The producing model's by-reference view of this result, when the engine
    built it in this process; `None` for every other provenance and for any
    copy made through `dataclasses.replace`."""
    _consumed_views: _ConsumedViews = field(
        default_factory=SharedCache,
        init=False,
        repr=False,
        compare=False,
    )
    """Validated engine views keyed by the consuming model and parameters, so a
    result from elsewhere is validated and materialized once per consumer. Each
    entry can be rebuilt by validating again; a pickle or a
    `dataclasses.replace` starts with none."""

    def __post_init__(self) -> None:
        for field_name, store in (
            ("retained_continuations", self.retained_continuations),
            ("replay_artifacts", self.replay_artifacts),
            ("auxiliary_artifacts", self.auxiliary_artifacts),
            ("diagnostics", self.diagnostics),
        ):
            if type(store) is not ArtifactStore:
                raise TypeError(
                    f"SolutionResult.{field_name} must be an exact ArtifactStore."
                )
        values = self.values
        if _is_value_table(values):
            object.__setattr__(self, "values", ValueStore(values))
        elif type(values) is not ValueStore:
            raise TypeError("SolutionResult.values must be a ValueStore or frozendict.")
        omissions: dict[ArtifactRef, OmissionReason] = {}
        for raw_ref, reason in _traverse_public_mapping_items(
            mapping=self.omissions, label="SolutionResult omissions"
        ):
            ref = _require_exact_artifact_ref(raw_ref)
            if type(reason) is not OmissionReason:
                raise TypeError(
                    "SolutionResult omission reasons must be exact OmissionReason "
                    "values."
                )
            if ref in omissions:
                raise ValueError(
                    f"SolutionResult omission address {ref!r} appears twice."
                )
            omissions[ref] = reason
        object.__setattr__(self, "omissions", frozendict(omissions))

    @classmethod
    def _built_by_engine(
        cls,
        *,
        values: _SolutionValuesInput,
        metadata: SolutionMetadata,
        artifact_authority: frozendict[ArtifactRef, ArtifactAuthority],
        retained_continuations: ArtifactStoreBoundary | None = None,
        replay_artifacts: ArtifactStoreBoundary | None = None,
        auxiliary_artifacts: ArtifactStoreBoundary | None = None,
        omissions: _SolutionOmissionsInput = frozendict({}),
        diagnostics: ArtifactStoreBoundary | None = None,
        engine_view: _EngineView | None = None,
        node_axis_solution: Self | None = None,
    ) -> Self:
        """Build a result as the engine publishes it, complete when it is returned.

        The public constructor takes the published fields only. The engine also
        sets the artifacts' authority, its own by-reference view of the result
        and, for a result published without node axes, the node-axis result it
        replays. None of them is a constructor argument, so a copy made through
        `dataclasses.replace` carries none of them.

        Args:
            values: As the public constructor takes them.
            metadata: As the public constructor takes it.
            artifact_authority: The authority of every published artifact.
            retained_continuations: As the public constructor, empty by default.
            replay_artifacts: As the public constructor, empty by default.
            auxiliary_artifacts: As the public constructor, empty by default.
            omissions: As the public constructor takes them.
            diagnostics: As the public constructor, empty by default.
            engine_view: The producing model's by-reference view, or `None`.
            node_axis_solution: The node-axis result a published result
                replays, or `None`.

        """
        result = cls.__new__(cls)
        cls.__init__(
            result,
            values=values,
            metadata=metadata,
            retained_continuations=(
                ArtifactStore()
                if retained_continuations is None
                else retained_continuations
            ),
            replay_artifacts=(
                ArtifactStore() if replay_artifacts is None else replay_artifacts
            ),
            auxiliary_artifacts=(
                ArtifactStore() if auxiliary_artifacts is None else auxiliary_artifacts
            ),
            omissions=omissions,
            diagnostics=ArtifactStore() if diagnostics is None else diagnostics,
        )
        object.__setattr__(result, "_artifact_authority", artifact_authority)
        object.__setattr__(result, "_engine_view", engine_view)
        if node_axis_solution is not None:
            object.__setattr__(result, _NODE_AXIS_SOLUTION, node_axis_solution)
        return result

    def value(
        self,
        *,
        step: int,
        regime: RegimeName,
    ) -> FloatND:
        """Return one value-function array by its step and regime.

        `Model.step_of(period=..., regime_name=...)` gives the step of a period.
        """
        return self.values[step][regime]

    def save(self, *, path: Path) -> Path:
        """Persist this complete result atomically to a versioned archive."""
        return save_solution(solution=self, path=path)

    def value_array(
        self,
        *,
        step: int,
        regime: RegimeName,
        use_categorical_codes: bool = False,
    ) -> xr.DataArray:
        """Return one value-function array with its state coordinates, named `V`.

        Dimensions follow the stored value schema's axis order, including a
        trailing `member` dimension for collective values; a regime without
        states yields a zero-dimensional array. Coordinates are the resolved
        process and period-specific grid nodes used by this solve. By default, a
        category-class state carries its labels as an (ordered) categorical index
        in declaration order, matching simulation labels, and a state declared
        with `values` carries those numbers, so `.sel(experience=4)` picks a node
        by its value. With `use_categorical_codes=True` every discrete state
        carries its integer codes. Axis names must be unique and must not be `V`.

        Coordinates, like every other boundary (initial conditions, params,
        `to_dataframe`, `lookup_policy`), use a value grid's values by default.
        `Model.simulate(shock_paths=...)` is the exception: it takes category
        codes even for a value grid, because a code names its node exactly and
        so replays a path exactly and losslessly. A code maps to its value as
        `grid.values[code]`, and values map to codes with `grid.encode`:

        ```python
        grid = DiscreteGrid(values=jnp.array([0, 4, 10]))
        grid.values[2]  # 10
        ```

        The array wraps the stored value as is, so a device-resident value stays
        on its device until it is converted. Select coordinates with `.sel`
        before converting to a table to keep the conversion small.
        """
        value = self.value(step=step, regime=regime)
        schema = self.metadata.value_schemas[step, regime]
        if "V" in schema.axis_names or len(set(schema.axis_names)) != len(
            schema.axis_names
        ):
            raise ValueError("Value axes must be unique and must not be named 'V'.")
        if len(schema.named_axes) != value.ndim:
            raise ValueError("This value schema does not retain grid coordinates.")
        if value.shape != schema.shape:
            raise ValueError("Value shape differs from its stored schema.")
        coordinates: dict[str, pd.Index] = {}
        for axis in schema.named_axes:
            nodes = pd.Index(np.asarray(axis.coordinates))
            domain = schema.categorical_domains.get(axis.name)
            if not use_categorical_codes and domain is not None:
                positions = pd.Index(domain.codes).get_indexer(nodes)
                values = _domain_values(domain.labels)
                nodes = (
                    pd.CategoricalIndex(
                        pd.Categorical.from_codes(
                            positions,
                            categories=pd.Index(domain.labels),
                            ordered=domain.ordered,
                        )
                    )
                    if values is None
                    else pd.Index(np.asarray(values)[positions])
                )
            coordinates[axis.name] = nodes
        return xr.DataArray(value, dims=schema.axis_names, coords=coordinates, name="V")

    def value_frame(
        self,
        *,
        step: int,
        regime: RegimeName,
        use_categorical_codes: bool = False,
    ) -> pd.DataFrame:
        """Return grid values in long form, with state columns followed by `V`.

        The frame is `value_array(...)` in long form: one column per dimension,
        in the same order and with the same coordinates and categorical labels,
        followed by `V`.

        This explicit call materializes one row per grid point and member,
        so large grids produce large frames; select a slice of `value_array`
        first to convert only part of it. For values between nodes, use
        `Model.lookup_policy`, which uses simulation's interpolation.
        """
        array = self.value_array(
            step=step,
            regime=regime,
            use_categorical_codes=use_categorical_codes,
        )
        if not array.dims:
            return pd.DataFrame({"V": np.asarray(array).reshape(-1)})
        return array.to_dataframe().reset_index()


def _domain_values(labels: tuple[str, ...]) -> tuple[int | float, ...] | None:
    """Return the values of a value grid's categories, or `None` for labels.

    A value grid's categories are the `repr` of its numbers. A category class's
    are field names, which are identifiers and so never read as a number.
    """
    values = []
    for label in labels:
        try:
            value = ast.literal_eval(label)
        except ValueError, SyntaxError:
            return None
        if type(value) not in (int, float):
            return None
        values.append(value)
    return tuple(values)
