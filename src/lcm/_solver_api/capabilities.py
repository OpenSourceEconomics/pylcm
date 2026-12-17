"""Describe a solver configuration without building its numerical programs."""

from dataclasses import dataclass

from beartype import beartype

from lcm._solver_api.beartype_conf import SOLVER_API_CONF


@beartype(conf=SOLVER_API_CONF)
@dataclass(frozen=True, kw_only=True)
class SolverExecutionCapabilities:
    """Describe potential execution roles and structural solver requirements.

    A model's concrete programs determine which axes it actually accepts. This
    metadata describes the solver configuration's potential roles; it does not
    authorize an axis absent from those programs or waive model validation.
    """

    required_declaration: str
    """User-facing regime declaration required by this solver."""
    problem_shape: str
    """Economic problem structure the algorithm handles."""
    prerequisites: str
    """Structural requirements and supported constraints."""
    main_tradeoff: str
    """Principal accuracy, representation or computational tradeoff."""
    reduced_axes: tuple[str, ...] = ()
    """Potential compiled reduction axes, in presentation order."""
    tiled_axes: tuple[str, ...] = ()
    """Potential output tiling axes, in presentation order."""
    host_axes: tuple[str, ...] = ()
    """Axes traversed by a host driver rather than a compiled reduction."""
    host_driven_programs: tuple[str, ...] = ()
    """Graph keys repeated by the host; their cores may still be planned."""
    donation_candidates: tuple[str, ...] = ()
    """Graph keys with a declared eligible input donation candidate."""
    supports_ev1_taste_shocks: bool = False
    """Whether supported model configurations may use EV1 taste shocks."""
    supports_nonlinear_certainty_equivalent: bool = False
    """Whether supported routes implement a nonlinear certainty equivalent."""
    supports_several_members: bool = False
    """Whether the solver solves a regime with more than one member."""

    def __post_init__(self) -> None:
        for name in (
            "required_declaration",
            "problem_shape",
            "prerequisites",
            "main_tradeoff",
        ):
            value = getattr(self, name)
            if type(value) is not str or not value.strip():
                raise ValueError(
                    f"SolverExecutionCapabilities.{name} must be a nonempty string."
                )
        for name in (
            "reduced_axes",
            "tiled_axes",
            "host_axes",
            "host_driven_programs",
            "donation_candidates",
        ):
            values = getattr(self, name)
            if not isinstance(values, tuple):
                raise TypeError(f"SolverExecutionCapabilities.{name} needs a tuple.")
            # A tuple subclass, such as a `NamedTuple`, is stored as a plain tuple.
            values = tuple(values)
            object.__setattr__(self, name, values)
            if any(type(value) is not str or not value for value in values):
                raise ValueError(
                    f"SolverExecutionCapabilities.{name} needs nonempty names."
                )
            if len(set(values)) != len(values):
                raise ValueError(
                    f"SolverExecutionCapabilities.{name} has duplicate names."
                )
        axes = self.reduced_axes + self.tiled_axes + self.host_axes
        if len(set(axes)) != len(axes):
            raise ValueError("An execution axis must have exactly one capability role.")
        for name in (
            "supports_ev1_taste_shocks",
            "supports_nonlinear_certainty_equivalent",
            "supports_several_members",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"SolverExecutionCapabilities.{name} must be a bool.")

    @property
    def axis_names(self) -> frozenset[str]:
        """Return the union of potential compiled and host axis names."""
        return frozenset(self.reduced_axes + self.tiled_axes + self.host_axes)
