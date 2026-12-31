"""Joints: how a region placed in an assembly moves on its parent, by variables of the joint's own.

A region is placed on its parent by a frame, which says where it sits at
rest. A joint is the motion that follows, and anything that gives one is a
joint (:class:`Joint`): a frame in the joint's own variables, which is no
motion at all when they are all zero. Nothing gives the variables values
until a pose does, by substitution
(:func:`~symbolic_design.substitution.substitute`), so the frames of an
assembly with joints are frames in its joints' variables. A region placed
with no joint is welded to its parent.

Two joints come with the package: a turn about an axis (:class:`Revolute`)
and a slide along one (:class:`Prismatic`), each by one variable it makes, a
real symbol of its own (:mod:`~symbolic_design.ids`), as a primitive makes its dimensions. The axis is any
:class:`~symbolic_design.directions.Direction`, in the coordinates the placing
frame sets up, the region's own coordinates at rest, and it runs through their
origin: a joint turns its region about the region's own origin, where the
frame puts the joint, as a URDF link's frame is its joint's. A region meant to
swing round a point away from its centre is placed, welded, on one whose
origin is there.

A joint is written as JSON by its kind, name, id and axis, which make its
variable again: ``{"kind": "revolute", "name": "S", "id": ..., "axis": ...}``.
:func:`joint_from_dict` reads either joint.
"""

from dataclasses import dataclass, field
from typing import Protocol, Self

import sympy as sp

from symbolic_design.directions import Axis, Direction, direction_from_dict
from symbolic_design.frames import Frame
from symbolic_design.ids import check_id, new_id, owned
from symbolic_design.rotations import TurnRotation
from symbolic_design.serialization.expressions import Json
from symbolic_design.serialization.serializable import JsonSerializable, from_kind


class Joint(JsonSerializable, Protocol):
    """Anything that moves a region on its parent: a rigid frame in variables of its own."""

    @property
    def name(self) -> str:
        """A label for reading, not an identity: two joints named alike are two joints."""
        ...

    @property
    def variables(self) -> tuple[sp.Symbol, ...]:
        """The joint's own variables, which a pose gives values to."""
        ...

    @property
    def motion(self) -> sp.ImmutableMatrix:
        """The 4 by 4 rigid frame taking the moved region's coordinates to the coordinates it rests in.

        It is a frame in the joint's variables, and the identity when they are all zero, so that a region placed by
        a frame sits there at rest.
        """
        ...


@dataclass(frozen=True, eq=False)
class Revolute:
    """A turn by ``angle`` about ``axis``, counterclockwise looking down the axis toward the origin."""

    name: str
    axis: Direction = Axis.Z
    id: str = field(default_factory=new_id)
    angle: sp.Symbol = field(init=False)

    def __post_init__(self) -> None:
        """Make the joint's angle.

        Raises
        ------
        ValueError
            When the joint has no name, or its id is not an id.
        """
        _named(self.name)
        check_id(self.id)
        object.__setattr__(self, "angle", owned(self.name, self.id, "angle", positive=False))

    @property
    def variables(self) -> tuple[sp.Symbol, ...]:
        """The angle."""
        return (self.angle,)

    @property
    def motion(self) -> sp.ImmutableMatrix:
        """The frame that turns by the angle about the axis (:class:`~symbolic_design.rotations.TurnRotation`)."""
        return Frame(rotation=TurnRotation(self.axis, self.angle)).matrix

    def to_dict(self) -> dict[str, Json]:
        """The joint's kind, name, id and axis."""
        return _written("revolute", self.name, self.id, self.axis)

    @classmethod
    def from_dict(cls, entry: Json) -> Self:
        """The revolute joint ``entry`` writes, with the angle it had.

        Raises
        ------
        ValueError
            When ``entry`` is not a revolute joint as :meth:`to_dict` writes one.
        """
        name, axis, made_id = _read("revolute", entry)
        return cls(name, axis, made_id)


@dataclass(frozen=True, eq=False)
class Prismatic:
    """A slide by ``displacement`` along ``axis``."""

    name: str
    axis: Direction = Axis.Z
    id: str = field(default_factory=new_id)
    displacement: sp.Symbol = field(init=False)

    def __post_init__(self) -> None:
        """Make the joint's displacement.

        Raises
        ------
        ValueError
            When the joint has no name, or its id is not an id.
        """
        _named(self.name)
        check_id(self.id)
        object.__setattr__(self, "displacement", owned(self.name, self.id, "displacement", positive=False))

    @property
    def variables(self) -> tuple[sp.Symbol, ...]:
        """The displacement."""
        return (self.displacement,)

    @property
    def motion(self) -> sp.ImmutableMatrix:
        """The frame that moves by the displacement along the axis, turning nothing."""
        return Frame(translation=[self.displacement * component for component in self.axis.unit]).matrix

    def to_dict(self) -> dict[str, Json]:
        """The joint's kind, name, id and axis."""
        return _written("prismatic", self.name, self.id, self.axis)

    @classmethod
    def from_dict(cls, entry: Json) -> Self:
        """The prismatic joint ``entry`` writes, with the displacement it had.

        Raises
        ------
        ValueError
            When ``entry`` is not a prismatic joint as :meth:`to_dict` writes one.
        """
        name, axis, made_id = _read("prismatic", entry)
        return cls(name, axis, made_id)


#: The joints the package provides, by the kinds they are written as.
JOINTS: dict[str, type[Joint]] = {"revolute": Revolute, "prismatic": Prismatic}


def joint_from_dict(entry: Json) -> Joint:
    """The joint ``entry`` writes, of whichever kind of :data:`JOINTS` it names, with the variable it had.

    Raises
    ------
    ValueError
        When ``entry`` is not a joint of one of those kinds.
    """
    return from_kind(entry, JOINTS, "a joint")


def _named(name: str) -> None:
    """Check that a joint has a name to label its variable with.

    Raises
    ------
    ValueError
        When it has none.
    """
    if not name:
        raise ValueError("a joint needs a name to label its variable")


def _written(kind: str, name: str, made_id: str, axis: Direction) -> dict[str, Json]:
    """A joint of ``kind`` as JSON."""
    return {"kind": kind, "name": name, "id": made_id, "axis": axis.to_dict()}


def _read(kind: str, entry: Json) -> tuple[str, Direction, str]:
    """The name, axis and id of the joint of ``kind`` ``entry`` writes.

    Raises
    ------
    ValueError
        When ``entry`` is not a joint of ``kind`` as :func:`_written` writes one.
    """
    match entry:
        case {"kind": str(written_kind), "name": str(name), "id": str(made_id), "axis": axis} if (
            written_kind == kind and len(entry) == 4
        ):
            return name, direction_from_dict(axis), made_id
        case _:
            raise ValueError(f"{entry!r} is not a joint of kind {kind!r}: its kind, name, id and axis")
