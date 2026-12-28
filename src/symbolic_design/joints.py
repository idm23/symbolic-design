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
real ``Dummy``, as a primitive makes its dimensions. The axis is any
:class:`~symbolic_design.directions.Direction`, in the coordinates the placing
frame sets up, the region's own coordinates at rest, and it runs through their
origin: a joint turns its region about the region's own origin, where the
frame puts the joint, as a URDF link's frame is its joint's. A region meant to
swing round a point away from its centre is placed, welded, on one whose
origin is there.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import sympy as sp

from symbolic_design.directions import Axis, Direction


class Joint(Protocol):
    """Anything that moves a region on its parent: a rigid frame in variables of its own."""

    @property
    def name(self) -> str:
        """A label for reading, not an identity: two joints named alike are two joints."""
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
    angle: sp.Dummy = field(init=False)

    def __post_init__(self) -> None:
        """Make the joint's angle.

        Raises
        ------
        ValueError
            When the joint has no name.
        """
        _named(self.name)
        object.__setattr__(self, "angle", sp.Dummy(f"{self.name}.angle", real=True))

    @property
    def motion(self) -> sp.ImmutableMatrix:
        """The frame that turns by the angle about the axis, by Rodrigues' formula ``I + sin K + (1 - cos) K**2``.

        ``K`` is the cross product with the unit axis ``k``, as a matrix, so ``K**2 = k k^T - I``.
        """
        x, y, z = self.axis.unit
        cross = sp.Matrix([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        turn = sp.eye(3) + sp.sin(self.angle) * cross + (1 - sp.cos(self.angle)) * cross**2
        return _frame(turn.applyfunc(sp.expand), (0, 0, 0))


@dataclass(frozen=True, eq=False)
class Prismatic:
    """A slide by ``displacement`` along ``axis``."""

    name: str
    axis: Direction = Axis.Z
    displacement: sp.Dummy = field(init=False)

    def __post_init__(self) -> None:
        """Make the joint's displacement.

        Raises
        ------
        ValueError
            When the joint has no name.
        """
        _named(self.name)
        object.__setattr__(self, "displacement", sp.Dummy(f"{self.name}.displacement", real=True))

    @property
    def motion(self) -> sp.ImmutableMatrix:
        """The frame that moves by the displacement along the axis, turning nothing."""
        return _frame(sp.eye(3), [self.displacement * component for component in self.axis.unit])


def _named(name: str) -> None:
    """Check that a joint has a name to label its variable with.

    Raises
    ------
    ValueError
        When it has none.
    """
    if not name:
        raise ValueError("a joint needs a name to label its variable")


def _frame(turn: sp.MatrixBase, move: Sequence[sp.Expr | int]) -> sp.ImmutableMatrix:
    """The frame of rotation ``turn`` and translation ``move``, which are known to make a rigid frame."""
    rows = [[*turn.row(row), move[row]] for row in range(3)]
    return sp.ImmutableMatrix([*rows, [0, 0, 0, 1]])
