"""Joints: how a region placed in an assembly moves on its parent, by a variable of the joint's own.

A region is placed on its parent by a frame, which says where it sits at
rest. A joint is the motion that follows: a turn about an axis (revolute) or a
slide along one (prismatic), by an amount that is a symbol the joint makes,
a real ``Dummy``, as a primitive makes its dimensions. Nothing gives it a
value until a pose does, by substitution
(:func:`~symbolic_design.substitution.substitute`), so the frames of an
assembly with joints are frames in its joints' variables. A region placed
with no joint is welded to its parent.

The axis is a unit vector in the coordinates the placing frame sets up, the
region's own coordinates at rest, and it runs through their origin: a joint
turns its region about the region's own origin, where the frame puts the
joint, as a URDF link's frame is its joint's. A region meant to swing round a
point away from its centre is placed, welded, on one whose origin is there.
The axis must be exactly a unit vector: ``(0, 0, 1)``, ``(0, -1, 0)``,
``(3/5, 4/5, 0)``. A float axis is read as the decimals
it prints as, so ``(0.6, 0.8, 0)`` is a unit vector and ``(0.7071, 0.7071,
0)`` is not.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TypeAlias

import sympy as sp

from symbolic_design.exact import Value, as_expression


@dataclass(frozen=True, eq=False)
class Revolute:
    """A turn by ``angle`` about ``axis``, counterclockwise looking down the axis toward the origin."""

    name: str
    axis: Sequence[Value] = (0, 0, 1)
    angle: sp.Dummy = field(init=False)

    def __post_init__(self) -> None:
        """Make the joint's angle, and its axis exact.

        Raises
        ------
        ValueError
            When the joint has no name, or its axis is not exactly a unit vector.
        """
        _named(self)
        object.__setattr__(self, "axis", _unit(self.axis, self.name))
        object.__setattr__(self, "angle", sp.Dummy(f"{self.name}.angle", real=True))

    @property
    def motion(self) -> sp.ImmutableMatrix:
        """The frame that turns by the angle about the axis, by Rodrigues' formula ``I + sin K + (1 - cos) K**2``.

        ``K`` is the cross product with the axis, as a matrix, so ``K**2 = k k^T - I`` for the unit axis ``k``.
        """
        x, y, z = (as_expression(entry) for entry in self.axis)
        cross = sp.Matrix([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        turn = sp.eye(3) + sp.sin(self.angle) * cross + (1 - sp.cos(self.angle)) * cross**2
        return _frame(turn.applyfunc(sp.expand), (0, 0, 0))


@dataclass(frozen=True, eq=False)
class Prismatic:
    """A slide by ``displacement`` along ``axis``."""

    name: str
    axis: Sequence[Value] = (0, 0, 1)
    displacement: sp.Dummy = field(init=False)

    def __post_init__(self) -> None:
        """Make the joint's displacement, and its axis exact.

        Raises
        ------
        ValueError
            When the joint has no name, or its axis is not exactly a unit vector.
        """
        _named(self)
        object.__setattr__(self, "axis", _unit(self.axis, self.name))
        object.__setattr__(self, "displacement", sp.Dummy(f"{self.name}.displacement", real=True))

    @property
    def motion(self) -> sp.ImmutableMatrix:
        """The frame that moves by the displacement along the axis, turning nothing."""
        return _frame(sp.eye(3), [self.displacement * as_expression(entry) for entry in self.axis])


#: Either kind of joint.
Joint: TypeAlias = Revolute | Prismatic


def _named(joint: Joint) -> None:
    """Check that ``joint`` has a name to label its variable with.

    Raises
    ------
    ValueError
        When it has none.
    """
    if not joint.name:
        raise ValueError("a joint needs a name to label its variable")


def _unit(axis: Sequence[Value], name: str) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """``axis`` exact, checked to be a unit vector.

    Raises
    ------
    ValueError
        When it does not have three entries, or the squares of its entries do not add up to exactly one.
    """
    if len(axis) != 3:
        raise ValueError(f"{name}'s axis has 3 entries, not {len(axis)}")
    x, y, z = (as_expression(entry) for entry in axis)
    if sp.simplify(x**2 + y**2 + z**2 - 1) != 0:
        raise ValueError(f"{name}'s axis {(x, y, z)} is not exactly a unit vector")
    return x, y, z


def _frame(turn: sp.MatrixBase, move: Sequence[sp.Expr | int]) -> sp.ImmutableMatrix:
    """The frame of rotation ``turn`` and translation ``move``, which are known to make a rigid frame."""
    rows = [[*turn.row(row), move[row]] for row in range(3)]
    return sp.ImmutableMatrix([*rows, [0, 0, 0, 1]])
