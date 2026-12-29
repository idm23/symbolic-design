"""Rotations, each kept in the form it was stated in.

A rotation is anything with an exact 3 by 3 ``matrix`` (:class:`Rotation`),
and there is a form for each way one is usually stated:

* :class:`TurnRotation`, a turn by an angle about a
  :class:`~symbolic_design.directions.Direction`: ``TurnRotation(Axis.Z, pi / 2)``;
* :class:`OntoRotation`, the least turn taking the z axis onto a direction:
  ``OntoRotation(Normalized(1, 2, 2))``;
* :class:`RowsRotation`, a rotation matrix written out, checked to be one:
  ``RowsRotation([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]])``;
* :class:`ComposedRotation`, one rotation and then another.

Keeping the form, as well as giving the matrix, lets a rotation be written
down again as it was stated: a turn onto the direction of ``(1, 2, 2)`` is
written as that, not as the square roots its matrix holds. A frame
(:class:`~symbolic_design.frames.Frame`) turns by one of these, then moves.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import sympy as sp

from symbolic_design.directions import Direction
from symbolic_design.exact import Value, as_expression


class Rotation(Protocol):
    """A rotation, however it is stated."""

    @property
    def matrix(self) -> sp.ImmutableMatrix:
        """The rotation as an exact 3 by 3 matrix: orthonormal columns, determinant one."""
        ...


def is_rotation(turn: sp.ImmutableMatrix) -> bool:
    """Whether the 3 by 3 ``turn``'s columns simplify to orthonormal and its determinant to 1."""
    determinant = turn.det()
    assert isinstance(determinant, sp.Expr), "the determinant of a matrix of expressions is an expression"
    return sp.simplify(turn.T * turn - sp.eye(3)) == sp.zeros(3, 3) and sp.simplify(determinant - 1) == 0


@dataclass(frozen=True)
class TurnRotation:
    """The turn by ``angle``, in radians, about ``axis``: counterclockwise looking down the axis toward the origin."""

    axis: Direction
    angle: Value

    @property
    def matrix(self) -> sp.ImmutableMatrix:
        """The turn by Rodrigues' formula ``I + sin K + (1 - cos) K**2``, expanded.

        ``K`` is the cross product with the unit axis ``k``, as a matrix, so ``K**2 = k k^T - I``. It is a rotation
        for any angle, because the axis is exactly a unit vector, so there is nothing to check.
        """
        x, y, z = self.axis.unit
        angle = as_expression(self.angle)
        cross = sp.Matrix([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        turn = sp.eye(3) + sp.sin(angle) * cross + (1 - sp.cos(angle)) * cross**2
        return sp.ImmutableMatrix(turn.applyfunc(sp.expand))


@dataclass(frozen=True)
class OntoRotation:
    """The least turn taking the z axis onto ``direction``: about the line square to both, by the angle between them.

    Taking z onto -z, every line square to z is such a line; the turn is the half turn about x.
    """

    direction: Direction

    @property
    def matrix(self) -> sp.ImmutableMatrix:
        """Two reflections: z to -z through the xy plane, then -z onto the direction through their bisecting plane.

        Two reflections make the turn about the line their planes share, by twice the angle between the planes:
        here about the line square to z and the direction, by the angle between them. The bisecting plane is
        square to ``h``, the direction plus z, so the turn is rational in the direction's components; ``h`` is zero
        only when the direction is -z, which is the half turn about x.
        """
        d = sp.Matrix(self.direction.unit)
        h = d + sp.Matrix([0, 0, 1])
        if all(sp.simplify(component) == 0 for component in h):
            return sp.ImmutableMatrix(sp.diag(1, -1, -1))
        reflection = sp.eye(3) - 2 * h * h.T / h.dot(h)
        return sp.ImmutableMatrix((reflection * sp.diag(1, 1, -1)).applyfunc(sp.simplify))


@dataclass(frozen=True)
class RowsRotation:
    """A rotation written out by its rows, or as a matrix; floats are read as the decimals they print as."""

    rows: sp.MatrixBase | Sequence[Sequence[Value]]

    def __post_init__(self) -> None:
        """Make the rows exact, and check that they are a rotation.

        Raises
        ------
        ValueError
            When the rows are not 3 by 3, or cannot be shown to be a rotation:
            columns orthonormal and determinant 1. A rotation of rounded
            floats, such as ``cos(0.3)`` written out, is not exactly a rotation.
        """
        turn = sp.ImmutableMatrix(self.rows)
        if turn.shape != (3, 3):
            raise ValueError(f"a rotation is 3 by 3, not {turn.shape[0]} by {turn.shape[1]}")
        turn = turn.applyfunc(as_expression)
        if not is_rotation(turn):
            raise ValueError(f"{turn.tolist()} cannot be shown to be a rotation")
        object.__setattr__(self, "rows", turn)

    @property
    def matrix(self) -> sp.ImmutableMatrix:
        """The rows, exact."""
        return sp.ImmutableMatrix(self.rows)


@dataclass(frozen=True)
class ComposedRotation:
    """The rotation by ``first``, then by ``then``."""

    first: Rotation
    then: Rotation

    @property
    def matrix(self) -> sp.ImmutableMatrix:
        """``then``'s matrix times ``first``'s, which turns a point by ``first`` before ``then``."""
        return sp.ImmutableMatrix(self.then.matrix * self.first.matrix)


#: No rotation at all.
NO_ROTATION = RowsRotation(sp.eye(3))
