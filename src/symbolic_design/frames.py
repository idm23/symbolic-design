"""Frames: how one region's coordinates sit in another's, kept as they were stated.

A frame is the rigid motion taking a region's coordinates to the coordinates
it is placed in: a turn, then a move. It is stated as a :class:`Frame`, a
translation and a rotation, and the rotation in whichever form says it best;
each form gives the same thing, its exact 3 by 3 ``matrix``:

* :class:`Turn`, a turn by an angle about a
  :class:`~symbolic_design.directions.Direction`: ``Turn(Axis.Z, pi / 2)``;
* :class:`Onto`, the least turn taking the z axis onto a direction:
  ``Onto(Normalized(1, 2, 2))``;
* :class:`Rows`, a rotation matrix written out, checked to be one:
  ``Rows([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]])``;
* :class:`Composed`, one rotation and then another.

A frame keeps the form it was stated in, as well as giving its matrix, so it
can be written down again as it was stated: a turn onto the direction of
``(1, 2, 2)`` is written as that, not as the square roots its matrix holds.

The matrix of a frame is the 4 by 4 homogeneous transform. Frames composed
along an assembly are matrices only (:meth:`~symbolic_design.assembly.Assembly.frame`);
:func:`as_frame` checks that a matrix is one, and :func:`into_frame` carries a
point back into one.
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


def _is_rotation(turn: sp.ImmutableMatrix) -> bool:
    """Whether ``turn``'s columns simplify to orthonormal and its determinant to 1."""
    determinant = turn.det()
    assert isinstance(determinant, sp.Expr), "the determinant of a matrix of expressions is an expression"
    return sp.simplify(turn.T * turn - sp.eye(3)) == sp.zeros(3, 3) and sp.simplify(determinant - 1) == 0


@dataclass(frozen=True)
class Turn:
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
class Onto:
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
class Rows:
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
        if not _is_rotation(turn):
            raise ValueError(f"{turn.tolist()} cannot be shown to be a rotation")
        object.__setattr__(self, "rows", turn)

    @property
    def matrix(self) -> sp.ImmutableMatrix:
        """The rows, exact."""
        return sp.ImmutableMatrix(self.rows)


@dataclass(frozen=True)
class Composed:
    """The rotation by ``first``, then by ``then``."""

    first: Rotation
    then: Rotation

    @property
    def matrix(self) -> sp.ImmutableMatrix:
        """``then``'s matrix times ``first``'s, which turns a point by ``first`` before ``then``."""
        return sp.ImmutableMatrix(self.then.matrix * self.first.matrix)


#: No rotation at all.
NO_ROTATION = Rows(sp.eye(3))


@dataclass(frozen=True)
class Frame:
    """The frame that turns by ``rotation``, then moves by ``translation``.

    A point ``p`` of the region is the point ``rotation * p + translation`` of
    its parent. Entries may be numbers or expressions; floats are read as the
    decimals they print as.
    """

    translation: Sequence[Value] = (0, 0, 0)
    rotation: Rotation = NO_ROTATION

    def __post_init__(self) -> None:
        """Make the translation exact.

        Raises
        ------
        ValueError
            When the translation does not have three entries.
        """
        if len(self.translation) != 3:
            raise ValueError(f"a translation has 3 entries, not {len(self.translation)}")
        object.__setattr__(self, "translation", tuple(as_expression(entry) for entry in self.translation))

    @property
    def matrix(self) -> sp.ImmutableMatrix:
        """The frame as a 4 by 4 homogeneous transform."""
        turn = self.rotation.matrix
        rows = [[*turn.row(row), as_expression(self.translation[row])] for row in range(3)]
        return sp.ImmutableMatrix([*rows, [0, 0, 0, 1]])


#: The frame that neither turns nor moves.
IDENTITY = Frame()


def as_frame(matrix: sp.MatrixBase) -> sp.ImmutableMatrix:
    """``matrix`` as an exact frame, checked to be a rigid motion.

    Raises
    ------
    ValueError
        When ``matrix`` is not 4 by 4, its bottom row is not ``(0, 0, 0, 1)``,
        or its top left 3 by 3 block cannot be shown to be a rotation.
    """
    if matrix.shape != (4, 4):
        raise ValueError(f"a frame is 4 by 4, not {matrix.shape[0]} by {matrix.shape[1]}")
    exact = sp.ImmutableMatrix(matrix).applyfunc(as_expression)
    if list(exact.row(3)) != [0, 0, 0, 1]:
        raise ValueError(f"a frame's bottom row is (0, 0, 0, 1), not {tuple(exact.row(3))}")
    turn = sp.ImmutableMatrix(exact[:3, :3])
    if not _is_rotation(turn):
        raise ValueError(f"{turn.tolist()} cannot be shown to be a rotation")
    return exact


def into_frame(frame: sp.ImmutableMatrix, x: sp.Expr, y: sp.Expr, z: sp.Expr) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """The point ``(x, y, z)``, given where ``frame`` is placed, in ``frame``'s own coordinates.

    For a frame of rotation ``R`` and translation ``t`` this is
    ``R^T ((x, y, z) - t)``: exact, because a rigid frame's inverse is its
    rotation's transpose. ``frame`` is a matrix :func:`as_frame` accepts.
    """
    turn = sp.ImmutableMatrix(frame[:3, :3])
    local = turn.T * (sp.Matrix([x, y, z]) - sp.Matrix(frame[:3, 3]))
    first, second, third = (_entry(local, row) for row in range(3))
    return first, second, third


def _entry(column: sp.MatrixBase, row: int) -> sp.Expr:
    """Entry ``row`` of a column of expressions, simplified by expansion."""
    entry = column[row]
    assert isinstance(entry, sp.Expr), "an entry of a matrix of expressions is an expression"
    return sp.expand(entry)
