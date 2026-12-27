"""What every region provides, and the frames that relate regions.

A region is a set of points of space, all of it volume: a block, a ball, the
part of a plate a hole leaves. It need not be bounded; a half-space, or all
that a camera can see, is a region too. A region is described in coordinates
of its own, ``x``, ``y`` and ``z``: symbols that belong to the region, as its
dimensions do, and that range over all points rather than taking a value.
What the region is, is the condition on its coordinates of being inside it,
and it carries a second condition, of being in its interior, so that its
boundary can be told from the rest.

A region has no placement of its own. Where one region sits relative to
another is a relation between their coordinates, held by whatever relates
them (an assembly, a combination of regions): a frame, the 4 by 4 homogeneous
transform taking the region's coordinates to the coordinates it is placed in,
made exactly by :func:`build_frame`.
"""

from collections.abc import Sequence
from typing import Protocol

import sympy as sp
from sympy.logic.boolalg import Boolean

from symbolic_design.exact import Value, as_expression

#: The frame that neither turns nor moves.
IDENTITY: sp.ImmutableMatrix = sp.ImmutableMatrix(sp.eye(4))
#: No rotation at all.
NO_ROTATION: sp.ImmutableMatrix = sp.ImmutableMatrix(sp.eye(3))


class Region(Protocol):
    """A region of space, described in coordinates of its own."""

    @property
    def name(self) -> str:
        """A label for reading, not an identity: two regions named alike are two regions."""
        ...

    @property
    def x(self) -> sp.Dummy:
        """The region's own first coordinate."""
        ...

    @property
    def y(self) -> sp.Dummy:
        """The region's own second coordinate."""
        ...

    @property
    def z(self) -> sp.Dummy:
        """The region's own third coordinate."""
        ...

    @property
    def closed_inside(self) -> Boolean:
        """The condition, on the region's coordinates and dimensions, of being in the region, boundary included.

        It is built of non-strict polynomial inequalities with ``And`` and
        ``Or``. Substituting values for the coordinates asks about one point;
        substituting expressions in another region's coordinates places this
        region among that one's.

        It may hold on a few points of no volume beyond the region, but never
        fails inside it; a primitive's is exact, and so is a union's of exact
        regions (:mod:`~symbolic_design.regions.combination`).
        """
        ...

    @property
    def open_inside(self) -> Boolean:
        """The condition of being in the region's interior: in the region, and not on its boundary.

        It is built of strict polynomial inequalities with ``And`` and
        ``Or``. Questions about regions that touch are asked of their
        interiors: two regions interfere when their interiors meet, and only
        touch when they meet and their interiors do not.

        It may leave out a few points of no volume from the interior, but
        never holds outside it; a primitive's is exact, and so are an
        intersection's and a difference's of exact regions.
        """
        ...


def build_frame(
    *,
    translation: Sequence[Value] = (0, 0, 0),
    rotation: sp.MatrixBase | Sequence[Sequence[Value]] = NO_ROTATION,
) -> sp.ImmutableMatrix:
    """The frame that turns by ``rotation``, then moves by ``translation``.

    A point ``p`` of the region is the point ``rotation * p + translation`` of
    its parent. Entries may be numbers or expressions; floats are read as the
    decimals they print as. ``rotation`` is a 3 by 3 matrix, or its rows.

    Raises
    ------
    ValueError
        When ``translation`` does not have three entries, ``rotation`` is
        not 3 by 3, or ``rotation`` cannot be shown to be a rotation: its
        columns orthonormal and its determinant 1. A rotation of rounded
        floats, such as ``cos(0.3)`` written out, is not exactly a rotation.
    """
    if len(translation) != 3:
        raise ValueError(f"a translation has 3 entries, not {len(translation)}")
    turn = sp.ImmutableMatrix(rotation)
    if turn.shape != (3, 3):
        raise ValueError(f"a rotation is 3 by 3, not {turn.shape[0]} by {turn.shape[1]}")
    turn = turn.applyfunc(as_expression)
    move = [as_expression(entry) for entry in translation]
    if not _is_rotation(turn):
        raise ValueError(f"{turn.tolist()} cannot be shown to be a rotation")
    rows = [[*turn.row(row), move[row]] for row in range(3)]
    return sp.ImmutableMatrix([*rows, [0, 0, 0, 1]])


def _is_rotation(turn: sp.ImmutableMatrix) -> bool:
    """Whether ``turn``'s columns simplify to orthonormal and its determinant to 1."""
    determinant = turn.det()
    assert isinstance(determinant, sp.Expr), "the determinant of a matrix of expressions is an expression"
    return sp.simplify(turn.T * turn - NO_ROTATION) == sp.zeros(3, 3) and sp.simplify(determinant - 1) == 0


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
    rotation's transpose. ``frame`` is one :func:`as_frame` accepts.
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
