"""Frames: how one region's coordinates sit in another's, kept as they were stated.

A frame is the rigid motion taking a region's coordinates to the coordinates
it is placed in: a turn, then a move. It is stated as a :class:`Frame`, a
translation and a rotation in whichever form says it best
(:mod:`~symbolic_design.rotations`), and keeps both as stated, so it is
written as JSON as stated: ``{"translation": [...], "rotation": {...}}``,
either left out when it is nothing.

The matrix of a frame is the 4 by 4 homogeneous transform. Frames composed
along an assembly are matrices only (:meth:`~symbolic_design.assembly.Assembly.frame`);
:func:`as_frame` checks that a matrix is one, and :func:`into_frame` carries a
point back into one.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import sympy as sp

from symbolic_design.exact import Value, as_expression
from symbolic_design.rotations import NO_ROTATION, Rotation, is_rotation, rotation_from_dict
from symbolic_design.serialization.expressions import Json, read, written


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

    def to_dict(self) -> dict[str, Json]:
        """The translation, unless it is zero, and the rotation, unless it is none: ``{}`` for the identity."""
        written_frame: dict[str, Json] = {}
        translation = [as_expression(entry) for entry in self.translation]
        if any(entry != 0 for entry in translation):
            written_frame["translation"] = [written(entry) for entry in translation]
        if self.rotation != NO_ROTATION:
            written_frame["rotation"] = self.rotation.to_dict()
        return written_frame

    @classmethod
    def from_dict(cls, entry: Json) -> Self:
        """The frame ``entry`` writes, no translation or no rotation where it has none.

        Raises
        ------
        ValueError
            When ``entry`` is not a frame as :meth:`to_dict` writes one.
        """
        match entry:
            case {**fields} if set(fields) <= {"translation", "rotation"}:
                rotation = rotation_from_dict(fields["rotation"]) if "rotation" in fields else NO_ROTATION
                match fields.get("translation", ["0", "0", "0"]):
                    case [x, y, z]:
                        return cls((read(x), read(y), read(z)), rotation)
                    case translation:
                        raise ValueError(f"{translation!r} is not a translation of three entries")
            case _:
                raise ValueError(f"{entry!r} is not a frame: an object of a translation and a rotation")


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
    if not is_rotation(turn):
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
