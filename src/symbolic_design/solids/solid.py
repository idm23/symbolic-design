"""What every solid provides, and building frames.

A solid is described in coordinates of its own, and its frame is the 4 by 4
homogeneous transform those coordinates are measured in. A primitive's frame
is the identity, at its centre. Where solids sit relative to each other is
not their business: that belongs to a scene, whose edges carry the
transforms between solids' frames. :func:`build_frame` makes such a
transform from a rotation and a translation, exactly.
"""

from collections.abc import Sequence
from typing import Protocol

import sympy as sp

from symbolic_design.exact import Value, as_expression

#: The frame that neither turns nor moves.
IDENTITY: sp.ImmutableMatrix = sp.ImmutableMatrix(sp.eye(4))
#: No rotation at all.
NO_ROTATION: sp.ImmutableMatrix = sp.ImmutableMatrix(sp.eye(3))


class Solid(Protocol):
    """A solid, described in its own coordinate frame."""

    @property
    def frame(self) -> sp.ImmutableMatrix:
        """The 4 by 4 homogeneous transform the solid's own coordinates are measured in."""
        ...


def build_frame(
    *,
    translation: Sequence[Value] = (0, 0, 0),
    rotation: sp.MatrixBase | Sequence[Sequence[Value]] = NO_ROTATION,
) -> sp.ImmutableMatrix:
    """The frame that turns by ``rotation``, then moves by ``translation``.

    A point ``p`` of the solid is the point ``rotation * p + translation`` of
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
