"""Rotations: every form gives an exact rotation, the one it says, and rows that are not one are refused."""

import pytest
import sympy as sp

from symbolic_design.directions import Axis, Direction, Normalized, Spherical, UnitVector
from symbolic_design.rotations import NO_ROTATION, ComposedRotation, OntoRotation, Rotation, RowsRotation, TurnRotation

THETA = sp.Symbol("theta", real=True)

#: One rotation in each form, with symbols and square roots among them.
_EVERY_FORM: list[Rotation] = [
    NO_ROTATION,
    RowsRotation([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]]),
    RowsRotation(sp.rot_axis2(THETA)),
    TurnRotation(Axis.Z, sp.pi / 2),
    TurnRotation(Normalized(1, 2, 3), THETA),
    TurnRotation(Spherical(sp.pi / 6, sp.pi / 3), sp.Rational(1, 2)),
    OntoRotation(Axis.X),
    OntoRotation(-Axis.Z),
    OntoRotation(Normalized(1, 2, 2)),
    OntoRotation(Normalized(1, -3, 5)),
    ComposedRotation(TurnRotation(Axis.X, sp.pi / 3), OntoRotation(UnitVector(0, 0.6, 0.8))),
]

#: Directions onto which z is taken, among them every axis and one needing a square root.
_ONTO: list[Direction] = [*Axis, Normalized(1, 2, 2), Normalized(-2, 1, -7), UnitVector(0.6, 0, -0.8)]


def _is_rotation(matrix: sp.MatrixBase) -> bool:
    """Whether ``matrix``'s columns simplify to orthonormal and its determinant to one."""
    determinant = matrix.det()
    assert isinstance(determinant, sp.Expr)
    return sp.simplify(matrix.T * matrix - sp.eye(3)) == sp.zeros(3, 3) and sp.simplify(determinant - 1) == 0


@pytest.mark.parametrize("rotation", _EVERY_FORM)
def test_every_form_gives_a_rotation(rotation: Rotation) -> None:
    """Orthonormal columns and determinant one, with symbols or without."""
    assert rotation.matrix.shape == (3, 3)
    assert _is_rotation(rotation.matrix)


def test_rows_are_read_exactly() -> None:
    """0.6 and 0.8 are 3/5 and 4/5, which make an exact rotation."""
    rows = RowsRotation([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]])
    assert rows.matrix == sp.Matrix(
        [[sp.Rational(3, 5), -sp.Rational(4, 5), 0], [sp.Rational(4, 5), sp.Rational(3, 5), 0], [0, 0, 1]]
    )


@pytest.mark.parametrize(
    "rows",
    [
        sp.diag(1, 1, -1),
        sp.diag(2, 1, 1),
        sp.Matrix([[1, 1, 0], [0, 1, 0], [0, 0, 1]]),
        sp.Matrix([[0.955, -0.296, 0], [0.296, 0.955, 0], [0, 0, 1]]),
        sp.Matrix(3, 3, sp.symbols("a:9")),
    ],
    ids=["reflection", "scaling", "shear", "rounded", "unknown"],
)
def test_rows_not_shown_to_be_a_rotation_are_refused(rows: sp.Matrix) -> None:
    """Reflections, scalings, shears, rounded rotations and matrices of unknowns are not rotations."""
    with pytest.raises(ValueError, match="cannot be shown to be a rotation"):
        RowsRotation(rows)


def test_a_rotation_is_3_by_3() -> None:
    """Rows of another shape are refused."""
    with pytest.raises(ValueError, match="a rotation is 3 by 3, not 2 by 2"):
        RowsRotation(sp.eye(2))


def test_a_turn_about_an_axis_is_the_turn_written_out() -> None:
    """A quarter turn about z takes x to y; a turn by theta about x is the rotation of the yz plane by theta."""
    assert TurnRotation(Axis.Z, sp.pi / 2).matrix == sp.Matrix([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    c, s = sp.cos(THETA), sp.sin(THETA)
    assert TurnRotation(Axis.X, THETA).matrix == sp.Matrix([[1, 0, 0], [0, c, -s], [0, s, c]])
    assert TurnRotation(-Axis.X, THETA).matrix == TurnRotation(Axis.X, -THETA).matrix


@pytest.mark.parametrize("direction", _ONTO)
def test_onto_takes_z_onto_the_direction(direction: Direction) -> None:
    """The turned z axis is the direction, exactly."""
    turned = OntoRotation(direction).matrix * sp.Matrix([0, 0, 1])
    assert sp.simplify(turned - sp.Matrix(direction.unit)) == sp.zeros(3, 1)


def test_onto_is_the_least_turn() -> None:
    """It turns about the line square to z and the direction, which it leaves where it is."""
    direction = Normalized(1, 2, 2)
    line = sp.Matrix([0, 0, 1]).cross(sp.Matrix(direction.unit))
    assert sp.simplify(OntoRotation(direction).matrix * line - line) == sp.zeros(3, 1)
    assert OntoRotation(Axis.Z).matrix == sp.eye(3)
    assert OntoRotation(-Axis.Z).matrix == sp.diag(1, -1, -1)


def test_composed_turns_by_the_first_then_the_second() -> None:
    """A quarter about z then a quarter about x takes x to y, then y to z."""
    quarter_z, quarter_x = TurnRotation(Axis.Z, sp.pi / 2), TurnRotation(Axis.X, sp.pi / 2)
    composed = ComposedRotation(quarter_z, quarter_x)
    assert composed.matrix * sp.Matrix([1, 0, 0]) == sp.Matrix([0, 0, 1])
    assert composed.matrix == quarter_x.matrix * quarter_z.matrix
