"""Frames: a rotation in any form and a translation, kept as stated, checked where they could fail, undone exactly."""

import random

import pytest
import sympy as sp

from symbolic_design.directions import Axis, Direction, Normalized, Spherical, UnitVector
from symbolic_design.frames import (
    IDENTITY,
    NO_ROTATION,
    Composed,
    Frame,
    Onto,
    Rotation,
    Rows,
    Turn,
    as_frame,
    into_frame,
)

THETA = sp.Symbol("theta", real=True)
X, Y, Z = sp.symbols("x y z", real=True)

#: One rotation in each form, with symbols and square roots among them.
_EVERY_FORM: list[Rotation] = [
    NO_ROTATION,
    Rows([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]]),
    Rows(sp.rot_axis2(THETA)),
    Turn(Axis.Z, sp.pi / 2),
    Turn(Normalized(1, 2, 3), THETA),
    Turn(Spherical(sp.pi / 6, sp.pi / 3), sp.Rational(1, 2)),
    Onto(Axis.X),
    Onto(-Axis.Z),
    Onto(Normalized(1, 2, 2)),
    Onto(Normalized(1, -3, 5)),
    Composed(Turn(Axis.X, sp.pi / 3), Onto(UnitVector(0, 0.6, 0.8))),
]

#: Directions onto which z is taken, among them every axis and one needing a square root.
_ONTO: list[Direction] = [*Axis, Normalized(1, 2, 2), Normalized(-2, 1, -7), UnitVector(0.6, 0, -0.8)]


def _rotation(rng: random.Random) -> sp.Matrix:
    """A random exact rotation: turns about z, then x, then z, each a rational multiple of pi."""
    first, tilt, last = (sp.pi * sp.Rational(rng.randint(0, 23), 12) for _ in range(3))
    return sp.rot_axis3(first) * sp.rot_axis1(tilt) * sp.rot_axis3(last)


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


def test_the_default_frame_is_the_identity() -> None:
    """No rotation and no translation is the identity."""
    assert Frame() == IDENTITY
    assert IDENTITY.matrix == sp.eye(4)


def test_a_frame_turns_then_moves() -> None:
    """A point p of the region is rotation * p + translation; seeded random exact rotations and moves."""
    rng = random.Random(20261224)
    for _ in range(10):
        rotation = _rotation(rng)
        translation = [sp.Rational(rng.randint(-9, 9), rng.randint(1, 4)) for _ in range(3)]
        point = sp.Matrix([rng.randint(-5, 5) for _ in range(3)])
        frame = Frame(translation=translation, rotation=Rows(rotation))
        assert frame.matrix * sp.Matrix([*point, 1]) == sp.Matrix([*(rotation * point + sp.Matrix(translation)), 1])


def test_a_frame_keeps_what_it_was_given() -> None:
    """The rotation is the very form given, and the translation its entries made exact."""
    onto = Onto(Normalized(1, 2, 2))
    frame = Frame(translation=(0.5, THETA, 1), rotation=onto)
    assert frame.rotation is onto
    assert frame.translation == (sp.Rational(1, 2), THETA, 1)


def test_floats_are_read_as_the_decimals_they_print_as() -> None:
    """0.6 and 0.8 are 3/5 and 4/5, which make an exact rotation; 0.5 is a half."""
    frame = Frame(translation=(0, 0, 0.5), rotation=Rows([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]]))
    assert frame.matrix[:3, :] == sp.Matrix(
        [
            [sp.Rational(3, 5), -sp.Rational(4, 5), 0, 0],
            [sp.Rational(4, 5), sp.Rational(3, 5), 0, 0],
            [0, 0, 1, sp.Rational(1, 2)],
        ]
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
        Rows(rows)


def test_shapes_are_checked() -> None:
    """A translation has three entries and a rotation is 3 by 3."""
    with pytest.raises(ValueError, match="a translation has 3 entries, not 2"):
        Frame(translation=(0, 0))
    with pytest.raises(ValueError, match="a rotation is 3 by 3, not 2 by 2"):
        Rows(sp.eye(2))


def test_a_turn_about_an_axis_is_the_turn_written_out() -> None:
    """A quarter turn about z takes x to y; a turn by theta about x is the rotation of the yz plane by theta."""
    assert Turn(Axis.Z, sp.pi / 2).matrix == sp.Matrix([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    c, s = sp.cos(THETA), sp.sin(THETA)
    assert Turn(Axis.X, THETA).matrix == sp.Matrix([[1, 0, 0], [0, c, -s], [0, s, c]])
    assert Turn(-Axis.X, THETA).matrix == Turn(Axis.X, -THETA).matrix


@pytest.mark.parametrize("direction", _ONTO)
def test_onto_takes_z_onto_the_direction(direction: Direction) -> None:
    """The turned z axis is the direction, exactly."""
    turned = Onto(direction).matrix * sp.Matrix([0, 0, 1])
    assert sp.simplify(turned - sp.Matrix(direction.unit)) == sp.zeros(3, 1)


def test_onto_is_the_least_turn() -> None:
    """It turns about the line square to z and the direction, which it leaves where it is."""
    direction = Normalized(1, 2, 2)
    line = sp.Matrix([0, 0, 1]).cross(sp.Matrix(direction.unit))
    assert sp.simplify(Onto(direction).matrix * line - line) == sp.zeros(3, 1)
    assert Onto(Axis.Z).matrix == sp.eye(3)
    assert Onto(-Axis.Z).matrix == sp.diag(1, -1, -1)


def test_composed_turns_by_the_first_then_the_second() -> None:
    """A quarter about z then a quarter about x takes x to y, then y to z."""
    quarter_z, quarter_x = Turn(Axis.Z, sp.pi / 2), Turn(Axis.X, sp.pi / 2)
    composed = Composed(quarter_z, quarter_x)
    assert composed.matrix * sp.Matrix([1, 0, 0]) == sp.Matrix([0, 0, 1])
    assert composed.matrix == quarter_x.matrix * quarter_z.matrix


def test_into_frame_undoes_the_frame() -> None:
    """A point carried out of a frame, then back into it, is where it started: seeded random exact frames."""
    rng = random.Random(20261225)
    for _ in range(10):
        frame = Frame(translation=[rng.randint(-5, 5) for _ in range(3)], rotation=Rows(_rotation(rng))).matrix
        point = [rng.randint(-5, 5) for _ in range(3)]
        carried = frame * sp.Matrix([*point, 1])
        x, y, z = (carried[row] for row in range(3))
        assert isinstance(x, sp.Expr)
        assert isinstance(y, sp.Expr)
        assert isinstance(z, sp.Expr)
        back = into_frame(frame, x, y, z)
        assert all(sp.simplify(coordinate - start) == 0 for coordinate, start in zip(back, point, strict=True))


def test_into_frame_is_in_the_point_s_symbols() -> None:
    """Into a frame turned a quarter about z and moved by (1, 0, 0): x' = y, y' = 1 - x."""
    frame = Frame(translation=(1, 0, 0), rotation=Turn(Axis.Z, sp.pi / 2)).matrix
    assert into_frame(frame, X, Y, Z) == (Y, 1 - X, Z)


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        (sp.eye(3), "a frame is 4 by 4, not 3 by 3"),
        (sp.diag(1, 1, 1, 2), r"bottom row is \(0, 0, 0, 1\)"),
        (sp.diag(1, 1, -1, 1), "cannot be shown to be a rotation"),
    ],
    ids=["shape", "bottom row", "reflection"],
)
def test_as_frame_refuses_what_is_not_a_rigid_frame(matrix: sp.Matrix, message: str) -> None:
    """A frame is 4 by 4, homogeneous, and rigid."""
    with pytest.raises(ValueError, match=message):
        as_frame(matrix)


def test_as_frame_reads_floats_exactly() -> None:
    """A frame given with floats is kept as the decimals they print as."""
    matrix = sp.Matrix([[0.6, -0.8, 0, 0.1], [0.8, 0.6, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    frame = as_frame(matrix)
    assert frame[0, 3] == sp.Rational(1, 10)
    assert frame[0, 0] == sp.Rational(3, 5)
