"""Revolute and prismatic joints: variables of their own, exact unit axes, and the rigid motions they make."""

from collections.abc import Sequence

import pytest
import sympy as sp

from symbolic_design.exact import Value
from symbolic_design.joints import Prismatic, Revolute

#: Exact unit axes: the coordinate axes both ways, and Pythagorean quadruples, so that no square roots are needed.
_AXES: list[tuple[Value, Value, Value]] = [
    (1, 0, 0),
    (0, -1, 0),
    (0, 0, 1),
    (sp.Rational(1, 3), sp.Rational(2, 3), sp.Rational(2, 3)),
    (sp.Rational(-2, 7), sp.Rational(3, 7), sp.Rational(6, 7)),
]


def _column(entries: Sequence[Value]) -> sp.Matrix:
    """``entries`` as an exact column."""
    return sp.Matrix([sp.sympify(entry) for entry in entries])


def _turn(motion: sp.ImmutableMatrix) -> sp.Matrix:
    """The rotation block of ``motion``."""
    return sp.Matrix(motion[:3, :3])


def test_a_joint_makes_a_real_variable_of_its_own() -> None:
    """Each joint's variable is a real Dummy labelled with its name; two joints named alike have two variables."""
    first, second = Revolute("S"), Revolute("S")
    slide = Prismatic("rail")
    assert [str(first.angle), str(slide.displacement)] == ["_S.angle", "_rail.displacement"]
    assert first.angle.is_real
    assert slide.displacement.is_real
    assert first.angle != second.angle
    assert first != second


def test_a_turn_about_z_is_counterclockwise() -> None:
    """About z the motion is the familiar rotation by the angle, and moves nothing."""
    joint = Revolute("S")
    c, s = sp.cos(joint.angle), sp.sin(joint.angle)
    assert joint.motion == sp.ImmutableMatrix([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


@pytest.mark.parametrize("axis", _AXES)
def test_a_turn_is_a_rotation_that_keeps_its_axis(axis: tuple[Value, Value, Value]) -> None:
    """For any angle the motion is a rotation fixing the axis; a quarter turn takes a vector across it to their cross.

    A vector across the axis is turned toward the axis crossed with it: counterclockwise, looking down the axis.
    """
    joint = Revolute("joint", axis)
    turn = _turn(joint.motion)
    assert sp.simplify(turn.T * turn) == sp.eye(3)
    determinant = turn.det()
    assert isinstance(determinant, sp.Expr)
    assert sp.simplify(determinant) == 1
    assert (turn * _column(axis) - _column(axis)).applyfunc(sp.simplify) == sp.zeros(3, 1)
    assert joint.motion[:3, 3] == sp.zeros(3, 1)
    k = _column(axis)
    across = k.cross(sp.Matrix([1, 0, 0]) if k[0] == 0 else sp.Matrix([0, 0, 1]))
    quarter = turn.subs(joint.angle, sp.pi / 2)
    assert sp.simplify(quarter * across - k.cross(across)) == sp.zeros(3, 1)


@pytest.mark.parametrize("axis", _AXES)
def test_a_slide_moves_along_its_axis_and_turns_nothing(axis: tuple[Value, Value, Value]) -> None:
    """The motion's translation is the displacement times the axis."""
    joint = Prismatic("rail", axis)
    assert _turn(joint.motion) == sp.eye(3)
    assert sp.Matrix(joint.motion[:3, 3]) == joint.displacement * _column(axis)


def test_a_float_axis_is_read_as_the_decimals_it_prints_as() -> None:
    """(0.6, 0.8, 0) is exactly a unit vector, kept as rationals; (0.7071, 0.7071, 0) is not one."""
    assert Revolute("tilted", (0.6, 0.8, 0)).axis == (sp.Rational(3, 5), sp.Rational(4, 5), 0)
    with pytest.raises(ValueError, match="not exactly a unit vector"):
        Revolute("diagonal", (0.7071, 0.7071, 0))
    assert Revolute("diagonal", (sp.sqrt(2) / 2, sp.sqrt(2) / 2, 0)).axis[0] == sp.sqrt(2) / 2


@pytest.mark.parametrize(
    ("axis", "message"),
    [((1, 1, 0), "not exactly a unit vector"), ((0, 0, 0), "not exactly a unit vector"), ((0, 1), "3 entries, not 2")],
)
def test_an_axis_is_a_unit_vector(axis: Sequence[Value], message: str) -> None:
    """An axis is three entries whose squares add to exactly one."""
    with pytest.raises(ValueError, match=message):
        Prismatic("rail", axis)


def test_a_joint_needs_a_name() -> None:
    """Without a name its variable would have no label."""
    with pytest.raises(ValueError, match="needs a name"):
        Revolute("")
