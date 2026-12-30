"""Joints: variables of their own, and the rigid motions they make about and along any direction."""

from dataclasses import dataclass, field

import pytest
import sympy as sp

from symbolic_design.assembly import Assembly
from symbolic_design.directions import Axis, Direction, Normalized, Spherical, UnitVector
from symbolic_design.frames import IDENTITY, Frame
from symbolic_design.joints import Joint, Prismatic, Revolute
from symbolic_design.regions.primitives import Sphere
from symbolic_design.rotations import TurnRotation
from symbolic_design.substitution import substitute

#: Directions in every form: the coordinate axes both ways, rational components, and ones with roots and sines.
_AXES: list[Direction] = [
    Axis.X,
    -Axis.Y,
    Axis.Z,
    UnitVector(sp.Rational(1, 3), sp.Rational(2, 3), sp.Rational(2, 3)),
    UnitVector(sp.Rational(-2, 7), sp.Rational(3, 7), sp.Rational(6, 7)),
    Normalized(1, 1, 0),
    Spherical(sp.pi / 6, sp.pi / 3),
]


@dataclass(frozen=True, eq=False)
class _Screw:
    """A joint the package does not have: a turn about z by an angle, and with it a rise of ``pitch`` a radian."""

    name: str
    pitch: sp.Expr
    angle: sp.Dummy = field(default_factory=lambda: sp.Dummy("screw.angle", real=True))

    @property
    def motion(self) -> sp.ImmutableMatrix:
        """The turn and the rise together."""
        return Frame(translation=(0, 0, self.pitch * self.angle), rotation=TurnRotation(Axis.Z, self.angle)).matrix


@dataclass(frozen=True, eq=False)
class _Stretch:
    """Not a joint: its motion stretches along z."""

    name: str

    @property
    def motion(self) -> sp.ImmutableMatrix:
        """A scaling, which is not rigid."""
        return sp.ImmutableMatrix(sp.diag(1, 1, 2, 1))


def _column(direction: Direction) -> sp.Matrix:
    """``direction``'s unit vector as a column."""
    return sp.Matrix(direction.unit)


def _turn(motion: sp.ImmutableMatrix) -> sp.Matrix:
    """The rotation block of ``motion``."""
    return sp.Matrix(motion[:3, :3])


def _is_zero(matrix: sp.MatrixBase) -> bool:
    """Whether every entry of ``matrix`` simplifies to zero."""
    return all(sp.simplify(entry) == 0 for entry in matrix)


def test_a_joint_makes_a_real_variable_of_its_own() -> None:
    """Each joint's variable is a real symbol named by its name and id; two joints named alike have two variables."""
    first, second = Revolute("S"), Revolute("S")
    slide = Prismatic("rail")
    assert [str(first.angle), str(slide.displacement)] == [f"S.angle#{first.id}", f"rail.displacement#{slide.id}"]
    assert first.angle.is_real
    assert slide.displacement.is_real
    assert first.angle != second.angle
    assert first != second


def test_a_turn_about_z_is_counterclockwise() -> None:
    """About z, the default axis, the motion is the familiar rotation by the angle, and moves nothing."""
    joint = Revolute("S")
    c, s = sp.cos(joint.angle), sp.sin(joint.angle)
    assert joint.motion == sp.ImmutableMatrix([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


@pytest.mark.parametrize("axis", _AXES)
def test_a_turn_is_a_rotation_that_keeps_its_axis(axis: Direction) -> None:
    """For any angle the motion is a rotation fixing the axis, and none at all at angle zero.

    A quarter turn takes a vector across the axis to the axis crossed with it: counterclockwise, looking down the
    axis.
    """
    joint = Revolute("joint", axis)
    turn = _turn(joint.motion)
    assert _is_zero(turn.T * turn - sp.eye(3))
    determinant = turn.det()
    assert isinstance(determinant, sp.Expr)
    assert sp.simplify(determinant) == 1
    k = _column(axis)
    assert _is_zero(turn * k - k)
    assert joint.motion[:3, 3] == sp.zeros(3, 1)
    assert _is_zero(substitute(joint.motion, {joint.angle: 0}) - IDENTITY.matrix)
    across = k.cross(sp.Matrix([1, 0, 0]) if k[0] == 0 else sp.Matrix([0, 0, 1]))
    quarter = turn.subs(joint.angle, sp.pi / 2)
    assert _is_zero(quarter * across - k.cross(across))


@pytest.mark.parametrize("axis", _AXES)
def test_a_slide_moves_along_its_axis_and_turns_nothing(axis: Direction) -> None:
    """The motion's translation is the displacement times the axis, and nothing at displacement zero."""
    joint = Prismatic("rail", axis)
    assert _turn(joint.motion) == sp.eye(3)
    assert sp.Matrix(joint.motion[:3, 3]) == joint.displacement * _column(axis)
    assert substitute(joint.motion, {joint.displacement: 0}) == IDENTITY.matrix


def test_anything_that_gives_a_rigid_motion_is_a_joint() -> None:
    """A screw, which the package does not have, moves a ball round and up at once."""
    screw = _Screw("screw", sp.Rational(1, 2))
    joint: Joint = screw
    ball = Sphere("ball")
    world = Assembly("world")
    world.place(ball, IDENTITY, joint=joint)
    assert world.joints == (screw,)
    assert substitute(world.frame(ball), {screw.angle: 2 * sp.pi}) == Frame(translation=(0, 0, sp.pi)).matrix


def test_a_motion_must_be_rigid() -> None:
    """A stretch is refused when placed, as a stretching frame would be."""
    world = Assembly("world")
    with pytest.raises(ValueError, match="cannot be shown to be a rotation"):
        world.place(Sphere("ball"), IDENTITY, joint=_Stretch("stretch"))


def test_a_joint_needs_a_name() -> None:
    """Without a name its variable would have no label."""
    with pytest.raises(ValueError, match="needs a name"):
        Revolute("")
