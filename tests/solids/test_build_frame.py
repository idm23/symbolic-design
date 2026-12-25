"""Building frames from a rotation and a translation, exactly, and refusing what is not a rotation."""

import random

import pytest
import sympy as sp

from symbolic_design.solids.solid import IDENTITY, build_frame

THETA = sp.Symbol("theta", real=True)


def _rotation(rng: random.Random) -> sp.Matrix:
    """A random exact rotation: turns about z, then x, then z, each a rational multiple of pi."""
    first, tilt, last = (sp.pi * sp.Rational(rng.randint(0, 23), 12) for _ in range(3))
    return sp.rot_axis3(first) * sp.rot_axis1(tilt) * sp.rot_axis3(last)


def test_the_default_frame_is_the_identity() -> None:
    """No rotation and no translation is the identity."""
    assert build_frame() == IDENTITY


def test_a_frame_turns_then_moves() -> None:
    """A point p of the solid is rotation * p + translation; seeded random exact rotations and moves."""
    rng = random.Random(20261224)
    for _ in range(10):
        rotation = _rotation(rng)
        translation = [sp.Rational(rng.randint(-9, 9), rng.randint(1, 4)) for _ in range(3)]
        point = sp.Matrix([rng.randint(-5, 5) for _ in range(3)])
        frame = build_frame(translation=translation, rotation=rotation)
        assert frame * sp.Matrix([*point, 1]) == sp.Matrix([*(rotation * point + sp.Matrix(translation)), 1])


def test_floats_are_read_as_the_decimals_they_print_as() -> None:
    """0.6 and 0.8 are 3/5 and 4/5, which make an exact rotation; 0.5 is a half."""
    frame = build_frame(translation=(0, 0, 0.5), rotation=[[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]])
    assert frame[:3, :] == sp.Matrix(
        [
            [sp.Rational(3, 5), -sp.Rational(4, 5), 0, 0],
            [sp.Rational(4, 5), sp.Rational(3, 5), 0, 0],
            [0, 0, 1, sp.Rational(1, 2)],
        ]
    )


def test_a_rotation_by_a_symbolic_angle_is_a_rotation() -> None:
    """cos and sin of an angle make a rotation whatever the angle, and the translation can be symbolic too."""
    frame = build_frame(translation=(THETA, 0, 1), rotation=sp.rot_axis2(THETA))
    assert frame.free_symbols == {THETA}


@pytest.mark.parametrize(
    "rotation",
    [
        sp.diag(1, 1, -1),
        sp.diag(2, 1, 1),
        sp.Matrix([[1, 1, 0], [0, 1, 0], [0, 0, 1]]),
        sp.Matrix([[0.955, -0.296, 0], [0.296, 0.955, 0], [0, 0, 1]]),
        sp.Matrix(3, 3, sp.symbols("a:9")),
    ],
    ids=["reflection", "scaling", "shear", "rounded", "unknown"],
)
def test_what_is_not_shown_to_be_a_rotation_is_refused(rotation: sp.Matrix) -> None:
    """Reflections, scalings, shears, rounded rotations and matrices of unknowns are not rotations."""
    with pytest.raises(ValueError, match="cannot be shown to be a rotation"):
        build_frame(rotation=rotation)


@pytest.mark.parametrize(
    ("translation", "rotation", "message"),
    [
        ((0, 0), sp.eye(3), "a translation has 3 entries, not 2"),
        ((0, 0, 0), sp.eye(2), "a rotation is 3 by 3, not 2 by 2"),
    ],
)
def test_shapes_are_checked(translation: tuple[int, ...], rotation: sp.Matrix, message: str) -> None:
    """A translation has three entries and a rotation is 3 by 3."""
    with pytest.raises(ValueError, match=message):
        build_frame(translation=translation, rotation=rotation)
