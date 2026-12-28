"""Directions in every form: each gives a vector of length exactly one."""

import pytest
import sympy as sp

from symbolic_design.directions import Axis, Direction, Normalized, Spherical, UnitVector

#: One direction in each form, and in a form that needs a square root or a sine.
_EVERY_FORM: list[Direction] = [
    Axis.X,
    -Axis.Y,
    UnitVector(sp.Rational(1, 3), sp.Rational(2, 3), sp.Rational(2, 3)),
    Normalized(1, 2, 3),
    Spherical(sp.pi / 6, sp.pi / 3),
    Spherical(sp.Symbol("azimuth", real=True), sp.Symbol("polar", real=True)),
]


@pytest.mark.parametrize("direction", _EVERY_FORM)
def test_every_form_gives_a_unit_vector(direction: Direction) -> None:
    """The squares of the components add up to exactly one, with symbols or without."""
    x, y, z = direction.unit
    assert sp.simplify(x**2 + y**2 + z**2) == 1


def test_an_axis_turns_round_by_negation() -> None:
    """Minus an axis is the same axis the other way, and minus that is the axis again."""
    assert -Axis.Y is Axis.MINUS_Y
    assert -Axis.MINUS_Z is Axis.Z
    assert Axis.MINUS_X.unit == (-1, 0, 0)


def test_a_unit_vector_must_already_be_one() -> None:
    """Floats are read as the decimals they print as: (0.6, 0.8, 0) is one, (0.7071, 0.7071, 0) is not."""
    assert UnitVector(0.6, 0.8, 0).unit == (sp.Rational(3, 5), sp.Rational(4, 5), 0)
    assert UnitVector(sp.sqrt(2) / 2, sp.sqrt(2) / 2, 0).unit[0] == sp.sqrt(2) / 2
    for components in ((0.7071, 0.7071, 0), (1, 1, 0), (0, 0, 0)):
        with pytest.raises(ValueError, match="not exactly a unit vector"):
            UnitVector(*components)


def test_normalizing_divides_by_the_exact_length() -> None:
    """(1, 1, 0) points along the diagonal, square roots and all; zero points nowhere."""
    assert Normalized(1, 1, 0).unit == (sp.sqrt(2) / 2, sp.sqrt(2) / 2, 0)
    assert Normalized(0, 0, -2).unit == (0, 0, -1)
    with pytest.raises(ValueError, match="is zero, so has no direction"):
        Normalized(0, 0, 0)


def test_spherical_angles_start_from_x_and_from_z() -> None:
    """No polar angle is up z; a quarter polar angle at no azimuth is along x, at a quarter azimuth along y."""
    assert Spherical(0, 0).unit == (0, 0, 1)
    assert Spherical(0, sp.pi / 2).unit == (1, 0, 0)
    assert Spherical(sp.pi / 2, sp.pi / 2).unit == (0, 1, 0)
    assert Spherical(sp.pi / 4, sp.pi / 2).unit == Normalized(1, 1, 0).unit
