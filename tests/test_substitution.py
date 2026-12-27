"""Substitution: values and relations for symbols, followed to the end."""

from fractions import Fraction

import pytest
import sympy as sp

from symbolic_design.regions.primitives import Cylinder
from symbolic_design.substitution import substitute

MOUNT = sp.Symbol("mount", positive=True)
X = sp.Symbol("x", real=True)


def test_values_are_exact() -> None:
    """Numbers of every kind are put in exactly: a float is the decimal it prints as."""
    pin = Cylinder("pin")
    area = sp.pi * pin.radius**2
    assert substitute(area, {pin.radius: Fraction(1, 2)}) == sp.pi / 4
    assert substitute(area, {pin.radius: 0.5}) == sp.pi / 4


def test_chains_of_relations_are_followed() -> None:
    """The groove's inner radius is the mount less the pin's radius, and the pin's radius is a half."""
    pin, groove = Cylinder("pin"), Cylinder("groove")
    relations = {groove.radius: MOUNT - pin.radius, pin.radius: Fraction(1, 2)}
    assert substitute(groove.radius, relations) == MOUNT - sp.Rational(1, 2)
    assert substitute(groove.radius + pin.radius, relations) == MOUNT


def test_a_condition_settles_once_its_symbols_have_values() -> None:
    """Whether a point on the x axis is in a pin: a condition in x and the radius, then true or false."""
    pin = Cylinder("pin")
    condition = sp.Le(X**2, pin.radius**2)
    assert substitute(condition, {pin.radius: MOUNT}) == sp.Le(X**2, MOUNT**2)
    assert substitute(condition, {pin.radius: 2, X: -2}) == sp.true
    assert substitute(condition, {pin.radius: 2, X: 3}) == sp.false


def test_a_frame_is_substituted_entry_by_entry() -> None:
    """A wheel's frame at the end of an axle, once the axle's length is known."""
    axle = Cylinder("axle")
    frame = sp.ImmutableMatrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, axle.length], [0, 0, 0, 1]])
    lifted = substitute(frame, {axle.length: 3})
    assert isinstance(lifted, sp.ImmutableMatrix)
    assert lifted[2, 3] == 3
    assert lifted.free_symbols == set()


def test_a_cycle_is_refused() -> None:
    """A symbol cannot be defined in terms of itself, however long the chain."""
    first, second = Cylinder("first"), Cylinder("second")
    with pytest.raises(ValueError, match="cycle"):
        substitute(first.radius, {first.radius: second.radius + 1, second.radius: 2 * first.radius})
    with pytest.raises(ValueError, match="cycle"):
        substitute(X, {X: X + 1})


@pytest.mark.parametrize("value", [0, -1, Fraction(-1, 2)])
def test_a_dimension_cannot_be_made_non_positive(value: int | Fraction) -> None:
    """Zero and negative numbers are refused for a dimension, which is positive."""
    pin = Cylinder("pin")
    with pytest.raises(ValueError, match="is positive, so it cannot be"):
        substitute(pin.radius, {pin.radius: value})


def test_a_relation_that_is_never_positive_is_refused() -> None:
    """A dimension cannot be the negative of another, even at the end of a chain; one that may be positive can."""
    pin, hole = Cylinder("pin"), Cylinder("hole")
    with pytest.raises(ValueError, match="is positive, so it cannot be"):
        substitute(hole.radius, {hole.radius: -pin.radius})
    with pytest.raises(ValueError, match="is positive, so it cannot be"):
        substitute(hole.radius, {hole.radius: X, X: -1})
    assert substitute(hole.radius, {hole.radius: MOUNT - pin.radius}) == MOUNT - pin.radius
