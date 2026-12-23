"""Point sets: exact membership, symbolic points and booleans.

The shell from the design discussion is built two ways, as a ball minus a
smaller ball and as one condition ``10**2 <= |p|**2 <= 15**2``, and the two
are checked to agree.
"""

import random
from fractions import Fraction

import pytest
import sympy as sp

from symbolic_design.algebra.rationals import as_expression
from symbolic_design.semialgebraic.formula import And, at_most, equal, less
from symbolic_design.semialgebraic.point_set import PointSet
from symbolic_design.semialgebraic.truth import Truth

X, Y, Z = (sp.Symbol(name, real=True) for name in "xyz")
R = sp.Symbol("r", real=True)
SPACE = (X, Y, Z)
SQUARED = X**2 + Y**2 + Z**2


def ball(radius: sp.Expr | int) -> PointSet:
    """The closed ball about the origin."""
    return PointSet(SPACE, at_most(SQUARED, as_expression(radius) ** 2))


def sphere(radius: sp.Expr) -> PointSet:
    """The sphere about the origin."""
    return PointSet(SPACE, equal(SQUARED, radius**2))


def test_membership_at_numbers_is_exact() -> None:
    """Floats are read as the decimals they print as, so a point on the boundary is on it."""
    unit = ball(1)
    assert unit.contains((0.6, 0.8, 0)) is Truth.TRUE
    assert unit.contains((0.6, 0.8, 1e-9)) is Truth.FALSE
    assert unit.contains((Fraction(3, 5), Fraction(4, 5), 0)) is Truth.TRUE


def test_the_shell_two_ways() -> None:
    """A ball less a smaller ball, and one two-sided condition, contain the same points."""
    as_difference = ball(15).difference(PointSet(SPACE, less(SQUARED, 100)))
    as_condition = PointSet(SPACE, And((at_most(100, SQUARED), at_most(SQUARED, 225))))
    rng = random.Random(0)
    for _ in range(300):
        point = tuple(Fraction(rng.randint(-170, 170), 10) for _ in range(3))
        assert as_difference.contains(point) is as_condition.contains(point)
    for on_a_boundary in [(10, 0, 0), (0, -15, 0), (6, 8, 0), (9, 12, 0)]:
        assert as_difference.contains(on_a_boundary) is Truth.TRUE
        assert as_condition.contains(on_a_boundary) is Truth.TRUE


def test_a_symbolic_point_is_decided_for_every_value() -> None:
    """The point (3r/5, 4r/5, 0) is on the sphere of radius r for every r, which is proved, not sampled."""
    assert sphere(R).contains((3 * R / 5, 4 * R / 5, 0)) is Truth.TRUE
    assert ball(R).contains((R, 0, 0)) is Truth.TRUE
    assert ball(R).contains((0, R, 0), {R: 2}) is Truth.TRUE


def test_values_fix_symbols_of_the_point_too() -> None:
    """A value fixes a symbol wherever it appears, in the set and in the point."""
    s = sp.Symbol("s", real=True)
    assert ball(1).contains((s, 0, 0)) is Truth.UNDECIDED
    assert ball(1).contains((s, 0, 0), {s: 0.5}) is Truth.TRUE


def test_what_depends_on_a_parameter_is_undecided() -> None:
    """Without a value for r, (r + 1, 0, 0) is inside the ball of radius r for some r and not others."""
    shifted = (R + 1, 0, 0)
    assert ball(R).contains(shifted) is Truth.UNDECIDED
    assert ball(R).contains(shifted, {R: 2}) is Truth.FALSE
    assert ball(R).contains(shifted, {R: Fraction(-1, 2)}) is Truth.TRUE


def test_what_needs_a_sign_is_undecided_for_now() -> None:
    """The centre is in every ball, since -r**2 <= 0, but deciding a sign under symbols is the next step."""
    assert ball(R).contains((0, 0, 0)) is Truth.UNDECIDED


def test_parameters_are_the_other_symbols() -> None:
    """A set's parameters are its formula's symbols less its coordinates."""
    assert ball(R).parameters() == {R}
    assert ball(15).parameters() == frozenset()


def test_booleans_rename_coordinates() -> None:
    """Sets in different coordinate symbols combine, in the first set's coordinates."""
    u, v, w = (sp.Symbol(name, real=True) for name in "uvw")
    elsewhere = PointSet((u, v, w), less(u, 0))
    left_half = ball(2).intersection(elsewhere)
    assert left_half.coordinates == SPACE
    assert left_half.contains((-1, 0, 0)) is Truth.TRUE
    assert left_half.contains((1, 0, 0)) is Truth.FALSE
    assert ball(1).union(elsewhere).contains((-5, 0, 0)) is Truth.TRUE
    assert ball(1).complement().contains((0, 0, 0)) is Truth.FALSE


def test_renaming_never_captures_a_parameter() -> None:
    """A set whose parameter is called x cannot take x as a coordinate."""
    u, v, w = (sp.Symbol(name, real=True) for name in "uvw")
    slab = PointSet((u, v, w), less(u, X))
    with pytest.raises(ValueError, match="x is a parameter"):
        ball(1).union(slab)


def test_a_set_has_its_own_dimension() -> None:
    """A disk in the plane takes points with two coordinates."""
    disk = PointSet((X, Y), at_most(X**2 + Y**2, 1))
    assert disk.contains((0, 1)) is Truth.TRUE
    with pytest.raises(ValueError, match="2 coordinates, not 3"):
        disk.contains((0, 0, 0))


def test_bad_arguments_are_refused() -> None:
    """Repeated coordinates, and values for coordinates or for symbols that appear nowhere, are refused."""
    with pytest.raises(ValueError, match="distinct"):
        PointSet((X, X, Z), less(X, 0))
    with pytest.raises(ValueError, match="x is neither"):
        ball(R).contains((0, 0, 0), {X: 1})
    with pytest.raises(ValueError, match="s is neither"):
        ball(R).contains((0, 0, 0), {sp.Symbol("s"): 1})
