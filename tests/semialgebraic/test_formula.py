"""Formulas: polynomial sign conditions, substitution and exact decisions."""

import pytest
import sympy as sp

from symbolic_design.semialgebraic.formula import (
    And,
    Not,
    Or,
    Relation,
    Sign,
    at_most,
    decide,
    equal,
    less,
    substitute,
    symbols,
)
from symbolic_design.semialgebraic.truth import Truth

R = sp.Symbol("r", real=True)
X = sp.Symbol("x", real=True)
Y = sp.Symbol("y", real=True)


def test_a_sign_is_on_a_polynomial() -> None:
    """Division, floats and roots are refused when the condition is made."""
    for expression in [1 / X, sp.Float(0.5) * X, sp.sqrt(X)]:
        with pytest.raises(ValueError, match="polynomial"):
            Sign(expression, Relation.ZERO)


def test_comparisons_and_printing() -> None:
    """``less``, ``at_most`` and ``equal`` compare a difference with zero."""
    assert less(X, R) == Sign(X - R, Relation.NEGATIVE)
    assert at_most(X**2, 4) == Sign(X**2 - 4, Relation.NONPOSITIVE)
    assert equal(X, Y) == Sign(X - Y, Relation.ZERO)
    assert str(at_most(X**2, 4)) == "x**2 - 4 <= 0"


def test_symbols_of_a_formula() -> None:
    """Symbols are collected through every connective."""
    formula = And((less(X, R), Not(Or((equal(Y, 0), at_most(sp.pi, X))))))
    assert symbols(formula) == {X, Y, R}


def test_substitution_is_simultaneous() -> None:
    """Swapping two symbols swaps them, rather than making both the same."""
    swapped = substitute(less(X, Y), {X: Y, Y: X})
    assert swapped == less(Y, X)


def test_substituting_a_non_polynomial_is_refused() -> None:
    """A value that would make a sign condition divide is refused."""
    with pytest.raises(ValueError, match="divides"):
        substitute(less(X, 1), {X: 1 / R})


@pytest.mark.parametrize(
    ("value", "negative", "nonpositive", "zero"),
    [(-1, Truth.TRUE, Truth.TRUE, Truth.FALSE), (0, Truth.FALSE, Truth.TRUE, Truth.TRUE),
     (1, Truth.FALSE, Truth.FALSE, Truth.FALSE)],
)
def test_constants_are_decided(value: int, negative: Truth, nonpositive: Truth, zero: Truth) -> None:
    """A rational constant has a sign, and every relation on it is decided."""
    constant = sp.Integer(value)
    assert decide(Sign(constant, Relation.NEGATIVE)) is negative
    assert decide(Sign(constant, Relation.NONPOSITIVE)) is nonpositive
    assert decide(Sign(constant, Relation.ZERO)) is zero


def test_zero_written_another_way_is_decided() -> None:
    """A polynomial that is zero, though not written as zero, decides every relation for every value."""
    zero = (X + R) ** 2 - X**2 - 2 * X * R - R**2
    assert decide(Sign(zero, Relation.ZERO)) is Truth.TRUE
    assert decide(Sign(zero, Relation.NONPOSITIVE)) is Truth.TRUE
    assert decide(Sign(zero, Relation.NEGATIVE)) is Truth.FALSE


def test_what_is_not_known_is_undecided() -> None:
    """A sign that depends on a symbol, or on bounding pi, is not guessed."""
    assert decide(less(X, 0)) is Truth.UNDECIDED
    assert decide(less(-(X**2), 1)) is Truth.UNDECIDED
    assert decide(less(sp.pi, 4)) is Truth.UNDECIDED


def test_connectives_decide_what_they_can() -> None:
    """A false part settles a conjunction and a true part settles a disjunction, whatever else is undecided."""
    undecided = less(X, 0)
    assert decide(And((undecided, less(1, 0)))) is Truth.FALSE
    assert decide(Or((undecided, less(0, 1)))) is Truth.TRUE
    assert decide(And((undecided, less(0, 1)))) is Truth.UNDECIDED
    assert decide(Not(less(1, 0))) is Truth.TRUE
    assert decide(And(())) is Truth.TRUE
    assert decide(Or(())) is Truth.FALSE
