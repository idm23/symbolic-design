"""Numbers enter exactly, and a float only as the decimal it prints as."""

import math
from collections.abc import Callable
from fractions import Fraction

import pytest
import sympy as sp

from symbolic_design.algebra.rationals import as_expression, exact


def _call_untyped(function: Callable[..., object], *arguments: object) -> object:
    """Call ``function`` with arguments its signature does not admit, as an untyped caller would."""
    return function(*arguments)


@pytest.mark.parametrize(
    ("value", "numerator", "denominator"),
    [(0.1, 1, 10), (-2.5, -5, 2), (1e-20, 1, 10**20), (1e22, 10**22, 1), (0.425, 17, 40)],
)
def test_a_float_is_the_decimal_it_prints_as(value: float, numerator: int, denominator: int) -> None:
    """A float is read from its shortest printed decimal, not its binary value."""
    assert exact(value) == sp.Rational(numerator, denominator)


def test_a_float_round_trips() -> None:
    """The decimal read from a float converts back to that same float."""
    for value in [0.1, 1 / 3, math.pi, 5e-324, 1.7976931348623157e308, -0.0]:
        assert float(exact(value)) == value


def test_exact_numbers_keep_their_value() -> None:
    """An int, a Fraction or a SymPy rational becomes a SymPy rational of the same value."""
    assert exact(3) == sp.Integer(3)
    assert isinstance(exact(3), sp.Integer)
    assert exact(Fraction(2, 7)) == sp.Rational(2, 7)
    assert exact(exact(Fraction(-4, 6))) == sp.Rational(-2, 3)
    assert exact(10**40 + 1) == sp.Integer(10**40 + 1)


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
def test_a_float_that_is_not_finite_is_refused(value: float) -> None:
    """Infinity and NaN are not numbers the kernel can hold."""
    with pytest.raises(ValueError, match="finite"):
        exact(value)


@pytest.mark.parametrize("value", [True, False, "1/3", None, 1j, sp.Float(0.5), sp.pi, sp.Symbol("t")])
def test_anything_else_is_refused(value: object) -> None:
    """Bools, strings, SymPy floats, constants and symbols are not numbers here."""
    with pytest.raises(TypeError, match="not a number"):
        _call_untyped(exact, value)


def test_as_expression() -> None:
    """An expression is kept as it is; a number is made exact, a float read as its decimal."""
    x = sp.Symbol("x", real=True)
    assert as_expression(x + 1) == x + 1
    assert as_expression(0.25) == sp.Rational(1, 4)
    assert as_expression(3) == sp.Integer(3)
    with pytest.raises(TypeError, match="not a number"):
        _call_untyped(as_expression, True)
