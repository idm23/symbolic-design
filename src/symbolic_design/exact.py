"""Exact values: numbers made rational, and expressions in a design's symbols."""

from fractions import Fraction
from typing import TypeAlias

import sympy as sp

#: A value given by a developer: an exact number, a float read as the decimal it prints as, or an expression.
Value: TypeAlias = int | Fraction | float | sp.Expr


def as_expression(value: Value) -> sp.Expr:
    """``value`` as an exact SymPy expression.

    Integers and fractions become rationals. A float becomes the rational of
    the decimal it prints as, so ``0.1`` is exactly one tenth; so does every
    float inside an expression.

    Raises
    ------
    TypeError
        When ``value`` is a bool, which Python's types let pass for an int.
    """
    match value:
        case bool():
            raise TypeError("a bool is not a value")
        case int():
            return sp.Integer(value)
        case Fraction():
            return sp.Rational(value.numerator, value.denominator)
        case float():
            return sp.Rational(repr(value))
        case sp.Expr():
            exact = value.xreplace({number: sp.Rational(repr(float(number))) for number in value.atoms(sp.Float)})
            assert isinstance(exact, sp.Expr), "numbers replaced in an expression leave an expression"
            return exact
