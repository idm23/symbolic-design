"""Exact numbers, and the one place a float is let in.

Inside the kernel every number is a SymPy :class:`~sympy.Rational`. A float
is accepted only through :func:`exact`, which reads it as the decimal it
prints as, so ``0.1`` means one tenth and not the binary fraction nearest to
it.
"""

import math
from fractions import Fraction
from typing import TypeAlias

import sympy as sp

#: A number as the kernel accepts it from a user.
Number: TypeAlias = int | float | Fraction | sp.Rational
#: A number or an expression, as the kernel accepts a value from a user.
Value: TypeAlias = Number | sp.Expr


def exact(value: Number) -> sp.Rational:
    """``value`` as an exact rational; a float becomes the decimal it prints as.

    Raises
    ------
    TypeError
        For anything else: a bool, which is an ``int`` to Python but never a
        number here, and a SymPy ``Float``, which has no printed decimal to
        read and must be made exact by whoever created it.
    ValueError
        For a float that is not finite.
    """
    if isinstance(value, bool):
        raise TypeError("a bool is not a number")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{value} is not a finite number")
        return _from_fraction(Fraction(repr(value)))
    if isinstance(value, int):
        return sp.Integer(value)
    if isinstance(value, Fraction):
        return _from_fraction(value)
    if isinstance(value, sp.Rational):
        return value
    raise TypeError(f"{value!r} is not a number")


def _from_fraction(value: Fraction) -> sp.Rational:
    """``value`` as a SymPy rational."""
    result = sp.Rational(value.numerator, value.denominator)
    # SymPy types the result as possibly NaN or infinite, which a nonzero denominator rules out.
    assert isinstance(result, sp.Rational)
    return result


def as_expression(value: Value) -> sp.Expr:
    """``value`` as an expression: an expression is kept as it is, and a number is made :func:`exact`.

    Raises
    ------
    TypeError
        As :func:`exact` does, for anything that is neither.
    """
    if isinstance(value, sp.Expr):
        return value
    return exact(value)
