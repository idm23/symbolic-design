"""Deciding exactly whether an expression is zero.

SymPy's ``==`` compares how expressions are written, not what they are, and
``simplify`` is a heuristic: neither decides that ``(x + 1)**2 - x**2 - 2*x
- 1`` is zero. :func:`is_zero` decides it, for every expression built from
symbols and rational numbers by addition, multiplication, integer
powers and division: such an expression is an element of the field of
rational functions over the rationals, where zero is decided by writing it in
lowest terms.

``pi`` is allowed too, as one more generator of the field. That is sound
because ``pi`` is transcendental, so no polynomial relation with rational
coefficients holds between it and the symbols. Other constants are refused:
``sqrt(2)`` satisfies ``t**2 = 2``, which the field would not know, and
whether ``e`` and ``pi`` are algebraically independent is an open problem.
"""

import sympy as sp

from symbolic_design.algebra.forms import rational_function_symbols


def is_zero(expression: sp.Expr) -> bool:
    """Whether ``expression`` is zero for every value of its symbols, decided exactly.

    Raises
    ------
    ValueError
        When ``expression`` is not a rational function with rational
        coefficients of symbols and ``pi`` (it holds a float, a square root, a
        function or another constant), or when it divides by an expression
        that is itself zero.
    """
    generators = sorted(rational_function_symbols(expression), key=sp.default_sort_key)
    field = sp.QQ.frac_field(*generators, sp.pi)
    try:
        return field.from_sympy(expression) == field.zero
    except ZeroDivisionError:
        raise ValueError(f"{expression} divides by zero") from None


def are_equal(a: sp.Expr, b: sp.Expr) -> bool:
    """Whether ``a`` and ``b`` are equal for every value of their symbols, decided exactly.

    Raises
    ------
    ValueError
        As :func:`is_zero` does for ``a - b``.
    """
    return is_zero(a - b)
