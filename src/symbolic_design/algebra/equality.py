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


def _rational_symbols(expression: sp.Basic) -> set[sp.Symbol]:
    """The symbols of a rational function of symbols and pi.

    Raises
    ------
    ValueError
        For an expression with any node other than rationals, symbols, pi,
        sums, products and integer powers, naming the first such node.
    """
    if isinstance(expression, sp.Symbol):
        return {expression}
    if isinstance(expression, sp.Rational) or expression is sp.pi:
        return set()
    if isinstance(expression, sp.Add | sp.Mul):
        return set().union(*(_rational_symbols(argument) for argument in expression.args))
    if isinstance(expression, sp.Pow) and isinstance(expression.exp, sp.Integer):
        return _rational_symbols(expression.base)
    raise ValueError(f"{expression} is not a rational function of symbols and pi")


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
    generators = sorted(_rational_symbols(expression), key=sp.default_sort_key)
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
