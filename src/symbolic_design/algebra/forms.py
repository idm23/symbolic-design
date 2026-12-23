"""Which expressions are rational functions, and which are written as polynomials.

Both checks read how an expression is built, node by node, and refuse
anything that is not a rational number, a symbol, ``pi``, a sum, a product or
an integer power. A polynomial is further built without division: every
power has a non-negative exponent. That is a statement about the expression
as written, so ``(x**2 - 1)/(x - 1)`` is not written as a polynomial, though
it equals one where it is defined.
"""

import sympy as sp


def _symbols(expression: sp.Basic, *, division: bool) -> set[sp.Symbol]:
    """The symbols of ``expression``, which is built from the allowed nodes, with or without division.

    Raises
    ------
    ValueError
        Naming the first node that is not allowed.
    """
    if isinstance(expression, sp.Symbol):
        return {expression}
    if isinstance(expression, sp.Rational) or expression is sp.pi:
        return set()
    if isinstance(expression, sp.Add | sp.Mul):
        return set().union(*(_symbols(argument, division=division) for argument in expression.args))
    if isinstance(expression, sp.Pow) and isinstance(expression.exp, sp.Integer):
        if division or expression.exp >= 0:
            return _symbols(expression.base, division=division)
        raise ValueError(f"{expression} divides, so it is not written as a polynomial")
    kind = "rational function" if division else "polynomial"
    raise ValueError(f"{expression} is not a {kind} of symbols and pi")


def rational_function_symbols(expression: sp.Expr) -> set[sp.Symbol]:
    """The symbols of a rational function with rational coefficients of symbols and ``pi``.

    Raises
    ------
    ValueError
        When ``expression`` holds a float, a root, a function or another
        constant, naming it.
    """
    return _symbols(expression, division=True)


def polynomial_symbols(expression: sp.Expr) -> set[sp.Symbol]:
    """The symbols of an expression written as a polynomial with rational coefficients in symbols and ``pi``.

    Raises
    ------
    ValueError
        When ``expression`` divides, or holds a float, a root, a function or
        another constant, naming the part that does.
    """
    return _symbols(expression, division=False)
