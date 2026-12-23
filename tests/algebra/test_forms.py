"""Rational functions and polynomials are recognized by how they are written."""

import pytest
import sympy as sp

from symbolic_design.algebra.forms import polynomial_symbols, rational_function_symbols

R = sp.Symbol("r", real=True)
X = sp.Symbol("x", real=True)


def test_symbols_of_a_polynomial() -> None:
    """A polynomial's symbols are found; pi and rational constants are not symbols."""
    assert polynomial_symbols(sp.pi * R**2 * X - sp.Rational(1, 3)) == {R, X}
    assert polynomial_symbols(sp.Integer(4)) == set()
    assert rational_function_symbols(R / (X - 1)) == {R, X}


def test_a_polynomial_does_not_divide() -> None:
    """Division is allowed in a rational function, never in a polynomial, even where it cancels."""
    assert rational_function_symbols((X**2 - 1) / (X - 1)) == {X}
    with pytest.raises(ValueError, match="divides"):
        polynomial_symbols((X**2 - 1) / (X - 1))


@pytest.mark.parametrize(
    "expression",
    [sp.Float(0.5) * X, sp.sqrt(2) * X, X ** sp.Rational(1, 2), sp.sin(X), sp.E * X, sp.I * X, sp.zoo],
)
def test_other_nodes_are_refused(expression: sp.Expr) -> None:
    """Floats, roots, functions and other constants are neither, and the refusal names them."""
    with pytest.raises(ValueError, match="is not a rational function"):
        rational_function_symbols(expression)
    with pytest.raises(ValueError, match="is not a polynomial"):
        polynomial_symbols(expression)
