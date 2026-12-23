"""Zero is decided exactly, for rational functions of symbols and pi."""

import random

import pytest
import sympy as sp

from symbolic_design.algebra.equality import are_equal, is_zero

R = sp.Symbol("r", real=True)
X = sp.Symbol("x", real=True)
Y = sp.Symbol("y", real=True)


def _random_polynomial(rng: random.Random) -> sp.Expr:
    """A polynomial in r, x and y with a few terms and small rational coefficients, left unexpanded."""
    total = sp.Integer(0)
    for _ in range(rng.randint(1, 3)):
        factor = sp.Rational(rng.randint(-9, 9), rng.randint(1, 5)) + rng.choice([R, X, Y])
        total = total + factor ** rng.randint(1, 3) * rng.choice([R, X, Y, sp.Integer(1)])
    return total


def test_zero_that_is_not_written_as_zero() -> None:
    """An expression SymPy keeps as written is decided zero, where ``== 0`` says it is not."""
    expression = (X + 1) ** 2 - X**2 - 2 * X - 1
    assert expression != 0
    assert is_zero(expression)


def test_rational_functions() -> None:
    """Sums of fractions are decided in lowest terms."""
    assert is_zero(1 / (X - Y) + 1 / (Y - X))
    assert is_zero((X**2 - R**2) / (X - R) - X - R)
    assert not is_zero(1 / (X - Y) + 1 / (X + Y))


def test_pi_is_a_generator() -> None:
    """pi cancels only against pi: it satisfies no polynomial relation with rational coefficients."""
    assert is_zero(sp.pi * R**2 - R * sp.pi * R)
    assert not is_zero(sp.pi - sp.Rational(22, 7))
    assert not is_zero(sp.pi**2 - 10)


def test_constants() -> None:
    """Rational constants are zero exactly when they are 0."""
    assert is_zero(sp.Integer(0))
    assert not is_zero(sp.Rational(1, 10**30))


def test_random_identities() -> None:
    """An expression minus its expansion is zero; adding any nonzero rational makes it nonzero."""
    rng = random.Random(0)
    for _ in range(50):
        p = _random_polynomial(rng)
        assert is_zero(p - sp.expand(p))
        assert not is_zero(p - sp.expand(p) + sp.Rational(1, rng.randint(1, 10**6)))


def test_random_rational_identities() -> None:
    """A quotient times its denominator, less its numerator, is zero."""
    rng = random.Random(1)
    for _ in range(25):
        p, q = _random_polynomial(rng), _random_polynomial(rng)
        if is_zero(q):
            continue
        assert is_zero(p / q * q - p)
        assert are_equal(p / q + 1, (p + q) / q)


@pytest.mark.parametrize(
    "expression",
    [
        sp.Float(0.5) * X,
        sp.sqrt(2) * X,
        X ** sp.Rational(1, 2),
        sp.sin(X),
        sp.E * X,
        sp.I * X,
        sp.zoo,
    ],
)
def test_anything_else_is_refused(expression: sp.Expr) -> None:
    """Floats, roots, functions and other constants are refused, not guessed."""
    with pytest.raises(ValueError, match="not a"):
        is_zero(expression)


def test_dividing_by_zero_is_refused() -> None:
    """An expression that divides by something that is zero has no value, so it is refused."""
    with pytest.raises(ValueError, match="divides by zero"):
        is_zero(1 / ((X + 1) ** 2 - X**2 - 2 * X - 1))


def test_are_equal() -> None:
    """Two expressions are equal when their difference is zero."""
    assert are_equal((X + R) * (X - R), X**2 - R**2)
    assert not are_equal(X * R, R)
