"""Semi-algebraic formulas: sign conditions on polynomials, combined with and, or and not.

Every solid a design can describe is the set of points where such a formula
holds. A formula is a tree of frozen dataclasses: :class:`Sign` at the
leaves, :class:`And`, :class:`Or` and :class:`Not` above them.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import TypeAlias, assert_never

import sympy as sp

from symbolic_design.algebra.equality import is_zero
from symbolic_design.algebra.forms import polynomial_symbols
from symbolic_design.algebra.rationals import Value, as_expression
from symbolic_design.semialgebraic.truth import Truth, conjunction, disjunction, negation


class Relation(Enum):
    """How a polynomial compares with zero in a :class:`Sign`."""

    NEGATIVE = "<"
    NONPOSITIVE = "<="
    ZERO = "=="


@dataclass(frozen=True)
class Sign:
    """The condition ``polynomial < 0``, ``polynomial <= 0`` or ``polynomial == 0``.

    ``polynomial`` is written as a polynomial with rational coefficients in
    symbols and ``pi``, so substituting numbers for its symbols never divides
    by zero.
    """

    polynomial: sp.Expr
    relation: Relation

    def __post_init__(self) -> None:
        """Refuse an expression not written as a polynomial, naming the part that is not."""
        polynomial_symbols(self.polynomial)

    def __str__(self) -> str:
        """The condition written out, such as ``x**2 - 4 <= 0``."""
        return f"{self.polynomial} {self.relation.value} 0"


@dataclass(frozen=True)
class And:
    """Every part holds; with no parts, the condition that always holds."""

    parts: tuple["Formula", ...]


@dataclass(frozen=True)
class Or:
    """At least one part holds; with no parts, the condition that never holds."""

    parts: tuple["Formula", ...]


@dataclass(frozen=True)
class Not:
    """The part does not hold."""

    part: "Formula"


#: Any formula.
Formula: TypeAlias = Sign | And | Or | Not


def less(a: Value, b: Value) -> Sign:
    """``a < b``; a number is made exact, so a float is read as the decimal it prints as."""
    return Sign(as_expression(a) - as_expression(b), Relation.NEGATIVE)


def at_most(a: Value, b: Value) -> Sign:
    """``a <= b``; a number is made exact, so a float is read as the decimal it prints as."""
    return Sign(as_expression(a) - as_expression(b), Relation.NONPOSITIVE)


def equal(a: Value, b: Value) -> Sign:
    """``a == b``; a number is made exact, so a float is read as the decimal it prints as."""
    return Sign(as_expression(a) - as_expression(b), Relation.ZERO)


def symbols(formula: Formula) -> frozenset[sp.Symbol]:
    """The symbols that appear anywhere in ``formula``."""
    match formula:
        case Sign():
            return frozenset(polynomial_symbols(formula.polynomial))
        case And() | Or():
            return frozenset().union(*(symbols(part) for part in formula.parts))
        case Not():
            return symbols(formula.part)
        case _:
            assert_never(formula)


def substitute(formula: Formula, values: Mapping[sp.Symbol, sp.Expr]) -> Formula:
    """``formula`` with every symbol in ``values`` replaced by its value, all at once.

    Replacing all at once means ``{x: y, y: x}`` swaps ``x`` and ``y``.

    Raises
    ------
    ValueError
        When a value makes a polynomial something that is not a polynomial,
        such as a float or a square root.
    """
    match formula:
        case Sign():
            return Sign(formula.polynomial.xreplace(dict(values)), formula.relation)
        case And():
            return And(tuple(substitute(part, values) for part in formula.parts))
        case Or():
            return Or(tuple(substitute(part, values) for part in formula.parts))
        case Not():
            return Not(substitute(formula.part, values))
        case _:
            assert_never(formula)


def _sign_truth(sign: Sign) -> Truth:
    """Whether ``sign`` holds for every value of its symbols, decided exactly where it can be.

    A polynomial that is zero decides every relation. A nonzero rational
    constant has a sign. Anything else (a polynomial with symbols, or a
    constant involving ``pi``) is undecided: nothing here knows the range of
    its symbols, or bounds ``pi``.
    """
    if is_zero(sign.polynomial):
        return Truth.FALSE if sign.relation is Relation.NEGATIVE else Truth.TRUE
    if polynomial_symbols(sign.polynomial) or sign.polynomial.has(sp.pi):
        return Truth.UNDECIDED
    value = sp.QQ.from_sympy(sign.polynomial)
    if sign.relation is Relation.ZERO:
        return Truth.FALSE
    return Truth.TRUE if value < 0 else Truth.FALSE


def decide(formula: Formula) -> Truth:
    """Whether ``formula`` holds for every value of its symbols, fails for every value, or is undecided.

    Sound but not complete: ``TRUE`` and ``FALSE`` are always right, and with
    no symbols and no ``pi`` the answer is never undecided.
    """
    match formula:
        case Sign():
            return _sign_truth(formula)
        case And():
            return conjunction(decide(part) for part in formula.parts)
        case Or():
            return disjunction(decide(part) for part in formula.parts)
        case Not():
            return negation(decide(formula.part))
        case _:
            assert_never(formula)
