"""Exact expressions written as JSON, and read back, with nothing evaluated but arithmetic.

An expression is written as a tree of the operations it is built of, each a
JSON object naming one operation, its leaves numbers and symbols:

* a rational number, as a string: ``"3"``, ``"-1/2"``;
* a symbol, by its sign and its name: ``{"real": "pin.x#3f2a9c1e"}``,
  ``{"positive": "pin.radius#3f2a9c1e"}``;
* pi: ``{"constant": "pi"}``;
* a sum or a product of any number of terms: ``{"add": [...]}``, ``{"mul": [...]}``;
* a power, whose exponent is a whole number or a half, so square roots
  and no other roots: ``{"power": [base, "1/2"]}``.

A symbol is written by what makes it again: two SymPy symbols of the same
name and the same sign are one symbol, so a symbol read back is the symbol
that was written, with nothing to look it up in. The symbols a region or a
joint makes are named by its id (see :mod:`symbolic_design.ids`), so they are
its own however many others are written beside them. A ``Dummy`` is not made
again by its name, and cannot be written.

Nothing else can be written: no functions, no floats. A rotation by an angle
holds sines and cosines, and a direction stated by a vector holds a square
root, but these are not written: the rotation and the direction are written
as they were stated, and their matrices are made again when they are read.

The terms of a sum or a product are written in the order of their own
writing, so an expression is always written the same way.
"""

import json
import re
from typing import TypeAlias

import sympy as sp

#: What JSON holds.
Json: TypeAlias = "str | int | float | bool | list[Json] | dict[str, Json] | None"

_RATIONAL = re.compile(r"-?(0|[1-9][0-9]*)(/[1-9][0-9]*)?")


def written(expression: sp.Expr) -> Json:
    """``expression`` as JSON.

    Raises
    ------
    ValueError
        When ``expression`` holds a symbol that is neither real nor positive,
        or a ``Dummy``, a float, a function, or a power that is not a whole
        number or a half.
    """
    match expression:
        case sp.Rational():
            return number(expression)
        case sp.Symbol():
            return _symbol(expression)
        case _ if expression is sp.pi:
            return {"constant": "pi"}
        case sp.Add():
            return {"add": _terms(expression)}
        case sp.Mul():
            return {"mul": _terms(expression)}
        case sp.Pow():
            base, exponent = expression.args
            assert isinstance(base, sp.Expr), "the base of a power is an expression"
            if not (isinstance(exponent, sp.Rational) and exponent.q in (1, 2)):
                raise ValueError(f"{expression} cannot be written: only whole powers and square roots can")
            return {"power": [written(base), number(exponent)]}
        case _:
            raise ValueError(f"{expression} cannot be written: only sums, products, powers, rationals and pi can")


def read(json_expression: Json) -> sp.Expr:
    """The expression ``json_expression`` writes.

    Raises
    ------
    ValueError
        When ``json_expression`` is not an expression as :func:`written` writes one.
    """
    match json_expression:
        case str():
            return rational(json_expression)
        case {"real": str(name)} if len(json_expression) == 1:
            return sp.Symbol(name, real=True)
        case {"positive": str(name)} if len(json_expression) == 1:
            return sp.Symbol(name, positive=True)
        case {"constant": "pi"} if len(json_expression) == 1:
            return sp.pi
        case {"add": [*terms]} if len(json_expression) == 1:
            return sp.Add(*(read(term) for term in terms))
        case {"mul": [*terms]} if len(json_expression) == 1:
            return sp.Mul(*(read(term) for term in terms))
        case {"power": [base, str(exponent)]} if len(json_expression) == 1:
            power = rational(exponent)
            if power.q not in (1, 2):
                raise ValueError(f"{exponent} is not a whole number or a half, so is not a power that can be read")
            raised = sp.Pow(read(base), power)
            assert isinstance(raised, sp.Expr), "a power of an expression is an expression"
            return raised
        case _:
            raise ValueError(f"{json_expression!r} is not an expression")


def number(value: sp.Rational) -> str:
    """``value`` written exactly: ``"3"``, ``"-1/2"``."""
    return str(value.p) if value.q == 1 else f"{value.p}/{value.q}"


def rational(text: str) -> sp.Rational:
    """The rational ``text`` writes, as :func:`number` writes it.

    Raises
    ------
    ValueError
        When ``text`` is not a whole number or a fraction in lowest terms
        with a positive denominator.
    """
    if _RATIONAL.fullmatch(text) is None:
        raise ValueError(f"{text!r} is not a rational number, such as '3' or '-1/2'")
    value = sp.Rational(text)
    assert isinstance(value, sp.Rational), "a whole number or a fraction with a denominator is a rational"
    if number(value) != text:
        raise ValueError(f"{text!r} is not in lowest terms: it is {number(value)!r}")
    return value


def _symbol(symbol: sp.Symbol) -> Json:
    """``symbol`` by its sign, real or positive, and its name.

    Raises
    ------
    ValueError
        When ``symbol`` is not made again by its name and its sign: a
        ``Dummy``, or a symbol that is neither real nor positive.
    """
    if symbol == sp.Symbol(symbol.name, positive=True):
        return {"positive": symbol.name}
    if symbol == sp.Symbol(symbol.name, real=True):
        return {"real": symbol.name}
    raise ValueError(f"{symbol} cannot be written: only symbols made by name, real or positive, can")


def _terms(expression: sp.Expr) -> list[Json]:
    """The terms of a sum or a product, written, in the order of their writing."""
    terms = [written(term) for term in expression.args if isinstance(term, sp.Expr)]
    return sorted(terms, key=lambda term: json.dumps(term, sort_keys=True))
