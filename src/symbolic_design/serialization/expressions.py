"""Exact expressions written as JSON, and read back, with nothing evaluated but arithmetic.

An expression is written as a tree of the operations it is built of, each a
JSON object naming one operation, its leaves numbers and symbols:

* a rational number, as a string: ``"3"``, ``"-1/2"``;
* a symbol, by its key in the file: ``{"symbol": "pin.radius"}``;
* pi: ``{"constant": "pi"}``;
* a sum or a product of any number of terms: ``{"add": [...]}``, ``{"mul": [...]}``;
* a power, whose exponent is a whole number or a half, so square roots
  and no other roots: ``{"power": [base, "1/2"]}``.

Nothing else can be written: no functions, no floats. A rotation by an angle
holds sines and cosines, and a direction stated by a vector holds a square
root, but these are not written: the rotation and the direction are written
as they were stated, and their matrices are made again when they are read.

The terms of a sum or a product are written in the order of their own
writing, so an expression is always written the same way, whatever order its
symbols were made in.
"""

import json
import re
from collections.abc import Mapping
from typing import TypeAlias

import sympy as sp

#: What JSON holds.
Json: TypeAlias = "str | int | float | bool | list[Json] | dict[str, Json] | None"

_RATIONAL = re.compile(r"-?(0|[1-9][0-9]*)(/[1-9][0-9]*)?")


def written(expression: sp.Expr, keys: Mapping[sp.Symbol, str]) -> Json:
    """``expression`` as JSON, each of its symbols written by its key in ``keys``.

    Raises
    ------
    ValueError
        When ``expression`` holds a symbol ``keys`` has no key for, a float,
        a function, or a power that is not a whole number or a half.
    """
    match expression:
        case sp.Rational():
            return number(expression)
        case sp.Symbol():
            if expression not in keys:
                raise ValueError(f"{expression} is not a symbol of the design")
            return {"symbol": keys[expression]}
        case _ if expression is sp.pi:
            return {"constant": "pi"}
        case sp.Add():
            return {"add": _terms(expression, keys)}
        case sp.Mul():
            return {"mul": _terms(expression, keys)}
        case sp.Pow():
            base, exponent = expression.args
            assert isinstance(base, sp.Expr), "the base of a power is an expression"
            if not (isinstance(exponent, sp.Rational) and exponent.q in (1, 2)):
                raise ValueError(f"{expression} cannot be written: only whole powers and square roots can")
            return {"power": [written(base, keys), number(exponent)]}
        case _:
            raise ValueError(f"{expression} cannot be written: only sums, products, powers, rationals and pi can")


def read(json_expression: Json, symbols: Mapping[str, sp.Symbol]) -> sp.Expr:
    """The expression ``json_expression`` writes, each symbol's key looked up in ``symbols``.

    Raises
    ------
    ValueError
        When ``json_expression`` is not an expression as
        :func:`written` writes one, or names a symbol ``symbols`` does not hold.
    """
    match json_expression:
        case str():
            return rational(json_expression)
        case {"symbol": str(key)} if len(json_expression) == 1:
            if key not in symbols:
                raise ValueError(f"no symbol of the design is {key!r}")
            return symbols[key]
        case {"constant": "pi"} if len(json_expression) == 1:
            return sp.pi
        case {"add": [*terms]} if len(json_expression) == 1:
            return sp.Add(*(read(term, symbols) for term in terms))
        case {"mul": [*terms]} if len(json_expression) == 1:
            return sp.Mul(*(read(term, symbols) for term in terms))
        case {"power": [base, str(exponent)]} if len(json_expression) == 1:
            power = rational(exponent)
            if power.q not in (1, 2):
                raise ValueError(f"{exponent} is not a whole number or a half, so is not a power that can be read")
            raised = sp.Pow(read(base, symbols), power)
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


def _terms(expression: sp.Expr, keys: Mapping[sp.Symbol, str]) -> list[Json]:
    """The terms of a sum or a product, written, in the order of their writing."""
    terms = [written(term, keys) for term in expression.args if isinstance(term, sp.Expr)]
    return sorted(terms, key=lambda term: json.dumps(term, sort_keys=True))
