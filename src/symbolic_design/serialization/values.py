"""Values written as JSON, against the design they are for: a rational size for symbols the design leaves free.

A design (:mod:`~symbolic_design.serialization.design`) holds everything
that is so whatever its sizes are; its values say what the sizes are, one
rational number for each symbol given one, by the symbol's key in the design:
``{"pin.radius": "1/2"}``. Any symbol may be left without a value, and kept
symbolic.

Values are rational, and only rational: a rational is written exactly as a
fraction, and deciding anything about rationals is instant. A size that is
not rational, such as the length between two points, is not a value of the
design's but a relation in it, and a value is never rounded to a rational
to fit. Nor is a pose written: a joint's variables are not sizes.

Values only mean something against their design, so they name it, by a
digest of its writing, and reading them against any other design is refused.
"""

import hashlib
import json
from collections.abc import Mapping

import sympy as sp

from symbolic_design.exact import Value, as_expression
from symbolic_design.serialization.design import Design, dump_design, symbols, variables
from symbolic_design.serialization.expressions import Json, number, rational
from symbolic_design.serialization.layout import laid_out

#: What a values file says it is, and the version of its layout.
FORMAT, VERSION = "symbolic-design values", 1


def dump_values(design: Design, values: Mapping[sp.Symbol, Value]) -> str:
    """``values`` as JSON, for ``design``: each a rational, keyed by its symbol's key, the design named by its digest.

    Raises
    ------
    ValueError
        When a symbol is not one of ``design``'s, is a joint's variable, or
        is related to others in the design, or its value is not a rational,
        or not positive for a symbol that must be.
    TypeError
        When ``design`` cannot be written
        (:func:`~symbolic_design.serialization.design.dump_design`).
    """
    keys = {symbol: key for key, symbol in symbols(design).items()}
    checker = _Checker(design)
    written: dict[str, Json] = {}
    for symbol, value in values.items():
        if symbol not in keys:
            raise ValueError(f"{symbol} is not a symbol of the design")
        written[keys[symbol]] = number(checker.checked(symbol, as_expression(value)))
    document: dict[str, Json] = {"format": FORMAT, "version": VERSION, "design": digest(design), "values": written}
    return laid_out(document)


def load_values(text: str, design: Design) -> dict[sp.Symbol, sp.Rational]:
    """The values ``text`` writes, for the symbols of ``design``, which must be the design they were written for.

    Raises
    ------
    ValueError
        When ``text`` is not values as :func:`dump_values` writes them, or
        is for another design, or a value is one :func:`dump_values` refuses.
    TypeError
        When ``design`` cannot be written
        (:func:`~symbolic_design.serialization.design.dump_design`).
    """
    document: Json = json.loads(text)
    if not isinstance(document, dict):
        raise ValueError("values are written as an object")
    if (document.get("format"), document.get("version")) != (FORMAT, VERSION):
        raise ValueError(f"not values of version {VERSION}: they say they are {document.get('format')!r}")
    if document.get("design") != digest(design):
        raise ValueError("these values are for another design")
    written = document.get("values")
    if not isinstance(written, dict):
        raise ValueError("the values are written as an object")
    keyed = symbols(design)
    checker = _Checker(design)
    values: dict[sp.Symbol, sp.Rational] = {}
    for key, value in written.items():
        if key not in keyed:
            raise ValueError(f"no symbol of the design is {key!r}")
        if not isinstance(value, str):
            raise ValueError(f"the value of {key} is written as a string, not {value!r}")
        values[keyed[key]] = checker.checked(keyed[key], rational(value))
    return values


def digest(design: Design) -> str:
    """The SHA-256 digest of ``design``'s writing, which names it.

    Raises
    ------
    TypeError, ValueError
        When ``design`` cannot be written
        (:func:`~symbolic_design.serialization.design.dump_design`).
    """
    return hashlib.sha256(dump_design(design).encode()).hexdigest()


class _Checker:
    """What a design allows a value for."""

    def __init__(self, design: Design) -> None:
        """Note ``design``'s joint variables and related symbols, which have no values of their own."""
        self.variables = variables(design)
        self.related = set(design.relations)

    def checked(self, symbol: sp.Symbol, value: sp.Expr) -> sp.Rational:
        """``value``, a value ``symbol`` may have.

        Raises
        ------
        ValueError
            When ``symbol`` is a joint's variable or related to others, or
            ``value`` is not a rational, or is not positive and ``symbol`` must be.
        """
        if symbol in self.variables:
            raise ValueError(f"{symbol} is a joint's variable: a pose gives it values, not the design's sizes")
        if symbol in self.related:
            raise ValueError(f"{symbol} is related to others in the design, so has no value of its own")
        if not isinstance(value, sp.Rational):
            raise ValueError(f"{symbol} is {value}, which is not rational: relate it in the design instead")
        if symbol.is_positive and value <= 0:
            raise ValueError(f"{symbol} is positive, so it cannot be {value}")
        return value
