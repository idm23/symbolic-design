"""Values written as JSON, against the design they are for: a rational size for symbols the design leaves free.

A design (:mod:`~symbolic_design.serialization.design`) holds everything
that is so whatever its sizes are; its values say what the sizes are, one
rational number for each symbol given one, by the symbol's name:
``{"pin.radius#3f2a9c1e": "1/2", "mount": "3"}``. Any symbol may be left
without a value, and kept symbolic.

Values are rational, and only rational: a rational is written exactly as a
fraction, and deciding anything about rationals is instant. A size that is
not rational, such as the length between two points, is not a value of the
design's but a relation in it, and a value is never rounded to a rational
to fit. Nor is a pose written: a joint's variables are not sizes.

Values only mean something against their design, so they name it, by a
digest of its writing, and reading them against any other design is refused.
A name is looked up among the design's symbols, which say whether it is
positive, and so are the values of any design read back: its symbols are
made again by their names.
"""

import hashlib
import json
from collections.abc import Mapping

import sympy as sp

from symbolic_design.assembly import Assembly
from symbolic_design.exact import Value, as_expression
from symbolic_design.regions.combination import Combination
from symbolic_design.regions.region import Region
from symbolic_design.serialization.design import Design
from symbolic_design.serialization.expressions import Json, number, rational, read
from symbolic_design.serialization.layout import laid_out

#: What a values file says it is, and the version of its layout.
FORMAT, VERSION = "symbolic-design values", 1


def dump_values(design: Design, values: Mapping[sp.Symbol, Value]) -> str:
    """``values`` as JSON, for ``design``: each a rational, by its symbol's name, the design named by its digest.

    Raises
    ------
    ValueError
        When a symbol is not one of ``design``'s, is a joint's variable, or
        is related to others in the design, or its value is not a rational,
        or not positive for a symbol that must be.
        When ``design`` cannot be written
        (:meth:`~symbolic_design.serialization.design.Design.to_dict`).
    """
    named = _named_symbols(design)
    written: dict[str, Json] = {}
    for symbol, value in values.items():
        if named.get(symbol.name) != symbol:
            raise ValueError(f"{symbol} is not a symbol of the design")
        written[symbol.name] = number(_checked(design, symbol, as_expression(value)))
    document: dict[str, Json] = {"format": FORMAT, "version": VERSION, "design": digest(design), "values": written}
    return laid_out(document)


def load_values(text: str, design: Design) -> dict[sp.Symbol, sp.Rational]:
    """The values ``text`` writes, for the symbols of ``design``, which must be the design they were written for.

    Raises
    ------
    ValueError
        When ``text`` is not values as :func:`dump_values` writes them, or
        is for another design, or a value is one :func:`dump_values` refuses,
        or ``design`` cannot be written
        (:meth:`~symbolic_design.serialization.design.Design.to_dict`).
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
    named = _named_symbols(design)
    values: dict[sp.Symbol, sp.Rational] = {}
    for name, value in written.items():
        if name not in named:
            raise ValueError(f"no symbol of the design is named {name!r}")
        if not isinstance(value, str):
            raise ValueError(f"the value of {name} is written as a string, not {value!r}")
        symbol = named[name]
        values[symbol] = _checked(design, symbol, rational(value))
    return values


def digest(design: Design) -> str:
    """The SHA-256 digest of ``design``'s writing, which names it.

    Raises
    ------
    ValueError
        When ``design`` cannot be written
        (:meth:`~symbolic_design.serialization.design.Design.to_dict`).
    """
    return hashlib.sha256(laid_out(design.to_dict()).encode()).hexdigest()


def _checked(design: Design, symbol: sp.Symbol, value: sp.Expr) -> sp.Rational:
    """``value``, a value ``design`` lets ``symbol`` have.

    Raises
    ------
    ValueError
        When ``symbol`` is a joint's variable or related to others, or
        ``value`` is not a rational, or is not positive and ``symbol`` must be.
    """
    if symbol in design.variables:
        raise ValueError(f"{symbol} is a joint's variable: a pose gives it values, not the design's sizes")
    if symbol in design.relations:
        raise ValueError(f"{symbol} is related to others in the design, so has no value of its own")
    if not isinstance(value, sp.Rational):
        raise ValueError(f"{symbol} is {value}, which is not rational: relate it in the design instead")
    if symbol.is_positive and value <= 0:
        raise ValueError(f"{symbol} is positive, so it cannot be {value}")
    return value


def _named_symbols(design: Design) -> dict[str, sp.Symbol]:
    """Every symbol of ``design`` but its regions' coordinates (:func:`_symbols`), by its name."""
    return {symbol.name: symbol for symbol in _symbols(design)}


def _symbols(design: Design) -> set[sp.Symbol]:
    """Every symbol of ``design`` but its regions' coordinates: those its regions make, its joints' variables, and
    every other symbol its writing names, the parameters its frames and relations are stated in.

    Each is found without making a frame's matrix, which may take simplifying.
    """
    root = design.root
    made = set().union(*(_made(region) for region in root.regions)) if isinstance(root, Assembly) else _made(root)
    return made | design.variables | _named(design.to_dict())


def _made(region: Region) -> set[sp.Symbol]:
    """The symbols ``region`` makes, and the regions it combines, but their coordinates."""
    if isinstance(region, Combination):
        return _made(region.first) | _made(region.second)
    made = region.closed_inside.free_symbols - {region.x, region.y, region.z}
    return {symbol for symbol in made if isinstance(symbol, sp.Symbol)}


def _named(entry: Json) -> set[sp.Symbol]:
    """Every symbol written in ``entry``, wherever it is."""
    match entry:
        case {"real": str()} | {"positive": str()} if len(entry) == 1:
            symbol = read(entry)
            assert isinstance(symbol, sp.Symbol), "a symbol written is read as a symbol"
            return {symbol}
        case dict():
            return set().union(*(_named(value) for value in entry.values()))
        case list():
            return set().union(*(_named(value) for value in entry))
        case _:
            return set()
