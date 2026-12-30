"""Ids: what makes the symbols of a region or a joint its own, and lets them be made again.

A region or a joint makes symbols: a primitive its coordinates and
dimensions, a joint its variable. Each is a SymPy ``Symbol`` named by what
made it, what it is, and the maker's id, ``pin.radius#3f2a9c1e``, and is
real, or positive for a size. Two SymPy symbols of the same name and the same
sign are one symbol, so a region made again with its id, as one read back
from a file is, has the very symbols it had; and since every region and
joint is given an id of its own when it is made, no two share a symbol by
accident, even when they are named alike.

An id is the first group of a random UUID (version 4): eight hexadecimal
digits. Two ids alike only matter for two regions or joints that are also
named alike, whose symbols they would then share; among twenty named alike,
the chance of that is about one in twenty million.
"""

import re
import uuid

import sympy as sp

#: How many hexadecimal digits an id has: those of a UUID's first group.
ID_LENGTH = 8

_ID = re.compile(f"[0-9a-f]{{{ID_LENGTH}}}")


def new_id() -> str:
    """A new random id: the first group of a version 4 UUID, eight lowercase hexadecimal digits."""
    first, _, _ = str(uuid.uuid4()).partition("-")
    return first


def check_id(made_id: str) -> None:
    """Check that ``made_id`` is an id.

    Raises
    ------
    ValueError
        When it is not :data:`ID_LENGTH` lowercase hexadecimal digits.
    """
    if _ID.fullmatch(made_id) is None:
        raise ValueError(f"an id is {ID_LENGTH} lowercase hexadecimal digits, not {made_id!r}")


def owned(name: str, made_id: str, what: str, *, positive: bool) -> sp.Symbol:
    """The symbol for ``what`` of the region or joint named ``name`` with id ``made_id``: positive, or real."""
    label = f"{name}.{what}#{made_id}"
    return sp.Symbol(label, positive=True) if positive else sp.Symbol(label, real=True)
