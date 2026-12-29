"""Designs written as JSON and read back: regions, how they are placed and jointed, and how their symbols relate.

A design is everything about a link, or an assembly of links, that holds
whatever its sizes turn out to be (:class:`Design`): its regions, the frames
placing them, the joints moving them, and the relations among their symbols,
such as a groove's inner radius being the mount's radius less the pin's. No
symbol is given a value here, unless a relation gives it one; the values
are written apart (:mod:`~symbolic_design.serialization.values`), against
the design they are for.

What is written is what was stated. A frame is written as its translation and
the form its rotation was stated in, a turn about a direction or a turn onto
one, and a direction as the vector, axis or angles it was stated by; their
matrices are made again on reading, square roots, sines and all. Expressions
are exact (:mod:`~symbolic_design.serialization.expressions`).

Only what the package provides can be written: the primitives, combinations,
assemblies, the revolute and prismatic joints, and the frames, rotations and
directions above. A region or a joint of another kind satisfies the
protocols, but there is no knowing how to make it again, so it is refused.

Symbols are written by keys. A region or a joint is keyed by its name, and
its symbols by that and their own: ``pin.radius``, ``S.angle``; a region named
like one before it is keyed ``pin#2``. A symbol of no region or joint, which
the developer made, is a parameter of the design, keyed by its name. Reading
makes every region, joint and parameter afresh, so a design read twice is two
designs, sharing no symbols, as two links made by the same code are.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

import sympy as sp

from symbolic_design.assembly import Assembly
from symbolic_design.exact import Value
from symbolic_design.regions.region import Region
from symbolic_design.serialization.layout import laid_out
from symbolic_design.serialization.reading import Reader
from symbolic_design.serialization.writing import Writer


@dataclass(frozen=True, eq=False)
class Design:
    """A link's region, or an assembly, and the relations among its symbols: everything about it but its sizes.

    ``relations`` gives symbols, each a dimension of a region or a parameter,
    values in other symbols, as a substitution does
    (:func:`~symbolic_design.substitution.substitute`); a relation may give a
    symbol an exact value outright, such as a square root no rational size
    could be.
    """

    root: Region | Assembly
    relations: Mapping[sp.Symbol, Value] = field(default_factory=dict)


def dump_design(design: Design) -> str:
    """``design`` as JSON, the same text for the same design however its symbols were made.

    Raises
    ------
    TypeError
        When a region, joint, rotation or direction in it is of a kind the
        package does not provide.
    ValueError
        When a relation fixes a joint's variable, a frame or a relation uses
        a coordinate, a parameter is not known to be real, or an expression
        cannot be written exactly
        (:func:`~symbolic_design.serialization.expressions.written`).
    """
    return laid_out(Writer(design.root, design.relations).document())


def load_design(text: str) -> Design:
    """The design ``text`` writes, made afresh: regions, joints and parameters with symbols of their own.

    Raises
    ------
    ValueError
        When ``text`` is not a design as :func:`dump_design` writes one.
    """
    root, relations = Reader(text).design()
    return Design(root, relations)


def symbols(design: Design) -> dict[str, sp.Symbol]:
    """Every symbol of ``design`` by its key: its regions' dimensions, its joints' variables and its parameters.

    Raises
    ------
    TypeError, ValueError
        As :func:`dump_design` does.
    """
    return {key: symbol for symbol, key in Writer(design.root, design.relations).keys.items()}


def variables(design: Design) -> set[sp.Symbol]:
    """The variables of ``design``'s joints, which a pose gives values to, not a design's sizes.

    Raises
    ------
    TypeError, ValueError
        As :func:`dump_design` does.
    """
    return set(Writer(design.root, design.relations).variables)
