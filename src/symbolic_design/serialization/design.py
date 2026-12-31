"""Designs written as JSON and read back: regions, how they are placed and jointed, and how their symbols relate.

A design is everything about a link, or an assembly of links, that holds
whatever its sizes turn out to be (:class:`Design`): its regions, the frames
placing them, the joints moving them, and the relations among their symbols,
such as a groove's inner radius being the mount's radius less the pin's. No
symbol is given a value here, unless a relation gives it one.

Each part writes itself (:mod:`~symbolic_design.serialization.serializable`):
the design writes its region or assembly, which writes the regions in it, and
its relations, each a pair of a symbol and its value in others,
``[{"positive": "pin.radius#3f2a9c1e"}, {"mul": ["1/3", {"positive": "mount"}]}]``.
Reading makes every region and joint again with the symbols it had, so the
design read back is the design written, symbol for symbol.

Only the kinds of region and joint the package provides can be read back.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Self

import sympy as sp

from symbolic_design.assembly import Assembly
from symbolic_design.exact import Value, as_expression
from symbolic_design.regions.combination import region_from_dict
from symbolic_design.regions.region import Region
from symbolic_design.serialization.expressions import Json, read, written

#: What a design file says it is, and the version of its layout.
FORMAT, VERSION = "symbolic-design design", 1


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

    def __post_init__(self) -> None:
        """Check the relations.

        Raises
        ------
        ValueError
            When a relation fixes a joint's variable, which a pose moves.
        """
        for symbol in self.relations:
            if symbol in self.variables:
                raise ValueError(f"{symbol} is a joint's variable, which a pose moves, so no relation can fix it")

    @property
    def variables(self) -> set[sp.Symbol]:
        """The variables of the design's joints, which a pose gives values to, not its sizes."""
        if not isinstance(self.root, Assembly):
            return set()
        return {variable for joint in self.root.joints for variable in joint.variables}

    def to_dict(self) -> dict[str, Json]:
        """The design as JSON: what it is, its region or assembly, and its relations in the order they were given.

        Raises
        ------
        ValueError
            When an expression in it cannot be written exactly
            (:func:`~symbolic_design.serialization.expressions.written`).
        """
        relations: list[Json] = [
            [written(symbol), written(as_expression(value))] for symbol, value in self.relations.items()
        ]
        return {"format": FORMAT, "version": VERSION, "root": self.root.to_dict(), "relations": relations}

    @classmethod
    def from_dict(cls, entry: Json) -> Self:
        """The design ``entry`` writes, each region and joint with the symbols it had.

        Raises
        ------
        ValueError
            When ``entry`` is not a design as :meth:`to_dict` writes one, or
            of another version, or holds a region or joint of a kind the
            package does not provide.
        """
        match entry:
            case {"format": str(format_name), "version": int(version), "root": root, "relations": [*relations]} if (
                len(entry) == 4
            ):
                if (format_name, version) != (FORMAT, VERSION):
                    raise ValueError(f"not a design of version {VERSION}: it says it is {format_name!r} {version}")
                read_root = Assembly.from_dict(root) if _is_assembly(root) else region_from_dict(root)
                return cls(read_root, dict(_relation(relation) for relation in relations))
            case _:
                raise ValueError("a design is an object of its format, version, root and relations")


def _is_assembly(root: Json) -> bool:
    """Whether ``root`` writes an assembly, not a region."""
    return isinstance(root, dict) and root.get("kind") == "assembly"


def _relation(relation: Json) -> tuple[sp.Symbol, sp.Expr]:
    """The symbol and the value ``relation`` writes.

    Raises
    ------
    ValueError
        When ``relation`` is not a pair of a symbol and an expression.
    """
    match relation:
        case [symbol, value]:
            related = read(symbol)
            if not isinstance(related, sp.Symbol):
                raise ValueError(f"a relation gives a symbol a value, not {related}")
            return related, read(value)
        case _:
            raise ValueError(f"{relation!r} is not a relation: a symbol and its value")
