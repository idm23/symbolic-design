"""What anything written as JSON provides: a dictionary of itself, and a way to be made again from one.

Each kind of thing writes itself, and reads itself back, with nothing beside
it: no table of keys, no reader holding what was read before. A region
writes the regions it combines inside itself; an assembly writes its edges,
each with the region it places, and names the region an edge is on by its
id. Symbols write themselves by their names
(:mod:`~symbolic_design.serialization.expressions`), and the symbols a
region or a joint makes are named by its id (:mod:`~symbolic_design.ids`),
so a region made again from its dictionary has the very symbols it had.

Something of one kind of several, a region or a rotation, writes which kind
it is as ``"kind"``, so that it can be read without knowing its kind
beforehand. Only the kinds the package provides are read that way: each
module that provides kinds reads them (such as
:func:`~symbolic_design.regions.combination.region_from_dict`), and a kind
of one's own is read by its own ``from_dict``.
"""

from collections.abc import Mapping
from typing import Protocol, Self, TypeVar

from symbolic_design.serialization.expressions import Json


class JsonSerializable(Protocol):
    """Anything written as JSON and read back."""

    def to_dict(self) -> dict[str, Json]:
        """This, as a JSON object.

        Raises
        ------
        ValueError
            When it holds something that cannot be written exactly
            (:func:`~symbolic_design.serialization.expressions.written`).
        """
        ...

    @classmethod
    def from_dict(cls, entry: Json) -> Self:
        """What ``entry``, a JSON object :meth:`to_dict` wrote, writes.

        Raises
        ------
        ValueError
            When ``entry`` is not one :meth:`to_dict` writes.
        """
        ...


#: Something written as JSON, of one kind of several.
Kind = TypeVar("Kind", bound=JsonSerializable)


def from_kind(entry: Json, kinds: Mapping[str, type[Kind]], what: str) -> Kind:
    """What ``entry`` writes, read by the kind in ``kinds`` it names as its ``"kind"``.

    Raises
    ------
    ValueError
        When ``entry`` names no kind in ``kinds``, or is not one that kind writes.
    """
    match entry:
        case {"kind": str(kind)} if kind in kinds:
            return kinds[kind].from_dict(entry)
        case _:
            raise ValueError(f"{entry!r} is not {what}: its kind is none of {', '.join(kinds)}")
