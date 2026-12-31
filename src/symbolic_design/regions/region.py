"""What every region provides.

A region is a set of points of space, all of it volume: a block, a ball, the
part of a plate a hole leaves. It need not be bounded; a half-space, or all
that a camera can see, is a region too. A region is described in coordinates
of its own, ``x``, ``y`` and ``z``: symbols that belong to the region, as its
dimensions do, and that range over all points rather than taking a value.
What the region is, is the condition on its coordinates of being inside it,
and it carries a second condition, of being in its interior, so that its
boundary can be told from the rest.

A region has no placement of its own. Where one region sits relative to
another is a relation between their coordinates, held by whatever relates
them (an assembly, a combination of regions): a frame
(:mod:`~symbolic_design.frames`), the rigid motion taking the region's
coordinates to the coordinates it is placed in.

A region writes itself as JSON, and is made again from what it wrote
(:mod:`~symbolic_design.serialization.serializable`), with the symbols it had.
"""

from typing import Protocol

import sympy as sp
from sympy.logic.boolalg import Boolean

from symbolic_design.serialization.serializable import JsonSerializable


class Region(JsonSerializable, Protocol):
    """A region of space, described in coordinates of its own."""

    @property
    def name(self) -> str:
        """A label for reading, not an identity: two regions named alike are two regions."""
        ...

    @property
    def id(self) -> str:
        """What makes the region's symbols its own (:mod:`~symbolic_design.ids`), and names it in an assembly."""
        ...

    @property
    def x(self) -> sp.Symbol:
        """The region's own first coordinate."""
        ...

    @property
    def y(self) -> sp.Symbol:
        """The region's own second coordinate."""
        ...

    @property
    def z(self) -> sp.Symbol:
        """The region's own third coordinate."""
        ...

    @property
    def closed_inside(self) -> Boolean:
        """The condition, on the region's coordinates and dimensions, of being in the region, boundary included.

        It is built of non-strict polynomial inequalities with ``And`` and
        ``Or``. Substituting values for the coordinates asks about one point;
        substituting expressions in another region's coordinates places this
        region among that one's.

        It may hold on a few points of no volume beyond the region, but never
        fails inside it; a primitive's is exact, and so is a union's of exact
        regions (:mod:`~symbolic_design.regions.combination`).
        """
        ...

    @property
    def open_inside(self) -> Boolean:
        """The condition of being in the region's interior: in the region, and not on its boundary.

        It is built of strict polynomial inequalities with ``And`` and
        ``Or``. Questions about regions that touch are asked of their
        interiors: two regions interfere when their interiors meet, and only
        touch when they meet and their interiors do not.

        It may leave out a few points of no volume from the interior, but
        never holds outside it; a primitive's is exact, and so are an
        intersection's and a difference's of exact regions.
        """
        ...
