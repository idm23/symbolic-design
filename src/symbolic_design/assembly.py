"""Assemblies: regions placed relative to each other.

An assembly is a tree. It has coordinates of its own, ``x``, ``y`` and ``z``,
the coordinates everything in it is finally measured in, and each region in it
is placed by an edge: a frame taking the region's coordinates to its parent's,
the parent being the assembly or a region placed before. A frame may use any
symbols: dimensions of the region, of its parent or of any other part, and
later the angles and offsets of joints.

Nothing about a region changes when it is placed: the assembly only relates
coordinates. :meth:`Assembly.frame` composes the edges from the assembly down
to a region, and :meth:`Assembly.closed_inside` and :meth:`Assembly.open_inside` say
what being in the region, and in its interior, is in the assembly's
coordinates, by substituting for the region's own.
"""

from dataclasses import dataclass, field

import sympy as sp
from sympy.logic.boolalg import Boolean

from symbolic_design.regions.region import Region, as_frame, into_frame
from symbolic_design.substitution import substitute


@dataclass(frozen=True)
class Edge:
    """``child`` placed by ``frame`` in the coordinates of ``parent``."""

    parent: "Region | Assembly"
    child: Region
    frame: sp.ImmutableMatrix


@dataclass(frozen=True, eq=False)
class Assembly:
    """Regions placed by frames, each in the assembly's coordinates or a region's placed before it."""

    name: str
    x: sp.Dummy = field(init=False)
    y: sp.Dummy = field(init=False)
    z: sp.Dummy = field(init=False)
    _edges: dict[Region, Edge] = field(init=False, default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        """Make the assembly's coordinates.

        Raises
        ------
        ValueError
            When the assembly has no name to label its coordinates with.
        """
        if not self.name:
            raise ValueError("an assembly needs a name to label its coordinates")
        for coordinate in ("x", "y", "z"):
            object.__setattr__(self, coordinate, sp.Dummy(f"{self.name}.{coordinate}", real=True))

    @property
    def edges(self) -> tuple[Edge, ...]:
        """The edges, in the order the regions were placed."""
        return tuple(self._edges.values())

    @property
    def regions(self) -> tuple[Region, ...]:
        """The regions, in the order they were placed."""
        return tuple(self._edges)

    def place(self, child: Region, frame: sp.MatrixBase, on: Region | None = None) -> None:
        """Place ``child`` by ``frame`` in the coordinates of ``on``, or of the assembly when ``on`` is not given.

        Raises
        ------
        ValueError
            When ``child`` is already placed, ``on`` is not, or ``frame`` is
            not a rigid frame (:func:`~symbolic_design.regions.region.as_frame`).
        """
        if child in self._edges:
            raise ValueError(f"{child.name} is already placed in {self.name}")
        if on is not None and on not in self._edges:
            raise ValueError(f"place {on.name} in {self.name} before placing on it")
        self._edges[child] = Edge(self if on is None else on, child, as_frame(frame))

    def frame(self, region: Region) -> sp.ImmutableMatrix:
        """The frame taking ``region``'s coordinates to the assembly's: the edges from the assembly down, composed.

        Raises
        ------
        ValueError
            When ``region`` is not placed in the assembly.
        """
        edge = self._edge(region)
        if isinstance(edge.parent, Assembly):
            return edge.frame
        return sp.ImmutableMatrix(self.frame(edge.parent) * edge.frame)

    def closed_inside(self, region: Region) -> Boolean:
        """The condition of being in ``region``, in the assembly's coordinates.

        Raises
        ------
        ValueError
            When ``region`` is not placed in the assembly.
        """
        return self._carried(region.closed_inside, region)

    def open_inside(self, region: Region) -> Boolean:
        """The condition of being in ``region``'s interior, in the assembly's coordinates.

        Raises
        ------
        ValueError
            When ``region`` is not placed in the assembly.
        """
        return self._carried(region.open_inside, region)

    def _carried(self, condition: Boolean, region: Region) -> Boolean:
        """``condition``, on ``region``'s coordinates, in the assembly's: the assembly's coordinates put for its own.

        Raises
        ------
        ValueError
            When ``region`` is not placed in the assembly.
        """
        local = into_frame(self.frame(region), self.x, self.y, self.z)
        return substitute(condition, dict(zip((region.x, region.y, region.z), local, strict=True)))

    def _edge(self, region: Region) -> Edge:
        """The edge placing ``region``.

        Raises
        ------
        ValueError
            When ``region`` is not placed in the assembly.
        """
        if region not in self._edges:
            raise ValueError(f"{region.name} is not placed in {self.name}")
        return self._edges[region]
