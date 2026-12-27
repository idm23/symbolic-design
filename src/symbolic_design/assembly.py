"""Assemblies: solids placed relative to each other.

An assembly is a tree. It has coordinates of its own, ``x``, ``y`` and ``z``,
the coordinates everything in it is finally measured in, and each solid in it
is placed by an edge: a frame taking the solid's coordinates to its parent's,
the parent being the assembly or a solid placed before. A frame may use any
symbols: dimensions of the solid, of its parent or of any other part, and
later the angles and offsets of joints.

Nothing about a solid changes when it is placed: the assembly only relates
coordinates. :meth:`Assembly.frame` composes the edges from the assembly down
to a solid, and :meth:`Assembly.closed_inside` and :meth:`Assembly.open_inside` say
what being in the solid, and in its interior, is in the assembly's
coordinates, by substituting for the solid's own.
"""

from dataclasses import dataclass, field

import sympy as sp
from sympy.logic.boolalg import Boolean

from symbolic_design.solids.solid import Solid, as_frame, into_frame
from symbolic_design.substitution import substitute


@dataclass(frozen=True)
class Edge:
    """``child`` placed by ``frame`` in the coordinates of ``parent``."""

    parent: "Solid | Assembly"
    child: Solid
    frame: sp.ImmutableMatrix


@dataclass(frozen=True, eq=False)
class Assembly:
    """Solids placed by frames, each in the assembly's coordinates or a solid's placed before it."""

    name: str
    x: sp.Dummy = field(init=False)
    y: sp.Dummy = field(init=False)
    z: sp.Dummy = field(init=False)
    _edges: dict[Solid, Edge] = field(init=False, default_factory=dict, repr=False)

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
        """The edges, in the order the solids were placed."""
        return tuple(self._edges.values())

    @property
    def solids(self) -> tuple[Solid, ...]:
        """The solids, in the order they were placed."""
        return tuple(self._edges)

    def place(self, child: Solid, frame: sp.MatrixBase, on: Solid | None = None) -> None:
        """Place ``child`` by ``frame`` in the coordinates of ``on``, or of the assembly when ``on`` is not given.

        Raises
        ------
        ValueError
            When ``child`` is already placed, ``on`` is not, or ``frame`` is
            not a rigid frame (:func:`~symbolic_design.solids.solid.as_frame`).
        """
        if child in self._edges:
            raise ValueError(f"{child.name} is already placed in {self.name}")
        if on is not None and on not in self._edges:
            raise ValueError(f"place {on.name} in {self.name} before placing on it")
        self._edges[child] = Edge(self if on is None else on, child, as_frame(frame))

    def frame(self, solid: Solid) -> sp.ImmutableMatrix:
        """The frame taking ``solid``'s coordinates to the assembly's: the edges from the assembly down, composed.

        Raises
        ------
        ValueError
            When ``solid`` is not placed in the assembly.
        """
        edge = self._edge(solid)
        if isinstance(edge.parent, Assembly):
            return edge.frame
        return sp.ImmutableMatrix(self.frame(edge.parent) * edge.frame)

    def closed_inside(self, solid: Solid) -> Boolean:
        """The condition of being in ``solid``, in the assembly's coordinates.

        Raises
        ------
        ValueError
            When ``solid`` is not placed in the assembly.
        """
        return self._carried(solid.closed_inside, solid)

    def open_inside(self, solid: Solid) -> Boolean:
        """The condition of being in ``solid``'s interior, in the assembly's coordinates.

        Raises
        ------
        ValueError
            When ``solid`` is not placed in the assembly.
        """
        return self._carried(solid.open_inside, solid)

    def _carried(self, condition: Boolean, solid: Solid) -> Boolean:
        """``condition``, on ``solid``'s coordinates, in the assembly's: the assembly's coordinates put for the solid's.

        Raises
        ------
        ValueError
            When ``solid`` is not placed in the assembly.
        """
        local = into_frame(self.frame(solid), self.x, self.y, self.z)
        return substitute(condition, dict(zip((solid.x, solid.y, solid.z), local, strict=True)))

    def _edge(self, solid: Solid) -> Edge:
        """The edge placing ``solid``.

        Raises
        ------
        ValueError
            When ``solid`` is not placed in the assembly.
        """
        if solid not in self._edges:
            raise ValueError(f"{solid.name} is not placed in {self.name}")
        return self._edges[solid]
