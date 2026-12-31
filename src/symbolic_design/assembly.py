"""Assemblies: regions placed relative to each other.

An assembly is a tree. It has coordinates of its own, ``x``, ``y`` and ``z``,
the coordinates everything in it is finally measured in, and each region in it
is placed by an edge: a frame taking the region's coordinates to its parent's,
the parent being the assembly or a region placed before. A frame may use any
symbols: dimensions of the region, of its parent or of any other part.

An edge may carry a joint (:mod:`~symbolic_design.joints`), which moves the
region on its parent after the frame places it: a rigid motion in the joint's
own variables, such as a turn or a slide. Moving a region moves everything
placed on it. An edge with no joint welds the region where the frame puts it.

Nothing about a region changes when it is placed: the assembly only relates
coordinates. :meth:`Assembly.frame` composes the edges from the assembly down
to a region, each edge's frame followed by its joint's motion, and
:meth:`Assembly.closed_inside` and :meth:`Assembly.open_inside` say what
being in the region, and in its interior, is in the assembly's coordinates,
by substituting for the region's own.

An assembly is written as JSON with its edges in the order they were placed,
each with the region it places written inside it, and the region it is on
named by that region's id, which is why no two regions placed in an assembly
share an id: ``{"kind": "assembly", "name": ..., "id": ..., "edges":
[{"child": {...}, "on": "3f2a9c1e", "frame": {...}, "joint": {...}}]}``. An
edge on the assembly itself has no ``"on"``, and one with the identity frame,
or no joint, no ``"frame"`` or ``"joint"``.
"""

from dataclasses import dataclass, field
from typing import Self

import sympy as sp
from sympy.logic.boolalg import Boolean

from symbolic_design.frames import IDENTITY, Frame, as_frame, into_frame
from symbolic_design.ids import check_id, new_id, owned
from symbolic_design.joints import Joint, joint_from_dict
from symbolic_design.regions.combination import region_from_dict
from symbolic_design.regions.region import Region
from symbolic_design.serialization.expressions import Json
from symbolic_design.substitution import substitute


@dataclass(frozen=True)
class Edge:
    """``child`` placed by ``frame`` in the coordinates of ``parent``, then moved by ``joint``, or welded without."""

    parent: "Region | Assembly"
    child: Region
    frame: Frame
    joint: Joint | None = None

    @property
    def placement(self) -> sp.ImmutableMatrix:
        """The frame taking ``child``'s coordinates to ``parent``'s: ``frame``, then the joint's motion."""
        if self.joint is None:
            return self.frame.matrix
        return sp.ImmutableMatrix(self.frame.matrix * self.joint.motion)


@dataclass(frozen=True, eq=False)
class Assembly:
    """Regions placed by frames, and moved by joints, each in the assembly's coordinates or a region's placed before."""

    name: str
    id: str = field(default_factory=new_id)
    x: sp.Symbol = field(init=False)
    y: sp.Symbol = field(init=False)
    z: sp.Symbol = field(init=False)
    _edges: dict[Region, Edge] = field(init=False, default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        """Make the assembly's coordinates.

        Raises
        ------
        ValueError
            When the assembly has no name to label its coordinates with, or its id is not an id.
        """
        if not self.name:
            raise ValueError("an assembly needs a name to label its coordinates")
        check_id(self.id)
        for coordinate in ("x", "y", "z"):
            object.__setattr__(self, coordinate, owned(self.name, self.id, coordinate, positive=False))

    @property
    def edges(self) -> tuple[Edge, ...]:
        """The edges, in the order the regions were placed."""
        return tuple(self._edges.values())

    @property
    def regions(self) -> tuple[Region, ...]:
        """The regions, in the order they were placed."""
        return tuple(self._edges)

    @property
    def joints(self) -> tuple[Joint, ...]:
        """The joints, in the order the regions they move were placed."""
        return tuple(edge.joint for edge in self._edges.values() if edge.joint is not None)

    def place(self, child: Region, frame: Frame, on: Region | None = None, *, joint: Joint | None = None) -> None:
        """Place ``child`` by ``frame`` in the coordinates of ``on``, or of the assembly when ``on`` is not given.

        With a ``joint``, ``child`` then moves by it, in the coordinates ``frame`` sets up; without one it is welded.

        Raises
        ------
        ValueError
            When ``child`` is already placed, or another region with its id
            is, ``on`` is not placed, ``joint`` already moves another region,
            or the joint's motion is not a rigid frame
            (:func:`~symbolic_design.frames.as_frame`).
        """
        if child in self._edges:
            raise ValueError(f"{child.name} is already placed in {self.name}")
        if any(region.id == child.id for region in self._edges):
            raise ValueError(f"a region with {child.name}'s id, {child.id}, is already placed in {self.name}")
        if on is not None and on not in self._edges:
            raise ValueError(f"place {on.name} in {self.name} before placing on it")
        if joint is not None:
            if joint in self.joints:
                raise ValueError(f"{joint.name} already moves a region of {self.name}")
            as_frame(joint.motion)
        self._edges[child] = Edge(self if on is None else on, child, frame, joint)

    def to_dict(self) -> dict[str, Json]:
        """The assembly, and its edges in the order they were placed, each with its region written inside it."""
        edges: list[Json] = [_written(edge) for edge in self.edges]
        return {"kind": "assembly", "name": self.name, "id": self.id, "edges": edges}

    @classmethod
    def from_dict(cls, entry: Json) -> Self:
        """The assembly ``entry`` writes, its regions placed again by their edges, with the symbols they had.

        Raises
        ------
        ValueError
            When ``entry`` is not an assembly as :meth:`to_dict` writes one,
            or an edge is on a region not placed before it, or a region or
            joint is of a kind the package does not provide.
        """
        match entry:
            case {"kind": "assembly", "name": str(name), "id": str(made_id), "edges": [*edges]} if len(entry) == 4:
                assembly = cls(name, made_id)
                for edge in edges:
                    _place(assembly, edge)
                return assembly
            case _:
                raise ValueError(f"{entry!r} is not an assembly: its kind, name, id and edges")

    def frame(self, region: Region) -> sp.ImmutableMatrix:
        """The frame taking ``region``'s coordinates to the assembly's: the edges' placements from the assembly down.

        Raises
        ------
        ValueError
            When ``region`` is not placed in the assembly.
        """
        edge = self._edge(region)
        if isinstance(edge.parent, Assembly):
            return edge.placement
        return sp.ImmutableMatrix(self.frame(edge.parent) * edge.placement)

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


def _written(edge: Edge) -> dict[str, Json]:
    """``edge`` as JSON: its region, the id of the region it is on, its frame and its joint, each if it has one."""
    written: dict[str, Json] = {"child": edge.child.to_dict()}
    if not isinstance(edge.parent, Assembly):
        written["on"] = edge.parent.id
    if edge.frame != IDENTITY:
        written["frame"] = edge.frame.to_dict()
    if edge.joint is not None:
        written["joint"] = edge.joint.to_dict()
    return written


def _place(assembly: Assembly, edge: Json) -> None:
    """Place in ``assembly`` the region ``edge`` writes, as it writes.

    Raises
    ------
    ValueError
        When ``edge`` is not an edge as :func:`_written` writes one, or is on
        a region not placed in ``assembly`` before it.
    """
    match edge:
        case {"child": child, **rest} if set(rest) <= {"on", "frame", "joint"}:
            placed = {region.id: region for region in assembly.regions}
            match rest.get("on"):
                case None:
                    on = None
                case str(parent) if parent in placed:
                    on = placed[parent]
                case parent:
                    raise ValueError(f"an edge is on {parent!r}, which is no region placed before it")
            frame = Frame.from_dict(rest["frame"]) if "frame" in rest else IDENTITY
            joint = joint_from_dict(rest["joint"]) if "joint" in rest else None
            assembly.place(region_from_dict(child), frame, on, joint=joint)
        case _:
            raise ValueError(f"{edge!r} is not an edge: a child, and what it is on, its frame and its joint if any")
