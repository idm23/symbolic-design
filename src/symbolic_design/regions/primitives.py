"""Primitive regions, each with coordinates of its own: boxes, spheres, cylinders, frustums, half-spaces, nothing.

A primitive is never given its sizes. It makes a symbol for each, positive
and its own (:mod:`~symbolic_design.ids`), so every primitive is a genuine
box, sphere, cylinder or frustum whatever its sizes turn out to be, and no
two primitives share a dimension by accident. Sizes are given later, by
substituting values or relations for these symbols
(:func:`~symbolic_design.substitution.substitute`). A half-space has no
sizes at all, and neither has the empty region.

A primitive likewise makes its own coordinates ``x``, ``y`` and ``z``, real
symbols, and says what it is by the condition on them of being inside it
(``closed_inside``).

The name is a label for reading; what makes a primitive's symbols its own
is its id. A dimension prints as ``pin.radius#3f2a9c1e``, and two
primitives named alike are still two primitives. A primitive made again
with the same name and id, as one read back from a file is, has the same
symbols.

Every primitive is laid about the origin of its own coordinates: a box spans
``-width / 2`` to ``width / 2`` along x, and likewise its depth along y and
its height along z; a sphere is centred on the origin; a cylinder or a
frustum runs along the z axis from ``-length / 2`` to ``length / 2``; a
half-space is everything on or below the plane ``z = 0``; the empty region is
nowhere, and is where a union of many regions starts. Where a primitive
sits among other regions is not the primitive's business.

A primitive is written as JSON by its kind, name and id, which make all its
symbols again: ``{"kind": "cylinder", "name": "pin", "id": "3f2a9c1e"}``.

A primitive is closed: the points on its boundary are in it. Being inside is
a conjunction of polynomial inequalities in the coordinates and the
dimensions, with no absolute values or square roots, so that the exact
methods that decide such conditions can work on it. Being in its interior is
the same conjunction with every inequality strict.
"""

from dataclasses import dataclass, field
from typing import Self, TypeAlias

import sympy as sp
from sympy.logic.boolalg import Boolean

from symbolic_design.ids import check_id, new_id, owned
from symbolic_design.serialization.expressions import Json


@dataclass(frozen=True, eq=False)
class Box:
    """The closed box of ``width``, ``depth`` and ``height`` about its origin, its faces parallel to its axes."""

    name: str
    id: str = field(default_factory=new_id)
    x: sp.Symbol = field(init=False)
    y: sp.Symbol = field(init=False)
    z: sp.Symbol = field(init=False)
    width: sp.Symbol = field(init=False)
    depth: sp.Symbol = field(init=False)
    height: sp.Symbol = field(init=False)

    def __post_init__(self) -> None:
        """Make the box's coordinates and dimensions."""
        _make(self, "width", "depth", "height")

    @property
    def closed_inside(self) -> Boolean:
        """Within half the width, depth and height of the centre, along each axis."""
        return sp.And(_centred(self.x, self.width), _centred(self.y, self.depth), _centred(self.z, self.height))

    @property
    def open_inside(self) -> Boolean:
        """Strictly within half the width, depth and height of the centre: off every face."""
        return _strict(self.closed_inside)

    def to_dict(self) -> dict[str, Json]:
        """The box's kind, name and id: ``{"kind": "box", "name": ..., "id": ...}``."""
        return _written("box", self)

    @classmethod
    def from_dict(cls, entry: Json) -> Self:
        """The box ``entry`` writes, with the symbols it had.

        Raises
        ------
        ValueError
            When ``entry`` is not a box as :meth:`to_dict` writes one.
        """
        return cls(*_named("box", entry))


@dataclass(frozen=True, eq=False)
class Sphere:
    """The closed ball of ``radius`` about its origin."""

    name: str
    id: str = field(default_factory=new_id)
    x: sp.Symbol = field(init=False)
    y: sp.Symbol = field(init=False)
    z: sp.Symbol = field(init=False)
    radius: sp.Symbol = field(init=False)

    def __post_init__(self) -> None:
        """Make the sphere's coordinates and dimension."""
        _make(self, "radius")

    @property
    def closed_inside(self) -> Boolean:
        """No further than the radius from the centre."""
        return sp.Le(self.x**2 + self.y**2 + self.z**2, self.radius**2)

    @property
    def open_inside(self) -> Boolean:
        """Nearer than the radius to the centre: off the sphere's surface."""
        return _strict(self.closed_inside)

    def to_dict(self) -> dict[str, Json]:
        """The sphere's kind, name and id: ``{"kind": "sphere", "name": ..., "id": ...}``."""
        return _written("sphere", self)

    @classmethod
    def from_dict(cls, entry: Json) -> Self:
        """The sphere ``entry`` writes, with the symbols it had.

        Raises
        ------
        ValueError
            When ``entry`` is not a sphere as :meth:`to_dict` writes one.
        """
        return cls(*_named("sphere", entry))


@dataclass(frozen=True, eq=False)
class Cylinder:
    """The closed cylinder of ``radius`` and ``length`` about its z axis, centred on its origin."""

    name: str
    id: str = field(default_factory=new_id)
    x: sp.Symbol = field(init=False)
    y: sp.Symbol = field(init=False)
    z: sp.Symbol = field(init=False)
    radius: sp.Symbol = field(init=False)
    length: sp.Symbol = field(init=False)

    def __post_init__(self) -> None:
        """Make the cylinder's coordinates and dimensions."""
        _make(self, "radius", "length")

    @property
    def closed_inside(self) -> Boolean:
        """Within the radius of the axis, and half the length of the centre along it."""
        return sp.And(sp.Le(self.x**2 + self.y**2, self.radius**2), _centred(self.z, self.length))

    @property
    def open_inside(self) -> Boolean:
        """Strictly within the radius of the axis and half the length of the centre: off the side and both ends."""
        return _strict(self.closed_inside)

    def to_dict(self) -> dict[str, Json]:
        """The cylinder's kind, name and id: ``{"kind": "cylinder", "name": ..., "id": ...}``."""
        return _written("cylinder", self)

    @classmethod
    def from_dict(cls, entry: Json) -> Self:
        """The cylinder ``entry`` writes, with the symbols it had.

        Raises
        ------
        ValueError
            When ``entry`` is not a cylinder as :meth:`to_dict` writes one.
        """
        return cls(*_named("cylinder", entry))


@dataclass(frozen=True, eq=False)
class Frustum:
    """The closed truncated cone about its z axis: ``bottom_radius`` at its lower end, ``top_radius`` at its upper.

    Both radii are positive, so a frustum has two flat ends and no apex; with
    the radii equal it is a cylinder.
    """

    name: str
    id: str = field(default_factory=new_id)
    x: sp.Symbol = field(init=False)
    y: sp.Symbol = field(init=False)
    z: sp.Symbol = field(init=False)
    bottom_radius: sp.Symbol = field(init=False)
    top_radius: sp.Symbol = field(init=False)
    length: sp.Symbol = field(init=False)

    def __post_init__(self) -> None:
        """Make the frustum's coordinates and dimensions."""
        _make(self, "bottom_radius", "top_radius", "length")

    @property
    def closed_inside(self) -> Boolean:
        """Within the radius at its height, which runs straight from the bottom radius to the top, and between the ends.

        The radius at height ``z`` mixes the two, each weighted by how far ``z`` is from the other end:
        ``(bottom (length / 2 - z) + top (length / 2 + z)) / length``. Between the ends it is positive, so the
        distance from the axis is within it exactly when the squares are, and multiplying both through by
        ``length**2`` clears the division. At an end the mix is that end's radius alone.
        """
        half = self.length / 2
        radius = self.bottom_radius * (half - self.z) + self.top_radius * (half + self.z)
        return sp.And(sp.Le(self.length**2 * (self.x**2 + self.y**2), radius**2), _centred(self.z, self.length))

    @property
    def open_inside(self) -> Boolean:
        """Strictly within the radius at its height and half the length of the centre: off the side and both ends."""
        return _strict(self.closed_inside)

    def to_dict(self) -> dict[str, Json]:
        """The frustum's kind, name and id: ``{"kind": "frustum", "name": ..., "id": ...}``."""
        return _written("frustum", self)

    @classmethod
    def from_dict(cls, entry: Json) -> Self:
        """The frustum ``entry`` writes, with the symbols it had.

        Raises
        ------
        ValueError
            When ``entry`` is not a frustum as :meth:`to_dict` writes one.
        """
        return cls(*_named("frustum", entry))


@dataclass(frozen=True, eq=False)
class HalfSpace:
    """Every point on or below the plane ``z = 0``: unbounded, and with no dimensions.

    Placed by a frame, it is everything on one side of any plane, and cutting a
    region with it, or keeping what the two share, cuts the region flat.
    """

    name: str
    id: str = field(default_factory=new_id)
    x: sp.Symbol = field(init=False)
    y: sp.Symbol = field(init=False)
    z: sp.Symbol = field(init=False)

    def __post_init__(self) -> None:
        """Make the half-space's coordinates."""
        _make(self)

    @property
    def closed_inside(self) -> Boolean:
        """On or below the plane."""
        return sp.Le(self.z, 0)

    @property
    def open_inside(self) -> Boolean:
        """Below the plane: off it."""
        return sp.Lt(self.z, 0)

    def to_dict(self) -> dict[str, Json]:
        """The half-space's kind, name and id: ``{"kind": "half_space", "name": ..., "id": ...}``."""
        return _written("half_space", self)

    @classmethod
    def from_dict(cls, entry: Json) -> Self:
        """The half-space ``entry`` writes, with the symbols it had.

        Raises
        ------
        ValueError
            When ``entry`` is not a half-space as :meth:`to_dict` writes one.
        """
        return cls(*_named("half_space", entry))


@dataclass(frozen=True, eq=False)
class Empty:
    """No point at all: what a union of regions, each placed by a frame, starts from.

    A combination places only its second region, so a union of many regions,
    each placed by its own frame, is built up one at a time on the empty region,
    whose coordinates become the union's.
    """

    name: str
    id: str = field(default_factory=new_id)
    x: sp.Symbol = field(init=False)
    y: sp.Symbol = field(init=False)
    z: sp.Symbol = field(init=False)

    def __post_init__(self) -> None:
        """Make the empty region's coordinates, which no point satisfies."""
        _make(self)

    @property
    def closed_inside(self) -> Boolean:
        """Never."""
        return sp.false

    @property
    def open_inside(self) -> Boolean:
        """Never."""
        return sp.false

    def to_dict(self) -> dict[str, Json]:
        """The empty region's kind, name and id: ``{"kind": "empty", "name": ..., "id": ...}``."""
        return _written("empty", self)

    @classmethod
    def from_dict(cls, entry: Json) -> Self:
        """The empty region ``entry`` writes, with the symbols it had.

        Raises
        ------
        ValueError
            When ``entry`` is not an empty region as :meth:`to_dict` writes one.
        """
        return cls(*_named("empty", entry))


#: Any of the primitives.
Primitive: TypeAlias = Box | Sphere | Cylinder | Frustum | HalfSpace | Empty


def _centred(coordinate: sp.Expr, size: sp.Expr) -> Boolean:
    """Whether ``coordinate`` is within half of ``size`` of zero: two inequalities, not an absolute value."""
    return sp.And(sp.Le(-size / 2, coordinate), sp.Le(coordinate, size / 2))


def _strict(condition: Boolean) -> Boolean:
    """``condition`` with every non-strict inequality made strict.

    For a primitive this is exactly its interior: each of its inequalities
    holds with equality only on a surface, which bounds the primitive and
    has no inside of its own. A frustum's side is one sheet of a double
    cone, its other sheet lying beyond the ends where the radius would be
    negative, so it too bounds the frustum where it holds with equality.
    """
    made_strict = {inequality: sp.Lt(inequality.lhs, inequality.rhs) for inequality in condition.atoms(sp.Le)}
    strict = condition.xreplace(made_strict)
    assert isinstance(strict, Boolean)
    return strict


def _make(primitive: Primitive, *dimensions: str) -> None:
    """Give ``primitive`` real coordinates of its own, and a positive symbol of its own for each of ``dimensions``.

    Raises
    ------
    ValueError
        When the primitive has no name to label its symbols with, or its id is not an id.
    """
    if not primitive.name:
        raise ValueError("a primitive needs a name to label its symbols")
    check_id(primitive.id)
    for coordinate in ("x", "y", "z"):
        object.__setattr__(primitive, coordinate, owned(primitive.name, primitive.id, coordinate, positive=False))
    for dimension in dimensions:
        object.__setattr__(primitive, dimension, owned(primitive.name, primitive.id, dimension, positive=True))


def _written(kind: str, primitive: Primitive) -> dict[str, Json]:
    """``primitive``, of ``kind``, as JSON: its kind, name and id."""
    return {"kind": kind, "name": primitive.name, "id": primitive.id}


def _named(kind: str, entry: Json) -> tuple[str, str]:
    """The name and the id of the primitive of ``kind`` ``entry`` writes.

    Raises
    ------
    ValueError
        When ``entry`` is not a primitive of ``kind`` as :func:`_written` writes one.
    """
    match entry:
        case {"kind": str(written_kind), "name": str(name), "id": str(made_id)} if (
            written_kind == kind and len(entry) == 3
        ):
            return name, made_id
        case _:
            raise ValueError(f"{entry!r} is not a region of kind {kind!r}: its kind, name and id")
