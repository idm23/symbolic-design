"""Primitive regions: boxes, spheres and cylinders, each with dimensions and coordinates of its own.

A primitive is never given its sizes. It makes a symbol for each, a SymPy
``Dummy`` that is positive and equal only to itself, so every primitive is
a genuine box, sphere or cylinder whatever its sizes turn out to be, and no
two primitives share a dimension by accident. Sizes are given later, by
substituting values or relations for these symbols
(:func:`~symbolic_design.substitution.substitute`).

A primitive likewise makes its own coordinates ``x``, ``y`` and ``z``,
real ``Dummy`` symbols, and says what it is by the condition on them of being
inside it (``closed_inside``).

The name is a label for reading only: a dimension prints as
``_pin.radius``, but two primitives named alike are still two primitives.
A primitive equals only itself.

Every primitive is centred on the origin of its own coordinates: a box spans
``-width / 2`` to ``width / 2`` along x, and likewise its depth along y and
its height along z; a sphere is centred on the origin; a cylinder runs along
the z axis from ``-length / 2`` to ``length / 2``. Where a primitive sits
among other regions is not the primitive's business.

A primitive is closed: the points on its boundary are in it. Being inside is
a conjunction of polynomial inequalities in the coordinates and the
dimensions, with no absolute values or square roots, so that the exact
methods that decide such conditions can work on it. Being in its interior is
the same conjunction with every inequality strict.
"""

from dataclasses import dataclass, field
from typing import TypeAlias

import sympy as sp
from sympy.logic.boolalg import Boolean


@dataclass(frozen=True, eq=False)
class Box:
    """The closed box of ``width``, ``depth`` and ``height`` about its origin, its faces parallel to its axes."""

    name: str
    x: sp.Dummy = field(init=False)
    y: sp.Dummy = field(init=False)
    z: sp.Dummy = field(init=False)
    width: sp.Dummy = field(init=False)
    depth: sp.Dummy = field(init=False)
    height: sp.Dummy = field(init=False)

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


@dataclass(frozen=True, eq=False)
class Sphere:
    """The closed ball of ``radius`` about its origin."""

    name: str
    x: sp.Dummy = field(init=False)
    y: sp.Dummy = field(init=False)
    z: sp.Dummy = field(init=False)
    radius: sp.Dummy = field(init=False)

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


@dataclass(frozen=True, eq=False)
class Cylinder:
    """The closed cylinder of ``radius`` and ``length`` about its z axis, centred on its origin."""

    name: str
    x: sp.Dummy = field(init=False)
    y: sp.Dummy = field(init=False)
    z: sp.Dummy = field(init=False)
    radius: sp.Dummy = field(init=False)
    length: sp.Dummy = field(init=False)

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


#: Any of the primitives.
Primitive: TypeAlias = Box | Sphere | Cylinder


def _centred(coordinate: sp.Expr, size: sp.Expr) -> Boolean:
    """Whether ``coordinate`` is within half of ``size`` of zero: two inequalities, not an absolute value."""
    return sp.And(sp.Le(-size / 2, coordinate), sp.Le(coordinate, size / 2))


def _strict(condition: Boolean) -> Boolean:
    """``condition`` with every non-strict inequality made strict.

    For a primitive this is exactly its interior: each of its inequalities
    holds with equality only on a surface, which bounds the primitive and
    has no inside of its own.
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
        When the primitive has no name to label its symbols with.
    """
    if not primitive.name:
        raise ValueError("a primitive needs a name to label its symbols")
    for coordinate in ("x", "y", "z"):
        object.__setattr__(primitive, coordinate, sp.Dummy(f"{primitive.name}.{coordinate}", real=True))
    for dimension in dimensions:
        object.__setattr__(primitive, dimension, sp.Dummy(f"{primitive.name}.{dimension}", positive=True))
