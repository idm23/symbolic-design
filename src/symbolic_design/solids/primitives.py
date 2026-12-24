"""Primitive solids: boxes, spheres and cylinders, each with dimensions of its own.

A primitive is never given its sizes. It makes a symbol for each, a SymPy
``Dummy`` that is positive and equal only to itself, so every primitive is
a genuine box, sphere or cylinder whatever its sizes turn out to be, and no
two primitives share a dimension by accident. Sizes are given later, by
substituting values or relations for these symbols
(:func:`~symbolic_design.substitution.substitute`).

The name is a label for reading only: a dimension prints as
``_pin.radius``, but two primitives named alike are still two primitives.
A primitive equals only itself.

Every primitive is centred on the origin of its own frame: a box spans
``-width / 2`` to ``width / 2`` along x, and likewise its depth along y and
its height along z; a sphere is centred on the origin; a cylinder runs along
the z axis from ``-length / 2`` to ``length / 2``. Where a primitive sits
among other solids is not the primitive's business.
"""

from dataclasses import dataclass, field
from typing import TypeAlias

import sympy as sp

from symbolic_design.solids.solid import IDENTITY


@dataclass(frozen=True, eq=False)
class Box:
    """The closed box of ``width``, ``depth`` and ``height`` about its origin, its faces parallel to its axes."""

    name: str
    width: sp.Dummy = field(init=False)
    depth: sp.Dummy = field(init=False)
    height: sp.Dummy = field(init=False)

    def __post_init__(self) -> None:
        """Make the box's dimensions."""
        _make(self, "width", "depth", "height")

    @property
    def frame(self) -> sp.ImmutableMatrix:
        """The box's own frame, at its centre."""
        return IDENTITY


@dataclass(frozen=True, eq=False)
class Sphere:
    """The closed ball of ``radius`` about its origin."""

    name: str
    radius: sp.Dummy = field(init=False)

    def __post_init__(self) -> None:
        """Make the sphere's dimension."""
        _make(self, "radius")

    @property
    def frame(self) -> sp.ImmutableMatrix:
        """The sphere's own frame, at its centre."""
        return IDENTITY


@dataclass(frozen=True, eq=False)
class Cylinder:
    """The closed cylinder of ``radius`` and ``length`` about its z axis, centred on its origin."""

    name: str
    radius: sp.Dummy = field(init=False)
    length: sp.Dummy = field(init=False)

    def __post_init__(self) -> None:
        """Make the cylinder's dimensions."""
        _make(self, "radius", "length")

    @property
    def frame(self) -> sp.ImmutableMatrix:
        """The cylinder's own frame, at its centre."""
        return IDENTITY


#: Any of the primitives.
Primitive: TypeAlias = Box | Sphere | Cylinder


def _make(primitive: Primitive, *dimensions: str) -> None:
    """Give ``primitive`` a positive symbol of its own for each of ``dimensions``.

    Raises
    ------
    ValueError
        When the primitive has no name to label its dimensions with.
    """
    if not primitive.name:
        raise ValueError("a primitive needs a name to label its dimensions")
    for dimension in dimensions:
        object.__setattr__(primitive, dimension, sp.Dummy(f"{primitive.name}.{dimension}", positive=True))
