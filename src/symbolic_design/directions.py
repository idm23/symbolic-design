"""Directions: anything that gives a vector of length exactly one, however it is stated.

A direction is stated in whichever form suits it, and each form gives the
same thing, its ``unit`` vector, exact:

* :class:`Axis`, the coordinate axes either way: ``Axis.Z``, ``-Axis.Y``;
* :class:`UnitVector`, components that are already exactly a unit vector:
  ``UnitVector(3/5, 4/5, 0)``;
* :class:`Normalized`, any vector but zero, divided by its exact length:
  ``Normalized(1, 1, 0)`` is ``(sqrt(2)/2, sqrt(2)/2, 0)``;
* :class:`Spherical`, an azimuth about z and a polar angle from it, a unit
  vector for any angles: ``Spherical(pi/4, pi/2)``.

Numbers may be expressions, so a direction may turn with a design's symbols.
Floats are read as the decimals they print as, so ``UnitVector(0.6, 0.8, 0)``
is exactly a unit vector and ``UnitVector(0.7071, 0.7071, 0)`` is not.

A direction is written as JSON in the form it was stated in, its kind and
its numbers: ``{"kind": "normalized", "components": ["1", "1", "0"]}``, not
the square roots of its unit vector. :func:`direction_from_dict` reads any
of the forms above.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Protocol, Self

import sympy as sp

from symbolic_design.exact import Value, as_expression
from symbolic_design.serialization.expressions import Json, read, written
from symbolic_design.serialization.serializable import JsonSerializable, from_kind

#: The components of a vector, exact.
Components = tuple[sp.Expr, sp.Expr, sp.Expr]


class Direction(JsonSerializable, Protocol):
    """A direction in space, however it is stated, and written as it was stated."""

    @property
    def unit(self) -> Components:
        """The direction as a vector of length exactly one."""
        ...


class Axis(Enum):
    """A coordinate axis, either way along it."""

    X = (1, 0, 0)
    Y = (0, 1, 0)
    Z = (0, 0, 1)
    MINUS_X = (-1, 0, 0)
    MINUS_Y = (0, -1, 0)
    MINUS_Z = (0, 0, -1)

    @property
    def unit(self) -> Components:
        """The axis's unit vector: one component is one or minus one, the others zero."""
        x, y, z = self.value
        return sp.Integer(x), sp.Integer(y), sp.Integer(z)

    def __neg__(self) -> "Axis":
        """The same axis the other way."""
        x, y, z = self.value
        return Axis((-x, -y, -z))

    def to_dict(self) -> dict[str, Json]:
        """The axis by its name: ``{"kind": "axis", "axis": "minus_z"}``."""
        return {"kind": "axis", "axis": self.name.lower()}

    @classmethod
    def from_dict(cls, entry: Json) -> Self:
        """The axis ``entry`` names.

        Raises
        ------
        ValueError
            When ``entry`` does not name an axis as :meth:`to_dict` does.
        """
        match entry:
            case {"kind": "axis", "axis": str(name)} if len(entry) == 2 and name.upper() in cls.__members__:
                return cls[name.upper()]
            case _:
                raise ValueError(f"{entry!r} is not an axis, such as {{'kind': 'axis', 'axis': 'minus_z'}}")


@dataclass(frozen=True)
class UnitVector:
    """A direction by components that are already exactly a unit vector."""

    x: Value
    y: Value
    z: Value

    def __post_init__(self) -> None:
        """Check the components.

        Raises
        ------
        ValueError
            When the squares of the components do not add up to exactly one.
        """
        x, y, z = self.unit
        if sp.simplify(x**2 + y**2 + z**2 - 1) != 0:
            raise ValueError(f"{(x, y, z)} is not exactly a unit vector")

    @property
    def unit(self) -> Components:
        """The components, exact."""
        return as_expression(self.x), as_expression(self.y), as_expression(self.z)

    def to_dict(self) -> dict[str, Json]:
        """The components: ``{"kind": "unit_vector", "components": [...]}``."""
        return {"kind": "unit_vector", "components": _written_components(self.x, self.y, self.z)}

    @classmethod
    def from_dict(cls, entry: Json) -> Self:
        """The unit vector ``entry`` writes.

        Raises
        ------
        ValueError
            When ``entry`` is not a unit vector as :meth:`to_dict` writes one,
            or its components are not exactly a unit vector.
        """
        return cls(*_read_components("unit_vector", entry))


@dataclass(frozen=True)
class Normalized:
    """The direction of any vector but zero: the vector divided by its exact length, square root and all."""

    x: Value
    y: Value
    z: Value

    def __post_init__(self) -> None:
        """Check the vector.

        Raises
        ------
        ValueError
            When the vector is zero, so has no direction.
        """
        x, y, z = (as_expression(component) for component in (self.x, self.y, self.z))
        if sp.simplify(x**2 + y**2 + z**2) == 0:
            raise ValueError(f"{(x, y, z)} is zero, so has no direction")

    @property
    def unit(self) -> Components:
        """The vector over its length."""
        x, y, z = (as_expression(component) for component in (self.x, self.y, self.z))
        length = sp.sqrt(x**2 + y**2 + z**2)
        return x / length, y / length, z / length

    def to_dict(self) -> dict[str, Json]:
        """The vector, not divided by its length: ``{"kind": "normalized", "components": [...]}``."""
        return {"kind": "normalized", "components": _written_components(self.x, self.y, self.z)}

    @classmethod
    def from_dict(cls, entry: Json) -> Self:
        """The direction of the vector ``entry`` writes.

        Raises
        ------
        ValueError
            When ``entry`` is not a vector as :meth:`to_dict` writes one, or the vector is zero.
        """
        return cls(*_read_components("normalized", entry))


@dataclass(frozen=True)
class Spherical:
    """The direction at ``azimuth`` about z from the x axis, and ``polar`` from the z axis, in radians.

    ``(cos(azimuth) sin(polar), sin(azimuth) sin(polar), cos(polar))`` is a unit vector whatever the angles are,
    because cos² + sin² = 1, so there is nothing to check.
    """

    azimuth: Value
    polar: Value

    @property
    def unit(self) -> Components:
        """The direction's components, in the sines and cosines of its angles."""
        azimuth, polar = as_expression(self.azimuth), as_expression(self.polar)
        return sp.cos(azimuth) * sp.sin(polar), sp.sin(azimuth) * sp.sin(polar), sp.cos(polar)

    def to_dict(self) -> dict[str, Json]:
        """The two angles: ``{"kind": "spherical", "azimuth": ..., "polar": ...}``."""
        azimuth, polar = written(as_expression(self.azimuth)), written(as_expression(self.polar))
        return {"kind": "spherical", "azimuth": azimuth, "polar": polar}

    @classmethod
    def from_dict(cls, entry: Json) -> Self:
        """The direction at the angles ``entry`` writes.

        Raises
        ------
        ValueError
            When ``entry`` is not a direction by angles as :meth:`to_dict` writes one.
        """
        match entry:
            case {"kind": "spherical", "azimuth": azimuth, "polar": polar} if len(entry) == 3:
                return cls(read(azimuth), read(polar))
            case _:
                raise ValueError(f"{entry!r} is not a direction by an azimuth and a polar angle")


#: The forms of direction the package provides, by the kinds they are written as.
DIRECTIONS: dict[str, type[Direction]] = {
    "axis": Axis,
    "unit_vector": UnitVector,
    "normalized": Normalized,
    "spherical": Spherical,
}


def direction_from_dict(entry: Json) -> Direction:
    """The direction ``entry`` writes, in whichever form of :data:`DIRECTIONS` it names.

    Raises
    ------
    ValueError
        When ``entry`` is not a direction in one of those forms.
    """
    return from_kind(entry, DIRECTIONS, "a direction")


def _written_components(*components: Value) -> list[Json]:
    """Three components, written."""
    return [written(as_expression(component)) for component in components]


def _read_components(kind: str, entry: Json) -> Components:
    """The three components of the direction of ``kind`` that ``entry`` writes.

    Raises
    ------
    ValueError
        When ``entry`` is not of ``kind``, or does not write three components.
    """
    match entry:
        case {"kind": str(written_kind), "components": [x, y, z]} if written_kind == kind and len(entry) == 2:
            return read(x), read(y), read(z)
        case _:
            raise ValueError(f"{entry!r} is not a direction of kind {kind!r}: its three components")
