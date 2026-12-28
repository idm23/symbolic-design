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
"""

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import sympy as sp

from symbolic_design.exact import Value, as_expression

#: The components of a vector, exact.
Components = tuple[sp.Expr, sp.Expr, sp.Expr]


class Direction(Protocol):
    """A direction in space, however it is stated."""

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
