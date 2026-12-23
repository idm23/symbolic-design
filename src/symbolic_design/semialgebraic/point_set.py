"""Point sets: the points whose coordinates satisfy a formula.

A point set names its own coordinate symbols. Every other symbol in its
formula is a parameter: a ball's radius, a plate's thickness. So whether a
symbol is a coordinate is a fact about the set, not about the symbol.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import sympy as sp

from symbolic_design.algebra.forms import polynomial_symbols
from symbolic_design.algebra.rationals import Value, as_expression
from symbolic_design.semialgebraic.formula import And, Formula, Not, Or, decide, substitute, symbols
from symbolic_design.semialgebraic.truth import Truth


@dataclass(frozen=True)
class PointSet:
    """The points ``p`` for which ``formula`` holds when ``coordinates`` take the values ``p``."""

    coordinates: tuple[sp.Symbol, ...]
    formula: Formula

    def __post_init__(self) -> None:
        """Refuse repeated coordinates."""
        if len(set(self.coordinates)) != len(self.coordinates):
            raise ValueError("a point set's coordinates are distinct symbols")

    def parameters(self) -> frozenset[sp.Symbol]:
        """The symbols of the formula that are not coordinates."""
        return symbols(self.formula) - set(self.coordinates)

    def contains(self, point: Sequence[Value], values: Mapping[sp.Symbol, Value] | None = None) -> Truth:
        """Whether ``point`` is in the set for every value of the symbols left without one.

        ``point`` gives a value for each coordinate, in order. A value may be
        an expression in symbols, which are then free like the parameters:
        the point ``(r, 0, 0)`` asks about every ``r``. ``values`` fixes some
        of the free symbols, the parameters and those of the point alike.
        Numbers are made exact, so a float is read as the decimal it prints
        as.

        Raises
        ------
        ValueError
            When ``point`` has the wrong length, ``values`` names a symbol
            that is neither a parameter nor in the point, or a value is an
            expression that is not a polynomial, such as one holding a SymPy
            float.
        TypeError
            When a value is neither a number nor an expression.
        """
        if len(point) != len(self.coordinates):
            raise ValueError(f"a point in this set has {len(self.coordinates)} coordinates, not {len(point)}")
        at_point: dict[sp.Symbol, sp.Expr] = {
            c: as_expression(v) for c, v in zip(self.coordinates, point, strict=True)
        }
        given = {s: as_expression(v) for s, v in (values or {}).items()}
        free = self.parameters().union(*(polynomial_symbols(v) for v in at_point.values()))
        unknown = set(given) - free
        if unknown:
            names = ", ".join(sorted(str(s) for s in unknown))
            raise ValueError(f"{names} is neither a parameter of this set nor in the point")
        # The point first, then the values, which also fix the symbols the point brought in.
        return decide(substitute(substitute(self.formula, at_point), given))

    def in_coordinates(self, coordinates: tuple[sp.Symbol, ...]) -> "PointSet":
        """The same set, with its coordinates renamed to ``coordinates``.

        Raises
        ------
        ValueError
            When the count differs, or a new name is one of the set's
            parameters, which would be captured as a coordinate.
        """
        if len(coordinates) != len(self.coordinates):
            raise ValueError(f"this set has {len(self.coordinates)} coordinates, not {len(coordinates)}")
        captured = set(coordinates) & self.parameters()
        if captured:
            names = ", ".join(sorted(str(s) for s in captured))
            raise ValueError(f"{names} is a parameter of this set and cannot become a coordinate")
        renaming: dict[sp.Symbol, sp.Expr] = dict(zip(self.coordinates, coordinates, strict=True))
        return PointSet(coordinates, substitute(self.formula, renaming))

    def union(self, other: "PointSet") -> "PointSet":
        """The points in either set, in this set's coordinates."""
        return PointSet(self.coordinates, Or((self.formula, other.in_coordinates(self.coordinates).formula)))

    def intersection(self, other: "PointSet") -> "PointSet":
        """The points in both sets, in this set's coordinates."""
        return PointSet(self.coordinates, And((self.formula, other.in_coordinates(self.coordinates).formula)))

    def difference(self, other: "PointSet") -> "PointSet":
        """The points in this set and not in ``other``, in this set's coordinates."""
        return PointSet(self.coordinates, And((self.formula, Not(other.in_coordinates(self.coordinates).formula))))

    def complement(self) -> "PointSet":
        """The points not in this set."""
        return PointSet(self.coordinates, Not(self.formula))
