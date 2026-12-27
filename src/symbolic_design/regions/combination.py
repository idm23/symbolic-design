"""Combinations: the union, intersection or difference of two regions, a region in its own right.

A combination has coordinates of its own, made fresh, as a primitive's are.
Its first region is laid in them as it is: a point of the combination is the
point of the first region with the same coordinates. Its second region is
placed in them by a frame, as an assembly places a part, so the first
region's dimensions can say where the second sits: a groove cut a pin's
radius from a pole's end, whatever the radius turns out to be.

Combinations are regularized: a region is all volume, so combining two never
leaves a stray face, edge or point. The union of two cubes that share a face
is one region with that face inside it; cutting a cube with a cube flush with
its faces leaves no sheet where the cut was, though the closed condition
below still holds on that sheet.

A combination is described, as every region is, by two conditions on its
coordinates, built from its regions' conditions with *and*, *or* and *not*
and nothing else, so it costs nothing to make. C1 and O1 are the first
region's closed and open conditions, C2 and O2 the second's:

============  ======================  ======================
operation     ``closed_inside``       ``open_inside``
============  ======================  ======================
union         C1 or C2, exact         O1 or O2
intersection  C1 and C2               O1 and O2, exact
difference    C1 and not O2           O1 and not C2, exact
============  ======================  ======================

A *not* is carried down to the inequalities, turning each strict one into a
non-strict one and the other way about, so a closed condition is built of
non-strict inequalities only and an open condition of strict ones only.

The form marked exact is exactly the combination (its interior, for the open
form) when the regions' forms are exact. The other is never far off: the
closed form only adds points of surfaces, and the open form only leaves them
out, and only on boundary the two regions share: where their surfaces
coincide, as a flush cut's do, or touch. Everything about volume is answered
exactly by them, such as whether two regions interfere; a question decided on
a surface, such as whether two regions touch, may not be.
"""

from dataclasses import dataclass, field
from enum import Enum, auto

import sympy as sp
from sympy.logic.boolalg import Boolean, to_nnf

from symbolic_design.regions.region import IDENTITY, Region, as_frame, into_frame
from symbolic_design.substitution import substitute


class Operation(Enum):
    """How two regions are combined."""

    #: Every point of either.
    UNION = auto()
    #: Every point of both.
    INTERSECTION = auto()
    #: Every point of the first that is not of the second.
    DIFFERENCE = auto()


@dataclass(frozen=True, eq=False)
class Combination:
    """The ``operation`` of ``first`` and ``second``, ``second`` placed by ``frame`` in ``first``'s coordinates.

    A difference is ``first`` less ``second``. ``frame`` takes
    ``second``'s coordinates to ``first``'s, as an assembly's frames do, and
    is best made by :func:`~symbolic_design.regions.region.build_frame`.
    """

    name: str
    operation: Operation
    first: Region
    second: Region
    frame: sp.ImmutableMatrix = IDENTITY
    x: sp.Dummy = field(init=False)
    y: sp.Dummy = field(init=False)
    z: sp.Dummy = field(init=False)

    def __post_init__(self) -> None:
        """Make the combination's coordinates, and check its operation and frame.

        Raises
        ------
        ValueError
            When the combination has no name to label its coordinates with,
            or the frame is not a rigid frame
            (:func:`~symbolic_design.regions.region.as_frame`).
        TypeError
            When the operation is not an :class:`Operation`.
        """
        if not self.name:
            raise ValueError("a combination needs a name to label its coordinates")
        if not isinstance(self.operation, Operation):
            raise TypeError(f"regions are combined by an Operation, not {self.operation!r}")
        object.__setattr__(self, "frame", as_frame(self.frame))
        for coordinate in ("x", "y", "z"):
            object.__setattr__(self, coordinate, sp.Dummy(f"{self.name}.{coordinate}", real=True))

    @property
    def closed_inside(self) -> Boolean:
        """The condition of being in the combination, boundary included, or on boundary the two regions share."""
        match self.operation:
            case Operation.UNION:
                return sp.Or(self._first(self.first.closed_inside), self._second(self.second.closed_inside))
            case Operation.INTERSECTION:
                return sp.And(self._first(self.first.closed_inside), self._second(self.second.closed_inside))
            case Operation.DIFFERENCE:
                return sp.And(self._first(self.first.closed_inside), _negated(self._second(self.second.open_inside)))

    @property
    def open_inside(self) -> Boolean:
        """The condition of being in the combination's interior, less any boundary the two regions share."""
        match self.operation:
            case Operation.UNION:
                return sp.Or(self._first(self.first.open_inside), self._second(self.second.open_inside))
            case Operation.INTERSECTION:
                return sp.And(self._first(self.first.open_inside), self._second(self.second.open_inside))
            case Operation.DIFFERENCE:
                return sp.And(self._first(self.first.open_inside), _negated(self._second(self.second.closed_inside)))

    def _first(self, condition: Boolean) -> Boolean:
        """``condition``, on the first region's coordinates, in the combination's: the same point."""
        first = self.first
        return substitute(condition, {first.x: self.x, first.y: self.y, first.z: self.z})

    def _second(self, condition: Boolean) -> Boolean:
        """``condition``, on the second region's coordinates, in the combination's: through the frame."""
        second = self.second
        local = into_frame(self.frame, self.x, self.y, self.z)
        return substitute(condition, dict(zip((second.x, second.y, second.z), local, strict=True)))


def _negated(condition: Boolean) -> Boolean:
    """Not ``condition``, the negation carried down to its inequalities, each of which it turns over."""
    negated = to_nnf(sp.Not(condition), simplify=False)
    assert isinstance(negated, Boolean)
    return negated
