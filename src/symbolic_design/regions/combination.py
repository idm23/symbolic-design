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

A combination is written as JSON with the two regions it combines written
inside it, and the frame placing the second, unless it is the identity:
``{"kind": "combination", "name": ..., "id": ..., "operation": "difference",
"first": {...}, "second": {...}, "frame": {...}}``. :func:`region_from_dict`
reads it, and any region of a kind the package provides (:data:`REGIONS`).
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Self

import sympy as sp
from sympy.logic.boolalg import Boolean, to_nnf

from symbolic_design.frames import IDENTITY, Frame, into_frame
from symbolic_design.ids import check_id, new_id, owned
from symbolic_design.regions.primitives import Box, Cylinder, Empty, Frustum, HalfSpace, Sphere
from symbolic_design.regions.region import Region
from symbolic_design.serialization.expressions import Json
from symbolic_design.serialization.serializable import from_kind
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
    ``second``'s coordinates to ``first``'s, as an assembly's frames do.
    """

    name: str
    operation: Operation
    first: Region
    second: Region
    frame: Frame = IDENTITY
    id: str = field(default_factory=new_id)
    x: sp.Symbol = field(init=False)
    y: sp.Symbol = field(init=False)
    z: sp.Symbol = field(init=False)

    def __post_init__(self) -> None:
        """Make the combination's coordinates, and check its operation.

        Raises
        ------
        ValueError
            When the combination has no name to label its coordinates with, or its id is not an id.
        TypeError
            When the operation is not an :class:`Operation`.
        """
        if not self.name:
            raise ValueError("a combination needs a name to label its coordinates")
        if not isinstance(self.operation, Operation):
            raise TypeError(f"regions are combined by an Operation, not {self.operation!r}")
        check_id(self.id)
        for coordinate in ("x", "y", "z"):
            object.__setattr__(self, coordinate, owned(self.name, self.id, coordinate, positive=False))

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

    def to_dict(self) -> dict[str, Json]:
        """The combination, the regions it combines written inside it, and its frame unless it is the identity."""
        written: dict[str, Json] = {
            "kind": "combination",
            "name": self.name,
            "id": self.id,
            "operation": self.operation.name.lower(),
            "first": self.first.to_dict(),
            "second": self.second.to_dict(),
        }
        if self.frame != IDENTITY:
            written["frame"] = self.frame.to_dict()
        return written

    @classmethod
    def from_dict(cls, entry: Json) -> Self:
        """The combination ``entry`` writes, and the regions it combines, each with the symbols it had.

        Raises
        ------
        ValueError
            When ``entry`` is not a combination as :meth:`to_dict` writes one,
            or a region it combines is of a kind the package does not provide.
        """
        match entry:
            case {
                "kind": "combination",
                "name": str(name),
                "id": str(made_id),
                "operation": str(operation),
                "first": first,
                "second": second,
                **rest,
            } if operation.upper() in Operation.__members__ and set(rest) <= {"frame"}:
                frame = Frame.from_dict(rest["frame"]) if "frame" in rest else IDENTITY
                operated = Operation[operation.upper()]
                return cls(name, operated, region_from_dict(first), region_from_dict(second), frame, made_id)
            case _:
                raise ValueError(
                    f"{entry!r} is not a combination of two regions by a union, intersection or difference"
                )

    def _first(self, condition: Boolean) -> Boolean:
        """``condition``, on the first region's coordinates, in the combination's: the same point."""
        first = self.first
        return substitute(condition, {first.x: self.x, first.y: self.y, first.z: self.z})

    def _second(self, condition: Boolean) -> Boolean:
        """``condition``, on the second region's coordinates, in the combination's: through the frame."""
        second = self.second
        local = into_frame(self.frame.matrix, self.x, self.y, self.z)
        return substitute(condition, dict(zip((second.x, second.y, second.z), local, strict=True)))


def _negated(condition: Boolean) -> Boolean:
    """Not ``condition``, the negation carried down to its inequalities, each of which it turns over."""
    negated = to_nnf(sp.Not(condition), simplify=False)
    assert isinstance(negated, Boolean)
    return negated


#: The kinds of region the package provides, by the kinds they are written as.
REGIONS: dict[str, type[Region]] = {
    "box": Box,
    "sphere": Sphere,
    "cylinder": Cylinder,
    "frustum": Frustum,
    "half_space": HalfSpace,
    "empty": Empty,
    "combination": Combination,
}


def region_from_dict(entry: Json) -> Region:
    """The region ``entry`` writes, of whichever kind of :data:`REGIONS` it names, with the symbols it had.

    Raises
    ------
    ValueError
        When ``entry`` is not a region of one of those kinds.
    """
    return from_kind(entry, REGIONS, "a region")
