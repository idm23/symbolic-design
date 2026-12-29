"""The kinds of region and joint a design can hold, by the names they are written as, and the symbols each makes."""

from dataclasses import fields

import sympy as sp

from symbolic_design.joints import Prismatic, Revolute
from symbolic_design.regions.primitives import Box, Cylinder, Empty, Frustum, HalfSpace, Primitive, Sphere

#: What a design file says it is, and the version of its layout.
FORMAT, VERSION = "symbolic-design design", 1

#: The primitives, by the kind they are written as.
PRIMITIVES: dict[str, type[Primitive]] = {
    "box": Box,
    "sphere": Sphere,
    "cylinder": Cylinder,
    "frustum": Frustum,
    "half_space": HalfSpace,
    "empty": Empty,
}
#: The joints, by the kind they are written as.
JOINTS: dict[str, type[Revolute | Prismatic]] = {"revolute": Revolute, "prismatic": Prismatic}
#: The fields every region makes that range over points, not sizes.
COORDINATES = ("x", "y", "z")


def made(owner: Primitive | Revolute | Prismatic) -> dict[str, sp.Symbol]:
    """The symbols ``owner`` made, by the fields holding them: a primitive's dimensions, a joint's variable.

    A region's coordinates are left out: they range over points, and are no sizes.
    """
    symbols: dict[str, sp.Symbol] = {}
    for made_field in fields(owner):
        if not made_field.init and made_field.name not in COORDINATES:
            symbol = getattr(owner, made_field.name)
            assert isinstance(symbol, sp.Symbol), "what a primitive or a joint makes is a symbol"
            symbols[made_field.name] = symbol
    return symbols
