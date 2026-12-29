"""Ids: every region and joint is given one, makes its symbols by it, and makes the same symbols again with it."""

from collections.abc import Callable

import pytest
import sympy as sp

from symbolic_design.assembly import Assembly
from symbolic_design.ids import ID_LENGTH, new_id
from symbolic_design.joints import Prismatic, Revolute
from symbolic_design.regions.combination import Combination, Operation
from symbolic_design.regions.primitives import Box, Sphere

#: Something that makes a region or a joint with the given id, and its symbols.
Maker = Callable[[str], list[sp.Symbol]]


def _combination(made_id: str) -> list[sp.Symbol]:
    """A combination's coordinates."""
    cut = Combination("cut", Operation.DIFFERENCE, Box("block"), Sphere("ball"), id=made_id)
    return [cut.x, cut.y, cut.z]


def _assembly(made_id: str) -> list[sp.Symbol]:
    """An assembly's coordinates."""
    world = Assembly("world", made_id)
    return [world.x, world.y, world.z]


def _revolute(made_id: str) -> list[sp.Symbol]:
    """A revolute joint's angle."""
    return [Revolute("S", id=made_id).angle]


def _prismatic(made_id: str) -> list[sp.Symbol]:
    """A prismatic joint's displacement."""
    return [Prismatic("rail", id=made_id).displacement]


#: Every kind that takes an id but the primitives, which the primitives' tests cover.
_MAKERS: dict[str, Maker] = {
    "combination": _combination,
    "assembly": _assembly,
    "revolute": _revolute,
    "prismatic": _prismatic,
}


def test_a_new_id_is_lowercase_hexadecimal_and_new() -> None:
    """Twelve digits, and a hundred of them all different."""
    ids = {new_id() for _ in range(100)}
    assert len(ids) == 100
    assert all(len(made_id) == ID_LENGTH and made_id == made_id.lower() for made_id in ids)
    assert all(int(made_id, 16) >= 0 for made_id in ids)


@pytest.mark.parametrize("make", _MAKERS.values(), ids=_MAKERS.keys())
def test_made_again_with_its_id_it_has_the_same_symbols(make: Maker) -> None:
    """The same id makes the same symbols; a new one makes new symbols."""
    made_id = new_id()
    assert make(made_id) == make(made_id)
    assert not set(make(made_id)) & set(make(new_id()))


@pytest.mark.parametrize("make", _MAKERS.values(), ids=_MAKERS.keys())
def test_what_is_not_an_id_is_refused(make: Maker) -> None:
    """Upper case is not an id."""
    with pytest.raises(ValueError, match="an id is 12 lowercase hexadecimal digits"):
        make("3F2A9C1E5B7D")
