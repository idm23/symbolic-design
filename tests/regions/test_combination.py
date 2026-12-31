"""Combinations: two regions combined into one, in coordinates of its own, by both of their conditions."""

import json
import random
from collections.abc import Sequence
from fractions import Fraction
from typing import cast

import pytest
import sympy as sp
from sympy.logic.boolalg import Boolean

from symbolic_design.assembly import Assembly
from symbolic_design.directions import Axis
from symbolic_design.exact import Value
from symbolic_design.frames import IDENTITY, Frame
from symbolic_design.regions.combination import Combination, Operation, region_from_dict
from symbolic_design.regions.primitives import Box, Cylinder, Frustum, Sphere
from symbolic_design.regions.region import Region
from symbolic_design.rotations import OntoRotation, RowsRotation
from symbolic_design.serialization.expressions import Json
from symbolic_design.substitution import substitute

#: Exact rotations about z with rational entries, from Pythagorean triples, so that random frames stay rational.
_TURNS = [(Fraction(3, 5), Fraction(4, 5)), (Fraction(5, 13), Fraction(12, 13)), (Fraction(8, 17), Fraction(15, 17))]


def _at(region: Region | Assembly, point: Sequence[Value]) -> dict[sp.Symbol, Value]:
    """The substitution putting ``point`` for the coordinates of ``region``."""
    first, second, third = point
    return {region.x: first, region.y: second, region.z: third}


def _carried(frame: sp.ImmutableMatrix, point: Sequence[Value]) -> list[sp.Expr]:
    """``point`` carried out of ``frame``: rotated by it, then moved."""
    carried = frame * sp.Matrix([*point, 1])
    x, y, z = (carried[row] for row in range(3))
    assert isinstance(x, sp.Expr)
    assert isinstance(y, sp.Expr)
    assert isinstance(z, sp.Expr)
    return [x, y, z]


def _rigid_frame(rng: random.Random) -> Frame:
    """A random exact rigid frame with rational entries: a turn about z, a quarter turns about x, and a short move."""
    cosine, sine = rng.choice(_TURNS)
    sign = rng.choice((1, -1))
    about_z = sp.Matrix([[cosine, -sign * sine, 0], [sign * sine, cosine, 0], [0, 0, 1]])
    about_x = sp.rot_axis1(sp.pi / 2 * rng.randint(0, 3))
    move = [Fraction(rng.randint(-4, 4), rng.randint(1, 2)) for _ in range(3)]
    return Frame(translation=move, rotation=RowsRotation(about_z * about_x))


def _settled(condition: Boolean, substitution: dict[sp.Symbol, Value]) -> bool:
    """Whether ``condition`` holds once ``substitution`` is made, which must settle it."""
    settled = substitute(condition, substitution)
    assert settled in (sp.true, sp.false), f"{condition} is not settled"
    return settled == sp.true


def test_a_combination_has_coordinates_of_its_own() -> None:
    """Real symbols named by its name and id, apart from either region's."""
    block, ball = Box("block"), Sphere("ball")
    cut = Combination("cut", Operation.DIFFERENCE, block, ball)
    coordinates = [cut.x, cut.y, cut.z]
    assert [str(coordinate) for coordinate in coordinates] == [f"cut.{axis}#{cut.id}" for axis in "xyz"]
    assert all(coordinate.is_real for coordinate in coordinates)
    assert not set(coordinates) & {block.x, block.y, block.z, ball.x, ball.y, ball.z}


def test_its_conditions_are_in_its_coordinates_and_the_regions_dimensions() -> None:
    """The regions' coordinates are gone; the frame's symbols, here the block's width, stay."""
    block, ball = Box("block"), Sphere("ball")
    cut = Combination("cut", Operation.DIFFERENCE, block, ball, Frame(translation=(block.width / 2, 0, 0)))
    expected = {cut.x, cut.y, cut.z, block.width, block.depth, block.height, ball.radius}
    assert cut.closed_inside.free_symbols == expected
    assert cut.open_inside.free_symbols == expected


@pytest.mark.parametrize("operation", list(Operation))
def test_its_closed_condition_is_non_strict_and_its_open_condition_strict(operation: Operation) -> None:
    """Negating a strict inequality gives a non-strict one, and the other way about, so each form keeps its kind."""
    block, rod = Box("block"), Cylinder("rod")
    combined = Combination("combined", operation, block, rod, Frame(translation=(1, 0, 0)))
    for condition, kinds in ((combined.closed_inside, (sp.Le, sp.Ge)), (combined.open_inside, (sp.Lt, sp.Gt))):
        inequalities = condition.atoms(sp.Rel)
        assert inequalities
        assert all(isinstance(inequality, kinds) for inequality in inequalities)


@pytest.mark.parametrize("operation", list(Operation))
def test_its_conditions_follow_from_the_regions_at_random_frames_sizes_and_points(operation: Operation) -> None:
    """Seeded random exact rigid frames, sizes and points.

    A point of the rod, carried by the frame into the block's coordinates, is the same point of the combination, and
    the combination's conditions there are the operation's of the block's and the rod's conditions. The open form
    holds only where the closed form does. Points are drawn near the rod, so every pairing of in and out turns up.
    """
    rng = random.Random(20261227)
    seen: set[tuple[bool, bool]] = set()
    for _ in range(12):
        block, rod = Box("block"), Cylinder("rod")
        frame = _rigid_frame(rng)
        combined = Combination("combined", operation, block, rod, frame)
        sizes: dict[sp.Symbol, Value] = {
            block.width: rng.randint(1, 6),
            block.depth: rng.randint(1, 6),
            block.height: rng.randint(1, 6),
            rod.radius: Fraction(rng.randint(1, 6), 2),
            rod.length: rng.randint(1, 8),
        }
        for _ in range(10):
            local = [Fraction(rng.randint(-8, 8), 2) for _ in range(3)]
            point = _carried(frame.matrix, local)
            here, there = {**sizes, **_at(block, point)}, {**sizes, **_at(rod, local)}
            in_block, in_rod = _settled(block.closed_inside, here), _settled(rod.closed_inside, there)
            within_block, within_rod = _settled(block.open_inside, here), _settled(rod.open_inside, there)
            closed = _settled(combined.closed_inside, {**sizes, **_at(combined, point)})
            open_ = _settled(combined.open_inside, {**sizes, **_at(combined, point)})
            match operation:
                case Operation.UNION:
                    assert (closed, open_) == (in_block or in_rod, within_block or within_rod)
                case Operation.INTERSECTION:
                    assert (closed, open_) == (in_block and in_rod, within_block and within_rod)
                case Operation.DIFFERENCE:
                    assert (closed, open_) == (in_block and not within_rod, within_block and not in_rod)
            assert closed or not open_
            seen.add((in_block, in_rod))
    assert seen == {(True, True), (True, False), (False, True), (False, False)}


def test_a_flush_cut_leaves_a_sheet_in_the_closed_condition_only() -> None:
    """A block less a box flush with its faces: a point of the cut-away top face is closed-in, though nothing is there.

    This is the boundary the two regions share, where the closed condition of a difference may hold beyond the
    region. The open condition, which is exact for a difference, rightly leaves it out.
    """
    block, slot = Box("block"), Box("slot")
    cut = Combination("cut", Operation.DIFFERENCE, block, slot, Frame(translation=(block.width / 2, 0, 0)))
    sizes = {block.width: 2, block.depth: 2, block.height: 2, slot.width: 2, slot.depth: 2, slot.height: 2}
    on_sheet = {**sizes, **_at(cut, (Fraction(1, 2), 1, 0))}
    assert (_settled(cut.closed_inside, on_sheet), _settled(cut.open_inside, on_sheet)) == (True, False)
    left = {**sizes, **_at(cut, (Fraction(-1, 2), 0, 0))}
    assert (_settled(cut.closed_inside, left), _settled(cut.open_inside, left)) == (True, True)


def test_two_blocks_face_to_face_leave_a_crack_in_the_open_condition_only() -> None:
    """The face two blocks share is inside their union, but not open-in: the open condition of a union is not exact."""
    left, right = Box("left"), Box("right")
    row = Combination("row", Operation.UNION, left, right, Frame(translation=(left.width / 2 + right.width / 2, 0, 0)))
    sizes = {left.width: 2, left.depth: 2, left.height: 2, right.width: 2, right.depth: 2, right.height: 2}
    shared = {**sizes, **_at(row, (1, 0, 0))}
    assert (_settled(row.closed_inside, shared), _settled(row.open_inside, shared)) == (True, False)


def test_a_combination_is_a_region() -> None:
    """It can be combined again, and placed in an assembly, like a primitive."""
    block, ball, rod = Box("block"), Sphere("ball"), Cylinder("rod")
    hollowed = Combination("hollowed", Operation.DIFFERENCE, block, ball)
    handled = Combination("handled", Operation.UNION, hollowed, rod, Frame(translation=(0, 0, block.height / 2)))
    world = Assembly("world")
    world.place(handled, Frame(translation=(10, 0, 0)))
    sizes = {block.width: 4, block.depth: 4, block.height: 4, ball.radius: 1, rod.radius: 1, rod.length: 2}
    points = {(10, 0, 0): False, (11.5, 0, 0): True, (10, 0, 2.5): True, (10, 0, 3.5): False}
    for point, expected in points.items():
        assert _settled(world.closed_inside(handled), {**sizes, **_at(world, point)}) == expected


def test_a_region_can_be_combined_with_itself() -> None:
    """A ball and the same ball moved along x: the two placements of its coordinates are kept apart."""
    ball = Sphere("ball")
    pair = Combination("pair", Operation.UNION, ball, ball, Frame(translation=(3, 0, 0)))
    for point, expected in {(0, 0, 0): True, (3, 0, 0): True, (Fraction(3, 2), 0, 0): False}.items():
        assert _settled(pair.closed_inside, {ball.radius: 1, **_at(pair, point)}) == expected


def test_a_combination_needs_a_name_an_operation_and_a_rigid_frame() -> None:
    """Each mistake is caught when the combination is made."""
    block, ball = Box("block"), Sphere("ball")
    with pytest.raises(ValueError, match="needs a name"):
        Combination("", Operation.UNION, block, ball)
    with pytest.raises(TypeError, match="combined by an Operation, not 'union'"):
        Combination("odd", cast("Operation", "union"), block, ball)
    assert Combination("plain", Operation.UNION, block, ball).frame == IDENTITY


def test_a_combination_reads_back_with_the_regions_it_combines() -> None:
    """A pole less a pin placed by both their sizes, and capped: the same conditions, in the same symbols."""
    pole, pin, cap = Cylinder("pole"), Cylinder("pin"), Frustum("cap")
    frame = Frame((0, 0, pole.length / 2 - pin.radius), OntoRotation(Axis.X))
    pinned = Combination("pinned", Operation.DIFFERENCE, pole, pin, frame)
    capped = Combination("capped", Operation.UNION, pinned, cap, Frame((0, 0, pole.length / 2)))
    again = region_from_dict(json.loads(json.dumps(capped.to_dict())))
    assert isinstance(again, Combination)
    assert again.to_dict() == capped.to_dict()
    assert again.closed_inside == capped.closed_inside
    assert again.open_inside == capped.open_inside


def test_a_region_used_twice_is_written_twice_and_read_as_one() -> None:
    """A ball united with itself, moved: written in both places, read back as two balls with the one ball's symbols."""
    ball = Sphere("ball")
    pair = Combination("pair", Operation.UNION, ball, ball, Frame((3, 0, 0)))
    written = pair.to_dict()
    assert written["first"] == written["second"]
    assert "frame" in written
    assert region_from_dict(written).closed_inside == pair.closed_inside
    assert "frame" not in Combination("same", Operation.UNION, ball, ball).to_dict()


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"kind": "rounded", "name": "r", "id": "3f2a9c1e"}, "is not a region: its kind is none of box, sphere"),
        (
            {**Combination("cut", Operation.DIFFERENCE, Box("a"), Box("b")).to_dict(), "operation": "xor"},
            "is not a combination of two regions",
        ),
        (
            {**Combination("cut", Operation.DIFFERENCE, Box("a"), Box("b")).to_dict(), "first": {"kind": "box"}},
            "is not a region of kind 'box'",
        ),
    ],
    ids=["unknown kind", "unknown operation", "broken first"],
)
def test_what_is_not_a_region_is_refused(entry: Json, message: str) -> None:
    """Only the kinds of region the package provides are read, a region of one's own by its own ``from_dict``."""
    with pytest.raises(ValueError, match=message):
        region_from_dict(entry)
