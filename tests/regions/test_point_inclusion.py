"""Being inside a primitive, and in its interior: closed and open polynomial conditions on its own coordinates."""

import random
from collections.abc import Callable
from fractions import Fraction

import pytest
import sympy as sp

from symbolic_design.exact import Value
from symbolic_design.regions.primitives import Box, Cylinder, Primitive, Sphere
from symbolic_design.regions.region import Region
from symbolic_design.substitution import substitute

#: A primitive with random exact sizes, and an independent reckoning of how far a point is inside it at those sizes:
#: margins that are all at least zero inside, and all above zero in the interior.
Drawn = tuple[Primitive, dict[sp.Dummy, Value], Callable[[Fraction, Fraction, Fraction], tuple[Fraction, ...]]]


def _at(region: Region, x: Value, y: Value, z: Value) -> dict[sp.Dummy, Value]:
    """The substitution putting the point ``(x, y, z)`` for ``region``'s coordinates."""
    return {region.x: x, region.y: y, region.z: z}


def _size(rng: random.Random) -> Fraction:
    """A random positive size."""
    return Fraction(rng.randint(1, 20), rng.randint(1, 5))


def _box(rng: random.Random) -> Drawn:
    """A box of random sizes, and how far a point is within half of each size of the centre."""
    box = Box("block")
    width, depth, height = _size(rng), _size(rng), _size(rng)

    def margins(x: Fraction, y: Fraction, z: Fraction) -> tuple[Fraction, ...]:
        """How far within half the width, depth and height, along each axis."""
        return width / 2 - abs(x), depth / 2 - abs(y), height / 2 - abs(z)

    return box, {box.width: width, box.depth: depth, box.height: height}, margins


def _sphere(rng: random.Random) -> Drawn:
    """A sphere of random radius, and how far a point is within it."""
    sphere = Sphere("ball")
    radius = _size(rng)

    def margins(x: Fraction, y: Fraction, z: Fraction) -> tuple[Fraction, ...]:
        """How much the radius squared exceeds the distance from the centre squared."""
        return (radius * radius - x * x - y * y - z * z,)

    return sphere, {sphere.radius: radius}, margins


def _cylinder(rng: random.Random) -> Drawn:
    """A cylinder of random sizes, and how far a point is within it."""
    cylinder = Cylinder("rod")
    radius, length = _size(rng), _size(rng)

    def margins(x: Fraction, y: Fraction, z: Fraction) -> tuple[Fraction, ...]:
        """How far within the radius of the axis (squared), and within half the length of the centre along it."""
        return radius * radius - x * x - y * y, length / 2 - abs(z)

    return cylinder, {cylinder.radius: radius, cylinder.length: length}, margins


def test_coordinates_are_real_symbols_of_the_part_s_own() -> None:
    """Each part's coordinates are real Dummies labelled with its name, apart from every other part's."""
    first, second = Sphere("ball"), Sphere("ball")
    coordinates = [first.x, first.y, first.z]
    assert [str(coordinate) for coordinate in coordinates] == ["_ball.x", "_ball.y", "_ball.z"]
    assert all(isinstance(coordinate, sp.Dummy) and coordinate.is_real for coordinate in coordinates)
    assert not {first.x, first.y, first.z} & {second.x, second.y, second.z}


def test_being_inside_is_in_the_part_s_coordinates_and_dimensions() -> None:
    """Nothing but the part's own symbols appear, inside or in the interior."""
    box, sphere, cylinder = Box("block"), Sphere("ball"), Cylinder("rod")
    assert box.closed_inside.free_symbols == {box.x, box.y, box.z, box.width, box.depth, box.height}
    assert sphere.closed_inside.free_symbols == {sphere.x, sphere.y, sphere.z, sphere.radius}
    assert cylinder.closed_inside.free_symbols == {cylinder.x, cylinder.y, cylinder.z, cylinder.radius, cylinder.length}
    for part in (box, sphere, cylinder):
        assert part.open_inside.free_symbols == part.closed_inside.free_symbols


@pytest.mark.parametrize("draw", [_box, _sphere, _cylinder])
def test_being_inside_matches_the_shape_at_random_sizes_and_points(draw: Callable[[random.Random], Drawn]) -> None:
    """Seeded random exact sizes and points: both conditions settle, and agree with an independent reckoning.

    Points are drawn near the sizes, so that at least a tenth of them fall inside each kind of primitive.
    """
    rng = random.Random(20261225)
    for _ in range(30):
        part, sizes, margins = draw(rng)
        for _ in range(10):
            x, y, z = (Fraction(rng.randint(-8, 8), rng.randint(1, 3)) for _ in range(3))
            least = min(margins(x, y, z))
            point = {**sizes, **_at(part, x, y, z)}
            expected_closed, expected_open = sp.sympify(least >= 0), sp.sympify(least > 0)
            assert substitute(part.closed_inside, point) == expected_closed
            assert substitute(part.open_inside, point) == expected_open


def test_being_inside_is_polynomial_closed_and_its_interior_open() -> None:
    """Every inequality is between polynomials in the coordinates and dimensions: non-strict inside, strict in the
    interior.
    """
    for part in (Box("block"), Sphere("ball"), Cylinder("rod")):
        for condition, relation in ((part.closed_inside, sp.Le), (part.open_inside, sp.Lt)):
            inequalities = condition.atoms(sp.Rel)
            assert inequalities
            for inequality in inequalities:
                assert isinstance(inequality, relation)
                left, right = inequality.lhs, inequality.rhs
                assert isinstance(left, sp.Expr)
                assert isinstance(right, sp.Expr)
                assert (left - right).is_polynomial()


def test_the_centre_is_in_every_primitive_whatever_its_sizes() -> None:
    """Dimensions are positive, so the centre is in without any sizes given."""
    regions: list[Region] = [Box("block"), Sphere("ball"), Cylinder("rod")]
    assert [substitute(region.closed_inside, _at(region, 0, 0, 0)) for region in regions] == [sp.true, sp.true, sp.true]
    assert [substitute(region.open_inside, _at(region, 0, 0, 0)) for region in regions] == [sp.true, sp.true, sp.true]


def test_the_boundary_is_in_but_not_in_the_interior_whatever_the_sizes() -> None:
    """A box's corner, a sphere's pole and a cylinder's rim are in, and not in the interior: primitives are closed."""
    box, sphere, cylinder = Box("block"), Sphere("ball"), Cylinder("rod")
    points = [
        (box, _at(box, box.width / 2, -box.depth / 2, box.height / 2)),
        (sphere, _at(sphere, 0, 0, -sphere.radius)),
        (cylinder, _at(cylinder, cylinder.radius, 0, cylinder.length / 2)),
    ]
    for part, point in points:
        assert substitute(part.closed_inside, point) == sp.true
        assert substitute(part.open_inside, point) == sp.false


def test_floats_are_read_as_the_decimals_they_print_as() -> None:
    """(0.09, 0.4, 0) is exactly on the sphere of radius 0.41, although in floats 0.09² + 0.4² > 0.41²."""
    assert 0.09**2 + 0.4**2 > 0.41**2
    sphere = Sphere("ball")
    assert substitute(sphere.closed_inside, {sphere.radius: 0.41, **_at(sphere, 0.09, 0.4, 0)}) == sp.true


def test_a_part_is_placed_in_another_s_coordinates_by_substitution() -> None:
    """A ball centred 3 along a block's x axis: its condition in the block's coordinates, and what is in both."""
    block, ball = Box("block"), Sphere("ball")
    placed = substitute(ball.closed_inside, _at(ball, block.x - 3, block.y, block.z))
    assert placed.free_symbols == {block.x, block.y, block.z, ball.radius}
    both = sp.And(block.closed_inside, placed)
    sizes = {block.width: 4, block.depth: 2, block.height: 2, ball.radius: 2}
    assert substitute(both, {**sizes, **_at(block, 2, 0, 0)}) == sp.true
    assert substitute(both, {**sizes, **_at(block, 0, 0, 0)}) == sp.false
    assert substitute(both, {**sizes, **_at(block, 3, 0, 0)}) == sp.false


def test_a_bool_is_not_a_coordinate() -> None:
    """True is not the number one here."""
    ball = Sphere("ball")
    with pytest.raises(TypeError, match="a bool is not a value"):
        substitute(ball.closed_inside, _at(ball, True, 0, 0))
