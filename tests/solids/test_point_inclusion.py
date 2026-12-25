"""Being inside a primitive: a closed, polynomial condition on its own coordinates, settled by substitution."""

import random
from collections.abc import Callable
from fractions import Fraction

import pytest
import sympy as sp

from symbolic_design.exact import Value
from symbolic_design.solids.primitives import Box, Cylinder, Primitive, Sphere
from symbolic_design.solids.solid import Solid
from symbolic_design.substitution import substitute

#: A primitive with random exact sizes, and an independent test of whether a point is in it at those sizes.
Drawn = tuple[Primitive, dict[sp.Dummy, Value], Callable[[Fraction, Fraction, Fraction], bool]]


def _at(solid: Solid, x: Value, y: Value, z: Value) -> dict[sp.Dummy, Value]:
    """The substitution putting the point ``(x, y, z)`` for ``solid``'s coordinates."""
    return {solid.x: x, solid.y: y, solid.z: z}


def _size(rng: random.Random) -> Fraction:
    """A random positive size."""
    return Fraction(rng.randint(1, 20), rng.randint(1, 5))


def _box(rng: random.Random) -> Drawn:
    """A box of random sizes, and whether a point is within half of each size of the centre."""
    box = Box("block")
    width, depth, height = _size(rng), _size(rng), _size(rng)

    def inside(x: Fraction, y: Fraction, z: Fraction) -> bool:
        """Within half the width, depth and height, along each axis."""
        return abs(x) <= width / 2 and abs(y) <= depth / 2 and abs(z) <= height / 2

    return box, {box.width: width, box.depth: depth, box.height: height}, inside


def _sphere(rng: random.Random) -> Drawn:
    """A sphere of random radius, and whether a point is within it."""
    sphere = Sphere("ball")
    radius = _size(rng)

    def inside(x: Fraction, y: Fraction, z: Fraction) -> bool:
        """No further than the radius from the centre."""
        return x * x + y * y + z * z <= radius * radius

    return sphere, {sphere.radius: radius}, inside


def _cylinder(rng: random.Random) -> Drawn:
    """A cylinder of random sizes, and whether a point is within it."""
    cylinder = Cylinder("rod")
    radius, length = _size(rng), _size(rng)

    def inside(x: Fraction, y: Fraction, z: Fraction) -> bool:
        """Within the radius of the axis, and half the length of the centre along it."""
        return x * x + y * y <= radius * radius and abs(z) <= length / 2

    return cylinder, {cylinder.radius: radius, cylinder.length: length}, inside


def test_coordinates_are_real_symbols_of_the_part_s_own() -> None:
    """Each part's coordinates are real Dummies labelled with its name, apart from every other part's."""
    first, second = Sphere("ball"), Sphere("ball")
    coordinates = [first.x, first.y, first.z]
    assert [str(coordinate) for coordinate in coordinates] == ["_ball.x", "_ball.y", "_ball.z"]
    assert all(isinstance(coordinate, sp.Dummy) and coordinate.is_real for coordinate in coordinates)
    assert not {first.x, first.y, first.z} & {second.x, second.y, second.z}


def test_being_inside_is_in_the_part_s_coordinates_and_dimensions() -> None:
    """Nothing but the part's own symbols appear."""
    box, sphere, cylinder = Box("block"), Sphere("ball"), Cylinder("rod")
    assert box.inside.free_symbols == {box.x, box.y, box.z, box.width, box.depth, box.height}
    assert sphere.inside.free_symbols == {sphere.x, sphere.y, sphere.z, sphere.radius}
    assert cylinder.inside.free_symbols == {cylinder.x, cylinder.y, cylinder.z, cylinder.radius, cylinder.length}


@pytest.mark.parametrize("draw", [_box, _sphere, _cylinder])
def test_being_inside_matches_the_shape_at_random_sizes_and_points(draw: Callable[[random.Random], Drawn]) -> None:
    """Seeded random exact sizes and points: the condition settles, and agrees with an independent test.

    Points are drawn near the sizes, so that at least a tenth of them fall inside each kind of primitive.
    """
    rng = random.Random(20261225)
    for _ in range(30):
        part, sizes, inside = draw(rng)
        for _ in range(10):
            x, y, z = (Fraction(rng.randint(-8, 8), rng.randint(1, 3)) for _ in range(3))
            expected = sp.true if inside(x, y, z) else sp.false
            assert substitute(part.inside, {**sizes, **_at(part, x, y, z)}) == expected


def test_being_inside_is_polynomial_and_closed() -> None:
    """Every inequality is a non-strict one between polynomials in the coordinates and the dimensions."""
    for part in (Box("block"), Sphere("ball"), Cylinder("rod")):
        inequalities = part.inside.atoms(sp.Rel)
        assert inequalities
        for inequality in inequalities:
            assert isinstance(inequality, sp.Le)
            left, right = inequality.lhs, inequality.rhs
            assert isinstance(left, sp.Expr)
            assert isinstance(right, sp.Expr)
            assert (left - right).is_polynomial()


def test_the_centre_is_in_every_primitive_whatever_its_sizes() -> None:
    """Dimensions are positive, so the centre is in without any sizes given."""
    solids: list[Solid] = [Box("block"), Sphere("ball"), Cylinder("rod")]
    assert [substitute(solid.inside, _at(solid, 0, 0, 0)) for solid in solids] == [sp.true, sp.true, sp.true]


def test_the_boundary_is_in_whatever_the_sizes() -> None:
    """A box's corner, a sphere's pole and a cylinder's rim are in: primitives are closed."""
    box, sphere, cylinder = Box("block"), Sphere("ball"), Cylinder("rod")
    assert substitute(box.inside, _at(box, box.width / 2, -box.depth / 2, box.height / 2)) == sp.true
    assert substitute(sphere.inside, _at(sphere, 0, 0, -sphere.radius)) == sp.true
    assert substitute(cylinder.inside, _at(cylinder, cylinder.radius, 0, cylinder.length / 2)) == sp.true


def test_floats_are_read_as_the_decimals_they_print_as() -> None:
    """(0.09, 0.4, 0) is exactly on the sphere of radius 0.41, although in floats 0.09² + 0.4² > 0.41²."""
    assert 0.09**2 + 0.4**2 > 0.41**2
    sphere = Sphere("ball")
    assert substitute(sphere.inside, {sphere.radius: 0.41, **_at(sphere, 0.09, 0.4, 0)}) == sp.true


def test_a_part_is_placed_in_another_s_coordinates_by_substitution() -> None:
    """A ball centred 3 along a block's x axis: its condition in the block's coordinates, and what is in both."""
    block, ball = Box("block"), Sphere("ball")
    placed = substitute(ball.inside, _at(ball, block.x - 3, block.y, block.z))
    assert placed.free_symbols == {block.x, block.y, block.z, ball.radius}
    both = sp.And(block.inside, placed)
    sizes = {block.width: 4, block.depth: 2, block.height: 2, ball.radius: 2}
    assert substitute(both, {**sizes, **_at(block, 2, 0, 0)}) == sp.true
    assert substitute(both, {**sizes, **_at(block, 0, 0, 0)}) == sp.false
    assert substitute(both, {**sizes, **_at(block, 3, 0, 0)}) == sp.false


def test_a_bool_is_not_a_coordinate() -> None:
    """True is not the number one here."""
    ball = Sphere("ball")
    with pytest.raises(TypeError, match="a bool is not a value"):
        substitute(ball.inside, _at(ball, True, 0, 0))
