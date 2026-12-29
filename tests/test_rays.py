"""Rays cast at an assembly: the first region each meets, how far along, and the surface's normal there."""

import random

import numpy as np
import pytest
import sympy as sp

from symbolic_design.assembly import Assembly
from symbolic_design.frames import Frame
from symbolic_design.joints import Revolute
from symbolic_design.rays import cast
from symbolic_design.regions.combination import Combination, Operation
from symbolic_design.regions.primitives import Box, Empty, Frustum, HalfSpace, Sphere


def _alone(region: Box | Sphere | Frustum | Combination | HalfSpace | Empty) -> Assembly:
    """An assembly holding only ``region``, where it stands."""
    world = Assembly("world")
    world.place(region, Frame())
    return world


def test_a_ray_meets_a_ball_at_its_surface_facing_back() -> None:
    """Down onto a unit ball from height 5: met at 4, the normal straight up; beside it, nothing is met."""
    ball = Sphere("ball")
    hits = cast(_alone(ball), {ball.radius: 1}, [[0, 0, 5], [3, 0, 5]], [[0, 0, -1], [0, 0, -1]])
    assert hits.distance == pytest.approx([4, np.inf])
    assert hits.normal == pytest.approx(np.array([[0, 0, 1], [0, 0, 0]]))
    assert hits.part.tolist() == [0, -1]


def test_distances_to_balls_agree_with_the_formula_at_random() -> None:
    """Seeded random balls, placed anywhere, and rays from outside aimed near them: the nearer root of the formula.

    A ray from ``o`` along unit ``d`` meets the ball of centre ``c`` and radius ``r`` at the least ``t > 0`` with
    ``|o + t d - c|^2 = r^2``.
    """
    generator = random.Random(20261227)
    met = missed = 0
    for _ in range(10):
        ball = Sphere("ball")
        centre = np.array([generator.uniform(-3, 3) for _ in range(3)])
        radius = generator.uniform(0.5, 2)
        world = Assembly("world")
        world.place(ball, Frame(translation=[float(value) for value in centre]))
        origins = np.array([[generator.uniform(-10, 10) for _ in range(3)] for _ in range(50)])
        origins = origins[np.linalg.norm(origins - centre, axis=1) > radius]
        aims = centre + np.array([[generator.gauss(0, radius) for _ in range(3)] for _ in range(len(origins))])
        directions = (aims - origins) / np.linalg.norm(aims - origins, axis=1, keepdims=True)
        hits = cast(world, {ball.radius: radius}, origins, directions)
        towards = np.sum((centre - origins) * directions, axis=1)
        clearance = towards**2 - np.sum((centre - origins) ** 2, axis=1) + radius**2
        expected = np.where((clearance > 0) & (towards > 0), towards - np.sqrt(np.maximum(clearance, 0)), np.inf)
        assert hits.distance == pytest.approx(expected, rel=1e-9)
        met += int(np.isfinite(expected).sum())
        missed += int(np.isinf(expected).sum())
    assert met > 100
    assert missed > 100


def test_a_flush_cut_shows_no_sheet() -> None:
    """A cube of side 2 less its +x half: a ray through where the cut half's face was meets nothing.

    The closed condition holds on a sheet there, which a ray crosses in a single point; beside it, the face that
    is really there is met.
    """
    block, slot = Box("block"), Box("slot")
    cut = Combination("cut", Operation.DIFFERENCE, block, slot, Frame(translation=(block.width / 2, 0, 0)))
    sizes = {block.width: 2, block.depth: 2, block.height: 2, slot.width: 2, slot.depth: 2, slot.height: 2}
    hits = cast(_alone(cut), sizes, [[0.5, 5, 0], [-0.5, 5, 0]], [[0, -1, 0], [0, -1, 0]])
    assert hits.distance == pytest.approx([np.inf, 4])
    assert hits.normal[1] == pytest.approx([0, 1, 0])


def test_a_ray_along_the_face_two_parts_share_meets_their_top() -> None:
    """Two cubes of side 2 face to face along x = 1: a ray down that face is in their union from the top on."""
    left, right = Box("left"), Box("right")
    row = Combination("row", Operation.UNION, left, right, Frame(translation=(left.width, 0, 0)))
    sizes = {left.width: 2, left.depth: 2, left.height: 2, right.width: 2, right.depth: 2, right.height: 2}
    hits = cast(_alone(row), sizes, [1, 0, 5], [[0, 0, -1]])
    assert hits.distance == pytest.approx([4])
    assert hits.normal[0] == pytest.approx([0, 0, 1])


def test_the_nearer_part_is_met() -> None:
    """A ball behind a block, seen through it: the block is met; past its side, the ball."""
    block, ball = Box("block"), Sphere("ball")
    world = Assembly("world")
    world.place(block, Frame())
    world.place(ball, Frame(translation=(0, 0, -5)))
    sizes = {block.width: 2, block.depth: 2, block.height: 2, ball.radius: 3}
    hits = cast(world, sizes, [[0, 0, 5], [2, 0, 5]], [[0, 0, -1], [0, 0, -1]])
    assert hits.part.tolist() == [0, 1]
    assert hits.distance == pytest.approx([4, 10 - np.sqrt(5)])


def test_an_unbounded_region_is_met_or_missed() -> None:
    """Everything below z = 0, from height 2: met going down, missed going up, and met at once from below."""
    hits = cast(_alone(HalfSpace("ground")), {}, [[0, 0, 2], [0, 0, 2], [0, 0, -1]], [[0, 0, -1], [0, 0, 1], [1, 0, 0]])
    assert hits.distance == pytest.approx([2, np.inf, 0])
    assert hits.normal == pytest.approx(np.array([[0, 0, 1], [0, 0, 0], [-1, 0, 0]]))


def test_the_empty_region_is_never_met() -> None:
    """Alone it is missed; started from, the union is met where what was added to it is."""
    assert cast(_alone(Empty("nothing")), {}, [[0, 0, 5]], [[0, 0, -1]]).part.tolist() == [-1]
    block = Box("block")
    started = Combination("started", Operation.UNION, Empty("nothing"), block, Frame(translation=(5, 0, 0)))
    hits = cast(_alone(started), {block.width: 2, block.depth: 2, block.height: 2}, [[-10, 0, 0]], [[1, 0, 0]])
    assert hits.distance == pytest.approx([14])
    assert hits.part.tolist() == [0]


def test_a_ray_meets_a_frustum_at_the_radius_of_its_height() -> None:
    """Rays level with the axis, near the ends and halfway, meet the side at the radius of their height.

    The frustum narrows going up, so its side faces up a little as well as out.
    """
    taper = Frustum("taper")
    sizes = {taper.bottom_radius: 2, taper.top_radius: 1, taper.length: 4}
    heights = [-1.5, 0.0, 1.5]
    hits = cast(_alone(taper), sizes, [[-5, 0, height] for height in heights], [[1, 0, 0]] * 3)
    assert hits.distance == pytest.approx([5 - (1.5 - height / 4) for height in heights])
    facing = np.array([-1, 0, 1 / 4]) / np.linalg.norm([-1, 0, 1 / 4])
    assert hits.normal == pytest.approx(np.array([facing] * 3))


def test_a_missing_value_is_named() -> None:
    """A ray cannot be cast at a region of unknown size."""
    ball = Sphere("ball")
    with pytest.raises(ValueError, match=r"to cast rays at ball, give values for ball\.radius#[0-9a-f]{12}"):
        cast(_alone(ball), {}, [0, 0, 5], [[0, 0, -1]])


def test_a_joint_moves_what_rays_meet() -> None:
    """A ball welded 3 out along x on a small hub, the hub turning about z: rays down y find the ball where it swung.

    A joint turns its region about the region's own origin, so the ball swings round the hub's centre, not its own.
    """
    hub, ball, turn = Box("hub"), Sphere("ball"), Revolute("turn")
    world = Assembly("world")
    world.place(hub, Frame(), joint=turn)
    world.place(ball, Frame(translation=(3, 0, 0)), on=hub)
    sizes = {hub.width: 0.5, hub.depth: 0.5, hub.height: 0.5, ball.radius: 1}
    origins, directions = [[3, 10, 0], [0, 10, 0]], [[0, -1, 0], [0, -1, 0]]
    unturned = cast(world, {**sizes, turn.angle: 0}, origins, directions)
    turned = cast(world, {**sizes, turn.angle: sp.pi / 2}, origins, directions)
    assert unturned.part.tolist() == [1, 0]
    assert unturned.distance == pytest.approx([9, 9.75])
    assert turned.part.tolist()[1] == 1
    assert turned.distance == pytest.approx([np.inf, 6])
