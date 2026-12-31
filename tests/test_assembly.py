"""Assemblies: regions placed by frames and joints on each other, composed down to the assembly's own coordinates."""

import json
import random
from collections.abc import Sequence
from fractions import Fraction

import pytest
import sympy as sp

from symbolic_design.assembly import Assembly, Edge
from symbolic_design.directions import Axis, Normalized
from symbolic_design.exact import Value
from symbolic_design.frames import IDENTITY, Frame
from symbolic_design.joints import Prismatic, Revolute
from symbolic_design.regions.primitives import Box, Cylinder, Sphere
from symbolic_design.regions.region import Region
from symbolic_design.rotations import RowsRotation, TurnRotation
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
    """A random exact rigid frame with rational entries: a turn about z, a quarter turns about x, and a move."""
    cosine, sine = rng.choice(_TURNS)
    sign = rng.choice((1, -1))
    about_z = sp.Matrix([[cosine, -sign * sine, 0], [sign * sine, cosine, 0], [0, 0, 1]])
    about_x = sp.rot_axis1(sp.pi / 2 * rng.randint(0, 3))
    move = [Fraction(rng.randint(-6, 6), rng.randint(1, 3)) for _ in range(3)]
    return Frame(translation=move, rotation=RowsRotation(about_z * about_x))


def test_an_assembly_has_coordinates_of_its_own() -> None:
    """Real symbols named by the assembly's name and id."""
    world = Assembly("world")
    assert [str(coordinate) for coordinate in (world.x, world.y, world.z)] == [
        f"world.{axis}#{world.id}" for axis in "xyz"
    ]
    assert all(coordinate.is_real for coordinate in (world.x, world.y, world.z))


def test_placing_records_an_edge_and_nothing_else() -> None:
    """Regions are kept in the order placed, each by an edge from its parent; the regions themselves are untouched."""
    world = Assembly("world")
    block, ball = Box("block"), Sphere("ball")
    resting = Frame(translation=(0, 0, block.height / 2))
    beside = Frame(translation=(block.width / 2 + ball.radius, 0, 0))
    world.place(block, resting)
    world.place(ball, beside, on=block)
    assert world.regions == (block, ball)
    assert world.edges == (Edge(world, block, resting), Edge(block, ball, beside))


def test_frames_compose_down_the_edges() -> None:
    """A rod on a ball on a block: the rod's frame in the assembly is the product of the three edges' frames."""
    world = Assembly("world")
    block, ball, rod = Box("block"), Sphere("ball"), Cylinder("rod")
    frames = [
        Frame(translation=(block.width / 2, 0, block.height / 2)),
        Frame(translation=(ball.radius, 0, 0), rotation=RowsRotation(sp.rot_axis3(sp.pi / 2))),
        Frame(translation=(0, 0, rod.length / 2)),
    ]
    world.place(block, frames[0])
    world.place(ball, frames[1], on=block)
    world.place(rod, frames[2], on=ball)
    assert world.frame(block) == frames[0].matrix
    assert world.frame(rod) == frames[0].matrix * frames[1].matrix * frames[2].matrix


def test_being_inside_in_the_assembly_agrees_with_being_inside_in_the_region() -> None:
    """Seeded random chains of exact rigid frames, sizes and points.

    A point of the rod, carried to the assembly's coordinates by the rod's composed frame, is in the rod, and in its
    interior, by the assembly's conditions exactly when it is by the rod's own.
    """
    rng = random.Random(20261225)
    for _ in range(10):
        world = Assembly("world")
        block, ball, rod = Box("block"), Sphere("ball"), Cylinder("rod")
        world.place(block, _rigid_frame(rng))
        world.place(ball, _rigid_frame(rng), on=block)
        world.place(rod, _rigid_frame(rng), on=ball)
        sizes: dict[sp.Symbol, Value] = {rod.radius: Fraction(rng.randint(1, 6), 2), rod.length: rng.randint(1, 8)}
        frame = world.frame(rod)
        for _ in range(10):
            local = [Fraction(rng.randint(-8, 8), 2) for _ in range(3)]
            here, there = {**sizes, **_at(rod, local)}, {**sizes, **_at(world, _carried(frame, local))}
            assert substitute(world.closed_inside(rod), there) == substitute(rod.closed_inside, here)
            assert substitute(world.open_inside(rod), there) == substitute(rod.open_inside, here)


def test_being_inside_is_in_the_assembly_s_coordinates() -> None:
    """The region's own coordinates are gone; the assembly's and the dimensions remain."""
    world = Assembly("world")
    block, ball = Box("block"), Sphere("ball")
    world.place(block, IDENTITY)
    world.place(ball, Frame(translation=(block.width, 0, 0)), on=block)
    assert world.closed_inside(ball).free_symbols == {world.x, world.y, world.z, ball.radius, block.width}
    assert world.open_inside(ball).free_symbols == world.closed_inside(ball).free_symbols


def test_a_region_is_placed_once() -> None:
    """Each region has one parent: an assembly is a tree."""
    world = Assembly("world")
    block = Box("block")
    world.place(block, IDENTITY)
    with pytest.raises(ValueError, match="block is already placed in world"):
        world.place(block, IDENTITY)


def test_a_parent_is_placed_before_its_children() -> None:
    """Placing on a region that is not in the assembly would leave the child unattached."""
    world = Assembly("world")
    with pytest.raises(ValueError, match="place block in world before placing on it"):
        world.place(Sphere("ball"), IDENTITY, on=Box("block"))


def test_only_placed_regions_have_frames() -> None:
    """Asking about a region the assembly does not hold is an error, not an identity frame."""
    world = Assembly("world")
    ball = Sphere("ball")
    with pytest.raises(ValueError, match="ball is not placed in world"):
        world.frame(ball)
    with pytest.raises(ValueError, match="ball is not placed in world"):
        world.closed_inside(ball)
    with pytest.raises(ValueError, match="ball is not placed in world"):
        world.open_inside(ball)


def test_a_joint_moves_its_region_after_the_frame_places_it() -> None:
    """An arm turned by a joint on a post, a slider on the arm: frames compose through each joint's motion."""
    world = Assembly("world")
    post, arm, slider = Box("post"), Box("arm"), Sphere("slider")
    turn, slide = Revolute("turn"), Prismatic("slide", Axis.X)
    up, out = Frame(translation=(0, 0, 1)), Frame(translation=(2, 0, 0))
    world.place(post, IDENTITY)
    world.place(arm, up, on=post, joint=turn)
    world.place(slider, out, on=arm, joint=slide)
    assert world.edges[1] == Edge(post, arm, up, turn)
    assert world.frame(arm) == up.matrix * turn.motion
    difference = world.frame(slider) - up.matrix * turn.motion * out.matrix * slide.motion
    assert difference.applyfunc(sp.expand) == sp.zeros(4, 4)
    assert world.joints == (turn, slide)


def test_being_inside_follows_the_joints() -> None:
    """The slider, 2 out along the arm and slid 1 more, sits at (0, 3, 1) once the arm turns a quarter about z."""
    world = Assembly("world")
    post, arm, slider = Box("post"), Box("arm"), Sphere("slider")
    turn, slide = Revolute("turn"), Prismatic("slide", Axis.X)
    world.place(post, IDENTITY)
    world.place(arm, Frame(translation=(0, 0, 1)), on=post, joint=turn)
    world.place(slider, Frame(translation=(2, 0, 0)), on=arm, joint=slide)
    pose = {turn.angle: sp.pi / 2, slide.displacement: 1, slider.radius: Fraction(1, 2)}
    inside = world.closed_inside(slider)
    assert substitute(inside, {**pose, **_at(world, (0, 3, 1))}) == sp.true
    assert substitute(inside, {**pose, **_at(world, (3, 0, 1))}) == sp.false
    assert substitute(inside, {**pose, turn.angle: 0, **_at(world, (3, 0, 1))}) == sp.true


def test_a_region_placed_without_a_joint_is_welded() -> None:
    """No joint, no motion: the edge's placement is its frame, and the assembly lists no joints."""
    world = Assembly("world")
    block = Box("block")
    frame = Frame(translation=(1, 2, 3))
    world.place(block, frame)
    assert world.edges[0].placement == frame.matrix
    assert world.joints == ()


def test_a_joint_moves_one_region() -> None:
    """One joint, one variable, one region moved by it."""
    world = Assembly("world")
    turn = Revolute("turn")
    world.place(Box("first"), IDENTITY, joint=turn)
    with pytest.raises(ValueError, match="turn already moves a region of world"):
        world.place(Box("second"), IDENTITY, joint=turn)


def test_an_assembly_needs_a_name() -> None:
    """Without a name its coordinates would have no label."""
    with pytest.raises(ValueError, match="needs a name"):
        Assembly("")


def _robot() -> Assembly:
    """A post on the ground, an arm turned on it, a slider along the arm, and a ball on that."""
    world = Assembly("world")
    post, arm, slider, ball = Box("post"), Box("arm"), Box("slider"), Sphere("ball")
    world.place(post, Frame((0, 0, post.height / 2)))
    on_post = Frame((0, 0, post.height / 2), TurnRotation(Axis.X, sp.pi / 2))
    world.place(arm, on_post, on=post, joint=Revolute("turn", -Axis.Y))
    world.place(slider, Frame((arm.width / 2, 0, 0)), on=arm, joint=Prismatic("slide", Normalized(1, 0, 1)))
    world.place(ball, IDENTITY, on=slider)
    return world


def test_an_assembly_reads_back_with_its_frames_and_joints() -> None:
    """Every region is placed again on the same parent, by the same frame and joint, in the same symbols."""
    world = _robot()
    again = Assembly.from_dict(json.loads(json.dumps(world.to_dict())))
    assert again.to_dict() == world.to_dict()
    assert (again.x, again.y, again.z) == (world.x, world.y, world.z)
    for before, after in zip(world.regions, again.regions, strict=True):
        assert again.frame(after) == world.frame(before)
        assert again.closed_inside(after) == world.closed_inside(before)
    assert [joint.variables for joint in again.joints] == [joint.variables for joint in world.joints]


def test_an_edge_names_the_region_it_is_on_by_its_id() -> None:
    """The first edge is on the assembly, so names nothing; the others name their parents' ids."""
    world = _robot()
    edges = world.to_dict()["edges"]
    assert isinstance(edges, list)
    assert [edge.get("on") for edge in edges if isinstance(edge, dict)] == [
        None,
        *(edge.parent.id for edge in world.edges[1:] if not isinstance(edge.parent, Assembly)),
    ]


def test_no_two_regions_placed_share_an_id() -> None:
    """An edge names its parent by its id, so two regions of one id cannot both be placed."""
    world = Assembly("world")
    world.place(Box("block", id="3f2a9c1e"), IDENTITY)
    with pytest.raises(ValueError, match="a region with ball's id, 3f2a9c1e, is already placed in world"):
        world.place(Sphere("ball", id="3f2a9c1e"), IDENTITY)


@pytest.mark.parametrize(
    ("edge", "message"),
    [
        ({"child": Box("block").to_dict(), "on": "0badf00d"}, "is on '0badf00d', which is no region placed before it"),
        ({"child": Box("block").to_dict(), "weld": True}, "is not an edge"),
        ({"child": Box("block").to_dict(), "joint": {"kind": "screw"}}, "is not a joint"),
    ],
    ids=["unknown parent", "unknown field", "unknown joint"],
)
def test_what_is_not_an_assembly_is_refused(edge: Json, message: str) -> None:
    """Every edge is a child, on the assembly or a region placed before, by a frame and a joint it may have."""
    with pytest.raises(ValueError, match=message):
        Assembly.from_dict({"kind": "assembly", "name": "world", "id": "3f2a9c1e", "edges": [edge]})
