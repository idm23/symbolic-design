"""Meshes of primitives: centred, on the surface, closed, facing out, and placed by a frame; none of a half-space."""

import math
import random
from collections import Counter
from collections.abc import Callable

import numpy as np
import pytest
import sympy as sp

from symbolic_design.exact import Value
from symbolic_design.frames import Frame
from symbolic_design.regions.combination import Combination, Operation
from symbolic_design.regions.primitives import Box, Cylinder, Frustum, HalfSpace, Primitive, Sphere
from symbolic_design.rotations import RowsRotation
from symbolic_design.views.mesh import Mesh, mesh

#: A primitive with values for its sizes.
Sized = Callable[[], tuple[Primitive, dict[sp.Symbol, Value]]]


def _box() -> tuple[Primitive, dict[sp.Symbol, Value]]:
    """A box two by three by a half."""
    box = Box("block")
    return box, {box.width: 2, box.depth: 3, box.height: 0.5}


def _sphere() -> tuple[Primitive, dict[sp.Symbol, Value]]:
    """A sphere of radius one and a half."""
    sphere = Sphere("ball")
    return sphere, {sphere.radius: 1.5}


def _cylinder() -> tuple[Primitive, dict[sp.Symbol, Value]]:
    """A cylinder of radius a half and length four."""
    cylinder = Cylinder("rod")
    return cylinder, {cylinder.radius: 0.5, cylinder.length: 4}


def _frustum() -> tuple[Primitive, dict[sp.Symbol, Value]]:
    """A frustum narrowing from radius one to a quarter over length two."""
    frustum = Frustum("taper")
    return frustum, {frustum.bottom_radius: 1, frustum.top_radius: 0.25, frustum.length: 2}


def _volume(surface: Mesh) -> float:
    """The volume ``surface`` encloses, by the divergence theorem: positive when its triangles face out."""
    return float(np.linalg.det(surface.vertices[surface.triangles]).sum() / 6)


def test_a_box_is_its_eight_corners_about_its_centre() -> None:
    """Every vertex of a box's mesh is a corner, every corner is there, and the volume is exact."""
    box = Box("block")
    surface = mesh(box, {box.width: 2, box.depth: 3, box.height: 0.5})
    corners = {(x, y, z) for x in (-1.0, 1.0) for y in (-1.5, 1.5) for z in (-0.25, 0.25)}
    assert {tuple(vertex) for vertex in surface.vertices.tolist()} == corners
    assert _volume(surface) == pytest.approx(3.0)


def test_a_sphere_is_drawn_on_its_surface() -> None:
    """Every vertex is at the radius, and the mesh, inside the sphere, falls short of its volume by under 1%."""
    sphere = Sphere("ball")
    surface = mesh(sphere, {sphere.radius: 1.5})
    assert np.linalg.norm(surface.vertices, axis=1) == pytest.approx(1.5)
    exact = 4 / 3 * math.pi * 1.5**3
    assert 0.99 * exact < _volume(surface) < exact


def test_a_cylinder_is_a_centred_prism_on_a_polygon_in_its_circle() -> None:
    """Rim vertices are at the radius on the two ends, and the volume is that of the inscribed prism."""
    cylinder = Cylinder("rod")
    surface = mesh(cylinder, {cylinder.radius: 0.5, cylinder.length: 4}, segments=12)
    distances = np.linalg.norm(surface.vertices[:, :2], axis=1)
    assert set(np.round(distances, 12).tolist()) == {0.0, 0.5}
    assert set(surface.vertices[:, 2].tolist()) == {-2.0, 2.0}
    assert _volume(surface) == pytest.approx(12 / 2 * 0.5**2 * math.sin(2 * math.pi / 12) * 4)


@pytest.mark.parametrize("sized", [_box, _sphere, _cylinder, _frustum])
@pytest.mark.parametrize("segments", [3, 4, 7, 64])
def test_a_mesh_is_closed_and_faces_out(sized: Sized, segments: int) -> None:
    """With repeated vertices joined, every edge is crossed once each way, and the enclosed volume is positive."""
    part, sizes = sized()
    surface = mesh(part, sizes, segments)
    positions = [tuple(vertex) for vertex in np.round(surface.vertices, 9).tolist()]
    joined = [positions.index(position) for position in positions]
    edges = Counter(
        (joined[start], joined[end])
        for triangle in surface.triangles.tolist()
        for start, end in zip(triangle, [*triangle[1:], triangle[0]], strict=True)
    )
    assert all(count == 1 and edges[(end, start)] == 1 for (start, end), count in edges.items())
    assert _volume(surface) > 0


@pytest.mark.parametrize("sized", [_box, _sphere, _cylinder, _frustum])
def test_a_frame_places_the_mesh(sized: Sized) -> None:
    """Placed by a seeded random rigid frame, each vertex is the frame applied to the unplaced vertex."""
    rng = random.Random(20261224)
    part, sizes = sized()
    local = mesh(part, sizes).vertices
    for _ in range(5):
        first, tilt = (sp.pi * sp.Rational(rng.randint(0, 23), 12) for _ in range(2))
        rotation = sp.rot_axis3(first) * sp.rot_axis1(tilt)
        translation = [rng.randint(-5, 5) for _ in range(3)]
        frame = Frame(translation=translation, rotation=RowsRotation(rotation))
        expected = local @ np.array(rotation, dtype=np.float64).T + np.array(translation, dtype=np.float64)
        assert mesh(part, sizes, frame=frame.matrix).vertices == pytest.approx(expected)


def test_a_frustum_is_a_prism_tapering_between_polygons_in_its_end_circles() -> None:
    """Rim vertices are at each end's radius, and the volume is that of the frustum on the two inscribed polygons."""
    frustum, sizes = _frustum()
    surface = mesh(frustum, sizes, segments=12)
    distances = np.linalg.norm(surface.vertices[:, :2], axis=1)
    rims = {height: set(np.round(distances[surface.vertices[:, 2] == height], 12).tolist()) for height in (-1.0, 1.0)}
    assert rims == {-1.0: {0.0, 1.0}, 1.0: {0.0, 0.25}}
    bottom, top = (12 / 2 * radius**2 * math.sin(2 * math.pi / 12) for radius in (1, 0.25))
    assert _volume(surface) == pytest.approx(2 / 3 * (bottom + top + math.sqrt(bottom * top)))


def test_a_half_space_alone_has_no_mesh() -> None:
    """It runs on forever, alone or joined to a bounded region."""
    ground, ball = HalfSpace("ground"), Sphere("ball")
    with pytest.raises(ValueError, match="ground is unbounded, so has no mesh"):
        mesh(ground, {})
    joined = Combination("joined", Operation.UNION, ball, ground, Frame())
    with pytest.raises(ValueError, match="joined is unbounded, so has no mesh"):
        mesh(joined, {ball.radius: 1})


def test_a_block_cut_flat_by_a_turned_half_space_is_drawn() -> None:
    """A unit cube cut by the half-space turned a quarter about x, so its plane is y = 0: the half with y >= 0 is left.

    Turned, the half-space is unbounded along x and z and on one side along y, and the cube bounds what is left.
    """
    block, ground = Box("block"), HalfSpace("ground")
    turned = Frame(rotation=RowsRotation(sp.rot_axis1(sp.pi / 2)))
    halved = Combination("halved", Operation.DIFFERENCE, block, ground, turned)
    kept = Combination("kept", Operation.INTERSECTION, block, ground, turned)
    sizes = {block.width: 1, block.depth: 1, block.height: 1}
    for part, low, high in ((halved, 0.0, 0.5), (kept, -0.5, 0.0)):
        vertices = mesh(part, sizes, segments=20).vertices
        assert vertices[:, 1].min() == pytest.approx(low, abs=0.06)
        assert vertices[:, 1].max() == pytest.approx(high, abs=0.06)
        assert vertices[:, [0, 2]].min() == pytest.approx(-0.5, abs=0.06)


def test_a_frame_can_use_its_own_part_s_size() -> None:
    """A ball resting on the ground beside a block: its frame uses the block's width and its own radius."""
    block, ball = Box("block"), Sphere("ball")
    frame = Frame(translation=(block.width / 2 + ball.radius, 0, ball.radius))
    surface = mesh(ball, {ball.radius: 1, block.width: 4}, frame=frame.matrix)
    assert surface.vertices.min(axis=0) == pytest.approx([2.0, -1.0, 0.0])
    assert surface.vertices.max(axis=0) == pytest.approx([4.0, 1.0, 2.0])


def test_sizes_can_be_given_by_relations() -> None:
    """A rod four times as long as it is wide: the chain is followed to numbers."""
    rod = Cylinder("rod")
    surface = mesh(rod, {rod.length: 8 * rod.radius, rod.radius: 0.25})
    assert surface.vertices[:, 2].max() == pytest.approx(1.0)


def test_every_size_needs_a_value() -> None:
    """Sizes left without values are named."""
    rod = Cylinder("rod")
    with pytest.raises(ValueError, match=r"to draw rod, give values for rod\.length#[0-9a-f]{12}$"):
        mesh(rod, {rod.radius: 1})


def test_every_symbol_in_the_frame_needs_a_value() -> None:
    """Symbols left in the frame are named with the sizes left."""
    theta = sp.Symbol("theta", real=True)
    rod = Cylinder("rod")
    with pytest.raises(ValueError, match=r"to draw rod, give values for rod\.length#[0-9a-f]{12}, theta$"):
        mesh(rod, {rod.radius: 1}, frame=Frame(rotation=RowsRotation(sp.rot_axis3(theta))).matrix)


def test_a_frame_is_4_by_4() -> None:
    """A rotation alone is not a frame."""
    ball = Sphere("ball")
    with pytest.raises(ValueError, match="a frame is 4 by 4, not 3 by 3"):
        mesh(ball, {ball.radius: 1}, frame=sp.ImmutableMatrix(sp.eye(3)))


def test_a_circle_needs_three_segments() -> None:
    """Fewer than three segments cannot go round a circle."""
    ball = Sphere("ball")
    with pytest.raises(ValueError, match="at least 3 segments"):
        mesh(ball, {ball.radius: 1}, segments=2)
