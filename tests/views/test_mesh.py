"""Meshes of primitives: centred, on the surface, closed, facing out, and placed by a frame."""

import math
import random
from collections import Counter
from collections.abc import Callable

import numpy as np
import pytest
import sympy as sp

from symbolic_design.exact import Value
from symbolic_design.regions.primitives import Box, Cylinder, Primitive, Sphere
from symbolic_design.regions.region import build_frame
from symbolic_design.views.mesh import Mesh, mesh

#: A primitive with values for its sizes.
Sized = Callable[[], tuple[Primitive, dict[sp.Dummy, Value]]]


def _box() -> tuple[Primitive, dict[sp.Dummy, Value]]:
    """A box two by three by a half."""
    box = Box("block")
    return box, {box.width: 2, box.depth: 3, box.height: 0.5}


def _sphere() -> tuple[Primitive, dict[sp.Dummy, Value]]:
    """A sphere of radius one and a half."""
    sphere = Sphere("ball")
    return sphere, {sphere.radius: 1.5}


def _cylinder() -> tuple[Primitive, dict[sp.Dummy, Value]]:
    """A cylinder of radius a half and length four."""
    cylinder = Cylinder("rod")
    return cylinder, {cylinder.radius: 0.5, cylinder.length: 4}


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


@pytest.mark.parametrize("sized", [_box, _sphere, _cylinder])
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


@pytest.mark.parametrize("sized", [_box, _sphere, _cylinder])
def test_a_frame_places_the_mesh(sized: Sized) -> None:
    """Placed by a seeded random rigid frame, each vertex is the frame applied to the unplaced vertex."""
    rng = random.Random(20261224)
    part, sizes = sized()
    local = mesh(part, sizes).vertices
    for _ in range(5):
        first, tilt = (sp.pi * sp.Rational(rng.randint(0, 23), 12) for _ in range(2))
        rotation = sp.rot_axis3(first) * sp.rot_axis1(tilt)
        translation = [rng.randint(-5, 5) for _ in range(3)]
        frame = build_frame(translation=translation, rotation=rotation)
        expected = local @ np.array(rotation, dtype=np.float64).T + np.array(translation, dtype=np.float64)
        assert mesh(part, sizes, frame=frame).vertices == pytest.approx(expected)


def test_a_frame_can_use_its_own_part_s_size() -> None:
    """A ball resting on the ground beside a block: its frame uses the block's width and its own radius."""
    block, ball = Box("block"), Sphere("ball")
    frame = build_frame(translation=(block.width / 2 + ball.radius, 0, ball.radius))
    surface = mesh(ball, {ball.radius: 1, block.width: 4}, frame=frame)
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
    with pytest.raises(ValueError, match=r"to draw rod, give values for _rod\.length$"):
        mesh(rod, {rod.radius: 1})


def test_every_symbol_in_the_frame_needs_a_value() -> None:
    """Symbols left in the frame are named with the sizes left."""
    theta = sp.Symbol("theta", real=True)
    rod = Cylinder("rod")
    with pytest.raises(ValueError, match=r"to draw rod, give values for _rod\.length, theta$"):
        mesh(rod, {rod.radius: 1}, frame=build_frame(rotation=sp.rot_axis3(theta)))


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
