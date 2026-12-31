"""Meshes of combinations, sampled by marching cubes: closed, facing out, of the regularized region, and placed."""

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Self

import numpy as np
import pytest
import sympy as sp
from sympy.logic.boolalg import Boolean

from symbolic_design.exact import Value
from symbolic_design.frames import Frame
from symbolic_design.ids import new_id
from symbolic_design.regions.combination import Combination, Operation
from symbolic_design.regions.primitives import Box, Cylinder, Empty, Sphere
from symbolic_design.serialization.expressions import Json
from symbolic_design.views.mesh import Mesh, mesh

#: A combination with values for its sizes.
Made = Callable[[], tuple[Combination, dict[sp.Symbol, Value]]]


@dataclass(frozen=True, eq=False)
class _Below:
    """A region that is neither a primitive nor a combination: everything below the plane z = 0."""

    name: str
    id: str = field(default_factory=new_id)
    x: sp.Dummy = field(default_factory=lambda: sp.Dummy("below.x", real=True))
    y: sp.Dummy = field(default_factory=lambda: sp.Dummy("below.y", real=True))
    z: sp.Dummy = field(default_factory=lambda: sp.Dummy("below.z", real=True))

    @property
    def closed_inside(self) -> Boolean:
        """At or below the plane."""
        return sp.Le(self.z, 0)

    @property
    def open_inside(self) -> Boolean:
        """Strictly below the plane."""
        return sp.Lt(self.z, 0)

    def to_dict(self) -> dict[str, Json]:
        """Its kind, name and id."""
        return {"kind": "below", "name": self.name, "id": self.id}

    @classmethod
    def from_dict(cls, entry: Json) -> Self:
        """The everything below a plane ``entry`` writes."""
        match entry:
            case {"kind": "below", "name": str(name), "id": str(made_id)}:
                return cls(name, made_id)
            case _:
                raise ValueError(f"{entry!r} is not everything below a plane")


def _volume(surface: Mesh) -> float:
    """The volume ``surface`` encloses, by the divergence theorem: positive when its triangles face out."""
    return float(np.linalg.det(surface.vertices[surface.triangles]).sum() / 6)


def _flush_cut() -> tuple[Combination, dict[sp.Symbol, Value]]:
    """A cube of side 2 less its +x half, cut by a cube flush with its other faces."""
    block, slot = Box("block"), Box("slot")
    cut = Combination("cut", Operation.DIFFERENCE, block, slot, Frame(translation=(block.width / 2, 0, 0)))
    return cut, {block.width: 2, block.depth: 2, block.height: 2, slot.width: 2, slot.depth: 2, slot.height: 2}


def _drilled() -> tuple[Combination, dict[sp.Symbol, Value]]:
    """A cube of side 2 with a hole of radius a half through it along z, flush with its top and bottom."""
    block, hole = Box("block"), Cylinder("hole")
    drilled = Combination("drilled", Operation.DIFFERENCE, block, hole)
    return drilled, {block.width: 2, block.depth: 2, block.height: 2, hole.radius: 0.5, hole.length: 2}


def _row() -> tuple[Combination, dict[sp.Symbol, Value]]:
    """Two cubes of side 2 face to face."""
    left, right = Box("left"), Box("right")
    row = Combination("row", Operation.UNION, left, right, Frame(translation=(left.width, 0, 0)))
    return row, {left.width: 2, left.depth: 2, left.height: 2, right.width: 2, right.depth: 2, right.height: 2}


def _rounded() -> tuple[Combination, dict[sp.Symbol, Value]]:
    """A cube of side 2 with its corners rounded off by a ball of radius 1.2 about its centre."""
    block, ball = Box("block"), Sphere("ball")
    rounded = Combination("rounded", Operation.INTERSECTION, block, ball)
    return rounded, {block.width: 2, block.depth: 2, block.height: 2, ball.radius: 1.2}


def _rounded_volume() -> float:
    """The exact volume of ``_rounded``: the ball less six caps of height 0.2, each beyond a face."""
    radius, cap = 1.2, 0.2
    return 4 / 3 * math.pi * radius**3 - 6 * math.pi * cap**2 * (3 * radius - cap) / 3


@pytest.mark.parametrize(
    ("made", "volume"),
    [(_flush_cut, 4.0), (_drilled, 8 - 2 * math.pi * 0.25), (_row, 16.0), (_rounded, _rounded_volume())],
)
def test_a_sampled_mesh_is_closed_faces_out_and_holds_the_region_s_volume(made: Made, volume: float) -> None:
    """Every edge is crossed once each way, and the enclosed volume is the region's to within a percent."""
    part, sizes = made()
    surface = mesh(part, sizes, segments=64)
    positions = [tuple(vertex) for vertex in np.round(surface.vertices, 9).tolist()]
    joined = {position: index for index, position in enumerate(positions)}
    edges = Counter(
        (joined[positions[start]], joined[positions[end]])
        for triangle in surface.triangles.tolist()
        for start, end in zip(triangle, [*triangle[1:], triangle[0]], strict=True)
    )
    assert all(count == 1 and edges[(end, start)] == 1 for (start, end), count in edges.items())
    assert _volume(surface) == pytest.approx(volume, rel=0.01)


def test_a_flush_cut_is_drawn_without_its_sheet() -> None:
    """Sampling sees only volume: nothing is drawn where the cut took the block away, though the closed form has it."""
    part, sizes = _flush_cut()
    surface = mesh(part, sizes, segments=64)
    assert surface.vertices[:, 0].max() < 2 / 64
    assert surface.vertices[:, 0].min() == pytest.approx(-1, abs=2 / 64)


def test_a_frame_places_a_sampled_mesh() -> None:
    """The same region moved along y: every vertex moves with it."""
    part, sizes = _rounded()
    still = mesh(part, sizes, segments=16)
    moved = mesh(part, sizes, segments=16, frame=Frame(translation=(0, 5, 0)).matrix)
    assert np.allclose(moved.vertices, still.vertices + np.array([0, 5, 0]))


def test_an_empty_combination_has_an_empty_mesh() -> None:
    """Two boxes apart have nothing in common."""
    first, second = Box("first"), Box("second")
    apart = Combination("apart", Operation.INTERSECTION, first, second, Frame(translation=(5, 0, 0)))
    sizes = {first.width: 1, first.depth: 1, first.height: 1, second.width: 1, second.depth: 1, second.height: 1}
    surface = mesh(apart, sizes)
    assert surface.vertices.shape == (0, 3)
    assert surface.triangles.shape == (0, 3)


def test_a_union_started_from_nothing_is_what_was_added() -> None:
    """The empty region adds nothing, wherever the regions added to it are placed; alone it is drawn as nothing."""
    block = Box("block")
    sizes = {block.width: 2, block.depth: 2, block.height: 2}
    started = Combination("started", Operation.UNION, Empty("nothing"), block, Frame(translation=(5, 0, 0)))
    surface = mesh(started, sizes, segments=16)
    assert surface.vertices.min(axis=0) == pytest.approx([4, -1, -1], abs=0.2)
    assert surface.vertices.max(axis=0) == pytest.approx([6, 1, 1], abs=0.2)
    assert mesh(Empty("nothing"), {}).vertices.shape == (0, 3)
    hollow = Combination("hollow", Operation.DIFFERENCE, Empty("nothing"), block)
    assert mesh(hollow, sizes).triangles.shape == (0, 3)


def test_every_size_of_a_combination_needs_a_value() -> None:
    """The slot's depth is left without one."""
    part, sizes = _flush_cut()
    second = part.second
    assert isinstance(second, Box)
    del sizes[second.depth]
    with pytest.raises(ValueError, match=r"to draw cut, give values for slot\.depth#[0-9a-f]{8}"):
        mesh(part, sizes)


def test_only_combinations_of_primitives_and_combinations_are_drawn() -> None:
    """A region of another kind has no known extent to sample over."""
    block = Box("block")
    cut = Combination("cut", Operation.DIFFERENCE, block, _Below("ground"))
    with pytest.raises(TypeError, match="and ground is a _Below"):
        mesh(cut, {block.width: 1, block.depth: 1, block.height: 1})
