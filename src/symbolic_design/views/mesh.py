"""Triangle meshes of solids, for viewing.

A mesh is a picture of a solid at one choice of sizes, never a part of the
design: the design stays symbolic, and a mesh is drawn from it once every
symbol has a value. Vertices are floats, in the coordinates a frame places
the solid in, and every triangle runs counterclockwise seen from outside the
solid.

Vertices are repeated along creases (a box's edges, a cylinder's rims), so
that a viewer, which shades by averaging the normals of the triangles
meeting at a vertex, shades each face on its own and the creases stay sharp.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import sympy as sp
from numpy.typing import NDArray

from symbolic_design.exact import Value
from symbolic_design.solids.primitives import Box, Cylinder, Primitive, Sphere
from symbolic_design.solids.solid import IDENTITY
from symbolic_design.substitution import Replaced, substitute

#: For each face of the unit cube, a corner and two edges whose cross product points out of the cube.
_CUBE_FACES: tuple[tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]], ...] = (
    ((0, 0, 0), (0, 0, 1), (0, 1, 0)),
    ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    ((0, 0, 0), (1, 0, 0), (0, 0, 1)),
    ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    ((0, 0, 0), (0, 1, 0), (1, 0, 0)),
    ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
)


@dataclass(frozen=True, eq=False)
class Mesh:
    """Triangles approximating a solid's surface.

    ``vertices`` is ``n`` by 3, in the coordinates the solid is placed in.
    ``triangles`` is ``m`` by 3, each row three indices into ``vertices``,
    counterclockwise seen from outside.
    """

    vertices: NDArray[np.float64]
    triangles: NDArray[np.intp]


def mesh(
    part: Primitive,
    substitution: Mapping[Replaced, Value],
    segments: int = 64,
    frame: sp.ImmutableMatrix = IDENTITY,
) -> Mesh:
    """A mesh of ``part`` placed by ``frame``, its sizes and the frame given values by ``substitution``.

    A point ``p`` of the part is drawn at ``frame * (p, 1)``; the frame is
    best made by :func:`~symbolic_design.solids.solid.build_frame`, and may
    use any part's dimensions, ``part``'s own included. Curved surfaces are
    cut into ``segments`` around each circle.

    Raises
    ------
    ValueError
        When ``substitution`` leaves a symbol in ``part``'s sizes or in
        ``frame`` without a value, ``frame`` is not 4 by 4, or ``segments``
        is less than 3.
    """
    if segments < 3:
        raise ValueError(f"a circle needs at least 3 segments, not {segments}")
    if frame.shape != (4, 4):
        raise ValueError(f"a frame is 4 by 4, not {frame.shape[0]} by {frame.shape[1]}")
    match part:
        case Box():
            (width, depth, height), placement = _numbers(
                part, [part.width, part.depth, part.height], frame, substitution
            )
            local = _box(width, depth, height)
        case Sphere():
            (radius,), placement = _numbers(part, [part.radius], frame, substitution)
            local = _sphere(radius, segments)
        case Cylinder():
            (radius, length), placement = _numbers(part, [part.radius, part.length], frame, substitution)
            local = _cylinder(radius, length, segments)
    return Mesh(local.vertices @ placement[:3, :3].T + placement[:3, 3], local.triangles)


def _numbers(
    part: Primitive, sizes: Sequence[sp.Expr], frame: sp.ImmutableMatrix, substitution: Mapping[Replaced, Value]
) -> tuple[list[float], NDArray[np.float64]]:
    """``sizes`` and ``frame`` in floats once ``substitution`` is made.

    Raises
    ------
    ValueError
        When a symbol is left without a value.
    """
    exact = [substitute(size, substitution) for size in sizes]
    placement = substitute(frame, substitution)
    left = sorted({str(symbol) for symbol in placement.free_symbols.union(*(size.free_symbols for size in exact))})
    if left:
        raise ValueError(f"to draw {part.name}, give values for {', '.join(left)}")
    return [float(size) for size in exact], np.array(placement, dtype=np.float64)


def _box(width: float, depth: float, height: float) -> Mesh:
    """The box of ``width``, ``depth`` and ``height`` about the origin: four vertices and two triangles a face."""
    size = np.array([width, depth, height])
    vertices = [
        size * (np.array(corner) - 0.5)
        for start, along, up in _CUBE_FACES
        for corner in (start, np.add(start, along), np.add(np.add(start, along), up), np.add(start, up))
    ]
    triangles = [
        triangle for face in range(6) for triangle in _quad(4 * face, 4 * face + 1, 4 * face + 2, 4 * face + 3)
    ]
    return Mesh(np.array(vertices, dtype=np.float64), np.array(triangles, dtype=np.intp))


def _sphere(radius: float, segments: int) -> Mesh:
    """The sphere of ``radius`` about the origin, cut into ``segments`` meridians and half as many bands."""
    bands = max(segments // 2, 2)
    azimuths = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    polars = np.linspace(0, np.pi, bands + 1)[1:-1]
    rings = [
        radius
        * np.column_stack(
            [np.sin(polar) * np.cos(azimuths), np.sin(polar) * np.sin(azimuths), np.full(segments, np.cos(polar))]
        )
        for polar in polars
    ]
    vertices = np.vstack([[0, 0, radius], *rings, [0, 0, -radius]])
    south = len(vertices) - 1
    triangles = _fan(0, 1, segments, outward=True)
    for band in range(bands - 2):
        triangles += _band(1 + band * segments, 1 + (band + 1) * segments, segments)
    triangles += _fan(south, 1 + (bands - 2) * segments, segments, outward=False)
    return Mesh(vertices.astype(np.float64), np.array(triangles, dtype=np.intp))


def _cylinder(radius: float, length: float, segments: int) -> Mesh:
    """The cylinder of ``radius`` and ``length`` about the z axis, centred: a side and two caps, each with own rims."""
    azimuths = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    circle = radius * np.column_stack([np.cos(azimuths), np.sin(azimuths)])
    bottom = np.column_stack([circle, np.full(segments, -length / 2)])
    top = np.column_stack([circle, np.full(segments, length / 2)])
    # Side rims at 0 and segments, top cap at 2 segments (centre first), bottom cap after it.
    vertices = np.vstack([top, bottom, [0, 0, length / 2], top, [0, 0, -length / 2], bottom])
    top_centre, bottom_centre = 2 * segments, 3 * segments + 1
    triangles = _band(0, segments, segments)
    triangles += _fan(top_centre, top_centre + 1, segments, outward=True)
    triangles += _fan(bottom_centre, bottom_centre + 1, segments, outward=False)
    return Mesh(vertices.astype(np.float64), np.array(triangles, dtype=np.intp))


def _quad(first: int, second: int, third: int, fourth: int) -> list[tuple[int, int, int]]:
    """Two triangles covering the quadrilateral through four vertices in counterclockwise order."""
    return [(first, second, third), (first, third, fourth)]


def _fan(centre: int, ring: int, segments: int, *, outward: bool) -> list[tuple[int, int, int]]:
    """Triangles from ``centre`` to the ring of ``segments`` vertices from index ``ring``, in turning order.

    Seen from the side the ring turns counterclockwise, the triangles face
    the viewer when ``outward``, and away from them otherwise.
    """
    steps = [(ring + step, ring + (step + 1) % segments) for step in range(segments)]
    return [(centre, here, after) if outward else (centre, after, here) for here, after in steps]


def _band(upper: int, lower: int, segments: int) -> list[tuple[int, int, int]]:
    """Triangles joining two rings of ``segments`` vertices, ``upper`` above ``lower``, facing out from the axis."""
    return [
        triangle
        for step in range(segments)
        for triangle in _quad(upper + step, lower + step, lower + (step + 1) % segments, upper + (step + 1) % segments)
    ]
