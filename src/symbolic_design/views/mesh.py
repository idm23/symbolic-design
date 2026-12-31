"""Triangle meshes of regions, for viewing.

A mesh is a picture of a region at one choice of sizes, never a part of the
design: the design stays symbolic, and a mesh is drawn from it once every
symbol has a value. Vertices are floats, in the coordinates a frame places
the region in, and every triangle runs counterclockwise seen from outside the
region.

A primitive's surface is known, and is meshed directly. Its vertices are
repeated along creases (a box's edges, a cylinder's or frustum's rims), so
that a viewer, which shades by averaging the normals of the triangles meeting
at a vertex, shades each face on its own and the creases stay sharp. A
half-space is unbounded, so has no mesh of its own; a combination that a
bounded region limits, such as a block cut flat by one, is drawn.

A combination's surface is not written down anywhere: it is where the
combination's condition changes from holding to failing. To draw it, the
condition is turned into a margin, a number that is positive where the
condition holds and negative where it fails, the margin is evaluated on a
grid of points, and marching cubes traces the surface where it is zero. An
inequality's margin is how much its greater side exceeds its lesser; *and*
takes the least of its parts' margins, *or* the greatest, and *not* turns a
margin over. Sampling sees only volume, so a surface of no volume, such as
the sheet a flush cut leaves in a closed condition, is not drawn: the
picture is of the regularized region. Its edges come out bevelled by about
one grid step.
"""

import functools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import sympy as sp
from numpy.typing import NDArray
from skimage.measure import marching_cubes
from sympy.logic.boolalg import Boolean, BooleanFalse, BooleanTrue

from symbolic_design.exact import Value
from symbolic_design.frames import IDENTITY
from symbolic_design.regions.combination import Combination, Operation
from symbolic_design.regions.primitives import Box, Cylinder, Empty, Frustum, HalfSpace, Primitive, Sphere
from symbolic_design.regions.region import Region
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
    """Triangles approximating a region's surface.

    ``vertices`` is ``n`` by 3, in the coordinates the region is placed in.
    ``triangles`` is ``m`` by 3, each row three indices into ``vertices``,
    counterclockwise seen from outside.
    """

    vertices: NDArray[np.float64]
    triangles: NDArray[np.intp]


def mesh(
    part: Primitive | Combination,
    substitution: Mapping[Replaced, Value],
    segments: int = 64,
    frame: sp.ImmutableMatrix = IDENTITY.matrix,
) -> Mesh:
    """A mesh of ``part`` placed by ``frame``, its sizes and the frame given values by ``substitution``.

    A point ``p`` of the part is drawn at ``frame * (p, 1)``; the frame is
    the matrix of a :class:`~symbolic_design.frames.Frame`, or one an
    assembly composes (:meth:`~symbolic_design.assembly.Assembly.frame`), and
    may use any part's dimensions, ``part``'s own included. Curved surfaces are
    cut into ``segments`` around each circle, and a combination is sampled
    ``segments`` across its longest side.

    Raises
    ------
    ValueError
        When ``substitution`` leaves a symbol in ``part``'s sizes or in
        ``frame`` without a value, ``frame`` is not 4 by 4, ``segments``
        is less than 3, or ``part`` is unbounded.
    TypeError
        When a region in a combination is neither a primitive nor a
        combination, so has no known extent.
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
            local = _frustum(radius, radius, length, segments)
        case Frustum():
            (bottom, top, length), placement = _numbers(
                part, [part.bottom_radius, part.top_radius, part.length], frame, substitution
            )
            local = _frustum(bottom, top, length, segments)
        case HalfSpace():
            raise ValueError(f"{part.name} is unbounded, so has no mesh: cut it from a region or keep what they share")
        case Empty():
            return Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.intp))
        case Combination():
            _, placement = _numbers(part, [], frame, substitution)
            local = _sampled(part, substitution, segments)
    return Mesh(local.vertices @ placement[:3, :3].T + placement[:3, 3], local.triangles)


def _numbers(
    part: Region, sizes: Sequence[sp.Expr], frame: sp.ImmutableMatrix, substitution: Mapping[Replaced, Value]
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


def _frustum(bottom_radius: float, top_radius: float, length: float, segments: int) -> Mesh:
    """The frustum of ``length`` about the z axis, centred: a side and two caps, each with its own rims.

    With the radii equal it is a cylinder.
    """
    azimuths = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    circle = np.column_stack([np.cos(azimuths), np.sin(azimuths)])
    bottom = np.column_stack([bottom_radius * circle, np.full(segments, -length / 2)])
    top = np.column_stack([top_radius * circle, np.full(segments, length / 2)])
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


def _sampled(part: Combination, substitution: Mapping[Replaced, Value], segments: int) -> Mesh:
    """``part``'s surface in its own coordinates, sampled by marching cubes ``segments`` across its longest side.

    Raises
    ------
    ValueError
        When ``substitution`` leaves a symbol other than the part's
        coordinates without a value, or the part is unbounded.
    TypeError
        When the part, or a region in it, is neither a primitive nor a
        combination, so has no known extent, or its condition is built of
        something other than inequalities, *and*, *or* and *not*.
    """
    condition = substitute(part.closed_inside, substitution)
    left = sorted(str(symbol) for symbol in condition.free_symbols - {part.x, part.y, part.z})
    if left:
        raise ValueError(f"to draw {part.name}, give values for {', '.join(left)}")
    low, high = _extent(part, substitution)
    nothing = Mesh(np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.intp))
    if np.any(high <= low):
        return nothing
    if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high))):
        raise ValueError(f"{part.name} is unbounded, so has no mesh: cut it from a region or keep what they share")
    step = float(np.max(high - low)) / segments
    # Start three quarters of a step out, so the grid's outer layer is outside, and faces rarely fall on grid points.
    axes = [np.arange(low[axis] - 0.75 * step, high[axis] + 1.25 * step, step) for axis in range(3)]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    margin = _margin(condition, (part.x, part.y, part.z), (x, y, z))
    if not (margin.max() > 0 > margin.min()):
        return nothing
    vertices, triangles, _, _ = marching_cubes(margin, level=0.0, spacing=(step, step, step), allow_degenerate=False)
    origin = np.array([axis[0] for axis in axes])
    # Marching cubes winds its triangles clockwise seen from outside, so each is turned round.
    return Mesh(np.asarray(vertices, dtype=np.float64) + origin, np.asarray(triangles, dtype=np.intp)[:, ::-1])


def _margin(
    condition: Boolean,
    coordinates: tuple[sp.Symbol, sp.Symbol, sp.Symbol],
    grid: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
) -> NDArray[np.float64]:
    """How far ``condition`` holds at each point of ``grid``: positive where it holds, negative where it fails.

    Raises
    ------
    TypeError
        When the condition is built of something other than inequalities,
        *and*, *or* and *not*.
    """
    parts = [argument for argument in condition.args if isinstance(argument, Boolean)]
    match condition:
        case sp.And():
            return functools.reduce(np.minimum, (_margin(part, coordinates, grid) for part in parts))
        case sp.Or():
            return functools.reduce(np.maximum, (_margin(part, coordinates, grid) for part in parts))
        case sp.Not():
            (negated,) = parts
            return -_margin(negated, coordinates, grid)
        case sp.Le() | sp.Lt() | sp.Ge() | sp.Gt():
            greater, lesser = condition.gts, condition.lts
            assert isinstance(greater, sp.Expr)
            assert isinstance(lesser, sp.Expr)
            excess = greater - lesser
            evaluated = sp.lambdify(coordinates, excess, "numpy")(*grid)
            return np.broadcast_to(np.asarray(evaluated, dtype=np.float64), grid[0].shape)
        case BooleanTrue() | BooleanFalse():
            return np.full(grid[0].shape, 1.0 if condition == sp.true else -1.0)
        case _:
            raise TypeError(f"only inequalities, and, or and not can be drawn, not {type(condition).__name__}")


def _extent(part: Region, substitution: Mapping[Replaced, Value]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The least and greatest corners of a box, in ``part``'s coordinates, that holds all of it.

    Where the part is unbounded, so is the box: its corners are infinite along each axis the part runs on forever.
    The empty region's box holds nothing: its least corner is infinite, and its greatest minus infinite.

    Raises
    ------
    TypeError
        When the part, or a region in it, is neither a primitive nor a
        combination.
    """
    match part:
        case Box():
            half = np.array([_number(size, substitution) for size in (part.width, part.depth, part.height)]) / 2
            return -half, half
        case Sphere():
            radius = _number(part.radius, substitution)
            return np.full(3, -radius), np.full(3, radius)
        case Cylinder():
            radius, length = _number(part.radius, substitution), _number(part.length, substitution)
            half = np.array([radius, radius, length / 2])
            return -half, half
        case Frustum():
            bottom, top = _number(part.bottom_radius, substitution), _number(part.top_radius, substitution)
            radius, length = max(bottom, top), _number(part.length, substitution)
            half = np.array([radius, radius, length / 2])
            return -half, half
        case HalfSpace():
            return np.full(3, -np.inf), np.array([np.inf, np.inf, 0.0])
        case Empty():
            return np.full(3, np.inf), np.full(3, -np.inf)
        case Combination():
            first_low, first_high = _extent(part.first, substitution)
            second_low, second_high = _extent(part.second, substitution)
            frame = np.array(substitute(part.frame.matrix, substitution), dtype=np.float64)
            placed_low, placed_high = _placed(second_low, second_high, frame)
            match part.operation:
                case Operation.UNION:
                    return np.minimum(first_low, placed_low), np.maximum(first_high, placed_high)
                case Operation.INTERSECTION:
                    return np.maximum(first_low, placed_low), np.minimum(first_high, placed_high)
                case Operation.DIFFERENCE:
                    return first_low, first_high
        case _:
            kind = type(part).__name__
            raise TypeError(f"only primitives and combinations can be drawn so far, and {part.name} is a {kind}")


def _placed(
    low: NDArray[np.float64], high: NDArray[np.float64], frame: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The least and greatest corners of a box, square to the axes, holding the box from ``low`` to ``high`` placed by
    ``frame``.

    Each placed coordinate is the frame's translation plus a sum of the box's coordinates times the rotation's
    entries, and each term is least and greatest at one end or the other of its coordinate's span. A term whose entry
    is zero is zero, even along an axis the box is infinite on. A box holding nothing, its least corner beyond its
    greatest, holds nothing wherever it is placed.
    """
    if np.any(high < low):
        return low, high
    rotation, translation = frame[:3, :3], frame[:3, 3]
    with np.errstate(invalid="ignore"):
        ends = np.stack([rotation * low, rotation * high])
    ends = np.where(rotation == 0, 0.0, ends)
    return translation + ends.min(axis=0).sum(axis=1), translation + ends.max(axis=0).sum(axis=1)


def _number(size: sp.Expr, substitution: Mapping[Replaced, Value]) -> float:
    """``size`` as a float once ``substitution`` is made."""
    return float(substitute(size, substitution))
