"""Rays cast at an assembly's regions: where each ray first meets one, and the surface there.

A ray from ``o`` along ``d`` is the points ``o + t d`` for ``t > 0``. Put
into one of the inequalities a region's condition is built of, the ray makes
a polynomial in ``t``. Its coefficients are found once, symbolically, then
evaluated for every ray at once, and its roots are found numerically. The
roots of all of a region's inequalities cut each ray into pieces on which
every inequality keeps its sign, so the condition holds on the whole of a
piece or on none of it, and one test at the piece's middle says which. The
ray meets the region where the first piece that holds begins.

Pieces shorter than :data:`TOLERANCE` are passed over, and this regularizes
the region along the ray. Where two regions' surfaces coincide, as a flush
cut's do, the closed condition holds on a sheet with nothing behind it, but
a ray crosses the sheet in a piece of no length, so does not see it. The face
two touching parts share lies between two pieces that hold, so a ray passes
it unseen as well. Only a ray lying in such a sheet, a set of rays of no
measure, can still see it.

No region needs to be bounded: a ray meeting nothing goes on forever.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import sympy as sp
from numpy.typing import ArrayLike, NDArray
from sympy.logic.boolalg import Boolean

from symbolic_design.assembly import Assembly
from symbolic_design.exact import Value
from symbolic_design.substitution import Replaced, substitute

#: Pieces of a ray shorter than this, relative to their distance along it, are no piece at all.
TOLERANCE = 1e-9

#: Coordinates as symbols, a point's or a ray's.
Coordinates: TypeAlias = tuple[sp.Symbol, sp.Symbol, sp.Symbol]
#: One of the inequalities a region's condition is built of.
Inequality: TypeAlias = sp.Le | sp.Lt | sp.Ge | sp.Gt


@dataclass(frozen=True)
class Hits:
    """Where each of ``n`` rays first meets an assembly's regions.

    ``distance`` is how far along each ray the meeting is, in lengths of its
    direction: ``0`` where the ray starts inside a region, ``inf`` where it
    meets none. ``normal`` is ``n`` by 3, the unit normal of the surface met,
    facing back along the ray, and zero where none is met. ``part`` is the
    index, in the assembly's regions, of the region met, and ``-1`` where
    none is.
    """

    distance: NDArray[np.float64]
    normal: NDArray[np.float64]
    part: NDArray[np.intp]


def cast(assembly: Assembly, substitution: Mapping[Replaced, Value], origins: ArrayLike, directions: ArrayLike) -> Hits:
    """Where rays from ``origins`` along ``directions``, in the assembly's coordinates, first meet its regions.

    ``directions`` is ``n`` by 3; ``origins`` is too, or one point for every
    ray. Every symbol in the regions' sizes and frames is given a value by
    ``substitution``.

    Raises
    ------
    ValueError
        When ``substitution`` leaves a symbol other than the assembly's
        coordinates without a value.
    """
    along = np.atleast_2d(np.asarray(directions, dtype=np.float64))
    starts = np.broadcast_to(np.asarray(origins, dtype=np.float64), along.shape)
    coordinates = (assembly.x, assembly.y, assembly.z)
    count = along.shape[0]
    distance = np.full(count, np.inf)
    normal = np.zeros((count, 3))
    part = np.full(count, -1, dtype=np.intp)
    for index, region in enumerate(assembly.regions):
        condition = substitute(assembly.closed_inside(region), substitution)
        left = sorted(str(symbol) for symbol in condition.free_symbols - set(coordinates))
        if left:
            raise ValueError(f"to cast rays at {region.name}, give values for {', '.join(left)}")
        met, facing = _first_meeting(condition, coordinates, starts, along)
        nearer = met < distance
        distance[nearer], normal[nearer], part[nearer] = met[nearer], facing[nearer], index
    return Hits(distance, normal, part)


def _first_meeting(
    condition: Boolean, coordinates: Coordinates, origins: NDArray[np.float64], directions: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """How far along each ray ``condition`` first holds on a piece of some length, and the normal facing back there.

    The distance is ``inf``, and the normal zero, where it never does.
    """
    count = directions.shape[0]
    inequalities = inequalities_of(condition)
    crossings = [_crossings(excess(inequality), coordinates, origins, directions) for inequality in inequalities]
    # A ray starts its first piece at its origin; each later piece starts where an inequality changes sign.
    breaks = np.concatenate([np.zeros((count, 1)), *crossings], axis=1)
    sources = np.concatenate(
        [np.full((count, 1), -1), *(np.full(found.shape, index) for index, found in enumerate(crossings))], axis=1
    )
    order = np.argsort(breaks, axis=1)
    breaks, sources = np.take_along_axis(breaks, order, axis=1), np.take_along_axis(sources, order, axis=1)
    ends = np.concatenate([breaks[:, 1:], np.full((count, 1), np.inf)], axis=1)
    with np.errstate(invalid="ignore"):
        middles = np.where(np.isinf(ends), 2 * breaks + 1, (breaks + ends) / 2)
        long_enough = ends - breaks > TOLERANCE * (1 + breaks)
    # Pieces beginning at infinity are padding: tested at the origin, and passed over all the same.
    middles = np.where(np.isfinite(middles), middles, 0)
    points = origins[:, None, :] + middles[..., None] * directions[:, None, :]
    holds = _holds(condition, coordinates, points) & np.isfinite(breaks) & long_enough
    first = np.argmax(holds, axis=1)
    rows = np.arange(count)
    met = holds[rows, first]
    distance = np.where(met, breaks[rows, first], np.inf)
    source = np.where(met, sources[rows, first], -1)
    surface = origins + np.where(met, distance, 0)[:, None] * directions
    normal = _normals(inequalities, coordinates, surface, source, directions)
    normal[~met] = 0
    return distance, normal


def inequalities_of(condition: Boolean) -> list[Inequality]:
    """The inequalities ``condition`` is built of, each once, in an order fixed by how they print."""
    return sorted(condition.atoms(sp.Le, sp.Lt, sp.Ge, sp.Gt), key=str)


def excess(inequality: Inequality) -> sp.Expr:
    """How far ``inequality`` holds: its greater side less its lesser, positive where it holds strictly."""
    greater, lesser = inequality.gts, inequality.lts
    assert isinstance(greater, sp.Expr)
    assert isinstance(lesser, sp.Expr)
    return greater - lesser


def along_ray(margin: sp.Expr, coordinates: Coordinates, start: Coordinates, heading: Coordinates) -> list[sp.Expr]:
    """``margin`` along the ray ``start + t heading``, as a polynomial in ``t``: its coefficients, highest power first.

    The coefficients are expressions in ``start`` and ``heading``. A margin
    that does not change along any ray has none.
    """
    distance = sp.Dummy("t", real=True)
    on_ray = {coordinate: start[axis] + distance * heading[axis] for axis, coordinate in enumerate(coordinates)}
    polynomial = sp.Poly(sp.expand(margin.xreplace(on_ray)), distance)
    if polynomial.is_zero or polynomial.degree() < 1:
        return []
    return [coefficient for coefficient in polynomial.all_coeffs() if isinstance(coefficient, sp.Expr)]


def _crossings(
    margin: sp.Expr, coordinates: Coordinates, origins: NDArray[np.float64], directions: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Where along each ray ``margin`` is zero, beyond the ray's origin: ``inf`` padding each row to the degree."""
    start = sp.symbols("o:3", cls=sp.Dummy, real=True)
    heading = sp.symbols("d:3", cls=sp.Dummy, real=True)
    coefficients = along_ray(margin, coordinates, start, heading)
    if not coefficients:
        return np.zeros((directions.shape[0], 0))
    evaluate = sp.lambdify((*start, *heading), coefficients, "numpy")
    values = evaluate(*origins.T, *directions.T)
    stacked = np.stack([np.broadcast_to(np.asarray(value, dtype=np.float64), len(directions)) for value in values])
    return _positive_real_roots(stacked.T)


def _positive_real_roots(coefficients: NDArray[np.float64]) -> NDArray[np.float64]:
    """Each row's positive real roots, its coefficients highest power first, padded with ``inf`` to the degree.

    A row's leading coefficients that are negligible beside its largest are
    dropped, so a ray along which a quadratic is really linear gets the
    linear root. A row all of negligible coefficients, a ray lying in the
    surface, gets none.
    """
    count, size = coefficients.shape[0], coefficients.shape[1] - 1
    roots = np.full((count, size), np.inf)
    magnitude = np.abs(coefficients)
    significant = magnitude > TOLERANCE * magnitude.max(axis=1, keepdims=True)
    leading = np.argmax(significant, axis=1)
    for lead in range(size):
        rows = np.flatnonzero((leading == lead) & significant[:, lead])
        if rows.size == 0:
            continue
        degree = size - lead
        companion = np.zeros((rows.size, degree, degree))
        companion[:, 0, :] = -coefficients[rows, lead + 1 :] / coefficients[rows, lead, None]
        companion[:, np.arange(1, degree), np.arange(degree - 1)] = 1
        values = np.linalg.eigvals(companion)
        real = np.abs(values.imag) <= TOLERANCE * (1 + np.abs(values.real))
        roots[rows, :degree] = np.where(real & (values.real > 0), values.real, np.inf)
    return roots


def _holds(condition: Boolean, coordinates: Coordinates, points: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Whether ``condition`` holds at each of ``points``, whose last axis is the three coordinates."""
    test = sp.lambdify(coordinates, condition, "numpy")
    return np.broadcast_to(np.asarray(test(*np.moveaxis(points, -1, 0)), dtype=np.bool_), points.shape[:-1])


def _normals(
    inequalities: Sequence[Inequality],
    coordinates: Coordinates,
    points: NDArray[np.float64],
    sources: NDArray[np.intp],
    directions: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Unit normals at ``points``: gradients of the inequalities numbered in ``sources``, facing back along the rays.

    Where the source is ``-1``, the ray starting inside, the normal is the ray's direction reversed.
    """
    normals = -directions.copy()
    for index, inequality in enumerate(inequalities):
        rows = sources == index
        if not rows.any():
            continue
        margin = excess(inequality)
        gradient = sp.lambdify(coordinates, [sp.diff(margin, coordinate) for coordinate in coordinates], "numpy")
        values = gradient(*points[rows].T)
        normals[rows] = np.column_stack([np.broadcast_to(np.asarray(v, dtype=np.float64), rows.sum()) for v in values])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)
    return np.where(np.sum(normals * directions, axis=1, keepdims=True) > 0, -normals, normals)
