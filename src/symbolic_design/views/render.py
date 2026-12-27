"""Pictures of an assembly, ray cast from its regions' conditions: no mesh is made.

Each pixel is a ray from the eye, cast by :func:`~symbolic_design.rays.cast`,
and coloured by the part it meets, shaded by the surface's normal there:
lit from the eye, so every face turned to the viewer can be seen, and from
above, so faces turned up stand apart from faces turned aside. A region need
not be bounded to be drawn, as a ray that meets nothing shows the background.
"""

import math
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from symbolic_design.assembly import Assembly
from symbolic_design.exact import Value
from symbolic_design.rays import cast
from symbolic_design.substitution import Replaced
from symbolic_design.views.figure import COLOURS

#: The colour of a pixel whose ray meets nothing.
BACKGROUND: tuple[int, int, int] = (255, 255, 255)
#: How much of a part's colour shows however its surface is turned.
AMBIENT = 0.3
#: How much more shows on a surface facing the eye.
FROM_THE_EYE = 0.5
#: How much more shows on a surface facing up.
FROM_ABOVE = 0.2


def render(
    assembly: Assembly,
    substitution: Mapping[Replaced, Value],
    *,
    eye: Sequence[float],
    target: Sequence[float],
    up: Sequence[float] = (0.0, 0.0, 1.0),
    field_of_view: float = math.pi / 4,
    width: int = 640,
    height: int = 480,
) -> NDArray[np.uint8]:
    """A picture of the parts of ``assembly``, seen from ``eye`` looking at ``target``, as ``height`` by ``width`` RGB.

    ``eye``, ``target`` and ``up`` are in the assembly's coordinates; ``up``
    need only not lie along the line of sight. ``field_of_view`` is the angle
    the picture spans from top to bottom, in radians. Every symbol in the
    parts' sizes and frames is given a value by ``substitution``.

    Raises
    ------
    ValueError
        When the eye is at the target, ``up`` lies along the line of sight,
        the field of view is not between 0 and pi, or ``substitution`` leaves
        a symbol in a part without a value.
    """
    origin = np.asarray(eye, dtype=np.float64)
    directions = sight(eye, target, up, field_of_view)
    across = (np.arange(width) + 0.5 - width / 2) * (2 * math.tan(field_of_view / 2) / height)
    down = (np.arange(height) + 0.5 - height / 2) * (2 * math.tan(field_of_view / 2) / height)
    forward, right, upward = directions
    rays = forward + across[None, :, None] * right - down[:, None, None] * upward
    rays = (rays / np.linalg.norm(rays, axis=-1, keepdims=True)).reshape(-1, 3)
    hits = cast(assembly, substitution, origin, rays)
    palette = np.array([rgb(COLOURS[index % len(COLOURS)]) for index in range(max(len(assembly.regions), 1))])
    toward_eye = np.clip(-np.sum(hits.normal * rays, axis=1), 0, 1)
    toward_sky = np.clip(hits.normal[:, 2], 0, 1)
    shade = AMBIENT + FROM_THE_EYE * toward_eye + FROM_ABOVE * toward_sky
    coloured = np.clip(palette[np.maximum(hits.part, 0)] * shade[:, None], 0, 255)
    picture = np.where((hits.part >= 0)[:, None], coloured, np.array(BACKGROUND, dtype=np.float64))
    return picture.reshape(height, width, 3).round().astype(np.uint8)


def sight(
    eye: Sequence[float], target: Sequence[float], up: Sequence[float], field_of_view: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Unit vectors forward from ``eye`` to ``target``, right across the picture, and up it.

    Raises
    ------
    ValueError
        When the eye is at the target, ``up`` lies along the line of sight,
        or the field of view is not between 0 and pi.
    """
    if not 0 < field_of_view < math.pi:
        raise ValueError(f"a field of view is between 0 and pi, not {field_of_view}")
    upward = np.asarray(up, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    if not np.linalg.norm(forward) > 0:
        raise ValueError("the eye cannot be at the target")
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, upward)
    if not np.linalg.norm(right) > 1e-9 * np.linalg.norm(upward):
        raise ValueError(f"up, {tuple(up)}, cannot lie along the line of sight")
    right = right / np.linalg.norm(right)
    return forward, right, np.cross(right, forward)


def rgb(colour: str) -> tuple[int, int, int]:
    """A colour written ``#rrggbb`` as its red, green and blue."""
    return int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16)
