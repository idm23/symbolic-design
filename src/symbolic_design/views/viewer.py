"""Interactive views of an assembly, ray cast on the GPU in a web page: no mesh is made.

The page holds a fragment shader written out from the parts' conditions
(:mod:`~symbolic_design.views.shader`), and a little JavaScript to turn,
move and zoom the eye. A notebook shows the page where the view is the
value of a cell; saved, it opens in any browser with WebGL2.
"""

import html
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from string import Template

from symbolic_design.assembly import Assembly
from symbolic_design.exact import Value
from symbolic_design.substitution import Replaced
from symbolic_design.views.figure import COLOURS
from symbolic_design.views.render import rgb, sight
from symbolic_design.views.shader import fragment_shader

#: Room below the picture, in pixels, for the legend.
_LEGEND_HEIGHT = 28


@dataclass(frozen=True)
class Viewer:
    """An interactive view: a web page of ``width`` by ``height`` pixels of picture, and its legend."""

    page: str
    width: int
    height: int

    def _repr_html_(self) -> str:
        """The page in a frame of its own, so that a notebook runs it apart from anything else."""
        return (
            f'<iframe srcdoc="{html.escape(self.page)}" width="{self.width}" '
            f'height="{self.height + _LEGEND_HEIGHT}" style="border: 0"></iframe>'
        )

    def save(self, path: Path) -> None:
        """Write the page to ``path``, to open in a browser."""
        path.write_text(self.page, encoding="utf-8")


def viewer(
    assembly: Assembly,
    substitution: Mapping[Replaced, Value],
    *,
    eye: Sequence[float],
    target: Sequence[float],
    up: Sequence[float] = (0.0, 0.0, 1.0),
    field_of_view: float = math.pi / 4,
    width: int = 640,
    height: int = 480,
) -> Viewer:
    """An interactive view of the parts of ``assembly``, first seen from ``eye`` looking at ``target``.

    The eye turns about ``target``, around ``up`` and towards it, as the
    picture is dragged; it moves with the target when dragged with shift
    held, and nearer or farther as the wheel turns. ``field_of_view`` is the
    angle the picture spans from top to bottom, in radians. Every symbol in
    the parts' sizes and frames is given a value by ``substitution``.

    Raises
    ------
    ValueError
        When the eye is at the target, ``up`` lies along the line of sight,
        the field of view is not between 0 and pi, ``substitution`` leaves a
        symbol in a part without a value, or a part has an inequality of
        degree more than two along a ray.
    TypeError
        When a part's condition is built of something other than
        inequalities, *and*, *or* and *not*.
    """
    sight(eye, target, up, field_of_view)
    colours = [tuple(channel / 255 for channel in rgb(colour)) for colour in COLOURS]
    shader = fragment_shader(assembly, substitution, [(red, green, blue) for red, green, blue in colours])
    legend = " ".join(
        f'<span><i style="background: {COLOURS[index % len(COLOURS)]}"></i>{html.escape(region.name)}</span>'
        for index, region in enumerate(assembly.regions)
    )
    page = Template(files("symbolic_design.views").joinpath("viewer.html").read_text(encoding="utf-8")).substitute(
        title=html.escape(assembly.name),
        width=width,
        height=height,
        legend=legend,
        shader=shader,
        eye=json.dumps([float(value) for value in eye]),
        target=json.dumps([float(value) for value in target]),
        up=json.dumps([float(value) for value in up]),
        field_of_view=repr(float(field_of_view)),
    )
    return Viewer(page, width, height)
