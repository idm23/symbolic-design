"""Interactive 3D figures of regions, drawn with Plotly.

A figure shows the parts of an assembly where the assembly places them, at
one choice of sizes: every symbol in their sizes and frames is given a value
by a substitution. It can be turned and zoomed in a notebook, and each part
can be hidden from the legend.
"""

from collections.abc import Mapping

import plotly.graph_objects as go

from symbolic_design.assembly import Assembly
from symbolic_design.exact import Value
from symbolic_design.regions.combination import Combination
from symbolic_design.regions.primitives import Box, Cylinder, Primitive, Sphere
from symbolic_design.regions.region import Region
from symbolic_design.substitution import Replaced
from symbolic_design.views.mesh import mesh

#: Colours given to parts in turn: muted, and distinct from each other under the default lighting.
COLOURS: tuple[str, ...] = ("#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756", "#72B7B2", "#9D755D", "#BAB0AC")


def figure(assembly: Assembly, substitution: Mapping[Replaced, Value], segments: int = 64) -> go.Figure:
    """A 3D figure of the parts of ``assembly`` in its coordinates, sizes and frames given values by ``substitution``.

    Axes are drawn to one scale, so parts keep their proportions. Curved
    surfaces are cut into ``segments`` around each circle, and combinations
    sampled ``segments`` across their longest sides.

    Raises
    ------
    ValueError
        When ``substitution`` leaves a symbol in a part's sizes or frame
        without a value.
    TypeError
        When a part is neither a primitive nor a combination of them: only
        these can be drawn so far.
    """
    traces = [
        go.Mesh3d(
            x=surface.vertices[:, 0],
            y=surface.vertices[:, 1],
            z=surface.vertices[:, 2],
            i=surface.triangles[:, 0],
            j=surface.triangles[:, 1],
            k=surface.triangles[:, 2],
            name=part.name,
            color=COLOURS[index % len(COLOURS)],
            showlegend=True,
            hovertemplate=f"{part.name}<br>(%{{x:.3g}}, %{{y:.3g}}, %{{z:.3g}})<extra></extra>",
            lighting={"ambient": 0.45, "diffuse": 0.75, "specular": 0.15, "roughness": 0.6},
            lightposition={"x": 1000, "y": 2000, "z": 3000},
        )
        for index, (part, surface) in enumerate(
            (part, mesh(part, substitution, segments, assembly.frame(part)))
            for part in (_drawable(region) for region in assembly.regions)
        )
    ]
    layout = go.Layout(
        scene={
            "aspectmode": "data",
            "xaxis_title": "x",
            "yaxis_title": "y",
            "zaxis_title": "z",
            "camera": {"eye": {"x": 1.4, "y": -1.9, "z": 1.1}},
        },
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
        legend={"itemclick": "toggle"},
    )
    return go.Figure(data=traces, layout=layout)


def _drawable(region: Region) -> Primitive | Combination:
    """``region``, which must be a primitive or a combination to be drawn.

    Raises
    ------
    TypeError
        When it is not.
    """
    if not isinstance(region, Box | Sphere | Cylinder | Combination):
        kind = type(region).__name__
        raise TypeError(f"only primitives and combinations can be drawn so far, and {region.name} is a {kind}")
    return region
