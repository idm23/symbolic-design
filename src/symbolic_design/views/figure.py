"""Interactive 3D figures of solids, drawn with Plotly.

A figure shows parts, each placed by a frame, at one choice of sizes: every
symbol in their sizes and frames is given a value by a substitution. It can
be turned and zoomed in a notebook, and each part can be hidden from the
legend.
"""

from collections.abc import Mapping

import plotly.graph_objects as go
import sympy as sp

from symbolic_design.exact import Value
from symbolic_design.solids.primitives import Primitive
from symbolic_design.substitution import Replaced
from symbolic_design.views.mesh import mesh

#: Colours given to parts in turn: muted, and distinct from each other under the default lighting.
COLOURS: tuple[str, ...] = ("#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756", "#72B7B2", "#9D755D", "#BAB0AC")


def figure(
    placed: Mapping[Primitive, sp.ImmutableMatrix], substitution: Mapping[Replaced, Value], segments: int = 64
) -> go.Figure:
    """A 3D figure of each part in ``placed`` at its frame, sizes and frames given values by ``substitution``.

    A frame may use any part's dimensions, its own part's included. Axes
    are drawn to one scale, so parts keep their proportions. Curved surfaces
    are cut into ``segments`` around each circle.

    Raises
    ------
    ValueError
        When ``substitution`` leaves a symbol in a part's sizes or frame
        without a value.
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
            (part, mesh(part, substitution, segments, frame)) for part, frame in placed.items()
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
