"""Plotly figures of parts: one coloured, named surface a part, drawn to one scale."""

import numpy as np
import plotly.graph_objects as go
import pytest
import sympy as sp

from symbolic_design.solids.primitives import Box, Cylinder, Sphere
from symbolic_design.solids.solid import IDENTITY, build_frame
from symbolic_design.views.figure import figure


def test_each_part_is_one_named_surface() -> None:
    """Three parts give three meshes, named for the parts, coloured apart and placed, on axes of one scale."""
    block, ball, rod = Box("block"), Sphere("ball"), Cylinder("rod")
    sizes = {block.width: 1, block.depth: 1, block.height: 1, ball.radius: 1, rod.radius: 1, rod.length: 1}
    placed = {block: IDENTITY, ball: build_frame(translation=(3, 0, 0)), rod: build_frame(translation=(6, 0, 0))}
    drawn = figure(placed, sizes)
    traces = [trace for trace in drawn.data if isinstance(trace, go.Mesh3d)]
    assert [trace.name for trace in traces] == ["block", "ball", "rod"]
    assert len({str(trace.color) for trace in traces}) == 3
    assert [np.asarray(trace.x).min() for trace in traces] == pytest.approx([-0.5, 2.0, 5.0])
    assert drawn.layout.scene.aspectmode == "data"


def test_a_part_without_values_is_not_drawn() -> None:
    """A figure needs every size."""
    block = Box("block")
    with pytest.raises(ValueError, match="to draw block"):
        figure({block: IDENTITY}, {block.width: sp.Integer(1)})
