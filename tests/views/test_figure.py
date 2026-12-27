"""Plotly figures of assemblies: one coloured, named surface a part, where the assembly places it, to one scale."""

from dataclasses import dataclass, field

import numpy as np
import plotly.graph_objects as go
import pytest
import sympy as sp
from sympy.logic.boolalg import Boolean

from symbolic_design.assembly import Assembly
from symbolic_design.regions.combination import Combination, Operation
from symbolic_design.regions.primitives import Box, Cylinder, Sphere
from symbolic_design.regions.region import IDENTITY, build_frame
from symbolic_design.views.figure import figure


@dataclass(frozen=True, eq=False)
class _Below:
    """A region that is not a primitive: everything below the plane z = 0."""

    name: str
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


def test_each_part_is_one_named_surface_where_the_assembly_places_it() -> None:
    """A ball on a block and a rod on the ball: three meshes, named, coloured apart and placed, to one scale."""
    block, ball, rod = Box("block"), Sphere("ball"), Cylinder("rod")
    world = Assembly("world")
    world.place(block, IDENTITY)
    world.place(ball, build_frame(translation=(3, 0, 0)), on=block)
    world.place(rod, build_frame(translation=(3, 0, 0)), on=ball)
    sizes = {block.width: 1, block.depth: 1, block.height: 1, ball.radius: 1, rod.radius: 1, rod.length: 1}
    drawn = figure(world, sizes)
    traces = [trace for trace in drawn.data if isinstance(trace, go.Mesh3d)]
    assert [trace.name for trace in traces] == ["block", "ball", "rod"]
    assert len({str(trace.color) for trace in traces}) == 3
    assert [np.asarray(trace.x).min() for trace in traces] == pytest.approx([-0.5, 2.0, 5.0])
    assert drawn.layout.scene.aspectmode == "data"


def test_a_part_without_values_is_not_drawn() -> None:
    """A figure needs every size."""
    block = Box("block")
    world = Assembly("world")
    world.place(block, IDENTITY)
    with pytest.raises(ValueError, match="to draw block"):
        figure(world, {block.width: sp.Integer(1)})


def test_a_combination_is_drawn_as_one_surface() -> None:
    """A block with a ball cut from its corner, placed along x: one mesh, named for the combination."""
    block, ball = Box("block"), Sphere("ball")
    corner = build_frame(translation=(block.width / 2, block.depth / 2, block.height / 2))
    nicked = Combination("nicked", Operation.DIFFERENCE, block, ball, corner)
    world = Assembly("world")
    world.place(nicked, build_frame(translation=(10, 0, 0)))
    drawn = figure(world, {block.width: 2, block.depth: 2, block.height: 2, ball.radius: 1}, segments=16)
    traces = [trace for trace in drawn.data if isinstance(trace, go.Mesh3d)]
    assert [trace.name for trace in traces] == ["nicked"]
    assert np.asarray(traces[0].x).min() == pytest.approx(9, abs=0.2)


def test_only_primitives_and_combinations_are_drawn_so_far() -> None:
    """Any region can be placed, but only primitives and combinations have meshes yet."""
    world = Assembly("world")
    world.place(_Below("ground"), IDENTITY)
    with pytest.raises(TypeError, match="only primitives and combinations can be drawn so far, and ground is a _Below"):
        figure(world, {})
