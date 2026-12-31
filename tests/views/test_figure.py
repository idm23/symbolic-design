"""Plotly figures of assemblies: one coloured, named surface a part, where the assembly places it, to one scale."""

from dataclasses import dataclass, field
from typing import Self

import numpy as np
import plotly.graph_objects as go
import pytest
import sympy as sp
from sympy.logic.boolalg import Boolean

from symbolic_design.assembly import Assembly
from symbolic_design.frames import IDENTITY, Frame
from symbolic_design.ids import new_id
from symbolic_design.regions.combination import Combination, Operation
from symbolic_design.regions.primitives import Box, Cylinder, Sphere
from symbolic_design.serialization.expressions import Json
from symbolic_design.views.figure import figure


@dataclass(frozen=True, eq=False)
class _Everywhere:
    """A region that is neither a primitive nor a combination: all of space."""

    name: str
    id: str = field(default_factory=new_id)
    x: sp.Dummy = field(default_factory=lambda: sp.Dummy("everywhere.x", real=True))
    y: sp.Dummy = field(default_factory=lambda: sp.Dummy("everywhere.y", real=True))
    z: sp.Dummy = field(default_factory=lambda: sp.Dummy("everywhere.z", real=True))

    @property
    def closed_inside(self) -> Boolean:
        """Always."""
        return sp.true

    @property
    def open_inside(self) -> Boolean:
        """Always."""
        return sp.true

    def to_dict(self) -> dict[str, Json]:
        """Its kind, name and id."""
        return {"kind": "everywhere", "name": self.name, "id": self.id}

    @classmethod
    def from_dict(cls, entry: Json) -> Self:
        """The all of space ``entry`` writes."""
        match entry:
            case {"kind": "everywhere", "name": str(name), "id": str(made_id)}:
                return cls(name, made_id)
            case _:
                raise ValueError(f"{entry!r} is not all of space")


def test_each_part_is_one_named_surface_where_the_assembly_places_it() -> None:
    """A ball on a block and a rod on the ball: three meshes, named, coloured apart and placed, to one scale."""
    block, ball, rod = Box("block"), Sphere("ball"), Cylinder("rod")
    world = Assembly("world")
    world.place(block, IDENTITY)
    world.place(ball, Frame(translation=(3, 0, 0)), on=block)
    world.place(rod, Frame(translation=(3, 0, 0)), on=ball)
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
    corner = Frame(translation=(block.width / 2, block.depth / 2, block.height / 2))
    nicked = Combination("nicked", Operation.DIFFERENCE, block, ball, corner)
    world = Assembly("world")
    world.place(nicked, Frame(translation=(10, 0, 0)))
    drawn = figure(world, {block.width: 2, block.depth: 2, block.height: 2, ball.radius: 1}, segments=16)
    traces = [trace for trace in drawn.data if isinstance(trace, go.Mesh3d)]
    assert [trace.name for trace in traces] == ["nicked"]
    assert np.asarray(traces[0].x).min() == pytest.approx(9, abs=0.2)


def test_only_primitives_and_combinations_are_drawn_so_far() -> None:
    """Any region can be placed, but only primitives and combinations have meshes yet."""
    world = Assembly("world")
    world.place(_Everywhere("space"), IDENTITY)
    with pytest.raises(TypeError, match="can be drawn so far, and space is a _Everywhere"):
        figure(world, {})
