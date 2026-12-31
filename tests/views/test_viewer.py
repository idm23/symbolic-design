"""Interactive views: the shader written out from the parts' conditions, and the page that holds it."""

import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

import pytest
import sympy as sp
from sympy.logic.boolalg import Boolean

from symbolic_design.assembly import Assembly
from symbolic_design.frames import Frame
from symbolic_design.ids import new_id
from symbolic_design.regions.combination import Combination, Operation
from symbolic_design.regions.primitives import Box, Cylinder, Sphere
from symbolic_design.rotations import RowsRotation
from symbolic_design.serialization.expressions import Json
from symbolic_design.substitution import substitute
from symbolic_design.views.shader import fragment_shader
from symbolic_design.views.viewer import viewer

_GREY = [(0.5, 0.5, 0.5)]


@dataclass(frozen=True, eq=False)
class _Rounded:
    """A region of degree four: the superellipsoid x^4 + y^4 + z^4 <= 1."""

    name: str
    id: str = field(default_factory=new_id)
    x: sp.Dummy = field(default_factory=lambda: sp.Dummy("rounded.x", real=True))
    y: sp.Dummy = field(default_factory=lambda: sp.Dummy("rounded.y", real=True))
    z: sp.Dummy = field(default_factory=lambda: sp.Dummy("rounded.z", real=True))

    @property
    def closed_inside(self) -> Boolean:
        """On or within the surface."""
        return sp.Le(self.x**4 + self.y**4 + self.z**4, 1)

    @property
    def open_inside(self) -> Boolean:
        """Within the surface."""
        return sp.Lt(self.x**4 + self.y**4 + self.z**4, 1)

    def to_dict(self) -> dict[str, Json]:
        """Its kind, name and id."""
        return {"kind": "rounded", "name": self.name, "id": self.id}

    @classmethod
    def from_dict(cls, entry: Json) -> Self:
        """The a rounded cube ``entry`` writes."""
        match entry:
            case {"kind": "rounded", "name": str(name), "id": str(made_id)}:
                return cls(name, made_id)
            case _:
                raise ValueError(f"{entry!r} is not a rounded cube")


def _drilled() -> tuple[Assembly, dict[sp.Symbol, float]]:
    """A rounded cube with a bore through it, turned and moved off the origin, so every coefficient is in play."""
    cube, ball, hole = Box("cube"), Sphere("ball"), Cylinder("hole")
    rounded = Combination("rounded", Operation.INTERSECTION, cube, ball)
    drilled = Combination("drilled", Operation.DIFFERENCE, rounded, hole)
    world = Assembly("world")
    turn = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    world.place(drilled, Frame(translation=(1, -2, 0.5), rotation=RowsRotation(turn)))
    return world, {cube.width: 2, cube.depth: 2, cube.height: 2, ball.radius: 1.3, hole.radius: 0.5, hole.length: 3}


def _as_python(test: str) -> str:
    """A GLSL test of the point ``p`` as Python, on ``px``, ``py`` and ``pz``."""
    return test.replace("&&", " and ").replace("||", " or ").replace("!", " not ").replace("p.", "p")


def test_the_shader_tests_a_point_as_the_condition_does() -> None:
    """The GLSL written out for being in the part, read back as Python, agrees with SymPy at seeded random points."""
    world, sizes = _drilled()
    (region,) = world.regions
    shader = fragment_shader(world, sizes, _GREY)
    match = re.search(r"bool inside0\(vec3 p\) \{\n    return (.*);", shader)
    assert match is not None
    test = _as_python(match.group(1))
    condition = substitute(world.closed_inside(region), sizes)
    generator = random.Random(20261227)
    seen = set()
    for _ in range(400):
        point = [generator.uniform(-1, 3), generator.uniform(-4, 0), generator.uniform(-1.5, 2.5)]
        expected = bool(condition.subs(dict(zip((world.x, world.y, world.z), point, strict=True))))
        assert eval(test, {"px": point[0], "py": point[1], "pz": point[2]}) == expected
        seen.add(expected)
    assert seen == {True, False}


def test_the_shader_has_one_meeting_per_part_and_no_powers() -> None:
    """A ball and a block: a function finding each, and every power written as a product, as GLSL needs."""
    ball, block = Sphere("ball"), Box("block")
    world = Assembly("world")
    world.place(ball, Frame())
    world.place(block, Frame(translation=(3, 0, 0)))
    shader = fragment_shader(world, {ball.radius: 1, block.width: 1, block.depth: 1, block.height: 1}, _GREY)
    assert shader.startswith("#version 300 es\n")
    assert "float meet0(" in shader
    assert "float meet1(" in shader
    assert "quadratic(" in shader
    assert "pow(" not in shader


def test_a_part_of_degree_four_is_not_drawn_yet() -> None:
    """Roots are found in closed form, up to degree two along a ray."""
    world = Assembly("world")
    world.place(_Rounded("rounded"), Frame())
    with pytest.raises(ValueError, match="rounded has an inequality of degree 4 along a ray, and only up to 2"):
        fragment_shader(world, {}, _GREY)


def test_a_missing_value_is_named() -> None:
    """A shader cannot be written for a part of unknown size."""
    ball = Sphere("ball")
    world = Assembly("world")
    world.place(ball, Frame())
    with pytest.raises(ValueError, match=r"to draw ball, give values for ball\.radius#[0-9a-f]{8}"):
        fragment_shader(world, {}, _GREY)


def test_a_viewer_is_a_page_shown_in_a_frame_and_saved(tmp_path: Path) -> None:
    """The page holds the shader and the camera; a notebook shows it in a frame of its own; it saves as it is."""
    world, sizes = _drilled()
    view = viewer(world, sizes, eye=(4, -5, 4), target=(1, -2, 0.5), width=320, height=240)
    assert "float meet0(" in view.page
    assert "[4.0, -5.0, 4.0]" in view.page
    assert ">drilled</span>" in view.page
    assert "$" not in view.page.split('<script id="fragment"')[0]
    shown = view._repr_html_()
    assert shown.startswith('<iframe srcdoc="&lt;!DOCTYPE html&gt;')
    assert 'width="320"' in shown
    view.save(tmp_path / "view.html")
    assert (tmp_path / "view.html").read_text(encoding="utf-8") == view.page


def test_a_viewer_checks_its_camera() -> None:
    """As a still picture does: the eye away from the target, and up across the line of sight."""
    world, sizes = _drilled()
    with pytest.raises(ValueError, match="cannot lie along the line of sight"):
        viewer(world, sizes, eye=(0, 0, 5), target=(0, 0, 0))
