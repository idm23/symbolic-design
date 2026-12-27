"""Pictures ray cast from an assembly: the parts in their colours, shaded, on the background."""

import math
from dataclasses import dataclass, field

import numpy as np
import pytest
import sympy as sp
from sympy.logic.boolalg import Boolean

from symbolic_design.assembly import Assembly
from symbolic_design.regions.primitives import Sphere
from symbolic_design.regions.region import build_frame
from symbolic_design.views.render import BACKGROUND, render


@dataclass(frozen=True, eq=False)
class _Below:
    """An unbounded region: everything below the plane z = 0."""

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


def test_a_ball_fills_the_middle_and_spans_its_angle() -> None:
    """A unit ball seen from 10 away: coloured at the centre, background at the corners, and as wide as it subtends."""
    ball = Sphere("ball")
    world = Assembly("world")
    world.place(ball, build_frame())
    field_of_view = 0.5
    picture = render(
        world, {ball.radius: 1}, eye=(0, -10, 0), target=(0, 0, 0), field_of_view=field_of_view, width=81, height=81
    )
    assert picture.shape == (81, 81, 3)
    assert picture.dtype == np.uint8
    assert tuple(picture[40, 40]) != BACKGROUND
    assert tuple(picture[0, 0]) == BACKGROUND
    across = int(np.sum(np.any(picture[40] != BACKGROUND, axis=1)))
    expected = 81 * math.tan(math.asin(1 / 10)) / math.tan(field_of_view / 2)
    assert across == pytest.approx(expected, abs=2)


def test_an_unbounded_ground_runs_to_the_horizon() -> None:
    """Everything below z = 0, seen level from above it: drawn below the middle of the picture, not above."""
    world = Assembly("world")
    world.place(_Below("ground"), build_frame())
    picture = render(world, {}, eye=(0, 0, 1), target=(0, 10, 1), width=40, height=30)
    assert all(tuple(pixel) == BACKGROUND for pixel in picture[:14].reshape(-1, 3))
    assert all(tuple(pixel) != BACKGROUND for pixel in picture[16:].reshape(-1, 3))


@pytest.mark.parametrize(
    ("eye", "target", "field_of_view", "message"),
    [
        ((1, 2, 3), (1, 2, 3), math.pi / 4, "the eye cannot be at the target"),
        ((0, 0, 5), (0, 0, 0), math.pi / 4, "cannot lie along the line of sight"),
        ((0, -5, 0), (0, 0, 0), math.pi, "between 0 and pi"),
    ],
)
def test_a_camera_must_look_somewhere(
    eye: tuple[float, float, float], target: tuple[float, float, float], field_of_view: float, message: str
) -> None:
    """The eye away from the target, up across the line of sight, and a field of view that is an angle."""
    world = Assembly("world")
    world.place(_Below("ground"), build_frame())
    with pytest.raises(ValueError, match=message):
        render(world, {}, eye=eye, target=target, field_of_view=field_of_view)
