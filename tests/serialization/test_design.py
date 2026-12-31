"""Designs written as JSON and read back: the same regions, frames, joints and relations, symbol for symbol."""

import json
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import sympy as sp

from symbolic_design.assembly import Assembly
from symbolic_design.directions import Axis, Normalized
from symbolic_design.exact import as_expression
from symbolic_design.frames import Frame
from symbolic_design.joints import Prismatic, Revolute
from symbolic_design.regions.combination import Combination, Operation
from symbolic_design.regions.primitives import Box, Cylinder, Frustum, HalfSpace, Sphere
from symbolic_design.rotations import OntoRotation, TurnRotation
from symbolic_design.serialization.design import Design
from symbolic_design.serialization.expressions import Json
from symbolic_design.serialization.layout import laid_out

#: A size of the design that is no region's: a parameter.
MOUNT = sp.Symbol("mount", positive=True)


def _ids(first: int) -> Iterator[str]:
    """Ids counted up from ``first``, given by hand so that the example files are the same at every run."""
    return (f"{number:08x}" for number in range(first, first + 0x100))


def _link() -> Design:
    """A link: a pole less a pin placed by the pole's and the pin's own sizes, a cap, and a cut, with relations."""
    ids = _ids(0x11CE0000)
    pole, pin, cap = Cylinder("pole", next(ids)), Cylinder("pin", next(ids)), Frustum("cap", next(ids))
    frame = Frame((0, 0, pole.length / 2 - pin.radius), OntoRotation(Axis.X))
    pinned = Combination("pinned", Operation.DIFFERENCE, pole, pin, frame, next(ids))
    capped = Combination("capped", Operation.UNION, pinned, cap, Frame((0, 0, pole.length / 2)), next(ids))
    floor = HalfSpace("floor", next(ids))
    cut = Combination(
        "cut", Operation.DIFFERENCE, capped, floor, Frame((0, 0, -MOUNT), OntoRotation(-Axis.Z)), next(ids)
    )
    return Design(cut, {pin.radius: MOUNT / 3, cap.top_radius: pole.radius / 2})


def _robot() -> Design:
    """A post on the ground, an arm turned on it, a slider along the arm, and a ball on that."""
    ids = _ids(0x0B070000)
    world = Assembly("world", next(ids))
    post, arm = Box("post", next(ids)), Box("arm", next(ids))
    slider, ball = Box("slider", next(ids)), Sphere("ball", next(ids))
    world.place(post, Frame((0, 0, post.height / 2)))
    on_post = Frame((0, 0, post.height / 2), TurnRotation(Axis.X, sp.pi / 2))
    world.place(arm, on_post, on=post, joint=Revolute("turn", -Axis.Y, next(ids)))
    slide = Prismatic("slide", Normalized(1, 0, 1), next(ids))
    world.place(slider, Frame((arm.width / 2, 0, 0)), on=arm, joint=slide)
    world.place(ball, Frame((0, 0, MOUNT)), on=slider)
    return Design(world, {ball.radius: arm.depth / 2})


def _again(design: Design) -> Design:
    """``design`` written as JSON and read back."""
    return Design.from_dict(json.loads(laid_out(design.to_dict())))


@pytest.mark.parametrize(("made", "name"), [(_link, "link"), (_robot, "assembly")], ids=["link", "assembly"])
def test_the_example_files_are_the_designs_written(made: Callable[[], Design], name: str) -> None:
    """``link.design.json`` and ``assembly.design.json``, to be read as a person would, are the designs written."""
    text = Path(__file__).with_name(f"{name}.design.json").read_text(encoding="utf-8")
    assert laid_out(made().to_dict()) == text
    assert laid_out(Design.from_dict(json.loads(text)).to_dict()) == text


def test_a_link_read_back_is_the_same_region_and_relations() -> None:
    """The link read back has the very conditions and relations it had: its symbols are made again by their ids."""
    design = _link()
    again = _again(design)
    assert isinstance(design.root, Combination)
    assert isinstance(again.root, Combination)
    assert again.root.closed_inside == design.root.closed_inside
    assert again.root.open_inside == design.root.open_inside
    assert dict(again.relations) == {symbol: as_expression(value) for symbol, value in design.relations.items()}


def test_an_assembly_read_back_has_the_same_frames_and_variables() -> None:
    """Every region's frame, in the joints' variables, is the same, and so are the variables."""
    design = _robot()
    again = _again(design)
    assert isinstance(design.root, Assembly)
    assert isinstance(again.root, Assembly)
    for before, after in zip(design.root.regions, again.root.regions, strict=True):
        assert again.root.frame(after) == design.root.frame(before)
    turn, slide = again.root.joints
    assert isinstance(turn, Revolute)
    assert isinstance(slide, Prismatic)
    assert again.variables == design.variables == {turn.angle, slide.displacement}


def test_a_relation_cannot_fix_a_joints_variable() -> None:
    """A pose moves a joint; the design does not hold it still."""
    world, block, turn = Assembly("world"), Box("block"), Revolute("turn")
    world.place(block, Frame(), joint=turn)
    with pytest.raises(ValueError, match="is a joint's variable"):
        Design(world, {turn.angle: 0})


def test_a_region_of_ones_own_is_written_but_not_read() -> None:
    """It writes itself, but a design reads only the kinds the package provides."""
    design = _link()
    written = design.to_dict()
    written["root"] = {"kind": "rounded", "name": "rounded", "id": "3f2a9c1e"}
    with pytest.raises(ValueError, match="is not a region: its kind is none of"):
        Design.from_dict(written)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"version": 2}, "not a design of version 1"),
        ({"relations": [[{"real": "mount"}]]}, "is not a relation: a symbol and its value"),
        ({"relations": [["1", "2"]]}, "a relation gives a symbol a value, not 1"),
        ({"extra": True}, "a design is an object of its format, version, root and relations"),
    ],
    ids=["version", "half a relation", "number related", "unknown field"],
)
def test_what_is_not_a_design_is_refused(change: dict[str, Json], message: str) -> None:
    """A file of another version, a relation that is not a symbol and its value, or a field a design has not."""
    with pytest.raises(ValueError, match=message):
        Design.from_dict({**_link().to_dict(), **change})
