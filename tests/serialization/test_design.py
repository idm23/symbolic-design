"""Designs written as JSON and read back: the same regions, frames, joints and relations, made afresh."""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import sympy as sp
from sympy.logic.boolalg import Boolean

from symbolic_design.assembly import Assembly
from symbolic_design.directions import Axis, Components, Normalized, Spherical, UnitVector
from symbolic_design.exact import as_expression
from symbolic_design.frames import Frame
from symbolic_design.joints import Prismatic, Revolute
from symbolic_design.regions.combination import Combination, Operation
from symbolic_design.regions.primitives import Box, Cylinder, Empty, Frustum, HalfSpace, Sphere
from symbolic_design.regions.region import Region
from symbolic_design.rotations import ComposedRotation, OntoRotation, Rotation, RowsRotation, TurnRotation
from symbolic_design.serialization.design import Design, dump_design, load_design, symbols, variables

MOUNT = sp.Symbol("mount", positive=True)
TILT = sp.Symbol("tilt", real=True)

#: A rotation in every form, and a direction in every form among them.
_ROTATIONS: list[Rotation] = [
    RowsRotation([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]]),
    TurnRotation(Axis.MINUS_X, sp.pi / 3),
    TurnRotation(Normalized(1, MOUNT, 2), TILT),
    OntoRotation(UnitVector(sp.Rational(2, 3), sp.Rational(-1, 3), sp.Rational(2, 3))),
    OntoRotation(Spherical(sp.pi / 6, TILT)),
    ComposedRotation(OntoRotation(Normalized(1, 2, 2)), TurnRotation(Axis.Z, sp.pi / 2)),
]


def _link() -> Design:
    """A link: a pole less a pin placed by the pole's and the pin's own sizes, a cap, and a cut, with relations."""
    pole, pin, cap = Cylinder("pole"), Cylinder("pin"), Frustum("cap")
    pinned = Combination(
        "pinned", Operation.DIFFERENCE, pole, pin, Frame((0, 0, pole.length / 2 - pin.radius), OntoRotation(Axis.X))
    )
    capped = Combination("capped", Operation.UNION, pinned, cap, Frame((0, 0, pole.length / 2)))
    cut = Combination(
        "cut", Operation.DIFFERENCE, capped, HalfSpace("floor"), Frame((0, 0, -MOUNT), OntoRotation(-Axis.Z))
    )
    return Design(cut, {pin.radius: MOUNT / 3, cap.top_radius: pole.radius / 2})


def _robot() -> Design:
    """A post on the ground, an arm turned on it, a slider along the arm, and a ball on that."""
    world = Assembly("world")
    post, arm, slider, ball = Box("post"), Box("arm"), Box("slider"), Sphere("ball")
    world.place(post, Frame((0, 0, post.height / 2)))
    world.place(
        arm, Frame((0, 0, post.height / 2), TurnRotation(Axis.X, sp.pi / 2)), on=post, joint=Revolute("turn", -Axis.Y)
    )
    world.place(slider, Frame((arm.width / 2, 0, 0)), on=arm, joint=Prismatic("slide", Normalized(1, 0, 1)))
    world.place(ball, Frame((0, 0, MOUNT)), on=slider)
    return Design(world, {ball.radius: arm.depth / 2})


def _renaming(design: Design, again: Design) -> dict[sp.Symbol, sp.Symbol]:
    """Each symbol of ``design`` and each region's coordinates, to those of ``again``, which was read from it."""
    old, new = symbols(design), symbols(again)
    renaming = {old[key]: new[key] for key in old}
    for before, after in zip(_regions(design.root), _regions(again.root), strict=True):
        renaming |= {before.x: after.x, before.y: after.y, before.z: after.z}
    return renaming


def _regions(root: Region | Assembly) -> list[Region]:
    """Every region in ``root``, each once, in the order they are written."""
    found: list[Region] = []
    for region in root.regions if isinstance(root, Assembly) else [root]:
        _gather(region, found)
    return found


def _gather(region: Region, found: list[Region]) -> None:
    """``region`` and the regions it combines, those first, into ``found``."""
    if region in found:
        return
    if isinstance(region, Combination):
        _gather(region.first, found)
        _gather(region.second, found)
    found.append(region)


def _renamed(condition: Boolean, renaming: dict[sp.Symbol, sp.Symbol]) -> Boolean:
    """``condition`` with its symbols renamed."""
    renamed = condition.xreplace(renaming)
    assert isinstance(renamed, Boolean)
    return renamed


@pytest.mark.parametrize("made", [_link, _robot], ids=["link", "assembly"])
def test_a_design_is_written_the_same_after_reading_it_back(made: Callable[[], Design]) -> None:
    """Writing, reading and writing again gives the same text."""
    text = dump_design(made())
    assert dump_design(load_design(text)) == text


@pytest.mark.parametrize(("made", "name"), [(_link, "link"), (_robot, "assembly")], ids=["link", "assembly"])
def test_the_example_files_are_the_designs_written(made: Callable[[], Design], name: str) -> None:
    """``link.design.json`` and ``assembly.design.json``, to be read as a person would, are the designs written."""
    assert dump_design(made()) == Path(__file__).with_name(f"{name}.design.json").read_text(encoding="utf-8")


def test_a_link_read_back_is_the_same_region() -> None:
    """The link's condition, its symbols renamed to the ones read, is the condition of the link read."""
    design = _link()
    again = load_design(dump_design(design))
    assert isinstance(design.root, Combination)
    assert isinstance(again.root, Combination)
    renaming = _renaming(design, again)
    assert again.root.closed_inside == _renamed(design.root.closed_inside, renaming)
    assert again.root.open_inside == _renamed(design.root.open_inside, renaming)
    assert {
        renaming[symbol]: as_expression(value).xreplace(renaming) for symbol, value in design.relations.items()
    } == dict(again.relations)


def test_an_assembly_read_back_has_the_same_frames_and_joints() -> None:
    """Every region's frame, in the joints' variables, is the same; so are the joints, in kind, name and axis."""
    design = _robot()
    again = load_design(dump_design(design))
    assert isinstance(design.root, Assembly)
    assert isinstance(again.root, Assembly)
    renaming = _renaming(design, again)
    for before, after in zip(design.root.regions, again.root.regions, strict=True):
        assert again.root.frame(after) == design.root.frame(before).xreplace(renaming)
    for before, after in zip(design.root.joints, again.root.joints, strict=True):
        assert (type(after), after.name) == (type(before), before.name)
        assert after.motion == before.motion.xreplace(renaming)
    turn, slide = again.root.joints
    assert isinstance(turn, Revolute)
    assert isinstance(slide, Prismatic)
    assert variables(again) == {turn.angle, slide.displacement}


@pytest.mark.parametrize("rotation", _ROTATIONS)
def test_every_rotation_is_written_in_its_own_form(rotation: Rotation) -> None:
    """A rotation reads back in the form it was stated in, with the same matrix."""
    block = Box("block")
    design = Design(Combination("turned", Operation.UNION, Empty("start"), block, Frame((1, 0, 0), rotation)))
    again = load_design(dump_design(design))
    assert isinstance(again.root, Combination)
    assert type(again.root.frame.rotation) is type(rotation)
    renaming = _renaming(design, again)
    assert sp.simplify(again.root.frame.rotation.matrix - rotation.matrix.xreplace(renaming)) == sp.zeros(3, 3)


def test_a_design_read_twice_is_two_designs() -> None:
    """Reading makes every region, joint and parameter afresh, so two readings share no symbols."""
    text = dump_design(_robot())
    first, second = load_design(text), load_design(text)
    assert not set(symbols(first).values()) & set(symbols(second).values())
    assert not set(symbols(first).values()) & set(symbols(_robot()).values())


def test_symbols_are_keyed_by_their_owners_and_parameters_by_their_names() -> None:
    """A region named like one before it gets a count; a parameter is keyed by its name, and says if it is positive."""
    first, second = Sphere("ball"), Sphere("ball")
    design = Design(Combination("pair", Operation.UNION, first, second, Frame((MOUNT, 0, 0))))
    keys = symbols(design)
    assert keys == {"ball.radius": first.radius, "ball#2.radius": second.radius, "mount": MOUNT}
    again = symbols(load_design(dump_design(design)))
    assert again["mount"].is_positive


def test_a_region_used_twice_is_written_once_and_shared() -> None:
    """A ball combined with itself is one ball, read back as one."""
    ball = Sphere("ball")
    design = Design(Combination("pair", Operation.UNION, ball, ball, Frame((3, 0, 0))))
    again = load_design(dump_design(design))
    assert isinstance(again.root, Combination)
    assert again.root.first is again.root.second
    assert list(symbols(again)) == ["ball.radius"]


@dataclass(frozen=True, eq=False)
class _Everywhere:
    """A region of a kind the package does not provide."""

    name: str
    x: sp.Dummy = field(default_factory=lambda: sp.Dummy("x", real=True))
    y: sp.Dummy = field(default_factory=lambda: sp.Dummy("y", real=True))
    z: sp.Dummy = field(default_factory=lambda: sp.Dummy("z", real=True))

    @property
    def closed_inside(self) -> Boolean:
        """Always."""
        return sp.true

    @property
    def open_inside(self) -> Boolean:
        """Always."""
        return sp.true


@dataclass(frozen=True)
class _Up:
    """A direction of a form the package does not provide."""

    @property
    def unit(self) -> Components:
        """Straight up."""
        return sp.Integer(0), sp.Integer(0), sp.Integer(1)


def test_kinds_the_package_does_not_provide_are_refused() -> None:
    """There is no knowing how to make them again."""
    with pytest.raises(TypeError, match="space is a _Everywhere, which cannot be written"):
        dump_design(Design(_Everywhere("space")))
    with pytest.raises(TypeError, match="a direction that is a _Up cannot be written"):
        dump_design(
            Design(
                Combination("up", Operation.UNION, Empty("start"), Box("block"), Frame(rotation=OntoRotation(_Up())))
            )
        )


def test_what_a_design_cannot_hold_is_refused() -> None:
    """A parameter not known to be real, a relation fixing a joint, a frame using coordinates, a sine of a size."""
    block = Box("block")
    unknown = sp.Symbol("unknown")
    with pytest.raises(ValueError, match="parameter unknown is not known to be real"):
        dump_design(Design(block, {block.width: unknown}))
    world = Assembly("world")
    turn = Revolute("turn")
    world.place(block, Frame(), joint=turn)
    with pytest.raises(ValueError, match="is a joint's variable"):
        dump_design(Design(world, {turn.angle: 0}))
    ball = Sphere("ball")
    with pytest.raises(ValueError, match="is a coordinate"):
        dump_design(Design(Combination("odd", Operation.UNION, block, ball, Frame((block.x, 0, 0)))))
    with pytest.raises(ValueError, match="cannot be written"):
        dump_design(Design(Combination("odd", Operation.UNION, block, ball, Frame((sp.sin(ball.radius), 0, 0)))))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (('"symbolic-design design"', '"another format"'), "not a design of version 1"),
        (('"kind": "cylinder"', '"kind": "cone"'), "of no kind a region can be: 'cone'"),
        (('"first": "pole"', '"first": "pinned"'), "no region is keyed pinned, or it is used before it is written"),
        (('"symbol": "pole.length"', '"symbol": "pole.height"'), "no symbol of the design is 'pole.height'"),
        (('"operation": "difference"', '"operation": "DIFFERENCE"'), "'DIFFERENCE' is not an operation"),
        (('{"axis": "x"}', '{"axis": "w"}'), "'w' is not an axis"),
    ],
    ids=["format", "kind", "order", "symbol", "operation", "axis"],
)
def test_what_is_not_a_design_is_refused(change: tuple[str, str], message: str) -> None:
    """A file of another format, an unknown kind, a region used before it is written, or an unknown symbol."""
    text = dump_design(_link())
    old, new = change
    assert old in text
    with pytest.raises(ValueError, match=message):
        load_design(text.replace(old, new, 1))
