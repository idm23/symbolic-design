"""Values written as JSON against their design, and read back: rational sizes, and nothing a design does not allow."""

import json
from pathlib import Path

import pytest
import sympy as sp

from symbolic_design.assembly import Assembly
from symbolic_design.exact import Value
from symbolic_design.frames import Frame
from symbolic_design.joints import Revolute
from symbolic_design.regions.combination import Combination, Operation
from symbolic_design.regions.primitives import Box, Cylinder
from symbolic_design.serialization.design import Design
from symbolic_design.serialization.layout import laid_out
from symbolic_design.serialization.values import dump_values, load_values

MOUNT = sp.Symbol("mount", positive=True)

#: Where the example's values are written out, to be read as a person would read them.
EXAMPLE_FILE = Path(__file__).with_name("values.json")


def _design(pole_id: str = "9013e000") -> tuple[Design, Cylinder, Cylinder, Revolute]:
    """A pole less a pin, turned by a joint, the pin's radius related to the mount."""
    pole, pin = Cylinder("pole", pole_id), Cylinder("pin", "9013e001")
    world = Assembly("world", "9013e002")
    turn = Revolute("turn", id="9013e003")
    pinned = Combination("pinned", Operation.DIFFERENCE, pole, pin, Frame((MOUNT, 0, 0)), "9013e004")
    world.place(pinned, Frame(), joint=turn)
    return Design(world, {pin.radius: MOUNT / 3}), pole, pin, turn


def test_the_example_file_is_the_values_written() -> None:
    """``values.json`` is the example's values, each by its symbol's name, and names its design by digest."""
    design, pole, _, _ = _design()
    text = dump_values(design, {pole.radius: 0.1, pole.length: sp.Rational(3, 2), MOUNT: 2})
    assert text == EXAMPLE_FILE.read_text(encoding="utf-8")


def test_values_read_back_for_the_design_read_back() -> None:
    """Values read against the design read back are the same rationals for the same symbols; floats exactly."""
    design, pole, _, _ = _design()
    text = dump_values(design, {pole.radius: 0.1, pole.length: sp.Rational(3, 2), MOUNT: 2})
    again = Design.from_dict(json.loads(laid_out(design.to_dict())))
    assert load_values(text, again) == {pole.radius: sp.Rational(1, 10), pole.length: sp.Rational(3, 2), MOUNT: 2}
    assert f'"{pole.radius.name}": "1/10"' in text


def test_values_are_for_one_design() -> None:
    """Values read against another design, even one alike but for a name or an id, are refused."""
    design, pole, _, _ = _design()
    text = dump_values(design, {pole.radius: 1})
    written = laid_out(design.to_dict())
    for other in (written.replace('"name": "pole"', '"name": "rod"'), laid_out(_design("9013e0ff")[0].to_dict())):
        with pytest.raises(ValueError, match="these values are for another design"):
            load_values(text, Design.from_dict(json.loads(other)))


@pytest.mark.parametrize(
    ("which", "value", "message"),
    [
        ("stranger", 1, "is not a symbol of the design"),
        ("signless", 1, "is not a symbol of the design"),
        ("turn", 1, "is a joint's variable: a pose gives it values"),
        ("pin", 1, "is related to others in the design"),
        ("pole", sp.sqrt(2), "is sqrt\\(2\\), which is not rational: relate it in the design instead"),
        ("pole", sp.Symbol("free", real=True), "which is not rational"),
        ("pole", 0, "is positive, so it cannot be 0"),
    ],
    ids=["stranger", "signless", "pose", "related", "root", "symbol", "zero"],
)
def test_what_is_not_a_size_is_refused(which: str, value: Value, message: str) -> None:
    """Only symbols of the design, not joints' variables nor related ones; only rationals, positive where need be."""
    design, pole, pin, turn = _design()
    symbol = {
        "stranger": sp.Symbol("stranger", positive=True),
        "signless": sp.Symbol(pole.radius.name, real=True),
        "turn": turn.angle,
        "pin": pin.radius,
        "pole": pole.radius,
    }[which]
    with pytest.raises(ValueError, match=message):
        dump_values(design, {symbol: value})


def test_what_values_cannot_be_is_refused_on_reading_too() -> None:
    """A value edited into a file is checked as one being written is."""
    design, pole, _, _ = _design()
    text = dump_values(design, {pole.radius: 1})
    entry = f'"{pole.radius.name}": "1"'
    with pytest.raises(ValueError, match="is positive, so it cannot be -1"):
        load_values(text.replace(entry, entry.replace('"1"', '"-1"')), design)
    with pytest.raises(ValueError, match=r"no symbol of the design is named 'pole\.width#9013e000'"):
        load_values(text.replace(pole.radius.name, "pole.width#9013e000"), design)
    with pytest.raises(ValueError, match="not a rational number"):
        load_values(text.replace(entry, entry.replace('"1"', '"1.5"')), design)


def test_a_design_with_no_values_has_an_empty_file_of_them() -> None:
    """Every symbol may be left without a value."""
    design = Design(Box("block"))
    assert load_values(dump_values(design, {}), design) == {}
