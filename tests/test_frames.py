"""Frames: a rotation and a translation, kept as stated, checked where they could fail, undone exactly."""

import json
import random

import pytest
import sympy as sp

from symbolic_design.directions import Axis, Normalized
from symbolic_design.frames import IDENTITY, Frame, as_frame, into_frame
from symbolic_design.rotations import OntoRotation, RowsRotation, TurnRotation
from symbolic_design.serialization.expressions import Json

THETA = sp.Symbol("theta", real=True)
X, Y, Z = sp.symbols("x y z", real=True)


def _rotation(rng: random.Random) -> sp.Matrix:
    """A random exact rotation: turns about z, then x, then z, each a rational multiple of pi."""
    first, tilt, last = (sp.pi * sp.Rational(rng.randint(0, 23), 12) for _ in range(3))
    return sp.rot_axis3(first) * sp.rot_axis1(tilt) * sp.rot_axis3(last)


def test_the_default_frame_is_the_identity() -> None:
    """No rotation and no translation is the identity."""
    assert Frame() == IDENTITY
    assert IDENTITY.matrix == sp.eye(4)


def test_a_frame_turns_then_moves() -> None:
    """A point p of the region is rotation * p + translation; seeded random exact rotations and moves."""
    rng = random.Random(20261224)
    for _ in range(10):
        rotation = _rotation(rng)
        translation = [sp.Rational(rng.randint(-9, 9), rng.randint(1, 4)) for _ in range(3)]
        point = sp.Matrix([rng.randint(-5, 5) for _ in range(3)])
        frame = Frame(translation=translation, rotation=RowsRotation(rotation))
        assert frame.matrix * sp.Matrix([*point, 1]) == sp.Matrix([*(rotation * point + sp.Matrix(translation)), 1])


def test_a_frame_keeps_what_it_was_given() -> None:
    """The rotation is the very form given, and the translation its entries made exact."""
    onto = OntoRotation(Normalized(1, 2, 2))
    frame = Frame(translation=(0.5, THETA, 1), rotation=onto)
    assert frame.rotation is onto
    assert frame.translation == (sp.Rational(1, 2), THETA, 1)


def test_floats_are_read_as_the_decimals_they_print_as() -> None:
    """0.6 and 0.8 are 3/5 and 4/5, which make an exact rotation; 0.5 is a half."""
    frame = Frame(translation=(0, 0, 0.5), rotation=RowsRotation([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]]))
    assert frame.matrix[:3, :] == sp.Matrix(
        [
            [sp.Rational(3, 5), -sp.Rational(4, 5), 0, 0],
            [sp.Rational(4, 5), sp.Rational(3, 5), 0, 0],
            [0, 0, 1, sp.Rational(1, 2)],
        ]
    )


def test_a_translation_has_three_entries() -> None:
    """A translation of two entries is refused."""
    with pytest.raises(ValueError, match="a translation has 3 entries, not 2"):
        Frame(translation=(0, 0))


def test_into_frame_undoes_the_frame() -> None:
    """A point carried out of a frame, then back into it, is where it started: seeded random exact frames."""
    rng = random.Random(20261225)
    for _ in range(10):
        translation = [rng.randint(-5, 5) for _ in range(3)]
        frame = Frame(translation=translation, rotation=RowsRotation(_rotation(rng))).matrix
        point = [rng.randint(-5, 5) for _ in range(3)]
        carried = frame * sp.Matrix([*point, 1])
        x, y, z = (carried[row] for row in range(3))
        assert isinstance(x, sp.Expr)
        assert isinstance(y, sp.Expr)
        assert isinstance(z, sp.Expr)
        back = into_frame(frame, x, y, z)
        assert all(sp.simplify(coordinate - start) == 0 for coordinate, start in zip(back, point, strict=True))


def test_into_frame_is_in_the_point_s_symbols() -> None:
    """Into a frame turned a quarter about z and moved by (1, 0, 0): x' = y, y' = 1 - x."""
    frame = Frame(translation=(1, 0, 0), rotation=TurnRotation(Axis.Z, sp.pi / 2)).matrix
    assert into_frame(frame, X, Y, Z) == (Y, 1 - X, Z)


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        (sp.eye(3), "a frame is 4 by 4, not 3 by 3"),
        (sp.diag(1, 1, 1, 2), r"bottom row is \(0, 0, 0, 1\)"),
        (sp.diag(1, 1, -1, 1), "cannot be shown to be a rotation"),
    ],
    ids=["shape", "bottom row", "reflection"],
)
def test_as_frame_refuses_what_is_not_a_rigid_frame(matrix: sp.Matrix, message: str) -> None:
    """A frame is 4 by 4, homogeneous, and rigid."""
    with pytest.raises(ValueError, match=message):
        as_frame(matrix)


def test_as_frame_reads_floats_exactly() -> None:
    """A frame given with floats is kept as the decimals they print as."""
    matrix = sp.Matrix([[0.6, -0.8, 0, 0.1], [0.8, 0.6, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    frame = as_frame(matrix)
    assert frame[0, 3] == sp.Rational(1, 10)
    assert frame[0, 0] == sp.Rational(3, 5)


@pytest.mark.parametrize(
    "frame",
    [
        IDENTITY,
        Frame((1, THETA, sp.Rational(-1, 2))),
        Frame(rotation=OntoRotation(Normalized(1, 2, 2))),
        Frame((0, 0, sp.sqrt(2)), TurnRotation(Axis.X, THETA)),
    ],
    ids=["identity", "translation", "rotation", "both"],
)
def test_a_frame_reads_back_as_it_was_stated(frame: Frame) -> None:
    """Written as JSON and read, a frame is the same translation and the same rotation, in its form."""
    assert Frame.from_dict(json.loads(json.dumps(frame.to_dict()))) == frame


def test_what_a_frame_does_not_do_is_not_written() -> None:
    """The identity is an empty object; a frame that only moves has no rotation."""
    assert IDENTITY.to_dict() == {}
    assert Frame((0, 0, 1)).to_dict() == {"translation": ["0", "0", "1"]}


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"translation": ["1", "2"]}, "is not a translation of three entries"),
        ({"turn": {"kind": "axis", "axis": "z"}}, "is not a frame"),
        (["0", "0", "0"], "is not a frame"),
    ],
    ids=["two entries", "unknown field", "not an object"],
)
def test_what_is_not_a_frame_is_refused(entry: Json, message: str) -> None:
    """A frame is an object of a translation of three entries and a rotation, and nothing else."""
    with pytest.raises(ValueError, match=message):
        Frame.from_dict(entry)
