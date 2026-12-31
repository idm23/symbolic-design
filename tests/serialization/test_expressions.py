"""Exact expressions written as JSON and read back: the same expression, written the same way every time."""

import json
from pathlib import Path

import pytest
import sympy as sp

from symbolic_design.ids import owned
from symbolic_design.serialization.expressions import Json, number, rational, read, written
from symbolic_design.serialization.layout import laid_out

#: Symbols as regions and joints make them, and one made by hand.
A = owned("pin", "3f2a9c1e", "radius", positive=True)
B = sp.Symbol("mount", real=True)
LENGTH = owned("pole", "8b07d4e2", "length", positive=True)
TILT = owned("S", "5c1d90a7", "angle", positive=False)

#: Where the examples are written out, to be read as a person would read them.
EXAMPLES_FILE = Path(__file__).with_name("expressions.json")

#: An expression of each sort that can be written, by what it is: the file above holds them written and laid out.
EXAMPLES: dict[str, sp.Expr] = {
    "a whole number": sp.Integer(3),
    "a fraction": sp.Rational(-7, 3),
    "a symbol": A,
    "a third of the mount": B / 3,
    "half the pole's length less the pin's radius": LENGTH / 2 - A,
    "a quotient": 1 / (A + B),
    "a square": A**2,
    "a quarter turn past the tilt": sp.pi / 2 + TILT,
    "the square root of two, halved": sp.sqrt(2) / 2,
    "a power of minus three halves": A ** sp.Rational(-3, 2),
    "the distance between two points": sp.sqrt((LENGTH - B) ** 2 + A**2 + sp.Rational(1, 4)),
}


@pytest.mark.parametrize(
    "expression",
    [
        sp.Integer(0),
        sp.Rational(-7, 3),
        A,
        A / 2 - B,
        3 * A**2 * B - 1,
        1 / (A + B),
        sp.sqrt(A**2 + B**2) / 1000,
        sp.pi / 4 + A,
        sp.sqrt(2) / 2,
        A ** sp.Rational(-3, 2),
    ],
    ids=["zero", "fraction", "symbol", "sum", "product", "quotient", "root", "pi", "root of two", "power of a half"],
)
def test_an_expression_reads_back_as_itself(expression: sp.Expr) -> None:
    """Every sum, product, whole or half power, rational and pi survives being written and read."""
    assert read(written(expression)) == expression


def test_symbols_are_written_by_their_names_and_signs() -> None:
    """A symbol is its sign and its name, a number a string, a sum and a product lists of their terms."""
    assert written(B) == {"real": "mount"}
    assert written(A) == {"positive": "pin.radius#3f2a9c1e"}
    assert written(B / 2) == {"mul": ["1/2", {"real": "mount"}]}
    assert written(sp.sqrt(2)) == {"power": ["2", "1/2"]}


def test_a_symbol_read_back_is_the_symbol_written() -> None:
    """The symbol read back is the one a region makes again from its name and id, not merely one like it."""
    again = read(written(A + TILT))
    assert again == A + TILT
    assert again.free_symbols == {owned("pin", "3f2a9c1e", "radius", positive=True), TILT}


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        (sp.Float(0.5) * A, "only sums, products, powers, rationals and pi"),
        (sp.sin(A), "only sums, products, powers, rationals and pi"),
        (sp.E, "only sums, products, powers, rationals and pi"),
        (sp.cbrt(A), "only whole powers and square roots"),
        (A**B, "only whole powers and square roots"),
        (sp.Dummy("stranger", real=True) + 1, "only symbols made by name, real or positive"),
        (sp.Symbol("unsigned") + 1, "only symbols made by name, real or positive"),
        (sp.Symbol("count", integer=True) + 1, "only symbols made by name, real or positive"),
    ],
    ids=["float", "function", "e", "cube root", "symbolic power", "dummy", "unsigned", "integer"],
)
def test_what_cannot_be_written_exactly_is_refused(expression: sp.Expr, message: str) -> None:
    """No floats, functions or other constants, no roots but square ones, and no symbol its name does not make again."""
    with pytest.raises(ValueError, match=message):
        written(expression)


@pytest.mark.parametrize(
    ("json_expression", "message"),
    [
        ("0.5", "not a rational number"),
        ("1/2/3", "not a rational number"),
        ("-0", "not in lowest terms"),
        ("2/4", "not in lowest terms"),
        ({"symbol": "mount"}, "is not an expression"),
        ({"real": "mount", "positive": "mount"}, "is not an expression"),
        ({"power": ["2", "1/3"]}, "not a whole number or a half"),
        ({"add": ["1"], "mul": ["2"]}, "is not an expression"),
        ({"sin": ["1"]}, "is not an expression"),
        (1, "is not an expression"),
    ],
    ids=[
        "decimal",
        "two slashes",
        "minus zero",
        "not lowest",
        "no sign",
        "two signs",
        "cube root",
        "two operations",
        "sine",
        "bare",
    ],
)
def test_what_is_not_written_as_written_writes_is_refused(json_expression: Json, message: str) -> None:
    """Numbers are fractions in lowest terms, and every object names one operation the writing uses."""
    with pytest.raises(ValueError, match=message):
        read(json_expression)


def test_numbers_are_fractions_in_lowest_terms() -> None:
    """A whole number is written without a denominator, and reads back exactly."""
    values = [sp.Rational(value) for value in ("3", "-1/2", "6/4")]
    assert all(isinstance(value, sp.Rational) for value in values)
    assert [number(value) for value in values if isinstance(value, sp.Rational)] == ["3", "-1/2", "3/2"]
    assert rational("-22/7") == sp.Rational(-22, 7)


def test_the_examples_file_is_the_examples_written_and_laid_out() -> None:
    """``expressions.json`` is every example written and laid out, and it reads back as the examples."""
    text = laid_out({name: written(expression) for name, expression in EXAMPLES.items()})
    assert text == EXAMPLES_FILE.read_text(encoding="utf-8")
    examples = json.loads(text)
    assert {name: read(written_expression) for name, written_expression in examples.items()} == EXAMPLES
