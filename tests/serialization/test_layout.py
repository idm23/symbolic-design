"""JSON laid out: values on one line where they fit, opened out where they do not, and read back the same."""

import json

from symbolic_design.serialization.expressions import Json
from symbolic_design.serialization.layout import WIDTH, laid_out


def test_what_fits_on_a_line_stays_on_it() -> None:
    """A short object is one line, its keys in the order they were given."""
    assert (
        laid_out({"b": ["0", "0", "1"], "a": {"real": "pin.x"}}) == '{"b": ["0", "0", "1"], "a": {"real": "pin.x"}}\n'
    )


def test_what_does_not_fit_is_opened_out_and_reads_back_the_same() -> None:
    """No line runs past the width unless a single value on it is longer, and the JSON is unchanged."""
    document: Json = {
        "regions": [{"key": f"piece {index}", "kind": "box", "name": f"piece {index}"} for index in range(20)],
        "long": "x" * (WIDTH + 10),
        "nested": {"deeper": {"deepest": [str(index) for index in range(40)]}},
    }
    text = laid_out(document)
    assert json.loads(text) == document
    assert all(len(line) <= WIDTH or '"long"' in line for line in text.splitlines())
    assert '  "regions": [\n    {"key": "piece 0", "kind": "box", "name": "piece 0"},\n' in text
