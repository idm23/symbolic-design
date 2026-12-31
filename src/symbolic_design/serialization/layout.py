"""How a JSON file is laid out: each value on one line where it fits, opened out one entry a line where it does not.

A translation of three numbers, or a symbol, fits on a line and is written
there; a region's frame, or the list of regions, does not, and is opened out.
Keys are kept in the order they were given, which is the order a reader
wants them in: what a thing is and its name before what it holds. Each
``to_dict`` gives its keys in an order of its own, always the same, so the
same thing is always laid out the same way.
"""

import json

from symbolic_design.serialization.expressions import Json

#: The widest a line is let run before a value on it is opened out.
WIDTH = 100
#: How far each opened value's entries are indented past it.
INDENT = 2


def laid_out(value: Json) -> str:
    """``value`` as JSON text, ending in a newline."""
    return _laid_out(value, 0, 0) + "\n"


def _laid_out(value: Json, indent: int, column: int) -> str:
    """``value`` laid out from ``column``, its entries, if opened, at ``indent`` past the line's start."""
    flat = json.dumps(value, separators=(", ", ": "))
    if column + len(flat) <= WIDTH or not value or not isinstance(value, list | dict):
        return flat
    inner = indent + INDENT
    if isinstance(value, list):
        entries = [" " * inner + _laid_out(entry, inner, inner) for entry in value]
        return "[\n" + ",\n".join(entries) + "\n" + " " * indent + "]"
    entries = []
    for key in value:
        lead = " " * inner + json.dumps(key) + ": "
        entries.append(lead + _laid_out(value[key], inner, len(lead)))
    return "{\n" + ",\n".join(entries) + "\n" + " " * indent + "}"
