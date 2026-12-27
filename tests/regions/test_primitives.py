"""Boxes, spheres and cylinders: dimensions of their own, and equal only to themselves."""

import pytest
import sympy as sp

from symbolic_design.regions.primitives import Box, Cylinder, Sphere


def test_dimensions_are_positive_symbols_of_their_own() -> None:
    """Each dimension is a positive Dummy labelled with the part's name, and no two are the same."""
    box = Box("block")
    dimensions = [box.width, box.depth, box.height]
    assert [str(dimension) for dimension in dimensions] == ["_block.width", "_block.depth", "_block.height"]
    assert all(isinstance(dimension, sp.Dummy) and dimension.is_positive for dimension in dimensions)
    assert len(set(dimensions)) == 3


def test_parts_named_alike_are_still_two_parts() -> None:
    """The name only labels: two cylinders named alike have separate dimensions, and each equals only itself."""
    first, second = Cylinder("pin"), Cylinder("pin")
    assert str(first.radius) == str(second.radius)
    assert first.radius != second.radius
    assert first == first
    assert first != second
    assert len({first, second}) == 2


def test_a_primitive_needs_a_name() -> None:
    """Without a name its dimensions would have no label."""
    with pytest.raises(ValueError, match="needs a name"):
        Sphere("")
