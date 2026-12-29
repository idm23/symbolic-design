"""Boxes, spheres, cylinders, frustums and half-spaces: dimensions of their own, and equal only to themselves."""

import pytest
import sympy as sp

from symbolic_design.regions.primitives import Box, Cylinder, Empty, Frustum, HalfSpace, Sphere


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


def test_a_frustum_has_a_radius_at_each_end_and_a_half_space_no_dimensions() -> None:
    """A frustum's two radii and length are its own; a half-space has only its coordinates."""
    frustum = Frustum("taper")
    dimensions = [frustum.bottom_radius, frustum.top_radius, frustum.length]
    names = ["_taper.bottom_radius", "_taper.top_radius", "_taper.length"]
    assert [str(dimension) for dimension in dimensions] == names
    assert all(dimension.is_positive for dimension in dimensions)
    assert set(vars(HalfSpace("ground"))) == {"name", "x", "y", "z"}


def test_the_empty_region_has_no_dimensions_and_holds_no_point() -> None:
    """Only its coordinates, and both its conditions are never."""
    nothing = Empty("nothing")
    assert set(vars(nothing)) == {"name", "x", "y", "z"}
    assert nothing.closed_inside == sp.false
    assert nothing.open_inside == sp.false
