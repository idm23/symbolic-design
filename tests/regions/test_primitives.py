"""Boxes, spheres, cylinders, frustums and half-spaces: dimensions of their own, made again by their ids."""

import json

import pytest
import sympy as sp

from symbolic_design.regions.primitives import Box, Cylinder, Empty, Frustum, HalfSpace, Primitive, Sphere


def test_dimensions_are_positive_symbols_of_their_own() -> None:
    """Each dimension is a positive symbol named by the part's name and id, and no two are the same."""
    box = Box("block")
    dimensions = [box.width, box.depth, box.height]
    assert [str(dimension) for dimension in dimensions] == [
        f"block.{size}#{box.id}" for size in ("width", "depth", "height")
    ]
    assert all(dimension.is_positive for dimension in dimensions)
    assert len(set(dimensions)) == 3


def test_parts_named_alike_are_still_two_parts() -> None:
    """The name only labels: two cylinders named alike have ids, and so dimensions, of their own."""
    first, second = Cylinder("pin"), Cylinder("pin")
    assert first.id != second.id
    assert first.radius != second.radius
    assert first == first
    assert first != second
    assert len({first, second}) == 2


def test_a_primitive_made_again_with_its_id_has_the_same_symbols() -> None:
    """The same name and id make the same coordinates and dimensions, so the same condition of being inside."""
    first = Frustum("taper")
    again = Frustum("taper", first.id)
    assert (again.x, again.bottom_radius, again.length) == (first.x, first.bottom_radius, first.length)
    assert again.closed_inside == first.closed_inside


@pytest.mark.parametrize("made_id", ["", "3f2a9c1", "3F2A9C1E", "3f2a9c1g", "3f2a9c1e5"])
def test_an_id_is_eight_lowercase_hexadecimal_digits(made_id: str) -> None:
    """Too short, upper case, not hexadecimal, or too long: none is an id."""
    with pytest.raises(ValueError, match="an id is 8 lowercase hexadecimal digits"):
        Box("block", made_id)


def test_a_primitive_needs_a_name() -> None:
    """Without a name its dimensions would have no label."""
    with pytest.raises(ValueError, match="needs a name"):
        Sphere("")


def test_a_frustum_has_a_radius_at_each_end_and_a_half_space_no_dimensions() -> None:
    """A frustum's two radii and length are its own; a half-space has only its coordinates."""
    frustum = Frustum("taper")
    dimensions = [frustum.bottom_radius, frustum.top_radius, frustum.length]
    names = [f"taper.{size}#{frustum.id}" for size in ("bottom_radius", "top_radius", "length")]
    assert [str(dimension) for dimension in dimensions] == names
    assert all(dimension.is_positive for dimension in dimensions)
    assert set(vars(HalfSpace("ground"))) == {"name", "id", "x", "y", "z"}


def test_the_empty_region_has_no_dimensions_and_holds_no_point() -> None:
    """Only its coordinates, and both its conditions are never."""
    nothing = Empty("nothing")
    assert set(vars(nothing)) == {"name", "id", "x", "y", "z"}
    assert nothing.closed_inside == sp.false
    assert nothing.open_inside == sp.false


@pytest.mark.parametrize("kind", [Box, Sphere, Cylinder, Frustum, HalfSpace, Empty])
def test_a_primitive_reads_back_with_the_symbols_it_had(kind: type[Primitive]) -> None:
    """Written as its kind, name and id, a primitive is made again with its very coordinates and dimensions."""
    primitive = kind("part")
    written = primitive.to_dict()
    assert written == {"kind": written["kind"], "name": "part", "id": primitive.id}
    again = kind.from_dict(json.loads(json.dumps(written)))
    assert again.closed_inside == primitive.closed_inside
    assert again.open_inside == primitive.open_inside


def test_a_primitive_is_read_only_as_its_own_kind() -> None:
    """A sphere's writing is no box's."""
    with pytest.raises(ValueError, match="is not a region of kind 'box'"):
        Box.from_dict(Sphere("ball").to_dict())
    with pytest.raises(ValueError, match="an id is 8 lowercase hexadecimal digits"):
        Box.from_dict({"kind": "box", "name": "block", "id": "block"})
