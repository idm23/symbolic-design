"""Writing a design: every region, joint and symbol in it keyed, and each written as JSON in the form it was stated.

See :mod:`~symbolic_design.serialization.design` for what is written, and how it is keyed.
"""

from collections.abc import Mapping

import sympy as sp

from symbolic_design.assembly import Assembly, Edge
from symbolic_design.directions import Axis, Direction, Normalized, Spherical, UnitVector
from symbolic_design.exact import Value, as_expression
from symbolic_design.frames import IDENTITY, Frame
from symbolic_design.joints import Joint, Prismatic, Revolute
from symbolic_design.regions.combination import Combination
from symbolic_design.regions.primitives import Primitive
from symbolic_design.regions.region import Region
from symbolic_design.rotations import NO_ROTATION, ComposedRotation, OntoRotation, Rotation, RowsRotation, TurnRotation
from symbolic_design.serialization.expressions import Json, written
from symbolic_design.serialization.kinds import FORMAT, JOINTS, PRIMITIVES, VERSION, made


class Writer:
    """A design keyed for writing: every region, joint and symbol in it given a key."""

    def __init__(self, root: Region | Assembly, relations: Mapping[sp.Symbol, Value]) -> None:
        """Key every region of ``root``, each after those it combines, then its joints, then its parameters.

        Raises
        ------
        TypeError
            When a region or joint in ``root`` is of a kind the package does not provide.
        ValueError
            When a symbol the design uses that no region or joint made is a coordinate, or is not known to be real.
        """
        self.root = root
        self.regions: dict[Region, str] = {}
        self.joints: dict[Joint, str] = {}
        self.keys: dict[sp.Symbol, str] = {}
        self.variables: list[sp.Symbol] = []
        self.parameters: set[str] = set()
        self._owners: set[str] = set()
        if isinstance(root, Assembly):
            for edge in root.edges:
                self._region(edge.child)
                if edge.joint is not None:
                    self._joint(edge.joint)
        else:
            self._region(root)
        self.relations = {symbol: as_expression(value) for symbol, value in relations.items()}
        self._parameters()

    def document(self) -> dict[str, Json]:
        """The design as JSON."""
        relations: dict[str, Json] = {
            self._related(symbol): written(value, self.keys) for symbol, value in self.relations.items()
        }
        document: dict[str, Json] = {
            "format": FORMAT,
            "version": VERSION,
            "parameters": [
                {"key": key, "positive": bool(symbol.is_positive)}
                for symbol, key in self.keys.items()
                if key in self.parameters
            ],
            "regions": [self._written_region(region, key) for region, key in self.regions.items()],
            "relations": relations,
        }
        root = self.root
        if isinstance(root, Assembly):
            document["assembly"] = {"name": root.name, "edges": [self._edge(edge) for edge in root.edges]}
        else:
            document["region"] = self.regions[root]
        return document

    def _region(self, region: Region) -> None:
        """Key ``region``, and before it the regions it combines, and their dimensions.

        Raises
        ------
        TypeError
            When ``region``, or one it combines, is of a kind the package does not provide.
        """
        if region in self.regions:
            return
        if isinstance(region, Combination):
            self._region(region.first)
            self._region(region.second)
        elif not isinstance(region, Primitive):
            raise TypeError(f"{region.name} is a {type(region).__name__}, which cannot be written")
        key = _unique(region.name, self._owners)
        self.regions[region] = key
        if isinstance(region, Primitive):
            self._own(key, made(region))

    def _joint(self, joint: Joint) -> None:
        """Key ``joint`` and its variable.

        Raises
        ------
        TypeError
            When ``joint`` is of a kind the package does not provide.
        """
        if not isinstance(joint, Revolute | Prismatic):
            raise TypeError(f"{joint.name} is a {type(joint).__name__}, which cannot be written")
        key = _unique(joint.name, self._owners)
        self.joints[joint] = key
        variables = made(joint)
        self._own(key, variables)
        self.variables += variables.values()

    def _own(self, key: str, symbols: Mapping[str, sp.Symbol]) -> None:
        """Key each of ``symbols``, made by the region or joint keyed ``key``, by that key and its field's name."""
        for name, symbol in symbols.items():
            self.keys[symbol] = f"{key}.{name}"

    def _parameters(self) -> None:
        """Key every symbol the design uses that no region or joint made, by its name.

        Raises
        ------
        ValueError
            When such a symbol is a region's or the assembly's coordinate, or is not known to be real.
        """
        stated = [entry for frame in self._frames() for entry in _frame_entries(frame)]
        stated += [entry for joint in self.joints for entry in _direction_entries(_axis(joint))]
        stated += [*self.relations, *self.relations.values()]
        used = {symbol for entry in stated for symbol in entry.free_symbols if isinstance(symbol, sp.Symbol)}
        coordinates = {c for region in self.regions for c in (region.x, region.y, region.z)}
        if isinstance(self.root, Assembly):
            coordinates |= {self.root.x, self.root.y, self.root.z}
        taken = set(self.keys.values())
        for symbol in sorted(used - set(self.keys), key=lambda symbol: (symbol.name, sp.default_sort_key(symbol))):
            if symbol in coordinates:
                raise ValueError(
                    f"{symbol} is a coordinate, which ranges over points, so no frame or relation can use it"
                )
            if not symbol.is_real:
                raise ValueError(f"the parameter {symbol} is not known to be real: make it real, or positive")
            key = _unique(symbol.name, taken)
            self.parameters.add(key)
            self.keys[symbol] = key

    def _frames(self) -> list[Frame]:
        """Every frame in the design: each combination's, and each edge's."""
        frames = [region.frame for region in self.regions if isinstance(region, Combination)]
        if isinstance(self.root, Assembly):
            frames += [edge.frame for edge in self.root.edges]
        return frames

    def _related(self, symbol: sp.Symbol) -> str:
        """The key of ``symbol``, which a relation gives a value.

        Raises
        ------
        ValueError
            When ``symbol`` is a joint's variable, which a pose gives values to.
        """
        if symbol in self.variables:
            raise ValueError(f"{symbol} is a joint's variable, which a pose moves, so no relation can fix it")
        return self.keys[symbol]

    def _written_region(self, region: Region, key: str) -> dict[str, Json]:
        """``region`` as JSON, the regions it combines by their keys."""
        if isinstance(region, Combination):
            return {
                "key": key,
                "kind": "combination",
                "name": region.name,
                "operation": region.operation.name.lower(),
                "first": self.regions[region.first],
                "second": self.regions[region.second],
                **self._placing(region.frame),
            }
        kind = next(kind for kind, made_as in PRIMITIVES.items() if type(region) is made_as)
        return {"key": key, "kind": kind, "name": region.name}

    def _edge(self, edge: Edge) -> dict[str, Json]:
        """``edge`` as JSON: the child, the region it is on, its frame and its joint."""
        written_edge: dict[str, Json] = {"child": self.regions[edge.child], **self._placing(edge.frame)}
        if not isinstance(edge.parent, Assembly):
            written_edge["on"] = self.regions[edge.parent]
        if edge.joint is not None:
            written_edge["joint"] = {
                "key": self.joints[edge.joint],
                "kind": next(kind for kind, made_as in JOINTS.items() if type(edge.joint) is made_as),
                "name": edge.joint.name,
                "axis": self._direction(_axis(edge.joint)),
            }
        return written_edge

    def _placing(self, frame: Frame) -> dict[str, Json]:
        """``{"frame": ...}`` for ``frame``, or nothing for the identity."""
        return {} if frame == IDENTITY else {"frame": self._frame(frame)}

    def _frame(self, frame: Frame) -> dict[str, Json]:
        """``frame`` as JSON: its translation, unless it is zero, and its rotation, unless it is none."""
        written_frame: dict[str, Json] = {}
        translation = [as_expression(entry) for entry in frame.translation]
        if any(entry != 0 for entry in translation):
            written_frame["translation"] = [written(entry, self.keys) for entry in translation]
        if frame.rotation != NO_ROTATION:
            written_frame["rotation"] = self._rotation(frame.rotation)
        return written_frame

    def _rotation(self, rotation: Rotation) -> Json:
        """``rotation`` as JSON, in the form it was stated in.

        Raises
        ------
        TypeError
            When the rotation is of a form the package does not provide.
        """
        match rotation:
            case RowsRotation():
                return {"rows": [[written(entry, self.keys) for entry in row] for row in rotation.matrix.tolist()]}
            case TurnRotation():
                angle = written(as_expression(rotation.angle), self.keys)
                return {"turn": {"axis": self._direction(rotation.axis), "angle": angle}}
            case OntoRotation():
                return {"onto": self._direction(rotation.direction)}
            case ComposedRotation():
                return {"composed": {"first": self._rotation(rotation.first), "then": self._rotation(rotation.then)}}
            case _:
                raise TypeError(f"a rotation that is a {type(rotation).__name__} cannot be written")

    def _direction(self, direction: Direction) -> Json:
        """``direction`` as JSON, in the form it was stated in.

        Raises
        ------
        TypeError
            When the direction is of a form the package does not provide.
        """
        match direction:
            case Axis():
                return {"axis": direction.name.lower()}
            case UnitVector() | Normalized():
                form = "unit_vector" if isinstance(direction, UnitVector) else "normalized"
                components = (direction.x, direction.y, direction.z)
                return {form: [written(as_expression(component), self.keys) for component in components]}
            case Spherical():
                azimuth, polar = as_expression(direction.azimuth), as_expression(direction.polar)
                return {"spherical": {"azimuth": written(azimuth, self.keys), "polar": written(polar, self.keys)}}
            case _:
                raise TypeError(f"a direction that is a {type(direction).__name__} cannot be written")


def _unique(name: str, taken: set[str]) -> str:
    """A key for something named ``name``, not in ``taken``, and now taken: the name, or with a count if taken."""
    key, count = name, 1
    while key in taken:
        count += 1
        key = f"{name}#{count}"
    taken.add(key)
    return key


def _axis(joint: Joint) -> Direction:
    """The axis of a joint the package provides."""
    assert isinstance(joint, Revolute | Prismatic)
    return joint.axis


def _frame_entries(frame: Frame) -> list[sp.Expr]:
    """The expressions ``frame`` is stated by: its translation's, and its rotation's as stated."""
    return [*(as_expression(entry) for entry in frame.translation), *_rotation_entries(frame.rotation)]


def _rotation_entries(rotation: Rotation) -> list[sp.Expr]:
    """The expressions ``rotation`` is stated by, in whichever form; none for a form that cannot be written."""
    match rotation:
        case RowsRotation():
            return [entry for entry in rotation.matrix if isinstance(entry, sp.Expr)]
        case TurnRotation():
            return [as_expression(rotation.angle), *_direction_entries(rotation.axis)]
        case OntoRotation():
            return _direction_entries(rotation.direction)
        case ComposedRotation():
            return [*_rotation_entries(rotation.first), *_rotation_entries(rotation.then)]
        case _:
            return []


def _direction_entries(direction: Direction) -> list[sp.Expr]:
    """The expressions ``direction`` is stated by, in whichever form; none for a form that cannot be written."""
    match direction:
        case UnitVector() | Normalized():
            return [as_expression(component) for component in (direction.x, direction.y, direction.z)]
        case Spherical():
            return [as_expression(direction.azimuth), as_expression(direction.polar)]
        case _:
            return []
