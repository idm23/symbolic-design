"""Reading a design: its JSON made into regions, joints and parameters afresh, each with symbols of its own.

See :mod:`~symbolic_design.serialization.design` for what is written, and how it is keyed.
"""

import json

import sympy as sp

from symbolic_design.assembly import Assembly
from symbolic_design.directions import Axis, Direction, Normalized, Spherical, UnitVector
from symbolic_design.exact import Value
from symbolic_design.frames import IDENTITY, Frame
from symbolic_design.joints import Joint
from symbolic_design.regions.combination import Combination, Operation
from symbolic_design.regions.region import Region
from symbolic_design.rotations import NO_ROTATION, ComposedRotation, OntoRotation, Rotation, RowsRotation, TurnRotation
from symbolic_design.serialization.expressions import Json, read
from symbolic_design.serialization.kinds import FORMAT, JOINTS, PRIMITIVES, VERSION, made


class Reader:
    """A design's JSON, read into regions, joints and parameters made afresh."""

    def __init__(self, text: str) -> None:
        """Parse ``text``, with nothing yet made from it.

        Raises
        ------
        ValueError
            When ``text`` is not JSON, or not a JSON object.
        """
        document: Json = json.loads(text)
        self.document = _object(document, "a design")
        self.symbols: dict[str, sp.Symbol] = {}
        self.variables: set[sp.Symbol] = set()
        self.regions: dict[str, Region] = {}

    def design(self) -> tuple[Region | Assembly, dict[sp.Symbol, Value]]:
        """The design's root and relations: parameters made first, then primitives, joints and combinations.

        Raises
        ------
        ValueError
            When the document is not a design as :func:`~symbolic_design.serialization.design.dump_design` writes one.
        """
        if (self.document.get("format"), self.document.get("version")) != (FORMAT, VERSION):
            raise ValueError(f"not a design of version {VERSION}: it says it is {self.document.get('format')!r}")
        for parameter in _list(self.document, "parameters"):
            entry = _object(parameter, "a parameter")
            key, positive = _string(entry, "key"), entry.get("positive")
            if not isinstance(positive, bool):
                raise ValueError(f"the parameter {key} does not say whether it is positive")
            self.symbols[key] = sp.Dummy(key, positive=True) if positive else sp.Dummy(key, real=True)
        entries = [_object(entry, "a region") for entry in _list(self.document, "regions")]
        for entry in entries:
            if entry.get("kind") != "combination":
                self._primitive(entry)
        root = self.document.get("assembly")
        edges = (
            [] if root is None else [_object(edge, "an edge") for edge in _list(_object(root, "an assembly"), "edges")]
        )
        joints = {_string(edge_joint, "key"): self._joint(edge_joint) for edge_joint in _joints(edges)}
        for entry in entries:
            if entry.get("kind") == "combination":
                self._combination(entry)
        relations: dict[sp.Symbol, Value] = {
            self._related(key): read(value, self.symbols)
            for key, value in _object(self.document.get("relations"), "relations").items()
        }
        if root is None:
            return self._known(_string(self.document, "region")), relations
        assembly = Assembly(_string(_object(root, "an assembly"), "name"))
        for edge in edges:
            on = edge.get("on")
            joint = edge.get("joint")
            assembly.place(
                self._known(_string(edge, "child")),
                self._frame(edge.get("frame")),
                None if on is None else self._known(_text(on, "the region an edge is on")),
                joint=None if joint is None else joints[_string(_object(joint, "a joint"), "key")],
            )
        return assembly, relations

    def _primitive(self, entry: dict[str, Json]) -> None:
        """Make the primitive ``entry`` writes, and key its dimensions.

        Raises
        ------
        ValueError
            When the kind is not a primitive's, or the key is taken.
        """
        key, kind = _string(entry, "key"), _string(entry, "kind")
        if kind not in PRIMITIVES:
            raise ValueError(f"{key} is of no kind a region can be: {kind!r}")
        primitive = PRIMITIVES[kind](_string(entry, "name"))
        self._keep(key, primitive)
        self.symbols |= {f"{key}.{name}": symbol for name, symbol in made(primitive).items()}

    def _joint(self, entry: dict[str, Json]) -> Joint:
        """Make the joint ``entry`` writes, and key its variable.

        Raises
        ------
        ValueError
            When the kind is not a joint's.
        """
        key, kind = _string(entry, "key"), _string(entry, "kind")
        if kind not in JOINTS:
            raise ValueError(f"{key} is of no kind a joint can be: {kind!r}")
        joint = JOINTS[kind](_string(entry, "name"), self._direction(entry.get("axis")))
        variables = made(joint)
        self.symbols |= {f"{key}.{name}": symbol for name, symbol in variables.items()}
        self.variables |= set(variables.values())
        return joint

    def _combination(self, entry: dict[str, Json]) -> None:
        """Make the combination ``entry`` writes, of regions written before it.

        Raises
        ------
        ValueError
            When the operation is not one, or a region it combines is not written before it.
        """
        operation = _string(entry, "operation")
        if operation.upper() not in Operation.__members__ or operation != operation.lower():
            raise ValueError(f"{operation!r} is not an operation")
        first, second = (self._known(_string(entry, side)) for side in ("first", "second"))
        made = Combination(
            _string(entry, "name"), Operation[operation.upper()], first, second, self._frame(entry.get("frame"))
        )
        self._keep(_string(entry, "key"), made)

    def _keep(self, key: str, region: Region) -> None:
        """Keep ``region`` by ``key``.

        Raises
        ------
        ValueError
            When another region already has the key.
        """
        if key in self.regions:
            raise ValueError(f"two regions are keyed {key}")
        self.regions[key] = region

    def _known(self, key: str) -> Region:
        """The region keyed ``key``.

        Raises
        ------
        ValueError
            When no region written before has the key.
        """
        if key not in self.regions:
            raise ValueError(f"no region is keyed {key}, or it is used before it is written")
        return self.regions[key]

    def _related(self, key: str) -> sp.Symbol:
        """The symbol keyed ``key``, which a relation gives a value.

        Raises
        ------
        ValueError
            When no symbol has the key, or it is a joint's variable, which a pose gives values to.
        """
        if key not in self.symbols:
            raise ValueError(f"no symbol of the design is {key!r}")
        if self.symbols[key] in self.variables:
            raise ValueError(f"{key} is a joint's variable, which a pose moves, so no relation can fix it")
        return self.symbols[key]

    def _frame(self, written_frame: Json) -> Frame:
        """The frame ``written_frame`` writes, or the identity when there is none."""
        if written_frame is None:
            return IDENTITY
        entry = _object(written_frame, "a frame")
        translation = entry.get("translation")
        rotation = entry.get("rotation")
        return Frame(
            (0, 0, 0) if translation is None else self._three(translation, "a translation"),
            NO_ROTATION if rotation is None else self._rotation(rotation),
        )

    def _rotation(self, written_rotation: Json) -> Rotation:
        """The rotation ``written_rotation`` writes, in its form.

        Raises
        ------
        ValueError
            When it is not a rotation as :func:`~symbolic_design.serialization.design.dump_design` writes one.
        """
        match written_rotation:
            case {"rows": [*rows]} if len(written_rotation) == 1:
                return RowsRotation([self._three(row, "a row") for row in rows])
            case {"turn": {"axis": axis, "angle": angle}} if len(written_rotation) == 1:
                return TurnRotation(self._direction(axis), read(angle, self.symbols))
            case {"onto": direction} if len(written_rotation) == 1:
                return OntoRotation(self._direction(direction))
            case {"composed": {"first": first, "then": then}} if len(written_rotation) == 1:
                return ComposedRotation(self._rotation(first), self._rotation(then))
            case _:
                raise ValueError(f"{written_rotation!r} is not a rotation")

    def _direction(self, written_direction: Json) -> Direction:
        """The direction ``written_direction`` writes, in its form.

        Raises
        ------
        ValueError
            When it is not a direction as :func:`~symbolic_design.serialization.design.dump_design` writes one.
        """
        match written_direction:
            case {"axis": str(axis)} if len(written_direction) == 1 and axis == axis.lower():
                if axis.upper() not in Axis.__members__:
                    raise ValueError(f"{axis!r} is not an axis")
                return Axis[axis.upper()]
            case {"unit_vector": components} if len(written_direction) == 1:
                return UnitVector(*self._three(components, "a unit vector"))
            case {"normalized": components} if len(written_direction) == 1:
                return Normalized(*self._three(components, "a vector"))
            case {"spherical": {"azimuth": azimuth, "polar": polar}} if len(written_direction) == 1:
                return Spherical(read(azimuth, self.symbols), read(polar, self.symbols))
            case _:
                raise ValueError(f"{written_direction!r} is not a direction")

    def _three(self, written_entries: Json, what: str) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
        """The three expressions ``written_entries`` writes.

        Raises
        ------
        ValueError
            When there are not three.
        """
        if not (isinstance(written_entries, list) and len(written_entries) == 3):
            raise ValueError(f"{what} has three entries, not {written_entries!r}")
        first, second, third = (read(entry, self.symbols) for entry in written_entries)
        return first, second, third


def _joints(edges: list[dict[str, Json]]) -> list[dict[str, Json]]:
    """The joints written in ``edges``, in order."""
    return [_object(edge["joint"], "a joint") for edge in edges if edge.get("joint") is not None]


def _object(value: Json, what: str) -> dict[str, Json]:
    """``value``, which is to be a JSON object.

    Raises
    ------
    ValueError
        When it is not one.
    """
    if not isinstance(value, dict):
        raise ValueError(f"{what} is written as an object, not {value!r}")
    return value


def _list(entry: dict[str, Json], name: str) -> list[Json]:
    """``entry[name]``, which is to be a list.

    Raises
    ------
    ValueError
        When it is not one.
    """
    value = entry.get(name)
    if not isinstance(value, list):
        raise ValueError(f"{name} is written as a list, not {value!r}")
    return value


def _string(entry: dict[str, Json], name: str) -> str:
    """``entry[name]``, which is to be a string.

    Raises
    ------
    ValueError
        When it is not one.
    """
    return _text(entry.get(name), name)


def _text(value: Json, what: str) -> str:
    """``value``, which is to be a string.

    Raises
    ------
    ValueError
        When it is not one.
    """
    if not isinstance(value, str):
        raise ValueError(f"{what} is written as a string, not {value!r}")
    return value
