"""Procedural fixtures with exact coordinates and explicit provenance."""

import json
from collections import deque
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import StrEnum
from fractions import Fraction
from hashlib import sha256
from itertools import product
from random import Random

from .exact_mesh import Mesh, MeshStatus, Point

__all__ = [
    "Box", "FixturePair", "FixtureCatalog", "InvalidMeshFixture", "CavityRegime",
    "Provenance", "build_fixture_catalog", "build_invalid_mesh_fixtures",
    "procedural_gripper_pair",
]


@dataclass(frozen=True)
class Box:
    lower: Point
    upper: Point

    def __post_init__(self):
        if len(self.lower) != 3:
            raise ValueError("Expected three lower coordinates")
        if len(self.upper) != 3:
            raise ValueError("Expected three upper coordinates")
        for field in ("lower", "upper"):
            point = getattr(self, field)
            object.__setattr__(self, field, tuple(
                Fraction(x) if isinstance(x, float) else x for x in point
            ))
        if any(a >= b for a, b in zip(self.lower, self.upper)):
            raise ValueError("Box sides must have positive length")

    def mesh(self) -> Mesh:
        return _grid_surface(*_box_grid((self,)))


class Provenance(StrEnum):
    PROCEDURAL_RECONSTRUCTION = "procedural_reconstruction"
    SYNTHETIC_STAND_IN = "synthetic_stand_in"
    ANALYTIC = "analytic"


class CavityRegime(StrEnum):
    SMALLER = "smaller"
    EXACT_FIT = "exact_fit"
    LARGER = "larger"


@dataclass(frozen=True)
class FixturePair:
    family: str
    a: Mesh
    b: Mesh
    convexity: tuple[bool, bool]
    provenance: Provenance
    parts_a: tuple[Box | Mesh, ...] | None = None
    parts_b: tuple[Box | Mesh, ...] | None = None
    coplanar: bool = False
    collinear: bool = False
    expected_cavity_count: int | None = None
    cavity_regime: CavityRegime | None = None
    requested_triangles: int | None = None
    seed: int | None = None
    contact_query: Point | None = None

    @property
    def triangle_counts(self):
        return len(self.a.faces), len(self.b.faces)


class FixtureCatalog(tuple):
    """Immutable ordered sequence with a canonical byte representation."""

    def canonical_bytes(self) -> bytes:
        def exact(value):
            if is_dataclass(value):
                return {field.name: getattr(value, field.name) for field in fields(value)}
            return [value.numerator, value.denominator]

        return json.dumps(self, default=exact,
                          sort_keys=True, separators=(",", ":")).encode("ascii")

    def sha256(self) -> str:
        return sha256(self.canonical_bytes()).hexdigest()


@dataclass(frozen=True)
class InvalidMeshFixture:
    mesh: Mesh
    expected_status: MeshStatus


def _box_grid(boxes):
    axes = tuple(sorted({p[d] for box in boxes for p in (box.lower, box.upper)})
                 for d in range(3))
    indices = tuple({v: i for i, v in enumerate(axis)} for axis in axes)
    cells = set()
    for box in boxes:
        cells.update(product(*(range(index[low], index[high])
                               for index, low, high in zip(indices, box.lower, box.upper))))
    return axes, cells


def _neighbor(cell, axis, step):
    point = list(cell)
    point[axis] += step
    return tuple(point)


def _grid_surface(axes, cells):
    vertices = {}
    faces = []
    for cell in sorted(cells):
        for axis in range(3):
            u, v = (axis + 1) % 3, (axis + 2) % 3
            for step in (-1, 1):
                if _neighbor(cell, axis, step) in cells:
                    continue
                corner = list(cell)
                corner[axis] += int(step > 0)
                corners = []
                for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    corner[u], corner[v] = cell[u] + du, cell[v] + dv
                    point = tuple(values[i] for values, i in zip(axes, corner))
                    corners.append(vertices.setdefault(point, len(vertices)))
                a, b, c, d = corners if step > 0 else corners[::-1]
                faces.extend(((a, b, c), (a, c, d)))
    return Mesh(tuple(vertices), tuple(faces))


def _from_boxes(boxes):
    return _grid_surface(*_box_grid(boxes))


def _subdivide(mesh, target, rng):
    # FIFO subdivision visits faces in depth order. Even a single starting
    # face needs at most target.bit_length() levels because each split adds
    # three children. Reserve two denominator bits per level.
    scale = 4 ** target.bit_length()
    vertices = [tuple(x * scale for x in point) for point in mesh.vertices]
    pending = deque(mesh.faces)
    while len(pending) < target:
        face = pending.popleft()
        offset = rng.randrange(3)
        a, b, c = face[offset:] + face[:offset]
        point = tuple((2 * x + y + z) // 4
                      for x, y, z in zip(vertices[a], vertices[b], vertices[c]))
        i = len(vertices)
        vertices.append(point)
        pending.extend(((a, b, i), (b, c, i), (c, a, i)))
    return Mesh(tuple(tuple(Fraction(x, scale) for x in point) for point in vertices),
                tuple(pending))


def procedural_gripper_pair(triangle_count: int, seed: int = 0) -> FixturePair:
    if type(triangle_count) is not int:
        raise ValueError("Triangle count must be an integer")
    if not 200 <= triangle_count <= 10_000:
        raise ValueError("Triangle count must be between 200 and 10,000")
    if type(seed) is not int:
        raise ValueError("Seed must be an integer")
    rng = Random(seed)
    reach = rng.randrange(5, 10)
    wrist_base = Box((0, 0, 0), (8, 2, 2))
    jaws = (Box((0, 2, 0), (2, reach, 2)), Box((6, 2, 0), (8, reach, 2)))
    link = (Box((0, 0, 0), (reach, 2, 2)), Box((0, 2, 0), (2, 4, 2)),
            Box((reach - 2, 2, 0), (reach, 3, 2)))
    gripper = (wrist_base, *jaws)
    return FixturePair(
        "gripper", _subdivide(_from_boxes(gripper), triangle_count, rng),
        _subdivide(_from_boxes(link), triangle_count, rng), (False, False),
        Provenance.SYNTHETIC_STAND_IN, gripper, link,
        requested_triangles=triangle_count, seed=seed,
    )


def _pattern(rows):
    return tuple(Box((x, y, 0), (x + 1, y + 1, 1))
                 for y, row in enumerate(rows) for x, cell in enumerate(row)
                 if cell == "#")


def _pair(family, a, b, convexity, provenance):
    return FixturePair(family, _from_boxes(a), _from_boxes(b), convexity, provenance, a, b)


def build_fixture_catalog() -> FixtureCatalog:
    cube = (Box((0, 0, 0), (1, 1, 1)),)
    canonical = (
        ("peg_in_hole", ("###", "#.#", "###"), ("#",), True),
        ("clutch", (".#.#.", "#####", "#####", ".#.#."), ("###", "#.#"), False),
        ("grate", ("#####", "#.#.#", "#####"), ("###",), True),
        ("star", ("..#..", ".###.", "#####", ".###.", "..#.."), ("#",), True),
        ("fork", ("#####", "#.#.#", "#.#.#"), ("##",), True),
        ("l_bracket", ("###", "#..", "#.."), ("##",), True),
    )
    pairs = [_pair(family, _pattern(rows_a), _pattern(rows_b),
                   (False, convex_b), Provenance.PROCEDURAL_RECONSTRUCTION)
             for family, rows_a, rows_b, convex_b in canonical]

    coordinates = (-5, -3, 3, 5)
    shell = tuple(Box(tuple(coordinates[i] for i in cell),
                      tuple(coordinates[i + 1] for i in cell))
                  for cell in product(range(3), repeat=3) if cell != (1, 1, 1))
    for side, regime, cavities in ((2, CavityRegime.SMALLER, 1),
                                   (6, CavityRegime.EXACT_FIT, 0),
                                   (7, CavityRegime.LARGER, 0)):
        half = Fraction(side, 2)
        pair = _pair("hollow_cube", shell, (Box((-half,) * 3, (half,) * 3),),
                     (False, True), Provenance.ANALYTIC)
        pairs.append(replace(pair, cavity_regime=regime, expected_cavity_count=cavities,
                             contact_query=(0, 0, 0) if regime == CavityRegime.EXACT_FIT else None))

    # Degenerate contact configurations of closed solids, with face and edge overlap.
    face_pair = _pair("face_contact", cube, cube, (True, True), Provenance.ANALYTIC)
    edge_box = (Box((0, 0, 0), (1, 1, 2)),)
    edge_pair = _pair("edge_contact", cube, edge_box, (True, True), Provenance.ANALYTIC)
    pairs.extend((replace(face_pair, coplanar=True, contact_query=(2, 1, 1)),
                  replace(edge_pair, collinear=True, contact_query=(2, 2, 1)),
                  procedural_gripper_pair(200, seed=13),
                  procedural_gripper_pair(10_000, seed=23)))
    return FixtureCatalog(pairs)


def build_invalid_mesh_fixtures() -> tuple[InvalidMeshFixture, ...]:
    mesh = Box((0, 0, 0), (1, 1, 1)).mesh()
    return (
        InvalidMeshFixture(replace(mesh, faces=mesh.faces[1:]), MeshStatus.OPEN_BOUNDARY),
        InvalidMeshFixture(replace(mesh, faces=mesh.faces + mesh.faces[:1]),
                           MeshStatus.NON_MANIFOLD_EDGE),
        InvalidMeshFixture(replace(mesh, faces=tuple((a, c, b) for a, b, c in mesh.faces)),
                           MeshStatus.INVERTED_ORIENTATION),
        InvalidMeshFixture(replace(mesh, vertices=((float("inf"), 0, 0), *mesh.vertices[1:])),
                           MeshStatus.NON_FINITE),
    )
