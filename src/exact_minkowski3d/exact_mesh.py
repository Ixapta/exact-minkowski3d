"""Exact predicates and oriented surface measurements for triangle meshes."""

from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from itertools import count
from math import gcd, isfinite, isqrt, lcm

__all__ = [
    "Mesh", "MeshStatus", "ShellAudit", "MeshAudit", "AreaSignature",
    "audit_watertight_mesh", "exact_signed_volume", "exact_area_signature",
    "compare_surfaces_exact",
]

Scalar = int | Fraction
Point = tuple[Scalar, Scalar, Scalar]
Face = tuple[int, int, int]


@dataclass(frozen=True)
class Mesh:
    vertices: tuple[Point, ...]
    faces: tuple[Face, ...]


class MeshStatus(StrEnum):
    VALID = "valid"
    INDEX_RANGE = "index_range"
    NON_FINITE = "non_finite"
    INVALID_COORDINATE = "invalid_coordinate"
    DEGENERATE_FACE = "degenerate_face"
    OPEN_BOUNDARY = "open_boundary"
    NON_MANIFOLD_EDGE = "non_manifold_edge"
    NON_MANIFOLD_VERTEX = "non_manifold_vertex"
    EDGE_ORIENTATION = "edge_orientation"
    EULER_PARITY = "euler_parity"
    INVERTED_ORIENTATION = "inverted_orientation"


@dataclass(frozen=True)
class ShellAudit:
    faces: tuple[int, ...]
    euler: int
    depth: int
    signed_volume: Fraction


@dataclass(frozen=True)
class MeshAudit:
    status: MeshStatus
    shells: tuple[ShellAudit, ...] = ()

    @property
    def cavity_count(self) -> int:
        return sum(shell.depth % 2 for shell in self.shells)


@dataclass(frozen=True)
class AreaSignature:
    squared_by_plane: tuple[tuple[tuple[int, int, int, int], Fraction], ...]
    lower: Fraction
    upper: Fraction


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _scale(a, factor):
    return tuple(x * factor for x in a)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    x, y, z = a
    u, v, w = b
    return y * w - z * v, z * u - x * w, x * v - y * u


def _normal(a, b, c):
    return _cross(_sub(b, a), _sub(c, a))


def _primitive(vector):
    denominator = lcm(*(v.denominator for v in vector))
    integers = tuple(int(v * denominator) for v in vector)
    divisor = gcd(*integers)
    return tuple(v // divisor for v in integers) if divisor else integers


def _triangles(mesh):
    return tuple(tuple(mesh.vertices[i] for i in face) for face in mesh.faces)


def _exact_mesh(mesh):
    return Mesh(tuple(tuple(Fraction(v) if isinstance(v, float) else v for v in p)
                      for p in mesh.vertices), mesh.faces)


def _volume(triangles):
    return Fraction(sum(_dot(a, _cross(b, c)) for a, b, c in triangles), 6)


def exact_signed_volume(mesh: Mesh) -> Fraction:
    return _volume(_triangles(_exact_mesh(mesh)))


def _connected(start, neighbors):
    visited = {start}
    pending = [start]
    while pending:
        for neighbor in neighbors[pending.pop()]:
            if neighbor not in visited:
                visited.add(neighbor)
                pending.append(neighbor)
    return visited


def _point_location(point, triangles):
    """Return 0 on the surface, 1 inside, and -1 outside."""
    scale = lcm(*(v.denominator for v in point))
    scaled_point = tuple(v.numerator * (scale // v.denominator) for v in point)
    offsets = []
    for a, b, c in triangles:
        offset = _sub(scaled_point, _scale(a, scale))
        edge, other = _sub(b, a), _sub(c, a)
        normal = _cross(edge, other)
        if _dot(offset, normal) == 0:
            u = _dot(_cross(offset, other), normal)
            v = _dot(_cross(edge, offset), normal)
            if min(u, v) >= 0 and u + v <= scale * _dot(normal, normal):
                return 0
        offsets.append((offset, edge, other, normal))

    # Each nontrivial bad-direction plane excludes finitely many values of k.
    for k in count(1):
        direction = (1, k, k * k)
        hits = 0
        for offset, edge, other, normal in offsets:
            orthogonal = _cross(direction, other)
            determinant = _dot(edge, orthogonal)
            if not determinant:
                if not _dot(offset, normal):
                    break
                continue
            mixed = _cross(offset, edge)
            sign = 1 if determinant > 0 else -1
            if sign * _dot(other, mixed) <= 0:
                continue
            u = sign * _dot(offset, orthogonal)
            v = sign * _dot(direction, mixed)
            w = scale * abs(determinant) - u - v
            if min(u, v, w) < 0:
                continue
            if not min(u, v, w):
                break
            hits += 1
        else:
            return 1 if hits % 2 else -1


def audit_watertight_mesh(mesh: Mesh) -> MeshAudit:
    for point in mesh.vertices:
        if len(point) != 3:
            return MeshAudit(MeshStatus.INVALID_COORDINATE)
        for value in point:
            if isinstance(value, float) and not isfinite(value):
                return MeshAudit(MeshStatus.NON_FINITE)
            if type(value) not in (int, Fraction, float):
                return MeshAudit(MeshStatus.INVALID_COORDINATE)
    mesh = _exact_mesh(mesh)
    # Clear denominators once. All topology and orientation predicates are
    # unchanged by uniform positive scaling.
    scale = lcm(*(v.denominator for p in mesh.vertices for v in p))
    if scale != 1:
        mesh = Mesh(tuple(tuple(v.numerator * (scale // v.denominator) for v in p)
                          for p in mesh.vertices), mesh.faces)
    edges = defaultdict(list)
    incident = defaultdict(list)
    if not mesh.faces:
        return MeshAudit(MeshStatus.OPEN_BOUNDARY)
    for index, face in enumerate(mesh.faces):
        if any(type(i) is not int or not 0 <= i < len(mesh.vertices) for i in face):
            return MeshAudit(MeshStatus.INDEX_RANGE)
        if len(face) != 3 or not any(_normal(*(mesh.vertices[i] for i in face))):
            return MeshAudit(MeshStatus.DEGENERATE_FACE)
        a, b, c = face
        for u, v in ((a, b), (b, c), (c, a)):
            edges[min(u, v), max(u, v)].append((index, u < v))
            incident[u].append(index)

    if any(len(uses) > 2 for uses in edges.values()):
        return MeshAudit(MeshStatus.NON_MANIFOLD_EDGE)
    if any(len(uses) < 2 for uses in edges.values()):
        return MeshAudit(MeshStatus.OPEN_BOUNDARY)
    neighbors = [[] for _ in mesh.faces]
    links = defaultdict(lambda: defaultdict(list))
    for (u, v), ((a, forward), (b, backward)) in edges.items():
        if forward == backward:
            return MeshAudit(MeshStatus.EDGE_ORIENTATION)
        neighbors[a].append(b)
        neighbors[b].append(a)
        for vertex in (u, v):
            links[vertex][a].append(b)
            links[vertex][b].append(a)
    for vertex, faces in incident.items():
        if len(_connected(faces[0], links[vertex])) != len(faces):
            return MeshAudit(MeshStatus.NON_MANIFOLD_VERTEX)

    triangles = _triangles(mesh)
    components = []
    seen = set()
    for start in range(len(mesh.faces)):
        if start in seen:
            continue
        connected = _connected(start, neighbors)
        seen.update(connected)
        faces = tuple(sorted(connected))
        vertices = {v for i in faces for v in mesh.faces[i]}
        euler = len(vertices) - len(faces) // 2
        if euler > 2 or euler % 2:
            return MeshAudit(MeshStatus.EULER_PARITY)
        shell = tuple(triangles[i] for i in faces)
        components.append((faces, euler, shell))

    reports = []
    for i, (faces, euler, shell) in enumerate(components):
        locations = [_point_location(shell[0][0], other)
                     for j, (_, _, other) in enumerate(components) if i != j]
        depth = locations.count(1)
        volume = _volume(shell)
        if 0 in locations or volume * (-1) ** depth <= 0:
            return MeshAudit(MeshStatus.INVERTED_ORIENTATION)
        reports.append(ShellAudit(faces, euler, depth, volume / scale ** 3))
    return MeshAudit(MeshStatus.VALID, tuple(reports))


def _plane(a, normal):
    return _primitive((*normal, _dot(normal, a)))


def exact_area_signature(mesh: Mesh) -> AreaSignature:
    sums = defaultdict(lambda: (0, 0, 0))
    for a, b, c in _triangles(_exact_mesh(mesh)):
        normal = _normal(a, b, c)
        if any(normal):
            plane = _plane(a, normal)
            sums[plane] = _add(sums[plane], normal)
    squared = tuple((plane, Fraction(_dot(normal, normal), 4))
                    for plane, normal in sorted(sums.items()))
    lower = upper = Fraction(0)
    scale = 1 << 64
    for _, area in squared:
        n, d = area.as_integer_ratio()
        root_n, root_d = isqrt(n), isqrt(d)
        if root_n ** 2 == n and root_d ** 2 == d:
            lower += Fraction(root_n, root_d)
            upper += Fraction(root_n, root_d)
        else:
            bound = isqrt(n * scale * scale // d)
            lower += Fraction(bound, scale)
            upper += Fraction(bound + 1, scale)
    return AreaSignature(squared, lower, upper)


def compare_surfaces_exact(first: Mesh, second: Mesh) -> bool:
    """Compare signed edge intervals on each oriented plane.

    Equal boundary chains imply equal compactly supported planar coverage
    almost everywhere, and thus equal closed triangle unions.
    """
    changes = defaultdict(int)
    for mesh, weight in ((first, 1), (second, -1)):
        for a, b, c in _triangles(_exact_mesh(mesh)):
            normal = _normal(a, b, c)
            if not any(normal):
                continue
            plane = _plane(a, normal)
            for u, v in ((a, b), (b, c), (c, a)):
                direction = _primitive(_sub(v, u))
                if next(value for value in direction if value) < 0:
                    direction = _scale(direction, -1)
                line = _cross(direction, u)
                changes[plane, direction, line, u] += weight
                changes[plane, direction, line, v] -= weight
    return not any(changes.values())
