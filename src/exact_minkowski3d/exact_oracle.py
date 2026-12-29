"""Independent exact configuration-space oracles for small polyhedra."""

from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from itertools import combinations, product

from .exact_mesh import (
    AreaSignature, Mesh, Point, _add, _cross, _dot, _exact_mesh, _normal,
    _plane, _point_location, _primitive, _scale, _sub, _triangles,
    exact_area_signature, exact_signed_volume,
)
from .fixture_catalog import Box, _box_grid, _grid_surface, _neighbor

__all__ = [
    "Membership", "ReferenceSolid", "classify_membership_by_mesh",
    "classify_membership_by_parts", "convex_pair_reference", "box_union_reference",
]


class Membership(StrEnum):
    INTERIOR = "interior"
    CONTACT = "contact"
    OUTSIDE = "outside"
    UNDETERMINED_CONTACT = "undetermined_contact"


@dataclass(frozen=True)
class ReferenceSolid:
    boundary: Mesh
    volume: Fraction
    area_signature: AreaSignature
    cavity_count: int

    @property
    def area(self) -> Fraction | AreaSignature:
        signature = self.area_signature
        return signature.lower if signature.lower == signature.upper else signature


def _transformed(mesh, q):
    return Mesh(tuple(_sub(q, p) for p in mesh.vertices),
                tuple((a, c, b) for a, b, c in mesh.faces))


def _interval_overlap(a, b, axis):
    a = tuple(_dot(p, axis) for p in a)
    b = tuple(_dot(p, axis) for p in b)
    return min(max(a) - min(b), max(b) - min(a))


def _triangle_edges(triangle):
    a, b, c = triangle
    return _sub(b, a), _sub(c, b), _sub(a, c)


def _triangles_intersect(a, b):
    edges_a, edges_b = _triangle_edges(a), _triangle_edges(b)
    na, nb = _normal(*a), _normal(*b)
    axes = [na, nb, *(_cross(u, v) for u in edges_a for v in edges_b)]
    if not any(_cross(na, nb)):
        axes.extend(_cross(na, edge) for edge in (*edges_a, *edges_b))
    return all(_interval_overlap(a, b, axis) >= 0 for axis in axes if any(axis))


def _bounds(points):
    return tuple((min(axis), max(axis)) for axis in zip(*points))


def _bounds_gap(a, b):
    return min(min(ah - bl, bh - al) for (al, ah), (bl, bh) in zip(a, b))


def _face_centroid(face):
    a, b, c = face
    return tuple(Fraction(x, 3) for x in _add(_add(a, b), c))


def classify_membership_by_mesh(a: Mesh, b: Mesh, q: Point) -> Membership:
    a = _exact_mesh(a)
    b = _transformed(_exact_mesh(b), tuple(Fraction(x) if isinstance(x, float) else x for x in q))
    gap = _bounds_gap(_bounds(a.vertices), _bounds(b.vertices))
    if gap < 0:
        return Membership.OUTSIDE

    triangles_a, triangles_b = _triangles(a), _triangles(b)
    if gap > 0:
        for mesh, own, other in ((a, triangles_a, triangles_b), (b, triangles_b, triangles_a)):
            samples = dict.fromkeys((*mesh.vertices, *map(_face_centroid, own)))
            if any(_point_location(point, other) == 1 for point in samples):
                # A strict hit gives nearby interior points of both solids.
                return Membership.INTERIOR

    bounded_a = [(triangle, _bounds(triangle)) for triangle in triangles_a]
    bounded_b = [(triangle, _bounds(triangle)) for triangle in triangles_b]
    for first, bounds_a in bounded_a:
        for second, bounds_b in bounded_b:
            if _bounds_gap(bounds_a, bounds_b) >= 0 and _triangles_intersect(first, second):
                return Membership.CONTACT if gap == 0 else Membership.UNDETERMINED_CONTACT
    # Any overlap with disjoint boundaries would give a strict sample hit.
    return Membership.OUTSIDE


def _convex_geometry(mesh):
    triangles = _triangles(mesh)
    normals = {_primitive(_normal(*tri)) for tri in triangles}
    directions = {_primitive(edge) for tri in triangles for edge in _triangle_edges(tri)}
    return normals, directions


def _convex_intersection(a, b):
    normals_a, edges_a = _convex_geometry(a)
    normals_b, edges_b = _convex_geometry(b)
    axes = normals_a | normals_b | {_primitive(_cross(u, v)) for u in edges_a for v in edges_b}
    gap = min(_interval_overlap(a.vertices, b.vertices, axis) for axis in axes if any(axis))
    if gap < 0:
        return Membership.OUTSIDE
    return Membership.CONTACT if gap == 0 else Membership.INTERIOR


def classify_membership_by_parts(
    a: Box | Mesh | tuple[Box | Mesh, ...],
    b: Box | Mesh | tuple[Box | Mesh, ...],
    q: Point,
) -> Membership:
    parts_a = (a,) if isinstance(a, (Box, Mesh)) else a
    parts_b = (b,) if isinstance(b, (Box, Mesh)) else b
    q = tuple(Fraction(x) for x in q)
    result = Membership.OUTSIDE
    for first, second in product(parts_a, parts_b):
        if isinstance(first, Box) and isinstance(second, Box):
            summed = _sum_box(first, second)
            gap = min(min(x - lo, hi - x) for x, lo, hi in zip(q, summed.lower, summed.upper))
            state = (Membership.OUTSIDE if gap < 0 else
                     Membership.CONTACT if gap == 0 else Membership.INTERIOR)
        else:
            mesh_a = first.mesh() if isinstance(first, Box) else _exact_mesh(first)
            mesh_b = second.mesh() if isinstance(second, Box) else _exact_mesh(second)
            state = _convex_intersection(mesh_a, _transformed(mesh_b, q))
        if state == Membership.INTERIOR:
            return state
        if state == Membership.CONTACT:
            result = state
    return result


def _facet_polygon(points, normal):
    axis = next(i for i, value in enumerate(normal) if value)
    u, v = (axis + 1) % 3, (axis + 2) % 3
    ordered = sorted(points, key=lambda p: (p[u], p[v]))

    def half(points):
        chain = []
        for point in points:
            while len(chain) >= 2 and _normal(*chain[-2:], point)[axis] <= 0:
                chain.pop()
            chain.append(point)
        return chain

    polygon = half(ordered)[:-1] + half(reversed(ordered))[:-1]
    return polygon if normal[axis] > 0 else polygon[::-1]


def _convex_hull(points):
    planes = {}
    visited = set()
    for a, b, c in combinations(points, 3):
        normal = _normal(a, b, c)
        if not any(normal):
            continue
        plane = _plane(a, normal)
        reverse = _scale(plane, -1)
        if plane in visited:
            continue
        visited.update((plane, reverse))
        direction = 0
        coplanar = []
        for point in points:
            value = _dot(plane[:3], point) - plane[3]
            if value == 0:
                coplanar.append(point)
                continue
            sign = 1 if value > 0 else -1
            if direction == -sign:
                break
            direction = sign
        else:
            if direction:
                planes[reverse if direction > 0 else plane] = coplanar

    vertices = {}
    faces = []
    for plane, points_on_plane in sorted(planes.items()):
        polygon = _facet_polygon(points_on_plane, plane[:3])
        indices = [vertices.setdefault(p, len(vertices)) for p in polygon]
        faces.extend((indices[0], i, j) for i, j in zip(indices[1:], indices[2:]))
    return Mesh(tuple(vertices), tuple(faces))


def _reference(boundary, volume, cavities):
    return ReferenceSolid(boundary, volume, exact_area_signature(boundary), cavities)


def convex_pair_reference(a: Box | Mesh, b: Box | Mesh) -> ReferenceSolid:
    a = a.mesh() if isinstance(a, Box) else _exact_mesh(a)
    b = b.mesh() if isinstance(b, Box) else _exact_mesh(b)
    points = sorted({_add(p, q) for p, q in product(a.vertices, b.vertices)})
    boundary = _convex_hull(points)
    return _reference(boundary, exact_signed_volume(boundary), 0)


def _sum_box(a, b):
    return Box(_add(a.lower, b.lower), _add(a.upper, b.upper))


def _count_cavities(axes, cells):
    sizes = tuple(len(axis) - 1 for axis in axes)
    empty = set(product(*(range(size) for size in sizes))) - cells
    count = 0
    while empty:
        pending = [empty.pop()]
        exterior = False
        while pending:
            cell = pending.pop()
            for axis, size in enumerate(sizes):
                if cell[axis] in (0, size - 1):
                    exterior = True
                for step in (-1, 1):
                    neighbor = _neighbor(cell, axis, step)
                    if neighbor in empty:
                        empty.remove(neighbor)
                        pending.append(neighbor)
        count += not exterior
    return count


def box_union_reference(a: tuple[Box, ...], b: tuple[Box, ...]) -> ReferenceSolid:
    axes, cells = _box_grid(tuple(_sum_box(p, q) for p, q in product(a, b)))
    widths = tuple(tuple(v - u for u, v in zip(axis, axis[1:])) for axis in axes)
    x, y, z = widths
    volume = Fraction(sum(x[i] * y[j] * z[k] for i, j, k in cells))
    return _reference(_grid_surface(axes, cells), volume, _count_cavities(axes, cells))
