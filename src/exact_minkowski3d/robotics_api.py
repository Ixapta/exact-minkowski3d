"""Minkowski sums and robotics configuration-space obstacles for common mesh containers.

Optional packages are recognised by the attributes of their objects and never imported.
Sums are exact; the double coordinates of a result are rounded once, by the native engine.
"""

import hashlib
import math
import operator
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from importlib.util import find_spec

import numpy as np

from .exact_mesh import Mesh, _point_location, exact_signed_volume
from .v4_engine import compute_minkowski_v4

__all__ = [
    "ExactMinkowskiMesh", "MeshAdapterKind", "MeshArrayView", "QuantizationMode",
    "ReturnMeshPolicy", "check_cspace_collision_free", "compute_cspace_obstacle",
    "extract_mesh_arrays", "minkowski_sum_3", "optional_ecosystem", "quantize_arrays_exact",
]
ECOSYSTEM = ("trimesh", "open3d", "fcl", "scipy", "rclpy")
ORTHOGONALITY_TOLERANCE = 1e-9


class MeshAdapterKind(StrEnum):
    EXACT_MESH = "exact_mesh"
    RATIONAL_MESH = "rational_mesh"
    RAW_ARRAYS = "raw_arrays"
    TRIMESH = "trimesh"
    OPEN3D = "open3d"
    FCL_BVH = "fcl_bvh"


class ReturnMeshPolicy(StrEnum):
    PRESERVE_INPUT = "preserve_input"
    EXACT_MESH = "exact_mesh"
    RATIONAL_MESH = "rational_mesh"
    RAW_ARRAYS = "raw_arrays"


class QuantizationMode(StrEnum):
    EXACT_DYADIC = "exact_dyadic"
    FIXED_SCALE = "fixed_scale"


def optional_ecosystem() -> dict[str, bool]:
    """Which optional packages are installed, without importing them."""
    return {name: find_spec(name) is not None for name in ECOSYSTEM}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _vertex_array(vertices):
    raw = np.asarray(vertices)
    _require(raw.shape[1:] == (3,), "vertices must have shape (N, 3)")
    _require(len(raw), "mesh has no vertices")
    if raw.dtype.kind not in "iufO":
        raise TypeError(f"vertices must be real numbers, not {raw.dtype}")
    points = np.asarray(raw, np.float64)
    _require(np.isfinite(points).all(), "coordinates must be finite")
    original = raw if raw.dtype.kind == "f" else raw.astype(object)
    _require(np.array_equal(original, points), "a coordinate has no exact float64 value")
    return points


def _face_array(faces, num_vertices):
    index = np.asarray(faces)
    _require(index.shape[1:] == (3,), "faces must be triangles of shape (M, 3)")
    _require(len(index), "mesh has no faces")
    if index.dtype.kind not in "iu":
        raise TypeError(f"face indices must be integers, not {index.dtype}")
    _require(index.min() >= 0, "negative face index")
    _require(index.max() < num_vertices, "face index out of range")
    _require((index != np.roll(index, 1, axis=1)).all(), "a face repeats a vertex")
    return np.asarray(index, np.int32)


@dataclass(frozen=True)
class MeshArrayView:
    vertices: np.ndarray
    faces: np.ndarray
    kind: MeshAdapterKind
    source_type: type | None


@dataclass(frozen=True, eq=False)
class ExactMinkowskiMesh:
    """Triangle mesh owning read-only arrays. Compare meshes by sha256_digest()."""

    vertices: np.ndarray
    faces: np.ndarray
    canonical_hash: int = 0
    total_ms: float = 0.0

    def __post_init__(self):
        vertices = np.array(_vertex_array(self.vertices))
        faces = np.array(_face_array(self.faces, len(vertices)))
        for name, array in (("vertices", vertices), ("faces", faces)):
            array.setflags(write=0)
            object.__setattr__(self, name, array)

    @property
    def num_vertices(self) -> int:
        return len(self.vertices)

    @property
    def num_faces(self) -> int:
        return len(self.faces)

    @property
    def signed_volume(self) -> float:
        """The exact volume, rounded once."""
        return float(exact_signed_volume(self.to_rational_mesh()))

    @property
    def bounds(self) -> np.ndarray:
        return np.array([self.vertices.min(axis=0), self.vertices.max(axis=0)])

    def sha256_digest(self) -> str:
        points = self.vertices + 0.0  # -0.0 and 0.0 are the same coordinate
        data = points.astype("<f8").tobytes() + self.faces.astype("<i4").tobytes()
        return hashlib.sha256(b"%d\n" % self.num_vertices + data).hexdigest()

    def to_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vertices.copy(), self.faces.copy()

    def to_rational_mesh(self) -> Mesh:
        points = tuple(tuple(map(Fraction, p)) for p in self.vertices.tolist())
        return Mesh(points, tuple(map(tuple, self.faces.tolist())))

    def reflected(self) -> "ExactMinkowskiMesh":
        """The mesh -M, with each winding reversed so that normals still point outwards."""
        return ExactMinkowskiMesh(0.0 - self.vertices, self.faces[:, [0, 2, 1]])


def _has(mesh_obj, *names):
    return all(hasattr(mesh_obj, name) for name in names)


def extract_mesh_arrays(mesh_obj) -> MeshArrayView:
    """View a mesh as arrays. An FCL model that hides its geometry raises TypeError."""
    if isinstance(mesh_obj, tuple):
        _require(len(mesh_obj) == 2, "expected a (vertices, faces) pair")
        kind, (vertices, faces) = MeshAdapterKind.RAW_ARRAYS, mesh_obj
    elif _has(mesh_obj, "get_vertices", "get_triangles"):
        kind = MeshAdapterKind.FCL_BVH
        vertices, faces = mesh_obj.get_vertices(), mesh_obj.get_triangles()
    elif _has(mesh_obj, "vertices", "faces"):  # trimesh .triangles holds coordinates
        own = {ExactMinkowskiMesh: MeshAdapterKind.EXACT_MESH, Mesh: MeshAdapterKind.RATIONAL_MESH}
        kind = own.get(type(mesh_obj), MeshAdapterKind.TRIMESH)
        vertices, faces = mesh_obj.vertices, mesh_obj.faces
    elif _has(mesh_obj, "vertices", "triangles"):
        kind = MeshAdapterKind.FCL_BVH if _has(mesh_obj, "addSubModel") else MeshAdapterKind.OPEN3D
        vertices, faces = mesh_obj.vertices, mesh_obj.triangles
    else:
        raise TypeError(f"no mesh geometry in {type(mesh_obj).__name__}")
    points = _vertex_array(vertices)
    return MeshArrayView(points, _face_array(faces, len(points)), kind, type(mesh_obj))


def quantize_arrays_exact(
    vertices: np.ndarray, *, mode=QuantizationMode.EXACT_DYADIC, fixed_denom: int = 1024,
) -> tuple[np.ndarray, int]:
    """Integer coordinates and their denominator.

    EXACT_DYADIC is lossless; FIXED_SCALE rounds to multiples of 1 / fixed_denom.
    """
    points, mode = _vertex_array(vertices), QuantizationMode(mode)
    denom = operator.index(fixed_denom)
    _require(denom > 0, "fixed_denom must be positive")
    if mode is QuantizationMode.FIXED_SCALE:
        scaled = [round(Fraction(x) * denom) for x in points.ravel().tolist()]
        _require(max(denom, *map(abs, scaled)) < 2**63, "scaled coordinates exceed int64")
        return np.array(scaled, np.int64).reshape(-1, 3), denom
    denom = max(x.as_integer_ratio()[1] for x in points.ravel().tolist())
    shift = denom.bit_length() - 1
    peak = math.frexp(np.abs(points).max())[1]  # all |x| < 2**peak
    _require(max(shift + 1, shift + peak) <= 63, "coordinates exceed int64; use FIXED_SCALE")
    return np.ldexp(points, shift).astype(np.int64), denom


def _like(template, array):
    """Wrap an array as the source does, for instance in an Open3D vector type."""
    return array if isinstance(template, (np.ndarray, list, tuple)) else type(template)(array)


def _rebuild(result, source, kind, policy):
    target = kind if policy is ReturnMeshPolicy.PRESERVE_INPUT else MeshAdapterKind(policy.value)
    if target is MeshAdapterKind.EXACT_MESH:
        return result
    if target is MeshAdapterKind.RATIONAL_MESH:
        return result.to_rational_mesh()
    vertices, faces = result.to_arrays()
    if target is MeshAdapterKind.RAW_ARRAYS:
        return vertices, faces
    container = type(source)
    if target is MeshAdapterKind.TRIMESH:
        return container(vertices=vertices, faces=faces)
    if target is MeshAdapterKind.OPEN3D:
        return container(_like(source.vertices, vertices), _like(source.triangles, faces))
    if not _has(source, "beginModel", "addSubModel", "endModel"):
        return container(vertices, faces)
    model = container()
    model.beginModel(len(faces), len(vertices))
    model.addSubModel(vertices, faces)
    model.endModel()
    return model


def minkowski_sum_3(
    mesh_a, mesh_b, *, threads=1, quantization=QuantizationMode.EXACT_DYADIC, fixed_denom=1024,
    return_policy=ReturnMeshPolicy.PRESERVE_INPUT, library_path=None,
):
    """The Minkowski sum of two closed solids, by default in the container type of mesh_a."""
    policy, operands = ReturnMeshPolicy(return_policy), []
    views = [extract_mesh_arrays(mesh) for mesh in (mesh_a, mesh_b)]
    for view in views:
        scaled, denom = quantize_arrays_exact(view.vertices, mode=quantization, fixed_denom=fixed_denom)
        points = tuple(tuple(Fraction(x, denom) for x in p) for p in scaled.tolist())
        operands.append(Mesh(points, tuple(map(tuple, view.faces.tolist()))))
    out = compute_minkowski_v4(*operands, threads=threads, library_path=library_path)
    result = ExactMinkowskiMesh(out.vertices, out.faces, out.canonical_hash, out.total_ms)
    return _rebuild(result, mesh_a, views[0].kind, policy)


def _rigid_pose(vertices, rotation, translation):
    """R v + t, evaluated exactly and then rounded once to float64."""
    shift = np.asarray(translation, np.float64)
    _require(shift.shape == (3,), "translation must have three components")
    _require(np.isfinite(shift).all(), "translation must be finite")
    matrix = np.eye(3) if rotation is None else np.asarray(rotation, np.float64)
    _require(matrix.shape == (3, 3), "rotation must be a 3x3 matrix")
    defect = np.abs(matrix.T @ matrix - np.eye(3)).max()
    _require(defect <= ORTHOGONALITY_TOLERANCE, "rotation must be orthogonal")
    _require(np.linalg.det(matrix) > 0, "rotation must not be a reflection")
    rows = [tuple(map(Fraction, (*row, t))) for row, t in zip(matrix.tolist(), shift.tolist())]
    points = [(*map(Fraction, p), 1) for p in vertices.tolist()]
    return np.array([[float(sum(map(operator.mul, row, p))) for row in rows] for p in points])


def compute_cspace_obstacle(
    obstacle, robot_link, *, robot_translation=(0.0, 0.0, 0.0), robot_rotation=None, threads=1,
    quantization=QuantizationMode.EXACT_DYADIC, fixed_denom=1024,
    return_policy=ReturnMeshPolicy.PRESERVE_INPUT, library_path=None,
):
    """The translations q at which the posed link R * robot_link + t + q meets the obstacle.

    General rotations rarely fit EXACT_DYADIC, which then raises; use FIXED_SCALE for them.
    """
    link = extract_mesh_arrays(robot_link)
    posed = _rigid_pose(link.vertices, robot_rotation, robot_translation)
    return minkowski_sum_3(
        obstacle, ExactMinkowskiMesh(posed, link.faces).reflected(), threads=threads,
        quantization=quantization, fixed_denom=fixed_denom, return_policy=return_policy,
        library_path=library_path)


def check_cspace_collision_free(cspace_obstacle, query_point) -> bool:
    """Whether query_point is strictly outside the obstacle; contact is a collision."""
    view = extract_mesh_arrays(cspace_obstacle)
    tail = view.faces.astype(np.int64)
    head, size = np.roll(tail, -1, axis=1), len(view.vertices)
    edges, mates = (np.sort(e, axis=None) for e in (tail * size + head, head * size + tail))
    _require(np.array_equal(edges, mates), "configuration-space obstacle is not closed")
    query = np.asarray(query_point, object)
    _require(query.shape == (3,), "query_point must have three components")
    _require(np.isfinite(query.astype(np.float64)).all(), "query_point must be finite")
    ratios = [[x.as_integer_ratio() for x in p] for p in view.vertices.tolist()]
    denom = max(d for p in ratios for _, d in p)
    points = [tuple(n * (denom // d) for n, d in p) for p in ratios]
    triangles = [tuple(points[i] for i in face) for face in view.faces.tolist()]
    return _point_location(tuple(Fraction(x) * denom for x in query), triangles) < 0
