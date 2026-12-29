"""Strict STL, OBJ, OFF and URDF files. Malformed input raises ValueError."""

import math
import struct
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np

from .fixture_catalog import Box
from .robotics_api import ExactMinkowskiMesh, _require, _rigid_pose, extract_mesh_arrays

__all__ = [
    "CadMeshFormat", "UrdfCollisionRef", "UrdfGeometryKind", "extract_urdf_collision_refs",
    "read_cad_mesh", "urdf_box_to_mesh", "write_cad_mesh",
]
STL_RECORD = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])
STL_HEADER = 80
STL_FACET = ("facet normal", "outer loop", "vertex", "vertex", "vertex", "endloop", "endfacet")
OBJ_IGNORED = frozenset("vt vn vp g o s usemtl mtllib".split())


class CadMeshFormat(StrEnum):
    STL_ASCII = "stl_ascii"
    STL_BINARY = "stl_binary"
    OBJ = "obj"
    OFF = "off"


class UrdfGeometryKind(StrEnum):
    BOX = "box"
    MESH = "mesh"


@dataclass(frozen=True)
class UrdfCollisionRef:
    link_name: str
    origin_xyz: tuple[float, float, float]
    origin_rpy: tuple[float, float, float]
    geometry_kind: UrdfGeometryKind
    box_size: tuple[float, float, float] | None
    mesh_filename: str | None


def _numbers(kind, tokens, count):
    _require(len(tokens) == count, f"expected {count} values, found {len(tokens)}")
    _require("_" not in "".join(tokens), "malformed number")
    return tuple(map(kind, tokens))


def _rows(data, comment):
    lines = data.decode("utf-8").splitlines()
    rows = [(line.split(comment)[0] if comment else line).split() for line in lines]
    return [row for row in rows if row]


def _weld(corners):
    ids = {}
    faces = [ids.setdefault(tuple(p), len(ids)) for p in corners]
    return ExactMinkowskiMesh(np.array([*ids], np.float64), np.array(faces).reshape(-1, 3))


def _read_stl_binary(data):
    _require(len(data) >= STL_HEADER + 4, "truncated STL header")
    count = struct.unpack_from("<I", data, STL_HEADER)[0]
    _require(count, "STL file has no triangles")
    size = STL_HEADER + 4 + count * STL_RECORD.itemsize
    _require(len(data) == size, "STL size disagrees with its triangle count")
    records = np.frombuffer(data, STL_RECORD, offset=STL_HEADER + 4)
    return _weld(records["corners"].reshape(-1, 3).tolist())


def _read_stl_ascii(data):
    rows = _rows(data.lower(), None)
    _require(len(rows) > 2, "STL file has no triangles")
    _require((rows[0][0], rows[-1][0]) == ("solid", "endsolid"), "missing solid or endsolid")
    body, corners = rows[1:-1], []
    _require(len(body) % len(STL_FACET) == 0, "truncated or non-triangular STL facet")
    for i, row in enumerate(body):
        keyword = STL_FACET[i % len(STL_FACET)]
        words = len(keyword.split())
        _require(" ".join(row[:words]) == keyword, f"expected '{keyword}' in STL facet")
        values = _numbers(float, row[words:], 3 * (keyword in ("facet normal", "vertex")))
        if keyword == "vertex":
            corners.append(values)
    return _weld(corners)


def _read_obj(data):
    vertices, faces = [], []
    for tag, *tokens in _rows(data, "#"):
        if tag == "v":
            vertices.append(_numbers(float, tokens, 3))
        elif tag == "f":
            face = _numbers(int, [token.split("/")[0] for token in tokens], 3)
            _require(0 not in face, "OBJ indices start at 1")
            faces.append([i - 1 if i > 0 else len(vertices) + i for i in face])
        else:
            _require(tag in OBJ_IGNORED, f"unsupported OBJ element '{tag}'")
    return ExactMinkowskiMesh(vertices, faces)


def _read_off(data):
    rows = _rows(data, "#")
    _require(len(rows) > 2, "truncated OFF file")
    _require(rows[0] == ["OFF"], "missing OFF header")
    num_vertices, num_faces, _ = _numbers(int, rows[1], 3)
    _require(min(num_vertices, num_faces) > 0, "OFF file has no triangles")
    _require(len(rows) == 2 + num_vertices + num_faces, "OFF counts disagree with the file")
    split = 2 + num_vertices
    faces = [_numbers(int, row, 4) for row in rows[split:]]
    _require({arity for arity, *_ in faces} == {3}, "OFF faces must be triangles")
    vertices = [_numbers(float, row, 3) for row in rows[2:split]]
    return ExactMinkowskiMesh(vertices, [face[1:] for face in faces])


def _normals(corners):
    a, b, c = corners.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    length = np.linalg.norm(normal, axis=1)[:, None]
    return np.divide(normal, length, out=np.zeros_like(normal), where=length > 0)


def _write_stl_binary(vertices, faces):
    corners = vertices[faces]
    records = np.zeros(len(faces), STL_RECORD)
    with np.errstate(over="ignore"):  # an overflow fails the comparison
        records["corners"] = corners
    exact = np.array_equal(records["corners"], corners)
    _require(exact, "a coordinate has no exact float32 value for binary STL")
    records["normal"] = _normals(corners)
    return b"binary STL".ljust(STL_HEADER) + struct.pack("<I", len(faces)) + records.tobytes()


def _text(rows):
    return "".join(" ".join(map(str, row)) + "\n" for row in rows).encode()


def _write_stl_ascii(vertices, faces):
    corners, rows = vertices[faces], [("solid", "mesh")]
    for normal, triangle in zip(_normals(corners).tolist(), corners.tolist()):
        rows += [("facet normal", *normal), ("outer loop",), *(("vertex", *p) for p in triangle),
                 ("endloop",), ("endfacet",)]
    return _text([*rows, ("endsolid", "mesh")])


def _write_obj(vertices, faces):
    return _text([*(("v", *p) for p in vertices.tolist()),
                  *(("f", *face) for face in (faces + 1).tolist())])


def _write_off(vertices, faces):
    return _text([("OFF",), (len(vertices), len(faces), 0), *vertices.tolist(),
                  *((3, *face) for face in faces.tolist())])


CODECS = {
    CadMeshFormat.STL_ASCII: (_read_stl_ascii, _write_stl_ascii),
    CadMeshFormat.STL_BINARY: (_read_stl_binary, _write_stl_binary),
    CadMeshFormat.OBJ: (_read_obj, _write_obj), CadMeshFormat.OFF: (_read_off, _write_off),
}


def read_cad_mesh(path, fmt: CadMeshFormat) -> ExactMinkowskiMesh:
    """Read a triangle mesh. STL corners with equal coordinates become one vertex."""
    return CODECS[CadMeshFormat(fmt)][0](Path(path).read_bytes())


def write_cad_mesh(mesh, path, fmt: CadMeshFormat) -> None:
    """Write any supported mesh container without rounding.

    Binary STL stores float32, so coordinates that do not fit raise ValueError.
    """
    view = extract_mesh_arrays(mesh)
    Path(path).write_bytes(CODECS[CadMeshFormat(fmt)][1](view.vertices, view.faces))


def _triple(element, name, default):
    values = _numbers(float, element.get(name, default).split(), 3)
    _require(all(map(math.isfinite, values)), f"URDF {name} must be finite")
    return values


def _only(parent, path):
    found = parent.findall(path)
    _require(len(found) == 1, f"URDF <{parent.tag}> needs exactly one '{path}' element")
    return found[0]


def _collision_ref(link_name, collision):
    origins = collision.findall("origin")
    _require(len(origins) < 2, "URDF <collision> has several origins")
    origin = origins[0] if origins else ElementTree.Element("origin")
    shape = _only(_only(collision, "geometry"), "*")
    kind, size, filename = UrdfGeometryKind(shape.tag), None, None
    if kind is UrdfGeometryKind.BOX:
        size = _triple(shape, "size", "")
        _require(min(size) > 0, "URDF box size must be positive")
    else:
        filename = shape.get("filename")
        _require(filename, "URDF mesh needs a filename")
        _require(_triple(shape, "scale", "1 1 1") == (1, 1, 1), "URDF mesh scale is unsupported")
    xyz, rpy = (_triple(origin, name, "0 0 0") for name in ("xyz", "rpy"))
    return UrdfCollisionRef(link_name, xyz, rpy, kind, size, filename)


def extract_urdf_collision_refs(urdf_path) -> tuple[UrdfCollisionRef, ...]:
    """The collision elements of every link, in file order.

    Shapes other than unscaled meshes and boxes raise ValueError, since leaving them
    out would report colliding poses as free. Mesh filenames are returned unresolved.
    """
    try:
        robot = ElementTree.fromstring(Path(urdf_path).read_bytes())
    except ElementTree.ParseError as error:
        raise ValueError(f"malformed URDF: {error}") from error
    _require(robot.tag == "robot", "URDF root must be <robot>")
    refs = []
    for link in robot.findall("link"):
        name = link.get("name")
        _require(name, "URDF link needs a name")
        refs += [_collision_ref(name, collision) for collision in link.findall("collision")]
    return tuple(refs)


def urdf_box_to_mesh(ref: UrdfCollisionRef) -> ExactMinkowskiMesh:
    """The box of a collision element, posed by its origin in the frame of its link."""
    _require(ref.geometry_kind is UrdfGeometryKind.BOX, "collision geometry is not a box")
    half = tuple(size / 2 for size in ref.box_size)
    box = extract_mesh_arrays(Box(tuple(-x for x in half), half).mesh())
    (cr, cp, cy), (sr, sp, sy) = (tuple(map(f, ref.origin_rpy)) for f in (math.cos, math.sin))
    rotation = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr]]
    return ExactMinkowskiMesh(_rigid_pose(box.vertices, rotation, ref.origin_xyz), box.faces)
