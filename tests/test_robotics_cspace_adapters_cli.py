import json
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import pytest

import exact_minkowski3d as mnk
from exact_minkowski3d.fixture_catalog import _from_boxes

ROOT = Path(__file__).resolve().parents[1]
KIND, POLICY, FORMAT = mnk.MeshAdapterKind, mnk.ReturnMeshPolicy, mnk.CadMeshFormat
FIXED, VALID = mnk.QuantizationMode.FIXED_SCALE, mnk.MeshStatus.VALID


def exact(mesh_obj):
    view = mnk.extract_mesh_arrays(mesh_obj)
    return mnk.ExactMinkowskiMesh(view.vertices, view.faces)


# Neither solid is convex or symmetric.
OBSTACLE = mnk.Box((0, 0, 0), (4, 1, 1)), mnk.Box((0, 1, 0), (1, 3, 1)), mnk.Box((0, 0, 1), (1, 1, 2.5))
ROBOT = mnk.Box((1, 0, 0), (3, 0.5, 0.5)), mnk.Box((1, 0.5, 0), (1.5, 2, 0.5))
A, B = map(_from_boxes, (OBSTACLE, ROBOT))


@dataclass
class Trimesh:
    vertices: np.ndarray
    faces: np.ndarray

    @property
    def triangles(self):
        return self.vertices[self.faces]


class Vector:
    def __init__(self, array):
        self.data = array.tolist()

    def __array__(self, dtype=None, copy=None):
        return np.array(self.data, dtype)


class TriangleMesh:
    def __init__(self, vertices, triangles):
        assert (type(vertices), type(triangles)) == (Vector, Vector)
        self.vertices, self.triangles = vertices, triangles


class BVHModel:
    def beginModel(self, *sizes):
        self.sizes = sizes

    def addSubModel(self, *parts):
        self.parts = parts

    def endModel(self):
        assert self.sizes == (len(self.parts[1]), len(self.parts[0]))
        self.get_vertices, self.get_triangles = (lambda: self.parts[0]), (lambda: self.parts[1])


def containers(mesh):
    (v, f), model = exact(mesh).to_arrays(), BVHModel()
    model.beginModel(len(f), len(v))
    model.addSubModel(v, f)
    model.endModel()
    return dict(zip(KIND, (exact(mesh), mesh, (v, f), Trimesh(v, f.astype(np.int64)),
                           TriangleMesh(Vector(v), Vector(f)), model)))


def assert_equals_reference(mesh_obj, reference):
    mesh = exact(mesh_obj).to_rational_mesh()
    assert mnk.audit_watertight_mesh(mesh).status == VALID
    assert abs(mnk.exact_signed_volume(mesh) - reference.volume) <= 1e-12
    assert mnk.compare_surfaces_exact(mesh, reference.boundary)


def witness(tmp_path, data):
    (tmp_path / "witness.json").write_text(json.dumps(data, sort_keys=True))


@pytest.fixture(scope="module")
def lib():
    return mnk.build_v4_library(opt_level=1)


def test_adapters_preserve_containers(lib, tmp_path):
    reference, second, digests = mnk.box_union_reference(OBSTACLE, ROBOT), containers(B), {}
    for kind, mesh in containers(A).items():
        view = mnk.extract_mesh_arrays(mesh)
        assert (view.kind, view.source_type) == (kind, type(mesh))
        out = mnk.minkowski_sum_3(mesh, second[kind], library_path=lib)
        assert (type(out), mnk.extract_mesh_arrays(out).kind) == (type(mesh), kind)
        assert_equals_reference(out, reference)
        digests[kind] = exact(out).sha256_digest()
    assert len(set(digests.values())) == 1
    raw = second[KIND.RAW_ARRAYS]
    assert mnk.extract_mesh_arrays(raw).vertices is raw[0]
    for policy in (POLICY.EXACT_MESH, POLICY.RATIONAL_MESH, POLICY.RAW_ARRAYS):
        out = mnk.minkowski_sum_3(second[KIND.TRIMESH], raw, return_policy=policy, library_path=lib)
        assert mnk.extract_mesh_arrays(out).kind == policy
    assert not set(mnk.optional_ecosystem()) & set(sys.modules)
    witness(tmp_path, digests)


def test_extraction_and_quantization_fail_closed(lib, tmp_path):
    v, f = exact(B).to_arrays()
    nan, third = v.copy(), v.astype(object)
    nan[0, 0], third[0, 0] = np.nan, Fraction(1, 3)
    for bad in [(nan, f), (third, f), (v[:, :2], f), (v[:0], f), (v, f[:0]), (v, f - 1), (v, f + 1),
                (v, np.hstack([f, f[:, :1]])), (v, f[:, [0, 0, 1]]), (v, f, f)]:
        pytest.raises(ValueError, mnk.extract_mesh_arrays, bad)
    for bad in [object(), (v, f.astype(float)), (v.astype(str), f)]:
        pytest.raises(TypeError, mnk.extract_mesh_arrays, bad)
    with pytest.raises(ValueError, match="closed"):
        mnk.minkowski_sum_3((v, f[1:]), (v, f), library_path=lib)

    points = np.array([[0.1, -3.0, 0.0], [2.0**-20, 0.5, 7.25]])
    scaled, denom = mnk.quantize_arrays_exact(points)
    assert [Fraction(x, denom) for x in scaled.ravel().tolist()] == [*map(Fraction, points.ravel().tolist())]
    fixed = mnk.quantize_arrays_exact(points, mode=FIXED, fixed_denom=10)
    assert (fixed[0].tolist(), fixed[1]) == ([[1, -30, 0], [0, 5, 72]], 10)
    for value, options in [(2.0**63, {}), (2.0**-63, {}), (np.inf, {}), (1.0, {"fixed_denom": 0}),
                           (2.0**60, {"mode": FIXED}), (1.0, {"mode": FIXED, "fixed_denom": 2**63})]:
        pytest.raises(ValueError, mnk.quantize_arrays_exact, np.array([[value, 0, 0]]), **options)
    witness(tmp_path, [scaled.tolist(), denom])


def test_cspace_agrees_with_membership(lib, tmp_path):
    robot, seen = exact(B), []
    pose = {"robot_rotation": [[0, -1, 0], [1, 0, 0], [0, 0, 1]], "robot_translation": (0.5, -1.0, 0.25)}
    # The posed robot is (0.5 - y, x - 1, z + 0.25).
    posed = tuple(mnk.Box((0.5 - b.upper[1], b.lower[0] - 1, b.lower[2] + 0.25),
                          (0.5 - b.lower[1], b.upper[0] - 1, b.upper[2] + 0.25)) for b in ROBOT)
    for parts, options in ((ROBOT, {}), (posed, pose)):
        negated = tuple(mnk.Box(tuple(-x for x in b.upper), tuple(-x for x in b.lower)) for b in parts)
        space, states = mnk.compute_cspace_obstacle(exact(A), robot, library_path=lib, **options), []
        assert_equals_reference(space, mnk.box_union_reference(OBSTACLE, negated))
        for q in product((-1, 0.5, 3), (-2, 0.25, 1), (-0.5, 0.25, 2)):
            state = mnk.classify_membership_by_parts(OBSTACLE, negated, q)
            assert mnk.check_cspace_collision_free(space, q) is (state == "outside")
            if states.count(state) < 2:  # the mesh oracle is slow
                assert mnk.classify_membership_by_mesh(A, _from_boxes(negated), q) == state
            states.append(state)
        assert set(states) == {"interior", "contact", "outside"}
        seen.append([space.sha256_digest(), states])

    tilt = [[0.8, -0.6, 0], [0.6, 0.8, 0], [0, 0, 1]]
    tilted = mnk.compute_cspace_obstacle(A, B, robot_rotation=tilt, quantization=FIXED, library_path=lib)
    assert mnk.audit_watertight_mesh(tilted).status == VALID
    eye = np.eye(3)
    for options in [{"robot_rotation": r} for r in (-eye, 2 * eye, eye[:2], eye * np.nan)] + [
            {"robot_translation": t} for t in ((0, 0), (0, np.inf, 0))]:
        pytest.raises(ValueError, mnk.compute_cspace_obstacle, A, B, library_path=lib, **options)
    for mesh, q in [(A, (0, 0)), (A, (0, 0, np.inf)), ((robot.vertices, robot.faces[1:]), (9, 9, 9))]:
        pytest.raises(ValueError, mnk.check_cspace_collision_free, mesh, q)
    witness(tmp_path, seen)


def test_cad_files_round_trip_and_reject_damage(tmp_path):
    base, path, digests = exact(B), tmp_path / "mesh", {}
    fine = mnk.ExactMinkowskiMesh(base.vertices / 3 + 0.1, base.faces)
    with pytest.raises(ValueError, match="float32"):
        mnk.write_cad_mesh(fine, path, FORMAT.STL_BINARY)
    for fmt, mesh in {**dict.fromkeys(FORMAT, fine), FORMAT.STL_BINARY: base}.items():
        mnk.write_cad_mesh(mesh, path, fmt)
        back, data = mnk.read_cad_mesh(path, fmt), path.read_bytes()
        assert np.array_equal(back.vertices[back.faces], mesh.vertices[mesh.faces])
        assert back.num_vertices == mesh.num_vertices
        digests[fmt] = back.sha256_digest()
        path.write_bytes(data[: len(data) // 3])
        pytest.raises(ValueError, mnk.read_cad_mesh, path, fmt)
    facet = "solid s\nfacet normal 0 0 1\nouter loop\n{}endloop\nendfacet\nendsolid s\n"
    corner = "vertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\n"
    points, triangle = corner.replace("vertex ", ""), corner.replace("vertex", "v")
    bad = [(FORMAT.OBJ, triangle + s) for s in (
        "v 1 1 0\nf 1 2 3 4", "f 1 2 4", "f 0 1 2", "f 1 2 -4", "l 1 2", "",
        "v nan 0 0\nf 1 2 3")]
    bad += [(FORMAT.OFF, s) for s in (
        "", f"OFF\n4 1 0\n{points}1 1 0\n4 0 1 3 2", f"OFF\n3 2 0\n{points}3 0 1 2")]
    bad += [(FORMAT.STL_ASCII, facet.format(s)) for s in (corner + "vertex 1 1 0\n", corner[:26], corner.replace("1", "inf"))]
    bad += [(FORMAT.STL_ASCII, facet.format(corner)[:-11]), (FORMAT.STL_BINARY, "short"), (FORMAT.STL_BINARY, "\0" * 84)]
    for fmt, text in bad:
        path.write_text(text)
        pytest.raises(ValueError, mnk.read_cad_mesh, path, fmt)
    path.write_text("# c\no part\n" + triangle + "vn 0 0 1\nf -3//1 -2//1 -1//1\n")
    assert mnk.read_cad_mesh(path, FORMAT.OBJ).faces.tolist() == [[0, 1, 2]]
    witness(tmp_path, digests)


def test_urdf_collision_geometry(tmp_path):
    path, wrap = tmp_path / "robot.urdf", '<robot><link name="arm">{}</link><link name="tip"/></robot>'
    part, box = "<collision>{}<geometry>{}</geometry></collision>", '<box size="2 4 1"/>'
    origin = '<origin xyz="1 2 3" rpy="0 0 {}"/>'
    path.write_text(wrap.format(part.format(origin.format(0), box) + part.format(origin.format(0.5), box)
                                + part.format("", '<mesh filename="package://r/arm.stl"/>')))
    first, turned, mesh = refs = mnk.extract_urdf_collision_refs(path)
    assert first == mnk.UrdfCollisionRef("arm", (1, 2, 3), (0, 0, 0), mnk.UrdfGeometryKind.BOX, (2, 4, 1), None)
    assert (mesh.geometry_kind, mesh.mesh_filename) == ("mesh", "package://r/arm.stl")
    assert mnk.urdf_box_to_mesh(first).bounds.tolist() == [[0, 0, 2.5], [2, 4, 3.5]]
    for link in map(mnk.urdf_box_to_mesh, (first, turned)):
        assert mnk.audit_watertight_mesh(link.to_rational_mesh()).status == VALID
        assert abs(link.signed_volume - 8) < 1e-12
    assert abs(link.vertices[:, 0].max() - (1 + np.cos(0.5) + 2 * np.sin(0.5))) < 1e-12
    pytest.raises(ValueError, mnk.urdf_box_to_mesh, mesh)
    shapes = ['<box size="1 1"/>', '<box size="1 1 0"/>', '<box size="1 1 nan"/>', "<mesh/>", box + box, "",
              '<sphere radius="1"/>', '<mesh filename="a" scale="2 2 2"/>']
    for text in ["<robot>", "<model/>", "<robot><link/></robot>", *(wrap.format(part.format("", s)) for s in shapes)]:
        path.write_text(text)
        pytest.raises(ValueError, mnk.extract_urdf_collision_refs, path)
    witness(tmp_path, [repr(ref) for ref in refs])


def test_cli_end_to_end(lib, tmp_path):
    a, b, out, report = (str(tmp_path / name) for name in ("a", "b", "out", "report"))
    mnk.write_cad_mesh(A, a, FORMAT.OBJ)
    mnk.write_cad_mesh(B, b, FORMAT.OBJ)
    tail = ["--format", "obj", "--output", out, "--library-path", str(lib)]
    add, space = ["sum", "--mesh-a", a, "--mesh-b", b, *tail], ["cspace", "--obstacle", a, "--robot", b, *tail]

    def module(argv):
        command = [sys.executable, "-B", "-m", "exact_minkowski3d.minkowski_cli", *argv]
        return subprocess.run(command, cwd=ROOT / "src", capture_output=True, text=True)

    seen = []
    for argv, function in ((add, mnk.minkowski_sum_3), (space, mnk.compute_cspace_obstacle)):
        want = exact(function(A, B, library_path=lib))
        for run in (mnk.run_minkowski_cli, lambda argv: module(argv).returncode):
            assert run([*argv, "--output-format", "off", "--report-json", report, "--threads", "2"]) == 0
            data = json.loads(Path(report).read_text())
            assert mnk.read_cad_mesh(out, FORMAT.OFF).sha256_digest() == want.sha256_digest() == data["sha256"]
            assert (data["command"], data["mesh_status"]) == (argv[0], "valid")
            assert data["signed_volume"] == want.signed_volume
            assert data.pop("total_ms") > 0
            seen.append(data)
    assert (seen[0], seen[2]) == (seen[1], seen[3])
    info = json.loads(module(["info", "--library-path", str(lib)]).stdout)
    assert (info["package_version"], info["abi_version"]) == ("0.1.0", 1)
    assert info["ecosystem"] == mnk.optional_ecosystem()
    invalid = [[], ["sum"], ["info", "extra"], [*add, "--quantization", "none"]]
    failing = [[*add, *extra] for extra in (
        ["--mesh-a", a + "-absent"], ["--format", "off"], ["--threads", "0"], ["--fixed-denom", "0"])]
    assert [mnk.main(argv) for argv in invalid + failing] == [2] * 4 + [1] * 4
    witness(tmp_path, [seen, info])


def test_package_surface_and_license():
    lines = (ROOT / "LICENSE").read_text().splitlines()
    assert (lines[0], lines[2]) == ("MIT License", "Copyright (c) 2026 Ixapta")
    assert mnk.__version__ == "0.1.0"
    names = {*mnk.robotics_api.__all__, *mnk.mesh_io.__all__, *mnk.minkowski_cli.__all__}
    assert names | {"robotics_api", "mesh_io", "minkowski_cli", "v4_engine", "Mesh"} <= set(mnk.__all__)
    assert all(hasattr(mnk, name) for name in mnk.__all__)
