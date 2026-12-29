import json
import subprocess

import pytest

import exact_minkowski3d as mnk
from exact_minkowski3d.fixture_catalog import _from_boxes

NATIVE, LEVEL = mnk.v4_engine.NATIVE_DIR, 1


def boxes(*rows):
    return tuple(mnk.Box(r[:3], r[3:]) for r in rows)


CUBE, BENT = boxes((0, 0, 0, 1, 1, 1)), boxes((0, 0, 0, 2, 1, 1), (0, 1, 0, 1, 2, 1))
RING = boxes((0, 0, 0, 12, 3, 4), (0, 9, 0, 12, 12, 4), (0, 3, 0, 3, 9, 4), (9, 3, 0, 12, 9, 4))
TWO_BORE = RING + boxes((12, 0, 0, 20, 3, 4), (12, 9, 0, 20, 12, 4), (17, 3, 0, 20, 9, 4))


@pytest.fixture(scope="module")
def builds(tmp_path_factory):
    tree, before = tmp_path_factory.mktemp("cmake"), sorted(NATIVE.iterdir())
    script = f'cmake -S "{NATIVE}" -B "{tree}" -DCMAKE_CXX_FLAGS_RELEASE=-O{LEVEL} && cmake --build "{tree}"'
    with (tree / "build.log").open("w") as log:
        job = subprocess.Popen(script, shell=True, stdout=log, stderr=log)
    return [mnk.build_v4_library(opt_level=LEVEL), tree / "libixapta_minkowski3.so"], job, before


def solve(lib, parts_a, parts_b, *meshes):
    a, b = meshes or map(_from_boxes, (parts_a, parts_b))
    mesh, one = mnk.compute_minkowski_v4_mesh(a, b, library_path=lib)
    two = mnk.compute_minkowski_v4(a, b, threads=2, library_path=lib)
    assert one.canonical_hash == two.canonical_hash
    assert one.vertices.tobytes() + one.faces.tobytes() == two.vertices.tobytes() + two.faces.tobytes()
    audit, volume = mnk.audit_watertight_mesh(mesh), mnk.exact_signed_volume(mesh)
    ref = mnk.box_union_reference(parts_a, parts_b)
    assert audit.status == mnk.MeshStatus.VALID
    assert abs(volume - ref.volume) <= 1e-12 * ref.volume
    assert mnk.compare_surfaces_exact(mesh, ref.boundary)
    assert audit.cavity_count == ref.cavity_count
    return [audit.cavity_count, int(volume), [s.euler for s in audit.shells], one.canonical_hash]


def test_invalid_inputs_fail_closed(builds, tmp_path):
    good, absent = _from_boxes(CUBE), tmp_path / "absent.so"
    v, f = good.vertices, good.faces
    bad = [mnk.Mesh(((x, 0, 0), *v[1:]), f) for x in (float("nan"), float("inf"))]
    bad += [mnk.Mesh(v, (face, *f[1:])) for face in ((0, 1, 2, 3), (0, 1, 8), (0, 1, -1))]
    calls = [(mesh, 1, absent) for mesh in bad] + [(good, n, absent) for n in (0, 65)]
    for mesh, threads, path in [*calls, (mnk.Mesh(v, f[1:]), 1, builds[0][0])]:
        with pytest.raises(ValueError):
            mnk.compute_minkowski_v4(good, mesh, threads=threads, library_path=path)
    for denom in (0, -1):
        with pytest.raises(ValueError, match="positive"):
            mnk.mesh_to_scaled_int64(good, denom)
    assert mnk.__version__ == "0.1.0"
    assert {"Mesh", "run_cgal", "v4_engine", *mnk.v4_engine.__all__} <= set(mnk.__all__)


def test_catalog_matches_oracle(builds):
    families, regimes = set(), {}
    for pair in mnk.build_fixture_catalog():
        families.add(pair.family)
        regimes[pair.cavity_regime] = solve(builds[0][0], pair.parts_a, pair.parts_b, pair.a, pair.b)[:2]
    assert families >= set("l_bracket star fork peg_in_hole clutch grate face_contact edge_contact".split())
    kind = mnk.CavityRegime
    assert [regimes[k] for k in (kind.SMALLER, kind.EXACT_FIT, kind.LARGER)] == [[1, 1664], [0, 4096], [0, 4913]]


def test_builds_and_higher_genus(builds, tmp_path):
    (libs, job, before), witness = builds, tmp_path / "witness.jsonl"
    assert job.wait() == 0
    assert "warning" not in (libs[1].parent / "build.log").read_text()
    assert sorted(NATIVE.iterdir()) == before
    for lib in libs:
        linked = subprocess.run(["ldd", lib], capture_output=True, text=True, check=True).stdout
        assert not [name for name in ("gmp", "mpfr", "CGAL", "boost") if name in linked]
        info = mnk.v4_abi_info(lib)
        assert (info["abi_version"], info.pop("library_path")) == (1, str(lib))
        vertices, faces, denom = mnk.mesh_to_scaled_int64(_from_boxes(BENT), 6)
        sums = [solve(lib, a, b) for a in (RING, TWO_BORE) for b in (CUBE, BENT)]
        assert [s[2] for s in sums] == [[0], [0], [-2], [-2]]
        with witness.open("a") as out:
            print(json.dumps([info, vertices.tolist(), faces.tolist(), denom, sums]), file=out)
    assert len(set(witness.read_text().splitlines())) == 1
