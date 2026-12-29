"""The native engine behind the C ABI: exact, closed, deterministic, and free of warnings."""

import json
import platform
import re
import subprocess

import pytest

import exact_minkowski3d as mnk
from exact_minkowski3d.fixture_catalog import _from_boxes, build_invalid_mesh_fixtures

ENGINE = mnk.v4_engine
NATIVE, LEVEL = ENGINE.NATIVE_DIR, 1
CABI = NATIVE / "ixapta_minkowski3_cabi.cpp"
STRICT = ["-Wall", "-Wextra", "-Werror"]
SIMD = platform.machine().lower() in ("x86_64", "amd64")


def boxes(*rows):
    return tuple(mnk.Box(r[:3], r[3:]) for r in rows)


CUBE, BENT = boxes((0, 0, 0, 1, 1, 1)), boxes((0, 0, 0, 2, 1, 1), (0, 1, 0, 1, 2, 1))
RING = boxes((0, 0, 0, 12, 3, 4), (0, 9, 0, 12, 12, 4), (0, 3, 0, 3, 9, 4), (9, 3, 0, 12, 9, 4))
TWO_BORE = RING + boxes((12, 0, 0, 20, 3, 4), (12, 9, 0, 20, 12, 4), (17, 3, 0, 20, 9, 4))
# Cutters hide the inside of a patch, and loops of a patch touch at a vertex.
HIDDEN = (boxes((0, 1, 0, 1, 2, 2), (1, 0, 0, 2, 2, 2)), boxes((0, 0, 0, 2, 3, 1), (1, 0, 1, 3, 1, 2)))
SADDLE = (boxes((0, 0, 0, 2, 3, 2), (0, 1, 2, 2, 3, 3), (0, 1, 1, 3, 2, 2)), boxes((2, 1, 0, 3, 3, 3)))
# Tetrahedra of A and B: patches, or an edge and a diagonal, share both ends, or a facet has a slit.
TOUCHING = """010 110 120 121 111 212 211 222|000 001 101 111 100 210 110 211
210 221 211 321 000 010 011 111|000 001 101 111
100 101 201 211 010 110 120 121 110 120 121 221|000 010 011 111 100 200 210 211"""


def start_builds(root):
    """Strict CMake builds without and with AVX2, and a strict compilation of the C header."""
    jobs = [["cc", "-x", "c", "-std=c11", *STRICT, "-fsyntax-only", NATIVE / "ixapta_minkowski3_cabi.h"]]
    for name in ("OFF", "ON")[: 1 + SIMD]:
        flags = f"-DIXAPTA_MNK3_ENABLE_AVX2={name} -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE=-O{LEVEL - 1}"
        flags += f" -DCMAKE_CXX_EXTENSIONS=OFF -DCMAKE_CXX_FLAGS='{' '.join(STRICT)}'"
        build = f"cmake --build '{root / name}' --target ixapta_minkowski3"
        jobs.append(["sh", "-c", f"cmake -S '{NATIVE}' -B '{root / name}' {flags} && {build}"])
    return [subprocess.Popen(job, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for job in jobs]


def same(a, b, one, lib, threads):
    two = mnk.compute_minkowski_v4(a, b, threads=threads, library_path=lib)
    assert two.canonical_hash == one.canonical_hash
    assert (two.vertices.tobytes(), two.faces.tobytes()) == (one.vertices.tobytes(), one.faces.tobytes())


def test_exact_parity_topology_and_determinism(tmp_path):
    running, solved = start_builds(tmp_path), []
    direct = mnk.build_v4_library(opt_level=LEVEL)

    def solve(parts_a, parts_b):
        a, b = _from_boxes(parts_a), _from_boxes(parts_b)
        mesh, one = mnk.compute_minkowski_v4_mesh(a, b, library_path=direct)
        solved.append((a, b, one))
        for threads in (2, 4, 8):
            same(a, b, one, direct, threads)
        ref, audit = mnk.box_union_reference(parts_a, parts_b), mnk.audit_watertight_mesh(mesh)
        volume = mnk.exact_signed_volume(mesh)
        assert audit.status == mnk.MeshStatus.VALID and one.total_ms > 0
        assert abs(volume - ref.volume) <= 1e-14 * ref.volume
        assert mnk.compare_surfaces_exact(mesh, ref.boundary) and audit.cavity_count == ref.cavity_count
        return [audit.cavity_count, int(volume), [s.euler for s in audit.shells], f"{one.canonical_hash:016x}"]

    pairs = [p for p in mnk.build_fixture_catalog() if len(p.a.faces) <= 200]
    seen = {str(p.cavity_regime or p.family): solve(p.parts_a, p.parts_b) for p in pairs}
    regimes = [seen[str(mnk.CavityRegime[k])][:2] for k in ("SMALLER", "EXACT_FIT", "LARGER")]
    assert regimes == [[1, 1664], [0, 4096], [0, 4913]]
    genus = [solve(a, b) for a in (RING, TWO_BORE) for b in (CUBE, BENT)]
    assert [g[2] for g in genus] == [[0], [0], [-2], [-2]]
    result = {"catalog": seen, "genus": genus, "special": [solve(*pair) for pair in (HIDDEN, SADDLE)]}
    (tmp_path / "witness.json").write_text(json.dumps(result))
    for row in TOUCHING.split("\n"):
        points = [[tuple(map(int, p)) for p in part.split()] for part in row.split("|")]
        a, b = (mnk.Mesh(p, [(i ^ 1, i ^ 2, i ^ 3) for i in range(len(p))]) for p in points)
        mesh, one = mnk.compute_minkowski_v4_mesh(a, b, library_path=direct)
        assert mnk.audit_watertight_mesh(mesh).status == mnk.MeshStatus.VALID
        solved.append((a, b, one))

    logs = [job.communicate()[0] for job in running]
    assert not any(job.returncode for job in running) and "warning" not in "".join(logs), logs
    libs = sorted(tmp_path.glob("*/libixapta_minkowski3.so"))
    assert [bool(mnk.v4_abi_info(lib)["avx2"]) for lib in libs] == [False, True][: 1 + SIMD]
    for lib in libs:
        for case in solved:
            same(*case, lib, 1)
    linked = subprocess.run(["ldd", direct, *libs], capture_output=True, text=True, check=True).stdout
    assert "libc" in linked and not re.search("gmp|mpfr|cgal|boost", linked, re.IGNORECASE)


def test_open_inverted_and_degenerate_meshes_fail_closed():
    good, lib = _from_boxes(CUBE), mnk.build_v4_library(opt_level=LEVEL)
    for mesh in [f.mesh for f in build_invalid_mesh_fixtures()] + [mnk.Mesh(good.vertices, good.faces[1:])]:
        for pair in ((mesh, good), (good, mesh)):
            with pytest.raises(ValueError):
                mnk.compute_minkowski_v4(*pair, library_path=lib)


def test_sources_are_portable_and_keep_the_pillars():
    text = {p.name: p.read_text() for p in [CABI, *NATIVE.glob("minkowski3_w4_*.hpp")]}
    assert set(text) <= {CABI.name, *ENGINE._REQUIRED_V4_HEADERS}
    for name, code in text.items():
        assert "#include <utility>" in code or not re.search(r"std::(exchange|move|pair|swap)\b", code), name
        for head in re.findall(r"^(?:template|static|inline)\b[^;{]*\{", code, re.MULTILINE):
            assert not re.search(r"[(,]\s*(const\s+)?auto\b", head), (name, head)
    everything = "".join(text.values())
    for word in ("struct alignas(64) SegHot", "vmask", "bool solids_overlap_interior(", "class ThreadPool", "longest_first(",
                 "__int128", "orient2d_fast(", "intersect_2d_exact_fast(", "v_pinned"):
        assert word in everything, word
