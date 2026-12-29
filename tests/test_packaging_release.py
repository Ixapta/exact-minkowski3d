"""Exercise the C ABI, the offline wheel and the installed engine together."""

import csv
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from base64 import urlsafe_b64encode
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from email import message_from_bytes
from hashlib import sha256
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

import numpy
import pytest

from exact_minkowski3d import (
    Box, Mesh, MeshStatus, ReturnMeshPolicy, audit_watertight_mesh,
    build_v4_library, compare_surfaces_exact, compute_minkowski_v4, exact_signed_volume,
    mesh_to_scaled_int64, minkowski_sum_3,
)

ROOT = Path(__file__).resolve().parents[1]
V4 = ROOT / "native" / "v4"
PACKAGE = "exact_minkowski3d"
SEED = 80421
CUBE = Box((0, 0, 0), (1, 1, 1)).mesh()


def isolated_runner(tmp_path):
    home, cache = tmp_path / "home", tmp_path / "cache"
    home.mkdir()
    cache.mkdir()
    # Start with only the executable search path, excluding PYTHONPATH and PYTHONHOME.
    env = dict(
        PATH=os.environ.get("PATH", os.defpath), HOME=str(home), TMPDIR=str(tmp_path),
        XDG_CACHE_HOME=str(cache), PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="",
        PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_CONFIG_FILE=os.devnull,
        ASAN_OPTIONS="detect_leaks=0:halt_on_error=1",
        UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1",
    )

    def run(argv, *, cwd=tmp_path, expected=0, timeout=42):
        proc = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        log = proc.stdout + "\n" + proc.stderr
        assert proc.returncode == expected, (argv, log)
        findings = r"AddressSanitizer|UndefinedBehaviorSanitizer|runtime error|ASan:|UBSan:"
        assert not re.search(findings, log, re.I), log
        return proc.stderr if expected else proc.stdout

    return run


PROBE = r"""
#include <inttypes.h>
#include <math.h>
#include <stdio.h>

/* Require failure to clear an already populated output slot. */
static int invalid(ixapta_mnk3_mesh_in_t input, ixapta_mnk3_config_t config,
                   ixapta_mnk3_result_t *live) {
    ixapta_mnk3_result_t *out = live;
    int code = ixapta_mnk3_compute(&input, &cube, &config, &out);
    if (out) {
        if (code == IXAPTA_MNK3_OK && out != live) ixapta_mnk3_release(out);
        return -1;
    }
    return code;
}

static int inspect(ixapta_mnk3_result_t *handle, ixapta_mnk3_config_t config) {
    ixapta_mnk3_view_t v = {.struct_size = sizeof v, .version = IXAPTA_MNK3_ABI_VERSION};
    if (ixapta_mnk3_view(handle, &v) != IXAPTA_MNK3_OK || !v.num_verts || !v.num_tris ||
        !v.verts_xyz || !v.tris_abc) return 3;
    double lo[3], hi[3], six_volume = 0;
    for (int j = 0; j < 3; ++j) {
        lo[j] = INFINITY;
        hi[j] = -INFINITY;
        for (size_t i = 0; i < v.num_verts; ++i) {
            double x = v.verts_xyz[3*i+j];
            if (!isfinite(x)) return 4;
            if (x < lo[j]) lo[j] = x;
            if (x > hi[j]) hi[j] = x;
        }
        if (lo[j] != 0 || hi[j] != 2) return 5;
    }
    for (size_t i = 0; i < v.num_tris; ++i) {
        const double *p[3];
        for (int j = 0; j < 3; ++j) {
            int32_t index = v.tris_abc[3*i+j];
            if (index < 0 || (size_t)index >= v.num_verts) return 6;
            p[j] = v.verts_xyz + 3*(size_t)index;
        }
        for (int j = 0; j < 3; ++j) {
            int k = (j+1)%3, l = (j+2)%3;
            six_volume += p[0][j] * (p[1][k]*p[2][l] - p[1][l]*p[2][k]);
        }
    }
    if (six_volume != 48) return 7;

    ixapta_mnk3_mesh_in_t empty = cube;
    empty.num_tris = 0;
    int triangles = invalid(empty, config, handle);
    config.num_threads = 0;
    int threads = invalid(cube, config, handle);
    config.num_threads = 1;
    config.version++;
    int version = invalid(cube, config, handle);
    if (triangles != IXAPTA_MNK3_ERR_INVALID_ARGS || threads != IXAPTA_MNK3_ERR_INVALID_ARGS ||
        version != IXAPTA_MNK3_ERR_BAD_VERSION) return 8;
    printf("{\"abi_version\":%u,\"canonical_hash\":%" PRIu64 ",\"vertices\":%zu,"
           "\"triangles\":%zu,\"bounds\":[[%g,%g,%g],[%g,%g,%g]],\"volume\":%g,"
           "\"zero_triangles\":%d,\"zero_threads\":%d,\"bad_version\":%d}\n",
           ixapta_mnk3_abi_version(), v.canonical_hash, v.num_verts, v.num_tris,
           lo[0],lo[1],lo[2],hi[0],hi[1],hi[2],six_volume/6, triangles, threads, version);
    return 0;
}

int main(void) {
    if (ixapta_mnk3_abi_version() != IXAPTA_MNK3_ABI_VERSION || IXAPTA_MNK3_ABI_VERSION != 1) return 1;
    ixapta_mnk3_config_t config = {sizeof config, IXAPTA_MNK3_ABI_VERSION, 1};
    ixapta_mnk3_result_t *handle = NULL;
    if (ixapta_mnk3_compute(&cube, &cube, &config, &handle) != IXAPTA_MNK3_OK || !handle) return 2;
    int code = inspect(handle, config);
    ixapta_mnk3_release(handle);
    return code;
}
"""


def sanitize(tmp_path, run, arrays):
    vertices, faces, denom = arrays
    source, obj, exe = (tmp_path / name for name in ("probe.c", "probe.o", "probe"))
    source.write_text(f"""
#include "ixapta_minkowski3_cabi.h"
static const int64_t xyz[] = {{{','.join(map(str, vertices.flat))}}};
static const int32_t abc[] = {{{','.join(map(str, faces.flat))}}};
static const ixapta_mnk3_mesh_in_t cube = {{
    sizeof cube, IXAPTA_MNK3_ABI_VERSION, {denom}, {len(vertices)}, xyz, {len(faces)}, abc
}};
""" + PROBE, encoding="utf-8")
    flags = ["-O2", "-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-fno-pie"]
    run(["gcc", "-std=c11", *flags, "-I", V4, "-c", source, "-o", obj])
    # Keep the large C++ unit within budget by emitting ASan calls in place of
    # inline checks and omitting recovery paths. Both runtimes halt on error.
    run(["g++", "-std=c++20", *flags, "-no-pie", "-ffp-contract=off", "-pthread",
         "-I", V4, V4 / "ixapta_minkowski3_cabi.cpp", obj, "-o", exe,
         "-fno-sanitize-recover=all", "--param=asan-instrumentation-with-call-threshold=0"])
    binary = exe.read_bytes()
    assert b"__asan_init" in binary and b"__ubsan_handle_" in binary
    record = json.loads(run([exe], timeout=10))
    assert record["abi_version"] == 1 and record["volume"] == 8
    assert record["bounds"] == [[0, 0, 0], [2, 2, 2]]
    assert [record[k] for k in ("zero_triangles", "zero_threads", "bad_version")] == [1, 1, 2]
    return record


# Exercise setup.py's build command with a real source copy and pip's bundled builder.
BUILD = r"""
import runpy
import shutil
import sys
import tomllib
from pathlib import Path

from pip._vendor.distlib.wheel import Wheel

root = Path(sys.argv[1])
project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
setup = runpy.run_path(str(root / "setup.py"))
package = project["name"].replace("-", "_")
stage = Path.cwd().parent / "purelib"
modules = list((root / "src" / package).glob("*.py"))
assert len(modules) == 10

class CopyModules:
    build_lib = stage

    def run(self):
        (stage / package).mkdir(parents=True)
        for source in modules:
            shutil.copyfile(source, stage / package / source.name)

    def get_outputs(self, include_bytecode=1):
        return [str(stage / package / p.name) for p in modules]

command = setup["make_build_py_class"](CopyModules)()
command.run()
files = sorted(str(p) for p in stage.rglob("*") if p.is_file())
assert len(files) == 22 and sorted(command.get_outputs(include_bytecode=0)) == files

info = stage / f"{package}-{project['version']}.dist-info"
info.mkdir()
headers = [
    "Metadata-Version: 2.1",
    f"Name: {project['name']}",
    f"Version: {project['version']}",
    f"Requires-Python: {project['requires-python']}",
    f"License: {project['license']}",
    *(f"Requires-Dist: {dep}" for dep in project["dependencies"]),
]
(info / "METADATA").write_text("\n".join(headers) + "\n", encoding="utf-8")
shutil.copyfile(root / "LICENSE", info / "LICENSE")
wheel = Wheel("exact_minkowski3d-0.1.0-py3-none-any.whl")
wheel.build({"purelib": str(stage)}, tags={"pyver": ["py3"], "abi": ["none"], "arch": ["any"]},
            wheel_version=(1, 0))
wheel.verify()
"""


def verify_wheel(path):
    assert path.name == f"{PACKAGE}-0.1.0-py3-none-any.whl"
    modules = {f"{PACKAGE}/{p.name}": p for p in (ROOT / "src" / PACKAGE).glob("*.py")}
    native = {f"{PACKAGE}/_native/v4/{p.name}": p for p in V4.iterdir()
              if p.suffix in {".h", ".hpp", ".cpp"} or p.name == "CMakeLists.txt"}
    assert (len(modules), len(native)) == (10, 12)
    info = f"{PACKAGE}-0.1.0.dist-info/"
    sources = {**modules, **native, info + "LICENSE": ROOT / "LICENSE"}
    with ZipFile(path) as archive:
        names = archive.namelist()
        record = info + "RECORD"
        assert sorted(names) == sorted([*sources, info + "METADATA", info + "WHEEL", record])
        for name, source in sources.items():
            assert archive.read(name) == source.read_bytes(), name

        pkg_info = message_from_bytes(archive.read(info + "METADATA"))
        assert not pkg_info.defects
        for key, value in {
            "Metadata-Version": "2.1",
            "Name": "exact-minkowski3d", "Version": "0.1.0",
            "License": "MIT", "Requires-Python": ">=3.12", "Requires-Dist": "numpy>=2.0",
        }.items():
            assert pkg_info.get_all(key) == [value]
        tags = message_from_bytes(archive.read(info + "WHEEL"))
        assert not tags.defects and tags.get_all("Tag") == ["py3-none-any"]
        assert tags.get_all("Wheel-Version") == ["1.0"] and tags.get_all("Root-Is-Purelib") == ["true"]

        rows = csv.reader(StringIO(archive.read(record).decode("utf-8"), newline=""), strict=True)
        expected = [[record, "", ""]]
        for name in set(names) - {record}:
            data = archive.read(name)
            digest = urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
            expected.append([name, "sha256=" + digest, str(len(data))])
        assert sorted(rows) == sorted(expected)
    return dict(filename=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
                members=len(names), modules=len(modules), native=len(native),
                version=pkg_info["Version"], requirement=pkg_info["Requires-Dist"])


SMOKE = r"""
import json
import sysconfig
from hashlib import sha256
from pathlib import Path

import exact_minkowski3d as mnk
from exact_minkowski3d import v4_engine

root = Path.cwd()
purelib = Path(sysconfig.get_path("purelib")).resolve()
assert purelib.is_relative_to(root / "env")
package = purelib / mnk.__name__
origin = Path(mnk.__file__).resolve()
engine = Path(v4_engine.__file__).resolve()
assert origin == package / "__init__.py" and engine == package / "v4_engine.py"
assert mnk.__version__ == "0.1.0"
native = v4_engine.NATIVE_DIR.resolve()
assert native == package / "_native" / "v4"
assert not list(root.rglob("libixapta_minkowski3.so"))
lib = v4_engine.build_v4_library(opt_level=0).resolve(strict=True)
assert lib.is_relative_to(root)
abi = v4_engine.v4_abi_info(library_path=lib)
assert abi["abi_version"] == 1 and abi["library_path"] == str(lib)
cube = mnk.Box((0, 0, 0), (1, 1, 1)).mesh()
mesh = mnk.minkowski_sum_3(cube, cube, library_path=lib)
status = mnk.audit_watertight_mesh(mesh).status
volume = mnk.exact_signed_volume(mesh)
assert status is mnk.MeshStatus.VALID and volume == 8
assert mnk.compare_surfaces_exact(mesh, mnk.Box((0, 0, 0), (2, 2, 2)).mesh())
print(json.dumps(dict(abi, origin=str(origin), engine=str(engine), native=str(native),
                      library_sha256=sha256(lib.read_bytes()).hexdigest(),
                      version=mnk.__version__, status=status, volume=int(volume),
                      vertices=len(mesh.vertices), triangles=len(mesh.faces))))
"""


def install_and_smoke(tmp_path, run):
    env = tmp_path / "env"
    run([sys.executable, "-I", "-B", "-m", "venv", "--without-pip", str(env)])
    python = [env / "bin" / "python", "-I", "-B"]
    run([*python, "-m", "ensurepip", "--default-pip"])
    output = tmp_path / "wheels"
    output.mkdir()
    build = tmp_path / "build.py"
    build.write_text(BUILD, encoding="utf-8")
    run([*python, build, ROOT], cwd=output)
    wheel, = output.glob("*.whl")
    verified = verify_wheel(wheel)

    location = run([*python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"])
    purelib = Path(location.strip()).resolve(strict=True)
    assert purelib.is_relative_to(env)
    site = Path(sysconfig.get_path("purelib"))
    for name in ("numpy", "numpy.libs", f"numpy-{numpy.__version__}.dist-info"):
        shutil.copytree(site / name, purelib / name, ignore=shutil.ignore_patterns("__pycache__"))
    error = run([*python, "-c", f"import {PACKAGE}"], expected=1)
    assert error.splitlines()[-1] == f"ModuleNotFoundError: No module named '{PACKAGE}'"
    run([*python, "-m", "pip", "--isolated", "--disable-pip-version-check", "--no-cache-dir",
         "install", "--no-build-isolation", "--no-index", "--no-deps", "--no-compile", str(wheel)])
    native = purelib / PACKAGE / "_native" / "v4"
    files = list(native.iterdir())
    assert len(files) == verified["native"]
    for path in files:
        assert path.resolve().parent == native and path.read_bytes() == (V4 / path.name).read_bytes()
    smoke = json.loads(run([*python, "-c", SMOKE]))
    assert Path(smoke["native"]) == native
    assert Path(smoke["library_path"]).resolve().is_relative_to(tmp_path)
    return verified, smoke


def random_box(rng):
    lower = tuple(rng.randint(-8, 8) for _ in range(3))
    return Box(lower, tuple(start + rng.randint(1, 4) for start in lower))


def invalid_meshes(box):
    x, y, z = box.lower
    u, v, _ = box.upper
    corners = ((x, y, z), (u, y, z), (u, v, z), (x, v, z))
    # A closed tetrahedral surface flattened onto a rectangle. No face is collinear.
    flat = Mesh(corners, ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)))
    assert exact_signed_volume(flat) == 0
    yield "coplanar", flat, MeshStatus.INVERTED_ORIENTATION
    line = tuple((x + i, y, z) for i in range(3))
    yield "collinear", Mesh(line, ((0, 1, 2),)), MeshStatus.DEGENERATE_FACE
    yield "repeated", Mesh(corners[:3], ((0, 1, 1),)), MeshStatus.DEGENERATE_FACE
    yield "empty", Mesh((), ()), MeshStatus.OPEN_BOUNDARY


def check_pair(a, b, operands, lib):
    lower = tuple(x + y for x, y in zip(a.lower, b.lower))
    upper = tuple(x + y for x, y in zip(a.upper, b.upper))
    expected = Box(lower, upper).mesh()
    volume = math.prod(hi - lo for lo, hi in zip(lower, upper))
    one, two = (compute_minkowski_v4(*operands, threads=t, library_path=lib) for t in (1, 2))
    assert one.library_path == two.library_path == lib
    assert (one.threads, two.threads) == (1, 2)
    assert one.canonical_hash == two.canonical_hash
    assert one.vertices.tobytes() == two.vertices.tobytes()
    assert one.faces.tobytes() == two.faces.tobytes()
    mesh = one.to_exact_mesh()
    audit = audit_watertight_mesh(mesh)
    assert audit.status is MeshStatus.VALID
    assert len(audit.shells) == 1 and audit.shells[0].euler == 2
    assert audit.cavity_count == 0
    actual = exact_signed_volume(mesh)
    assert actual == volume and compare_surfaces_exact(mesh, expected)
    result = dict(canonical_hash=one.canonical_hash, volume=int(actual), status=audit.status.value,
                  euler=audit.shells[0].euler, cavities=audit.cavity_count,
                  threads=[one.threads, two.threads])
    return result, one.vertices.tobytes().hex(), one.faces.tobytes().hex()


def replay(lib):
    rng = random.Random(SEED)
    cases, rejections = Counter(), Counter()
    rounds, sums, statuses = [], [], {}
    for _ in range(8):
        a, b = random_box(rng), random_box(rng)
        operands = a.mesh(), b.mesh()
        for mesh in operands:
            assert audit_watertight_mesh(mesh).status is MeshStatus.VALID
        result, vertices, faces = check_pair(a, b, operands, lib)
        sums.append(result)
        invalid = {}
        for family, mesh, expected in invalid_meshes(a):
            status = audit_watertight_mesh(mesh).status
            assert status is expected, family
            statuses[family] = status.value
            cases[family] += 1
            errors = []
            for pair in ((mesh, CUBE), (CUBE, mesh)):
                with pytest.raises(ValueError) as caught:
                    compute_minkowski_v4(*pair, library_path=lib)
                assert caught.type is ValueError
                errors.append((caught.type.__name__, str(caught.value)))
                rejections[family] += 1
            invalid[family] = mesh, status.value, errors
        rounds.append((operands, result, vertices, faces, invalid))
    families = ("coplanar", "collinear", "repeated", "empty")
    assert cases == dict.fromkeys(families, 8)
    assert rejections == dict.fromkeys(families, 16)
    serialized = json.dumps([CUBE, rounds], default=asdict, sort_keys=True).encode()
    return serialized, dict(seed=SEED, sums=sums, statuses=statuses, cases=dict(cases),
                            rejections=dict(rejections))


def test_packaging_release(tmp_path):
    run = isolated_runner(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as pool:
        probe = pool.submit(sanitize, tmp_path, run, mesh_to_scaled_int64(CUBE))
        wheel, installed = install_and_smoke(tmp_path, run)
        installed_lib = Path(installed["library_path"])
        before = installed_lib.stat()
        # Share the child's temporary build cache for this lookup only. The
        # checkout builder must reuse the exact file built from the wheel.
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(tempfile, "tempdir", str(tmp_path))
            lib = build_v4_library(opt_level=0, native_dir=installed["native"])
        assert lib == installed_lib and os.path.samestat(before, lib.stat())
        assert sha256(lib.read_bytes()).hexdigest() == installed["library_sha256"]

        first, geometry = replay(lib)
        second, repeated = replay(lib)
        assert first == second and geometry == repeated
        geometry["replay_sha256"] = sha256(first).hexdigest()
        native = probe.result()

    cube_sum = minkowski_sum_3(CUBE, CUBE, library_path=lib, return_policy=ReturnMeshPolicy.EXACT_MESH)
    assert native["canonical_hash"] == cube_sum.canonical_hash
    assert native["vertices"] == installed["vertices"] == cube_sum.num_vertices > 0
    assert native["triangles"] == installed["triangles"] == cube_sum.num_faces > 0
    assert native["volume"] == installed["volume"] == cube_sum.signed_volume == 8

    witness = dict(sanitizer=native, wheel=wheel, installed=installed, geometry=geometry)
    assert not (tmp_path / "packaging_release_witness.json").exists()
    (tmp_path / "packaging_release_witness.json").write_text(json.dumps(witness, sort_keys=True), encoding="utf-8")
    saved = json.loads((tmp_path / "packaging_release_witness.json").read_text(encoding="utf-8"))
    assert saved == witness and all(saved.values())
    assert len(saved["geometry"]["sums"]) == 8
    assert sum(saved["geometry"]["cases"].values()) == 32
    assert sum(saved["geometry"]["rejections"].values()) == 64
    assert saved["geometry"]["replay_sha256"] == sha256(second).hexdigest()
