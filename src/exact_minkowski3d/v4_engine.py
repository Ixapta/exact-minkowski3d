"""Bridge to the exact C++20 Minkowski sum engine."""

import ctypes as ct
import hashlib
import math
import os
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from pathlib import Path

import numpy as np

from .exact_mesh import Mesh

__all__ = [
    "V4BuildSystem", "V4Config", "V4MinkowskiResult", "V4Status", "build_v4_library",
    "compute_minkowski_v4", "compute_minkowski_v4_mesh", "mesh_to_scaled_int64", "v4_abi_info",
]
ABI_VERSION = 1
_NATIVE_SENTINEL = "ixapta_minkowski3_cabi.cpp"
_REQUIRED_V4_HEADERS = (
    "ixapta_minkowski3_cabi.h", "minkowski3_w4_arith.hpp", "minkowski3_w4_core.hpp",
    "minkowski3_w4_solid.hpp", "minkowski3_w4_poly2d.hpp",
    "minkowski3_w4_arr2d.hpp", "minkowski3_w4_pred3d.hpp",
    "minkowski3_w4_oracle.hpp", "minkowski3_w4_phase12.hpp",
    "minkowski3_w4_phase34.hpp",
)
FLAGS = "-std=c++20 -Wall -Wextra -fPIC -shared -ffp-contract=off -pthread".split()
V4BuildSystem = StrEnum("V4BuildSystem", ["DIRECT_CXX", "CMAKE"])
V4Status = StrEnum("V4Status", ["OK", "INVALID_ARGS", "BAD_VERSION", "RUNTIME"])


def _resolve_native_dir(module_file: Path | str | None = None) -> Path:
    """The sources of the checkout around the module, or else those packaged with it."""
    origin = Path(module_file or __file__).resolve()
    if len(origin.parents) > 2:
        checkout = origin.parents[2] / "native" / "v4"
        if (checkout / _NATIVE_SENTINEL).is_file():
            return checkout
    return origin.parent / "_native" / "v4"


NATIVE_DIR = _resolve_native_dir()


@dataclass(frozen=True)
class V4Config:
    threads: int = 1

    def __post_init__(self):
        if self.threads not in range(1, 65):
            raise ValueError("threads must be in 1..64")


@dataclass(frozen=True)
class V4MinkowskiResult:
    vertices: np.ndarray
    faces: np.ndarray
    canonical_hash: int
    total_ms: float
    threads: int
    library_path: Path

    def to_exact_mesh(self) -> Mesh:
        points = tuple(tuple(map(Fraction, p)) for p in self.vertices.tolist())
        return Mesh(points, tuple(map(tuple, self.faces.tolist())))


def build_v4_library(build_system=V4BuildSystem.DIRECT_CXX, opt_level=2, native_dir=None) -> Path:
    """Build in the temporary directory, or reuse an equal build."""
    system = V4BuildSystem(build_system)
    source = Path(native_dir) if native_dir is not None else _resolve_native_dir()
    for name in _REQUIRED_V4_HEADERS:
        if not (source / name).is_file():
            raise FileNotFoundError(f"missing native header: {name}")
    level, cpu = f"-O{int(opt_level)}", Path("/proc/cpuinfo")
    avx2 = cpu.exists() and "avx2" in cpu.read_text()
    contents = [p.read_bytes() for p in sorted(source.iterdir()) if p.is_file()]
    key = [system, level, avx2, os.getuid(), *contents]
    digest = hashlib.sha256(repr(key).encode()).hexdigest()
    target = Path(tempfile.gettempdir(), f"ixapta_mnk3_v4_{digest}")
    target.mkdir(mode=0o700, exist_ok=True)
    if target.stat().st_uid != os.getuid():
        raise PermissionError(target)
    library = target / "libixapta_minkowski3.so"
    if library.exists():
        return library
    with tempfile.TemporaryDirectory(dir=target) as work:
        built = Path(work, library.name)
        steps = [["c++", level, *FLAGS, *["-mavx2"] * avx2, source / "ixapta_minkowski3_cabi.cpp", "-o", built]]
        if system is V4BuildSystem.CMAKE:
            steps = [["cmake", "-S", source, "-B", work, f"-DCMAKE_CXX_FLAGS_RELEASE={level}",
                      f"-DIXAPTA_MNK3_ENABLE_AVX2={avx2}"], ["cmake", "--build", work]]
        for step in steps:
            subprocess.run(step, stdout=subprocess.DEVNULL, check=True)
        built.replace(library)
    return library


def _load(path):
    path = Path(path or build_v4_library()).resolve()
    lib = ct.CDLL(str(path))
    if lib.ixapta_mnk3_abi_version() != ABI_VERSION:
        raise RuntimeError(f"unsupported ABI version in {path}")
    return lib, path


def v4_abi_info(library_path=None) -> dict:
    lib, path = _load(library_path)
    return {"abi_version": ABI_VERSION, "avx2": lib.ixapta_mnk3_has_avx2() == 1, "library_path": str(path)}


def mesh_to_scaled_int64(mesh: Mesh, denom=None) -> tuple[np.ndarray, np.ndarray, int]:
    """Exact integer vertices over denom, by default the least one, and faces."""
    points, faces = mesh.vertices, mesh.faces
    if {len(p) for p in points} != {3} or {len(f) for f in faces} != {3}:
        raise ValueError("need coordinate triples and triangles")
    flat = [x for p in points for x in p]
    if not all(map(math.isfinite, flat)):
        raise ValueError("coordinates must be finite")
    if not all(i in range(len(points)) for f in faces for i in f):
        raise ValueError("face index out of range")
    if denom is None:
        denom = math.lcm(*(Fraction(x).denominator for x in flat))
    if denom <= 0:
        raise ValueError("denom must be positive")
    scaled = [Fraction(x) * denom for x in flat]
    if any(x.denominator != 1 for x in scaled):
        raise ValueError("denom does not clear the coordinates")
    if max(denom, *map(abs, scaled)) >= 2**63:
        raise ValueError("coordinates exceed int64")
    return np.array([*map(int, scaled)], np.int64).reshape(-1, 3), np.array(faces, np.int32), denom


def _pack(layout, *fields):
    return struct.pack("II" + layout, struct.calcsize("II" + layout), ABI_VERSION, *fields)


def compute_minkowski_v4(mesh_a, mesh_b, *, threads=1, library_path=None) -> V4MinkowskiResult:
    config = _pack("i", V4Config(threads).threads)
    arrays = [mesh_to_scaled_int64(m) for m in (mesh_a, mesh_b)]
    a, b = (_pack("qNPNP", d, len(v), v.ctypes.data, len(f), f.ctypes.data) for v, f, d in arrays)
    (lib, path), handle = _load(library_path), ct.c_void_p()
    view = ct.create_string_buffer(_pack("NPNPQd", *[0] * 6))
    try:
        code = lib.ixapta_mnk3_compute(a, b, config, ct.byref(handle)) or lib.ixapta_mnk3_view(handle, view)
        status = list(V4Status)[code]
        if status is V4Status.INVALID_ARGS:
            raise ValueError("mesh is not closed and outward-oriented")
        if status is not V4Status.OK:
            raise RuntimeError(f"native engine: {status}")
        num_v, v, num_f, f, digest, ms = struct.unpack_from("8xNPNPQd", view)
        vertices = np.frombuffer(ct.string_at(v, 24 * num_v)).reshape(-1, 3)
        faces = np.frombuffer(ct.string_at(f, 12 * num_f), np.int32).reshape(-1, 3)
    finally:
        lib.ixapta_mnk3_release(handle)
    return V4MinkowskiResult(vertices, faces, digest, ms, threads, path)


def compute_minkowski_v4_mesh(mesh_a, mesh_b, *, threads=1, library_path=None) -> tuple[Mesh, V4MinkowskiResult]:
    result = compute_minkowski_v4(mesh_a, mesh_b, threads=threads, library_path=library_path)
    return result.to_exact_mesh(), result
