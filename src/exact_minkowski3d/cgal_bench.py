"""Export, execute, and adjudicate a CGAL 6.3 Minkowski benchmark."""

import json
import re
import subprocess
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from hashlib import sha256
from math import isqrt, lcm
from pathlib import Path
from tempfile import TemporaryDirectory

from .exact_mesh import (
    Mesh, MeshStatus, audit_watertight_mesh, compare_surfaces_exact,
    exact_area_signature, exact_signed_volume,
)
from .exact_oracle import ReferenceSolid
from .fixture_catalog import FixturePair

__all__ = [
    "ProbeStatus", "ProbeResult", "RecordOrigin", "RecordStatus", "CgalRecord",
    "RecordResult", "probe_cgal", "export_cgal_bundle", "build_cgal_argv",
    "parse_cgal_record", "judge_cgal_record", "run_cgal",
]

_VERSION = "6.3"
_VERSION_NR = 1060301000


class ProbeStatus(StrEnum):
    AVAILABLE = "available"
    VERSION_MISMATCH = "version_mismatch"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class ProbeResult:
    status: ProbeStatus
    version: str | None = None
    include_root: Path | None = None


class RecordOrigin(StrEnum):
    MEASURED_CGAL = "measured_cgal"
    SYNTHETIC_TEST = "synthetic_test"


class RecordStatus(StrEnum):
    ACCEPTED = "accepted"
    VERSION_MISMATCH = "version_mismatch"
    NONZERO_EXIT = "nonzero_exit"
    NAN_TIMING = "nan_timing"
    INFINITE_TIMING = "infinite_timing"
    ZERO_TIMING = "zero_timing"
    NEGATIVE_TIMING = "negative_timing"
    DUPLICATE_FIELD = "duplicate_field"
    MISSING_FIELD = "missing_field"
    UNKNOWN_FIELD = "unknown_field"
    INVALID_SYNTAX = "invalid_syntax"
    INVALID_GEOMETRY = "invalid_geometry"
    VOLUME_MISMATCH = "volume_mismatch"
    AREA_MISMATCH = "area_mismatch"
    HAUSDORFF_MISMATCH = "hausdorff_mismatch"
    CAVITY_PARITY_MISMATCH = "cavity_parity_mismatch"
    SYNTHETIC_ORIGIN = "synthetic_origin"
    UNVERIFIED_ORIGIN = "unverified_origin"
    UNAVAILABLE = "unavailable"
    BUILD_FAILED = "build_failed"
    PROCESS_FAILED = "process_failed"


@dataclass(frozen=True)
class CgalRecord:
    origin: RecordOrigin
    version: str
    exit_code: int
    timings_ns: tuple[int, int, int]
    volume: Fraction
    boundary: Mesh
    outer_shells: int
    cavity_shells: int


@dataclass(frozen=True)
class RecordResult:
    status: RecordStatus
    record: CgalRecord | None = None
    field: str | None = None


def probe_cgal(search_root: str | Path) -> ProbeResult:
    root = Path(search_root)
    for include in (root, root / "include"):
        header = include / "CGAL" / "version.h"
        if not header.is_file():
            continue
        source = header.read_text(encoding="utf-8", errors="replace")
        version = encoded = None
        for line in source.splitlines():
            match = re.fullmatch(r'\s*#\s*define\s+CGAL_VERSION\s+"?([\w.-]+)"?\s*', line)
            number = re.fullmatch(r"\s*#\s*define\s+CGAL_VERSION_NR\s+(\d{10})\s*", line)
            if match:
                version = match[1]
            if number:
                encoded = int(number[1])
        if version is None and encoded is not None:
            digits = str(encoded)
            version = f"{int(digits[1:3])}.{int(digits[3:5])}.{digits[5]}"
        if version is not None:
            match_version = version in (_VERSION, _VERSION + ".0")
            match_number = encoded in (None, _VERSION_NR)
            status = (ProbeStatus.AVAILABLE if match_version and match_number else
                      ProbeStatus.VERSION_MISMATCH)
            return ProbeResult(status, version, include)
    return ProbeResult(ProbeStatus.UNAVAILABLE)


def _decimal(value):
    n, d = Fraction(value).as_integer_ratio()
    scale = d.bit_length() - 1
    if d != 1 << scale:
        raise ValueError("Export requires dyadic input coordinates")
    if scale == 0:
        return str(n)
    digits = str(abs(n) * 5 ** scale).zfill(scale + 1)
    return ("-" if n < 0 else "") + digits[:-scale] + "." + digits[-scale:]


def _mesh_text(mesh):
    points = [" ".join(map(_decimal, p)) for p in mesh.vertices]
    off = ["OFF", f"{len(points)} {len(mesh.faces)} 0", *points]
    off.extend("3 " + " ".join(map(str, f)) for f in mesh.faces)
    obj = ["v " + point for point in points]
    obj.extend("f " + " ".join(str(i + 1) for i in f) for f in mesh.faces)
    return "\n".join(off) + "\n", "\n".join(obj) + "\n"


def _shell_text(mesh):
    audit = audit_watertight_mesh(mesh)
    if audit.status != MeshStatus.VALID:
        raise ValueError(f"Invalid CGAL input mesh ({audit.status})")
    lines = [str(len(audit.shells))]
    for shell in sorted(audit.shells, key=lambda item: item.depth):
        faces = [mesh.faces[i] for i in shell.faces]
        indices = sorted({i for face in faces for i in face})
        remap = {i: j for j, i in enumerate(indices)}
        invert = shell.depth % 2
        lines.append(f"{invert} {len(indices)} {len(faces)}")
        for i in indices:
            point = tuple(Fraction(x) for x in mesh.vertices[i])
            denominator = lcm(*(x.denominator for x in point))
            lines.append(" ".join(str(int(x * denominator)) for x in point) + f" {denominator}")
        for a, b, c in faces:
            face = (a, c, b) if invert else (a, b, c)
            lines.append(" ".join(str(remap[v]) for v in face))
    return "\n".join(lines) + "\n"


def export_cgal_bundle(pair: FixturePair, directory: str | Path, opt_level: int = 2) -> Path:
    """Return the manifest path for a reproducible, self-contained source bundle."""
    if type(opt_level) is not int:
        raise ValueError("Expected an integer optimization level")
    if not 0 <= opt_level <= 3:
        raise ValueError("Optimization level must be in the range 0 to 3")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    flag = f"-O{opt_level}"
    files = {
        "driver.cpp": _DRIVER,
        "CMakeLists.txt": (
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(exact_minkowski LANGUAGES CXX)\n"
            "find_package(CGAL 6.3 REQUIRED)\n"
            "add_executable(cgal_minkowski driver.cpp)\n"
            "target_compile_features(cgal_minkowski PRIVATE cxx_std_17)\n"
            "target_link_libraries(cgal_minkowski PRIVATE CGAL::CGAL)\n"
            "set_target_properties(cgal_minkowski PROPERTIES "
            'RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")\n'
            f"target_compile_options(cgal_minkowski PRIVATE {flag})\n"
        ),
    }
    for name, mesh in (("a", pair.a), ("b", pair.b)):
        off, obj = _mesh_text(mesh)
        files[f"{name}.off"] = off
        files[f"{name}.obj"] = obj
        files[f"{name}.shells"] = _shell_text(mesh)
    digests = {}
    for name, content in sorted(files.items()):
        data = content.encode("ascii")
        (root / name).write_bytes(data)
        digests[name] = sha256(data).hexdigest()
    manifest = root / "manifest.json"
    manifest.write_bytes((json.dumps({"sha256": digests, "version": _VERSION},
                                     sort_keys=True, indent=2) + "\n").encode("ascii"))
    return manifest


def build_cgal_argv(bundle: str | Path, build_dir: str | Path,
                    prefix: str | Path | None = None) -> tuple[list[str], list[str], list[str]]:
    source, build = Path(bundle).absolute(), Path(build_dir).absolute()
    configure = ["cmake", "-S", str(source), "-B", str(build)]
    if prefix is not None:
        configure.append(f"-DCMAKE_PREFIX_PATH={Path(prefix).absolute()}")
    compile_argv = ["cmake", "--build", str(build), "--target", "cgal_minkowski"]
    run = [str(build / "bin" / "cgal_minkowski"),
           str(source / "a.shells"), str(source / "b.shells")]
    return configure, compile_argv, run


_UINT = r"[0-9]{1,1024}"
_INT = rf"[+-]?{_UINT}"
_RATIONAL = rf"{_INT}(?:/[1-9][0-9]{{0,1023}})?"
_POINT = rf"{_RATIONAL},{_RATIONAL},{_RATIONAL}"
_FACE = rf"{_UINT},{_UINT},{_UINT}"
_TIMINGS = ("nef_ns", "minkowski_ns", "boundary_ns")
_GRAMMAR = {
    "origin": r"measured_cgal|synthetic_test",
    "version": r"[0-9]{1,3}\.[0-9]{1,3}(?:\.[0-9]{1,3})?(?:-[\w.-]+)?",
    "exit_code": _INT,
    **{key: rf"{_INT}|[+-]?(?i:nan|inf(?:inity)?)" for key in _TIMINGS},
    "volume": _RATIONAL,
    "vertices": rf"(?:{_POINT}(?:;{_POINT})*)?",
    "faces": rf"(?:{_FACE}(?:;{_FACE})*)?",
    "outer_shells": _UINT,
    "cavity_shells": _UINT,
}
_GRAMMAR = {key: re.compile(pattern) for key, pattern in _GRAMMAR.items()}


def _rows(text, convert):
    return tuple(tuple(map(convert, row.split(","))) for row in text.split(";")) if text else ()


def parse_cgal_record(text: str) -> CgalRecord | RecordResult:
    if not isinstance(text, str):
        return RecordResult(RecordStatus.INVALID_SYNTAX)
    fields = {}
    for line in text.removesuffix("\n").split("\n") if text else ():
        match = re.fullmatch(r"([a-z][a-z_0-9]*)=([ -~]*)", line)
        if match is None:
            return RecordResult(RecordStatus.INVALID_SYNTAX)
        key, value = match.groups()
        if key in fields:
            return RecordResult(RecordStatus.DUPLICATE_FIELD, field=key)
        if key not in _GRAMMAR:
            return RecordResult(RecordStatus.UNKNOWN_FIELD, field=key)
        if not _GRAMMAR[key].fullmatch(value):
            return RecordResult(RecordStatus.INVALID_SYNTAX, field=key)
        fields[key] = value
    for key in _GRAMMAR:
        if key not in fields:
            return RecordResult(RecordStatus.MISSING_FIELD, field=key)
    version = fields["version"]
    if version not in (_VERSION, _VERSION + ".0"):
        return RecordResult(RecordStatus.VERSION_MISMATCH, field="version")
    exit_code = int(fields["exit_code"])
    if exit_code:
        return RecordResult(RecordStatus.NONZERO_EXIT, field="exit_code")
    timings = []
    for key in _TIMINGS:
        value = fields[key]
        category = value.lower().lstrip("+-")
        if category == "nan":
            return RecordResult(RecordStatus.NAN_TIMING, field=key)
        if category in ("inf", "infinity"):
            return RecordResult(RecordStatus.INFINITE_TIMING, field=key)
        ns = int(value)
        if ns == 0:
            return RecordResult(RecordStatus.ZERO_TIMING, field=key)
        if ns < 0:
            return RecordResult(RecordStatus.NEGATIVE_TIMING, field=key)
        timings.append(ns)
    return CgalRecord(
        RecordOrigin(fields["origin"]), version, exit_code, tuple(timings),
        Fraction(fields["volume"]),
        Mesh(_rows(fields["vertices"], Fraction), _rows(fields["faces"], int)),
        int(fields["outer_shells"]), int(fields["cavity_shells"]),
    )


def _rational_sqrt(value):
    n, d = value.as_integer_ratio()
    a, b = isqrt(n), isqrt(d)
    return Fraction(a, b) if a * a == n and b * b == d else None


def _equal_area(left, right):
    # Radicals from distinct rational square classes are linearly independent.
    groups = {}
    for signature, weight in ((left, 1), (right, -1)):
        for _, square in signature.squared_by_plane:
            if not square:
                continue
            for base in groups:
                factor = _rational_sqrt(square / base)
                if factor is not None:
                    groups[base] += weight * factor
                    break
            else:
                groups[square] = weight
    return not any(groups.values())


def _check_record(text, reference, exit_code):
    if exit_code != 0:
        return RecordResult(RecordStatus.NONZERO_EXIT)
    record = parse_cgal_record(text)
    if isinstance(record, RecordResult):
        return record
    if record.volume != reference.volume:
        return RecordResult(RecordStatus.VOLUME_MISMATCH, record)
    audit = audit_watertight_mesh(record.boundary)
    if audit.status != MeshStatus.VALID:
        return RecordResult(RecordStatus.INVALID_GEOMETRY, record)
    if exact_signed_volume(record.boundary) != reference.volume:
        return RecordResult(RecordStatus.VOLUME_MISMATCH, record)
    observed = audit.cavity_count
    if (observed != reference.cavity_count or observed != record.cavity_shells
            or len(audit.shells) - observed != record.outer_shells):
        return RecordResult(RecordStatus.CAVITY_PARITY_MISMATCH, record)
    if not _equal_area(exact_area_signature(record.boundary), reference.area_signature):
        return RecordResult(RecordStatus.AREA_MISMATCH, record)
    if not compare_surfaces_exact(record.boundary, reference.boundary):
        return RecordResult(RecordStatus.HAUSDORFF_MISMATCH, record)
    status = (RecordStatus.SYNTHETIC_ORIGIN if record.origin == RecordOrigin.SYNTHETIC_TEST
              else RecordStatus.UNVERIFIED_ORIGIN)
    return RecordResult(status, record)


def judge_cgal_record(text: str, reference: ReferenceSolid, exit_code: int = 0) -> RecordResult:
    """Check an imported record. Its origin field is an untrusted claim."""
    return _check_record(text, reference, exit_code)


def run_cgal(pair: FixturePair, reference: ReferenceSolid, prefix: str | Path,
             timeout: int = 300) -> RecordResult:
    """Build and run with a trusted host toolchain and installation prefix."""
    probe = probe_cgal(prefix)
    if probe.status == ProbeStatus.UNAVAILABLE:
        return RecordResult(RecordStatus.UNAVAILABLE)
    if probe.status == ProbeStatus.VERSION_MISMATCH:
        return RecordResult(RecordStatus.VERSION_MISMATCH)
    with TemporaryDirectory(prefix="exact-cgal-") as directory:
        root = Path(directory)
        source, build = root / "source", root / "build"
        export_cgal_bundle(pair, source)
        configure, compile_argv, run = build_cgal_argv(source, build, prefix)
        try:
            for argv in (configure, compile_argv):
                process = subprocess.run(argv, cwd=root, capture_output=True, timeout=timeout)
                if process.returncode != 0:
                    return RecordResult(RecordStatus.BUILD_FAILED)
            process = subprocess.run(run, cwd=root, capture_output=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired):
            return RecordResult(RecordStatus.PROCESS_FAILED)
        result = _check_record(process.stdout.decode("ascii", errors="replace"),
                               reference, process.returncode)
        if result.status == RecordStatus.UNVERIFIED_ORIGIN:
            return RecordResult(RecordStatus.ACCEPTED, result.record)
        return result


_DRIVER = r"""#include <CGAL/version.h>
#if CGAL_VERSION_NR != 1060301000
#error "The baseline requires CGAL 6.3"
#endif
#include <CGAL/Gmpq.h>
#include <CGAL/Gmpz.h>
#include <CGAL/Homogeneous.h>
#include <CGAL/Modifier_base.h>
#include <CGAL/Nef_polyhedron_3.h>
#include <CGAL/Polyhedron_3.h>
#include <CGAL/Polyhedron_incremental_builder_3.h>
#include <CGAL/boost/graph/convert_nef_polyhedron_to_polygon_mesh.h>
#include <CGAL/minkowski_sum_3.h>

#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <vector>

using Kernel = CGAL::Homogeneous<CGAL::Gmpz>;
using Point = Kernel::Point_3;
using Polyhedron = CGAL::Polyhedron_3<Kernel>;
using Nef = CGAL::Nef_polyhedron_3<Kernel>;
using Rational = CGAL::Gmpq;
using CartesianPoint = std::array<Rational, 3>;
using Face = std::vector<std::size_t>;
using Clock = std::chrono::steady_clock;

class ReadShell : public CGAL::Modifier_base<Polyhedron::HalfedgeDS> {
    std::istream& input;
    std::size_t vertices, faces;
public:
    ReadShell(std::istream& stream, std::size_t nv, std::size_t nf)
        : input(stream), vertices(nv), faces(nf) {}

    void operator()(Polyhedron::HalfedgeDS& hds) override {
        CGAL::Polyhedron_incremental_builder_3<Polyhedron::HalfedgeDS> builder(hds);
        builder.begin_surface(vertices, faces);
        for (std::size_t i = 0; i < vertices; ++i) {
            CGAL::Gmpz x, y, z, w;
            if (!(input >> x >> y >> z >> w) || w <= 0)
                throw std::runtime_error("Invalid homogeneous coordinate");
            builder.add_vertex(Point(x, y, z, w));
        }
        for (std::size_t i = 0; i < faces; ++i) {
            std::size_t a, b, c;
            if (!(input >> a >> b >> c) || a >= vertices || b >= vertices || c >= vertices)
                throw std::runtime_error("Invalid triangle index");
            builder.begin_facet();
            builder.add_vertex_to_facet(a);
            builder.add_vertex_to_facet(b);
            builder.add_vertex_to_facet(c);
            builder.end_facet();
        }
        builder.end_surface();
        if (builder.error()) throw std::runtime_error("Invalid shell topology");
    }
};

Nef read_solid(const char* path) {
    std::ifstream input(path);
    std::size_t shell_count;
    if (!(input >> shell_count)) throw std::runtime_error("Missing shell count");
    Nef solid(Nef::EMPTY);
    // The exporter orders shells by containment depth, outermost first.
    for (std::size_t i = 0; i < shell_count; ++i) {
        int cavity;
        std::size_t vertices, faces;
        if (!(input >> cavity >> vertices >> faces) || (cavity != 0 && cavity != 1))
            throw std::runtime_error("Invalid shell header");
        Polyhedron polyhedron;
        ReadShell reader(input, vertices, faces);
        polyhedron.delegate(reader);
        if (!polyhedron.is_closed()) throw std::runtime_error("Open shell");
        Nef shell(polyhedron);
        solid = cavity ? solid - shell : solid + shell;
    }
    return solid.regularization();
}

std::size_t component(std::vector<std::size_t>& parent, std::size_t i) {
    while (parent[i] != i) {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    return i;
}

Rational six_volume(const CartesianPoint& a, const CartesianPoint& b,
                    const CartesianPoint& c) {
    return a[0] * (b[1] * c[2] - b[2] * c[1])
         + a[1] * (b[2] * c[0] - b[0] * c[2])
         + a[2] * (b[0] * c[1] - b[1] * c[0]);
}

auto nanos(Clock::time_point first, Clock::time_point last) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(last - first).count();
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    try {
        auto begin = Clock::now();
        auto a = read_solid(argv[1]);
        auto b = read_solid(argv[2]);
        auto constructed = Clock::now();
        auto sum = CGAL::minkowski_sum_3(a, b);
        auto summed = Clock::now();
        auto boundary = sum.regularization();
        std::vector<Point> points;
        std::vector<Face> faces;
        CGAL::convert_nef_polyhedron_to_polygon_soup(boundary, points, faces, true);
        auto extracted = Clock::now();

        std::vector<CartesianPoint> coordinates;
        for (const auto& p : points)
            coordinates.push_back({Rational(p.hx(), p.hw()), Rational(p.hy(), p.hw()),
                                   Rational(p.hz(), p.hw())});
        std::vector<std::size_t> parent(points.size());
        std::iota(parent.begin(), parent.end(), 0);
        for (const auto& face : faces) {
            if (face.size() != 3) throw std::runtime_error("Non-triangular output facet");
            for (auto vertex : face)
                parent[component(parent, vertex)] = component(parent, face[0]);
        }
        std::map<std::size_t, Rational> shell_volumes;
        for (const auto& face : faces)
            shell_volumes[component(parent, face[0])] +=
                six_volume(coordinates[face[0]], coordinates[face[1]], coordinates[face[2]]);

        Rational volume(0);
        std::size_t outer = 0, cavities = 0;
        for (const auto& entry : shell_volumes) {
            const auto& signed_volume = entry.second;
            if (signed_volume == 0) throw std::runtime_error("Zero-volume output shell");
            outer += signed_volume > 0;
            cavities += signed_volume < 0;
            volume += signed_volume / Rational(6);
        }

        std::cout << "origin=measured_cgal\nversion=6.3\nexit_code=0\n"
                  << "nef_ns=" << nanos(begin, constructed) << '\n'
                  << "minkowski_ns=" << nanos(constructed, summed) << '\n'
                  << "boundary_ns=" << nanos(summed, extracted) << '\n'
                  << "volume=" << volume << "\nouter_shells=" << outer
                  << "\ncavity_shells=" << cavities << "\nvertices=";
        for (std::size_t i = 0; i < coordinates.size(); ++i) {
            if (i) std::cout << ';';
            const auto& p = coordinates[i];
            std::cout << p[0] << ',' << p[1] << ',' << p[2];
        }
        std::cout << "\nfaces=";
        for (std::size_t i = 0; i < faces.size(); ++i) {
            if (i) std::cout << ';';
            const auto& f = faces[i];
            std::cout << f[0] << ',' << f[1] << ',' << f[2];
        }
        std::cout << '\n';
        return std::cout ? 0 : 3;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
"""
