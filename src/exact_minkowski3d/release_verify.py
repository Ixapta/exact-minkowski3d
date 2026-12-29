"""Release gate and reproducible benchmark of the packaged engine.

Every result is compared with the independent exact references. Timings never enter
replay_sha256, and CGAL timings come only from a CGAL that was run by the same call.
"""

import json
import sys
from dataclasses import asdict, dataclass
from enum import StrEnum
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .cgal_bench import ProbeStatus, RecordStatus, probe_cgal, run_cgal
from .exact_mesh import (
    MeshStatus, audit_watertight_mesh, compare_surfaces_exact, exact_signed_volume,
)
from .exact_oracle import Membership, box_union_reference, classify_membership_by_parts
from .fixture_catalog import Box, Provenance, _pair, build_fixture_catalog
from .mesh_io import CadMeshFormat, read_cad_mesh, write_cad_mesh
from .robotics_api import (
    ReturnMeshPolicy, check_cspace_collision_free, compute_cspace_obstacle, minkowski_sum_3,
)
from .v4_engine import build_v4_library, compute_minkowski_v4

__all__ = [
    "RECORDED_BASELINES", "CaseResult", "ComparatorProvenance", "RegressionMode",
    "RegressionReport", "RegressionStatus", "ReproMode", "ReproReport", "RecordedBaseline",
    "render_repro_markdown", "run_repro_benchmark", "verify_package_regression",
]
MAX_RELATIVE_VOLUME_ERROR = Fraction(1, 10**12)
MAX_FIXTURE_TRIANGLES = 1000  # leaves out only the catalog's large stress pair
REPRO_REPEATS = 3
RECORDED_BENCHMARK_PROVENANCE = (
    "Recorded reference benchmark; AMD EPYC Zen 3 8-core; GCC 12.2; Debian 12 "
    "libcgal-dev 5.5.1 + GMP 6.2.1 + MPFR 4.2.0; CGAL::minkowski_sum_3 EPECK Nef_polyhedron_3"
)


class RegressionMode(StrEnum):
    OFFLINE_TIER1 = "offline_tier1"
    LIVE_CGAL = "live_cgal"


class RegressionStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    COMPARATOR_UNAVAILABLE = "comparator_unavailable"


class ReproMode(StrEnum):
    OFFLINE_SMOKE = "offline_smoke"
    LIVE_CGAL = "live_cgal"


class ComparatorProvenance(StrEnum):
    OFFLINE_REFERENCE_ONLY = "offline_reference_only"
    RECORDED_LIVE = "recorded_live"


@dataclass(frozen=True)
class RecordedBaseline:
    """A historical reference record. Its inputs are not packaged, so no gate compares against it."""

    case: str
    cgal_ms: float
    engine_1t_ms: float
    engine_8t_ms: float
    speedup_1t: float  # as recorded, from unrounded timings
    speedup_8t: float
    euler: int
    cavity_count: int
    relative_volume_error: float
    hausdorff: float
    provenance: str = RECORDED_BENCHMARK_PROVENANCE


RECORDED_BASELINES = tuple(RecordedBaseline(*row) for row in (
    ("C1_lbracket_x_lbracket", 66.17, 3.36, 4.14, 19.7, 16.0, 2, 0, 0.0, 0.0),
    ("C2_star_x_fork", 929.24, 28.31, 29.77, 32.8, 31.2, 2, 0, 0.0, 5.024e-15),
    ("C3_torus_ring_x_octahedron", 219.99, 5.02, 3.12, 43.8, 70.4, 0, 0, 0.0, 1.776e-15),
    ("C3b_hollow_cube_cavity", 114.04, 5.42, 5.20, 21.0, 21.9, 4, 1, 0.0, 0.0),
    ("C3c_hollow_exact_fit", 116.05, 3.52, 5.27, 33.0, 22.0, 2, 0, 0.0, 0.0),
    ("C4_gear12_x_chamfered_peg", 17880.16, 77.78, 58.48, 229.9, 305.8, 0, 0, 1.585e-16, 5.102e-15),
    ("C5_maze3d_x_gripper", 1149.84, 156.67, 103.52, 7.3, 11.1, 2, 0, 0.0, 2.220e-15),
    ("C6_genus2_housing_x_probe", 1261.04, 53.13, 54.14, 23.7, 23.3, -2, 0, 0.0, 7.944e-15),
    ("C7_gear24_x_bevel_fork", 13113.82, 301.78, 319.76, 43.5, 41.0, 0, 0, 8.359e-16, 2.930e-14),
))


@dataclass(frozen=True)
class CaseResult:
    name: str
    triangles: tuple[int, int]
    mesh_status: MeshStatus
    euler: int
    cavity_count: int
    relative_volume_error: float
    canonical_hash: str
    vertex_sha256: str
    face_sha256: str
    failures: tuple[str, ...]


@dataclass(frozen=True)
class _Report:
    mode: StrEnum
    status: RegressionStatus
    provenance: ComparatorProvenance
    threads: int
    cases: tuple[CaseResult, ...]
    comparator: tuple[str, ...]  # probe status, or one record status for each CGAL run
    timings_ms: dict[str, dict[str, float]]

    @property
    def max_relative_volume_error(self) -> float | None:
        return max((case.relative_volume_error for case in self.cases), default=None)

    @property
    def replay_sha256(self) -> str:
        """Digest of every field except the timings."""
        data = asdict(self)
        del data["timings_ms"]
        return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

    def to_json(self) -> str:
        data = {**asdict(self), "replay_sha256": self.replay_sha256,
                "max_relative_volume_error": self.max_relative_volume_error}
        return json.dumps(data, indent=2, sort_keys=True) + "\n"


@dataclass(frozen=True)
class RegressionReport(_Report):
    interop: dict[str, str]
    failures: tuple[str, ...]


@dataclass(frozen=True)
class ReproReport(_Report):
    pass


def _boxes(*rows):
    return tuple(Box(row[:3], row[3:]) for row in rows)


def _release_pairs():
    """The catalog and two housings with one and two through holes, which come last."""
    bent = _boxes((0, 0, 0, 2, 1, 1), (0, 1, 0, 1, 2, 1))
    ring = _boxes((0, 0, 0, 12, 3, 4), (0, 9, 0, 12, 12, 4), (0, 3, 0, 3, 9, 4), (9, 3, 0, 12, 9, 4))
    double = ring + _boxes((12, 0, 0, 20, 3, 4), (12, 9, 0, 20, 12, 4), (17, 3, 0, 20, 9, 4))
    catalog = [p for p in build_fixture_catalog() if max(p.triangle_counts) <= MAX_FIXTURE_TRIANGLES]
    return [*catalog, *(_pair(name, solid, bent, (False, False), Provenance.ANALYTIC)
                        for name, solid in (("genus1_housing", ring), ("genus2_housing", double)))]


def _name(pair):
    return "_".join(filter(None, (pair.family, pair.cavity_regime)))


def _failed(checks):
    return tuple(name for name, passed in checks.items() if not passed)


def _run_case(pair, threads, library, repeats):
    runs = {n: [compute_minkowski_v4(pair.a, pair.b, threads=n, library_path=library)
                for _ in range(repeats)] for n in (1, threads)}
    digests = {(f"{run.canonical_hash:016x}", sha256(run.vertices.tobytes()).hexdigest(),
                sha256(run.faces.tobytes()).hexdigest()) for group in runs.values() for run in group}
    mesh = runs[1][0].to_exact_mesh()
    audit, reference = audit_watertight_mesh(mesh), box_union_reference(pair.parts_a, pair.parts_b)
    euler, solid = sum(shell.euler for shell in audit.shells), reference.boundary
    error = abs(exact_signed_volume(mesh) - reference.volume) / reference.volume
    failures = _failed({
        "watertight": audit.status is MeshStatus.VALID,
        "euler": euler == len(solid.vertices) - len(solid.faces) // 2,
        "cavities": audit.cavity_count == reference.cavity_count,
        "cavity_regime": pair.expected_cavity_count in (None, audit.cavity_count),
        "volume": error <= MAX_RELATIVE_VOLUME_ERROR,
        "surface": compare_surfaces_exact(mesh, solid),
        "thread_determinism": len(digests) == 1,
    })
    result = CaseResult(_name(pair), pair.triangle_counts, audit.status, euler,
                        audit.cavity_count, float(error), *min(digests), failures)
    return result, {f"{n}T": min(run.total_ms for run in group) for n, group in runs.items()}


def _run_cases(pairs, threads, library, repeats):
    if threads < 2:
        raise ValueError("threads must be at least 2, to compare with one thread")
    results = [_run_case(pair, threads, library, repeats) for pair in pairs]
    cases = tuple(case for case, _ in results)
    return cases, {case.name: timing for case, timing in results}


def _run_interop(pair, threads, library):
    """Exercise the public API on one pair. Returns evidence and named checks."""
    options = {"threads": threads, "library_path": library, "return_policy": ReturnMeshPolicy.EXACT_MESH}
    total = minkowski_sum_3(pair.a, pair.b, **options)
    space = compute_cspace_obstacle(pair.a, pair.b, **options)
    engine = compute_minkowski_v4(pair.a, pair.b, library_path=library)
    negated = tuple(Box(tuple(-x for x in b.upper), tuple(-x for x in b.lower)) for b in pair.parts_b)
    reference = box_union_reference(pair.parts_a, negated)
    # Inside the solid, on its boundary, inside a through hole, and far away.
    queries = [*product((1, 5, 20, 25), (1, 5), (1,))]
    states = [classify_membership_by_parts(pair.parts_a, negated, q) for q in queries]
    free = [check_cspace_collision_free(space, q) for q in queries]
    corners, cad = total.vertices[total.faces], sha256()
    checks = {
        "minkowski_sum_3": total.canonical_hash == engine.canonical_hash,
        "compute_cspace_obstacle": compare_surfaces_exact(space.to_rational_mesh(), reference.boundary),
        "cspace_watertight": audit_watertight_mesh(space.to_rational_mesh()).status is MeshStatus.VALID,
        "check_cspace_collision_free": free == [state is Membership.OUTSIDE for state in states],
        "cspace_query_coverage": len(set(states)) == 3,
    }
    with TemporaryDirectory() as directory:
        for fmt in CadMeshFormat:
            path = Path(directory, fmt)
            write_cad_mesh(total, path, fmt)
            back = read_cad_mesh(path, fmt)
            cad.update(path.read_bytes())
            checks[f"cad_{fmt}"] = np.array_equal(back.vertices[back.faces], corners)
    evidence = {"minkowski_sum_3": total.sha256_digest(), "cad_files": cad.hexdigest(),
                "compute_cspace_obstacle": space.sha256_digest(), "cspace_states": ",".join(states)}
    return evidence, checks


def _probe(cgal_prefix):
    return probe_cgal(sys.prefix if cgal_prefix is None else cgal_prefix).status


def _run_live(pairs, cgal_prefix, timings):
    """Build and run CGAL for each pair, up to the first record that is not accepted."""
    prefix, statuses = sys.prefix if cgal_prefix is None else cgal_prefix, []
    for pair in pairs:
        result = run_cgal(pair, box_union_reference(pair.parts_a, pair.parts_b), prefix)
        statuses.append(result.status)
        if result.status is not RecordStatus.ACCEPTED:
            break
        timings[_name(pair)]["cgal"] = sum(result.record.timings_ns) / 1e6
    return tuple(statuses)


def _judge(failures, comparator):
    """The status, and whether the report holds any timing of a CGAL run."""
    provenance = (ComparatorProvenance.RECORDED_LIVE if RecordStatus.ACCEPTED in comparator
                  else ComparatorProvenance.OFFLINE_REFERENCE_ONLY)
    if failures:
        return RegressionStatus.FAIL, provenance
    if {RecordStatus.BUILD_FAILED, RecordStatus.PROCESS_FAILED} & set(comparator):
        return RegressionStatus.COMPARATOR_UNAVAILABLE, provenance
    if set(comparator) - {RecordStatus.ACCEPTED}:
        return RegressionStatus.FAIL, provenance
    return RegressionStatus.PASS, provenance


def verify_package_regression(
    mode=RegressionMode.OFFLINE_TIER1, *, threads=4, library_path=None, cgal_prefix=None,
) -> RegressionReport:
    """Gate the packaged engine and API on exact references, and in LIVE_CGAL mode on CGAL.

    cgal_prefix defaults to the prefix of the running Python, as in a Conda environment.
    """
    mode, comparator = RegressionMode(mode), ()
    if mode is RegressionMode.LIVE_CGAL:
        probe = _probe(cgal_prefix)
        if probe is not ProbeStatus.AVAILABLE:
            return RegressionReport(
                mode, RegressionStatus.COMPARATOR_UNAVAILABLE,
                ComparatorProvenance.OFFLINE_REFERENCE_ONLY, threads, (), (probe,), {}, {}, ())
    library, pairs = library_path, _release_pairs()
    if library is None:
        library = build_v4_library()
    cases, timings = _run_cases(pairs, threads, library, 1)
    interop, checks = _run_interop(pairs[-1], threads, library)
    failures = (*(f"{c.name}:{name}" for c in cases for name in c.failures), *_failed(checks))
    if mode is RegressionMode.LIVE_CGAL:
        comparator = _run_live(pairs, cgal_prefix, timings)
    status, provenance = _judge(failures, comparator)
    return RegressionReport(mode, status, provenance, threads, cases, comparator, timings,
                            interop, failures)


def run_repro_benchmark(
    mode=ReproMode.OFFLINE_SMOKE, *, threads=4, library_path=None, cgal_prefix=None,
) -> ReproReport:
    """Time the packaged fixtures, best of three, and in LIVE_CGAL mode CGAL on the same inputs."""
    mode, comparator = ReproMode(mode), ()
    if mode is ReproMode.LIVE_CGAL:
        probe = _probe(cgal_prefix)
        if probe is not ProbeStatus.AVAILABLE:
            return ReproReport(
                mode, RegressionStatus.COMPARATOR_UNAVAILABLE,
                ComparatorProvenance.OFFLINE_REFERENCE_ONLY, threads, (), (probe,), {})
    library, pairs = library_path, _release_pairs()
    if library is None:
        library = build_v4_library()
    cases, timings = _run_cases(pairs, threads, library, REPRO_REPEATS)
    if mode is ReproMode.LIVE_CGAL:
        comparator = _run_live(pairs, cgal_prefix, timings)
    failures = [name for case in cases for name in case.failures]
    status, provenance = _judge(failures, comparator)
    return ReproReport(mode, status, provenance, threads, cases, comparator, timings)


def render_repro_markdown(report: ReproReport) -> str:
    """A Markdown table. CGAL cells read 'not measured' unless this report ran CGAL."""
    many = f"{report.threads}T"
    header = ("Case", "Triangles", "Mesh", "Euler", "Cavities", "Volume rel. error",
              f"1T = {many}", "1T ms", f"{many} ms", "CGAL ms")
    rows = [header, ("---",) * len(header)]
    for case in report.cases:
        timing = report.timings_ms[case.name]
        cgal = f"{timing['cgal']:.2f}" if "cgal" in timing else "not measured"
        same = "differs" if "thread_determinism" in case.failures else "bit-exact"
        rows.append((case.name, "{} x {}".format(*case.triangles), case.mesh_status, case.euler,
                     case.cavity_count, f"{case.relative_volume_error:.3g}", same,
                     f"{timing['1T']:.2f}", f"{timing[many]:.2f}", cgal))
    table = ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    summary = [f"- {key}: `{value}`" for key, value in (
        ("Status", report.status), ("Comparator provenance", report.provenance),
        ("Comparator status", ", ".join(report.comparator) if report.comparator else "not requested"),
        ("Replay SHA-256", report.replay_sha256))]
    return "\n".join(["# Minkowski sum benchmark", "", *summary, "", *table]) + "\n"
