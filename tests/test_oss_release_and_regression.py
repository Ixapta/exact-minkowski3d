import json
import os
import re
import runpy
import subprocess
import sys
from dataclasses import replace
from math import isclose
from pathlib import Path

import pytest

import exact_minkowski3d as mnk

ROOT = Path(__file__).resolve().parents[1]
STATUS, OFFLINE = mnk.RegressionStatus, mnk.ComparatorProvenance.OFFLINE_REFERENCE_ONLY
# Split, so that this file does not contain the names it bans.
BANNED = ["".join(parts) for parts in (("cla", "ude"), ("anth", "ropic"), ("open", "ai"), ("g", "pt"),
                                       ("gem", "ini"), ("co", "dex"), ("op", "us"), ("son", "net"))]


@pytest.fixture(scope="module")
def lib():
    return mnk.build_v4_library(opt_level=1)


def witness(tmp_path, data):
    (tmp_path / "witness.json").write_text(json.dumps(data, sort_keys=True))


def script(name, *argv):
    command = [sys.executable, "-B", str(ROOT / "benchmarks" / name), *map(str, argv)]
    return subprocess.Popen(command, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


@pytest.fixture(scope="module")
def gate(lib):
    return mnk.verify_package_regression(mnk.RegressionMode.OFFLINE_TIER1, threads=4, library_path=lib)


def test_offline_regression_gate(lib, gate, tmp_path):
    report = gate
    assert (report.status, report.failures, report.provenance) == (STATUS.PASS, (), OFFLINE)
    assert report.comparator == ()
    assert report.max_relative_volume_error <= 1e-12
    cases = {case.name: case for case in report.cases}
    assert len(cases) == len(report.cases) == 14
    assert {case.mesh_status for case in report.cases} == {mnk.MeshStatus.VALID}
    shape = {name: (case.euler, case.cavity_count) for name, case in cases.items()}
    assert [shape.pop(f"hollow_cube_{regime}") for regime in mnk.CavityRegime] == [(4, 1), (2, 0), (2, 0)]
    assert [shape.pop(f"genus{n}_housing") for n in (1, 2)] == [(0, 0), (-2, 0)]
    assert set(shape.values()) == {(2, 0)}

    # Independent of the report: hash the arrays for one and four threads.
    pair = next(p for p in mnk.build_fixture_catalog() if p.cavity_regime == mnk.CavityRegime.SMALLER)
    one, four = (mnk.compute_minkowski_v4(pair.a, pair.b, threads=n, library_path=lib) for n in (1, 4))
    assert one.vertices.tobytes() + one.faces.tobytes() == four.vertices.tobytes() + four.faces.tobytes()
    assert cases["hollow_cube_smaller"].canonical_hash == f"{four.canonical_hash:016x}"

    assert replace(report, timings_ms={}).replay_sha256 == report.replay_sha256
    assert replace(report, cases=report.cases[1:]).replay_sha256 != report.replay_sha256
    with pytest.raises(ValueError, match="threads"):
        mnk.verify_package_regression(threads=1, library_path=lib)
    witness(tmp_path, [report.replay_sha256, report.interop])


def test_offline_benchmark_and_markdown(lib, gate, tmp_path):
    report = mnk.run_repro_benchmark(mnk.ReproMode.OFFLINE_SMOKE, threads=2, library_path=lib)
    assert (report.status, report.provenance) == (STATUS.PASS, OFFLINE)
    assert report.cases == gate.cases  # the same with another thread count
    data = json.loads(report.to_json())
    assert data["replay_sha256"] == report.replay_sha256
    assert [set(times) for times in data["timings_ms"].values()] == [{"1T", "2T"}] * 14
    text = mnk.render_repro_markdown(report)
    rows = [line for line in text.splitlines() if line.startswith("|")]
    assert len(rows) == 2 + 14
    assert {row.count("|") for row in rows} == {11}
    assert text.count("not measured") == 14
    assert "`offline_reference_only`" in text
    witness(tmp_path, report.replay_sha256)


def test_live_mode_fails_closed(lib, tmp_path):
    header = tmp_path / "old/include/CGAL/version.h"
    header.parent.mkdir(parents=True)
    header.write_text("#define CGAL_VERSION 5.5.1\n")
    seen = []
    for prefix, probe in ((tmp_path / "absent", "unavailable"), (tmp_path / "old", "version_mismatch")):
        options = {"library_path": lib, "cgal_prefix": prefix}
        gate = mnk.verify_package_regression(mnk.RegressionMode.LIVE_CGAL, **options)
        bench = mnk.run_repro_benchmark(mnk.ReproMode.LIVE_CGAL, **options)
        for report in (gate, bench):
            assert (report.status, report.provenance) == (STATUS.COMPARATOR_UNAVAILABLE, OFFLINE)
            assert (report.comparator, report.cases, report.timings_ms) == ((probe,), (), {})
        assert "`comparator_unavailable`" in mnk.render_repro_markdown(bench)
        seen.append([gate.replay_sha256, bench.replay_sha256])

    # The right header without a library: CGAL is tried, cannot run, and yields no number.
    header.write_text("#define CGAL_VERSION 6.3\n")
    report = mnk.run_repro_benchmark(mnk.ReproMode.LIVE_CGAL, library_path=lib, cgal_prefix=tmp_path / "old")
    assert (report.status, report.provenance) == (STATUS.COMPARATOR_UNAVAILABLE, OFFLINE)
    assert len(report.comparator) == 1
    assert not [times for times in report.timings_ms.values() if "cgal" in times]
    witness(tmp_path, seen)


def test_scripts(lib, gate, tmp_path, capsys):
    names = ("repro_vs_cgal.py", "verify_package_regression.py")
    outputs = [tmp_path / f"{name}.json" for name in names]
    jobs = [script(name, "--library-path", lib, "--json-out", out) for name, out in zip(names, outputs)]
    errors = [job.communicate()[1] for job in jobs]
    assert [(job.returncode, error) for job, error in zip(jobs, errors)] == [(0, "")] * 2
    for name in names:
        main = runpy.run_path(str(ROOT / "benchmarks" / name))["main"]
        assert main(["--mode", "live_cgal", "--cgal-prefix", str(tmp_path), "--library-path", str(lib)]) == 1
        assert "comparator_unavailable" in capsys.readouterr().out
    data = [json.loads(out.read_text()) for out in outputs]
    assert [(d["status"], d["mode"]) for d in data] == [("pass", "offline_smoke"), ("pass", "offline_tier1")]
    assert data[0]["cases"] == data[1]["cases"]
    assert data[1]["replay_sha256"] == gate.replay_sha256  # the same in another process
    assert not (ROOT / "benchmarks/__init__.py").exists()
    witness(tmp_path, [d["replay_sha256"] for d in data])


def test_recorded_baselines_and_readme():
    text, base = (ROOT / "README.md").read_text(encoding="utf-8"), mnk.RECORDED_BASELINES
    assert [round(sum(getattr(row, key) for row in base), 2) for key in (
        "cgal_ms", "engine_1t_ms", "engine_8t_ms")] == [34850.35, 634.99, 583.40]
    table = {cells[0]: cells[1:] for cells in (
        [cell.strip() for cell in line.strip("|").split("|")] for line in text.splitlines()
        if line.startswith("| C"))}
    del table["Case"]
    assert list(table) == [row.case for row in base]
    for row in base:
        assert "Recorded reference benchmark" in row.provenance
        assert isclose(row.cgal_ms / row.engine_1t_ms, row.speedup_1t, abs_tol=0.15)
        assert isclose(row.cgal_ms / row.engine_8t_ms, row.speedup_8t, abs_tol=0.15)
        assert [float(cell.split()[0].rstrip("x")) for cell in table[row.case]] == [
            row.cgal_ms, row.engine_1t_ms, row.engine_8t_ms, row.speedup_1t, row.speedup_8t, row.euler,
            row.relative_volume_error, row.hausdorff]
    for phrase in (
            "Provenance: Recorded reference benchmark", "CGAL 5.5.1", "AMD EPYC Zen 3", "C-space", "MoveIt",
            "extract_urdf_collision_refs", "trimesh", "FCL", "compute_cspace_obstacle(obstacle, robot_link)",
            "check_cspace_collision_free", "minkowski_sum_3(mesh_a, mesh_b)", "minkowski_cli info",
            "cmake -S native/v4 -B build && cmake --build build", "## Engineering caveats", "MIT license",
            "PYTHONPATH=src python benchmarks/repro_vs_cgal.py",
            "PYTHONPATH=src python benchmarks/verify_package_regression.py"):
        assert phrase in text, phrase
    assert not re.search(r"/(home|tmp|Users|root|mnt|opt)/|[A-Za-z]:\\|\S@\S|(?<!\w)-O[0-3s]\b", text)
    assert not [name for name in BANNED if name in text.lower()]


def test_package_surface():
    assert mnk.__version__ == "0.1.0"
    modules = {"v4_engine", "robotics_api", "mesh_io", "minkowski_cli", "release_verify"}
    names = {"minkowski_sum_3", "compute_cspace_obstacle", *mnk.release_verify.__all__}
    assert modules | names <= set(mnk.__all__)
    assert all(hasattr(mnk, name) for name in mnk.__all__)
