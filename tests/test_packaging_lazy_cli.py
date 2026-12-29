"""Wheels carry the native sources, and the command line module is imported lazily."""

import json
import os
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

import exact_minkowski3d as mnk

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "exact_minkowski3d"
NATIVE = ROOT / "native" / "v4"
OBSOLETE = {"exact_arith_v4.hpp", "minkowski3_arr2d_v4.hpp", "minkowski3_engine_v4.hpp"}
ACTIVE = {"CMakeLists.txt", "ixapta_minkowski3_cabi.cpp", *mnk.v4_engine._REQUIRED_V4_HEADERS}
SETUP = runpy.run_path(str(ROOT / "setup.py"))


class FakeBuildPy:
    def __init__(self, build_lib):
        self.build_lib = str(build_lib)
        self.module = Path(build_lib, PACKAGE, "v4_engine.py")

    def run(self):
        self.module.parent.mkdir(parents=True)
        self.module.touch()

    def get_outputs(self, include_bytecode=1):
        return [str(self.module)] + [f"{self.module}c"] * include_bytecode


@pytest.fixture
def installed(tmp_path):
    command = SETUP["make_build_py_class"](FakeBuildPy)(tmp_path / "lib" / "site-packages")
    command.run()
    return command


def test_obsolete_headers_are_gone():
    assert not OBSOLETE & {path.name for path in ROOT.joinpath("native").rglob("*")}
    text = "".join(path.read_text(encoding="utf-8") for path in SETUP["collect_native_files"](ROOT))
    assert not [name for name in OBSOLETE if name in text]


def test_native_files_are_collected_and_copied(tmp_path):
    sources = SETUP["collect_native_files"](ROOT)
    assert {path.name for path in sources if path.parent == NATIVE} == ACTIVE
    repo = tmp_path / "repo"
    for name in ("top.h", "v4/deep/b.cpp", "v4/notes.txt"):
        path = repo / "native" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    out = tmp_path / "out"
    assert SETUP["copy_native_tree"](repo, out) == [str(out / "top.h"), str(out / "v4/deep/b.cpp")]
    with pytest.raises(FileNotFoundError):
        SETUP["collect_native_files"](out)


def test_build_command_bundles_native_sources(installed):
    packaged = installed.module.parent / "_native" / "v4"
    assert {path.name for path in packaged.iterdir()} == ACTIVE
    assert all((packaged / name).read_bytes() == (NATIVE / name).read_bytes() for name in ACTIVE)
    outputs = {str(installed.module), *(str(packaged / name) for name in ACTIVE)}
    assert set(installed.get_outputs(include_bytecode=0)) == outputs
    assert set(installed.get_outputs()) == outputs | {f"{installed.module}c"}


def test_engine_from_packaged_sources_and_lazy_cli(installed, tmp_path, monkeypatch):
    resolve, packaged = mnk.v4_engine._resolve_native_dir, installed.module.parent / "_native" / "v4"
    assert resolve() == mnk.v4_engine.NATIVE_DIR == NATIVE
    assert resolve(installed.module) == packaged.resolve()
    # A checkout wins over packaged sources next to the module.
    checkout = tmp_path / "checkout"
    for native in (checkout / "native", checkout / "src" / PACKAGE / "_native"):
        SETUP["copy_native_tree"](ROOT, native)
    assert resolve(checkout / "src" / PACKAGE / "v4_engine.py") == (checkout / "native" / "v4").resolve()

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))  # so that no earlier build is reused
    lib = mnk.build_v4_library(opt_level=0, native_dir=packaged)
    assert tmp_path in lib.parents
    cube = mnk.Box((0, 0, 0), (1, 1, 1)).mesh()
    mesh, _ = mnk.compute_minkowski_v4_mesh(cube, cube, library_path=lib)
    assert mnk.exact_signed_volume(mesh) == 8

    command = [sys.executable, "-B", "-m", f"{PACKAGE}.minkowski_cli", "info", "--library-path", str(lib)]
    run = subprocess.run(command, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                         capture_output=True, text=True)
    assert (run.returncode, run.stderr) == (0, "")
    assert json.loads(run.stdout)["package_version"] == mnk.__version__


def test_lazy_names_stay_exported():
    names = {"minkowski_cli", "main", "run_minkowski_cli"}
    assert names <= set(mnk.__all__) and names <= set(dir(mnk))
    assert mnk.minkowski_cli.__name__ == f"{PACKAGE}.minkowski_cli"
    assert mnk.main is mnk.minkowski_cli.main
    assert mnk.run_minkowski_cli is mnk.minkowski_cli.run_minkowski_cli
    with pytest.raises(AttributeError, match="no_such_name"):
        mnk.no_such_name


def test_readme_describes_the_packaged_engine():
    text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    assert "compact rewrite" not in text and "without them" not in text
    assert "inputs are not packaged" in text and "pip install ." in text
