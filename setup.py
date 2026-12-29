"""Puts the native sources into wheels, as package data. All metadata is in pyproject.toml."""

import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
PACKAGE = "exact_minkowski3d"
SUFFIXES = {".h", ".hpp", ".cpp"}


def collect_native_files(repo_root: Path) -> tuple[Path, ...]:
    """The C++ sources, headers and CMake lists below native/, sorted."""
    files = tuple(sorted(
        path for path in (Path(repo_root) / "native").rglob("*")
        if path.is_file() and (path.suffix in SUFFIXES or path.name == "CMakeLists.txt")))
    if not files:
        raise FileNotFoundError(f"no native sources below {repo_root}")
    return files


def _targets(repo_root: Path, dest_root: Path) -> list[tuple[Path, Path]]:
    native = Path(repo_root) / "native"
    return [(path, Path(dest_root) / path.relative_to(native)) for path in collect_native_files(repo_root)]


def copy_native_tree(repo_root: Path, dest_root: Path) -> list[str]:
    """Copy these files, keeping their subdirectories. Returns the paths of the copies."""
    targets = _targets(repo_root, dest_root)
    for source, target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return [str(target) for _, target in targets]


def make_build_py_class(base_cmd: type) -> type:
    """Extend a build_py command. The base is an argument, so that this needs no setuptools."""

    class BuildPyWithNative(base_cmd):
        def run(self):
            super().run()
            copy_native_tree(REPO_ROOT, Path(self.build_lib, PACKAGE, "_native"))

        def get_outputs(self, include_bytecode=1):
            targets = _targets(REPO_ROOT, Path(self.build_lib, PACKAGE, "_native"))
            return [*super().get_outputs(include_bytecode), *(str(target) for _, target in targets)]

    return BuildPyWithNative


if __name__ == "__main__":
    from setuptools import setup
    from setuptools.command.build_py import build_py

    BuildPyWithNative = make_build_py_class(build_py)
    setup(cmdclass={"build_py": BuildPyWithNative})
