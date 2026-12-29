import importlib

import exact_minkowski3d.exact_mesh as exact_mesh
import exact_minkowski3d.fixture_catalog as fixture_catalog
import exact_minkowski3d.exact_oracle as exact_oracle
import exact_minkowski3d.cgal_bench as cgal_bench
import exact_minkowski3d.v4_engine as v4_engine
import exact_minkowski3d.robotics_api as robotics_api
import exact_minkowski3d.mesh_io as mesh_io
import exact_minkowski3d.release_verify as release_verify

from .v4_engine import *
from .robotics_api import *
from .mesh_io import *
from .release_verify import *
from .cgal_bench import (
    CgalRecord, ProbeResult, ProbeStatus, RecordOrigin, RecordResult, RecordStatus,
    build_cgal_argv, export_cgal_bundle, judge_cgal_record, parse_cgal_record,
    probe_cgal, run_cgal,
)
from .exact_mesh import (
    AreaSignature, Mesh, MeshAudit, MeshStatus, ShellAudit, audit_watertight_mesh,
    compare_surfaces_exact, exact_area_signature, exact_signed_volume,
)
from .exact_oracle import (
    Membership, ReferenceSolid, box_union_reference, classify_membership_by_mesh,
    classify_membership_by_parts, convex_pair_reference,
)
from .fixture_catalog import (
    Box, CavityRegime, FixtureCatalog, FixturePair, InvalidMeshFixture, Provenance,
    build_fixture_catalog, build_invalid_mesh_fixtures, procedural_gripper_pair,
)

__version__ = "0.1.0"

__all__ = [
    "cgal_bench", "exact_mesh", "exact_oracle", "fixture_catalog",
    *cgal_bench.__all__, *exact_mesh.__all__, *exact_oracle.__all__,
    *fixture_catalog.__all__,
    "v4_engine", *v4_engine.__all__,
    "robotics_api", *robotics_api.__all__,
    "mesh_io", *mesh_io.__all__,
    "minkowski_cli", "main", "run_minkowski_cli",
    "release_verify", *release_verify.__all__,
]


def __getattr__(name: str):
    """Import the command line on first use, so that `python -m` does not find it already imported."""
    if name not in ("minkowski_cli", "main", "run_minkowski_cli"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module("exact_minkowski3d.minkowski_cli")
    return module if name == "minkowski_cli" else getattr(module, name)


def __dir__():
    return sorted(set(globals()) | set(__all__))
