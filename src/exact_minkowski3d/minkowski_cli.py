"""Command line: python -m exact_minkowski3d.minkowski_cli {sum,cspace,info}."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .exact_mesh import audit_watertight_mesh
from .mesh_io import CadMeshFormat, read_cad_mesh, write_cad_mesh
from .robotics_api import (
    QuantizationMode, ReturnMeshPolicy, compute_cspace_obstacle, minkowski_sum_3,
    optional_ecosystem,
)
from .v4_engine import v4_abi_info

__all__ = ["main", "run_minkowski_cli"]


def _json(data):
    from . import __version__  # not at the top, since the package imports this module

    return json.dumps({"package_version": __version__, **data}, indent=2, sort_keys=True) + "\n"


def _info(args):
    abi = v4_abi_info(args.library_path)
    sys.stdout.write(_json({"abi_version": abi["abi_version"], "avx2": abi["avx2"],
                            "ecosystem": optional_ecosystem()}))


def _combine(args):
    first, second = (read_cad_mesh(path, args.format) for path in (args.first, args.second))
    result = args.operation(
        first, second, threads=args.threads, quantization=args.quantization,
        fixed_denom=args.fixed_denom, return_policy=ReturnMeshPolicy.EXACT_MESH,
        library_path=args.library_path)
    write_cad_mesh(result, args.output, args.output_format or args.format)
    if args.report_json is None:
        return
    report = {
        "command": args.command, "threads": args.threads,
        "quantization": args.quantization, "fixed_denom": args.fixed_denom,
        "num_vertices": result.num_vertices, "num_faces": result.num_faces,
        "signed_volume": result.signed_volume, "bounds": result.bounds.tolist(),
        "mesh_status": audit_watertight_mesh(result.to_rational_mesh()).status,
        "canonical_hash": f"{result.canonical_hash:016x}", "sha256": result.sha256_digest(),
        "total_ms": result.total_ms,
    }
    args.report_json.write_text(_json(report))


def _parser():
    parser = argparse.ArgumentParser(prog="minkowski_cli", description="Exact 3D Minkowski sums")
    commands = parser.add_subparsers(dest="command", required=True)
    info = commands.add_parser("info", help="print versions and optional packages as JSON")
    info.set_defaults(run=_info)
    formats, modes = list(CadMeshFormat), list(QuantizationMode)
    for name, first, second, operation, summary in (
        ("sum", "--mesh-a", "--mesh-b", minkowski_sum_3, "write A (+) B"),
        ("cspace", "--obstacle", "--robot", compute_cspace_obstacle, "write obstacle (+) -robot"),
    ):
        command = commands.add_parser(name, help=summary)
        command.add_argument(first, dest="first", type=Path, required=True)
        command.add_argument(second, dest="second", type=Path, required=True)
        command.add_argument("--format", type=CadMeshFormat, choices=formats, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--output-format", type=CadMeshFormat, choices=formats)
        command.add_argument("--threads", type=int, default=1)
        command.add_argument("--quantization", type=QuantizationMode, choices=modes, default=modes[0])
        command.add_argument("--fixed-denom", type=int, default=1024)
        command.add_argument("--report-json", type=Path)
        command.set_defaults(run=_combine, operation=operation)
    for command in commands.choices.values():
        command.add_argument("--library-path", type=Path, help="default: build and cache it")
    return parser


def run_minkowski_cli(argv=None) -> int:
    """Run one command. Returns 0, 1 if it failed, or 2 for invalid arguments."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as stop:
        return stop.code
    try:
        args.run(args)
    except (ArithmeticError, OSError, RuntimeError, TypeError, ValueError,
            subprocess.SubprocessError) as error:
        print(f"minkowski_cli: {error}", file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    return run_minkowski_cli(argv)


if __name__ == "__main__":
    sys.exit(main())
