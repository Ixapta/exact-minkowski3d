"""Benchmark the packaged engine: PYTHONPATH=src python benchmarks/repro_vs_cgal.py

The default mode needs no CGAL and reports none. With --mode live_cgal, CGAL 6.3 is built
and timed on the same inputs. Exits 0 only if the report passes.
"""

import argparse
import sys
from pathlib import Path

from exact_minkowski3d.release_verify import (
    RegressionStatus, ReproMode, render_repro_markdown, run_repro_benchmark,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", type=ReproMode, choices=list(ReproMode),
                        default=ReproMode.OFFLINE_SMOKE)
    parser.add_argument("--threads", type=int, default=4, help="compared with one thread")
    parser.add_argument("--library-path", type=Path, help="default: build and cache it")
    parser.add_argument("--cgal-prefix", type=Path, help="default: the prefix of this Python")
    parser.add_argument("--json-out", type=Path, help="also write the report as JSON")
    args = parser.parse_args(argv)
    report = run_repro_benchmark(args.mode, threads=args.threads, library_path=args.library_path,
                                 cgal_prefix=args.cgal_prefix)
    if args.json_out is not None:
        args.json_out.write_text(report.to_json(), encoding="utf-8")
    sys.stdout.write(render_repro_markdown(report))
    return 0 if report.status is RegressionStatus.PASS else 1


if __name__ == "__main__":
    sys.exit(main())
