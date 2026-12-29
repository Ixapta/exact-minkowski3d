"""Release gate: PYTHONPATH=src python benchmarks/verify_package_regression.py

The default mode checks the package against its exact references. With --mode live_cgal,
it also needs CGAL 6.3 to agree. Exits 0 only if the report passes.
"""

import argparse
import sys
from pathlib import Path

from exact_minkowski3d.release_verify import (
    RegressionMode, RegressionStatus, verify_package_regression,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", type=RegressionMode, choices=list(RegressionMode),
                        default=RegressionMode.OFFLINE_TIER1)
    parser.add_argument("--threads", type=int, default=4, help="compared with one thread")
    parser.add_argument("--library-path", type=Path, help="default: build and cache it")
    parser.add_argument("--cgal-prefix", type=Path, help="default: the prefix of this Python")
    parser.add_argument("--json-out", type=Path, help="also write the report as JSON")
    args = parser.parse_args(argv)
    report = verify_package_regression(
        args.mode, threads=args.threads, library_path=args.library_path,
        cgal_prefix=args.cgal_prefix)
    if args.json_out is not None:
        args.json_out.write_text(report.to_json(), encoding="utf-8")
    print(f"{report.status}: {len(report.cases)} cases, replay {report.replay_sha256}")
    for failure in report.failures:
        print(f"  failed: {failure}")
    return 0 if report.status is RegressionStatus.PASS else 1


if __name__ == "__main__":
    sys.exit(main())
