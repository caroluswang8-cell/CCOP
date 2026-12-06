"""GSOP Case 2: launch the cofactor SPH2 or MLS2 comparison driver.

Additional options are passed unchanged to the selected numerical driver.
Use --driver-help to list all solver options. The gsop-midpoint public name
maps to the retained ccop-midpoint identifier; no numerical setting is changed.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
BRANCHES = {"gsop-midpoint": "ccop-midpoint", "ccop-midpoint": "ccop-midpoint",
            "star-star": "star-star", "terminal-terminal": "terminal-terminal"}


def driver_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--method", choices=("sph2", "mls2"), default="sph2")
    parser.add_argument("--branch", choices=tuple(BRANCHES), default="gsop-midpoint")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--driver-help", action="store_true")
    args, forwarded = parser.parse_known_args(argv)
    driver = HERE / f"card_piola_pressure_matrixfree_jax_v12_{args.method}_three_branch_strict.py"
    if args.driver_help:
        return driver, ["--help"], None
    output = args.output or (HERE.parent / "outputs" / "case2" / f"{args.method}_{args.branch}_cofactor.npz")
    return driver, ["--branch", BRANCHES[args.branch], "--output", str(output), *forwarded], output


def main(argv=None):
    driver, arguments, output = driver_arguments(argv)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
    previous = sys.argv
    try:
        sys.argv = [str(driver), *arguments]
        runpy.run_path(str(driver), run_name="__main__")
    finally:
        sys.argv = previous


if __name__ == "__main__":
    main()
