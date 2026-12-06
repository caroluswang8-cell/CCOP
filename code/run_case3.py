"""GSOP Case 3: source-only entry point for the nonaffine vortex study.

The accepted kernels retain their historical 2a/2b/2c result keys. This wrapper
renames the entry point, keeps the gate ordering, and writes numerical data
without generating manuscript text or figures.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from threadpoolctl import threadpool_limits
import test2_differential_vortex as solver

PHASES = {"spatial": "2a", "transport": "2b", "evolution": "2c", "all": "all"}


def requested_gate_status(result, phase):
    required = ["part_2a"]
    if phase != "spatial":
        required.append("part_2b")
    if phase in ("all", "evolution"):
        required.append("part_2c")
    passed = result["analytic_reference"]["passed"] and all(
        result[key] is not None and result[key]["passed"] for key in required)
    return {"phase": phase, "required_parts": required, "passed": bool(passed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=tuple(PHASES), default="all")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--production-matrix", choices=("gate", "full"), default="gate")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "outputs" / "case3")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        result = solver.run_validation(PHASES[args.phase], args.quick, args.production_matrix)
    result.update(project="GSOP", case=3)
    result["requested_gates"] = requested_gate_status(result, args.phase)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "case3_results.json").write_text(
        json.dumps(solver.ready(result), indent=2, allow_nan=False), encoding="utf-8")
    rows = solver.flatten_csv(result)
    if rows:
        with (args.output / "case3_tables.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted({key for row in rows for key in row}))
            writer.writeheader()
            writer.writerows(rows)
    passed = result["requested_gates"]["passed"]
    print(f"GSOP Case 3 requested {args.phase} gates: {'PASS' if passed else 'FAIL'}")
    # The inherited full-study decision remains in JSON. A part intentionally
    # not requested is not a failed requested gate, nor a completed full study.
    if args.phase in ("all", "evolution"):
        print(result["decision"]["label"])
        for reason in result["decision"]["reasons"]:
            print(reason)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
