"""GSOP Case 1: fixed-cloud, common-time-step affine experiments.

This entry point calls the existing numerical kernels without reading archived
results or generating manuscript figures. Each coupled state owns its D_T and
G_theta; its reference projector uses that same D_T and its own G_T.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

import test1_affine_free_boundary as solver
from case1_coupled_projector_audit import paired_projectors
from case1_configuration import (DTS, LAYERS, FINAL_TIME, STAGE_START_TIME,
                                 THETAS, MULTISTEP_THETAS)

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "outputs" / "case1"


def save(output, result):
    output.mkdir(parents=True, exist_ok=True)
    (output / "case1_results.json").write_text(
        json.dumps(solver.ready(result), indent=2, allow_nan=False), encoding="utf-8"
    )
    rows = []
    for group in ("geometry", "anchors"):
        for case in result[group]:
            row = {"experiment": group, "dt": case["dt"], "theta": case["theta"],
                   "anchor": case["anchor"], "passed": case["passed"]}
            if case["passed"]:
                row.update(terminal_residual_rms=case["terminal_residual"]["rms"],
                           source_mismatch_rms=case["terminal_residual"]["source_mismatch_rms"],
                           delta_K_pressure=case["energy"]["delta_K_pressure"],
                           work_identity_defect=case["energy"]["identity_defect"])
            if "projector" in case:
                row.update(d_Pi=case["projector"]["projector_distance_from_T_mass_norm"],
                           phi=case["projector"]["maximum_principal_angle_radians"])
            rows.append(row)
    if rows:
        with (output / "case1_one_step.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted({k for row in rows for k in row}))
            writer.writeheader()
            writer.writerows(rows)


def run(layers=LAYERS, dts=DTS, experiment="all", final_time=FINAL_TIME,
        stage_start_time=STAGE_START_TIME, output=DEFAULT_OUTPUT):
    if layers < 4 or not dts or any(dt <= 0 or not np.isfinite(dt) for dt in dts):
        raise ValueError("Use layers >= 4 and finite positive time steps")
    if not np.isfinite(stage_start_time) or stage_start_time < 0:
        raise ValueError("Stage start time must be finite and nonnegative")
    if experiment not in ("all", "geometry", "anchors", "exact-start", "multistep"):
        raise ValueError("Unknown Case 1 experiment")
    if len(set(dts)) != len(dts):
        raise ValueError("Time steps must be distinct")
    if experiment in ("all", "exact-start") and len(dts) < 2:
        raise ValueError("The exact-start rate gate requires at least two time steps")
    if experiment in ("all", "multistep") and (
        not np.isfinite(final_time) or final_time <= 0 or any(abs(final_time / dt - round(final_time / dt)) > 1e-9 for dt in dts)
    ):
        raise ValueError("Final time must be a positive integer multiple of every time step")
    result = {"project": "GSOP", "case": 1, "status": "running",
              "configuration": {"layers": layers, "h": 1 / layers, "dts": dts,
                                "experiment": experiment, "final_time": final_time,
                                "stage_start_time": stage_start_time,
                                "theta_sweep": THETAS,
                                "multistep_thetas": MULTISTEP_THETAS,
                                "projector_reference": "same end-of-step geometry for each coupled solution",
                                "seed": solver.DETERMINISTIC_SEED},
              "geometry": [], "anchors": [], "roots": [],
              "exact_start": None, "multistep": []}
    started = time.perf_counter()
    output = Path(output)
    save(output, result)
    try:
        disc = solver.build_discretization(layers)
        u0 = np.column_stack((disc.points[:, 0], -disc.points[:, 1]))
        identity = np.broadcast_to(np.eye(2), (len(disc.points), 2, 2)).copy()

        def step(dt, theta, anchor="T"):
            case = solver.solve_step(disc, disc.points, u0, dt, theta,
                                     disc.D_q0, disc.D_strong0, disc.G0,
                                     identity, disc.volume, anchor=anchor)
            if not case["passed"]:
                result["failed_step"] = solver.public_step(case)
                raise RuntimeError(f"Rejected dt={dt}, theta={theta}, anchor={anchor}")
            return case

        if experiment in ("all", "geometry"):
            for dt in dts:
                sweep = []
                for theta in THETAS:
                    case = step(dt, theta)
                    diagnostic, projector, _ = paired_projectors(
                        case["D_q_terminal"], case["G_theta"], case["G_terminal"],
                        np.repeat(disc.volume, 2),
                        disc.volume[disc.interior] * case["terminal_geometry"]["J"][disc.interior],
                        disc.volume[disc.interior])
                    defect = float(np.max(np.abs(projector @ u0.ravel() - case["velocity"].ravel())))
                    if defect > 1e-10:
                        raise RuntimeError("Paired projector does not reproduce the accepted velocity")
                    record = solver.public_step(case, include_fields=True)
                    record.update(projector=diagnostic, projected_velocity_max_defect=defect)
                    result["geometry"].append(record)
                    sweep.append(record)
                    save(output, result)
                    print(f"geometry dt={dt:g}, theta={theta:g}: accepted", flush=True)
                roots = []
                for left, right in zip(sweep[:-1], sweep[1:]):
                    if left["energy"]["delta_K_pressure"] * right["energy"]["delta_K_pressure"] < 0:
                        root = brentq(lambda theta: step(dt, theta)["energy"]["delta_K_pressure"],
                                      left["theta"], right["theta"], xtol=1e-12)
                        roots.append(float(root))
                result["roots"].append({"dt": dt, "sign_changing_roots": roots})
        if experiment in ("all", "anchors"):
            for dt in dts:
                for anchor in ("n", "star", "T"):
                    result["anchors"].append(solver.public_step(step(dt, 0.5, anchor), include_fields=True))
                    save(output, result)
        if experiment in ("all", "exact-start"):
            result["exact_start"] = solver.placed_action_stage_consistency(
                layers=layers, start_time=stage_start_time, dts=tuple(dts))
            save(output, result)
            if not result["exact_start"]["passed"]:
                raise RuntimeError("Exact-start action-stage gate failed")
        if experiment in ("all", "multistep"):
            for dt in dts:
                for theta in MULTISTEP_THETAS:
                    histories = []
                    case = solver.run_multistep_case(
                        layers, dt, theta, final_time=final_time,
                        step_callback=lambda state: histories.append(solver.public_step(state)))
                    case["step_histories"] = histories
                    result["multistep"].append(case)
                    save(output, result)
                    if not case["passed"]:
                        raise RuntimeError(f"Multistep run failed: dt={dt}, theta={theta}")
                    print(f"multistep dt={dt:g}, theta={theta:g}: accepted", flush=True)
        result["status"] = "completed"
    except Exception as exc:
        result.update(status="failed", failure=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        result["elapsed_seconds"] = time.perf_counter() - started
        save(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("all", "geometry", "anchors", "exact-start", "multistep"), default="all")
    parser.add_argument("--layers", type=int, default=LAYERS)
    parser.add_argument("--dts", type=float, nargs="+", default=DTS)
    parser.add_argument("--final-time", type=float, default=FINAL_TIME)
    parser.add_argument("--stage-start-time", type=float, default=STAGE_START_TIME)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.layers, args.dts, args.experiment, args.final_time, args.stage_start_time, args.output)


if __name__ == "__main__":
    main()
