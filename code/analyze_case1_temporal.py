"""Summarize current Case 1 results without recomputing states or fitting floors."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def fit_rate(dts, values):
    dts, values = np.asarray(dts, float), np.abs(np.asarray(values, float))
    if len(dts) < 3 or np.any(~np.isfinite(values)) or np.any(values <= 0):
        return None
    return {
        "least_squares": float(np.polyfit(np.log(dts), np.log(values), 1)[0]),
        "consecutive": (np.log(values[:-1] / values[1:]) /
                        np.log(dts[:-1] / dts[1:])).tolist(),
    }


def summarize(result):
    if result["status"] != "completed":
        raise ValueError("Cannot report convergence for an incomplete/failed run")
    rows, rates = [], []
    for group, selector in (("geometry", "theta"), ("anchors", "anchor")):
        for value in sorted({r[selector] for r in result[group]}):
            cases = sorted((r for r in result[group] if r[selector] == value),
                           key=lambda r: -r["dt"])
            metrics = {
                "terminal_residual_rms": [r["terminal_residual"]["rms"] for r in cases],
                "source_mismatch_rms": [r["terminal_residual"]["source_mismatch_rms"] for r in cases],
                "delta_K_pressure": [r["energy"]["delta_K_pressure"] for r in cases],
            }
            if group == "geometry":
                metrics.update(
                    d_Pi=[r["projector"]["projector_distance_from_T_mass_norm"] for r in cases],
                    phi_radians=[r["projector"]["maximum_principal_angle_radians"] for r in cases])
            for metric, values in metrics.items():
                floor = (metric in ("terminal_residual_rms", "source_mismatch_rms") and
                         (group == "geometry" or value == "T")) or (
                         metric in ("d_Pi", "phi_radians") and value == 1.0)
                dts = [r["dt"] for r in cases]
                rates.append({"experiment": group, selector: value, "metric": metric,
                              "rate": None if floor else fit_rate(dts, values),
                              "note": "solver floor/identical operators: no rate fitted" if floor else
                                      "absolute-value log fit; signed samples retained"})
                for dt, sample in zip(dts, values):
                    rows.append({"experiment": group, "parameter": selector, "value": value,
                                 "dt": dt, "metric": metric, "sample": sample})
    return {"configuration": result["configuration"], "rates": rates, "samples": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = summarize(json.loads(args.input.read_text(encoding="utf-8")))
    output = args.output or args.input.with_name("case1_temporal_summary.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    if result["samples"]:
        with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(result["samples"][0]))
            writer.writeheader()
            writer.writerows(result["samples"])
    print(output)


if __name__ == "__main__":
    main()
