"""Extract the actual center particle, never center_pressure_fit.

New cofactor archives: p_c is read unchanged. Legacy native-gradient AFFINE
archives: pi_c/J_action,c is available only by explicit convention selection.
A legacy Jacobian CSV must contain source_archive, pressure_time and
J_action_center. This tool never reconstructs intermediate geometry from
sparsely saved positions or guesses a convention from a filename.
"""
import argparse
import csv
from pathlib import Path

import numpy as np


def scalar(data, key, default=None):
    return np.asarray(data[key]).item() if key in data else default


def extract(path, convention="auto", jacobian_csv=None):
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        x0 = np.asarray(data["X"] if "X" in data else data["x"][0], float)
        pressure = np.asarray(data["p"], float)
        index = int(scalar(data, "center_idx", np.argmin(np.linalg.norm(x0, axis=1))))
        if not 0 <= index < len(x0) or np.linalg.norm(x0[index]) > 1e-12 * max(1., np.max(np.linalg.norm(x0, axis=1))):
            raise ValueError("Archive has no actual material particle at the origin")
        if pressure.ndim != 2 or pressure.shape[1] != len(x0):
            raise ValueError("Expected p[frame, particle]")
        point = pressure[:, index]
        times = np.asarray(data["pressure_times"], float)
        if times.shape != point.shape or np.any(~np.isfinite(times)) or np.any(np.diff(times) <= 0):
            raise ValueError("Pressure times are not strictly ordered and frame-aligned")
        if "center_pressure" in data and not np.array_equal(point, data["center_pressure"], equal_nan=True):
            raise ValueError("Stored center_pressure differs from the actual particle value")
        declared = scalar(data, "pressure_action_form")
        if convention == "auto":
            if declared != "cofactor-J-FinvT":
                raise ValueError("Unknown pressure convention: explicitly select cofactor or legacy-native-affine")
            convention = "cofactor"
        if convention not in ("cofactor", "legacy-native-affine"):
            raise ValueError("Unknown pressure convention")
        if declared == "cofactor-J-FinvT" and convention != "cofactor":
            raise ValueError("Refusing to divide a cofactor coefficient by J a second time")
        solved = np.asarray(data["pressure_solved"], bool) if "pressure_solved" in data else times > 0
        if solved.shape != point.shape or np.any(~np.isfinite(point[solved])):
            raise ValueError("Invalid pressure on a solved output frame")
        jacobian = np.asarray(data["J_action_center"], float) if "J_action_center" in data else None
        if jacobian_csv is not None:
            with Path(jacobian_csv).open(newline="", encoding="utf-8-sig") as stream:
                records = [r for r in csv.DictReader(stream) if r["source_archive"] == path.name]
            table_times = np.array([float(r["pressure_time"]) for r in records])
            table_j = np.array([float(r["J_action_center"]) for r in records])
            if table_times.shape != times.shape or not np.allclose(table_times, times, rtol=0, atol=1e-11):
                raise ValueError("Jacobian CSV frames do not match pressure_times")
            if jacobian is not None and not np.allclose(jacobian, table_j, rtol=1e-12, atol=1e-14, equal_nan=True):
                raise ValueError("Conflicting action Jacobians")
            jacobian = table_j
        if jacobian is not None and (jacobian.shape != point.shape or
                np.any(~np.isfinite(jacobian[solved])) or np.any(jacobian[solved] <= 0)):
            raise ValueError("Invalid action Jacobian")
        if convention == "legacy-native-affine" and jacobian is None:
            raise ValueError("Legacy conversion requires frame-aligned action Jacobians")
        if convention == "legacy-native-affine" and "action_J_relative_spread" in data:
            spread = np.asarray(data["action_J_relative_spread"], float)
            if spread.shape != point.shape or np.any(~np.isfinite(spread[solved])) or np.any(spread[solved] > 1e-8):
                raise ValueError("Legacy scalar conversion is restricted to spatially uniform affine J")
        values = point.copy()
        if convention == "legacy-native-affine":
            values[solved] /= jacobian[solved]
        values[~solved] = np.nan
        branch = str(scalar(data, "branch", "unknown"))
        label = "Matched star-star" if branch == "star-star" else "GSOP midpoint" if branch in ("ccop-midpoint", "gsop-midpoint") else branch
        reference = np.asarray(data["center_pressure_ref"], float) if "center_pressure_ref" in data else np.full_like(point, np.nan)
        if reference.shape != point.shape:
            raise ValueError("Reference pressure is not frame-aligned")
        return [{"source_archive": path.name, "branch": branch, "label": label,
                 "dt": scalar(data, "dt"), "pressure_time": float(t), "center_idx": index,
                 "pressure_solved": bool(solved[k]), "pressure_convention": convention,
                 "center_pressure_stored_point": float(point[k]),
                 "J_action_center": float(jacobian[k]) if jacobian is not None else None,
                 "center_pressure": float(values[k]), "center_pressure_reference": float(reference[k])}
                for k, t in enumerate(times)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--convention", choices=("auto", "cofactor", "legacy-native-affine"), default="auto")
    parser.add_argument("--jacobian-csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/case2/center_pressure.csv"))
    args = parser.parse_args()
    rows = [r for path in args.archives for r in extract(path, args.convention, args.jacobian_csv)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(args.output)


if __name__ == "__main__":
    main()
