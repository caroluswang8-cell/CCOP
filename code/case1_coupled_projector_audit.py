"""Case 1: compare paired projectors at each independently coupled state.

No production equation or tolerance is changed. The default operation reads
accepted states and only computes matrix diagnostics. A sweep replay is
available exclusively through the explicit --recompute-sweep flag.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from threadpoolctl import threadpool_limits

import test1_affine_free_boundary as production

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "outputs" / "case1_projectors"


def paired_projectors(d, g, gt, mass, test_mass, pressure_mass):
    """All comparisons use one D and the same fixed material velocity mass.

    Operator norms are induced M_U norms. Principal angles use orthonormal
    bases of M_U^(1/2) range(G). No adjointness is assumed. SVD is diagnostic
    only; pressure and projector applications use ordinary square sparse LU.
    """
    d = sp.csr_matrix(d)
    g, gt = sp.csr_matrix(g), sp.csr_matrix(gt)
    nv, nq = g.shape
    if d.shape != (nq, nv) or gt.shape != g.shape:
        raise ValueError("Incompatible square pressure/constraint spaces")
    root = np.sqrt(np.asarray(mass))
    if np.min(root) <= 0 or np.min(test_mass) <= 0 or np.min(pressure_mass) <= 0:
        raise ValueError("Riesz masses must be positive")
    dd, gg, tt = d.toarray(), g.toarray(), gt.toarray()
    rw = dd / root[None, :]
    qd, _ = la.qr(rw.T, mode="economic")
    qg, _ = la.qr(root[:, None] * gg, mode="economic")
    qt, _ = la.qr(root[:, None] * tt, mode="economic")
    matrices, projectors, spectra = [], [], []
    for action in (g, gt):
        response = (d @ action).tocsc()
        normalized = np.sqrt(test_mass)[:, None] * response.toarray() / np.sqrt(pressure_mass)[None, :]
        singular = la.svdvals(normalized)
        ranks = {str(tol): int(np.count_nonzero(singular > tol * singular[0]))
                 for tol in (1e-8, 1e-10, 1e-12)}
        if ranks["1e-12"] != nq:
            raise ValueError("Rank-deficient pressure response; no projector accepted")
        lu = sla.splu(response)
        projector = np.eye(nv) - action @ lu.solve(dd)
        matrices.append(response)
        projectors.append(np.asarray(projector))
        spectra.append({"singular_values": singular, "rank": ranks,
                        "sigma_min": float(singular[-1]), "sigma_max": float(singular[0]),
                        "condition": float(singular[0] / singular[-1])})
    p, pt = projectors
    wp = root[:, None] * p / root[None, :]
    wt = root[:, None] * pt / root[None, :]
    # (P-P_T) has row space contained in row(D M_U^-1/2), so the
    # rectangular SVD below gives its exact induced norm, not a power estimate.
    distance = float(la.svdvals((wp - wt) @ qd)[0])
    residual_basis = qg - qt @ (qt.T @ qg)
    sine = float(la.svdvals(residual_basis)[0])
    angle = float(np.arcsin(np.clip(sine, 0.0, 1.0)))
    norms = [float(1.0 / la.svdvals(qd.T @ q)[-1]) for q in (qg, qt)]
    algebra = []
    for projector, action in ((p, gg), (pt, tt)):
        algebra.append({
            "closure_relative_frobenius": float(la.norm(dd @ projector) / la.norm(dd)),
            "idempotence_relative_frobenius": float(la.norm(projector @ projector - projector) / la.norm(projector)),
            "action_annihilation_relative_frobenius": float(la.norm(projector @ action) / la.norm(action)),
        })
    if max(value for item in algebra for value in item.values()) > 1e-10:
        raise ValueError("Frozen-projector algebra failed")
    return {
        "pressure_dofs": nq, "velocity_component_dofs": nv,
        "projector_distance_from_T_mass_norm": distance,
        "maximum_principal_angle_radians": angle,
        "maximum_principal_angle_degrees": float(np.degrees(angle)),
        "projector_mass_norm": norms[0], "terminal_reference_projector_mass_norm": norms[1],
        "placed_response": spectra[0], "terminal_reference_response": spectra[1],
        "placed_projector_algebra": algebra[0], "terminal_reference_projector_algebra": algebra[1],
    }, p, pt


def run(layers, projector_layers, dt, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    records, energy_rows, projector_rows = [], [], []
    started = time.perf_counter()
    for level in layers:
        disc = production.build_discretization(level)
        x0 = disc.points
        u0 = np.column_stack((x0[:, 0], -x0[:, 1]))
        identity = np.broadcast_to(np.eye(2), (len(x0), 2, 2)).copy()
        reference_position = None
        for theta in production.THETA_VALUES:
            case = production.solve_step(disc, x0, u0, dt, theta, disc.D_q0,
                                         disc.D_strong0, disc.G0, identity, disc.volume, anchor="T")
            if not case["passed"]:
                raise RuntimeError(f"Coupled solve failed: h=1/{level}, theta={theta}")
            record = production.public_step(case, include_fields=True)
            record["layers"] = level
            energy_rows.append({"layers": level, "dt": dt, "theta": theta,
                                "delta_K_pressure": case["energy"]["delta_K_pressure"],
                                "terminal_residual_rms": case["terminal_residual"]["rms"]})
            if level in projector_layers:
                diagnostic, p, pt = paired_projectors(
                    case["D_q_terminal"], case["G_theta"], case["G_terminal"],
                    np.repeat(disc.volume, 2),
                    disc.volume[disc.interior] * case["terminal_geometry"]["J"][disc.interior],
                    disc.volume[disc.interior])
                projection_match = p @ u0.ravel() - case["velocity"].ravel()
                diagnostic["projected_predictor_velocity_max_defect"] = float(np.max(np.abs(projection_match)))
                if diagnostic["projected_predictor_velocity_max_defect"] > 1e-10:
                    raise RuntimeError("Frozen projector does not reproduce the actual accepted velocity")
                # This is the local endpoint reference applied to the predictor;
                # it is not a separately coupled theta=1 state.
                diagnostic["reference_velocity"] = (pt @ u0.ravel()).reshape(-1, 2)
                record["coupled_projector"] = diagnostic
                projector_rows.append({
                    "layers": level, "dt": dt, "theta": theta,
                    **{key: diagnostic[key] for key in (
                        "projector_distance_from_T_mass_norm", "maximum_principal_angle_degrees",
                        "maximum_principal_angle_radians", "projector_mass_norm",
                        "terminal_reference_projector_mass_norm")},
                    "cross_sigma_min": diagnostic["placed_response"]["sigma_min"],
                    "cross_condition": diagnostic["placed_response"]["condition"],
                    "terminal_residual_rms": case["terminal_residual"]["rms"],
                })
            if theta == 0.5:
                reference_position = case["position"].copy()
            records.append(record)
            print(f"h=1/{level}, theta={theta:.2f}: closure={case['terminal_residual']['rms']:.3e}", flush=True)
        for record in records:
            if record["layers"] == level:
                record["position_rms_difference_from_midpoint_branch"] = production.vector_rms(
                    np.asarray(record["position"]) - reference_position, disc.volume)
    result = {
        "definition": "paired projectors at each independently coupled terminal geometry",
        "dt": dt, "layers": list(layers), "projector_layers": list(projector_layers),
        "velocity_mass": "fixed material masses, interleaved components",
        "reference": "same D_T(theta), terminal G_T(theta); no second nonlinear solve",
        "production_equations_unchanged": True,
        "cases": records,
        "theta_sweep": {"sweeps": [{"layers": level, "dt": dt,
            "cases": [row for row in records if row["layers"] == level]} for level in layers]},
        "coupled_projector_audit": {"rows": projector_rows, "layers": list(projector_layers)},
        "elapsed_seconds": time.perf_counter() - started,
    }
    (outdir / "case1_coupled_projector_results.json").write_text(
        json.dumps(production.ready(result), indent=2, allow_nan=False), encoding="utf-8")
    for filename, rows in (("case1_coupled_projector.csv", projector_rows), ("case1_pressure_work.csv", energy_rows)):
        with (outdir / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return result


def postprocess(source, levels, outdir):
    """No time advancement: rebuild matrices from stored accepted geometry."""
    data = json.loads(source.read_text(encoding="utf-8"))
    cases = data.get("cases")
    if cases is None:
        cases = [dict(case, layers=sweep["layers"])
                 for sweep in data["theta_sweep"]["sweeps"] for case in sweep["cases"]]
    rows, details = [], []
    for level in levels:
        disc = production.build_discretization(level)
        selected = sorted([case for case in cases if case["layers"] == level], key=lambda c: c["theta"])
        if len(selected) != 21 or not np.allclose([c["theta"] for c in selected], production.THETA_VALUES):
            raise ValueError("Each selected level must contain all 21 coupled states")
        for case in selected:
            if not case.get("passed", False):
                raise ValueError("Cannot postprocess a rejected state")
            theta, dt = case["theta"], case["dt"]
            summary = case.get("terminal_geometry_summary", {})
            if "F" in summary:
                ft = np.asarray(summary["F"], dtype=np.float64)
            elif "position" in case:
                identity = np.broadcast_to(np.eye(2), (len(disc.points), 2, 2))
                ft = production.relative_geometry(disc.derivative,
                    np.asarray(case["position"]) - disc.points, identity)["F"]
            else:
                raise ValueError("Accepted positions or F fields are required; scalar CSVs are insufficient")
            fa = np.eye(2) + theta * (ft - np.eye(2))
            it, jt = production.inverse_raw(ft)
            ia, ja = production.inverse_raw(fa)
            if min(np.min(jt), np.min(ja)) <= production.ADMISSIBLE_J:
                raise ValueError("Nonpositive or inadmissible raw Jacobian")
            d = production.transport_divergence_sparse(disc.D_q0, it, jt, disc.interior)
            g = production.transport_action_sparse(disc.G0, ia, ja)
            gt = production.transport_action_sparse(disc.G0, it, jt)
            diagnostic, p, pt = paired_projectors(d, g, gt, np.repeat(disc.volume, 2),
                disc.volume[disc.interior] * jt[disc.interior], disc.volume[disc.interior])
            if "velocity_star" in case and "velocity" in case:
                defect = p @ np.asarray(case["velocity_star"]).ravel() - np.asarray(case["velocity"]).ravel()
                diagnostic["projected_predictor_velocity_max_defect"] = float(np.max(np.abs(defect)))
                if diagnostic["projected_predictor_velocity_max_defect"] > 1e-10:
                    raise ValueError("Stored velocity and reconstructed accepted projector disagree")
            scalar_keys = ("projector_distance_from_T_mass_norm", "maximum_principal_angle_degrees",
                           "maximum_principal_angle_radians", "projector_mass_norm",
                           "terminal_reference_projector_mass_norm")
            row = {"layers": level, "dt": dt, "theta": theta,
                   **{key: diagnostic[key] for key in scalar_keys},
                   "cross_sigma_min": diagnostic["placed_response"]["sigma_min"],
                   "cross_condition": diagnostic["placed_response"]["condition"],
                   "terminal_residual_rms": case["terminal_residual"]["rms"]}
            rows.append(row)
            details.append({**row, "diagnostics": diagnostic})
            print(f"Postprocessed h=1/{level}, theta={theta:.2f}", flush=True)
    outdir.mkdir(parents=True, exist_ok=True)
    result = {"definition": "paired projectors at each independently coupled accepted state",
              "time_advancement_performed": False, "coupled_projector_audit": {"rows": rows},
              "cases": details}
    (outdir / "case1_coupled_projector_postprocessing.json").write_text(
        json.dumps(production.ready(result), indent=2, allow_nan=False), encoding="utf-8")
    # Minimal reusable input archive; all 21 accepted states are retained.
    state_keys = ("layers", "theta", "dt", "passed", "position", "velocity", "velocity_star",
                  "pressure", "terminal_residual", "terminal_geometry_summary", "history")
    states = [{key: case[key] for key in state_keys if key in case}
              for case in cases if case["layers"] in levels]
    (outdir / "case1_accepted_states.json").write_text(
        json.dumps({"cases": states}, allow_nan=False), encoding="utf-8")
    with (outdir / "case1_coupled_projector.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", nargs="+", type=int, default=[18])
    parser.add_argument("--projector-layers", nargs="+", type=int, default=[18])
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    default_source = DEFAULT_OUT / "case1_accepted_states.json"
    if not default_source.is_file():
        default_source = DEFAULT_OUT / "case1_coupled_projector_results.json"
    parser.add_argument("--from-results", type=Path, default=default_source)
    parser.add_argument("--recompute-sweep", action="store_true",
                        help="explicitly replay the unchanged production sweep; not needed for postprocessing")
    args = parser.parse_args()
    if not set(args.projector_layers).issubset(args.layers):
        parser.error("projector layers must be included in --layers")
    with threadpool_limits(limits=1):
        if args.recompute_sweep:
            run(args.layers, args.projector_layers, args.dt, args.outdir)
        else:
            if not args.from_results.is_file():
                parser.error("Provide --from-results with stored coupled states; no simulation is run implicitly")
            postprocess(args.from_results, args.projector_layers, args.outdir)


if __name__ == "__main__":
    main()
