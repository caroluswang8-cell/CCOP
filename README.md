# Geometry-Separated Oblique Projection for Lagrangian Incompressible Flow

**GSOP — computational source code for Cases 1–3.**

The incompressibility target is evaluated on the end-of-step geometry; the
pressure action is evaluated on its assigned geometry. The full-operator
transport used by Cases 1 and 3 is

\[
D_T=J_T^{-1}D_n(J_TF_T^{-1}\,\cdot),\qquad
G_\theta=J_\theta F_\theta^{-T}G_n,
\]

with accepted operators committed to the next step. The transported scalar
derivative reconstructs geometry; it does not replace the production
divergence. Case 2 uses the same **cofactor pressure-action convention**, with
its fixed-material SPH2 or MLS2 reconstruction.

This repository tracks source, dependencies, run instructions, and automated
tests. Manuscripts, figures, simulation archives, and generated outputs are
not tracked. Existing module names and the `ccop-midpoint` branch identifier
are retained for compatibility; the project is now named GSOP.

## Cases and entry points

| Case | Experiment | Entry point |
|---|---|---|
| 1 | Force-free affine flow: constraint geometry, pressure-action geometry, paired projectors, exact-start audit, and multistep trajectories | `code/run_case1.py` |
| 2 | Long-time matched star–star versus GSOP midpoint comparison, with SPH2 and MLS2 realizations | `code/run_case2.py` |
| 3 | Differential vortex: prescribed nonaffine map, exact-increment transport, and numerical evolution | `code/run_case3.py` |

The file historically named `test2_differential_vortex.py` implements
**Case 3**, not the long-time affine Case 2. See [CODE_MANIFEST.md](CODE_MANIFEST.md)
for the dependency map.

## Installation and tests

Python 3.11 is used by CI. In a PyCharm terminal at the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Select `.venv/Scripts/python.exe` as the PyCharm project interpreter.
All three entry points can also be run directly with PyCharm's Run command.
Case 2 requires JAX in actual float64 mode and aborts if that requirement is
not met. The tests include both JAX and sparse cofactor actions at nonunit
Jacobians, rather than testing only the identity geometry.

## Case 1 — common fixed cloud and time-step family

```powershell
python code/run_case1.py --experiment all
python code/analyze_case1_temporal.py outputs/case1/case1_results.json
```

Defaults are `h=1/18` (`--layers 18`) and
`dt=0.02,0.01,0.005,0.0025` for all experiments:

- `geometry`: 21 independently coupled solutions, `theta=0,0.05,...,1`,
  and paired-projector diagnostics on each solution's own end-of-step geometry;
- `anchors`: current, predictor, and end-of-step constraint geometries at
  `theta=0.5`;
- `exact-start`: one-step action-stage audit from the exact state at `t=0.2`;
- `multistep`: `theta=0.5,1`, advanced to `T=0.5`.

Choose one with `--experiment geometry`, for example. No archived results are
required. JSON and CSV are written under `outputs/case1/`; partial results are
saved if a gate fails. Dense projector diagnostics are deliberately more
expensive than a pressure solve.

The matrix is defined once in `code/case1_configuration.py`. Geometry scans,
exact-start tests and multistep trajectories share the four time steps, but
answer different questions. The multistep runs take 25, 50, 100 and 200 steps
per geometry to reach `T=0.5` (750 accepted steps across both geometries).
Running `test1_affine_free_boundary.py` directly in PyCharm now launches this
same current experiment; the historical spatial-validation driver requires
the explicit `--legacy-validation` flag. Its old figures are not the current
Case 1 figures. The analysis command reports signed work samples, projector
distance and angle rates; it does not fit a rate to solver-floor closure or
identical endpoint projectors. At least three levels are required for a fit.

## Case 2 — cofactor action in both matched branches

```powershell
python -u code/run_case2.py --method sph2 --branch star-star --backend cpu --output outputs/case2/sph2_star_star_dt0p002.npz
python -u code/run_case2.py --method sph2 --branch gsop-midpoint --backend cpu --output outputs/case2/sph2_gsop_midpoint_dt0p002.npz
python -u code/run_case2.py --method mls2 --branch star-star --backend cpu --output outputs/case2/mls2_star_star_dt0p002.npz
python -u code/run_case2.py --method mls2 --branch gsop-midpoint --backend cpu --output outputs/case2/mls2_gsop_midpoint_dt0p002.npz
```

Defaults: `R=0.5`, `dx=0.01`, `R/dx=50`, `dt=0.002`, `steps=15000`,
and final physical time `T=30`. To use `dt=0.001` or `0.0005` at the same
final time, also set `--steps 30000` or `60000`, respectively.

Both implementations use
`G_alpha p = J_alpha F_alpha^(-T) Grad_X p / rho0` in the sparse solve,
nonlinear residual/JVP, and final rebuild. `star-star` closes the predictor
constraint; `gsop-midpoint` closes the end-of-step constraint and uses midpoint
action geometry. The optional `terminal-terminal` branch is retained as a
development control, not the principal Case 2 comparison.

For newly computed cofactor runs, `p` is the solved pressure coefficient
(the material pullback of physical pressure). `center_pressure` is its
**direct value at the center particle**, without multiplying or dividing by
`J_alpha`. `center_pressure_fit` is a separate quadratic-fit diagnostic.
The archive explicitly records `pressure_action_form` and `center_pressure_form`.
It also saves `J_action_center` at the action geometry of each pressure output,
and `pressure_solved` distinguishes the initial placeholder from solved values.

### Direct center-particle pressure (no quadratic fit)

```powershell
python code/extract_case2_center_pressure.py outputs/case2/sph2_star_star_dt0p002.npz outputs/case2/sph2_gsop_midpoint_dt0p002.npz --output outputs/case2/center_pressure.csv
```

The extractor reads `p[:, center_idx]`, verifies that the label is the actual
origin particle, and uses `pressure_times`, not end-of-step output times.
The comparator label is **Matched star-star**. `center_pressure_fit` remains
an optional archived diagnostic and is never a fallback for this extraction.

For previously generated **native-gradient affine** archives, the established
coefficient conversion is `p_c = pi_c / J_action,c`. Select it explicitly and
supply the previously audited, frame-aligned Jacobian CSV if the archive lacks
`J_action_center`:

```powershell
python code/extract_case2_center_pressure.py old_run.npz --convention legacy-native-affine --jacobian-csv case2_center_pressure_source.csv --output outputs/case2/legacy_center_pressure.csv
```

The CSV must contain `source_archive`, `pressure_time`, and `J_action_center`.
No fit, frame interpolation, or Jacobian reconstruction from sparsely saved
positions is performed. Unknown archive conventions require an explicit
selection; cofactor-labelled archives cannot use the legacy division. New
cofactor results **must not be divided by J again**. The legacy conversion is
restricted to affine, spatially uniform Jacobians, not a general nonaffine
pressure transformation. The extractor writes a new CSV and never rewrites
the input NPZ.

Details: [SPH2](code/README_sph2_three_branch_strict.md) and
[MLS2](code/README_mls2_three_branch_strict.md).

## Case 3 — nonaffine differential vortex

```powershell
python code/run_case3.py --phase spatial
python code/run_case3.py --phase transport
python code/run_case3.py --phase all --production-matrix full
```

`transport` first runs the spatial gate; `evolution` and `all` run the spatial
and transport gates before numerical evolution. `--quick` selects the existing
reduced diagnostic matrix, not the complete refinement study. JSON and CSV
are written under `outputs/case3/`. The historical `2a/2b/2c` JSON keys are kept
for compatibility and correspond to Case 3's spatial/transport/evolution parts.

## Validation scope

CI runs deterministic small numerical tests, not the full long-time or
refinement matrix. Tests verify analytic references, reconstruction, pressure
rank, represented closure, projector algebra, transport, and pressure work.
Passing CI is not a substitute for rerunning the full study. The computational
drivers retain their existing acceptance tolerances and report failed gates;
no regularization or acceptance-threshold changes are introduced by these
entry points.
