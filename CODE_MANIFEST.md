# GSOP computational source map

Project: **Geometry-Separated Oblique Projection for Lagrangian Incompressible Flow**.

| Case | Entry point | Numerical implementation | Regression tests |
|---|---|---|---|
| 1: affine mechanism and trajectories | `code/run_case1.py` | `test1_affine_free_boundary.py`, `case1_coupled_projector_audit.py` | `test_test1_affine_free_boundary.py`, `test_case1_coupled_projectors.py` |
| 2: matched long-time comparison | `code/run_case2.py` | `card_piola_pressure_matrixfree_jax_v12_sph2_three_branch_strict.py`, MLS2 counterpart | `test_case2_cofactor_action.py` |
| 3: nonaffine differential vortex | `code/run_case3.py` | `test2_differential_vortex.py` | `test_test2_differential_vortex.py` |

Shared modules:

- `gmls_material.py`: fixed material GMLS derivatives.
- `material_clouds.py`: disk particles, material boundary labels, and polygon area.
- `ccop_time_integrators.py`: conservative implicit-midpoint force predictor.
- `constant_translation_audit.py`: additional prescribed-map consistency check.
- `test_run_entrypoints.py`: standalone entry-point and source-only checks.

Case 2's strict SPH2/MLS2 drivers are self-contained. Their sparse pressure
action, JAX residual, and hard rebuild all contain the action Jacobian.
The `ccop-midpoint` legacy identifier maps to GSOP midpoint; module and output
field names are retained so existing callers remain valid.

Generated data, figures, manuscripts, and local revision archives are ignored.
The entry points regenerate numerical outputs without reading those archives.
