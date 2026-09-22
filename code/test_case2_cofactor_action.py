"""Affine cofactor-action regression for both Case 2 comparison drivers."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_matrix


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).resolve().parent
DRIVERS = (
    "card_piola_pressure_matrixfree_jax_v12_sph2_three_branch_strict.py",
    "card_piola_pressure_matrixfree_jax_v12_mls2_three_branch_strict.py",
)


def load_driver(filename):
    spec = importlib.util.spec_from_file_location(Path(filename).stem, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class CofactorActionTest(unittest.TestCase):
    def test_sparse_and_jax_actions_use_the_same_nonunit_jacobian(self):
        F = np.array([[[1.3, 0.2], [-0.1, 0.9]],
                      [[0.8, 0.15], [0.05, 1.4]]], dtype=np.float64)
        invF = np.linalg.inv(F)
        J = np.linalg.det(F)
        grad = np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.float64)
        expected = J[:, None] * np.einsum("nba,nb->na", invF, grad) / 1.2
        physical_only = np.einsum("nba,nb->na", invF, grad) / 1.2
        self.assertGreater(np.max(np.abs(expected - physical_only)), 0.1)

        for filename in DRIVERS:
            with self.subTest(driver=filename):
                cls = load_driver(filename).PiolaPressureSolver
                solver = object.__new__(cls)
                solver.N = 2
                solver.rho0 = 1.2
                solver.dt = 0.01
                solver.Dx_sp = csr_matrix(np.eye(2))
                solver.Dy_sp = csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
                solver.unknown_idx_np = np.arange(2)
                solver._require_admissible_geometry = lambda x, label: (F, invF, J, 2.0)
                G, returned_J, _ = solver._assemble_pressure_G_sparse(np.zeros((2, 2)))
                p = np.array([1.0, 2.0])
                sparse_action = np.column_stack(((G @ p)[:2], (G @ p)[2:]))
                np.testing.assert_allclose(sparse_action, expected, rtol=1e-14, atol=1e-14)
                np.testing.assert_allclose(returned_J, J)

                solver.args = SimpleNamespace(
                    placement="midpoint", theta=0.5, geometry_iters=2,
                    position_correction=0.5,
                )
                solver._unpack_jax = lambda p_u: p_u
                solver._grad_X_p = lambda p_full: jnp.asarray(grad)
                geometry = lambda x: (jnp.asarray(F), jnp.asarray(invF), jnp.asarray(J))
                if "sph2" in filename:
                    solver._sph_F = geometry
                else:
                    solver._mls_F = geometry
                x_n = jnp.zeros((2, 2), dtype=jnp.float64)
                x_star = jnp.zeros((2, 2), dtype=jnp.float64)
                u_star = jnp.zeros((2, 2), dtype=jnp.float64)
                _, _, raw_g, u_T, x_T = solver._compute_state_from_p(
                    jnp.asarray(p), x_n, u_star, x_star, 1.0,
                )
                np.testing.assert_allclose(np.asarray(raw_g) / 1.2, expected,
                                           rtol=1e-14, atol=1e-14)
                np.testing.assert_allclose(np.asarray(u_T), -0.01 * expected,
                                           rtol=1e-14, atol=1e-14)
                np.testing.assert_allclose(np.asarray(x_T), -0.5e-4 * expected,
                                           rtol=1e-14, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
