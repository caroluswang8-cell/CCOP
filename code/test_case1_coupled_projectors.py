"""Self-contained paired-projector regression; no archived data required."""
import numpy as np
import scipy.linalg as la
import pytest
from threadpoolctl import threadpool_limits

from case1_coupled_projector_audit import paired_projectors
import test1_affine_free_boundary as affine


def test_induced_norms_against_explicit_dense_matrices():
    rng = np.random.default_rng(20261109)
    d = rng.standard_normal((3, 9))
    gt = d.T + 0.03 * rng.standard_normal((9, 3))
    g = gt + 0.04 * rng.standard_normal((9, 3))
    mass = np.exp(rng.uniform(-1, 1, 9))
    with threadpool_limits(limits=1):
        result, p, pt = paired_projectors(d, g, gt, mass, np.ones(3), np.ones(3))
    root = np.sqrt(mass)
    wp, wt = [root[:, None] * x / root[None, :] for x in (p, pt)]
    assert result["projector_mass_norm"] == pytest.approx(la.svdvals(wp)[0], abs=2e-13)
    assert result["terminal_reference_projector_mass_norm"] == pytest.approx(la.svdvals(wt)[0], abs=2e-13)
    assert result["projector_distance_from_T_mass_norm"] == pytest.approx(la.svdvals(wp - wt)[0], abs=2e-13)
    assert la.norm(d @ p) < 1e-12 and la.norm(d @ pt) < 1e-12


def test_singular_pair_is_rejected():
    d = np.array([[1., 0., 0.], [0., 1., 0.]])
    g = np.array([[1., 1.], [0., 0.], [0., 0.]])
    with pytest.raises(ValueError, match="Rank-deficient"):
        paired_projectors(d, g, g, np.ones(3), np.ones(2), np.ones(2))


@pytest.mark.parametrize("theta", [0.0, 0.5, 1.0])
def test_paired_projector_at_its_own_coupled_geometry(theta):
    with threadpool_limits(limits=1):
        disc = affine.build_discretization(6)
        u0 = np.column_stack((disc.points[:, 0], -disc.points[:, 1]))
        identity = np.broadcast_to(np.eye(2), (len(disc.points), 2, 2)).copy()
        case = affine.solve_step(disc, disc.points, u0, 0.02, theta,
                                 disc.D_q0, disc.D_strong0, disc.G0,
                                 identity, disc.volume, anchor="T")
        assert case["passed"]
        diag, p, pt = paired_projectors(
            case["D_q_terminal"], case["G_theta"], case["G_terminal"],
            np.repeat(disc.volume, 2),
            disc.volume[disc.interior] * case["terminal_geometry"]["J"][disc.interior],
            disc.volume[disc.interior])
        for key in ("placed_projector_algebra", "terminal_reference_projector_algebra"):
            assert max(diag[key].values()) < 1e-10
        assert np.max(np.abs(p @ u0.ravel() - case["velocity"].ravel())) < 1e-10
        assert np.max(np.abs(case["D_q_terminal"] @ (pt @ u0.ravel()))) < 1e-10
        assert diag["placed_response"]["rank"]["1e-12"] == diag["pressure_dofs"]
        if theta == 1.0:
            assert diag["projector_distance_from_T_mass_norm"] < 1e-12
            assert diag["maximum_principal_angle_radians"] < 1e-12
        else:
            assert diag["projector_distance_from_T_mass_norm"] > 1e-4
