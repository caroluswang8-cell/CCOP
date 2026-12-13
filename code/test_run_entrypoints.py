"""Source-only entry-point tests independent of any archived manuscript data."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
from threadpoolctl import threadpool_limits

import run_case1
from run_case2 import driver_arguments
from run_case3 import requested_gate_status


@pytest.mark.parametrize("name", ["run_case1.py", "run_case2.py", "run_case3.py"])
def test_entrypoint_help_from_an_unrelated_working_directory(name, tmp_path):
    script = Path(__file__).resolve().parent / name
    process = subprocess.run([sys.executable, str(script), "--help"], cwd=tmp_path,
                             text=True, capture_output=True, timeout=60)
    assert process.returncode == 0, process.stderr
    assert "GSOP" in process.stdout


@pytest.mark.parametrize("method", ["sph2", "mls2"])
def test_case2_dispatch_preserves_solver_options(method, tmp_path):
    output = tmp_path / "case.npz"
    driver, args, path = driver_arguments([
        "--method", method, "--branch", "gsop-midpoint", "--output", str(output),
        "--dt", "0.001", "--steps", "30000", "--backend", "cpu"])
    assert driver.name == f"card_piola_pressure_matrixfree_jax_v12_{method}_three_branch_strict.py"
    assert driver.is_file()
    assert args == ["--branch", "ccop-midpoint", "--output", str(output),
                    "--dt", "0.001", "--steps", "30000", "--backend", "cpu"]
    assert path == output


def test_case1_runs_without_input_archives(tmp_path):
    with threadpool_limits(limits=1):
        result = run_case1.run(layers=6, dts=(0.01,), experiment="anchors", output=tmp_path)
    assert result["status"] == "completed"
    assert len(result["anchors"]) == 3
    assert all(case["passed"] for case in result["anchors"])
    stored = json.loads((tmp_path / "case1_results.json").read_text())
    assert stored["anchors"][-1]["terminal_residual"]["rms"] < 1e-10
    assert (tmp_path / "case1_one_step.csv").is_file()


def test_case1_records_multistep_histories(tmp_path):
    with threadpool_limits(limits=1):
        result = run_case1.run(layers=6, dts=(0.01,), experiment="multistep",
                               final_time=0.02, output=tmp_path)
    assert result["status"] == "completed"
    for case in result["multistep"]:
        assert case["passed"]
        assert len(case["step_histories"]) == 2
        assert all(step["history"] for step in case["step_histories"])


def test_case3_does_not_confuse_unrequested_parts_with_failed_gates():
    result = {"analytic_reference": {"passed": True}, "part_2a": {"passed": True},
              "part_2b": None, "part_2c": None}
    assert requested_gate_status(result, "spatial")["passed"]
    assert not requested_gate_status(result, "all")["passed"]
    result["part_2a"]["passed"] = False
    assert not requested_gate_status(result, "spatial")["passed"]


@pytest.mark.parametrize("method", ["sph2", "mls2"])
@pytest.mark.parametrize("branch", ["star-star", "gsop-midpoint"])
def test_case2_two_step_smoke_and_direct_center_pressure(method, branch, tmp_path):
    import numpy as np
    script = Path(__file__).resolve().parent / "run_case2.py"
    archive = tmp_path / "state.npz"
    process = subprocess.run([
        sys.executable, str(script), "--method", method, "--branch", branch,
        "--backend", "cpu", "--resolution", "16", "--dt", "0.002",
        "--steps", "2", "--save-every", "1", "--output", str(archive)],
        cwd=tmp_path, text=True, capture_output=True, timeout=120)
    assert process.returncode == 0, process.stdout + process.stderr
    with np.load(archive, allow_pickle=False) as data:
        assert data["pressure_action_form"].item() == "cofactor-J-FinvT"
        assert data["center_pressure_form"].item() == "physical-pressure-pullback-raw-coefficient"
        assert data["p"].dtype == np.float64
        assert data["times"][-1] == pytest.approx(0.004)
        center = np.argmin(np.linalg.norm(data["x"][0], axis=1))
        np.testing.assert_array_equal(data["center_pressure"], data["p"][:, center])
        assert data["center_pressure_diagnostic"].item() == "direct-material-center-particle"
        assert data["pressure_solved"].tolist() == [False, True, True]
        assert data["J_action_center"].shape == data["pressure_times"].shape
        assert np.min(data["J_action_center"]) > 0
        from extract_case2_center_pressure import extract
        extracted = extract(archive)
        np.testing.assert_array_equal([r["center_pressure"] for r in extracted[1:]], data["p"][1:, center])
        assert np.max(data["rms_D_anchor_after"][1:]) < 1e-10
        assert np.min(data["min_J_action"]) > 0
        assert np.min(data["min_J_terminal"]) > 0
        if branch == "gsop-midpoint":
            assert np.max(data["rms_D_terminal"][1:]) < 1e-10
