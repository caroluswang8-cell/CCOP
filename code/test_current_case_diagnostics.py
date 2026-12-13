"""Regression of the final common-dt matrix and direct center-pressure convention."""
import csv
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import case1_configuration as config
import run_case1
import test1_affine_free_boundary as affine
from analyze_case1_temporal import fit_rate
from extract_case2_center_pressure import extract


def test_common_case1_time_family():
    assert config.DTS == (.02, .01, .005, .0025)
    assert affine.ANCHOR_DTS == affine.MULTISTEP_DTS == affine.STAGE_DTS == run_case1.DTS == config.DTS
    assert config.LAYERS == 18
    assert config.configuration()["multistep_counts"] == [25, 50, 100, 200]
    assert len(config.THETAS) == 21


def test_direct_kernel_entry_uses_current_runner(tmp_path):
    path = Path(__file__).with_name("test1_affine_free_boundary.py")
    result = subprocess.run([sys.executable, str(path), "--help"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "--experiment" in result.stdout and "--dts" in result.stdout


def test_rate_requires_three_levels_and_preserves_signed_scaling():
    dts = np.asarray(config.DTS)
    assert fit_rate(dts, -3 * dts**2)["least_squares"] == pytest.approx(2.)
    assert fit_rate(dts[:2], dts[:2]) is None
    assert fit_rate(dts, np.zeros(4)) is None


def make_archive(path, cofactor=True, **updates):
    values = dict(X=np.array([[0., 0.], [1., 0.]]), center_idx=np.array([0]),
                  p=np.array([[0., 0.], [2., 7.], [4., 9.]]),
                  center_pressure=np.array([0., 2., 4.]),
                  center_pressure_fit=np.array([100., 200., 400.]),
                  pressure_times=np.array([0., .01, .03]),
                  pressure_solved=np.array([False, True, True]),
                  J_action_center=np.array([1., 2., 4.]),
                  branch=np.array(["star-star"]))
    if cofactor:
        values["pressure_action_form"] = np.array(["cofactor-J-FinvT"])
    values.update(updates)
    np.savez(path, **values)


def test_cofactor_pressure_is_direct_not_fit_or_rescaled(tmp_path):
    path = tmp_path / "current.npz"
    make_archive(path)
    rows = extract(path)
    assert [r["center_pressure"] for r in rows[1:]] == [2., 4.]
    assert np.isnan(rows[0]["center_pressure"])
    assert rows[1]["label"] == "Matched star-star"
    with pytest.raises(ValueError, match="second time"):
        extract(path, "legacy-native-affine")


def test_legacy_conversion_is_explicit_and_exactly_once(tmp_path):
    path = tmp_path / "legacy.npz"
    make_archive(path, cofactor=False)
    with pytest.raises(ValueError, match="Unknown pressure convention"):
        extract(path)
    assert [r["center_pressure"] for r in extract(path, "legacy-native-affine")[1:]] == [1., 1.]


@pytest.mark.parametrize("updates,match", [
    ({"center_pressure": np.array([0., 20., 40.])}, "differs"),
    ({"X": np.array([[.1, 0.], [1., 0.]])}, "origin"),
    ({"J_action_center": np.array([1., -1., 1.])}, "Jacobian"),
    ({"pressure_times": np.array([0., .03, .01])}, "ordered"),
])
def test_invalid_center_data_are_rejected(tmp_path, updates, match):
    path = tmp_path / "bad.npz"
    make_archive(path, **updates)
    with pytest.raises(ValueError, match=match):
        extract(path)


def test_external_jacobian_frames_must_align(tmp_path):
    path = tmp_path / "legacy.npz"
    make_archive(path, cofactor=False)
    table = tmp_path / "jacobian.csv"
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["source_archive", "pressure_time", "J_action_center"])
        writer.writeheader()
        writer.writerows({"source_archive": path.name, "pressure_time": t, "J_action_center": j}
                         for t, j in zip([0., .01, .04], [1., 2., 4.]))
    with pytest.raises(ValueError, match="frames"):
        extract(path, "legacy-native-affine", table)
