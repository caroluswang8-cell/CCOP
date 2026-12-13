"""Shared current Case 1 matrix; historical spatial audits are opt-in."""

LAYERS = 18
DTS = (0.02, 0.01, 0.005, 0.0025)
FINAL_TIME = 0.5
STAGE_START_TIME = 0.2
THETAS = tuple(i / 20 for i in range(21))
MULTISTEP_THETAS = (0.5, 1.0)


def configuration():
    return {
        "layers": LAYERS, "h": 1 / LAYERS, "dts": list(DTS),
        "theta_sweep": list(THETAS), "final_time": FINAL_TIME,
        "stage_start_time": STAGE_START_TIME,
        "multistep_thetas": list(MULTISTEP_THETAS),
        "multistep_counts": [round(FINAL_TIME / dt) for dt in DTS],
        "projector_reference": "same end-of-step geometry for each coupled solution",
    }
