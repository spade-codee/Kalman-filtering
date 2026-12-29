import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kalman_filtering import kalman_filter, load_points  # noqa: E402


def test_starts_at_the_first_measurement_with_utm_sized_values():
    points = np.tile([506038.558, 774999.226, 63.947], (20, 1))
    assert np.allclose(kalman_filter(points), points, atol=1e-6)


def test_reduces_noise_on_a_steady_track():
    rng = np.random.default_rng(7)
    t = np.arange(300)[:, None]
    truth = np.array([506000.0, 775000.0, 50.0]) + t * np.array([1.0, 0.5, 0.01])
    noisy = truth + rng.normal(0, 2.0, truth.shape)
    filtered = kalman_filter(noisy, accel_std=0.01, meas_std=2.0)
    rms = lambda a: np.sqrt(((a[50:] - truth[50:]) ** 2).mean())
    assert rms(filtered) < rms(noisy) / 2


@pytest.mark.parametrize("name", ["filtered_CNGPRO_600_xyz.csv", "DAN_600_XYZ.csv"])
def test_survey_points_stay_where_they_were_measured(name):
    raw = load_points(ROOT / name)
    assert np.linalg.norm(kalman_filter(raw, accel_std=5) - raw, axis=1).max() < 0.5


def test_rejects_missing_values():
    with pytest.raises(ValueError):
        kalman_filter([[1.0, 2.0, np.nan]])
