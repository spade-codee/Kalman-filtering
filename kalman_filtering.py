"""Constant-velocity Kalman filter for GNSS coordinates (easting, northing, elevation)."""
import argparse
import sys

import numpy as np
import pandas as pd

AXES = ["Easting", "Northing", "Elevation"]
H = np.hstack([np.eye(3), np.zeros((3, 3))])


def transition(dt):
    F = np.eye(6)
    F[:3, 3:] = np.eye(3) * dt
    return F


def process_noise(dt, accel_std):
    """Covariance from random acceleration, so position and velocity noise stay consistent."""
    g = np.vstack([np.eye(3) * dt**2 / 2, np.eye(3) * dt])
    return g @ g.T * accel_std**2


def kalman_filter(points, dt=1.0, accel_std=1.0, meas_std=0.05, velocity_std=30.0):
    """Filter an (n, 3) array and return the (n, 3) filtered positions.

    The state starts at the first measurement. Starting at the origin puts UTM
    coordinates hundreds of kilometres off, and the filter then spends the whole
    survey recovering.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError("points must be a non-empty (n, 3) array")
    if not np.isfinite(points).all():
        raise ValueError("points contain missing or non-numeric values")

    F, Q, R = transition(dt), process_noise(dt, accel_std), np.eye(3) * meas_std**2
    x = np.concatenate([points[0], np.zeros(3)])
    P = np.diag([meas_std**2] * 3 + [velocity_std**2] * 3)

    out = [points[0]]
    for z in points[1:]:
        x, P = F @ x, F @ P @ F.T + Q
        S = H @ P @ H.T + R
        K = np.linalg.solve(S, H @ P).T
        x = x + K @ (z - H @ x)
        A = np.eye(6) - K @ H
        P = A @ P @ A.T + K @ R @ K.T  # Joseph form keeps P symmetric
        out.append(x[:3])
    return np.array(out)


def load_points(path):
    df = pd.read_csv(path)
    df.columns = [c.strip().capitalize() for c in df.columns]
    df = df.rename(columns={"Height": "Elevation"})
    missing = [c for c in AXES if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing column(s): {', '.join(missing)}")
    return df[AXES].to_numpy(dtype=float)


def plot(raw, filtered, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(raw[:, 2], label="Raw elevation", linestyle="dotted")
    ax.plot(filtered[:, 2], label="Filtered elevation", linewidth=2)
    ax.set(title="Kalman filter on elevation", xlabel="Point index", ylabel="Elevation (m)")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", help="CSV with Easting, Northing and Elevation (or Height) columns")
    p.add_argument("output", help="CSV to write")
    p.add_argument("--dt", type=float, default=1.0, help="seconds between points (default 1)")
    p.add_argument("--accel-std", type=float, default=1.0, help="expected acceleration, m/s² (default 1)")
    p.add_argument("--meas-std", type=float, default=0.05, help="measurement standard deviation, m (default 0.05)")
    p.add_argument("--max-shift", type=float, default=1.0,
                   help="warn when a point moves further than this, m (default 1)")
    p.add_argument("--plot", help="save an elevation chart to this image file")
    args = p.parse_args(argv)

    raw = load_points(args.input)
    filtered = kalman_filter(raw, args.dt, args.accel_std, args.meas_std)
    pd.DataFrame(filtered, columns=[f"Filtered_{a}" for a in AXES]).to_csv(
        args.output, index=False, float_format="%.3f")
    if args.plot:
        plot(raw, filtered, args.plot)

    shift = np.linalg.norm(filtered - raw, axis=1)
    print(f"{len(raw)} points, median shift {np.median(shift):.3f} m, max {shift.max():.3f} m")
    moved = int((shift > args.max_shift).sum())
    if moved:
        print(f"warning: {moved} point(s) moved more than {args.max_shift} m. A constant-velocity model "
              "suits continuous tracks, not separate topographic points.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
