# Kalman filtering for GNSS coordinates

A constant-velocity Kalman filter that smooths easting, northing and elevation from a GNSS survey.

## Use it

```sh
pip install -r requirements.txt
python kalman_filtering.py DAN_600_XYZ.csv filtered.csv --accel-std 5 --plot chart.png
```

The input needs `Easting`, `Northing` and `Elevation` (or `Height`) columns. The script reports how far it
moved the points, and warns when any moved more than `--max-shift` metres (default 1).

| Option | Meaning |
|---|---|
| `--dt` | Seconds between points |
| `--accel-std` | How sharply the receiver may change speed, in m/s². Lower values smooth more |
| `--meas-std` | Expected measurement error, in metres |

## When not to use it

The model assumes one receiver moving continuously and logging at a fixed interval. The sample files hold
separate topographic points, up to 415 m apart, so they only show that the filter runs and stays close to
the measurements. Don't use the filtered values in place of the surveyed coordinates.

## Correction

Earlier versions started the filter at (0, 0, 0) instead of at the first point. With UTM coordinates that
pushed the published output kilometres away from the survey. The sample outputs here have been regenerated.
If you used the old ones, replace them.

## Test it

```sh
pip install pytest
python -m pytest
```
