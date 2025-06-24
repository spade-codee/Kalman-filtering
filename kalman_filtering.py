import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- LOAD YOUR DATA ---
file_path = "C:\\Users\\Michael\\Desktop\\filtered_CNGPRO_600_xyz.csv"  # <-- change this to your actual file path
df = pd.read_csv(file_path)

# Ensure proper column names
df.columns = [col.strip().capitalize() for col in df.columns]

# --- KALMAN FILTER SETUP ---
dt = 1.0
F = np.array([
    [1, 0, 0, dt, 0, 0],
    [0, 1, 0, 0, dt, 0],
    [0, 0, 1, 0, 0, dt],
    [0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 1]
])
H = np.array([
    [1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0]
])
Q = np.eye(6) * 0.01
R = np.eye(3) * 5.0
x = np.zeros((6, 1))
P = np.eye(6) * 500

def kalman_filter_step(z, x, P):
    """
    Performs a single step of the Kalman filter update.

    Args:
        z (np.ndarray): The measurement vector (shape: (3,) or (3, 1)).
        x (np.ndarray): The current state estimate vector (shape: (6, 1)).
        P (np.ndarray): The current estimate covariance matrix (shape: (6, 6)).

    Returns:
        tuple:
            x_new (np.ndarray): The updated state estimate vector (shape: (6, 1)).
            P_new (np.ndarray): The updated estimate covariance matrix (shape: (6, 6)).

    Notes:
        This function assumes that the state transition matrix F, process noise covariance Q,
        measurement matrix H, and measurement noise covariance R are defined in the global scope.
    """
    x_pred = F @ x
    P_pred = F @ P @ F.T + Q
    K = P_pred @ H.T @ np.linalg.inv(H @ P_pred @ H.T + R)
    y = z.reshape((3, 1)) - H @ x_pred
    x_new = x_pred + K @ y
    P_new = (np.eye(6) - K @ H) @ P_pred
    return x_new, P_new

# --- APPLY FILTER ---
filtered = []
for _, row in df.iterrows():
    z = row[["Easting", "Northing", "Elevation"]].values
    x, P = kalman_filter_step(z, x, P)
    filtered.append(x[:3].flatten())

# --- SAVE & PLOT ---
filtered_arr = np.array(filtered)
filtered_df = pd.DataFrame(filtered_arr, columns=["Filtered_Easting", "Filtered_Northing", "Filtered_Elevation"])
output_file = "filtered_CNGPRO_KALMAN.csv"
filtered_df.to_csv(output_file, index=False)

# Plot elevation comparison
plt.figure(figsize=(10, 5))
plt.plot(df["Elevation"].values, label="Raw Elevation", linestyle='dotted')
plt.plot(filtered_df["Filtered_Elevation"].values, label="Filtered Elevation", linewidth=2)
plt.title("Kalman Filter on Elevation (Z)")
plt.xlabel("Point Index")
plt.ylabel("Elevation (meters)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
