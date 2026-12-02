import numpy as np
import matplotlib.pyplot as plt
from kalmanfilter import KalmanFilter

# Same constant-velocity model as sim.py; compare the steady-state filter for different Q
dt = 0.1
F = np.array([[1, dt], [0, 1]])
B = np.zeros((2, 1))
H = np.array([[1.0, 0.0]])
R = np.array([[0.5**2]])
P = np.eye(2)

f = np.linspace(1e-3, 0.5 / dt, 500)   # up to Nyquist
z_inv = np.exp(-2j * np.pi * f * dt)

fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
for q in [1e-4, 1e-3, 1e-2, 1e-1]:
    kf = KalmanFilter(dt, F, B, q * np.eye(2), H, R, P)
    kf.init()
    for _ in range(1000):  # gain does not depend on the measurements, only on F, H, Q, R
        kf.filter_step(np.zeros(1))
    K = kf.get_gain()
    A = (np.eye(2) - K @ H) @ F
    # x_hat_k = A x_hat_{k-1} + K z_k  ->  G(z) = (I - A z^-1)^-1 K, position row
    G = np.array([np.linalg.solve(np.eye(2) - A * zi, K)[0, 0] for zi in z_inv])
    ax1.semilogx(f, 20 * np.log10(np.abs(G)), label=f"Q = {q:g}·I")
    ax2.semilogx(f, np.degrees(np.angle(G)))

ax1.set_ylabel("magnitude [dB]")
ax1.set_title("Steady-state Kalman filter: measurement -> position estimate")
ax1.legend()
ax2.set_ylabel("phase [deg]")
ax2.set_xlabel("frequency [Hz]")
plt.show()
