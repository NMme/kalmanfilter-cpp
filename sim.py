import numpy as np
import matplotlib.pyplot as plt
from kalmanfilter import KalmanFilter

# 1D constant-velocity: state [position, velocity], only position is measured
dt, steps = 0.1, 200
F = np.array([[1, dt], [0, 1]])
B = np.zeros((2, 1))
Q = 1e-3 * np.eye(2)
H = np.array([[1.0, 0.0]])
R = np.array([[0.5**2]])
P = np.eye(2)

rng = np.random.default_rng(0)
x = np.array([0.0, 1.0])  # true state
kf = KalmanFilter(dt, F, B, Q, H, R, P)
kf.init()

true, meas, est = [], [], []
for _ in range(steps):
    x = F @ x + rng.multivariate_normal(np.zeros(2), Q)
    z = H @ x + rng.normal(0, np.sqrt(R[0, 0]), 1)
    kf.filter_step(z)
    true.append(x); meas.append(z[0]); est.append(kf.get_state())

true, meas, est = np.array(true), np.array(meas), np.array(est)
t = dt * np.arange(1, steps + 1)
print("RMSE measurement:", np.sqrt(np.mean((meas - true[:, 0]) ** 2)))
print("RMSE filter:     ", np.sqrt(np.mean((est[:, 0] - true[:, 0]) ** 2)))

fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
ax1.plot(t, meas, ".", color="gray", alpha=0.5, label="measurement")
ax1.plot(t, true[:, 0], "k", label="true")
ax1.plot(t, est[:, 0], "r", label="filter")
ax1.set_ylabel("position")
ax1.legend()
ax2.plot(t, true[:, 1], "k", label="true")
ax2.plot(t, est[:, 1], "r", label="filter (not measured)")
ax2.set_ylabel("velocity")
ax2.set_xlabel("time")
ax2.legend()
plt.show()
