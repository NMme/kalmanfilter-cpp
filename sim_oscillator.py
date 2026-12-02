import numpy as np
import matplotlib.pyplot as plt
from kalmanfilter import KalmanFilter

# Track amplitude and phase of two sinusoids with known frequencies in noise.
# Each frequency is a 2D state [a*cos, a*sin] that rotates by w*dt per step.
dt, steps = 0.02, 1500
freqs = [0.5, 1.3]  # Hz
noise = 0.5

def rotation(w):
    c, s = np.cos(w * dt), np.sin(w * dt)
    return np.array([[c, -s], [s, c]])

n = 2 * len(freqs)
F = np.zeros((n, n))
for i, fr in enumerate(freqs):
    F[2*i:2*i+2, 2*i:2*i+2] = rotation(2 * np.pi * fr)
B = np.zeros((n, 1))
Q = 1e-4 * np.eye(n)        # allows slowly changing amplitudes
H = np.tile([1.0, 0.0], len(freqs))[None, :]  # measurement = sum of cos components
R = np.array([[noise**2]])
P = np.eye(n)

kf = KalmanFilter(dt, F, B, Q, H, R, P)
kf.init()

rng = np.random.default_rng(0)
t = dt * np.arange(1, steps + 1)
amp_true = np.column_stack([np.ones(steps), np.where(t < t[-1] / 2, 0.5, 1.0)])  # 2nd amplitude jumps
comp_true = amp_true * np.cos(2 * np.pi * np.array(freqs) * t[:, None])
z = comp_true.sum(axis=1) + rng.normal(0, noise, steps)

est = []
for zk in z:
    kf.filter_step(np.array([zk]))
    est.append(kf.get_state())
est = np.array(est).reshape(steps, len(freqs), 2)
comp_est = est[:, :, 0]
amp_est = np.linalg.norm(est, axis=2)

fig, axes = plt.subplots(len(freqs) + 2, 1, sharex=True, figsize=(8, 9))
axes[0].plot(t, z, color="gray", alpha=0.5, label="measurement")
axes[0].plot(t, comp_true.sum(axis=1), "k", label="true signal")
axes[0].plot(t, comp_est.sum(axis=1), "r", label="filter")
axes[0].legend(loc="upper right")
for i, fr in enumerate(freqs):
    axes[i + 1].plot(t, comp_true[:, i], "k", label="true")
    axes[i + 1].plot(t, comp_est[:, i], "r", label="filter")
    axes[i + 1].set_ylabel(f"{fr} Hz")
axes[1].legend(loc="upper right")
for i, fr in enumerate(freqs):
    axes[-1].plot(t, amp_true[:, i], "k--")
    axes[-1].plot(t, amp_est[:, i], label=f"amplitude {fr} Hz")
axes[-1].set_ylabel("amplitude")
axes[-1].set_xlabel("time [s]")
axes[-1].legend(loc="upper left")
plt.tight_layout()
plt.show()
