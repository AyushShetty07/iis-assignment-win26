"""Part 4 (E12-E15): grasp forces, object compliance, wet carton, wrench transmission."""

import numpy as np
from robot_model import *

np.set_printoptions(precision=4, suppress=True)
MU_DRY, MU_WET, K_OBJ, DD_MAX, A_Y = 0.35, 0.18, 800.0, 0.030, 2.0


def fn_min(mu, a):
    return M_MILK * (G + a) / (2 * mu)


# ---------------------------------------------------------------- E12
W = M_MILK * G
print(
    "E12 weight mg = %.3f N; required friction force = m(g+a) = %.3f N (both pads)"
    % (W, M_MILK * (G + A_Y))
)
F12 = fn_min(MU_DRY, A_Y)
print(f"    F_n,min = m(g+a)/(2 mu) = {F12:.3f} N per finger")

# ---------------------------------------------------------------- E13
F_max = K_OBJ * DD_MAX
dd_min = F12 / K_OBJ
print("\nE13 corridor: F_max = k*dd_max = %.1f N" % F_max)
print(f"    corridor [{F12:.2f} N, {F_max:.2f} N]")
print(f"    indentation per side: {dd_min*1000:.2f} mm ... {DD_MAX*1000:.1f} mm")
print(
    f"    closure width w_grip = w_m - 2 dd : {W_MILK-2*DD_MAX:.4f} m ... {W_MILK-2*dd_min:.4f} m"
    f"  = [{(W_MILK-2*DD_MAX)*1000:.1f} mm, {(W_MILK-2*dd_min)*1000:.1f} mm]"
)
print(f"    (centre of window {(F12+F_max)/2:.1f} N gives margin on both sides)")

# ---------------------------------------------------------------- E14
F14 = fn_min(MU_WET, A_Y)
dd14 = F14 / K_OBJ
print(
    "\nE14 wet carton, a=2.0: F_n,min = %.3f N, needed indentation = %.2f mm (limit 30 mm)"
    % (F14, dd14 * 1000)
)
print("    safe? ->", F14 <= F_max)
F_static_wet = fn_min(MU_WET, 0.0)
a_lim = 2 * MU_WET * F_max / M_MILK - G
print(
    f"    even static hold (a=0): F_n,min = {F_static_wet:.2f} N (> {F_max:.0f} N: {F_static_wet > F_max})"
)
print(
    f"    with F_n = {F_max:.0f} N max acceleration = {a_lim:.3f} m/s^2 (negative: cannot even hold it)"
)
mu_needed = M_MILK * (G + A_Y) / (2 * F_max)
print(f"    friction needed to lift at a=2 within the limit: mu >= {mu_needed:.3f}")

# ---------------------------------------------------------------- E15
q, _ = ik_planar(0.55, MILK_1, 0.0, "up")  # E2 configuration
J = jacobian(q)
f_ext = np.array([0.0, -W, 0.0])
d_tau = -J.T @ f_ext
print("\nE15 configuration (E2): q =", np.degrees(q), "deg")
print("    J =\n", J)
print("    f_ext =", f_ext, "N")
print("    delta tau = -J^T f_ext =", d_tau, "N m")
# moment arms: horizontal distance joint -> TCP
pts = [
    shoulder(0.55)[0],
    shoulder(0.55)[0] + L1 * np.cos(q[0]),
    shoulder(0.55)[0] + L1 * np.cos(q[0]) + L2 * np.cos(q[0] + q[1]),
]
arms = MILK_1[0] - np.array(pts)
print("    horizontal moment arms joint->TCP:", arms, "m ; mg*arm =", W * arms)
assert np.allclose(d_tau, W * arms)


# gravity of the arm itself at this configuration (point-mass model) for completeness
def potential(qv):
    q1, q2, q3 = qv
    y1 = L1 * np.sin(q1)
    y2 = y1 + L2 * np.sin(q1 + q2)
    y3 = y2 + LG * np.sin(q1 + q2 + q3)
    return G * (M1 * y1 + M2 * y2 + MG * y3)


eps = 1e-6
g_q = np.array(
    [
        (potential(q + np.eye(3)[i] * eps) - potential(q - np.eye(3)[i] * eps))
        / (2 * eps)
        for i in range(3)
    ]
)
print("    arm gravity g(q) (point-mass model) =", g_q, "N m")
print("    total holding torque tau_hold = g(q) + delta tau =", g_q + d_tau, "N m")


# ---------------------------------------------------------------- E12 figure: free-body diagram
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

fig, ax = plt.subplots(figsize=(6, 5))
ax.set_xlim(-2.2, 2.2)
ax.set_ylim(-1.9, 2.4)
ax.set_aspect("equal")
ax.axis("off")
ax.add_patch(Rectangle((-0.5, -1.0), 1.0, 2.0, fc="#f4f4f4", ec="b", lw=2))
ax.text(0, 0.0, "milk carton\nm = 1.06 kg", ha="center", fontsize=10)
ax.add_patch(Rectangle((-1.9, -0.6), 0.9, 1.2, fc="#bbb", ec="k"))
ax.text(-1.45, 0.75, "finger pad L", ha="center", fontsize=8)
ax.add_patch(Rectangle((1.0, -0.6), 0.9, 1.2, fc="#bbb", ec="k"))
ax.text(1.45, 0.75, "finger pad R", ha="center", fontsize=8)
kw = dict(arrowstyle="-|>", lw=2, mutation_scale=16)
ax.annotate(
    "", xy=(-0.5, -0.3), xytext=(-1.2, -0.3), arrowprops=dict(color="tab:blue", **kw)
)
ax.annotate(
    "", xy=(0.5, -0.3), xytext=(1.2, -0.3), arrowprops=dict(color="tab:blue", **kw)
)
ax.text(-0.95, -0.15, "$F_n$", color="tab:blue")
ax.text(0.75, -0.15, "$F_n$", color="tab:blue")
ax.annotate(
    "", xy=(-0.5, 1.35), xytext=(-0.5, 0.25), arrowprops=dict(color="tab:green", **kw)
)
ax.annotate(
    "", xy=(0.5, 1.35), xytext=(0.5, 0.25), arrowprops=dict(color="tab:green", **kw)
)
ax.text(-1.45, 1.55, "$f\\leq\\mu F_n$", color="tab:green")
ax.text(0.7, 1.55, "$f\\leq\\mu F_n$", color="tab:green")
ax.annotate("", xy=(0, -1.7), xytext=(0, -0.2), arrowprops=dict(color="tab:red", **kw))
ax.text(0.1, -1.55, "$mg$ = 10.40 N", color="tab:red")
ax.annotate(
    "", xy=(0, 2.3), xytext=(0, 1.55), arrowprops=dict(color="k", ls="--", **kw)
)
ax.text(0.1, 2.0, "$a_y$ = 2 m/s$^2$", fontsize=9)
ax.set_title("E12: free-body diagram, $2f - mg = m a_y$,  $f \\leq \\mu_s F_n$")
fig.tight_layout()
fig.savefig("fbd_carton.png", dpi=150)
print("\nsaved fbd_carton.png")
