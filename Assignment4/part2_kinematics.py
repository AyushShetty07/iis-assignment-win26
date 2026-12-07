"""Part 2 (E5-E8): forward/inverse kinematics, Jacobian velocity control, singularity."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from robot_model import *

deg = np.degrees
np.set_printoptions(precision=4, suppress=True)


def arm_points(x_base, q):
    xs, ys = shoulder(x_base)
    p0 = np.array([xs, ys])
    p1 = p0 + L1 * np.array([np.cos(q[0]), np.sin(q[0])])
    p2 = p1 + L2 * np.array([np.cos(q[0] + q[1]), np.sin(q[0] + q[1])])
    p3 = p2 + LG * np.array([np.cos(sum(q)), np.sin(sum(q))])
    return np.array([p0, p1, p2, p3])


def draw(ax, x_base, q, label, color):
    ax.add_patch(
        plt.Rectangle((x_base - 0.25, 0.10), 0.50, 0.25, fc="0.85", ec="k", alpha=0.7)
    )
    for dx in (-0.15, 0.15):
        ax.add_patch(plt.Circle((x_base + dx, R_W), R_W, fc="0.3", ec="k", alpha=0.7))
    pts = arm_points(x_base, q)
    ax.plot(pts[:, 0], pts[:, 1], "-o", color=color, lw=3, label=label)


# ------------------------------------------------------------------ E5
print("E5  FK:  x_tcp = x_base+0.15 + L1 cos q1 + L2 cos(q1+q2) + Lg cos(q1+q2+q3)")
print("         y_tcp = 0.45 + L1 sin q1 + L2 sin(q1+q2) + Lg sin(q1+q2+q3)")
print("         phi_g = q1+q2+q3")
print("   check FK(0.30,[0,0,0]) =", fk(0.30, [0, 0, 0]))

# ------------------------------------------------------------------ E6
print("\nE6  (a) base fixed at 0.30 m")
q, info = ik_planar(0.30, MILK_1, 0.0)
print("   shoulder", info["shoulder"], " wrist target", info["wrist"])
print(
    f"   required distance d = {info['d']:.4f} m  vs max reach L1+L2 = {info['reach_max']:.2f} m"
    f"  -> cos(q2) = {info['cos_q2']:.4f}  -> reachable: {q is not None}"
)
print(f"   shortfall = {info['d']-info['reach_max']:.4f} m")

print("\nE6  (b) base moved to 0.55 m, elbow-up")
q_e2, info2 = ik_planar(0.55, MILK_1, 0.0, "up")
print("   shoulder", info2["shoulder"], " wrist", info2["wrist"])
print(f"   d = {info2['d']:.5f} m,  cos(q2) = {info2['cos_q2']:.5f}")
print(f"   q1 = {deg(q_e2[0]):.3f} deg ({q_e2[0]:.5f} rad)")
print(f"   q2 = {deg(q_e2[1]):.3f} deg ({q_e2[1]:.5f} rad)")
print(f"   q3 = {deg(q_e2[2]):.3f} deg ({q_e2[2]:.5f} rad)")
print("   FK check:", fk(0.55, q_e2), "target", MILK_1)
q_down, _ = ik_planar(0.55, MILK_1, 0.0, "down")
print("   (elbow-down for reference:", deg(q_down), "deg)")

# ------------------------------------------------------------------ E7
print("\nE7  Jacobian (rows x,y,phi; cols q1,q2,q3):")
print("   J = [[-L1 s1-L2 s12-Lg s123, -L2 s12-Lg s123, -Lg s123],")
print("        [ L1 c1+L2 c12+Lg c123,  L2 c12+Lg c123,  Lg c123],")
print("        [ 1, 1, 1 ]]")
print(
    "   det J = L1*L2*sin(q2) =",
    L1 * L2 * np.sin(q_e2[1]),
    "(numeric:",
    np.linalg.det(jacobian(q_e2)),
    ")",
)
J = jacobian(q_e2)
print("   J(q_E2) =\n", J)
xdot = np.array([0.15, 0.0, 0.0])
qdot = np.linalg.solve(J, xdot)
print("   qdot = J^-1 xdot =", qdot, "rad/s =", deg(qdot), "deg/s")
print("   check J qdot =", J @ qdot)

# ------------------------------------------------------------------ E8
print("\nE8  (a) carton at (1.67, 0.45), base 0.30")
q_s, i3 = ik_planar(0.30, MILK_2, 0.0, "up")
print("   shoulder", i3["shoulder"], " wrist target", i3["wrist"])
print(
    f"   needed shoulder-wrist distance = {i3['d']:.4f} m, max reach = {i3['reach_max']:.2f} m"
    f" -> out of reach by {i3['d']-i3['reach_max']:.4f} m  (cos q2 = {i3['cos_q2']:.3f} > 1)"
)
q_sing = np.zeros(3)
tcp_sing = fk(0.30, q_sing)
print(
    "   closest the arm can get: fully stretched q=[0,0,0] -> TCP",
    tcp_sing[:2],
    f"(still {MILK_2[0]-tcp_sing[0]:.3f} m short of the carton centre)",
)
print(
    "   det J(q2=0) =",
    np.linalg.det(jacobian(q_sing)),
    "; J(0,0,0) =\n",
    jacobian(q_sing),
)
print("   -> x-row of J is 0: no joint velocity produces vx at the stretched pose")
for q2d in [10, 5, 1, 0.1]:
    q2 = np.radians(q2d)
    Jq = jacobian(np.array([0.0, q2, -q2]))
    qd = np.linalg.solve(Jq, [0.15, 0, 0]) if abs(np.linalg.det(Jq)) > 1e-12 else None
    print(
        f"   q2={q2d:5.1f} deg : |det J|={abs(np.linalg.det(Jq)):.2e}  |qdot|={np.linalg.norm(qd):8.2f} rad/s for vx=0.15 m/s"
    )

print("\nE8  (c) base translation so that q2=-45 deg, phi_g=0 reaches (1.67,0.45)")
q2 = -np.radians(45)
xw, yw = MILK_2[0] - LG, MILK_2[1]
d = np.sqrt(L1**2 + L2**2 + 2 * L1 * L2 * np.cos(q2))
# wrist is at shoulder height (0.45) -> dy = 0 -> shoulder x = xw - d
q1 = -np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
xs_new = xw - d * 1.0  # dy=0 -> wrist directly in +x from shoulder
xb_new = xs_new - SHOULDER_OFFSET[0]
q3 = -(q1 + q2)
dx_base = xb_new - X_BASE0
dphi = dx_base / R_W
print(f"   wrist target ({xw:.2f}, {yw:.2f}); shoulder-wrist distance d = {d:.5f} m")
print(f"   q1 = {deg(q1):.3f} deg, q2 = -45 deg, q3 = {deg(q3):.3f} deg")
print(f"   new shoulder x = {xs_new:.5f} m -> new base x = {xb_new:.5f} m")
print(f"   delta x_base = {dx_base:.5f} m")
print(
    f"   delta phi_w  = {dphi:.4f} rad = {deg(dphi):.2f} deg  ({deg(dphi)/360:.3f} wheel revolutions)"
)
print("   FK check:", fk(xb_new, [q1, q2, q3]))
assert np.allclose(fk(xb_new, [q1, q2, q3])[:2], MILK_2)

# ------------------------------------------------------------------ figure
fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax in axs:
    ax.add_patch(
        plt.Rectangle((1.25, 0), 1.0, 0.72, fc="#c9a46a", ec="k")
    )  # table (below surface)
    ax.axhline(0, color="k", lw=1)
    ax.set_aspect("equal")
    ax.set_xlim(-0.2, 2.0)
    ax.set_ylim(-0.05, 1.5)
    ax.grid(alpha=0.3)
    ax.set_xlabel("x [m]")
axs[0].set_ylabel("y [m]")
ax = axs[0]
ax.add_patch(
    plt.Rectangle((MILK_1[0] - 0.04, MILK_1[1] - 0.10), 0.08, 0.20, fc="white", ec="b")
)
draw(ax, 0.55, q_e2, "E2 solution (base 0.55 m, elbow-up)", "tab:red")
draw(ax, 0.30, np.zeros(3), "base 0.30 m, fully stretched (max reach)", "tab:gray")
ax.set_title("E2: horizontal grasp of carton at (1.48, 0.82)")
ax.legend(loc="upper left", fontsize=8)
ax = axs[1]
ax.add_patch(
    plt.Rectangle((MILK_2[0] - 0.04, MILK_2[1] - 0.10), 0.08, 0.20, fc="white", ec="b")
)
draw(ax, 0.30, np.zeros(3), "singular: base 0.30 m, q=[0,0,0]", "tab:gray")
draw(ax, xb_new, [q1, q2, q3], f"base moved +{dx_base:.3f} m, q2=-45 deg", "tab:green")
ax.plot(*MILK_2, "b*", ms=12)
ax.set_title("E4: singularity and base compensation")
ax.legend(loc="upper left", fontsize=8)
ax.text(
    1.0,
    1.25,
    "note: carton centre y=0.45 m lies below the\n0.72 m table surface in the given data\n(treated as a purely kinematic exercise)",
    fontsize=8,
    color="darkred",
)
fig.tight_layout()
fig.savefig("kinematics_configs.png", dpi=150)
print("\nsaved kinematics_configs.png")
