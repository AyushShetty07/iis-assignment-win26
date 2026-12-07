"""Part 1 figures: hybrid position/force controller block diagram + impedance vs PID door scenario."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def box(ax, xy, w, h, text, fc="#dbe9f6"):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02", fc=fc, ec="k"))
    ax.text(xy[0]+w/2, xy[1]+h/2, text, ha="center", va="center", fontsize=9)


def arrow(ax, p, q, text=None, dy=0.06):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, lw=1.2))
    if text:
        ax.text((p[0]+q[0])/2, (p[1]+q[1])/2+dy, text, ha="center", fontsize=8)


# ---------------- hybrid controller ------------------------------------------
fig, ax = plt.subplots(figsize=(11, 5))
ax.set_xlim(0, 11); ax.set_ylim(0, 5); ax.axis("off")
box(ax, (0.2, 3.2), 1.6, 0.9, "desired pose\n$x^*$ (S-directions)", "#e8f5e9")
box(ax, (0.2, 0.9), 1.6, 0.9, "desired force\n$F^*$ ((I-S)-directions)", "#fff3e0")
box(ax, (2.6, 3.2), 1.9, 0.9, "position controller\n(PD / PID / impedance)")
box(ax, (2.6, 0.9), 1.9, 0.9, "force controller\n(P + feed-forward $F^*$)")
box(ax, (5.3, 3.2), 0.9, 0.9, "S", "#ffffff")
box(ax, (5.3, 0.9), 0.9, 0.9, "I - S", "#ffffff")
box(ax, (6.9, 2.05), 1.6, 0.9, "$\\tau = J^T F_{cmd} + g(q)$", "#fce4ec")
box(ax, (9.0, 2.05), 1.8, 0.9, "robot + contact\n(table / door / tool)", "#ede7f6")
arrow(ax, (1.8, 3.65), (2.6, 3.65)); arrow(ax, (1.8, 1.35), (2.6, 1.35))
arrow(ax, (4.5, 3.65), (5.3, 3.65)); arrow(ax, (4.5, 1.35), (5.3, 1.35))
arrow(ax, (6.2, 3.65), (7.7, 2.95)); arrow(ax, (6.2, 1.35), (7.7, 2.05))
arrow(ax, (8.5, 2.5), (9.0, 2.5))
ax.plot([9.9, 9.9, 3.55], [2.95, 4.5, 4.5], color="gray", lw=1)
ax.add_patch(FancyArrowPatch((3.55, 4.5), (3.55, 4.12), arrowstyle="-|>", mutation_scale=12, lw=1, color="gray"))
ax.plot([9.9, 9.9, 3.55], [2.05, 0.5, 0.5], color="gray", lw=1)
ax.add_patch(FancyArrowPatch((3.55, 0.5), (3.55, 0.88), arrowstyle="-|>", mutation_scale=12, lw=1, color="gray"))
ax.text(6.3, 4.58, "measured $x$, $\\dot x$", color="gray", fontsize=8)
ax.text(6.3, 0.2, "measured $F$ (wrist F/T sensor)", color="gray", fontsize=8)
ax.set_title("Hybrid position-force controller (selection matrix S, task frame)")
fig.tight_layout(); fig.savefig("hybrid_controller.png", dpi=150)

# ---------------- PID vs impedance on a door ---------------------------------
# a handle path error delta (hinge position uncertainty) is pushed against a rigid constraint
delta = np.linspace(0, 0.03, 100)           # radial error between planned arc and true arc [m]
k_pid_eff = 5000.0                           # stiff position servo
k_imp = 200.0                                # soft impedance in the radial (constraint) direction
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(delta*1000, k_pid_eff*delta, label="stiff position servo / PID (K_eff = 5000 N/m)")
ax.plot(delta*1000, k_imp*delta, label="impedance, soft radial axis (K = 200 N/m)")
ax.axhline(20, color="r", ls="--", lw=1); ax.text(0.5, 21.5, "assumed handle tolerance 20 N", color="r", fontsize=8)
ax.set_xlabel("radial path error [mm]"); ax.set_ylabel("contact force on handle [N]")
ax.set_title("Door opening: tracking error becomes contact force"); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("pid_vs_impedance_door.png", dpi=150)
print("saved hybrid_controller.png, pid_vs_impedance_door.png")
print("10 mm error:  PID", k_pid_eff*0.010, "N   impedance", k_imp*0.010, "N")
