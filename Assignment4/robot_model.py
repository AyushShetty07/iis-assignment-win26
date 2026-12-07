"""Shared model of the planar 2D mobile manipulator (Tutorial 4)."""
import numpy as np

# --- parameters (from the assignment text) ---------------------------------
G = 9.81
R_W = 0.10                      # wheel radius [m]
M_BASE, M1, M2, MG = 25.0, 3.0, 2.0, 0.5
L1, L2, LG = 0.45, 0.40, 0.12
SHOULDER_OFFSET = np.array([0.15, 0.45])   # relative to (x_base, 0)
X_BASE0 = 0.30
M_MILK, W_MILK = 1.06, 0.08
MILK_1 = np.array([1.48, 0.82])
MILK_2 = np.array([1.67, 0.45])


def shoulder(x_base):
    return np.array([x_base + SHOULDER_OFFSET[0], SHOULDER_OFFSET[1]])


def fk(x_base, q):
    """TCP pose [x_tcp, y_tcp, phi_g] for base position and q = [q1,q2,q3] (rad)."""
    q1, q2, q3 = q
    xs, ys = shoulder(x_base)
    x = xs + L1*np.cos(q1) + L2*np.cos(q1+q2) + LG*np.cos(q1+q2+q3)
    y = ys + L1*np.sin(q1) + L2*np.sin(q1+q2) + LG*np.sin(q1+q2+q3)
    return np.array([x, y, q1+q2+q3])


def jacobian(q):
    """3x3 analytical Jacobian d[x,y,phi]/d[q1,q2,q3] of the fixed-base arm."""
    q1, q2, q3 = q
    s1, s12, s123 = np.sin(q1), np.sin(q1+q2), np.sin(q1+q2+q3)
    c1, c12, c123 = np.cos(q1), np.cos(q1+q2), np.cos(q1+q2+q3)
    return np.array([
        [-L1*s1 - L2*s12 - LG*s123, -L2*s12 - LG*s123, -LG*s123],
        [ L1*c1 + L2*c12 + LG*c123,  L2*c12 + LG*c123,  LG*c123],
        [1.0, 1.0, 1.0]])


def ik_planar(x_base, tcp_xy, phi=0.0, elbow="up"):
    """Analytical IK with prescribed gripper orientation.
    elbow='up' -> q2 < 0 (convention of the assignment). Returns (q, info)."""
    xs, ys = shoulder(x_base)
    xw, yw = tcp_xy[0] - LG*np.cos(phi), tcp_xy[1] - LG*np.sin(phi)
    dx, dy = xw - xs, yw - ys
    d2 = dx*dx + dy*dy
    d = np.sqrt(d2)
    c2 = (d2 - L1**2 - L2**2) / (2*L1*L2)
    info = dict(wrist=(xw, yw), shoulder=(xs, ys), d=d, cos_q2=c2,
                reach_min=abs(L1-L2), reach_max=L1+L2)
    if abs(c2) > 1.0:
        return None, info
    q2 = -np.arccos(c2) if elbow == "up" else np.arccos(c2)
    q1 = np.arctan2(dy, dx) - np.arctan2(L2*np.sin(q2), L1 + L2*np.cos(q2))
    q3 = phi - q1 - q2
    return np.array([q1, q2, q3]), info
