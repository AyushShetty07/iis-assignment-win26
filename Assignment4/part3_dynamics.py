"""Part 3 (E9-E11): simplified planar dynamics  M(q) qdd + g(q) = tau."""
import numpy as np
from robot_model import *

# ---------------------------------------------------------------- E9
m_total = M_BASE + M1 + M2 + MG
a_base = 0.8
F_wheel = m_total * a_base
tau_w = F_wheel * R_W
print("E9  m_total * xdd_base = F_wheel")
print(f"    m_total = {m_total} kg, F_wheel = {F_wheel:.2f} N, tau_w = F*r_w = {tau_w:.3f} N m (total over all driven wheels)")

# ---------------------------------------------------------------- E10
# q = 0: arm fully stretched along +x; point masses at distal ends.
d1 = np.array([L1, L1 + L2, L1 + L2 + LG])   # horizontal lever arm of m1,m2,mg from shoulder
d2 = np.array([0.0, L2, L2 + LG])             # ... from elbow
d3 = np.array([0.0, 0.0, LG])                 # ... from wrist
tau_g1 = G * (M1*d1[0] + M2*d1[1] + MG*d1[2])
tau_g2 = G * (M2*d2[1] + MG*d2[2])
tau_g3 = G * (MG*d3[2])
print("\nE10 gravity-holding torques at q=[0,0,0] (point masses at distal link ends)")
print(f"    tau_g1 = g(m1 L1 + m2 (L1+L2) + mg (L1+L2+Lg)) = {tau_g1:.3f} N m")
print(f"    tau_g2 = g(m2 L2 + mg (L2+Lg))                  = {tau_g2:.3f} N m")
print(f"    tau_g3 = g mg Lg                                = {tau_g3:.4f} N m")

# ---------------------------------------------------------------- E11
I22 = M2*L2**2 + MG*(L2 + LG)**2
qdd2 = 1.5
tau2 = I22*qdd2 + tau_g2
print("\nE11 elbow torque during lift")
print(f"    I22 = m2 L2^2 + mg (L2+Lg)^2 = {I22:.4f} kg m^2")
print(f"    I22*qdd2 = {I22*qdd2:.4f} N m;  tau2 = {tau2:.3f} N m  (gravity part {tau_g2/tau2*100:.1f} %)")

# numeric cross-check of gravity torques by gradient of potential energy (point-mass model)
def potential(q):
    q1, q2, q3 = q
    y1 = L1*np.sin(q1)
    y2 = y1 + L2*np.sin(q1+q2)
    y3 = y2 + LG*np.sin(q1+q2+q3)
    return G*(M1*y1 + M2*y2 + MG*y3)

eps = 1e-6
gnum = np.array([(potential(np.eye(3)[i]*eps) - potential(-np.eye(3)[i]*eps))/(2*eps) for i in range(3)])
print("\n    check: dU/dq =", gnum)
assert np.allclose(gnum, [tau_g1, tau_g2, tau_g3], atol=1e-4)
