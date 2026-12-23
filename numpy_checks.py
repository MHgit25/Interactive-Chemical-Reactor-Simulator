"""
Extra verification of solvers.py using NumPy only.

Run with:
    python3 numpy_checks.py
"""

import numpy as np

from solvers import analytical_solution, convergence_study, simulate_reactor

C0, K, T_FINAL, DT = 2.0, 0.1, 25.0, 1.0

for order in (1, 2):
    sim = simulate_reactor(C0, K, 298.15, 45.0, order, T_FINAL, DT)

    # 1. Mole balance: C(t) = C0 - integral of k*C^n dt (trapezoidal rule)
    t_fine = np.linspace(0.0, T_FINAL, 200_001)
    rate = K * analytical_solution(t_fine, C0, K, order) ** order
    area = np.concatenate(([0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t_fine))))
    balance = np.interp(sim["t"], t_fine, C0 - area)
    diff = np.max(np.abs(balance - sim["analytical"]["concentration"]))
    print(f"Order {order}: mole balance vs exact, max difference = {diff:.1e}")

    # 2. Convergence slopes fitted with np.polyfit
    conv = convergence_study(C0, K, order, T_FINAL)
    for name, errors in conv["errors"].items():
        slope = np.polyfit(np.log(conv["h"]), np.log(errors), 1)[0]
        print(f"  {name}: polyfit slope = {slope:.2f}, solvers.py = {conv['empirical_orders'][name]:.2f}")

# 3. First order closed form: C_i = C0 * R**i, where R is the factor per step
sim = simulate_reactor(C0, K, 298.15, 45.0, 1, T_FINAL, DT)
z = -K * DT
factors = {
    "Euler": 1 + z,
    "Heun": 1 + z + z**2 / 2,
    "RK4": 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24,
}
steps = np.arange(len(sim["t"]))
for name, factor in factors.items():
    diff = np.max(np.abs(C0 * factor**steps - sim["methods"][name]["concentration"]))
    print(f"{name}: closed form vs solver loop, max difference = {diff:.1e}")
