"""
direct_collocation.py
---------------------
Trajectory optimisation via Direct (Trapezoid) Collocation.

Decision variables : states at K collocation nodes + flight time T
                     z = [s0, s1, ..., s_{K-1}, T]  each state in R^4

Objective : 0.5*(vx0**2 + vy0**2)

Defect constraints (trapezoid collocation) for each pair (i, i+1):
    (s_{i+1} - s_i) / h  -  0.5*(f(s_i) + f(s_{i+1}))  = 0
    where h = T / (K-1)

Boundary constraints:
    s0[0] == X_START, s0[1] == Y_START
    s_{K-1}[0] == X_TARGET, s_{K-1}[1] == Y_TARGET

Solver : scipy SLSQP
"""

import numpy as np
from scipy.optimize import minimize
from src.physics import (
    dynamics, launch_cost,
    X_START, Y_START, X_TARGET, Y_TARGET,
    T_GUESS, T_MIN, T_MAX, N_STEPS,
)

K_NODES = 40           # number of collocation nodes
N_STATE = 4
# Decision vector layout: [s0..s_{K-1}, T]  len = K_NODES*N_STATE + 1
_NZ = K_NODES * N_STATE


def _unpack(z: np.ndarray):
    """Return node states (K, N_STATE) and scalar T from flat decision vector."""
    states = z[:_NZ].reshape(K_NODES, N_STATE)
    T = z[_NZ]
    return states, T


def _pack(states: np.ndarray, T: float) -> np.ndarray:
    return np.concatenate([states.flatten(), [T]])


def run(verbose: bool = True) -> dict:
    """
    Solve the cannonball problem using direct collocation.

    Returns dict same structure as single_shooting.run().
    """
    iterations = []

    # ------------------------------------------------------------------ #
    # Objective
    # ------------------------------------------------------------------ #
    def objective(z):
        states, T = _unpack(z)
        vx0, vy0 = states[0, 2], states[0, 3]
        return launch_cost(vx0, vy0)

    def obj_grad(z):
        g = np.zeros_like(z)
        g[2] = z[2]
        g[3] = z[3]
        return g

    # ------------------------------------------------------------------ #
    # Defect constraints (trapezoid)
    # ------------------------------------------------------------------ #
    def collocation_defects(z):
        """Return defect vector of length (K_NODES-1)*N_STATE."""
        states, T = _unpack(z)
        h = T / (K_NODES - 1)
        defects = []
        for i in range(K_NODES - 1):
            si   = states[i]
            si1  = states[i + 1]
            fi   = dynamics(si)
            fi1  = dynamics(si1)
            d = (si1 - si) / h - 0.5 * (fi + fi1)
            defects.append(d)
        return np.concatenate(defects)

    def boundary_start(z):
        states, T = _unpack(z)
        return np.array([states[0, 0] - X_START,
                         states[0, 1] - Y_START])

    def boundary_end(z):
        states, T = _unpack(z)
        return np.array([states[-1, 0] - X_TARGET,
                         states[-1, 1] - Y_TARGET])

    constraints = [
        {"type": "eq", "fun": collocation_defects},
        {"type": "eq", "fun": boundary_start},
        {"type": "eq", "fun": boundary_end},
    ]
    bounds = [(None, None)] * _NZ + [(T_MIN, T_MAX)]

    # ------------------------------------------------------------------ #
    # Callback
    # ------------------------------------------------------------------ #
    def callback(z):
        states, T = _unpack(z)
        vx0, vy0 = states[0, 2], states[0, 3]
        iterations.append(states.copy())
        if verbose:
            cost = launch_cost(vx0, vy0)
            defects = collocation_defects(z)
            max_def = np.max(np.abs(defects))
            print(f"  [DC] iter {len(iterations):3d}  "
                  f"vx0={vx0:6.3f}  vy0={vy0:6.3f}  T={T:.3f}  "
                  f"cost={cost:.4f}  max_defect={max_def:.2e}  "
                  f"xN={states[-1,0]:.3f}  yN={states[-1,1]:.3f}")

    # ------------------------------------------------------------------ #
    # Initial guess
    # ------------------------------------------------------------------ #
    from src.physics import simulate
    vx0_guess = X_TARGET / T_GUESS
    vy0_guess = 0.5 * 9.81 * T_GUESS
    guess_s0 = np.array([X_START, Y_START, vx0_guess, vy0_guess])
    guess_traj = simulate(guess_s0, T_GUESS, K_NODES - 1)
    z0 = _pack(guess_traj, T_GUESS)

    result = minimize(
        objective,
        z0,
        method="SLSQP",
        jac=obj_grad,
        constraints=constraints,
        bounds=bounds,
        callback=callback,
        options={"ftol": 1e-9, "maxiter": 1000, "disp": verbose},
    )

    final_states, T = _unpack(result.x)
    vx0, vy0 = final_states[0, 2], final_states[0, 3]

    if len(iterations) == 0:
        iterations.append(final_states.copy())

    return {
        "vx0": vx0,
        "vy0": vy0,
        "T": T,
        "trajectory": final_states,     # (K_NODES, 4) node states
        "cost": result.fun,
        "iterations": iterations,       # list of (K_NODES, 4) arrays
        "n_iters": len(iterations),
        "converged": result.success,
    }
