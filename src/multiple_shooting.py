"""
multiple_shooting.py
--------------------
Trajectory optimisation via Multiple Shooting.

Decision variables : z = [s0, s1, ..., sN, T]
                     each sI in R^4, T is flight time (free)

Objective          : 0.5*(vx0**2 + vy0**2)

Constraints:
  - Continuity: simulate(s_i, T/N) == s_{i+1} for i=0..N-1
  - Boundary start: s0 = [X_START, Y_START, *, *]
  - Boundary end:   sN = [X_TARGET, Y_TARGET, *, *]

Solver : scipy SLSQP
"""

import numpy as np
from scipy.optimize import minimize
from src.physics import (
    simulate_final_state, launch_cost,
    X_START, Y_START, X_TARGET, Y_TARGET,
    T_GUESS, T_MIN, T_MAX, N_STEPS,
)

N_SEGMENTS = 12
N_STATE    = 4
STEPS_PER_SEG = max(1, N_STEPS // N_SEGMENTS)
_NZ = (N_SEGMENTS + 1) * N_STATE   # length of states portion


def _unpack(z: np.ndarray):
    """Return states (N_SEGMENTS+1, N_STATE) and scalar T."""
    return z[:_NZ].reshape(N_SEGMENTS + 1, N_STATE), float(z[_NZ])


def _pack(states: np.ndarray, T: float) -> np.ndarray:
    return np.concatenate([states.flatten(), [T]])


def run(verbose: bool = True) -> dict:
    iterations = []

    def objective(z):
        states, T = _unpack(z)
        return launch_cost(states[0, 2], states[0, 3])

    def obj_grad(z):
        g = np.zeros_like(z)
        g[2] = z[2]
        g[3] = z[3]
        return g

    def continuity_constraints(z):
        states, T = _unpack(z)
        dt_seg = T / N_SEGMENTS
        defects = []
        for i in range(N_SEGMENTS):
            sf = simulate_final_state(states[i], dt_seg, STEPS_PER_SEG)
            defects.append(sf - states[i + 1])
        return np.concatenate(defects)

    def boundary_start(z):
        states, T = _unpack(z)
        return np.array([states[0, 0] - X_START, states[0, 1] - Y_START])

    def boundary_end(z):
        states, T = _unpack(z)
        return np.array([states[-1, 0] - X_TARGET, states[-1, 1] - Y_TARGET])

    constraints = [
        {"type": "eq", "fun": continuity_constraints},
        {"type": "eq", "fun": boundary_start},
        {"type": "eq", "fun": boundary_end},
    ]
    bounds = [(None, None)] * _NZ + [(T_MIN, T_MAX)]

    def callback(z):
        states, T = _unpack(z)
        vx0, vy0 = states[0, 2], states[0, 3]
        dt_seg = T / N_SEGMENTS
        traj_pts = [states[0:1]]
        for i in range(N_SEGMENTS):
            from src.physics import simulate
            seg = simulate(states[i], dt_seg, STEPS_PER_SEG)
            traj_pts.append(seg[1:])
        traj = np.concatenate(traj_pts, axis=0)
        iterations.append(traj.copy())
        if verbose:
            defects = continuity_constraints(z)
            print(f"  [MS] iter {len(iterations):3d}  "
                  f"vx0={vx0:6.3f}  vy0={vy0:6.3f}  T={T:.3f}  "
                  f"cost={launch_cost(vx0, vy0):.4f}  "
                  f"max_defect={np.max(np.abs(defects)):.2e}  "
                  f"xN={states[-1,0]:.3f}  yN={states[-1,1]:.3f}")

    from src.physics import simulate as sim_full
    vx0_g = X_TARGET / T_GUESS
    vy0_g = 0.5 * 9.81 * T_GUESS
    guess_s0 = np.array([X_START, Y_START, vx0_g, vy0_g])
    guess_traj = sim_full(guess_s0, T_GUESS, N_SEGMENTS)
    z0 = _pack(guess_traj, T_GUESS)

    result = minimize(
        objective, z0,
        method="SLSQP",
        jac=obj_grad,
        constraints=constraints,
        bounds=bounds,
        callback=callback,
        options={"ftol": 1e-9, "maxiter": 1000, "disp": verbose},
    )

    from src.physics import simulate as sim_full2
    states, T = _unpack(result.x)
    vx0, vy0 = states[0, 2], states[0, 3]
    s0 = np.array([X_START, Y_START, vx0, vy0])
    final_traj = sim_full2(s0, T, N_STEPS)

    if len(iterations) == 0:
        iterations.append(final_traj.copy())

    return {
        "vx0": vx0,
        "vy0": vy0,
        "T": T,
        "trajectory": final_traj,
        "cost": result.fun,
        "iterations": iterations,
        "n_iters": len(iterations),
        "converged": result.success,
    }
