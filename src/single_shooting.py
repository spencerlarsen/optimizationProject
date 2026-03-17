"""
single_shooting.py
------------------
Trajectory optimisation via Single Shooting.

Decision variables : [vx0, vy0, T]
Objective          : 0.5*(vx0**2 + vy0**2)
Constraints        : terminal x == X_TARGET, terminal y == Y_TARGET
Solver             : scipy SLSQP
"""

import numpy as np
from scipy.optimize import minimize
from src.physics import (
    simulate, simulate_final_state, launch_cost,
    make_initial_state,
    X_TARGET, Y_TARGET, T_GUESS, T_MIN, T_MAX, N_STEPS,
)


def run(verbose: bool = True) -> dict:
    """
    Solve the cannonball problem using single shooting.
    T (flight time) is a free decision variable so the optimizer
    can find the true minimum-energy 45-degree arc.

    Returns dict with keys:
        'vx0', 'vy0', 'T'  : optimal launch velocity and flight time
        'trajectory'       : (N+1,4) array of final trajectory
        'cost'             : optimal objective value
        'iterations'       : list of trajectory arrays, one per callback
        'n_iters'          : number of callback invocations
        'converged'        : bool
    """
    iterations = []

    def objective(x):
        vx0, vy0, T = x
        return launch_cost(vx0, vy0)

    def obj_grad(x):
        vx0, vy0, T = x
        return np.array([vx0, vy0, 0.0])

    def terminal_x(x):
        vx0, vy0, T = x
        s0 = make_initial_state(vx0, vy0)
        return simulate_final_state(s0, T, N_STEPS)[0] - X_TARGET

    def terminal_y(x):
        vx0, vy0, T = x
        s0 = make_initial_state(vx0, vy0)
        return simulate_final_state(s0, T, N_STEPS)[1] - Y_TARGET

    def callback(x):
        vx0, vy0, T = x
        s0 = make_initial_state(vx0, vy0)
        traj = simulate(s0, T, N_STEPS)
        iterations.append(traj.copy())
        if verbose:
            sf = traj[-1]
            print(f"  [SS] iter {len(iterations):3d}  "
                  f"vx0={vx0:6.3f}  vy0={vy0:6.3f}  T={T:.3f}  "
                  f"cost={launch_cost(vx0, vy0):.4f}  "
                  f"x(T)={sf[0]:.3f}  y(T)={sf[1]:.3f}")

    # Initial guess: 45-degree launch
    vx0_g = X_TARGET / T_GUESS
    vy0_g = 0.5 * 9.81 * T_GUESS
    x0 = np.array([vx0_g, vy0_g, T_GUESS])

    constraints = [
        {"type": "eq", "fun": terminal_x},
        {"type": "eq", "fun": terminal_y},
    ]
    bounds = [(None, None), (0.0, None), (T_MIN, T_MAX)]

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        jac=obj_grad,
        constraints=constraints,
        bounds=bounds,
        callback=callback,
        options={"ftol": 1e-9, "maxiter": 500, "disp": verbose},
    )

    vx0, vy0, T = result.x
    s0 = make_initial_state(vx0, vy0)
    final_traj = simulate(s0, T, N_STEPS)

    if len(iterations) == 0 or not np.allclose(
            iterations[-1][-1], final_traj[-1], atol=1e-4):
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
