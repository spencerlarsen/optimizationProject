"""
physics.py
----------
Cannonball dynamics with quadratic drag.

State vector: s = [x, y, vx, vy]
  x, y   : position (m)
  vx, vy : velocity (m/s)

Dynamics:
  dx/dt  =  vx
  dy/dt  =  vy
  dvx/dt = -c * |v| * vx
  dvy/dt = -g - c * |v| * vy

Cost (amount of powder): J = 0.5 * (vx0**2 + vy0**2)
"""

import numpy as np

# --------------------------------------------------------------------------- #
# Problem constants
# --------------------------------------------------------------------------- #
GRAVITY  = 9.81          # m/s^2
DRAG_C   = 0.005         # quadratic drag coefficient (same order as tutorial)
X_START  = 0.0
Y_START  = 0.0
X_TARGET = 10.0          # horizontal distance to target (m)
Y_TARGET = 0.0           # target on the ground
T_GUESS  = 1.5           # initial guess for flight time (s)
T_MIN    = 0.2           # minimum flight time bound
T_MAX    = 10.0          # maximum flight time bound
N_STEPS  = 200           # default number of RK4 steps


# --------------------------------------------------------------------------- #
# Core ODE
# --------------------------------------------------------------------------- #
def dynamics(s: np.ndarray) -> np.ndarray:
    """Return ds/dt given state s = [x, y, vx, vy]."""
    x, y, vx, vy = s
    speed = np.sqrt(vx**2 + vy**2)
    ax = -DRAG_C * speed * vx
    ay = -GRAVITY - DRAG_C * speed * vy
    return np.array([vx, vy, ax, ay])


# --------------------------------------------------------------------------- #
# RK4 integrator
# --------------------------------------------------------------------------- #
def rk4_step(s: np.ndarray, dt: float) -> np.ndarray:
    """Single 4th-order Runge-Kutta step."""
    k1 = dynamics(s)
    k2 = dynamics(s + 0.5 * dt * k1)
    k3 = dynamics(s + 0.5 * dt * k2)
    k4 = dynamics(s + dt * k3)
    return s + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)


def simulate(s0: np.ndarray, T: float, n_steps: int = N_STEPS) -> np.ndarray:
    """
    Integrate from s0 over time T using n_steps RK4 steps.
    Returns array of shape (n_steps+1, 4) – the full trajectory.
    """
    dt = T / n_steps
    traj = np.empty((n_steps + 1, 4))
    traj[0] = s0
    s = s0.copy()
    for i in range(n_steps):
        s = rk4_step(s, dt)
        traj[i + 1] = s
    return traj


def simulate_final_state(s0: np.ndarray, T: float, n_steps: int = N_STEPS) -> np.ndarray:
    """Integrate from s0 and return only the final state."""
    dt = T / n_steps
    s = s0.copy()
    for _ in range(n_steps):
        s = rk4_step(s, dt)
    return s


# --------------------------------------------------------------------------- #
# Cost
# --------------------------------------------------------------------------- #
def launch_cost(vx0: float, vy0: float) -> float:
    """Objective: minimise initial kinetic energy (powder used)."""
    return 0.5 * (vx0**2 + vy0**2)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def make_initial_state(vx0: float, vy0: float) -> np.ndarray:
    return np.array([X_START, Y_START, vx0, vy0])
