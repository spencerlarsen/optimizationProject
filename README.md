# Optimization Project

A Python project that implements and compares three classical **trajectory optimization** methods to solve the minimum-energy cannonball problem: find the launch velocity that sends a cannonball to a target position (10 m away, at ground level) while using as little kinetic energy as possible, subject to gravity and quadratic aerodynamic drag.

---

## Table of Contents

- [Purpose](#purpose)
- [Methods](#methods)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Output](#output)

---

## Purpose

This project demonstrates how three distinct numerical optimization strategies approach the same physics-based trajectory problem:

| Method | Strategy |
|---|---|
| **Single Shooting** | Treat initial launch velocity and flight time as free variables; integrate forward and enforce terminal constraints. |
| **Multiple Shooting** | Divide the flight into segments with independent state guesses; enforce continuity between segments as equality constraints. |
| **Direct Collocation** | Parameterize the trajectory at discrete nodes and enforce the dynamics equations algebraically (trapezoidal rule) rather than integrating. |

All three methods minimize the same cost function — the initial kinetic energy `J = 0.5 * (vx₀² + vy₀²)` — using SciPy's SLSQP solver.

---

## Methods

### Single Shooting
Decision variables: `[vx0, vy0, T]`  
The trajectory is determined entirely by integrating forward from the initial state using a 4th-order Runge-Kutta scheme. Terminal position constraints are enforced as equality constraints on the integrated final state.

### Multiple Shooting
Decision variables: `[s0, s1, ..., sN, T]`  
The flight is split into 12 segments. Each segment has its own initial state, which must be consistent with the previous segment's integrated final state (continuity constraint). This improves numerical conditioning compared to single shooting.

### Direct Collocation
Decision variables: `[s0, s1, ..., s_{K-1}, T]` at 40 collocation nodes  
Dynamics are enforced algebraically using the trapezoidal collocation rule, eliminating the need for explicit numerical integration during optimization. This is typically the most numerically robust of the three methods.

---

## Project Structure

```
optimizationProject/
├── main.py              # Entry point — runs all three methods and saves GIFs
├── view_scene.py        # Standalone MuJoCo scene viewer
├── requirements.txt     # Python dependencies
├── models/
│   └── cannon.xml       # MuJoCo XML model for visualization
├── src/
│   ├── __init__.py
│   ├── physics.py           # Cannonball ODE, RK4 integrator, constants
│   ├── single_shooting.py   # Single shooting optimizer
│   ├── multiple_shooting.py # Multiple shooting optimizer
│   ├── direct_collocation.py# Direct collocation optimizer
│   └── mujoco_viz.py        # Offscreen MuJoCo renderer & matplotlib fallback
└── results/             # Output GIFs (generated on run)
    ├── single_shooting_convergence.gif
    ├── multiple_shooting_convergence.gif
    ├── direct_collocation_convergence.gif
    └── final_comparison.gif
```

---

## Requirements

- Python 3.9+
- [NumPy](https://numpy.org/)
- [SciPy](https://scipy.org/)
- [imageio](https://imageio.readthedocs.io/) (with ffmpeg plugin)
- [Pillow](https://python-pillow.org/)
- [matplotlib](https://matplotlib.org/)
- [MuJoCo](https://mujoco.org/) ≥ 3.0 *(optional — matplotlib fallback is used if MuJoCo is unavailable)*

---

## Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/spencerlarsen/optimizationProject.git
   cd optimizationProject
   ```

2. **Create and activate a virtual environment** *(recommended)*

   ```bash
   python -m venv venv
   source venv/bin/activate   # macOS/Linux
   venv\Scripts\activate      # Windows
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

Run all three optimization methods from the project root:

```bash
python main.py
```

This will:

1. Solve the cannonball problem with each of the three methods.
2. Print per-iteration progress and a final summary table to the terminal.
3. Render animated GIFs showing how each optimizer converges and save them to `results/`.

### Example terminal output

```
============================================================
  1 / 3  SINGLE SHOOTING
============================================================
  [SS] iter   1  vx0= 6.667  vy0= 7.358  T=1.500  cost=49.767  x(T)=9.946  y(T)=-0.037
  ...
  Method         : Single Shooting
  Status         : OK
  vx0            : 6.3784 m/s
  vy0            : 6.3784 m/s
  T (flight)     : 1.8023 s
  Cost (0.5|v|²) : 40.6827
  Terminal x     : 10.0000  (target 10.0)
  Terminal y     : 0.0000  (target 0.0)
```

### Viewing the MuJoCo scene interactively

```bash
python view_scene.py
```

---

## Output

Four GIF files are saved to the `results/` directory after a successful run:

| File | Description |
|---|---|
| `single_shooting_convergence.gif` | How the single-shooting trajectory evolves across optimizer iterations (red → green). |
| `multiple_shooting_convergence.gif` | Convergence animation for multiple shooting. |
| `direct_collocation_convergence.gif` | Convergence animation for direct collocation. |
| `final_comparison.gif` | Side-by-side animation of the three final optimized trajectories. |

If MuJoCo is not installed, all GIFs are rendered using matplotlib as a fallback.
