"""
view_scene.py
-------------
Opens an interactive MuJoCo viewer of the cannon scene.

Modes
-----
  Default        : loop the final converged trajectory
  --iters        : play every optimiser iteration one after another,
                   ball colour fades red → green as it converges

Controls (standard MuJoCo viewer)
  Left-drag   : orbit camera
  Right-drag  : pan camera
  Scroll      : zoom
  Double-click: select / track a body
  Q / Escape  : quit

Usage
-----
    .venv\Scripts\python.exe view_scene.py
    .venv\Scripts\python.exe view_scene.py --method dc --iters
    .venv\Scripts\python.exe view_scene.py --method ms --iters --speed 0.4
    .venv\Scripts\python.exe view_scene.py --iters --pause 3

  --method : ss=single shooting (default), ms=multiple, dc=direct collocation
  --speed  : playback speed multiplier (default 1.0, <1 = slower)
  --iters  : show every optimiser iteration instead of just the final arc
  --pause  : seconds to hold at the end of each iteration (default 1.5)
"""

import sys
import time
import argparse
import numpy as np

sys.path.insert(0, ".")

MODEL_PATH = "models/cannon.xml"

# ANSI colour helpers for terminal output
_RED   = "\033[91m"
_GREEN = "\033[92m"
_CYAN  = "\033[96m"
_BOLD  = "\033[1m"
_RESET = "\033[0m"


def _lerp_rgba(t: float) -> list:
    """Return [r, g, b, 1.0] interpolated red (t=0) → yellow → green (t=1)."""
    r = max(0.0, 1.0 - 1.5 * t)
    g = min(1.0, 1.5 * t)
    b = 0.05
    return [r, g, b, 1.0]


def _term_color(t: float) -> str:
    """ANSI colour for terminal banner matching the ball colour."""
    if t < 0.33:
        return _RED
    if t < 0.66:
        return "\033[93m"   # yellow
    return _GREEN


def solve(method: str) -> dict:
    """Run the chosen solver and return the full result dict."""
    if method == "ss":
        from src import single_shooting as solver
        label = "Single Shooting"
    elif method == "ms":
        from src import multiple_shooting as solver
        label = "Multiple Shooting"
    else:
        from src import direct_collocation as solver
        label = "Direct Collocation"

    print(f"\n{_BOLD}Solving with {label} …{_RESET}")
    result = solver.run(verbose=True)
    ok = "converged" if result["converged"] else "DID NOT CONVERGE"
    print(f"\n  {ok}  |  vx0={result['vx0']:.4f}  vy0={result['vy0']:.4f}"
          f"  T={result['T']:.4f}s  cost={result['cost']:.4f}")
    print(f"  Total optimizer iterations recorded: {result['n_iters']}\n")
    return result


def _find_ball_geom_and_joint(model):
    import mujoco
    jnt_id   = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_joint")
    geom_id  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,  "ball_geom")
    qpos_adr = model.jnt_qposadr[jnt_id]
    return geom_id, qpos_adr


def _set_ball(model, data, qpos_adr, phys_x: float, phys_y: float) -> None:
    """Teleport ball: physics (x=horiz, y=vert) → MuJoCo (x, 0, z)."""
    import mujoco
    data.qpos[qpos_adr:qpos_adr + 3] = [phys_x, 0.0, max(0.0, phys_y)]
    data.qpos[qpos_adr + 3]          = 1.0
    data.qpos[qpos_adr + 4:qpos_adr + 7] = 0.0
    mujoco.mj_kinematics(model, data)


def _play_traj(v, model, data, qpos_adr,
               traj: np.ndarray, dt_per_frame: float,
               speed: float) -> None:
    """Step through trajectory frames at the right wall-clock pace."""
    t0 = time.perf_counter()
    for i, state in enumerate(traj):
        if not v.is_running():
            return
        _set_ball(model, data, qpos_adr, float(state[0]), float(state[1]))
        v.sync()
        target = t0 + i * dt_per_frame / speed
        gap = target - time.perf_counter()
        if gap > 0:
            time.sleep(gap)


def _pause(v, seconds: float) -> None:
    """Hold the current frame for `seconds`, processing viewer events."""
    end = time.perf_counter() + seconds
    while v.is_running() and time.perf_counter() < end:
        v.sync()
        time.sleep(0.02)


# --------------------------------------------------------------------------- #
# Final-trajectory mode
# --------------------------------------------------------------------------- #
def run_viewer(result: dict, speed: float = 1.0) -> None:
    import mujoco
    import mujoco.viewer

    traj        = result["trajectory"]
    flight_time = result["T"]

    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data  = mujoco.MjData(model)
    geom_id, qpos_adr = _find_ball_geom_and_joint(model)

    # Final trajectory always shown in bright green
    model.geom_rgba[geom_id] = [0.1, 0.9, 0.2, 1.0]

    dt = flight_time / (len(traj) - 1)

    print(f"  {_BOLD}Viewer open — looping final trajectory.{_RESET}")
    print(f"  Left-drag=orbit  Right-drag=pan  Scroll=zoom  Q=quit\n")

    with mujoco.viewer.launch_passive(model, data) as v:
        v.sync()
        time.sleep(0.3)
        while v.is_running():
            _play_traj(v, model, data, qpos_adr, traj, dt, speed)
            _pause(v, 2.0)

    print("Viewer closed.")


# --------------------------------------------------------------------------- #
# Iteration replay mode
# --------------------------------------------------------------------------- #
def run_viewer_iterations(result: dict, speed: float = 1.0,
                          inter_pause: float = 1.5) -> None:
    import mujoco
    import mujoco.viewer

    iterations  = result["iterations"]
    flight_time = result["T"]          # final T; used for timing all iters
    n_iters     = len(iterations)
    method_name = result.get("method", "Solver")

    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data  = mujoco.MjData(model)
    geom_id, qpos_adr = _find_ball_geom_and_joint(model)

    # Estimate a sensible dt per frame from the final trajectory length
    n_frames = len(iterations[-1])
    dt = flight_time / max(1, n_frames - 1)

    print(f"\n  {_BOLD}Iteration replay mode{_RESET}  ({n_iters} iterations)")
    print(f"  Each iteration plays in sequence, ball colour red → green.")
    print(f"  Left-drag=orbit  Right-drag=pan  Scroll=zoom  Q=quit\n")

    with mujoco.viewer.launch_passive(model, data) as v:
        v.sync()
        time.sleep(0.3)

        while v.is_running():
            for idx, traj in enumerate(iterations):
                if not v.is_running():
                    break

                t = idx / max(1, n_iters - 1)   # 0 → 1 across iterations
                rgba = _lerp_rgba(t)
                model.geom_rgba[geom_id] = rgba

                col = _term_color(t)
                print(f"  {col}{_BOLD}Iteration {idx + 1:>{len(str(n_iters))}} / {n_iters}{_RESET}  "
                      f"x(end)={traj[-1, 0]:7.3f}  y(end)={traj[-1, 1]:7.3f}  "
                      f"{'✓ converged' if idx == n_iters - 1 else ''}")

                _play_traj(v, model, data, qpos_adr, traj, dt, speed)
                _pause(v, inter_pause)

            if v.is_running():
                print(f"  {_CYAN}── All {n_iters} iterations shown.  Looping … (Q to quit) ──{_RESET}\n")
                _pause(v, 1.5)

    print("Viewer closed.")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive MuJoCo cannon viewer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--method", choices=["ss", "ms", "dc"], default="ss",
                        help="ss=single shooting (default), ms=multiple, dc=direct collocation")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Playback speed multiplier (default 1.0, <1 = slower)")
    parser.add_argument("--iters", action="store_true",
                        help="Replay every optimiser iteration one after another")
    parser.add_argument("--pause", type=float, default=1.5,
                        help="Seconds to hold between iterations in --iters mode (default 1.5)")
    args = parser.parse_args()

    result = solve(args.method)
    result["method"] = {"ss": "Single Shooting",
                        "ms": "Multiple Shooting",
                        "dc": "Direct Collocation"}[args.method]

    if args.iters:
        run_viewer_iterations(result, speed=args.speed, inter_pause=args.pause)
    else:
        run_viewer(result, speed=args.speed)


if __name__ == "__main__":
    main()
