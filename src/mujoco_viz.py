"""
mujoco_viz.py
-------------
Offscreen MuJoCo renderer for cannonball trajectory visualisation.

Workflow
--------
1. Load cannon.xml into a MjModel / MjData pair.
2. For each "iteration" (a trajectory as Nx4 array of [x,y,vx,vy]):
     - Walk along the trajectory time steps.
     - Teleport the ball body to (x, y, 0) by writing qpos directly.
     - Call mj_kinematics to propagate positions.
     - Render an offscreen RGB frame.
3. Collect frames and write an animated GIF via imageio.

Color convention
----------------
Trajectories are coloured from  red (early / bad iterations)
gradually to  green (late / converged iterations), so you can
see the optimiser converging.

For the final comparison GIF all three solutions are shown in
distinct fixed colours.
"""

from __future__ import annotations
import os
import numpy as np
import imageio.v3 as iio
from pathlib import Path

try:
    import mujoco
    HAS_MUJOCO = True
except ImportError:
    HAS_MUJOCO = False

# Path to the MuJoCo XML model
_HERE = Path(__file__).parent.parent
MODEL_PATH = str(_HERE / "models" / "cannon.xml")

# Rendering resolution
WIDTH  = 800
HEIGHT = 480

# Camera name defined in cannon.xml
CAMERA_NAME = "side_cam"

# How many iterations to skip between saved frames (keeps GIF size reasonable)
ITER_STRIDE = 1

# Frames per second for the GIF
GIF_FPS = 8

# Steps per trajectory to render (sub-sample long trajectories)
TRAJ_STEPS = 80


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _lerp_color(t: float) -> tuple[float, float, float]:
    """
    Return RGB tuple interpolated from red (t=0) to green (t=1).
    """
    r = 1.0 - t
    g = t
    b = 0.2
    return (r, g, b)


def _set_ball_pos(model, data, phys_x: float, phys_y: float) -> None:
    """
    Teleport the free-joint ball.
    Physics convention:  x = horizontal,  y = vertical (up)
    MuJoCo convention:   x = horizontal,  z = vertical (up), y = depth
    Mapping: world (phys_x, 0, phys_y)
    """
    jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_joint")
    qpos_adr = model.jnt_qposadr[jnt_id]
    # Free joint layout: [tx, ty, tz, qw, qx, qy, qz]
    data.qpos[qpos_adr:qpos_adr + 3] = [phys_x, 0.0, max(0.0, phys_y)]
    data.qpos[qpos_adr + 3]          = 1.0   # identity quaternion
    data.qpos[qpos_adr + 4:qpos_adr + 7] = 0.0
    mujoco.mj_kinematics(model, data)


# --------------------------------------------------------------------------- #
# Core render function
# --------------------------------------------------------------------------- #

def render_trajectory_frames(
    model,
    data,
    renderer,
    trajectory: np.ndarray,
    color: tuple[float, float, float],
) -> list[np.ndarray]:
    """
    Render a single trajectory and return a list of RGB frames (uint8).

    trajectory : (N, 4) array of [x, y, vx, vy]
    color      : (r, g, b) floats 0-1  — sets the ball geom rgba
    """
    # Temporarily override ball material colour
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
    orig_rgba = model.geom_rgba[geom_id].copy()
    model.geom_rgba[geom_id] = [*color, 1.0]

    # Sub-sample trajectory so every GIF is the same length
    n = len(trajectory)
    indices = np.linspace(0, n - 1, TRAJ_STEPS).astype(int)
    traj_sub = trajectory[indices]

    frames = []
    for state in traj_sub:
        _set_ball_pos(model, data, float(state[0]), float(state[1]))
        renderer.update_scene(data, camera=CAMERA_NAME)
        frame = renderer.render()          # returns (H, W, 3) uint8
        frames.append(frame)

    # Restore original colour
    model.geom_rgba[geom_id] = orig_rgba
    return frames


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def save_convergence_gif(
    iterations: list[np.ndarray],
    output_path: str,
    method_name: str = "",
) -> None:
    """
    Build and save a GIF showing how the trajectory evolves across iterations.

    iterations : list of (N, 4) trajectory arrays (one per optimiser step)
    output_path: filesystem path for the .gif file
    """
    if not HAS_MUJOCO:
        print("[mujoco_viz] MuJoCo not available — falling back to matplotlib GIF.")
        _save_matplotlib_gif(iterations, output_path, method_name)
        return

    model    = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data     = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)

    n_iters = len(iterations)
    stride  = max(1, n_iters // 30)   # keep at most ~30 trajectory "snapshots"

    all_frames = []
    selected = list(range(0, n_iters, stride))
    if (n_iters - 1) not in selected:
        selected.append(n_iters - 1)

    print(f"  Rendering {len(selected)} trajectory snapshots for {method_name} …")
    for idx, it_idx in enumerate(selected):
        t = idx / max(1, len(selected) - 1)
        color = _lerp_color(t)
        traj  = iterations[it_idx]
        frames = render_trajectory_frames(model, data, renderer, traj, color)
        # Only take first and last frame of each trajectory to keep GIF short
        # For the final iteration keep all frames
        if it_idx == selected[-1]:
            all_frames.extend(frames)
        else:
            all_frames.extend(frames[:3] + frames[-1:])

    renderer.close()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    iio.imwrite(output_path, all_frames, fps=GIF_FPS, loop=0)
    print(f"  Saved → {output_path}")


def save_comparison_gif(
    trajectories: dict[str, np.ndarray],
    output_path: str,
) -> None:
    """
    Build a GIF showing the three final optimised trajectories sequentially.

    trajectories : dict mapping method_name -> (N,4) trajectory array
    """
    COLORS = {
        "Single Shooting":   (0.9, 0.3, 0.1),
        "Multiple Shooting": (0.1, 0.5, 0.9),
        "Direct Collocation":(0.2, 0.85, 0.3),
    }

    if not HAS_MUJOCO:
        print("[mujoco_viz] MuJoCo not available — falling back to matplotlib GIF.")
        _save_matplotlib_comparison_gif(trajectories, output_path)
        return

    model    = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data     = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)

    all_frames = []
    for name, traj in trajectories.items():
        color = COLORS.get(name, (0.7, 0.7, 0.7))
        print(f"  Rendering final trajectory: {name} …")
        frames = render_trajectory_frames(model, data, renderer, traj, color)
        # Prepend a pause of 6 frames at start position
        all_frames.extend([frames[0]] * 6)
        all_frames.extend(frames)
        # Pause at end
        all_frames.extend([frames[-1]] * 10)

    renderer.close()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    iio.imwrite(output_path, all_frames, fps=GIF_FPS, loop=0)
    print(f"  Saved → {output_path}")


# --------------------------------------------------------------------------- #
# Matplotlib fallback (no MuJoCo required)
# --------------------------------------------------------------------------- #

def _traj_to_frames_mpl(
    iterations: list[np.ndarray],
    title: str = "",
    stride: int = 1,
) -> list[np.ndarray]:
    """Render trajectory evolution using matplotlib, return list of RGB arrays."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    from src.physics import X_TARGET, Y_TARGET

    selected = list(range(0, len(iterations), stride))
    if (len(iterations) - 1) not in selected:
        selected.append(len(iterations) - 1)

    # For colourmap: each selected index maps to a colour
    cmap = cm.get_cmap("RdYlGn")
    frames = []

    for idx, it_idx in enumerate(selected):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.set_facecolor("#1a1a2e")
        fig.patch.set_facecolor("#1a1a2e")

        # Draw all previous (faded) trajectories
        for prev_idx, prev_it in enumerate(selected[:idx]):
            traj = iterations[prev_it]
            t = prev_idx / max(1, len(selected) - 1)
            c = cmap(t)
            ax.plot(traj[:, 0], traj[:, 1], color=c, alpha=0.25, linewidth=0.8)

        # Draw current trajectory
        traj = iterations[it_idx]
        t = idx / max(1, len(selected) - 1)
        c = cmap(t)
        ax.plot(traj[:, 0], traj[:, 1], color=c, linewidth=2.0,
                label=f"Iter {it_idx + 1}")

        # Target marker
        ax.axvline(X_TARGET, color="#ff4444", linewidth=1.5, linestyle="--", alpha=0.7)
        ax.plot(X_TARGET, Y_TARGET, "r*", markersize=12, zorder=5)

        # Cannon marker
        ax.plot(0, 0, "ks", markersize=8, zorder=5)

        ax.set_xlim(-0.5, 12)
        ax.set_ylim(-1, 8)
        ax.set_xlabel("x (m)", color="white")
        ax.set_ylabel("y (m)", color="white")
        ax.tick_params(colors="white")
        ax.set_title(f"{title}  —  Iteration {it_idx + 1} / {len(iterations)}",
                     color="white", fontsize=12)
        ax.spines[:].set_color("#444")
        ax.legend(loc="upper right", fontsize=8, facecolor="#222", labelcolor="white")

        # Convert figure to numpy array
        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        frames.append(buf.copy())
        plt.close(fig)

    return frames


def _save_matplotlib_gif(
    iterations: list[np.ndarray],
    output_path: str,
    method_name: str = "",
) -> None:
    stride = max(1, len(iterations) // 30)
    frames = _traj_to_frames_mpl(iterations, title=method_name, stride=stride)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    iio.imwrite(output_path, frames, fps=GIF_FPS, loop=0)
    print(f"  Saved (matplotlib) → {output_path}")


def _save_matplotlib_comparison_gif(
    trajectories: dict[str, np.ndarray],
    output_path: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.physics import X_TARGET, Y_TARGET

    COLORS_MPL = {
        "Single Shooting":    "#e05720",
        "Multiple Shooting":  "#2080e0",
        "Direct Collocation": "#20d060",
    }

    frames = []
    traj_list = list(trajectories.items())

    for end_idx in range(1, len(traj_list) + 1):
        for step in range(80):
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.set_facecolor("#1a1a2e")
            fig.patch.set_facecolor("#1a1a2e")

            # Draw completed trajectories
            for name, traj in traj_list[:end_idx - 1]:
                col = COLORS_MPL.get(name, "grey")
                ax.plot(traj[:, 0], traj[:, 1], color=col, linewidth=2.0,
                        alpha=0.5, label=name)

            # Draw current trajectory up to 'step'
            name, traj = traj_list[end_idx - 1]
            col = COLORS_MPL.get(name, "grey")
            n = len(traj)
            end_step = int((step + 1) / 80 * n)
            ax.plot(traj[:end_step, 0], traj[:end_step, 1],
                    color=col, linewidth=2.5, label=name)

            # Target
            ax.axvline(X_TARGET, color="#ff4444", linewidth=1.5, linestyle="--", alpha=0.7)
            ax.plot(X_TARGET, Y_TARGET, "r*", markersize=12, zorder=5)
            ax.plot(0, 0, "ks", markersize=8, zorder=5)

            ax.set_xlim(-0.5, 12); ax.set_ylim(-1, 8)
            ax.set_xlabel("x (m)", color="white"); ax.set_ylabel("y (m)", color="white")
            ax.tick_params(colors="white")
            ax.set_title("Final Trajectories Comparison", color="white", fontsize=12)
            ax.spines[:].set_color("#444")
            ax.legend(loc="upper right", fontsize=9, facecolor="#222", labelcolor="white")

            fig.canvas.draw()
            buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            frames.append(buf.copy())
            plt.close(fig)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    iio.imwrite(output_path, frames, fps=GIF_FPS, loop=0)
    print(f"  Saved (matplotlib) → {output_path}")
