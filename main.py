"""
main.py
-------
Orchestrates all three trajectory optimisation methods and saves
animated GIFs to the results/ directory.

Usage
-----
    python main.py

Output files (in results/)
    single_shooting_convergence.gif
    multiple_shooting_convergence.gif
    direct_collocation_convergence.gif
    final_comparison.gif
"""

import sys
import time
import numpy as np

# ------------------------------------------------------------------ #
# Make sure src/ is on the path when run from project root
# ------------------------------------------------------------------ #
sys.path.insert(0, ".")

from src import single_shooting, multiple_shooting, direct_collocation
from src import mujoco_viz
from src.physics import X_TARGET, Y_TARGET


# ------------------------------------------------------------------ #
# Banner helpers
# ------------------------------------------------------------------ #
def _banner(text: str) -> None:
    width = 60
    print("\n" + "=" * width)
    print(f"  {text}")
    print("=" * width)


def _report(name: str, result: dict) -> None:
    ok = "OK" if result["converged"] else "DID NOT CONVERGE"
    sf = result["trajectory"][-1]   # last row of trajectory array
    T  = result.get("T", float("nan"))
    print(f"\n  Method         : {name}")
    print(f"  Status         : {ok}")
    print(f"  Iterations     : {result['n_iters']}")
    print(f"  vx0            : {result['vx0']:.4f} m/s")
    print(f"  vy0            : {result['vy0']:.4f} m/s")
    print(f"  T (flight)     : {T:.4f} s")
    print(f"  Cost (0.5|v|²) : {result['cost']:.4f}")
    print(f"  Terminal x     : {sf[0]:.4f}  (target {X_TARGET})")
    print(f"  Terminal y     : {sf[1]:.4f}  (target {Y_TARGET})")


# ------------------------------------------------------------------ #
# Main
# ------------------------------------------------------------------ #
def main() -> None:
    results    = {}
    timings    = {}

    # ---- 1. Single Shooting ---------------------------------------- #
    _banner("1 / 3  SINGLE SHOOTING")
    t0 = time.perf_counter()
    results["Single Shooting"] = single_shooting.run(verbose=True)
    timings["Single Shooting"] = time.perf_counter() - t0
    _report("Single Shooting", results["Single Shooting"])

    # ---- 2. Multiple Shooting -------------------------------------- #
    _banner("2 / 3  MULTIPLE SHOOTING")
    t0 = time.perf_counter()
    results["Multiple Shooting"] = multiple_shooting.run(verbose=True)
    timings["Multiple Shooting"] = time.perf_counter() - t0
    _report("Multiple Shooting", results["Multiple Shooting"])

    # ---- 3. Direct Collocation ------------------------------------- #
    _banner("3 / 3  DIRECT COLLOCATION")
    t0 = time.perf_counter()
    results["Direct Collocation"] = direct_collocation.run(verbose=True)
    timings["Direct Collocation"] = time.perf_counter() - t0
    _report("Direct Collocation", results["Direct Collocation"])

    # ---- Summary --------------------------------------------------- #
    _banner("SUMMARY")
    for name in results:
        r = results[name]
        ok = "converged" if r["converged"] else "FAILED"
        print(f"  {name:<22}  {ok:<12}  "
              f"iters={r['n_iters']:3d}  cost={r['cost']:.4f}  "
              f"time={timings[name]:.2f}s")

    # ---- Rendering ------------------------------------------------- #
    _banner("RENDERING GIFS")

    output_dir = "results/"

    # Convergence GIFs
    for name, key in [
        ("Single Shooting",    "single_shooting_convergence.gif"),
        ("Multiple Shooting",  "multiple_shooting_convergence.gif"),
        ("Direct Collocation", "direct_collocation_convergence.gif"),
    ]:
        print(f"\n► {name}")
        mujoco_viz.save_convergence_gif(
            iterations=results[name]["iterations"],
            output_path=output_dir + key,
            method_name=name,
        )

    # Final comparison GIF
    print("\n► Final comparison (all three methods)")
    final_trajs = {name: r["trajectory"] for name, r in results.items()}
    mujoco_viz.save_comparison_gif(
        trajectories=final_trajs,
        output_path=output_dir + "final_comparison.gif",
    )

    _banner("DONE")
    print(f"\n  GIFs saved to  {output_dir}")
    print("    single_shooting_convergence.gif")
    print("    multiple_shooting_convergence.gif")
    print("    direct_collocation_convergence.gif")
    print("    final_comparison.gif\n")


if __name__ == "__main__":
    main()
