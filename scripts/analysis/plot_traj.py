"""Plot exec worker trajectory log — compare raw vs EMA-smoothed actions.

Records both per-tick exec output (_exec.npz) and raw queue arrivals
(_raw.npz).  Use this to diagnose whether jitter comes from the model
output or from interpolation/control.

Usage:
    # After running with RB_TRAJ_LOG=/tmp/traj.npz:
    python scripts/analysis/plot_traj.py /tmp/traj.npz [--save plot.png]
"""

import argparse
import os
import sys

import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib required: pip install matplotlib", file=sys.stderr)
    sys.exit(1)

AXES = ["x", "y", "z", "grip"]
AXIS_LABELS = {"x": "X (m)", "y": "Y (m)", "z": "Z (m)", "grip": "Gripper"}


def _make_t(data, key="t"):
    t = data[key]
    return t - t[0] if len(t) > 0 else t


def _jitter_report(data, t, side, tag):
    """Print per-dimension std-dev to quantify jitter."""
    parts = []
    for ax in AXES:
        k = f"{side}_{ax}"
        if k in data:
            std = float(np.std(data[k]))
            parts.append(f"{ax}={std:.5f}")
    if parts:
        print(f"  [{tag}] {side}: std dev — {', '.join(parts)}")


def plot_traj(npz_path: str, save_path: str | None = None):
    # --- Load exec log ---
    exec_path = npz_path.replace(".npz", "_exec.npz")
    raw_path = npz_path.replace(".npz", "_raw.npz")

    if os.path.exists(exec_path):
        data = dict(np.load(exec_path))
        print(f"Loaded exec:  {exec_path}  ({len(data.get('t',[]))} ticks)")
    elif os.path.exists(npz_path):
        data = dict(np.load(npz_path))
        print(f"Loaded: {npz_path}  ({len(data.get('t',[]))} ticks)")
    else:
        print(f"File not found: {npz_path} or {exec_path}", file=sys.stderr)
        sys.exit(1)

    has_raw_inline = "l_x_raw" in data
    has_dedup = "l_x_raw" in data  # same thing

    # --- Load raw queue log (model outputs as they arrived) ---
    raw_data = None
    if os.path.exists(raw_path):
        raw_data = dict(np.load(raw_path))
        print(f"Loaded raw:   {raw_path}  ({len(raw_data.get('t_recv',[]))} actions)")

    t = _make_t(data)

    # === Figure 1: Position/Gripper vs time, raw vs smoothed overlay ===
    fig1, axes1 = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
    fig1.suptitle("Exec Actions: Raw (interpolated) vs EMA-smoothed", fontsize=13)

    for i, ax_key in enumerate(AXES):
        ax = axes1[i]
        for side, color in [("l", "C0"), ("r", "C1")]:
            k = f"{side}_{ax_key}"
            if k not in data:
                continue
            # EMA smoothed
            ax.plot(t, data[k], linewidth=0.6, alpha=0.9,
                    label=f"{side} ema", color=color)
            # Raw interpolated (pre-EMA) — dashed
            k_raw = f"{k}_raw"
            if k_raw in data:
                ax.plot(t, data[k_raw], linewidth=0.3, alpha=0.5, linestyle="--",
                        label=f"{side} raw", color=color)
        ax.set_ylabel(AXIS_LABELS[ax_key])
        ax.legend(fontsize=6, ncol=4, loc="upper right")
        ax.grid(True, alpha=0.3)
    axes1[-1].set_xlabel("Time (s)")

    # === Figure 2: Raw model outputs overlaid as scatter ===
    if raw_data is not None and len(raw_data.get("t_recv", [])) > 0:
        fig2, axes2 = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
        fig2.suptitle("Raw Model Outputs (from queue) vs Executed EMA", fontsize=13)
        t_raw = _make_t(raw_data, "t_recv")
        actions_raw = raw_data["action"]  # shape (N, 14)
        for i, ax_key in enumerate(AXES):
            ax = axes2[i]
            # EMA executed
            for side, color, offset in [("l", "C0", 0), ("r", "C1", 7)]:
                k = f"{side}_{ax_key}"
                if k in data:
                    ax.plot(t, data[k], linewidth=0.6, alpha=0.7,
                            label=f"{side} ema", color=color)
            # Raw model outputs as scatter (left: dims 0-6, right: dims 7-13)
            dim_map = {"x": 0, "y": 1, "z": 2, "grip": 6}
            dim = dim_map[ax_key]
            for side, color, offset in [("l", "C0", 0), ("r", "C1", 7)]:
                ax.scatter(t_raw, actions_raw[:, offset + dim], s=4, alpha=0.5,
                           color=color, marker=".", label=f"{side} queue")
            ax.set_ylabel(AXIS_LABELS[ax_key])
            ax.legend(fontsize=6, ncol=3, loc="upper right")
            ax.grid(True, alpha=0.3)
        axes2[-1].set_xlabel("Time (s)")
    else:
        fig2 = None

    # === Figure 3: 3D trajectory ===
    fig3 = plt.figure(figsize=(10, 8))
    ax3 = fig3.add_subplot(projection="3d")
    fig3.suptitle("3D Trajectory (EMA)", fontsize=13)
    for side, color in [("l", "C0"), ("r", "C1")]:
        if all(f"{side}_{d}" in data for d in ["x", "y", "z"]):
            x, y, z = data[f"{side}_x"], data[f"{side}_y"], data[f"{side}_z"]
            ax3.plot(x, y, z, linewidth=0.8, label=side, color=color)
            ax3.scatter(x[0], y[0], z[0], marker="o", color=color, s=40)
    ax3.set_xlabel("X (m)"); ax3.set_ylabel("Y (m)"); ax3.set_zlabel("Z (m)")
    ax3.legend(fontsize=8)

    # === Figure 4: Per-dimension jitter (diff of consecutive ticks) ===
    if len(t) > 2:
        fig4, axes4 = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
        fig4.suptitle("Tick-to-Tick Delta (jitter indicator)", fontsize=13)
        for i, ax_key in enumerate(AXES):
            ax = axes4[i]
            for side, color in [("l", "C0"), ("r", "C1")]:
                k = f"{side}_{ax_key}"
                k_raw = f"{k}_raw"
                if k in data:
                    d_ema = np.diff(data[k])
                    ax.plot(t[1:], d_ema, linewidth=0.5, alpha=0.8,
                            label=f"{side} ema Δ", color=color)
                if k_raw in data:
                    d_raw = np.diff(data[k_raw])
                    ax.plot(t[1:], d_raw, linewidth=0.3, alpha=0.4, linestyle="--",
                            label=f"{side} raw Δ", color=color)
            ax.set_ylabel(f"Δ{AXIS_LABELS[ax_key]}")
            ax.legend(fontsize=6, ncol=3, loc="upper right")
            ax.grid(True, alpha=0.3)
            ax.axhline(y=0, color="black", linewidth=0.5, alpha=0.3)
        axes4[-1].set_xlabel("Time (s)")
    else:
        fig4 = None

    # --- Print jitter stats ---
    print("\n--- Jitter (std dev) ---")
    for tag, d in [("EMA", data)]:
        for side in ["l", "r"]:
            _jitter_report(d, t, side, tag)
    if has_raw_inline:
        for side in ["l", "r"]:
            raw_dict = {f"{side}_{ax}": data.get(f"{side}_{ax}_raw") for ax in AXES}
            _jitter_report(data, t, side, "RAW")

    if raw_data is not None:
        actions = raw_data["action"]
        print(f"\nRaw model output range: [{np.min(actions):.4f}, {np.max(actions):.4f}]")
        print(f"Raw model output mean abs: {np.mean(np.abs(actions)):.5f}")

    # --- Save or show ---
    figs = [fig1, fig2, fig3, fig4]
    suffixes = ["xyz", "raw_vs_ema", "3d", "delta"]
    if save_path:
        for fig, suf in zip(figs, suffixes):
            if fig is not None:
                out = save_path.replace(".png", f"_{suf}.png")
                fig.savefig(out, dpi=150, bbox_inches="tight")
                print(f"Saved: {out}")
    else:
        plt.show()


def main():
    p = argparse.ArgumentParser(description="Plot exec worker trajectory log")
    p.add_argument("npz", help="Path to trajectory .npz file (or base path without _exec/_raw)")
    p.add_argument("--save", default=None, help="Save plot to file(s) instead of showing")
    args = p.parse_args()
    plot_traj(args.npz, args.save)


if __name__ == "__main__":
    main()
