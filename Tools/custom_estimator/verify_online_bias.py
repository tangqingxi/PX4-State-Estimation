#!/usr/bin/env python3
"""
Synthetic sign/direction check for the online residual-bias loop.

A perfectly static board is simulated for 200 s at 200 Hz.  The fixed startup
AZ bias is estimated over the first 5 s while the true residual bias is zero.
At t=10 s the residual bias steps to a known value (+0.03 or -0.03 m/s^2) and
stays there.  The barometer reports the true height (0 m) every 250 ms.

Expected direction:
    positive residual -> h_pred drifts down-positive -> r<0
                      -> b_online <- b_online - Ki*r*dt > 0
                      -> az_pred = AZ_debias - b_online is corrected downward.
The sign check is independent of the chosen gain; the gain only sets how fast
the estimate converges.

Usage:
    python3 Tools/custom_estimator/verify_online_bias.py \
        --out build/custom_estimator_log91_experiments
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt

from replay_core import ScheduledReplay

COLOR_ONLINE = "#00b894"
COLOR_CONTROL = "#7a7a7a"
COLOR_STEP = "#3d3d3d"
COLOR_GRID = "#e4e4e2"
COLOR_INK = "#191919"
COLOR_INK_2 = "#666666"
COLOR_SURFACE = "#ffffff"


def simulate(
    true_bias: float,
    ki: float,
    limit: float,
    duration_s: float = 200.0,
    bias_start_s: float = 10.0,
    baro_noise_m: float = 0.0,
    seed: int = 1,
):
    rng = np.random.default_rng(seed)
    dt = 0.005
    t = np.arange(0.0, duration_s, dt)
    replay = ScheduledReplay(alpha=0.20, beta=0.01, ki_online=ki,
                             b_online_limit=limit)

    out = {
        "t": [],
        "b": [],
        "vz": [],
        "h": [],
        "r": [],
        "az_pred": [],
        "bias": [],
    }
    next_baro = 0.0
    for i, ti in enumerate(t):
        bias = true_bias if ti >= bias_start_s else 0.0
        az_raw = bias  # true acceleration is zero; az_raw is the residual
        replay.update_imu(
            int(ti * 1e6), az_raw, static=True, attitude_ready=True,
            dt_s=dt if i else 0.0,
        )

        if ti >= next_baro:
            altitude = rng.normal(0.0, baro_noise_m) if baro_noise_m else 0.0
            replay.update_baro_zero(int(ti * 1e6), altitude, static=True)
            if replay.zero_ready and replay.az_bias is not None:
                replay.fuse(int(ti * 1e6), altitude, online_allowed=True)
            next_baro += 0.25

        out["t"].append(ti)
        out["b"].append(replay.b_online)
        out["vz"].append(replay.vz)
        out["h"].append(replay.h)
        out["r"].append(replay.r)
        out["az_pred"].append(replay.az_pred)
        out["bias"].append(bias)

    for key in out:
        out[key] = np.asarray(out[key], dtype=float)
    out["az_bias"] = replay.az_bias
    out["h0"] = replay.h0
    return out


def metrics(out, true_bias, bias_start_s=10.0):
    t = out["t"]
    after = t >= bias_start_s
    last = t >= t[-1] - 20.0
    b = out["b"][after]
    target = true_bias
    sign_ok = bool(np.sign(out["b"][-1]) == np.sign(true_bias))

    def first_cross(frac):
        idx = np.flatnonzero(after & (np.abs(out["b"] - target) < frac * abs(target)))
        return float(t[idx[0]] - bias_start_s) if idx.size else float("nan")

    return {
        "true_bias_m_s2": float(true_bias),
        "b_end_m_s2": float(out["b"][-1]),
        "sign_ok": sign_ok,
        "t63_s": first_cross(0.37),
        "t90_s": first_cross(0.10),
        "final_vz_mean_m_s": float(np.mean(out["vz"][last])),
        "final_vz_abs_m_s": float(np.mean(np.abs(out["vz"][last]))),
        "final_height_m": float(out["h"][-1]),
        "settled_bias": float(np.mean(b[-4000:])),
    }


def plot(path, data):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), dpi=150, sharex=True)
    fig.patch.set_facecolor(COLOR_SURFACE)

    for col, sign in enumerate((+1.0, -1.0)):
        true_bias = 0.03 * sign
        online = data[("online", sign)]
        control = data[("control", sign)]

        ax_b = axes[0, col]
        ax_v = axes[1, col]

        ax_b.plot(online["t"], online["b"], color=COLOR_ONLINE, lw=1.8,
                  label="b_online (Ki)")
        ax_b.plot(control["t"], control["b"], color=COLOR_CONTROL, lw=1.2,
                  ls="--", label="b_online (Ki=0)")
        ax_b.axhline(true_bias, color=COLOR_STEP, lw=0.9, ls=":",
                     label="true residual bias")
        ax_b.axvline(10.0, color=COLOR_STEP, lw=0.8, ls="--")

        ax_v.plot(online["t"], online["vz"], color=COLOR_ONLINE, lw=1.8,
                  label="vz with online bias")
        ax_v.plot(control["t"], control["vz"], color=COLOR_CONTROL, lw=1.2,
                  ls="--", label="vz without online bias")
        ax_v.axvline(10.0, color=COLOR_STEP, lw=0.8, ls="--")

        for ax in (ax_b, ax_v):
            ax.grid(True, axis="y", color=COLOR_GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.spines["left"].set_color(COLOR_GRID)
            ax.spines["bottom"].set_color(COLOR_GRID)
            ax.tick_params(colors=COLOR_INK_2, labelsize=8)
            legend = ax.legend(loc="best", frameon=True, framealpha=0.92,
                               edgecolor="none", fontsize=8)
            for text in legend.get_texts():
                text.set_color(COLOR_INK_2)

        ax_b.set_title(f"true residual bias {true_bias:+.2f} m/s²",
                       color=COLOR_INK, fontsize=10, loc="left")
        ax_b.set_ylabel("b_online [m/s²]", color=COLOR_INK_2, fontsize=9)
        ax_v.set_ylabel("vz [m/s] (down positive)", color=COLOR_INK_2, fontsize=9)
        ax_v.set_xlabel("time [s]", color=COLOR_INK_2, fontsize=9)

    fig.suptitle("Online residual-bias feedback direction (synthetic static board)",
                 color=COLOR_INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, facecolor=COLOR_SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/custom_estimator_log91_experiments"))
    parser.add_argument("--ki", type=float, default=0.002,
                        help="gain used for the online run (default: 0.002)")
    parser.add_argument("--limit", type=float, default=0.05,
                        help="limit for the synthetic run, m/s^2 (default: 0.05)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    data = {}
    rows = []
    for sign in (+1.0, -1.0):
        true_bias = 0.03 * sign
        data[("online", sign)] = simulate(true_bias, args.ki, args.limit)
        data[("control", sign)] = simulate(true_bias, 0.0, args.limit)

    for sign in (+1.0, -1.0):
        true_bias = 0.03 * sign
        rows.append({
            "case": "positive" if sign > 0 else "negative",
            "online": metrics(data[("online", sign)], true_bias),
            "control": metrics(data[("control", sign)], true_bias),
        })

    plot(args.out / "verify_online_bias.png", data)

    lines = [
        "Synthetic online-bias direction check",
        f"ki={args.ki:g}, limit=±{args.limit:g} m/s^2, static board, baro 4 Hz, true height 0",
        "bias steps at t=10 s",
        "",
    ]
    for row in rows:
        on = row["online"]
        ctrl = row["control"]
        lines.append(f"{row['case']} true bias {on['true_bias_m_s2']:+.3f} m/s^2")
        lines.append(
            f"  online : b_end {on['b_end_m_s2']:+.5f} m/s^2, sign_ok {on['sign_ok']}, "
            f"t63 {on['t63_s']:.1f} s, t90 {on['t90_s']:.1f} s, "
            f"final |vz| {on['final_vz_abs_m_s']:.5f} m/s, h_end {on['final_height_m']:+.4f} m"
        )
        lines.append(
            f"  control: b_end {ctrl['b_end_m_s2']:+.5f} m/s^2, "
            f"final |vz| {ctrl['final_vz_abs_m_s']:.5f} m/s, h_end {ctrl['final_height_m']:+.4f} m"
        )
        lines.append("")

    text = "\n".join(lines)
    (args.out / "verify_online_bias.txt").write_text(text + "\n", encoding="utf-8")
    (args.out / "verify_online_bias.json").write_text(
        json.dumps({"ki": args.ki, "limit": args.limit, "rows": rows}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(text)


if __name__ == "__main__":
    main()
