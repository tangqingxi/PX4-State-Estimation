#!/usr/bin/env python3
"""
Expected bench comparison for the integrated CUST_AZ_KI=0.002 firmware.

Runs only the two configurations the bench round needs:

  original  alpha=0.20, beta=0.01, Ki=0 (fixed startup bias only)
  firmware  alpha=0.20, beta=0.01, Ki=0.002, b_online limit +/-0.02 m/s^2

and writes a left-height / right-vz comparison plus a diagnostics figure with
HB, per-fusion r, prediction acceleration and b_online.  This is an offline
prediction from log_91; the bench log from the new firmware should be compared
against these curves.

Usage:
    python3 Tools/custom_estimator/plot_firmware_round.py \
        "/path/to/log_91_2026-12-4-22-46-20.ulg" \
        --out build/custom_estimator_log91_experiments
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
from pyulog import ULog

import replay_experiments as E

COLOR_ORIGINAL = E.COLOR_BASE
COLOR_FIRMWARE = E.COLOR_ONLINE
COLOR_EKF = E.COLOR_EKF


def _plot_compare(path, results, metrics, gaps, episodes, ready_t):
    fig, axes = plt.subplots(4, 2, figsize=(14.5, 13.2), dpi=150)
    fig.patch.set_facecolor(E.COLOR_SURFACE)
    x = results["baseline"].t_s - ready_t

    zooms = [
        (None, "全程"),
        (episodes[0] if episodes else None, "放大：第一次抬升/下降"),
        (episodes[-1] if episodes else None, "放大：最后一次快速升降"),
        ("static", "放大：最后一段静置（在线零偏收敛）"),
    ]

    for row, (zoom, subtitle) in enumerate(zooms):
        ax_h, ax_v = axes[row]

        if zoom is None:
            xlim = (x[0], x[-1])
        elif zoom == "static":
            xlim = (x[-1] - 20.0, x[-1])
        else:
            a, b = zoom
            xlim = (a - ready_t - 2.0, b - ready_t + 2.0)

        ax_h.plot(x, metrics["baseline"]["arrays"]["h"], color=COLOR_ORIGINAL,
                  lw=1.4, label="20 Hz 基线（Ki=0）", zorder=3)
        ax_v.plot(x, results["baseline"].vz, color=COLOR_ORIGINAL,
                  lw=1.4, label="20 Hz 基线（Ki=0）", zorder=3)
        ax_h.plot(x, metrics["online"]["arrays"]["h"], color=COLOR_FIRMWARE,
                  lw=1.5, label="20 Hz 新固件（Ki=0.002）", zorder=4)
        ax_v.plot(x, results["online"].vz, color=COLOR_FIRMWARE,
                  lw=1.5, label="20 Hz 新固件（Ki=0.002）", zorder=4)
        ax_h.plot(x, metrics["baseline"]["arrays"]["ekf_z"], color=COLOR_EKF,
                  lw=1.5, ls="--", label="EKF2 z", zorder=2)
        ax_v.plot(x, metrics["baseline"]["arrays"]["ekf_vz"], color=COLOR_EKF,
                  lw=1.5, ls="--", label="EKF2 vz", zorder=2)

        for ax in (ax_h, ax_v):
            E.shade_gaps(ax, gaps, x_offset=ready_t, annotate=(row == 0))
            ax.axvline(0.0, color=E.COLOR_INK_2, lw=0.7, ls=":", zorder=1)
            ax.set_xlim(xlim)
            E._autoscale_y_visible(ax, xlim)
            E.set_style(ax, "高度 [m]（向下为正）" if ax is ax_h
                        else "垂速 [m/s]（向下为正）", subtitle)

        if row == 0:
            handles, labels = ax_h.get_legend_handles_labels()
            handles.append(plt.Rectangle((0, 0), 1, 1, fc=E.COLOR_GAP,
                                         ec="none", alpha=0.7))
            labels.append("日志丢帧")
            fig.legend(handles, labels, loc="upper center", ncol=4,
                       frameon=False, bbox_to_anchor=(0.5, 0.992), fontsize=9)

    for ax in axes[-1]:
        ax.set_xlabel("相对垂直估计就绪的时间 [s]", color=E.COLOR_INK_2,
                      fontsize=9)

    fig.text(0.01, 0.004,
             "灰色带 = 日志丢帧（指标已排除）。两组共用同一份 200 Hz IMU、"
             "同一组 4 Hz 气压样本和同一套初始化。向下为正。",
             color=E.COLOR_INK_2, fontsize=8, ha="left")
    fig.tight_layout(rect=(0, 0.02, 1, 0.965))
    fig.savefig(path, facecolor=E.COLOR_SURFACE, bbox_inches="tight")
    plt.close(fig)


def _rolling_median(x, y, window=9):
    if len(y) < window:
        return x, y
    pad = window // 2
    padded = np.pad(y, pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, window)
    return x, np.median(windows, axis=1)


def _plot_diagnostics(path, results, gaps, ready_t, b_limit):
    fig, axes = plt.subplots(4, 1, figsize=(14, 13), dpi=150, sharex=True)
    fig.patch.set_facecolor(E.COLOR_SURFACE)
    base = results["baseline"]
    online = results["online"]
    x = base.t_s - ready_t

    axes[0].plot(x, base.hb, color=E.COLOR_HB, lw=0.55, alpha=0.35,
                 label="HB 原始输入")
    hb_x, hb_med = _rolling_median(x, base.hb, window=9)
    axes[0].plot(hb_x, hb_med, color=E.COLOR_HB, lw=1.2,
                 label="HB 9 点中值（仅显示）")
    axes[0].plot(x, base.h, color=COLOR_ORIGINAL, lw=1.0,
                 label="20 Hz 基线 h")
    E.set_style(axes[0], "m",
                "气压高度 HB（未平滑输入）与原始固件高度")

    for name, color, label in (
            ("baseline", COLOR_ORIGINAL, "20 Hz 基线"),
            ("online", COLOR_FIRMWARE, "20 Hz 新固件")):
        group = results[name]
        axes[1].plot(group.event_t_s - ready_t, group.r_event, color=color,
                     ls="none", marker=".", ms=2.0, alpha=0.5,
                     label="_nolegend_")
        rx, ry = _rolling_median(group.event_t_s - ready_t, group.r_event,
                                 window=9)
        axes[1].plot(rx, ry, color=color, lw=1.3, label=label + " 9 笔中值")
    E.set_style(axes[1], "m",
                "逐笔气压高度误差 r = HB - h_pred（点）与 9 笔中值")

    axes[2].plot(x, online.az_debias, color=E.COLOR_HB, lw=0.8,
                 label="AZ_debias（共同）")
    axes[2].plot(x, base.az_pred, color=COLOR_ORIGINAL, lw=0.7, alpha=0.8,
                 label="20 Hz 基线 AZ_pred")
    axes[2].plot(x, online.az_pred, color=COLOR_FIRMWARE, lw=0.9,
                 label="20 Hz 新固件 AZ_pred = AZ_debias - b_online")
    axes[2].set_ylim(-12.0, 12.0)
    E.set_style(axes[2], "m/s^2",
                "进入 IMU 预测的竖直加速度（y 轴截到 ±12；原始峰值到 ±20）")

    axes[3].plot(x, online.b_online, color=COLOR_FIRMWARE, lw=1.5,
                 label="b_online")
    axes[3].axhline(b_limit, color=E.COLOR_INK_2, lw=0.8, ls="--",
                    label="±限幅")
    axes[3].axhline(-b_limit, color=E.COLOR_INK_2, lw=0.8, ls="--")
    axes[3].axhline(0.0, color=E.COLOR_INK_2, lw=0.6, ls=":")
    E.set_style(axes[3], "m/s^2",
                f"在线残余零偏 b_online（Ki={online.ki_online:g}，"
                f"限幅 ±{b_limit:g} m/s²）；缺口期间暂停更新")

    for ax in axes:
        E.shade_gaps(ax, gaps, x_offset=ready_t, annotate=(ax is axes[0]))
        legend = ax.legend(loc="upper right", frameon=True, framealpha=0.92,
                           edgecolor="none", fontsize=8)
        for text in legend.get_texts():
            text.set_color(E.COLOR_INK_2)
    axes[-1].set_xlabel("相对垂直估计就绪的时间 [s]", color=E.COLOR_INK_2,
                        fontsize=9)
    fig.text(0.01, 0.004,
             "HB 为未平滑的 PX4 补偿气压高度输入。灰色带 = 日志丢帧；"
             "缺口期间暂停在线零偏更新。",
             color=E.COLOR_INK_2, fontsize=8, ha="left")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, facecolor=E.COLOR_SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ulog", type=Path)
    parser.add_argument("--out", type=Path,
                        default=Path("build/custom_estimator_log91_experiments"))
    parser.add_argument("--ki", type=float, default=0.002)
    parser.add_argument("--b-limit", type=float, default=0.02)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ulog = ULog(str(args.ulog))
    status = E.load_status(ulog)
    baro = E.load_baro(ulog)
    ekf = E.load_ekf(ulog)
    imu = E.reconstruct_imu(ulog, status)
    # New firmware behavior: every valid vehicle_air_data sample is fused once
    # after initialization.  Build the event list from all 20 Hz samples, not
    # the old firmware's recorded 4 Hz selection.
    events = [
        {"event_t_us": int(t), "baro_t_us": int(t), "alt": float(a)}
        for t, a in zip(baro["t_us"], baro["alt"])
    ]
    gaps = E.detect_gaps(status["t_us"], imu.t_us)
    episodes = E.motion_episodes(ekf, gaps)

    results = {
        "baseline": E.run_group("baseline", "原始固件", imu, events, baro,
                                status, gaps, 0.20, 0.01),
        "online": E.run_group("online", "新固件", imu, events, baro, status,
                              gaps, 0.20, 0.01, args.ki, args.b_limit),
    }
    ready_t = float(results["baseline"].t_s[
        np.argmax(results["baseline"].initialized)
    ])
    metrics = {
        name: E.compute_metrics(result, ekf, gaps, episodes, ready_t)
        for name, result in results.items()
    }

    _plot_compare(args.out / "firmware_expected_ki0002_vs_baseline.png",
                  results, metrics, gaps, episodes, ready_t)
    _plot_diagnostics(args.out / "firmware_expected_diagnostics.png",
                      results, gaps, ready_t, args.b_limit)

    base = metrics["baseline"]
    on = metrics["online"]
    fusion_count = int(len(results["baseline"].event_t_s))
    if fusion_count:
        span = float(results["baseline"].event_t_s[-1] - results["baseline"].event_t_s[0])
        fusion_rate = (fusion_count - 1) / span if span > 0 else float("nan")
    else:
        fusion_rate = float("nan")

    lines = [
        "20 Hz firmware expected bench comparison, log_91 offline replay",
        f"Ki={args.ki:g}, limit=±{args.b_limit:g} m/s^2",
        f"vehicle_air_data samples: {len(baro['t_us'])}, "
        f"custom fusions after init: {fusion_count} ({fusion_rate:.2f} Hz)",
        "",
        "20 Hz baseline (Ki=0):",
        f"  static height std {base['static_height_std_m']:.4f} m, "
        f"static |vz| {base['static_vz_mean_abs_m_s']:.4f} m/s",
        f"  step |dh| median {base['step_abs_median_m']:.4f} m, "
        f"p95 {base['step_abs_p95_m']:.4f} m, max {base['step_abs_max_m']:.4f} m",
        f"  peaks up {base['global_up_peak_m_s']:+.3f} @ "
        f"{base['global_up_peak_t_s']:.2f} s, down "
        f"{base['global_down_peak_m_s']:+.3f} @ "
        f"{base['global_down_peak_t_s']:.2f} s",
        f"  final static |vz| {base['final_static']['vz_abs_m_s']:.4f} m/s, "
        f"dev vs EKF2 {base['final_static']['vz_dev_mean_m_s']:+.4f} m/s",
        f"  post-settle |vz-EKF2| event 2/3 "
        f"{base['episodes'][1]['post_vz_dev_abs_m_s']:.4f}/"
        f"{base['episodes'][2]['post_vz_dev_abs_m_s']:.4f} m/s",
        "",
        "20 Hz new firmware (Ki=0.002):",
        f"  static height std {on['static_height_std_m']:.4f} m, "
        f"static |vz| {on['static_vz_mean_abs_m_s']:.4f} m/s",
        f"  step |dh| median {on['step_abs_median_m']:.4f} m, "
        f"p95 {on['step_abs_p95_m']:.4f} m, max {on['step_abs_max_m']:.4f} m",
        f"  peaks up {on['global_up_peak_m_s']:+.3f} @ "
        f"{on['global_up_peak_t_s']:.2f} s, down "
        f"{on['global_down_peak_m_s']:+.3f} @ "
        f"{on['global_down_peak_t_s']:.2f} s",
        f"  final static |vz| {on['final_static']['vz_abs_m_s']:.4f} m/s, "
        f"dev vs EKF2 {on['final_static']['vz_dev_mean_m_s']:+.4f} m/s",
        f"  post-settle |vz-EKF2| event 2/3 "
        f"{on['episodes'][1]['post_vz_dev_abs_m_s']:.4f}/"
        f"{on['episodes'][2]['post_vz_dev_abs_m_s']:.4f} m/s",
        f"  b_online end {on['online_bias']['b_end_m_s2']:+.5f} m/s^2",
        "",
        "EKF2 reference:",
        f"  peaks up {base['ekf_global_up_peak_m_s']:+.3f} @ "
        f"{base['ekf_global_up_peak_t_s']:.2f} s, down "
        f"{base['ekf_global_down_peak_m_s']:+.3f} @ "
        f"{base['ekf_global_down_peak_t_s']:.2f} s",
        "",
        "NOTE: alpha=0.20, beta=0.01 and Ki=0.002 were tuned at ~4 Hz.",
        "At 20 Hz alpha corrects 5x more often and beta*r/dt is both 5x",
        "larger and 5x more frequent; the first bench round must record this",
        "behavior without retuning.  Historical 4 Hz logs still replay with",
        "replay_experiments.py / replay_ab.py using their recorded fusion events.",
    ]
    text = "\n".join(lines)
    (args.out / "firmware_expected_summary.txt").write_text(
        text + "\n", encoding="utf-8"
    )
    (args.out / "firmware_expected_metrics.json").write_text(
        __import__("json").dumps(
            {
                "baro_samples": int(len(baro["t_us"])),
                "custom_fusions": fusion_count,
                "custom_fusion_rate_hz": fusion_rate,
                "baseline": {k: v for k, v in base.items() if k != "arrays"},
                "online": {k: v for k, v in on.items() if k != "arrays"},
            },
            indent=2,
            allow_nan=True,
        ) + "\n",
        encoding="utf-8",
    )
    print(text)


if __name__ == "__main__":
    main()
