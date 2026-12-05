#!/usr/bin/env python3
"""
Replay the smoothed output height (CUST_HOUT_TAU) on real logs.

For each ULog the replay reconstructs the same ~200 Hz IMU stream and the same
barometer fusion schedule used by the firmware replay, then runs the vertical
estimator once per output time constant:

    tau = 0        h_out == h_fused (original curve)
    tau = 0.05 s   first-order output smoothing
    tau = 0.10 s   first-order output smoothing

All groups for a log share exactly the same inputs, initialization and height
zero.  Only the output-height recursion differs, so h_fused and vz must be
bit-identical across groups.

The firmware update is mirrored from VerticalEstimator.cpp:

    h_fused, vz : original alpha-beta + online-bias equations
    h_out      += delta_h_imu
    gain        = 1 - exp(-dt_imu / tau)
    h_out      += gain * (h_fused - h_out)

Barometer samples never write h_out directly.  h_out is resynchronized whenever
the internal height is initialized or re-initialized.

Usage:
    python3 Tools/custom_estimator/replay_output_smoothing.py \
        "/path/to/log_92.ulg" "/path/to/log_93.ulg" \
        --out build/custom_estimator_height_out
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
from pyulog import ULog

import replay_experiments as E
from replay_core import ScheduledReplay

NAN = float("nan")

COLOR_TAU = {
    0.0: "#257de0",      # blue: internal fused height
    0.05: "#f47230",     # orange
    0.10: "#00a884",     # aqua
}
COLOR_EKF = "#3d3d3d"
COLOR_HB = "#7a7a7a"
COLOR_GRID = "#e4e4e2"
COLOR_GAP = "#d8d8d4"
COLOR_INK = "#191919"
COLOR_INK_2 = "#666666"
COLOR_SURFACE = "#ffffff"

LINESTYLE = {0.0: "-", 0.05: (0, (5, 2)), 0.10: (0, (2, 2))}
LINEWIDTH = {0.0: 1.9, 0.05: 1.5, 0.10: 1.3}


@dataclass
class ReplayResult:
    tau: float
    alpha: float
    beta: float
    ki: float
    t_us: np.ndarray
    t_s: np.ndarray
    h: np.ndarray
    h_out: np.ndarray
    vz: np.ndarray
    hb: np.ndarray
    az_pred: np.ndarray
    az_debias: np.ndarray
    b_online: np.ndarray
    initialized: np.ndarray
    event_t_s: np.ndarray
    event_hc: np.ndarray
    event_r: np.ndarray
    event_rows: np.ndarray
    counters: object
    bridged: np.ndarray


def _label(tau: float, fused: bool = False) -> str:
    if tau <= 0.0:
        return "τ=0（h_fused，原曲线）" if fused else "τ=0 (h_fused)"
    return f"τ={tau:.2f} s"


def run_replay(imu, events, baro, status, gaps, alpha, beta, ki, tau):
    """Mirror replay_experiments.run_group and record the output height."""
    replay = ScheduledReplay(
        alpha=alpha,
        beta=beta,
        ki_online=ki,
        b_online_limit=0.02 if ki > 0.0 else 0.0,
        height_output_tau_s=tau,
    )
    t_us = imu.t_us
    gap_pause = E.gap_mask(t_us * 1e-6, gaps, pre=0.0, post=0.5)

    arrays = {key: [] for key in ("h", "h_out", "vz", "hb", "az_pred", "az_debias", "b", "init", "bridged")}
    event_t, event_r, event_hc, event_rows = [], [], [], []

    bi = 0
    ei = 0
    bridged_time = []

    for i in range(len(t_us)):
        t = int(t_us[i])
        dt = float(imu.dt_s[i])

        replay.update_imu(
            t, float(imu.az_raw[i]), bool(imu.static[i]),
            bool(imu.attitude_ready[i]), dt,
        )

        latest = -1

        while bi < len(baro["t_us"]) and int(baro["t_us"][bi]) <= t:
            latest = bi
            bi += 1

        if latest >= 0:
            replay.update_baro_zero(
                int(baro["t_us"][latest]), float(baro["alt"][latest]),
                bool(imu.static[i]),
            )

        bridged = False

        if i > 0 and dt > E.MAJOR_GAP_S and replay.initialized:
            pre = int(np.searchsorted(status["t_us"], t_us[i - 1], side="right") - 1)
            post = int(np.searchsorted(status["t_us"], t, side="left"))

            if 0 <= pre < len(status["t_us"]) and post < len(status["t_us"]):
                dh = float(status["height"][post] - status["height"][pre])
                dv = float(status["vz"][post] - status["vz"][pre])
                replay.bridge(dh, dv, int(status["t_us"][post]))
                bridged = True
                bridged_time.append(t * 1e-6)

                while ei < len(events) and events[ei]["event_t_us"] <= int(status["t_us"][post]):
                    ei += 1

        while ei < len(events) and events[ei]["event_t_us"] <= t:
            ev = events[ei]
            online_allowed = (not bridged) and (not gap_pause[i])
            before = len(replay.fusions)
            applied = replay.fuse(ev["baro_t_us"], ev["alt"], online_allowed=online_allowed)

            if applied and len(replay.fusions) > before:
                rec = replay.fusions[-1]
                event_t.append(t * 1e-6)
                event_r.append(rec.r_m)
                event_hc.append(rec.h_correction_m)
                event_rows.append(i)

            ei += 1

        arrays["h"].append(replay.h)
        arrays["h_out"].append(replay.h_out)
        arrays["vz"].append(replay.vz)
        arrays["hb"].append(replay.hb)
        arrays["az_pred"].append(replay.az_pred)
        arrays["az_debias"].append(replay.az_debias)
        arrays["b"].append(replay.b_online)
        arrays["init"].append(replay.initialized)
        arrays["bridged"].append(bridged)

    arr = {key: np.asarray(value, dtype=float) for key, value in arrays.items()}

    return ReplayResult(
        tau=tau,
        alpha=alpha,
        beta=beta,
        ki=ki,
        t_us=t_us,
        t_s=t_us.astype(float) * 1e-6,
        h=arr["h"],
        h_out=arr["h_out"],
        vz=arr["vz"],
        hb=arr["hb"],
        az_pred=arr["az_pred"],
        az_debias=arr["az_debias"],
        b_online=arr["b"],
        initialized=arr["init"].astype(bool),
        event_t_s=np.asarray(event_t, dtype=float),
        event_hc=np.asarray(event_hc, dtype=float),
        event_r=np.asarray(event_r, dtype=float),
        event_rows=np.asarray(event_rows, dtype=int),
        counters=replay.counters,
        bridged=arr["bridged"].astype(bool),
    )


def _interp(t_new, t, y, valid=None):
    return E._interp_valid(t_new, t, y, valid)


def _rolling_median(y, window):
    window = max(3, int(window))
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(np.asarray(y, dtype=float), pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, window)
    return np.median(windows, axis=1)


def _first_crossing(t, y, start, threshold, direction, until=None):
    """First sample at/after start where y crosses threshold in direction."""
    mask = t >= start
    if until is not None:
        mask &= t <= until
    idx = np.flatnonzero(mask)
    for i in idx:
        if direction < 0 and y[i] <= threshold:
            return float(t[i])
        if direction > 0 and y[i] >= threshold:
            return float(t[i])
    return NAN


def _detect_phases(t, h_ref, vz_ref, ready_t):
    """Major lift/plateau/down phases from the internal fused state.

    The trigger is vertical speed, not absolute height: the barometer drifts
    slowly by tens of centimetres over minutes, while a real lift reaches
    ~1 m/s.  Height is smoothed with a 0.3 s rolling median for phase values.
    """
    dt = float(np.median(np.diff(t)))
    h_med = _rolling_median(h_ref, round(0.3 / dt))

    strong = np.flatnonzero((np.abs(vz_ref) > 0.5) & (t > ready_t + 2.0))
    if strong.size == 0:
        return {
            "baseline_m": 0.0, "motion_start_s": NAN,
            "plateau_start_s": NAN, "plateau_m": NAN, "down_start_s": NAN,
            "direction": 0, "h_med": h_med,
        }

    peak = int(strong[0])
    i = peak

    while i > 0 and abs(vz_ref[i - 1]) > 0.1:
        i -= 1

    motion_start = float(t[i])
    direction = -1 if vz_ref[peak] < 0 else 1
    base_mask = (t >= motion_start - 5.0) & (t <= motion_start - 1.0)
    if not np.any(base_mask):
        base_mask = (t >= ready_t + 2.0) & (t <= ready_t + 6.0)

    baseline = float(np.median(h_med[base_mask])) if np.any(base_mask) else 0.0

    # End of the main lift: first sustained return of speed below 0.1 m/s.
    j = peak

    while j < len(t) - 1 and abs(vz_ref[j]) > 0.1:
        j += 1

    plateau_start = float(t[j])
    plateau_end = min(plateau_start + 5.0, float(t[-1]))
    plateau_mask = (t >= plateau_start + 1.0) & (t <= plateau_end)
    plateau = float(np.median(h_med[plateau_mask])) if np.any(plateau_mask) else float(h_med[j])

    # Opposite-direction fast motion after the high point.
    down_mask = (t > plateau_start + 1.0) & (direction * vz_ref < -0.3)
    down_idx = np.flatnonzero(down_mask)
    down_start = float(t[down_idx[0]]) if down_idx.size else float(t[-1])

    return {
        "baseline_m": baseline,
        "motion_start_s": motion_start,
        "plateau_start_s": plateau_start,
        "plateau_m": plateau,
        "down_start_s": down_start,
        "direction": direction,
        "h_med": h_med,
    }


def analyze_log(path, taus):
    ulog = ULog(str(path))
    status = E.load_status(ulog)
    baro = E.load_baro(ulog)
    ekf = E.load_ekf(ulog)
    imu = E.reconstruct_imu(ulog, status)
    events = E.extract_fusion_events(status, baro)
    gaps = E.detect_gaps(status["t_us"], imu.t_us)

    raw_status = ulog.get_dataset("custom_estimator_status").data
    alpha = float(raw_status["alpha"][-1])
    beta = float(raw_status["beta"][-1])
    ki = float(raw_status["az_ki"][-1])

    results = {
        tau: run_replay(imu, events, baro, status, gaps, alpha, beta, ki, tau)
        for tau in taus
    }
    ref = results[taus[0]]
    ready_t = float(ref.t_s[np.flatnonzero(ref.initialized)[0]]) if np.any(ref.initialized) else float(ref.t_s[0])

    # Shared height zero: one common offset for every custom group.
    zero_mask = (ref.t_s >= ready_t + 1.0) & (ref.t_s <= ready_t + 3.0) & ref.initialized
    h_zero = float(np.mean(ref.h[zero_mask])) if np.any(zero_mask) else 0.0

    ekf_z = _interp(ref.t_s, ekf["t_s"], ekf["z"], ekf["z_valid"])
    ekf_vz = _interp(ref.t_s, ekf["t_s"], ekf["vz"], ekf["vz_valid"])
    ekf_zero_mask = (ekf["t_s"] >= ready_t + 1.0) & (ekf["t_s"] <= ready_t + 3.0) & ekf["z_valid"]
    ekf_zero = float(np.mean(ekf["z"][ekf_zero_mask])) if np.any(ekf_zero_mask) else 0.0
    ekf_z = ekf_z - ekf_zero

    valid_all = ref.initialized & ~E.gap_mask(ref.t_s, gaps)
    # EKF2 vertical speed is the motion reference for phase detection: it is
    # independent of the replay and its residual logger-gap artifacts.
    phases = _detect_phases(ref.t_s, ref.h - h_zero, ekf_vz, ready_t)
    motion_start = phases["motion_start_s"]
    plateau_start = phases["plateau_start_s"]
    plateau = phases["plateau_m"]
    down_start = phases["down_start_s"]
    direction = phases["direction"]
    baseline = phases["baseline_m"]

    quiet_start, quiet_end = ready_t + 5.0, (motion_start - 2.0 if np.isfinite(motion_start) else ready_t + 30.0)
    quiet = valid_all & (ref.t_s >= quiet_start) & (ref.t_s <= quiet_end)

    metrics = {
        "log": str(path),
        "parameters": {"alpha": alpha, "beta": beta, "az_ki": ki},
        "taus": list(taus),
        "ready_t_s": ready_t,
        "height_zero_m": h_zero,
        "gaps_s": [[float(a), float(b)] for a, b in gaps],
        "phases": {
            "baseline_m": baseline,
            "motion_start_s": motion_start,
            "plateau_start_s": plateau_start,
            "plateau_m": plateau,
            "down_start_s": down_start,
            "direction": int(direction),
        },
        "quiet_window_s": [float(quiet_start), float(quiet_end)],
        "groups": {},
    }

    # Internal state identity across output time constants.
    identity = {}
    for tau in taus[1:]:
        g = results[tau]
        identity[str(tau)] = {
            "max_abs_h_minus_tau0_m": float(np.max(np.abs(g.h - ref.h))),
            "max_abs_vz_minus_tau0_m_s": float(np.max(np.abs(g.vz - ref.vz))),
            "max_abs_b_online_minus_tau0_m_s2": float(np.max(np.abs(g.b_online - ref.b_online))),
        }
    metrics["internal_identity"] = identity

    # Static single-frame output steps and fusion corrections.
    event_ok = quiet[np.clip(ref.event_rows, 0, len(ref.t_s) - 1)] if len(ref.event_rows) else np.zeros(0, dtype=bool)
    hc_quiet = np.abs(ref.event_hc[event_ok]) if len(ref.event_hc) else np.zeros(0)

    # Common lift threshold: 20 % of the fused baseline-to-plateau displacement.
    # A 0.1 s rolling median is used first so a single static barometer step
    # cannot trigger the crossing.
    if np.isfinite(motion_start) and np.isfinite(plateau) and direction != 0:
        lift_threshold = baseline + 0.20 * (plateau - baseline)
        ekf_base_mask = (ref.t_s >= ready_t + 2.0) & (ref.t_s <= ready_t + 6.0)
        ekf_base = float(np.median(ekf_z[ekf_base_mask]))
        ekf_plateau_mask = (ref.t_s >= plateau_start) & (ref.t_s <= plateau_start + 2.0)
        ekf_plateau = float(np.median(ekf_z[ekf_plateau_mask]))
        ekf_threshold = ekf_base + 0.20 * (ekf_plateau - ekf_base)
        ekf_lift = _first_crossing(ref.t_s, ekf_z, motion_start - 0.5,
                                   ekf_threshold, direction, down_start)
    else:
        lift_threshold = NAN
        ekf_lift = NAN

    for tau in taus:
        g = results[tau]
        h = g.h - h_zero
        h_out = g.h_out - h_zero
        step = np.abs(np.diff(g.h_out))[quiet[1:]]
        step_h = np.abs(np.diff(g.h))[quiet[1:]]
        group = {
            "tau_s": tau,
            "h_out_tracking_rms_vs_tau0_m": float(np.sqrt(np.nanmean((h_out - h) ** 2))),
            "h_out_lag_rms_vs_fused_m": float(np.sqrt(np.nanmean((g.h_out - g.h) ** 2))),
            "static_one_frame_step_p95_m": float(np.percentile(step, 95)) if step.size else NAN,
            "static_one_frame_step_max_m": float(np.max(step)) if step.size else NAN,
            "static_one_frame_step_fused_p95_m": float(np.percentile(step_h, 95)) if step_h.size else NAN,
            "static_one_frame_step_fused_max_m": float(np.max(step_h)) if step_h.size else NAN,
            "fusion_hc_median_m": float(np.median(hc_quiet)) if hc_quiet.size else NAN,
            "fusion_hc_p95_m": float(np.percentile(hc_quiet, 95)) if hc_quiet.size else NAN,
            "fusion_hc_max_m": float(np.max(hc_quiet)) if hc_quiet.size else NAN,
            "fusion_count_quiet": int(event_ok.sum()),
        }

        if np.isfinite(lift_threshold):
            dt = float(np.median(np.diff(g.t_s)))
            lift_h_out = _rolling_median(h_out, round(0.1 / dt))
            lift_ref = _rolling_median(ref.h - h_zero, round(0.1 / dt))
            lift_t = _first_crossing(g.t_s, lift_h_out, motion_start - 0.5,
                                     lift_threshold, direction, down_start)
            ref_lift_t = _first_crossing(ref.t_s, lift_ref, motion_start - 0.5,
                                         lift_threshold, direction, down_start)
            group["lift_threshold_m"] = lift_threshold
            group["lift_start_t_s"] = lift_t
            group["lift_delay_vs_motion_start_s"] = lift_t - motion_start
            group["lift_delay_vs_tau0_s"] = lift_t - ref_lift_t
            group["lift_delay_vs_ekf2_s"] = lift_t - ekf_lift

            lift_mask = (g.t_s >= motion_start) & (g.t_s <= plateau_start) & valid_all
            lag = (g.h_out - g.h)[lift_mask]
            group["max_abs_out_lag_during_lift_m"] = float(np.max(np.abs(lag))) if lag.size else NAN
            group["rms_out_lag_during_lift_m"] = float(np.sqrt(np.mean(lag ** 2))) if lag.size else NAN
        else:
            group["lift_threshold_m"] = NAN
            group["lift_start_t_s"] = NAN
            group["lift_delay_vs_motion_start_s"] = NAN
            group["lift_delay_vs_tau0_s"] = NAN
            group["lift_delay_vs_ekf2_s"] = NAN
            group["max_abs_out_lag_during_lift_m"] = NAN
            group["rms_out_lag_during_lift_m"] = NAN

        if np.isfinite(plateau_start) and np.isfinite(plateau) and np.isfinite(down_start):
            dt = float(np.median(np.diff(g.t_s)))
            h_out_med = _rolling_median(h_out, round(0.2 / dt))
            settle_t = E._settle_time(
                g.t_s, h_out_med, valid_all, plateau_start,
                down_start if down_start > plateau_start + 1.0 else g.t_s[-1],
                plateau, tol=0.03, hold=0.5,
            )
            group["plateau_start_t_s"] = plateau_start
            group["plateau_final_m"] = plateau
            group["settle_time_s"] = settle_t
        else:
            group["plateau_start_t_s"] = NAN
            group["plateau_final_m"] = NAN
            group["settle_time_s"] = NAN

        tail_start = max(float(g.t_s[-1]) - 10.0, ready_t + 10.0)
        tail = valid_all & (g.t_s >= tail_start)
        group["tail_window_s"] = [float(tail_start), float(g.t_s[-1])]
        group["tail_mean_m"] = float(np.mean(h_out[tail])) if np.any(tail) else NAN
        group["tail_std_m"] = float(np.std(h_out[tail])) if np.any(tail) else NAN
        ekf_tail = ekf_z[tail]
        ekf_tail = ekf_tail[np.isfinite(ekf_tail)]
        group["tail_ekf2_mean_m"] = float(np.mean(ekf_tail)) if ekf_tail.size else NAN
        group["tail_mean_minus_ekf2_m"] = (
            group["tail_mean_m"] - group["tail_ekf2_mean_m"]
            if np.isfinite(group["tail_mean_m"]) and np.isfinite(group["tail_ekf2_mean_m"]) else NAN
        )

        metrics["groups"][str(tau)] = group

    # Fidelity of the replayed internal state against the firmware log.
    t_status = status["t_us"].astype(float) * 1e-6
    keep = (t_status >= ready_t) & (t_status <= ref.t_s[-1])
    h_logged = status["height"][keep]
    vz_logged = status["vz"][keep]
    t_keep = t_status[keep]
    h_replay = np.interp(t_keep, ref.t_s, ref.h)
    vz_replay = np.interp(t_keep, ref.t_s, ref.vz)
    good = np.isfinite(h_logged) & np.isfinite(vz_logged) & ~E.gap_mask(t_keep, gaps)
    metrics["firmware_fidelity"] = {
        "samples": int(good.sum()),
        "h_rms_m": float(np.sqrt(np.mean((h_replay[good] - h_logged[good]) ** 2))),
        "h_max_m": float(np.max(np.abs(h_replay[good] - h_logged[good]))),
        "vz_rms_m_s": float(np.sqrt(np.mean((vz_replay[good] - vz_logged[good]) ** 2))),
        "vz_max_m_s": float(np.max(np.abs(vz_replay[good] - vz_logged[good]))),
    }

    return {
        "path": Path(path),
        "ulog": ulog,
        "results": results,
        "ref": ref,
        "status": status,
        "baro": baro,
        "ekf": ekf,
        "imu": imu,
        "events": events,
        "gaps": gaps,
        "phases": phases,
        "ready_t": ready_t,
        "h_zero": h_zero,
        "ekf_zero": ekf_zero,
        "ekf_z": ekf_z,
        "ekf_vz": ekf_vz,
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def _shade(ax, gaps, ready_t, annotate=False):
    E.shade_gaps(ax, gaps, x_offset=ready_t, annotate=annotate)


def plot_height_vz(data, out_path):
    ref = data["ref"]
    ready_t = data["ready_t"]
    t0 = float(ref.t_s[0])
    t = ref.t_s - t0
    phases = data["phases"]
    gaps = data["gaps"]
    ready_x = ready_t - t0

    motion = phases["motion_start_s"]
    if np.isfinite(motion):
        lift_xlim = (motion - t0 - 3.0, motion - t0 + 8.0)
    else:
        lift_xlim = (t[0], t[-1])

    p0, p1 = phases["plateau_start_s"], phases["down_start_s"]
    if np.isfinite(p0) and np.isfinite(p1):
        settle_xlim = (max(t[0], p0 - t0 - 2.0), min(t[-1], p1 - t0 + 1.0))
    else:
        settle_xlim = (t[-1] - 10.0, t[-1])

    tail_xlim = (max(t[0], t[-1] - 10.0), t[-1])
    full_xlim = (t[0], min(t[-1], (motion - t0 + 40.0) if np.isfinite(motion) else t[-1]))
    rows = [
        (full_xlim, "主过程"),
        (lift_xlim, "放大：抬升开始"),
        (settle_xlim, "放大：高处平台与稳定"),
        (tail_xlim, "尾段静置：长期高度漂移"),
    ]

    fig, axes = plt.subplots(4, 2, figsize=(14.5, 14.5), dpi=150)
    fig.patch.set_facecolor(COLOR_SURFACE)

    for row, (xlim, subtitle) in enumerate(rows):
        ax_h, ax_v = axes[row]
        for tau in data["results"]:
            g = data["results"][tau]
            ax_h.plot(t, g.h_out - data["h_zero"], color=COLOR_TAU[tau],
                      ls=LINESTYLE[tau], lw=LINEWIDTH[tau],
                      label=_label(tau, fused=(tau == 0.0)), zorder=3 + tau)
            ax_v.plot(t, g.vz, color=COLOR_TAU[tau], ls=LINESTYLE[tau],
                      lw=LINEWIDTH[tau], label=_label(tau), zorder=3 + tau)

        ax_h.plot(data["ekf"]["t_s"] - t0, data["ekf"]["z"] - data["ekf_zero"],
                  color=COLOR_EKF, lw=1.3, ls="--", label="EKF2 z", zorder=2)
        ax_v.plot(data["ekf"]["t_s"] - t0, data["ekf"]["vz"],
                  color=COLOR_EKF, lw=1.3, ls="--", label="EKF2 vz", zorder=2)

        for ax in (ax_h, ax_v):
            _shade(ax, gaps, t0, annotate=(row == 0))
            ax.axvline(ready_x, color=COLOR_INK_2, lw=0.7, ls=":", zorder=1)
            ax.set_xlim(xlim)
            E._autoscale_y_visible(ax, xlim)
            E.set_style(
                ax,
                "高度 [m]（向下为正）" if ax is ax_h else "垂速 [m/s]（向下为正）",
                subtitle,
            )

        if row == 0:
            handles, labels = ax_h.get_legend_handles_labels()
            h2, l2 = ax_v.get_legend_handles_labels()
            handles += h2[:1]
            labels += l2[:1]
            handles.append(plt.Rectangle((0, 0), 1, 1, fc=COLOR_GAP, ec="none", alpha=0.7))
            labels.append("日志丢帧")
            fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
                       bbox_to_anchor=(0.5, 0.996), fontsize=9)

    for ax in axes[-1]:
        ax.set_xlabel("相对模块首个样本的时间 [s]", color=COLOR_INK_2, fontsize=9)

    fig.text(0.01, 0.003,
             "左栏只比较高度估计，右栏只比较垂速估计。三组共用同一份 IMU、同一组气压样本、"
             "同一初始化和同一高度零点。右栏三条垂速曲线重合（内部状态完全一致）。向下为正。",
             color=COLOR_INK_2, fontsize=8, ha="left")
    fig.tight_layout(rect=(0, 0.015, 1, 0.968))
    fig.savefig(out_path, facecolor=COLOR_SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_diagnostics(data, out_path):
    ref = data["ref"]
    ready_t = data["ready_t"]
    t0 = float(ref.t_s[0])
    t = ref.t_s - t0
    gaps = data["gaps"]
    quiet_start, quiet_end = data["metrics"]["quiet_window_s"]
    qx = (quiet_start - t0, quiet_end - t0)

    fig, axes = plt.subplots(4, 1, figsize=(14, 13), dpi=150, sharex=False)
    fig.patch.set_facecolor(COLOR_SURFACE)

    ax = axes[0]
    ax.plot(t, ref.hb, color=COLOR_HB, lw=1.0, label="气压 HB", zorder=3)
    ax.plot(t, ref.h - data["h_zero"], color=COLOR_TAU[0.0], lw=1.2,
            label="h_fused（τ=0 输出）", zorder=4)
    _shade(ax, gaps, t0, annotate=True)
    ax.set_xlim(t[0], t[-1])
    E.set_style(ax, "高度 [m]（向下为正）", "气压高度与内部融合高度（另图，不参与左右栏比较）")
    E._legend(ax)

    ax = axes[1]
    for tau in data["results"]:
        if tau <= 0.0:
            continue
        g = data["results"][tau]
        ax.plot(t, g.h_out - g.h, color=COLOR_TAU[tau], ls=LINESTYLE[tau],
                lw=LINEWIDTH[tau], label=f"h_out - h_fused，{_label(tau)}", zorder=3)
    _shade(ax, gaps, t0)
    ax.set_xlim(t[0], t[-1])
    ax.axhline(0.0, color=COLOR_INK_2, lw=0.6)
    E.set_style(ax, "差值 [m]", "输出高度与内部高度之差（负值表示输出滞后）")
    E._legend(ax)

    # Largest static fusion correction in the quiet window: show how the
    # output consumes that single step over the following IMU frames.
    ax = axes[2]
    event_mask = (ref.event_t_s >= quiet_start) & (ref.event_t_s <= quiet_end) \
        & np.isfinite(ref.event_hc)
    if np.any(event_mask):
        hc_events = ref.event_hc[event_mask]
        k = int(np.argmax(np.abs(hc_events)))
        te = float(ref.event_t_s[event_mask][k])
        hc = float(hc_events[k])
        xlim = (te - t0 - 0.5, te - t0 + 1.5)

        for tau in data["results"]:
            g = data["results"][tau]
            ax.plot(t, g.h_out - data["h_zero"], color=COLOR_TAU[tau],
                    ls=LINESTYLE[tau], lw=LINEWIDTH[tau], label=_label(tau), zorder=3)

        ax.plot(t, ref.hb, color=COLOR_HB, lw=0.9, alpha=0.75, label="气压 HB", zorder=2)
        ax.axvline(te - t0, color=COLOR_INK_2, lw=0.7, ls=":", zorder=1)
        ax.set_xlim(*xlim)
        E._autoscale_y_visible(ax, xlim)
        E.set_style(ax, "高度 [m]（向下为正）",
                    f"放大：静置段最大单次气压校正 {hc:+.3f} m 后的逐拍响应")
        E._legend(ax)
    else:
        E.set_style(ax, "高度 [m]", "静置段无有效气压校正事件")

    ax = axes[3]
    ax.plot(t, ref.b_online, color="#7b4ea3", lw=1.1, label="b_online [m/s²]", zorder=4)
    ax.plot(t, ref.az_pred, color="#b07d2a", lw=0.9, alpha=0.8, label="AZ_pred [m/s²]", zorder=3)
    _shade(ax, gaps, t0)
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("相对模块首个样本的时间 [s]", color=COLOR_INK_2, fontsize=9)
    E.set_style(ax, "加速度 / 零偏", "内部诊断：在线零偏与进入预测的加速度（三组一致）")
    E._legend(ax)

    fig.text(0.01, 0.004,
             "τ 只影响 h_out；h_fused、vz、b_online、AZ_pred 在所有 τ 下完全相同。"
             "静置面板中的阶梯是气压校正，输出在随后 IMU 帧中逐拍减小差值。",
             color=COLOR_INK_2, fontsize=8, ha="left")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out_path, facecolor=COLOR_SURFACE, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Synthetic acceptance checks
# ---------------------------------------------------------------------------
def _synthetic_run(step, tau, seconds=16.0, step_time=8.0):
    """200 Hz IMU, 20 Hz baro.  step=True: fixed-height 3.5 cm baro step.

    step=False feeds only IMU displacement after the initialization phase:
    no barometer fusion is applied once the motion starts, so h_out must stay
    on top of h_fused.
    """
    dt = 0.005
    baro_every = 10
    h0_alt = 100.0
    replay = ScheduledReplay(alpha=0.20, beta=0.01, ki_online=0.002,
                             b_online_limit=0.02, height_output_tau_s=tau)
    t, h, h_out, vz, hb = [], [], [], [], []
    altitude = h0_alt
    accel = 0.0
    step_applied = False

    for i in range(int(seconds / dt)):
        now = i * dt
        now_us = int(round(now * 1e6))

        if step and not step_applied and now >= step_time:
            altitude = h0_alt - 0.035
            step_applied = True

        if not step:
            if step_time <= now < step_time + 0.5:
                accel = 1.0
            elif step_time + 0.5 <= now < step_time + 1.0:
                accel = -1.0
            else:
                accel = 0.0

        replay.update_imu(now_us, accel, True, True, dt)

        if (i % baro_every) == (baro_every - 1):
            replay.update_baro_zero(now_us, altitude, True)

            # IMU-only check: stop fusing once motion starts.
            if step or now < step_time:
                replay.fuse(now_us, altitude)

        t.append(now)
        h.append(replay.h)
        h_out.append(replay.h_out)
        vz.append(replay.vz)
        hb.append(replay.hb)

    return {
        "t": np.asarray(t), "h": np.asarray(h), "h_out": np.asarray(h_out),
        "vz": np.asarray(vz), "hb": np.asarray(hb), "step_time": step_time,
    }


def plot_synthetic(out_path, taus):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    fig.patch.set_facecolor(COLOR_SURFACE)
    metrics = {}

    step = _synthetic_run(True, 0.0)
    t0 = step["step_time"]
    for tau in taus:
        run = _synthetic_run(True, tau)
        axes[0].plot(run["t"] - t0, run["h_out"], color=COLOR_TAU[tau],
                     ls=LINESTYLE[tau], lw=LINEWIDTH[tau], label=_label(tau))
        pre = run["t"] < t0
        base = np.mean(run["h_out"][pre & (run["t"] > t0 - 1.0)])
        window = (run["t"] >= t0) & (run["t"] <= t0 + 0.5)
        jump = np.max(np.abs(np.diff(run["h_out"]))[window[1:]])
        jump_fused = np.max(np.abs(np.diff(run["h"]))[window[1:]])
        final = np.mean(run["h_out"][run["t"] > t0 + 1.5])
        target = base + 0.9 * (final - base)
        reach_mask = (run["t"] > t0) & (run["h_out"] >= target)
        reach = run["t"][np.flatnonzero(reach_mask)[0]] - t0 if np.any(reach_mask) else NAN
        metrics[f"step_tau_{tau:g}"] = {
            "peak_one_frame_jump_m": float(jump),
            "fused_peak_one_frame_jump_m": float(jump_fused),
            "time_to_90pct_final_s": float(reach),
            "final_h_m": float(final),
        }

    axes[0].plot(step["t"] - t0, step["h"], color=COLOR_INK_2, lw=1.0, ls=":",
                 label="h_fused（τ=0）")
    axes[0].axvline(0.0, color=COLOR_INK_2, lw=0.6, ls=":")
    axes[0].set_xlim(-0.3, 1.2)
    E.set_style(axes[0], "高度 [m]（向下为正）", "固定高度：单次 3.5 cm 气压校正")

    imu = _synthetic_run(False, 0.0)
    t1 = imu["step_time"]
    for tau in taus:
        run = _synthetic_run(False, tau)
        axes[1].plot(run["t"] - t1, run["h_out"], color=COLOR_TAU[tau],
                     ls=LINESTYLE[tau], lw=LINEWIDTH[tau], label=_label(tau))
        metrics[f"imu_tau_{tau:g}"] = {
            "max_abs_h_out_minus_fused_m": float(np.max(np.abs(run["h_out"] - run["h"]))),
        }

    axes[1].plot(imu["t"] - t1, imu["h"], color=COLOR_INK_2, lw=1.0, ls=":",
                 label="h_fused（三组重合）")
    axes[1].axvline(0.0, color=COLOR_INK_2, lw=0.6, ls=":")
    axes[1].set_xlim(-0.5, 2.5)
    E.set_style(axes[1], "高度 [m]（向下为正）", "仅 IMU 位移、无气压校正：加速后停住")

    for ax in axes:
        E._legend(ax)
    fig.text(0.01, 0.01,
             "左：h_fused 每笔按 α·r 更新，h_out 只在 IMU 帧补差；τ=0 与 h_fused 完全重合。"
             "右：无气压校正时 h_out 与 h_fused 同步移动。",
             color=COLOR_INK_2, fontsize=8, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_path, facecolor=COLOR_SURFACE, bbox_inches="tight")
    plt.close(fig)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", help="ULog files")
    parser.add_argument("--out", type=Path, default=Path("build/custom_estimator_height_out"))
    parser.add_argument("--taus", default="0,0.05,0.10",
                        help="comma-separated output time constants, seconds")
    args = parser.parse_args()

    taus = [float(item) for item in args.taus.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)

    all_metrics = {"taus": taus, "logs": []}
    summary_lines = []

    for log_index, log_path in enumerate(args.logs):
        data = analyze_log(log_path, taus)
        stem = Path(log_path).stem
        outdir = args.out / stem
        outdir.mkdir(parents=True, exist_ok=True)

        plot_height_vz(data, outdir / "height_vz_tau_compare.png")
        plot_diagnostics(data, outdir / "diagnostics_tau.png")

        metrics = data["metrics"]
        with open(outdir / "metrics.json", "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, ensure_ascii=False, indent=2)

        alpha = metrics["parameters"]["alpha"]
        beta = metrics["parameters"]["beta"]
        ki = metrics["parameters"]["az_ki"]
        lines = [
            f"LOG {log_path}",
            f"  original alpha,beta,ki: {alpha:.4g} {beta:.4g} {ki:.4g}",
            f"  ready {data['ready_t']:.3f} s, height zero {data['h_zero']:.4f} m, "
            f"gaps {len(data['gaps'])}",
            f"  phases: baseline {metrics['phases']['baseline_m']:+.3f} m, "
            f"motion start {metrics['phases']['motion_start_s']:.3f} s, "
            f"plateau {metrics['phases']['plateau_m']:+.3f} m @ "
            f"{metrics['phases']['plateau_start_s']:.3f} s, "
            f"down start {metrics['phases']['down_start_s']:.3f} s",
            f"  firmware fidelity: h RMS {metrics['firmware_fidelity']['h_rms_m']:.4f} m "
            f"(max {metrics['firmware_fidelity']['h_max_m']:.4f}), "
            f"vz RMS {metrics['firmware_fidelity']['vz_rms_m_s']:.4f} m/s "
            f"(max {metrics['firmware_fidelity']['vz_max_m_s']:.4f})",
            "  internal identity vs tau=0:",
        ]
        for key, value in metrics["internal_identity"].items():
            lines.append(
                f"    tau={key}: max|dh| {value['max_abs_h_minus_tau0_m']:.3e} m, "
                f"max|dvz| {value['max_abs_vz_minus_tau0_m_s']:.3e} m/s, "
                f"max|db| {value['max_abs_b_online_minus_tau0_m_s2']:.3e} m/s^2"
            )

        lines.append("  tau     static step p95/max [m]   fused step max [m]   "
                     "lift delay vs motion/tau0/EKF2 [s]   max lag [m]   settle [s]   "
                     "tail mean/std [m]   tail-EKF2 [m]")
        for tau in taus:
            g = metrics["groups"][str(tau)]
            lines.append(
                f"  {tau:4.2f}   {g['static_one_frame_step_p95_m']:.4f} / "
                f"{g['static_one_frame_step_max_m']:.4f}          "
                f"{g['static_one_frame_step_fused_max_m']:.4f}         "
                f"{g['lift_delay_vs_motion_start_s']:+.3f} / "
                f"{g['lift_delay_vs_tau0_s']:+.3f} / "
                f"{g['lift_delay_vs_ekf2_s']:+.3f}         "
                f"{g['max_abs_out_lag_during_lift_m']:.3f}          "
                f"{g['settle_time_s']:.3f}          "
                f"{g['tail_mean_m']:+.3f} / {g['tail_std_m']:.3f}          "
                f"{g['tail_mean_minus_ekf2_m']:+.3f}"
            )

        (outdir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        summary_lines.extend(lines + [""])
        all_metrics["logs"].append(metrics)
        print("\n".join(lines))
        print()

    # One synthetic acceptance figure for the first log run.
    synthetic_metrics = plot_synthetic(args.out / "synthetic_output_check.png", taus)
    all_metrics["synthetic"] = synthetic_metrics
    with open(args.out / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(all_metrics, fh, ensure_ascii=False, indent=2)
    (args.out / "summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")
    print("Synthetic acceptance metrics:")
    print(json.dumps(synthetic_metrics, indent=2))


if __name__ == "__main__":
    main()
