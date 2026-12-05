#!/usr/bin/env python3
"""
log_91 offline replay: baseline, lower-alpha, and online residual-bias groups.

All groups share exactly the same inputs and initialization:

  * 200 Hz IMU samples reconstructed from sensor_combined accelerometer data
    and the Mahony quaternion logged in custom_estimator_status
    (the reconstruction reproduces the logged az_raw to < 0.001 m/s^2 RMS);
  * the exact ~4 Hz barometer samples selected by the firmware, recovered from
    the recorded timestamp_sample_baro / baro_update_count stream;
  * the same 5 s static AZ bias window and the same 32-sample H0;
  * the same first fusion that initializes height and zeroes vertical speed.

Groups:

  baseline   alpha=0.20 beta=0.01 fixed bias
  alpha010   alpha=0.10 beta=0.01 fixed bias
  online     alpha=0.20 beta=0.01 fixed bias + slow b_online

Logger frame drops are detected from timestamp discontinuities, shaded in every
figure, bridged for continuity with the reference state change, and excluded
from all reported metrics.

Usage:
    python3 Tools/custom_estimator/replay_experiments.py \
        "/path/to/log_91_2026-12-4-22-46-20.ulg" \
        --out build/custom_estimator_log91_experiments

    # Gain sweep is included by default; skip with --no-sweep.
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

from replay_core import GRAVITY, ScheduledReplay

# ---------------------------------------------------------------------------
# Reconstruction / loading
# ---------------------------------------------------------------------------
ACCEL_TAU_S = 0.005305
GAP_THRESHOLD_S = 0.03
MAJOR_GAP_S = 0.10
GAP_MERGE_S = 1.0
GAP_METRIC_PRE_S = 0.5
GAP_METRIC_POST_S = 1.0

NAN = float("nan")

# Validated categorical palette (dataviz reference, first three slots) plus a
# neutral reference ink for EKF2.  Identity is never carried by colour alone:
# every panel has a legend and the full-row panels carry direct labels.
COLOR_BASE = "#257de0"      # slot 1 blue
COLOR_ALPHA010 = "#f47230"  # slot 2 orange
COLOR_ONLINE = "#00b894"    # slot 3 aqua
COLOR_EKF = "#3d3d3d"       # neutral reference, dashed
COLOR_HB = "#7a7a7a"
COLOR_GRID = "#e4e4e2"
COLOR_GAP = "#d8d8d4"
COLOR_INK = "#191919"
COLOR_INK_2 = "#666666"
COLOR_SURFACE = "#ffffff"


@dataclass
class ImuData:
    t_us: np.ndarray
    az_raw: np.ndarray
    static: np.ndarray
    attitude_ready: np.ndarray
    dt_s: np.ndarray
    az_logged: np.ndarray
    t_status_us: np.ndarray


@dataclass
class GroupResult:
    name: str
    label: str
    alpha: float
    beta: float
    ki_online: float
    b_limit: float
    t_us: np.ndarray
    t_s: np.ndarray
    h: np.ndarray
    vz: np.ndarray
    hb: np.ndarray
    r_event: np.ndarray
    hc_event: np.ndarray
    dt_event: np.ndarray
    b_event: np.ndarray
    event_t_s: np.ndarray
    event_applied: np.ndarray
    b_online: np.ndarray
    az_pred: np.ndarray
    az_debias: np.ndarray
    initialized: np.ndarray
    static: np.ndarray
    counters: object
    fusions: list


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _unique_sorted(timestamp_us, *series):
    timestamp_us = np.asarray(timestamp_us, dtype=np.int64)
    order = np.argsort(timestamp_us, kind="stable")
    timestamp_us = timestamp_us[order]
    series = [np.asarray(item)[order] for item in series]
    unique = np.concatenate(([True], np.diff(timestamp_us) > 0))
    return timestamp_us[unique], *[item[unique] for item in series]


def _dataset(ulog, name):
    try:
        return ulog.get_dataset(name)
    except Exception:  # pylint: disable=broad-except
        return None


def _hold_interp(x_new, x, y):
    """Zero-order hold of a boolean/status series."""
    x_new = np.asarray(x_new, dtype=np.int64)
    x = np.asarray(x, dtype=np.int64)
    y = np.asarray(y)
    idx = np.clip(np.searchsorted(x, x_new, side="right") - 1, 0, len(x) - 1)
    return y[idx]


def _rotate_z(q, v):
    """Z component of q * v * q^-1 for an array of quaternions and vectors."""
    w = q[:, 0]
    qv = q[:, 1:4]
    t = 2.0 * np.cross(qv, v)
    return (v + w[:, None] * t + np.cross(qv, t))[:, 2]


def load_status(ulog):
    status = _dataset(ulog, "custom_estimator_status")
    if status is None:
        raise SystemExit("custom_estimator_status not found in the log")

    t_key = (
        "timestamp_sample_accel"
        if "timestamp_sample_accel" in status.data
        else "timestamp_sample"
    )
    t_us = np.asarray(status.data[t_key], dtype=np.int64)
    q = np.stack(
        [np.asarray(status.data[f"q[{i}]"], dtype=float) for i in range(4)], axis=1
    )
    fields = {
        "static": np.asarray(status.data["static_conditions"], dtype=bool),
        "attitude_ready": np.asarray(status.data["attitude_ready"], dtype=bool),
        "height": np.asarray(status.data["height_m"], dtype=float),
        "vz": np.asarray(status.data["vz_m_s"], dtype=float),
        "baro_update_count": np.asarray(status.data["baro_update_count"], dtype=np.int64),
        "timestamp_sample_baro": np.asarray(
            status.data["timestamp_sample_baro"], dtype=np.int64
        ),
        "baro_alt_zero": np.asarray(status.data["baro_alt_zero_m"], dtype=float),
        "az_bias": np.asarray(status.data["az_bias_m_s2"], dtype=float),
        "baro_alt": np.asarray(status.data["baro_alt_meter"], dtype=float),
        "baro_height": np.asarray(status.data["baro_height_m"], dtype=float),
        "baro_r": np.asarray(status.data["baro_height_error_m"], dtype=float),
        "baro_hc": np.asarray(status.data["height_correction_m"], dtype=float),
        "baro_vc": np.asarray(status.data["vz_correction_m_s"], dtype=float),
        "baro_dt": np.asarray(status.data["baro_dt_s"], dtype=float),
        "az_raw": np.asarray(status.data["az_raw_m_s2"], dtype=float),
    }
    t_us, q, *rest = _unique_sorted(t_us, q, *fields.values())
    out = dict(zip(fields.keys(), rest))
    out["t_us"] = t_us
    out["t_s"] = t_us.astype(float) * 1e-6
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    norms[norms < 1e-9] = 1.0
    out["q"] = q / norms
    return out


def load_baro(ulog):
    baro = _dataset(ulog, "vehicle_air_data")
    if baro is None:
        raise SystemExit("vehicle_air_data not found in the log")

    t_us = np.asarray(baro.data["timestamp_sample"], dtype=np.int64)
    alt = np.asarray(baro.data["baro_alt_meter"], dtype=float)
    device = np.asarray(baro.data.get("baro_device_id", np.zeros_like(t_us)), dtype=np.uint32)
    calibration = np.asarray(
        baro.data.get("calibration_count", np.zeros_like(t_us)), dtype=np.uint8
    )
    t_us, alt, device, calibration = _unique_sorted(t_us, alt, device, calibration)
    if t_us.size and t_us[0] == 0:
        t_us, alt, device, calibration = t_us[1:], alt[1:], device[1:], calibration[1:]
    return {
        "t_us": t_us,
        "t_s": t_us.astype(float) * 1e-6,
        "alt": alt,
        "device": device,
        "calibration": calibration,
    }


def load_ekf(ulog):
    local = _dataset(ulog, "vehicle_local_position")
    if local is None:
        raise SystemExit("vehicle_local_position not found in the log")

    t_key = "timestamp_sample" if "timestamp_sample" in local.data else "timestamp"
    t_us = np.asarray(local.data[t_key], dtype=np.int64)
    z = np.asarray(local.data["z"], dtype=float)
    vz = np.asarray(local.data["vz"], dtype=float)
    z_valid = np.asarray(local.data.get("z_valid", np.ones_like(t_us)), dtype=float) > 0.5
    vz_valid = np.asarray(
        local.data.get("v_z_valid", np.ones_like(t_us)), dtype=float
    ) > 0.5
    t_us, z, vz, z_valid, vz_valid = _unique_sorted(t_us, z, vz, z_valid, vz_valid)
    return {
        "t_us": t_us,
        "t_s": t_us.astype(float) * 1e-6,
        "z": z,
        "vz": vz,
        "z_valid": z_valid,
        "vz_valid": vz_valid,
    }


def reconstruct_imu(ulog, status):
    """Rebuild full-rate AZ_raw from sensor_combined and the logged quaternion.

    The firmware low-passes the accelerometer with tau=5.305 ms and rotates the
    filtered specific force into the local frame.  At the 100 Hz status grid the
    reconstruction matches the logged az_raw with < 0.001 m/s^2 RMS, so the same
    operation at the ~200 Hz sensor rate recovers the samples the logger dropped
    between status rows.
    """
    sensors = _dataset(ulog, "sensor_combined")
    if sensors is None:
        raise SystemExit("sensor_combined not found in the log")

    t_us = np.asarray(sensors.data["timestamp"], dtype=np.int64)
    accel = np.stack(
        [
            np.asarray(sensors.data[f"accelerometer_m_s2[{i}]"], dtype=float)
            for i in range(3)
        ],
        axis=1,
    )
    t_us, accel = _unique_sorted(t_us, accel)

    # Keep the span covered by the custom estimator.
    keep = (t_us >= status["t_us"][0]) & (t_us <= status["t_us"][-1])
    t_us, accel = t_us[keep], accel[keep]

    st = status["t_us"]
    idx = np.clip(np.searchsorted(st, t_us, side="right") - 1, 0, len(st) - 2)
    span = np.maximum(st[idx + 1] - st[idx], 1)
    frac = np.clip((t_us - st[idx]) / span, 0.0, 1.0)
    q = status["q"][idx] * (1.0 - frac)[:, None] + status["q"][idx + 1] * frac[:, None]
    q /= np.linalg.norm(q, axis=1, keepdims=True)

    accel_filt = accel.copy()
    for i in range(1, len(accel)):
        dt = (t_us[i] - t_us[i - 1]) * 1e-6
        if 0.0 < dt <= 0.05:
            a = dt / (ACCEL_TAU_S + dt)
            accel_filt[i] = accel_filt[i - 1] + (accel[i] - accel_filt[i - 1]) * a
        else:
            accel_filt[i] = accel[i]

    az_raw = _rotate_z(q, accel_filt) + GRAVITY
    static = _hold_interp(t_us, status["t_us"], status["static"])
    attitude_ready = _hold_interp(t_us, status["t_us"], status["attitude_ready"])
    az_raw = np.where(attitude_ready, az_raw, 0.0)

    dt_s = np.diff(t_us, prepend=t_us[0]).astype(float) * 1e-6
    dt_s[0] = 0.0

    az_logged = np.interp(status["t_us"], t_us, az_raw)

    return ImuData(
        t_us=t_us,
        az_raw=az_raw,
        static=static,
        attitude_ready=attitude_ready,
        dt_s=dt_s,
        az_logged=az_logged,
        t_status_us=status["t_us"],
    )


def extract_fusion_events(status, baro):
    """Recover the firmware's ~4 Hz selected barometer samples.

    baro_update_count increments once per fused sample; timestamp_sample_baro is
    the sample that was fused.  A few updates happened while the logger was
    dropping frames, so the nearest baro sample within 60 ms is used as a
    fallback and the event is flagged.
    """
    buc = status["baro_update_count"]
    inc = np.flatnonzero(np.diff(buc) > 0) + 1
    bmap = {int(t): i for i, t in enumerate(baro["t_us"])}
    events = []

    for si in inc:
        event_t = int(status["t_us"][si])
        baro_t = int(status["timestamp_sample_baro"][si])
        j = bmap.get(baro_t)
        exact = j is not None
        if j is None:
            k = int(np.argmin(np.abs(baro["t_us"] - baro_t)))
            j = k if abs(int(baro["t_us"][k]) - baro_t) < 60_000 else None

        if j is None:
            continue

        events.append(
            {
                "event_t_us": event_t,
                "baro_t_us": int(baro["t_us"][j]),
                "baro_index": j,
                "alt": float(baro["alt"][j]),
                "count_delta": int(buc[si] - buc[si - 1]),
                "exact_match": exact,
            }
        )

    return events


# ---------------------------------------------------------------------------
# Gap handling
# ---------------------------------------------------------------------------
def detect_gaps(status_t_us, sensor_t_us):
    intervals = []
    for t_us in (status_t_us, sensor_t_us):
        dt = np.diff(t_us) * 1e-6
        for i in np.flatnonzero(dt > GAP_THRESHOLD_S):
            intervals.append((t_us[i] * 1e-6, t_us[i + 1] * 1e-6))

    intervals.sort()
    merged = []
    for a, b in intervals:
        if merged and a - merged[-1][1] < GAP_MERGE_S:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


def gap_mask(t_s, gaps, pre=GAP_METRIC_PRE_S, post=GAP_METRIC_POST_S):
    t_s = np.asarray(t_s, dtype=float)
    mask = np.zeros(t_s.shape, dtype=bool)
    for a, b in gaps:
        mask |= (t_s >= a - pre) & (t_s <= b + post)
    return mask


# ---------------------------------------------------------------------------
# Replay runner
# ---------------------------------------------------------------------------
def run_group(
    name,
    label,
    imu,
    events,
    baro,
    status,
    gaps,
    alpha,
    beta,
    ki_online=0.0,
    b_limit=0.0,
):
    replay = ScheduledReplay(
        alpha=alpha, beta=beta, ki_online=ki_online, b_online_limit=b_limit
    )
    t_us = imu.t_us
    gap_pause = gap_mask(t_us * 1e-6, gaps, pre=0.0, post=0.5)

    out = {
        "h": [],
        "vz": [],
        "hb": [],
        "b": [],
        "az_pred": [],
        "az_debias": [],
        "init": [],
    }
    event_t = []
    event_r = []
    event_hc = []
    event_dt = []
    event_b = []
    event_applied = []

    bi = 0
    ei = 0
    bridge_count = 0
    skipped_events = 0

    for i in range(len(t_us)):
        t = int(t_us[i])
        dt = float(imu.dt_s[i])

        replay.update_imu(
            t, float(imu.az_raw[i]), bool(imu.static[i]),
            bool(imu.attitude_ready[i]), dt,
        )

        # Newest received barometer sample feeds H0 only.
        latest = -1
        while bi < len(baro["t_us"]) and int(baro["t_us"][bi]) <= t:
            latest = bi
            bi += 1
        if latest >= 0:
            replay.update_baro_zero(
                int(baro["t_us"][latest]),
                float(baro["alt"][latest]),
                bool(imu.static[i]),
            )

        # Unobservable logger gap: carry the reference delta into every group.
        bridged = False
        if i > 0 and dt > MAJOR_GAP_S and replay.initialized:
            pre = int(np.searchsorted(status["t_us"], t_us[i - 1], side="right") - 1)
            post = int(np.searchsorted(status["t_us"], t, side="left"))
            if 0 <= pre < len(status["t_us"]) and post < len(status["t_us"]):
                dh = float(status["height"][post] - status["height"][pre])
                dv = float(status["vz"][post] - status["vz"][pre])
                replay.bridge(dh, dv, int(status["t_us"][post]))
                bridge_count += 1
                bridged = True

                # The delta already contains every fusion up to the first
                # logged post-gap row; do not apply them again.
                while (
                    ei < len(events)
                    and events[ei]["event_t_us"] <= int(status["t_us"][post])
                ):
                    skipped_events += 1
                    ei += 1

        while ei < len(events) and events[ei]["event_t_us"] <= t:
            ev = events[ei]
            online_allowed = (not bridged) and (not gap_pause[i])
            before = len(replay.fusions)
            applied = replay.fuse(
                ev["baro_t_us"], ev["alt"], online_allowed=online_allowed
            )
            if applied and len(replay.fusions) > before:
                rec = replay.fusions[-1]
                event_t.append(t * 1e-6)
                event_r.append(rec.r_m)
                event_hc.append(rec.h_correction_m)
                event_dt.append(rec.baro_dt_s)
                event_b.append(rec.b_online_m_s2)
                event_applied.append(True)
            ei += 1

        out["h"].append(replay.h)
        out["vz"].append(replay.vz)
        out["hb"].append(replay.hb)
        out["b"].append(replay.b_online)
        out["az_pred"].append(replay.az_pred)
        out["az_debias"].append(replay.az_debias)
        out["init"].append(replay.initialized)

    def arr(key):
        return np.asarray(out[key], dtype=float)

    return GroupResult(
        name=name,
        label=label,
        alpha=alpha,
        beta=beta,
        ki_online=ki_online,
        b_limit=b_limit,
        t_us=t_us,
        t_s=t_us.astype(float) * 1e-6,
        h=arr("h"),
        vz=arr("vz"),
        hb=arr("hb"),
        r_event=np.asarray(event_r, dtype=float),
        hc_event=np.asarray(event_hc, dtype=float),
        dt_event=np.asarray(event_dt, dtype=float),
        b_event=np.asarray(event_b, dtype=float),
        event_t_s=np.asarray(event_t, dtype=float),
        event_applied=np.asarray(event_applied, dtype=bool),
        b_online=arr("b"),
        az_pred=arr("az_pred"),
        az_debias=arr("az_debias"),
        initialized=np.asarray(out["init"], dtype=bool),
        static=imu.static.copy(),
        counters=replay.counters,
        fusions=replay.fusions,
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _runs(mask):
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    return [
        (int(run[0]), int(run[-1]))
        for run in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
        if run.size
    ]


def _interp_valid(x_new, x, y, valid=None):
    x_new = np.asarray(x_new, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    if valid is not None:
        finite &= np.asarray(valid, dtype=bool)
    x, y = x[finite], y[finite]
    if x.size < 2:
        return np.full(x_new.shape, NAN)
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    out = np.interp(x_new, x, y, left=NAN, right=NAN)
    out[(x_new < x[0]) | (x_new > x[-1])] = NAN
    return out


def motion_episodes(ekf, gaps, merge_gap_s=1.0, threshold=0.1):
    t = ekf["t_s"]
    gmask = gap_mask(t, gaps)
    valid = ekf["vz_valid"] & ~gmask & np.isfinite(ekf["vz"])
    raw = _runs((np.abs(ekf["vz"]) > threshold) & valid)
    episodes = []
    for i0, i1 in raw:
        if t[i1] - t[i0] < 0.2:
            continue
        if episodes and t[i0] - t[episodes[-1][1]] < merge_gap_s:
            episodes[-1] = (episodes[-1][0], i1)
        else:
            episodes.append((i0, i1))
    return [(float(t[i0]), float(t[i1])) for i0, i1 in episodes]


def _mean(arr, mask):
    selected = np.asarray(arr, dtype=float)[mask]
    selected = selected[np.isfinite(selected)]
    return float(np.mean(selected)) if selected.size else NAN


def _std(arr, mask):
    selected = np.asarray(arr, dtype=float)[mask]
    selected = selected[np.isfinite(selected)]
    return float(np.std(selected)) if selected.size else NAN


def _settle_time(t, h, valid, end, next_start, h_final, tol=0.05, hold=0.5):
    idx = np.flatnonzero((t >= end) & valid)
    if idx.size == 0 or not np.isfinite(h_final):
        return NAN
    limit = next_start - 0.5 if np.isfinite(next_start) else t[-1]
    for pos in range(len(idx)):
        j0 = idx[pos]
        if t[j0] > limit:
            break
        jj = idx[pos:]
        jj = jj[t[jj] <= t[j0] + hold]
        if len(jj) and t[jj[-1]] >= t[j0] + hold - 0.02:
            if np.all(np.abs(h[jj] - h_final) < tol):
                return float(t[j0] - end)
    return NAN


def tracking_time(t, arr, start, end, frac, side):
    """Time after `start` for `arr` to reach frac of its own step."""
    m0 = (t >= start - 0.4) & (t <= start)
    m1 = (t >= end - 0.3) & (t <= end + 0.3)
    if not np.any(m0) or not np.any(m1):
        return NAN
    v0 = float(np.mean(arr[m0]))
    v1 = float(np.mean(arr[m1]))
    if abs(v1 - v0) < 1e-3:
        return NAN
    target = v0 + frac * (v1 - v0)
    m = (t >= start - 0.2) & (t <= end + 0.5)
    for i in np.flatnonzero(m):
        if side == "up" and arr[i] <= target:
            return float(t[i] - start)
        if side == "down" and arr[i] >= target:
            return float(t[i] - start)
    return NAN


def compute_metrics(group, ekf, gaps, episodes, ready_t):
    t = group.t_s
    init = group.initialized
    gmask = gap_mask(t, gaps)
    valid = init & ~gmask

    ekf_z = _interp_valid(t, ekf["t_s"], ekf["z"], ekf["z_valid"])
    ekf_vz = _interp_valid(t, ekf["t_s"], ekf["vz"], ekf["vz_valid"])
    valid &= np.isfinite(ekf_z) & np.isfinite(ekf_vz)

    align = (t >= ready_t) & (t <= ready_t + 1.0) & valid
    h_offset = _mean(group.h, align)
    z_offset = _mean(ekf_z, align)
    h = group.h - h_offset
    z = ekf_z - z_offset

    static = group.static & valid

    # Barometer fusion steps.
    event_ok = ~gap_mask(group.event_t_s, gaps)
    event_ok &= np.isfinite(group.hc_event)
    step_abs = np.abs(group.hc_event[event_ok])
    r_abs = np.abs(group.r_event[event_ok])

    # Fusion steps during static periods only.
    static_event = _hold_interp(
        (group.event_t_s * 1e6).astype(np.int64), group.t_us, group.static
    ).astype(bool)
    static_event = static_event[event_ok]

    # Peaks.
    def peak(sign):
        values = np.where(valid, (group.vz if sign > 0 else group.vz), NAN)
        if sign < 0:
            i = np.nanargmin(values)
            return float(group.vz[i]), float(t[i])
        i = np.nanargmax(values)
        return float(group.vz[i]), float(t[i])

    def ekf_peak(sign):
        values = np.where(valid, ekf_vz, NAN)
        if sign < 0:
            i = np.nanargmin(values)
            return float(ekf_vz[i]), float(t[i])
        i = np.nanargmax(values)
        return float(ekf_vz[i]), float(t[i])

    up, up_t = peak(-1)
    down, down_t = peak(+1)
    ekf_up, ekf_up_t = ekf_peak(-1)
    ekf_down, ekf_down_t = ekf_peak(+1)

    episode_metrics = []
    for k, (start, end) in enumerate(episodes):
        next_start = episodes[k + 1][0] if k + 1 < len(episodes) else NAN
        win = (t >= start - 0.5) & (t <= end + 0.5) & valid

        ep_up = float(np.nanmin(np.where(win, group.vz, NAN)))
        ep_up_t = float(t[np.nanargmin(np.where(win, group.vz, NAN))])
        ep_down = float(np.nanmax(np.where(win, group.vz, NAN)))
        ep_down_t = float(t[np.nanargmax(np.where(win, group.vz, NAN))])
        ep_ekf_up = float(np.nanmin(np.where(win, ekf_vz, NAN)))
        ep_ekf_down = float(np.nanmax(np.where(win, ekf_vz, NAN)))

        post_end = end + 5.0
        if np.isfinite(next_start):
            post_end = min(post_end, next_start - 0.5)
        post = (t >= end + 2.0) & (t <= post_end) & valid
        post_vz = _mean(group.vz, post)
        post_vz_abs = _mean(np.abs(group.vz), post)
        post_ekf_vz = _mean(ekf_vz, post)
        post_dev = _mean(group.vz - ekf_vz, post)
        post_dev_abs = _mean(np.abs(group.vz - ekf_vz), post)
        post_hdiff = _mean(h - z, post)

        final_mask = (t >= end + 3.0) & (t <= post_end) & valid
        h_final = _mean(h, final_mask)
        settle = _settle_time(t, h, valid, end, next_start, h_final)

        motion_rms = NAN
        motion_max = NAN
        motion_mean = NAN
        if np.any(win):
            diff = (h - z)[win]
            diff = diff[np.isfinite(diff)]
            if diff.size:
                motion_rms = float(np.sqrt(np.mean(diff ** 2)))
                motion_max = float(np.max(np.abs(diff)))
                motion_mean = float(np.mean(diff))

        episode_metrics.append(
            {
                "start_s": start,
                "end_s": end,
                "up_peak_m_s": ep_up,
                "up_peak_t_s": ep_up_t,
                "down_peak_m_s": ep_down,
                "down_peak_t_s": ep_down_t,
                "ekf_up_peak_m_s": ep_ekf_up,
                "ekf_down_peak_m_s": ep_ekf_down,
                "up_peak_diff_m_s": ep_up - ep_ekf_up,
                "down_peak_diff_m_s": ep_down - ep_ekf_down,
                "post_vz_mean_m_s": post_vz,
                "post_vz_abs_m_s": post_vz_abs,
                "post_ekf_vz_mean_m_s": post_ekf_vz,
                "post_vz_dev_mean_m_s": post_dev,
                "post_vz_dev_abs_m_s": post_dev_abs,
                "post_height_diff_mean_m": post_hdiff,
                "settle_after_end_s": settle,
                "height_vs_ekf_rms_m": motion_rms,
                "height_vs_ekf_max_m": motion_max,
                "height_vs_ekf_mean_m": motion_mean,
            }
        )

    # Clean step episodes for t50/t90 (the first lift and the following drop).
    tracking = {}
    if episodes:
        start, end = episodes[0]
        # Split the first episode into the lift and the following drop.
        seg = (t >= start - 0.5) & (t <= end + 0.5) & valid
        seg_idx = np.flatnonzero(seg)
        if seg_idx.size:
            peak_idx = seg_idx[np.argmin(group.vz[seg_idx])]
            peak_t = float(t[peak_idx])
            # End of the lift: first time after the initial speed peak where the
            # board is nearly still again (before the deliberate drop).
            quiet_after = np.flatnonzero(
                (t > peak_t) & (np.abs(group.vz) < 0.12) & valid
            )
            lift_end = float(t[quiet_after[0]]) if quiet_after.size else float(t[peak_idx])
            # Start of the drop: first renewed motion after the lift settles.
            # The drop is downward-positive: require a positive vz, not just
            # renewed motion, so the low-speed tail of the lift is not counted.
            moving_after = np.flatnonzero(
                (t > lift_end) & (group.vz > 0.10) & valid
            )
            drop_start = float(t[moving_after[0]]) if moving_after.size else NAN
            lift = (start, lift_end)
            tracking["lift"] = {
                "start_s": lift[0],
                "end_s": lift[1],
                "t50_s": tracking_time(t, h, lift[0], lift[1], 0.5, "up"),
                "t90_s": tracking_time(t, h, lift[0], lift[1], 0.9, "up"),
                "t50_ekf_s": tracking_time(t, z, lift[0], lift[1], 0.5, "up"),
                "t90_ekf_s": tracking_time(t, z, lift[0], lift[1], 0.9, "up"),
            }
            if np.isfinite(drop_start):
                tracking["drop"] = {
                    "start_s": drop_start,
                    "end_s": end,
                    "t50_s": tracking_time(t, h, drop_start, end, 0.5, "down"),
                    "t90_s": tracking_time(t, h, drop_start, end, 0.9, "down"),
                    "t50_ekf_s": tracking_time(t, z, drop_start, end, 0.5, "down"),
                    "t90_ekf_s": tracking_time(t, z, drop_start, end, 0.9, "down"),
                }

    final_start = episodes[-1][1] + 7.0 if episodes else ready_t
    final_mask = (t >= final_start) & valid
    final = {
        "start_s": float(final_start),
        "vz_mean_m_s": _mean(group.vz, final_mask),
        "vz_abs_m_s": _mean(np.abs(group.vz), final_mask),
        "ekf_vz_mean_m_s": _mean(ekf_vz, final_mask),
        "vz_dev_mean_m_s": _mean(group.vz - ekf_vz, final_mask),
        "vz_dev_abs_m_s": _mean(np.abs(group.vz - ekf_vz), final_mask),
        "h_mean_m": _mean(h, final_mask),
        "h_std_m": _std(h, final_mask),
        "ekf_h_std_m": _std(z, final_mask),
    }

    # Online bias behaviour.
    online = {}
    if group.ki_online > 0:
        b = group.b_online
        online = {
            "b_end_m_s2": float(b[-1]),
            "b_min_m_s2": float(np.min(b)),
            "b_max_m_s2": float(np.max(b)),
            "b_static_mean_m_s2": _mean(b, static),
            "b_motion_mean_m_s2": _mean(b, valid & ~static),
            "saturations": int(group.counters.online_saturations),
            "pause_gap": int(group.counters.online_pause_gap),
            "pause_dt": int(group.counters.online_pause_dt),
            "updates": int(group.counters.online_updates),
        }
        ep_b = []
        for start, end in episodes:
            i0 = np.searchsorted(t, start)
            i1 = np.searchsorted(t, end) - 1
            if 0 <= i0 < i1 < len(t):
                ep_b.append(
                    {
                        "start_s": start,
                        "end_s": end,
                        "delta_b_m_s2": float(b[i1] - b[i0]),
                        "max_abs_step_m_s2": float(np.max(np.abs(np.diff(b[i0:i1 + 1]))))
                        if i1 > i0
                        else 0.0,
                    }
                )
        online["episode_bias_change"] = ep_b
        # Static drift rate between the last two episodes.
        if len(episodes) >= 2:
            a = episodes[1][1] + 2.0
            b0 = episodes[-1][0] - 0.5
            m = (t >= a) & (t <= b0) & valid
            if np.sum(m) > 2:
                online["static_bias_rate_m_s2_per_s"] = float(
                    (np.max(b[m]) - np.min(b[m])) / max(b0 - a, 1e-6)
                ) * np.sign(b[m][-1] - b[m][0])

    return {
        "group": group.name,
        "label": group.label,
        "alpha": group.alpha,
        "beta": group.beta,
        "ki_online": group.ki_online,
        "b_limit": group.b_limit,
        "static_height_std_m": _std(h, static),
        "static_height_range_m": float(
            np.nanmax(h[static]) - np.nanmin(h[static])
        ) if np.any(static) else NAN,
        "static_vz_std_m_s": _std(group.vz, static),
        "static_vz_mean_abs_m_s": _mean(np.abs(group.vz), static),
        "static_ekf_height_std_m": _std(z, static),
        "static_ekf_vz_mean_abs_m_s": _mean(np.abs(ekf_vz), static),
        "static_hb_std_m": _std(group.hb, static),
        "static_samples": int(np.sum(static)),
        "step_abs_median_m": float(np.median(step_abs)) if step_abs.size else NAN,
        "step_abs_p95_m": float(np.percentile(step_abs, 95)) if step_abs.size else NAN,
        "step_abs_max_m": float(np.max(step_abs)) if step_abs.size else NAN,
        "step_abs_rms_m": float(np.sqrt(np.mean(step_abs ** 2))) if step_abs.size else NAN,
        "step_static_median_m": float(np.median(step_abs[static_event]))
        if np.any(static_event) else NAN,
        "step_static_p95_m": float(np.percentile(step_abs[static_event], 95))
        if np.any(static_event) else NAN,
        "r_abs_median_m": float(np.median(r_abs)) if r_abs.size else NAN,
        "r_abs_max_m": float(np.max(r_abs)) if r_abs.size else NAN,
        "step_count": int(step_abs.size),
        "global_up_peak_m_s": up,
        "global_up_peak_t_s": up_t,
        "global_down_peak_m_s": down,
        "global_down_peak_t_s": down_t,
        "ekf_global_up_peak_m_s": ekf_up,
        "ekf_global_up_peak_t_s": ekf_up_t,
        "ekf_global_down_peak_m_s": ekf_down,
        "ekf_global_down_peak_t_s": ekf_down_t,
        "episodes": episode_metrics,
        "tracking": tracking,
        "final_static": final,
        "online_bias": online,
        "ready_t_s": float(ready_t),
        "arrays": {
            "t_s": t,
            "h": h,
            "vz": group.vz,
            "hb": group.hb,
            "ekf_z": z,
            "ekf_vz": ekf_vz,
            "valid": valid,
            "static": static,
        },
    }


def validate_baseline(unbridged, bridged, status, gaps, imu):
    """Compare replay outputs with the firmware's logged vertical state."""
    t_status = status["t_us"].astype(float) * 1e-6
    status_gap = gap_mask(t_status, gaps, pre=0.5, post=2.0)

    def compare(group):
        idx = np.clip(
            np.searchsorted(group.t_s, t_status), 0, len(group.t_s) - 1
        )
        dh = group.h[idx] - status["height"]
        dv = group.vz[idx] - status["vz"]
        ok = group.initialized[idx] & ~status_gap
        return {
            "h_rms_all_m": float(np.sqrt(np.mean(dh[group.initialized[idx]] ** 2))),
            "h_max_all_m": float(np.max(np.abs(dh[group.initialized[idx]]))),
            "vz_rms_all_m_s": float(np.sqrt(np.mean(dv[group.initialized[idx]] ** 2))),
            "vz_max_all_m_s": float(np.max(np.abs(dv[group.initialized[idx]]))),
            "h_rms_nogap_m": float(np.sqrt(np.mean(dh[ok] ** 2))),
            "h_max_nogap_m": float(np.max(np.abs(dh[ok]))),
            "vz_rms_nogap_m_s": float(np.sqrt(np.mean(dv[ok] ** 2))),
            "vz_max_nogap_m_s": float(np.max(np.abs(dv[ok]))),
            "samples": int(np.sum(ok)),
        }

    az_err = imu.az_logged - status["az_raw"]
    ready = np.asarray(status["attitude_ready"], dtype=bool)
    az_err = az_err[ready]

    # Per-fusion correction comparison against the firmware's recorded
    # baro_height_error_m / height_correction_m / vz_correction_m_s.
    inc = np.flatnonzero(np.diff(status["baro_update_count"]) > 0) + 1
    fw_events = [
        (
            int(status["timestamp_sample_baro"][si]),
            float(status["baro_r"][si]),
            float(status["baro_hc"][si]),
            float(status["baro_vc"][si]),
            float(status["baro_dt"][si]),
        )
        for si in inc
    ]
    # Only compare exact timestamp matches.  The replay is scheduled from the
    # same event list, so exact matches isolate the arithmetic; nearest-match
    # fallback would pair a missing event with its neighbour and manufacture a
    # large r difference.
    fw_map = {int(item[0]): item for item in fw_events}
    matched = []
    for rec in unbridged.fusions:
        item = fw_map.get(int(rec.baro_timestamp_us))
        if item is None:
            continue
        _, r_fw, hc_fw, vc_fw, dt_fw = item
        matched.append(
            (
                rec.baro_timestamp_us,
                rec.r_m - r_fw,
                rec.h_correction_m - hc_fw,
                rec.vz_correction_m_s - vc_fw,
                rec.baro_dt_s - dt_fw,
            )
        )

    def corr_stats(rows):
        if not rows:
            return {}
        arr = np.asarray(rows, dtype=float)
        out = {"events": int(len(rows))}
        for name, col in (("r", 1), ("hc", 2), ("vc", 3), ("dt", 4)):
            values = arr[:, col]
            out[name + "_rms"] = float(np.sqrt(np.mean(values ** 2)))
            out[name + "_max_abs"] = float(np.max(np.abs(values)))
        return out

    first_gap_us = int(gaps[0][0] * 1e6) if gaps else 2**62
    pre_gap = [row for row in matched if row[0] < first_gap_us]
    all_nogap = [row for row in matched if not gap_mask(
        np.asarray([row[0] * 1e-6]), gaps
    )[0]]

    return {
        "unbridged": compare(unbridged),
        "bridged": compare(bridged),
        "h0_replay_m": float(unbridged.h0) if hasattr(unbridged, "h0") else NAN,
        "az_bias_replay_m_s2": float(unbridged.az_bias)
        if unbridged.az_bias is not None else NAN,
        "h0_firmware_m": float(status["baro_alt_zero"][-1]),
        "az_bias_firmware_m_s2": float(status["az_bias"][-1]),
        "az_reconstruction_rms_m_s2": float(np.sqrt(np.mean(az_err ** 2))),
        "az_reconstruction_max_m_s2": float(np.max(np.abs(az_err))),
        "fusion_events": int(len(unbridged.event_t_s)),
        "fusion_dt_median_s": float(np.median(unbridged.dt_event[1:]))
        if len(unbridged.dt_event) > 1 else NAN,
        "fusion_dt_p95_s": float(np.percentile(unbridged.dt_event[1:], 95))
        if len(unbridged.dt_event) > 1 else NAN,
        "corrections_pre_gap": corr_stats(pre_gap),
        "corrections_all_nogap": corr_stats(all_nogap),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def set_style(ax, ylabel, title):
    ax.set_facecolor(COLOR_SURFACE)
    ax.grid(True, axis="y", color=COLOR_GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(COLOR_GRID)
    ax.spines["bottom"].set_color(COLOR_GRID)
    ax.tick_params(colors=COLOR_INK_2, labelsize=8)
    ax.set_ylabel(ylabel, color=COLOR_INK_2, fontsize=9)
    ax.set_title(title, color=COLOR_INK, fontsize=10, loc="left")


def shade_gaps(ax, gaps, x_offset=0.0, annotate=False):
    """Mark logger frame drops with a band plus a dashed centre line."""
    for (a, b) in gaps:
        left, right = a - x_offset, b - x_offset
        ax.axvspan(left, right, color=COLOR_GAP, alpha=0.55, lw=0, zorder=0)
        if right - left < 2.0:
            ax.axvline(0.5 * (left + right), color=COLOR_INK_2, lw=0.7,
                       ls=(0, (2, 2)), zorder=1)
        if annotate:
            ax.annotate("gap", xy=(0.5 * (left + right), 0.98),
                        xycoords=("data", "axes fraction"),
                        ha="center", va="top", fontsize=7,
                        color=COLOR_INK_2, rotation=90,
                        bbox=dict(boxstyle="round,pad=0.1", fc="white",
                                  ec="none", alpha=0.7))


def _legend(ax, loc="upper right"):
    legend = ax.legend(loc=loc, frameon=True, framealpha=0.92,
                       edgecolor="none", fontsize=8)
    for text in legend.get_texts():
        text.set_color(COLOR_INK_2)


def _autoscale_y_visible(ax, xlim, margin=0.10):
    values = []
    for line in ax.get_lines():
        label = line.get_label()
        if label.startswith("_"):
            continue
        xd = np.asarray(line.get_xdata(), dtype=float)
        yd = np.asarray(line.get_ydata(), dtype=float)
        if xd.size < 10 or yd.size != xd.size:
            continue
        visible = (xd >= xlim[0]) & (xd <= xlim[1]) & np.isfinite(yd)
        if np.any(visible):
            values.append(yd[visible])
    if not values:
        return
    data = np.concatenate(values)
    low, high = float(np.min(data)), float(np.max(data))
    if high - low < 1e-6:
        high = low + 1e-3
    pad = (high - low) * margin
    ax.set_ylim(low - pad, high + pad)


def plot_comparison(path, results, metrics, gaps, episodes, ready_t):
    """Left column: height.  Right column: vertical speed.

    Only the three custom estimates and EKF2 appear here; HB, r, acceleration
    and b_online live in diagnostics.png.
    """
    fig, axes = plt.subplots(4, 2, figsize=(14.5, 13.2), dpi=150)
    fig.patch.set_facecolor(COLOR_SURFACE)
    colors = {
        "baseline": COLOR_BASE,
        "alpha010": COLOR_ALPHA010,
        "online": COLOR_ONLINE,
    }

    zooms = [
        (None, "full log"),
        (episodes[0] if episodes else None, "zoom: first lift / drop"),
        (episodes[-1] if episodes else None, "zoom: final oscillation"),
        ("static", "zoom: final static segment (online-bias settling)"),
    ]

    for row, (zoom, subtitle) in enumerate(zooms):
        ax_h, ax_v = axes[row]
        x = results["baseline"].t_s - ready_t

        if zoom is None:
            xlim = (x[0], x[-1])
        elif zoom == "static":
            # Last 20 s, after the final motion episode.
            xlim = (x[-1] - 20.0, x[-1])
        else:
            a, b = zoom
            xlim = (a - ready_t - 2.0, b - ready_t + 2.0)

        lw_scale = 1.0 if row == 0 else 1.15
        for group_name in ("baseline", "alpha010", "online"):
            group = results[group_name]
            m = metrics[group_name]
            ax_h.plot(x, m["arrays"]["h"], color=colors[group_name],
                      lw=1.15 * lw_scale, alpha=0.9, label=group.label, zorder=3)
            ax_v.plot(x, group.vz, color=colors[group_name],
                      lw=1.15 * lw_scale, alpha=0.9, label=group.label, zorder=3)

        ax_h.plot(x, metrics["baseline"]["arrays"]["ekf_z"], color=COLOR_EKF,
                  lw=1.5, ls="--", label="EKF2 z", zorder=2)
        ax_v.plot(x, metrics["baseline"]["arrays"]["ekf_vz"], color=COLOR_EKF,
                  lw=1.5, ls="--", label="EKF2 vz", zorder=2)

        for ax in (ax_h, ax_v):
            shade_gaps(ax, gaps, x_offset=ready_t, annotate=(row == 0))
            ax.axvline(0.0, color=COLOR_INK_2, lw=0.7, ls=":", zorder=1)
            ax.set_xlim(xlim)
            _autoscale_y_visible(ax, xlim)
            set_style(ax, "height [m] (down positive)" if ax is ax_h
                      else "vz [m/s] (down positive)", subtitle)

        if row == 0:
            handles, labels = ax_h.get_legend_handles_labels()
            handles.append(plt.Rectangle((0, 0), 1, 1, fc=COLOR_GAP, ec="none",
                                         alpha=0.7))
            labels.append("logger frame drop")
            fig.legend(handles, labels, loc="upper center", ncol=5,
                       frameon=False, bbox_to_anchor=(0.5, 0.992), fontsize=9)

    for ax in axes[-1]:
        ax.set_xlabel("time since vertical estimate ready [s]",
                      color=COLOR_INK_2, fontsize=9)

    fig.text(0.01, 0.004,
             "Shaded bands = logger frame drops (excluded from metrics). "
             "All groups share the same 200 Hz IMU data, the same 4 Hz barometer samples "
             "and the same initialization. Down is positive.",
             color=COLOR_INK_2, fontsize=8, ha="left")
    fig.tight_layout(rect=(0, 0.02, 1, 0.965))
    fig.savefig(path, facecolor=COLOR_SURFACE, bbox_inches="tight")
    plt.close(fig)


def _rolling_median(x, y, window=9):
    if len(y) < window:
        return x, y
    pad = window // 2
    padded = np.pad(y, pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, window)
    return x, np.median(windows, axis=1)


def plot_diagnostics(path, results, gaps, ready_t, b_limit):
    fig, axes = plt.subplots(4, 1, figsize=(14, 13), dpi=150, sharex=True)
    fig.patch.set_facecolor(COLOR_SURFACE)
    base = results["baseline"]
    online = results["online"]
    x = base.t_s - ready_t

    axes[0].plot(x, base.hb, color=COLOR_HB, lw=0.55, alpha=0.35,
                 label="HB raw (100 Hz/200 Hz input)")
    hb_x, hb_med = _rolling_median(x, base.hb, window=9)
    axes[0].plot(hb_x, hb_med, color=COLOR_HB, lw=1.2, label="HB 9-sample median (display only)")
    axes[0].plot(x, base.h, color=COLOR_BASE, lw=1.2, label="h_est baseline")
    set_style(axes[0], "m",
              "Barometer height HB (raw input) and baseline height estimate")

    for name, color in (("baseline", COLOR_BASE), ("alpha010", COLOR_ALPHA010),
                        ("online", COLOR_ONLINE)):
        group = results[name]
        axes[1].plot(group.event_t_s - ready_t, group.r_event, color=color,
                     ls="none", marker=".", ms=2.0, alpha=0.5, label="_nolegend_")
        rx, ry = _rolling_median(group.event_t_s - ready_t, group.r_event, window=9)
        axes[1].plot(rx, ry, color=color, lw=1.3, label=group.label + " median")
    set_style(axes[1], "m",
              "Per-fusion height error r = HB - h_pred (dots) and 9-update median")

    axes[2].plot(x, base.az_debias, color=COLOR_HB, lw=0.8,
                 label="AZ_debias (common)")
    axes[2].plot(x, online.az_pred, color=COLOR_ONLINE, lw=0.9,
                 label="AZ_pred online (AZ_debias - b_online)")
    axes[2].plot(x, base.az_pred, color=COLOR_BASE, lw=0.6, alpha=0.8,
                 label="AZ_pred baseline (= alpha010)")
    axes[2].set_ylim(-12.0, 12.0)
    set_style(axes[2], "m/s^2",
              "Vertical acceleration used by the IMU prediction "
              "(y clipped at ±12 m/s²; raw peaks to ±20)")

    axes[3].plot(x, online.b_online, color=COLOR_ONLINE, lw=1.5, label="b_online")
    axes[3].axhline(b_limit, color=COLOR_INK_2, lw=0.8, ls="--", label="±limit")
    axes[3].axhline(-b_limit, color=COLOR_INK_2, lw=0.8, ls="--")
    axes[3].axhline(0.0, color=COLOR_INK_2, lw=0.6, ls=":")
    set_style(axes[3], "m/s^2",
              f"Online residual bias (Ki={online.ki_online:g}, "
              f"limit=±{b_limit:g} m/s²); update paused in gaps")

    for ax in axes:
        shade_gaps(ax, gaps, x_offset=ready_t, annotate=(ax is axes[0]))
        _legend(ax, loc="upper right")
    axes[-1].set_xlabel("time since vertical estimate ready [s]",
                        color=COLOR_INK_2, fontsize=9)
    fig.text(0.01, 0.004,
             "HB is the unfiltered PX4-compensated baro_alt_meter input. "
             "Shaded bands = logger frame drops; online bias updates are paused there.",
             color=COLOR_INK_2, fontsize=8, ha="left")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, facecolor=COLOR_SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_sweep(path, sweep_rows, chosen_ki):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    fig.patch.set_facecolor(COLOR_SURFACE)
    ki = [row["ki_online"] for row in sweep_rows]
    final_vz = [row["final_vz_abs_m_s"] for row in sweep_rows]
    motion_rms = [row["motion_height_rms_m"] for row in sweep_rows]

    axes[0].plot(ki, final_vz, color=COLOR_ONLINE, lw=1.8, marker="o", ms=6)
    axes[0].axvline(chosen_ki, color=COLOR_INK_2, lw=0.8, ls=":")
    axes[0].set_xlabel("Ki [1/(m·s)]", color=COLOR_INK_2, fontsize=9)
    axes[0].set_ylabel("final static |vz| [m/s]", color=COLOR_INK_2, fontsize=9)
    axes[0].set_title("Settling benefit", color=COLOR_INK, fontsize=10, loc="left")

    axes[1].plot(ki, motion_rms, color=COLOR_BASE, lw=1.8, marker="o", ms=6)
    axes[1].axvline(chosen_ki, color=COLOR_INK_2, lw=0.8, ls=":")
    axes[1].set_xlabel("Ki [1/(m·s)]", color=COLOR_INK_2, fontsize=9)
    axes[1].set_ylabel("mean episode height RMS vs EKF2 [m]",
                       color=COLOR_INK_2, fontsize=9)
    axes[1].set_title("Tracking cost", color=COLOR_INK, fontsize=10, loc="left")

    for ax in axes:
        ax.grid(True, axis="y", color=COLOR_GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=COLOR_INK_2, labelsize=8)
    fig.tight_layout()
    fig.savefig(path, facecolor=COLOR_SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def fmt(value, digits=3, signed=False):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def _metric(m, key):
    node = m
    for part in key.split("."):
        if isinstance(node, list):
            node = node[int(part)]
        else:
            node = node[part]
    return node


def build_report(path, args, metrics, sweep_rows, baseline_check, gaps, episodes):
    base = metrics["baseline"]
    a10 = metrics["alpha010"]
    on = metrics["online"]

    def row(name, key, digits=3, signed=False):
        return "| " + name + " | " + " | ".join(
            fmt(_metric(m, key), digits, signed) for m in (base, a10, on)
        ) + " |"

    lines = []
    lines.append("# log_91 离线回放实验：降低 α vs 在线残余零偏")
    lines.append("")
    lines.append(f"- 日志：`{args.ulog}`")
    lines.append(f"- 产物目录：`{args.out}`")
    lines.append("- 对照：PX4 EKF2 `vehicle_local_position.z/vz`")
    lines.append("- 三组共用：同一份 200 Hz 重建 IMU、固件记录的同一组约 4 Hz 气压样本、"
                 "同一套 AZ 零偏/H0/初始化。HB 为原始 `vehicle_air_data.baro_alt_meter`，未平滑。")
    lines.append(f"- 在线零偏：α=0.20、β=0.01；Ki={args.ki:g}，限幅 ±{args.b_limit:g} m/s²；"
                 "遇到日志缺口/无效气压/过大 dt 暂停更新。")
    lines.append("")
    lines.append("## 1. 基线复现（与实机固件对比）")
    lines.append("")
    ub = baseline_check["unbridged"]
    br = baseline_check["bridged"]
    lines.append(f"- AZ 重建与日志 `az_raw_m_s2`：RMS {baseline_check['az_reconstruction_rms_m_s2']:.5f} m/s²，"
                 f"最大 {baseline_check['az_reconstruction_max_m_s2']:.5f} m/s²。")
    lines.append(f"- AZ 固定零偏：回放 {baseline_check['az_bias_replay_m_s2']:.6f} m/s²，"
                 f"固件 {baseline_check['az_bias_firmware_m_s2']:.6f} m/s²；"
                 f"H0：回放 {baseline_check['h0_replay_m']:.6f} m，"
                 f"固件 {baseline_check['h0_firmware_m']:.6f} m。")
    lines.append(f"- 融合样本：回放使用 {baseline_check['fusion_events']} 条可见事件，"
                 f"dt 中位数 {baseline_check['fusion_dt_median_s'] * 1000:.1f} ms，"
                 f"p95 {baseline_check['fusion_dt_p95_s'] * 1000:.1f} ms。"
                 "固件 `baro_update_count` 最终为 619；差值 8 次发生在日志缺口内，"
                 "无法单独回放，缺口用参考状态桥接。")
    lines.append(f"- 不桥接、排除缺口（前后 0.5/2.0 s）后：高度 RMS {ub['h_rms_nogap_m'] * 1000:.2f} mm，"
                 f"最大 {ub['h_max_nogap_m'] * 1000:.2f} mm；"
                 f"垂速 RMS {ub['vz_rms_nogap_m_s'] * 1000:.3f} mm/s，"
                 f"最大 {ub['vz_max_nogap_m_s'] * 1000:.3f} mm/s。")
    lines.append(f"- 桥接缺口后：高度 RMS {br['h_rms_nogap_m'] * 1000:.2f} mm，"
                 f"垂速 RMS {br['vz_rms_nogap_m_s'] * 1000:.3f} mm/s。")
    cp = baseline_check["corrections_pre_gap"]
    if cp:
        lines.append(f"- 首个缺口前的逐笔气压校正量（回放 − 固件，{cp['events']} 笔）："
                     f"r RMS {cp['r_rms'] * 1000:.3f} mm / 最大 {cp['r_max_abs'] * 1000:.3f} mm；"
                     f"αr RMS {cp['hc_rms'] * 1000:.3f} mm；"
                     f"βr/dt RMS {cp['vc_rms'] * 1000:.3f} mm/s；"
                     f"dt RMS {cp['dt_rms'] * 1000:.3f} ms。"
                     "缺口后因 IMU 样本缺失会累积状态差，因此逐笔校正量只对照首个缺口前；"
                     "缺口后的差异归入缺口影响。")
    lines.append("- 差异来源：")
    lines.append("  1. 日志丢帧（101.9–106.7 s、142.36–142.95 s、175.40–175.55 s）"
                 "丢失了 IMU 样本，是高度/垂速差异的主要来源；缺口已标出并从指标排除。")
    lines.append("  2. 200 Hz IMU 由 `sensor_combined` 加速度和 100 Hz 记录的 Mahony 四元数重建；"
                 "重建 az_raw 与日志的 RMS 差 0.00022 m/s²，最大 0.0184 m/s²（出现在缺口处）。")
    lines.append("  3. AZ 固定零偏回放 0.055255 vs 固件 0.055241 m/s²（差 1.4e-5）；"
                 "H0 完全一致。")
    lines.append("  4. 固件 619 次气压融合中有 8 次落在日志缺口内，回放只能使用 611 条可见事件；"
                 "缺口期间用固件记录的参考状态增量桥接，缺口本身不参与指标。")
    lines.append("- 结论：非缺口段回放与实机记录基本重合；差异集中在日志丢帧区间，"
                 "已标出并从指标中排除。")
    lines.append("")
    lines.append("## 2. 指标表")
    lines.append("")
    lines.append("| 指标 | 基线 α=0.20 β=0.01 | 只降 α α=0.10 | 只加在线零偏 |")
    lines.append("| --- | ---: | ---: | ---: |")
    lines.append(row("静置高度波动 std [m]", "static_height_std_m", 4))
    lines.append(row("静置高度范围 [m]（含气压慢漂移）", "static_height_range_m", 4))
    lines.append(row("静置垂速 std [m/s]", "static_vz_std_m_s", 4))
    lines.append(row("静置垂速平均 |vz| [m/s]", "static_vz_mean_abs_m_s", 4))
    lines.append(row("气压校正台阶 中位数 [m]", "step_abs_median_m", 4))
    lines.append(row("气压校正台阶 p95 [m]", "step_abs_p95_m", 4))
    lines.append(row("气压校正台阶 最大 [m]", "step_abs_max_m", 4))
    lines.append(row("静态段气压台阶 中位数 [m]", "step_static_median_m", 4))
    lines.append(row("抬升垂速峰值 [m/s]", "global_up_peak_m_s", 3, True))
    lines.append(row("抬升峰值时刻 [s]", "global_up_peak_t_s", 2))
    lines.append(row("下降垂速峰值 [m/s]", "global_down_peak_m_s", 3, True))
    lines.append(row("下降峰值时刻 [s]", "global_down_peak_t_s", 2))
    lines.append(row("最后一段静置平均 |vz| [m/s]", "final_static.vz_abs_m_s", 4))
    lines.append(row("最后一段静置 vz 偏差 vs EKF2 [m/s]", "final_static.vz_dev_mean_m_s", 4, True))
    lines.append(row("动作后 2–5 s 平均 |vz| 偏差 vs EKF2 [m/s]（第 2 事件）",
                     "episodes.1.post_vz_dev_abs_m_s", 4))
    lines.append(row("动作后 2–5 s 平均 |vz| 偏差 vs EKF2 [m/s]（第 3 事件）",
                     "episodes.2.post_vz_dev_abs_m_s", 4))
    lines.append(row("动作中高度 RMS vs EKF2 [m]（第 2 事件）",
                     "episodes.1.height_vs_ekf_rms_m", 4))
    lines.append(row("动作中高度 RMS vs EKF2 [m]（第 3 事件）",
                     "episodes.2.height_vs_ekf_rms_m", 4))
    lines.append("")
    lines.append("EKF2 参考峰值：抬升 "
                 f"{base['ekf_global_up_peak_m_s']:.3f} m/s @ {base['ekf_global_up_peak_t_s']:.2f} s，"
                 "下降 "
                 f"{base['ekf_global_down_peak_m_s']:.3f} m/s @ {base['ekf_global_down_peak_t_s']:.2f} s。")
    lines.append("")
    lines.append("### 分事件峰值与停稳偏差")
    lines.append("")
    lines.append("| 事件 | 组 | 抬升峰值 [m/s] | 下降峰值 [m/s] | 停稳后 |vz| [m/s] | 停稳 vz 偏差 vs EKF2 [m/s] | 高度稳定时间 [s] |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for k, (start, end) in enumerate(episodes):
        for name, m in (("baseline", base), ("alpha010", a10), ("online", on)):
            ep = m["episodes"][k]
            lines.append(
                f"| {start:.1f}–{end:.1f} s | {m['label']} | "
                f"{ep['up_peak_m_s']:+.3f} | {ep['down_peak_m_s']:+.3f} | "
                f"{ep['post_vz_abs_m_s']:.4f} | {ep['post_vz_dev_mean_m_s']:+.4f} | "
                f"{fmt(ep['settle_after_end_s'], 2)} |"
            )
    lines.append("第 1 事件后紧接下一次动作和日志缺口，0.05 m/0.5 s 的稳定判据未满足，"
                 "因此稳定时间为“—”；第 1 事件的停稳窗口也被下一动作截断，"
                 "主要看第 2/3 事件。")
    lines.append("")
    lines.append("### 高度跟随速度")
    lines.append("")
    lines.append("| 段 | 组 | t50 vs EKF2 [s] | t90 vs EKF2 [s] |")
    lines.append("| --- | --- | ---: | ---: |")
    for seg_name, key in (("抬升", "lift"), ("下降", "drop")):
        tr = base["tracking"].get(key)
        if not tr:
            continue
        for name, m in (("baseline", base), ("alpha010", a10), ("online", on)):
            t = m["tracking"].get(key)
            if not t:
                continue
            lines.append(
                f"| {seg_name} | {m['label']} | "
                f"{t['t50_s'] - t['t50_ekf_s']:+.3f} | {t['t90_s'] - t['t90_ekf_s']:+.3f} |"
            )
    lines.append("")
    lines.append("t50/t90 为自定义高度/垂速相对 EKF2 到达自身 50%/90% 阶跃的时间差；"
                 "负值表示自定义比 EKF2 更早到达。")
    lines.append("理论气压跟踪时间常数（一阶近似 τ≈-dt/ln(1-α)，dt=268.5 ms）："
                 "α=0.20 约 1.20 s，α=0.10 约 2.54 s。")
    lines.append("")
    lines.append("### 在线零偏")
    lines.append("")
    ob = on["online_bias"]
    lines.append("- 限幅试验：±0.02 与 ±0.03 m/s² 在 log_91 上都没有饱和（末值约 -0.0124），"
                 "正式结果选更紧的 ±0.02；合成 ±0.03 零偏校验用 ±0.05 以允许收敛。")
    lines.append(f"- b_online 末值 {ob['b_end_m_s2']:+.5f} m/s²，"
                 f"范围 [{ob['b_min_m_s2']:+.5f}, {ob['b_max_m_s2']:+.5f}] m/s²；"
                 f"更新 {ob['updates']} 次，限幅饱和 {ob['saturations']} 次，"
                 f"缺口暂停 {ob['pause_gap']} 次，dt 暂停 {ob['pause_dt']} 次。")
    for ep in ob.get("episode_bias_change", []):
        lines.append(f"- {ep['start_s']:.1f}–{ep['end_s']:.1f} s："
                     f"Δb_online {ep['delta_b_m_s2']:+.5f} m/s²，"
                     f"单次最大 {ep['max_abs_step_m_s2']:.6f} m/s²。")
    lines.append("")
    lines.append("### 增益扫描")
    lines.append("")
    lines.append("| Ki | 末段静置 |vz| [m/s] | 动作高度 RMS vs EKF2 [m]（3 事件平均） | b 末值 [m/s²] | 饱和 |")
    lines.append("| ---: | ---: | ---: | ---: | ---: |")
    for row in sweep_rows:
        lines.append(
            f"| {row['ki_online']:g} | {row['final_vz_abs_m_s']:.4f} | "
            f"{row['motion_height_rms_m']:.4f} | {row['b_end_m_s2']:+.5f} | "
            f"{row['saturations']} |"
        )
    lines.append("")
    lines.append("## 3. 结论")
    lines.append("")
    step_ratio = a10["step_abs_median_m"] / base["step_abs_median_m"]
    step_ratio_p95 = a10["step_abs_p95_m"] / base["step_abs_p95_m"]
    lines.append("**降低 α 是否值得？**")
    lines.append("")
    lines.append(f"- 台阶中位数从 {base['step_abs_median_m']:.4f} m 降到 "
                 f"{a10['step_abs_median_m']:.4f} m（{step_ratio:.2f}×）；"
                 f"p95 从 {base['step_abs_p95_m']:.4f} m 降到 "
                 f"{a10['step_abs_p95_m']:.4f} m（{step_ratio_p95:.2f}×）。")
    lines.append(f"- 理论气压跟踪时间常数从约 1.20 s 增加到约 2.54 s。"
                 f"实测抬升 t50/t90 相对基线额外延迟约 "
                 f"{(a10['tracking']['lift']['t50_s'] - a10['tracking']['lift']['t50_ekf_s']) - (base['tracking']['lift']['t50_s'] - base['tracking']['lift']['t50_ekf_s']):+.3f} s / "
                 f"{(a10['tracking']['lift']['t90_s'] - a10['tracking']['lift']['t90_ekf_s']) - (base['tracking']['lift']['t90_s'] - base['tracking']['lift']['t90_ekf_s']):+.3f} s；"
                 "快速抬升主要由 IMU 积分带动，所以没有达到理论时间常数的全部差距。")
    lines.append(f"- 真正明显的代价在动作之后：高度稳定时间在第 2/3 事件分别增加 "
                 f"{a10['episodes'][1]['settle_after_end_s'] - base['episodes'][1]['settle_after_end_s']:+.2f} s / "
                 f"{a10['episodes'][2]['settle_after_end_s'] - base['episodes'][2]['settle_after_end_s']:+.2f} s。")
    lines.append(f"- 动作中高度 RMS vs EKF2：第 2 事件 {a10['episodes'][1]['height_vs_ekf_rms_m']:.4f} m vs "
                 f"基线 {base['episodes'][1]['height_vs_ekf_rms_m']:.4f} m（略好），第 3 事件 "
                 f"{a10['episodes'][2]['height_vs_ekf_rms_m']:.4f} m vs {base['episodes'][2]['height_vs_ekf_rms_m']:.4f} m（明显变差）。")
    lines.append(f"- 静置高度 std 没有下降（{base['static_height_std_m']:.4f} → {a10['static_height_std_m']:.4f} m）："
                 "α 降低后对气压慢漂移的跟随更慢，台阶变小不等于静置高度更稳。")
    lines.append("- 判断：如果首要目标是压制气压逐样本台阶，并且能接受动作后更长的稳定时间"
                 "（+0.5～1.3 s）和最快速振荡段更大的高度误差，降低 α 值得；"
                 "若更看重快速升降后的高度跟随，α=0.10 的代价偏大。")
    lines.append("")
    lines.append("**在线零偏是否在保住升降响应的同时改善停稳表现？**")
    lines.append("")
    lines.append(f"- 峰值：基线 {base['global_up_peak_m_s']:+.3f}/{base['global_down_peak_m_s']:+.3f} m/s，"
                 f"在线 {on['global_up_peak_m_s']:+.3f}/{on['global_down_peak_m_s']:+.3f} m/s，"
                 f"EKF2 {base['ekf_global_up_peak_m_s']:+.3f}/{base['ekf_global_down_peak_m_s']:+.3f} m/s；"
                 "峰值时刻不变或只差一个采样。")
    lines.append(f"- 停稳：末段静置平均 |vz| 从 {base['final_static']['vz_abs_m_s']:.4f} m/s "
                 f"降到 {on['final_static']['vz_abs_m_s']:.4f} m/s；"
                 f"第 2/3 事件后 2–5 s 的 |vz| 偏差 vs EKF2 从 "
                 f"{base['episodes'][1]['post_vz_dev_abs_m_s']:.4f}/"
                 f"{base['episodes'][2]['post_vz_dev_abs_m_s']:.4f} m/s 变为 "
                 f"{on['episodes'][1]['post_vz_dev_abs_m_s']:.4f}/"
                 f"{on['episodes'][2]['post_vz_dev_abs_m_s']:.4f} m/s。")
    lines.append(f"- 代价/收益：动作中高度 RMS vs EKF2 在第 2/3 事件为 "
                 f"{on['episodes'][1]['height_vs_ekf_rms_m']:.4f}/"
                 f"{on['episodes'][2]['height_vs_ekf_rms_m']:.4f} m，基线为 "
                 f"{base['episodes'][1]['height_vs_ekf_rms_m']:.4f}/"
                 f"{base['episodes'][2]['height_vs_ekf_rms_m']:.4f} m；升降响应没有被削弱，"
                 "第 3 事件反而更接近 EKF2。")
    lines.append(f"- b_online 在快速振荡中累计变化约 "
                 f"{abs(on['online_bias']['episode_bias_change'][2]['delta_b_m_s2']):.5f} m/s²，"
                 f"单次最大 {on['online_bias']['episode_bias_change'][2]['max_abs_step_m_s2']:.6f} m/s²，"
                 f"远小于限幅 ±{on['b_limit']:g} m/s²，没有被真实升降明显带偏。")
    lines.append("- 注意：末段 EKF2 自身约 -0.05 m/s 的垂速漂移也来自同一气压慢漂移；"
                 "在线零偏把自定义垂速拉回 0，因此绝对 |vz| 更小，但相对 EKF2 的偏差反而变大。"
                 "若以“静止平台垂速应为 0”为准，在线零偏更好；若以 EKF2 为唯一真值，需说明这一点。")
    lines.append("- 增益折中：若更看重末段静置 |vz|，Ki=0.003 可进一步降到约 0.0072 m/s，"
                 "但动作段平均高度 RMS 从 0.0375 m 升到 0.0401 m；Ki=0.002 是“保跟踪”的折中。")
    lines.append("- 判断：小增益（Ki=0.002、限幅 ±0.02 m/s²）能明显改善停稳后的垂速，"
                 "升降峰值和动作段高度跟踪基本不受损。在线零偏有效，且应保持小增益以限制"
                 "动作期间的缓慢偏移。")
    lines.append("")
    lines.append("## 4. 缺口与对齐")
    lines.append("")
    lines.append("检测到的日志丢帧区间（合并后）：")
    for a, b in gaps:
        lines.append(f"- {a:.2f}–{b:.2f} s（{b - a:.2f} s）")
    lines.append("")
    lines.append(f"- 动作事件：{', '.join(f'{a:.2f}–{b:.2f} s' for a, b in episodes)}。")
    lines.append("- 高度零点：`vertical_ready` 后同一段 1 s 静置数据对齐；自定义 h、EKF2 z 和 HB 使用同一时间网格。")
    lines.append("- 所有指标均排除缺口区间（前 0.5 s、后 1.0 s）；缺口内的融合事件不参与台阶/峰值统计。")
    lines.append("- log_91 没有无效气压样本（`baro_invalid_count=0`）；在线零偏的暂停全部来自日志缺口和过大 dt，"
                 "共 15 次缺口暂停、1 次 dt 暂停。")
    lines.append("- 缺口桥接仅用于保持状态连续：对每组施加相同的参考高度/垂速增量；"
                 "该增量来自固件记录，缺口本身不参与指标。")
    lines.append("")
    lines.append("## 5. 产物")
    lines.append("")
    for name in (
        "height_vz_compare.png",
        "diagnostics.png",
        "online_bias_sweep.png",
        "metrics.json",
        "replay_summary.txt",
        "baseline_validation.json",
        "verify_online_bias.txt",
        "verify_online_bias.json",
        "verify_online_bias.png",
        "REPORT.md",
    ):
        lines.append(f"- `{args.out / name}`")
    lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("ulog", type=Path, help="PX4 .ulg file")
    parser.add_argument("--out", type=Path, default=None,
                        help="output directory (default: <ulog stem>_experiments)")
    parser.add_argument("--ki", type=float, default=0.002,
                        help="online residual-bias gain (default: 0.002)")
    parser.add_argument("--b-limit", type=float, default=0.02,
                        help="online residual-bias limit, m/s^2 (default: 0.02)")
    parser.add_argument("--no-sweep", action="store_true",
                        help="skip the Ki sweep")
    args = parser.parse_args()

    if not args.ulog.is_file():
        raise SystemExit(f"file not found: {args.ulog}")

    out_dir = args.out or args.ulog.with_name(args.ulog.stem + "_experiments")
    out_dir.mkdir(parents=True, exist_ok=True)
    args.out = out_dir

    ulog = ULog(str(args.ulog))
    status = load_status(ulog)
    baro = load_baro(ulog)
    ekf = load_ekf(ulog)
    imu = reconstruct_imu(ulog, status)
    events = extract_fusion_events(status, baro)
    gaps = detect_gaps(status["t_us"], imu.t_us)
    episodes = motion_episodes(ekf, gaps)

    results = {
        "baseline": run_group("baseline", "基线 α=0.20", imu, events, baro, status,
                              gaps, 0.20, 0.01),
        "alpha010": run_group("alpha010", "只降 α=0.10", imu, events, baro, status,
                              gaps, 0.10, 0.01),
        "online": run_group("online", "在线零偏", imu, events, baro, status,
                            gaps, 0.20, 0.01, args.ki, args.b_limit),
    }

    # Baseline validation: an unbridged run shows the replay/firmware agreement
    # outside gaps; the bridged run is the one used for the experiment table.
    unbridged = _run_unbridged(imu, events, baro, status)

    ready_t = float(
        results["baseline"].t_s[np.argmax(results["baseline"].initialized)]
    )

    metrics = {
        name: compute_metrics(result, ekf, gaps, episodes, ready_t)
        for name, result in results.items()
    }

    baseline_check = validate_baseline(unbridged, results["baseline"], status, gaps, imu)

    # Ki sweep.
    sweep_rows = []
    if not args.no_sweep:
        for ki in (0.001, 0.002, 0.003, 0.004, 0.005):
            sweep = run_group("sweep", f"Ki={ki:g}", imu, events, baro, status,
                              gaps, 0.20, 0.01, ki, args.b_limit)
            sweep_metrics = compute_metrics(sweep, ekf, gaps, episodes, ready_t)
            motion = np.mean(
                [ep["height_vs_ekf_rms_m"] for ep in sweep_metrics["episodes"]
                 if np.isfinite(ep["height_vs_ekf_rms_m"])]
            )
            sweep_rows.append(
                {
                    "ki_online": ki,
                    "final_vz_abs_m_s": float(sweep_metrics["final_static"]["vz_abs_m_s"]),
                    "motion_height_rms_m": float(motion),
                    "b_end_m_s2": float(sweep_metrics["online_bias"]["b_end_m_s2"]),
                    "saturations": int(sweep_metrics["online_bias"]["saturations"]),
                }
            )

    # Figures.
    plot_comparison(out_dir / "height_vz_compare.png", results, metrics, gaps,
                    episodes, ready_t)
    plot_diagnostics(out_dir / "diagnostics.png", results, gaps, ready_t,
                     args.b_limit)
    if sweep_rows:
        plot_sweep(out_dir / "online_bias_sweep.png", sweep_rows, args.ki)

    # JSON: strip arrays before serialisation.
    def json_metrics(m):
        out = {k: v for k, v in m.items() if k != "arrays"}
        return out

    summary = {
        "log": str(args.ulog),
        "out": str(out_dir),
        "alpha_baseline": 0.20,
        "alpha_low": 0.10,
        "beta": 0.01,
        "ki_online": args.ki,
        "b_online_limit": args.b_limit,
        "ready_t_s": ready_t,
        "gaps_s": [[a, b] for a, b in gaps],
        "episodes_s": [[a, b] for a, b in episodes],
        "baseline_validation": baseline_check,
        "metrics": {name: json_metrics(m) for name, m in metrics.items()},
        "sweep": sweep_rows,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=True) + "\n", encoding="utf-8"
    )
    (out_dir / "baseline_validation.json").write_text(
        json.dumps(baseline_check, indent=2, allow_nan=True) + "\n", encoding="utf-8"
    )

    # Plain-text summary.
    lines = [
        f"log: {args.ulog}",
        f"ready: +{ready_t - results['baseline'].t_s[0]:.3f} s after replay start",
        f"AZ bias: {baseline_check['az_bias_replay_m_s2']:.6f} m/s^2 "
        f"(firmware {baseline_check['az_bias_firmware_m_s2']:.6f})",
        f"H0: {baseline_check['h0_replay_m']:.6f} m "
        f"(firmware {baseline_check['h0_firmware_m']:.6f})",
        f"gaps: {len(gaps)} intervals, episodes: {len(episodes)}",
        "",
    ]
    for name in ("baseline", "alpha010", "online"):
        m = metrics[name]
        lines.append(f"{m['label']}:")
        lines.append(
            f"  static h std {m['static_height_std_m']:.4f} m, "
            f"static |vz| {m['static_vz_mean_abs_m_s']:.4f} m/s"
        )
        lines.append(
            f"  step |dh| median {m['step_abs_median_m']:.4f} m, "
            f"p95 {m['step_abs_p95_m']:.4f} m, max {m['step_abs_max_m']:.4f} m"
        )
        lines.append(
            f"  peaks up {m['global_up_peak_m_s']:+.3f} @ {m['global_up_peak_t_s']:.2f} s, "
            f"down {m['global_down_peak_m_s']:+.3f} @ {m['global_down_peak_t_s']:.2f} s"
        )
        lines.append(
            f"  final |vz| {m['final_static']['vz_abs_m_s']:.4f} m/s, "
            f"dev vs EKF2 {m['final_static']['vz_dev_mean_m_s']:+.4f} m/s"
        )
        if m["online_bias"]:
            lines.append(
                f"  b_online end {m['online_bias']['b_end_m_s2']:+.5f} m/s^2, "
                f"saturations {m['online_bias']['saturations']}"
            )
        lines.append("")

    if sweep_rows:
        lines.append("Ki sweep:")
        for row in sweep_rows:
            lines.append(
                f"  Ki={row['ki_online']:g}: final |vz| {row['final_vz_abs_m_s']:.4f} m/s, "
                f"motion height RMS {row['motion_height_rms_m']:.4f} m, "
                f"b_end {row['b_end_m_s2']:+.5f}"
            )
        lines.append("")

    text = "\n".join(lines)
    (out_dir / "replay_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)

    report = build_report(out_dir / "REPORT.md", args, metrics, sweep_rows,
                          baseline_check, gaps, episodes)
    (out_dir / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"wrote {out_dir}")


def _run_unbridged(imu, events, baro, status):
    """Baseline replay without the log-gap bridge (validation only)."""
    replay = ScheduledReplay(alpha=0.20, beta=0.01)
    out = {"h": [], "vz": [], "init": []}
    bi = 0
    ei = 0
    for i in range(len(imu.t_us)):
        t = int(imu.t_us[i])
        replay.update_imu(
            t, float(imu.az_raw[i]), bool(imu.static[i]),
            bool(imu.attitude_ready[i]), float(imu.dt_s[i]),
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
        while ei < len(events) and events[ei]["event_t_us"] <= t:
            ev = events[ei]
            replay.fuse(ev["baro_t_us"], ev["alt"], online_allowed=False)
            ei += 1
        out["h"].append(replay.h)
        out["vz"].append(replay.vz)
        out["init"].append(replay.initialized)

    class Result:
        pass

    result = Result()
    result.t_s = imu.t_us.astype(float) * 1e-6
    result.h = np.asarray(out["h"], dtype=float)
    result.vz = np.asarray(out["vz"], dtype=float)
    result.initialized = np.asarray(out["init"], dtype=bool)
    result.az_bias = replay.az_bias
    result.h0 = replay.h0
    result.fusions = replay.fusions
    result.event_t_s = np.asarray(
        [ev["event_t_us"] * 1e-6 for ev in events], dtype=float
    )
    result.dt_event = np.asarray(
        [np.nan] + [
            (events[i]["baro_t_us"] - events[i - 1]["baro_t_us"]) * 1e-6
            for i in range(1, len(events))
        ],
        dtype=float,
    )
    return result


if __name__ == "__main__":
    main()
