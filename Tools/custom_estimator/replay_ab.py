#!/usr/bin/env python3
"""
Offline replay of the 4 Hz barometer + alpha-beta vertical estimator.

The replay consumes the custom Mahony attitude/acceleration diagnostics already
present in a ULog (custom_estimator_status) and the raw vehicle_air_data stream,
then re-runs only the vertical stage with the new design:

  - vehicle_air_data.baro_alt_meter, static H0, HB = H0 - baro_alt_meter
  - full debiased IMU acceleration (AZ_pred = AZ_raw - AZ_bias, scale 1.0)
  - one barometer sample selected every >= 250 ms, each used at most once
  - r = HB - h_pred
    h  = h_pred + alpha * r
    vz = vz_pred + beta * r / dt_baro
  - the 8-point v_baro slope is a diagnostic only

Both beta values are replayed with exactly the same selected barometer samples
and the same alpha. EKF2 vehicle_local_position is used as the reference.

Usage:
    python3 Tools/custom_estimator/replay_ab.py log.ulg --out replay_out
    python3 Tools/custom_estimator/replay_ab.py log.ulg --alpha 0.2 --betas 0,0.01  # comparison
"""

from __future__ import annotations

import argparse
import json
import math
from collections import deque
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pyulog import ULog


GRAVITY = 9.80665
BARO_FUSION_INTERVAL_US = 250000
BARO_ZERO_SAMPLES = 32
SLOPE_SAMPLES = 8
AZ_BIAS_TIME_S = 5.0
MIN_AZ_BIAS_SAMPLES = 100
MAX_AZ_DT_S = 0.1
BARO_TIMEOUT_US = 2500000
ALT_MIN_M = -1000.0
ALT_MAX_M = 20000.0

COLOR_BETA0 = "#2a78d6"
COLOR_BETA001 = "#8b5cb8"
COLOR_EKF = "#eb6834"
COLOR_BARO = "#4a8f5c"
COLOR_ALERT = "#d03b3b"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#d9d8d4"
SURFACE = "#fcfcfb"
NAN = float("nan")


# ---------------------------------------------------------------------------
# ULog loading
# ---------------------------------------------------------------------------
def _dataset(ulog, name):
    try:
        return ulog.get_dataset(name)
    except Exception:  # pylint: disable=broad-except
        return None


def _array(dataset, name, dtype=float, default=NAN):
    length = len(dataset.data["timestamp"]) if dataset is not None else 0

    if dataset is not None and name in dataset.data:
        return np.asarray(dataset.data[name], dtype=dtype)

    return np.full(length, default, dtype=dtype)


def _bool_array(dataset, name):
    return _array(dataset, name) > 0.5


def _unique_sorted(timestamp_us, *series):
    timestamp_us = np.asarray(timestamp_us, dtype=np.int64)
    order = np.argsort(timestamp_us, kind="stable")
    timestamp_us = timestamp_us[order]
    series = [np.asarray(item)[order] for item in series]
    unique = np.concatenate(([True], np.diff(timestamp_us) > 0))
    return timestamp_us[unique], *[item[unique] for item in series]


def load_status(ulog):
    status = _dataset(ulog, "custom_estimator_status")

    if status is None:
        raise SystemExit("custom_estimator_status not found in the log")

    if "timestamp_sample_accel" in status.data:
        timestamp_us = np.asarray(status.data["timestamp_sample_accel"], dtype=np.int64)
    else:
        timestamp_us = np.asarray(status.data["timestamp_sample"], dtype=np.int64)

    az_raw = _array(status, "az_raw_m_s2")
    static = _bool_array(status, "static_conditions")
    attitude_ready = _bool_array(status, "attitude_ready")
    dt_us = _array(status, "dt_us")
    timestamp_us, az_raw, static, attitude_ready, dt_us = _unique_sorted(
        timestamp_us, az_raw, static, attitude_ready, dt_us)

    # Use the real elapsed time between the logged IMU states for the replay.
    # The logger may have decimated the status stream (log_89: 200 Hz firmware
    # samples written at 100 Hz), so the logged dt_us can be half the actual
    # interval between two recorded rows.
    dt_s = np.diff(timestamp_us, prepend=timestamp_us[0]).astype(float) * 1e-6
    dt_s[0] = 0.0
    return {
        "t_us": timestamp_us,
        "t_s": timestamp_us.astype(float) * 1e-6,
        "az_raw": az_raw,
        "static": static,
        "attitude_ready": attitude_ready,
        "dt_s": dt_s,
    }


def load_baro(ulog):
    baro = _dataset(ulog, "vehicle_air_data")

    if baro is None:
        raise SystemExit("vehicle_air_data not found in the log")

    timestamp_us = np.asarray(baro.data["timestamp_sample"], dtype=np.int64)
    altitude = _array(baro, "baro_alt_meter")
    device_id = _array(baro, "baro_device_id", dtype=np.uint32, default=0)
    calibration = _array(baro, "calibration_count", dtype=np.uint8, default=0)
    timestamp_us, altitude, device_id, calibration = _unique_sorted(
        timestamp_us, altitude, device_id, calibration)

    if timestamp_us.size and timestamp_us[0] == 0:
        timestamp_us, altitude, device_id, calibration = (
            timestamp_us[1:], altitude[1:], device_id[1:], calibration[1:])

    return {
        "t_us": timestamp_us,
        "t_s": timestamp_us.astype(float) * 1e-6,
        "alt": altitude,
        "device_id": device_id,
        "calibration": calibration,
    }


def load_ekf(ulog):
    local = _dataset(ulog, "vehicle_local_position")

    if local is None:
        raise SystemExit("vehicle_local_position not found in the log")

    if "timestamp_sample" in local.data:
        timestamp_us = np.asarray(local.data["timestamp_sample"], dtype=np.int64)
    else:
        timestamp_us = np.asarray(local.data["timestamp"], dtype=np.int64)

    z = _array(local, "z")
    vz = _array(local, "vz")
    z_valid = _bool_array(local, "z_valid")
    vz_valid = _bool_array(local, "v_z_valid")
    timestamp_us, z, vz, z_valid, vz_valid = _unique_sorted(
        timestamp_us, z, vz, z_valid, vz_valid)
    return {
        "t_s": timestamp_us.astype(float) * 1e-6,
        "z": z,
        "vz": vz,
        "z_valid": z_valid,
        "vz_valid": vz_valid,
    }


# ---------------------------------------------------------------------------
# Replay core (mirrors VerticalEstimator.cpp)
# ---------------------------------------------------------------------------
class AbReplay:
    def __init__(self, alpha, beta):
        self.alpha = alpha
        self.beta = beta

        self.az_bias = None
        self.az_sum = 0.0
        self.az_window_s = 0.0
        self.az_samples = 0

        self.zero_ready = False
        self.alt_zero = 0.0
        self.zero_sum = 0.0
        self.zero_count = 0

        self.last_received_us = 0
        self.last_selected_us = 0
        self.last_applied_us = 0
        self.last_altitude = 0.0
        self.hb = 0.0
        self.slope = deque(maxlen=SLOPE_SAMPLES)
        self.v_baro = 0.0
        self.slope_span = 0.0
        self.baro_dt_s = 0.0
        self.baro_error = 0.0
        self.h_correction = 0.0
        self.vz_correction = 0.0

        self.device_id = None
        self.calibration = None
        self.interrupted = False

        self.initialized = False
        self.stale = False
        self.h = 0.0
        self.vz = 0.0

        self.samples = []
        self.selected = []

    def _reset_baro_state(self):
        self.zero_ready = False
        self.zero_sum = 0.0
        self.zero_count = 0
        self.slope.clear()
        self.initialized = False
        self.stale = False
        self.h = 0.0
        self.vz = 0.0
        self.hb = 0.0
        self.last_received_us = 0
        self.last_selected_us = 0
        self.last_applied_us = 0
        self.baro_dt_s = 0.0
        self.baro_error = 0.0
        self.h_correction = 0.0
        self.vz_correction = 0.0

    def step_imu(self, t_us, az_raw, static, attitude_ready, dt_s):
        if not np.isfinite(az_raw):
            az_raw = 0.0

        if not (attitude_ready and np.isfinite(az_raw)):
            az_raw = 0.0

        # Stale detection uses the newest valid barometer sample.
        if (self.initialized and self.last_received_us != 0
                and t_us > self.last_received_us + BARO_TIMEOUT_US):
            if not self.stale:
                self.stale = True
                self.slope.clear()
                self.last_selected_us = 0
                self.last_applied_us = 0
                self.baro_dt_s = 0.0

        valid_dt = np.isfinite(dt_s) and 0.0 < dt_s <= MAX_AZ_DT_S

        if self.az_bias is None:
            if attitude_ready and static and valid_dt:
                self.az_sum += az_raw
                self.az_window_s += dt_s
                self.az_samples += 1

                if (self.az_window_s >= AZ_BIAS_TIME_S
                        and self.az_samples >= MIN_AZ_BIAS_SAMPLES):
                    self.az_bias = self.az_sum / self.az_samples

                    if self.zero_ready and not self.initialized:
                        self.h = self.hb
                        self.vz = 0.0
                        self.initialized = True
            else:
                self.az_sum = 0.0
                self.az_window_s = 0.0
                self.az_samples = 0

        az_pred = 0.0 if self.az_bias is None else az_raw - self.az_bias

        if self.initialized and not self.stale and self.az_bias is not None and valid_dt:
            vz_pred = self.vz + az_pred * dt_s
            self.h += 0.5 * (self.vz + vz_pred) * dt_s
            self.vz = vz_pred

        return az_pred

    def _push_slope(self, t_us, hb):
        self.slope.append((t_us, hb))

        if len(self.slope) < 2:
            self.v_baro = 0.0
            self.slope_span = 0.0
            return

        times = np.asarray([item[0] for item in self.slope], dtype=np.float64) * 1e-6
        heights = np.asarray([item[1] for item in self.slope], dtype=np.float64)
        times -= times.min()
        span = times.max() - times.min()

        if span <= 1e-4:
            self.v_baro = 0.0
            self.slope_span = 0.0
            return

        t_mean = times.mean()
        h_mean = heights.mean()
        denominator = np.sum((times - t_mean) ** 2)

        if denominator < 1e-9:
            self.v_baro = 0.0
            self.slope_span = 0.0
            return

        self.v_baro = float(np.sum((times - t_mean) * (heights - h_mean)) / denominator)
        self.slope_span = float(span)

    def step_baro(self, t_us, altitude, device_id, calibration, static):
        if not np.isfinite(altitude) or altitude < ALT_MIN_M or altitude > ALT_MAX_M:
            return False

        if not self.device_id:
            if device_id:
                self.device_id = int(device_id)
                self.calibration = int(calibration)
        elif device_id and (int(device_id) != self.device_id
                            or int(calibration) != self.calibration):
            self.device_id = int(device_id)
            self.calibration = int(calibration)
            self.interrupted = True
            self._reset_baro_state()

        if self.last_received_us and t_us <= self.last_received_us:
            return False

        self.last_received_us = int(t_us)
        self.last_altitude = float(altitude)

        if not self.zero_ready:
            if not static:
                self.zero_sum = 0.0
                self.zero_count = 0
                return False

            self.zero_sum += altitude
            self.zero_count += 1

            if self.zero_count < BARO_ZERO_SAMPLES:
                return False

            self.alt_zero = self.zero_sum / self.zero_count
            self.zero_ready = True
            self.interrupted = False
            self.slope.clear()

        self.hb = self.alt_zero - altitude

        if self.stale:
            self.slope.clear()
            self.stale = False
            self.h = self.hb
            self.vz = 0.0
            self.last_selected_us = int(t_us)
            self.last_applied_us = int(t_us)
            self.baro_dt_s = 0.0
            self.baro_error = 0.0
            self.h_correction = 0.0
            self.vz_correction = 0.0

            if self.az_bias is not None:
                self.initialized = True

            self._push_slope(t_us, self.hb)
            self.selected.append((int(t_us), 0.0))
            return True

        if self.last_selected_us and t_us - self.last_selected_us < BARO_FUSION_INTERVAL_US:
            return False

        self.last_selected_us = int(t_us)

        if not self.initialized and self.az_bias is None:
            return False

        if self.last_applied_us and t_us > self.last_applied_us:
            self.baro_dt_s = (t_us - self.last_applied_us) * 1e-6
        else:
            self.baro_dt_s = 0.0

        self.last_applied_us = int(t_us)
        self.selected.append((int(t_us), self.baro_dt_s))
        self._push_slope(t_us, self.hb)

        if not self.initialized:
            self.h = self.hb
            self.vz = 0.0
            self.initialized = True
            self.baro_error = 0.0
            self.h_correction = 0.0
            self.vz_correction = 0.0
            return True

        error = self.hb - self.h
        h_correction = self.alpha * error
        vz_correction = 0.0

        if self.baro_dt_s > 1e-4 and np.isfinite(self.baro_dt_s):
            vz_correction = self.beta * error / self.baro_dt_s

        self.h += h_correction
        self.vz += vz_correction
        self.baro_error = error
        self.h_correction = h_correction
        self.vz_correction = vz_correction
        return True


def replay(status, baro, alpha, beta):
    replay = AbReplay(alpha, beta)
    baro_index = 0
    baro_count = len(baro["t_us"])

    # Samples just before the module started may already be in flight.
    start_us = int(status["t_us"][0])
    while baro_index < baro_count and baro["t_us"][baro_index] < start_us - 100000:
        baro_index += 1

    output = {
        "t_s": [],
        "h": [],
        "vz": [],
        "hb": [],
        "v_baro": [],
        "v_baro_valid": [],
        "slope_span": [],
        "baro_dt_s": [],
        "baro_error": [],
        "h_correction": [],
        "vz_correction": [],
        "az_pred": [],
        "ready": [],
        "valid": [],
        "stale": [],
        "static": [],
    }

    t_ready = None

    for index in range(len(status["t_us"])):
        t_us = int(status["t_us"][index])
        static = bool(status["static"][index])
        az_pred = replay.step_imu(
            t_us,
            float(status["az_raw"][index]),
            static,
            bool(status["attitude_ready"][index]),
            float(status["dt_s"][index]))

        while (baro_index < baro_count
               and int(baro["t_us"][baro_index]) <= t_us):
            replay.step_baro(
                int(baro["t_us"][baro_index]),
                float(baro["alt"][baro_index]),
                int(baro["device_id"][baro_index]),
                int(baro["calibration"][baro_index]),
                static)
            baro_index += 1

        if replay.initialized and t_ready is None:
            t_ready = t_us

        output["t_s"].append(t_us * 1e-6)
        output["h"].append(replay.h)
        output["vz"].append(replay.vz)
        output["hb"].append(replay.hb)
        output["v_baro"].append(replay.v_baro)
        output["v_baro_valid"].append(len(replay.slope) >= 2 and replay.slope_span > 1e-4)
        output["slope_span"].append(replay.slope_span)
        output["baro_dt_s"].append(replay.baro_dt_s)
        output["baro_error"].append(replay.baro_error)
        output["h_correction"].append(replay.h_correction)
        output["vz_correction"].append(replay.vz_correction)
        output["az_pred"].append(az_pred)
        output["ready"].append(replay.initialized)
        output["valid"].append(replay.initialized and not replay.stale)
        output["stale"].append(replay.stale)
        output["static"].append(static)

    for key in ("t_s", "h", "vz", "hb", "v_baro", "slope_span", "baro_dt_s",
                "baro_error", "h_correction", "vz_correction", "az_pred"):
        output[key] = np.asarray(output[key], dtype=float)

    for key in ("v_baro_valid", "ready", "valid", "stale", "static"):
        output[key] = np.asarray(output[key], dtype=bool)

    output["t_ready"] = None if t_ready is None else t_ready * 1e-6
    output["alt_zero"] = replay.alt_zero
    output["az_bias"] = replay.az_bias
    output["selected"] = np.asarray(replay.selected, dtype=np.float64).reshape(-1, 2)
    output["alpha"] = alpha
    output["beta"] = beta
    return output


# ---------------------------------------------------------------------------
# Alignment and metrics
# ---------------------------------------------------------------------------
def interp_masked(x_new, x, y, valid=None, max_gap_s=0.5):
    x_new = np.asarray(x_new, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    out = np.full(x_new.shape, NAN, dtype=float)

    if x.size == 0 or y.size == 0:
        return out

    finite = np.isfinite(x) & np.isfinite(y)

    if valid is not None:
        finite &= np.asarray(valid, dtype=bool)

    x = x[finite]
    y = y[finite]

    if x.size < 2:
        return out

    order = np.argsort(x, kind="stable")
    x = x[order]
    y = y[order]
    out = np.interp(x_new, x, y, left=NAN, right=NAN)
    index = np.searchsorted(x, x_new)
    left = np.clip(index - 1, 0, x.size - 1)
    right = np.clip(index, 0, x.size - 1)
    distance = np.minimum(np.abs(x_new - x[left]), np.abs(x_new - x[right]))
    out[distance > max_gap_s] = NAN
    return out


def align_heights(t, replay_output, ekf):
    t_ready = replay_output["t_ready"]

    if t_ready is None:
        t_ready = float(t[0]) if len(t) else 0.0

    align_end = min(t_ready + 1.0, float(t[-1]) if len(t) else t_ready)
    window = (t >= t_ready) & (t <= align_end)

    z_interp = interp_masked(t, ekf["t_s"], ekf["z"], ekf["z_valid"])
    vz_interp = interp_masked(t, ekf["t_s"], ekf["vz"], ekf["vz_valid"])

    def mean_in_window(values):
        selected = np.asarray(values, dtype=float)[window]
        selected = selected[np.isfinite(selected)]
        return float(np.mean(selected)) if selected.size else 0.0

    h_ref = mean_in_window(replay_output["h"])
    hb_ref = mean_in_window(replay_output["hb"])
    z_ref = mean_in_window(z_interp)

    return {
        "t_ready": t_ready,
        "height": replay_output["h"] - h_ref,
        "hb": replay_output["hb"] - hb_ref,
        "ekf_z": z_interp - z_ref,
        "ekf_vz": vz_interp,
        "z_ref": z_ref,
        "h_ref": h_ref,
        "hb_ref": hb_ref,
    }


def _runs(mask, t):
    index = np.flatnonzero(mask)

    if index.size == 0:
        return []

    splits = np.split(index, np.where(np.diff(index) > 1)[0] + 1)
    return [(int(run[0]), int(run[-1])) for run in splits if run.size]


def _quiet_windows(t, vz, threshold=0.05, min_duration=2.0):
    windows = []

    for i0, i1 in _runs(np.abs(vz) < threshold, t):
        if t[i1] - t[i0] >= min_duration:
            windows.append((t[i0], t[i1]))

    return windows


def _motion_events(t, vz, threshold=0.1, merge_gap_s=0.3):
    raw = _runs(np.abs(vz) > threshold, t)
    events = []

    for i0, i1 in raw:
        if events and t[i0] - t[events[-1][1]] < merge_gap_s:
            events[-1] = (events[-1][0], i1)
        else:
            events.append((i0, i1))

    return events


def _peak(values, t, mask, sign):
    selected = np.where(mask, values, NAN)

    if not np.any(np.isfinite(selected)):
        return NAN, NAN

    index = np.nanargmin(selected) if sign < 0 else np.nanargmax(selected)
    return float(values[index]), float(t[index])


def summarize(t, aligned, replay_output, ekf, beta):
    ready = replay_output["ready"]
    t_ready = aligned["t_ready"]
    height = aligned["height"]
    vz = replay_output["vz"]
    ekf_z = aligned["ekf_z"]
    ekf_vz = aligned["ekf_vz"]

    finite = np.isfinite(t) & np.isfinite(vz) & np.isfinite(ekf_vz)

    first5 = finite & (t >= t_ready) & (t <= t_ready + 5.0)
    quiet = _quiet_windows(t, ekf_vz)
    quiet_mask = np.zeros_like(finite)

    for start, end in quiet:
        quiet_mask |= (t >= start) & (t <= end)

    quiet_mask &= finite

    def stats(mask, values):
        selected = np.asarray(values, dtype=float)[mask]
        selected = selected[np.isfinite(selected)]

        if selected.size < 2:
            return {"samples": int(selected.size)}

        return {
            "samples": int(selected.size),
            "std": float(np.std(selected)),
            "mean": float(np.mean(selected)),
            "peak_abs": float(np.max(np.abs(selected))),
        }

    t0 = float(t[0]) if len(t) else 0.0
    events = _motion_events(t, ekf_vz)
    event_results = []

    for event_index, (i0, i1) in enumerate(events):
        event_start = t[i0]
        event_end = t[i1]
        next_start = t[events[event_index + 1][0]] if event_index + 1 < len(events) else t[-1]
        hold_end = min(event_end + 5.0, next_start)
        window = finite & (t >= event_start - 0.5) & (t <= hold_end)
        after_end = min(event_end + 3.0, next_start - 0.05)
        after = finite & (t >= event_end + 1.0) & (t <= after_end)

        ekf_up, ekf_up_t = _peak(ekf_vz, t, window, -1)
        ekf_down, ekf_down_t = _peak(ekf_vz, t, window, +1)
        up, up_t = _peak(vz, t, window, -1)
        down, down_t = _peak(vz, t, window, +1)

        residual = np.asarray(vz[after], dtype=float)
        residual = residual[np.isfinite(residual)]
        settled = np.asarray(height[after] - ekf_z[after], dtype=float)
        settled = settled[np.isfinite(settled)]

        event_results.append({
            "start_s": float(event_start - t0),
            "end_s": float(event_end - t0),
            "ekf_up_peak_m_s": ekf_up,
            "ekf_up_peak_t_s": float(ekf_up_t - t0),
            "ekf_down_peak_m_s": ekf_down,
            "ekf_down_peak_t_s": float(ekf_down_t - t0),
            "custom_up_peak_m_s": up,
            "custom_up_peak_t_s": float(up_t - t0),
            "custom_down_peak_m_s": down,
            "custom_down_peak_t_s": float(down_t - t0),
            "up_peak_diff_m_s": up - ekf_up,
            "down_peak_diff_m_s": down - ekf_down,
            "vz_mean_abs_1_to_3s_after": float(np.mean(np.abs(residual))) if residual.size else NAN,
            "height_diff_mean_1_to_3s_after_m": float(np.mean(settled)) if settled.size else NAN,
            "height_diff_max_abs_1_to_3s_after_m": float(np.max(np.abs(settled))) if settled.size else NAN,
        })

    final_window = finite & (t >= t[-1] - 10.0)
    final_diff = np.asarray(height[final_window] - ekf_z[final_window], dtype=float)
    final_diff = final_diff[np.isfinite(final_diff)]
    final_vz = np.asarray(vz[final_window], dtype=float)
    final_vz = final_vz[np.isfinite(final_vz)]
    final_h = np.asarray(height[final_window], dtype=float)
    final_h = final_h[np.isfinite(final_h)]

    moved = finite & (t >= t_ready)
    global_up, global_up_t = _peak(vz, t, moved, -1)
    global_down, global_down_t = _peak(vz, t, moved, +1)
    ekf_global_up, ekf_global_up_t = _peak(ekf_vz, t, moved, -1)
    ekf_global_down, ekf_global_down_t = _peak(ekf_vz, t, moved, +1)

    last_end = t[events[-1][1]] if events else t_ready
    settle_time = NAN
    post_vz = np.array([])
    post_diff = np.array([])

    if events:
        after_last = finite & (t >= last_end)
        indices = np.flatnonzero(after_last)
        quiet_after = np.abs(vz) < 0.05
        settle_index = None

        for pos, index in enumerate(indices):
            window_indices = indices[pos:]
            window_t = t[window_indices]
            limit = window_t[0] + 0.5
            within = window_t <= limit
            window_indices = window_indices[within]
            window_t = window_t[within]

            # Require 0.5 s of continuous |vz| < 0.05.
            if window_indices.size and np.all(quiet_after[window_indices]) \
                    and window_t[-1] >= limit - 0.02:
                settle_index = index
                break

        if settle_index is not None:
            settle_time = float(t[settle_index] - last_end)
            post_mask = finite & (t >= t[settle_index] + 1.0) & (t <= t[settle_index] + 3.0)
            post_vz = np.asarray(vz[post_mask], dtype=float)
            post_vz = post_vz[np.isfinite(post_vz)]
            post_diff = np.asarray(height[post_mask] - ekf_z[post_mask], dtype=float)
            post_diff = post_diff[np.isfinite(post_diff)]

    return {
        "last_motion_end_s": float(last_end - t0),
        "return_to_zero_time_s": settle_time,
        "post_motion_vz_mean_abs_m_s": float(np.mean(np.abs(post_vz))) if post_vz.size else NAN,
        "post_motion_height_diff_mean_m": float(np.mean(post_diff)) if post_diff.size else NAN,
        "global_up_peak_m_s": global_up,
        "global_up_peak_t_s": float(global_up_t - t0),
        "global_down_peak_m_s": global_down,
        "global_down_peak_t_s": float(global_down_t - t0),
        "ekf_global_up_peak_m_s": ekf_global_up,
        "ekf_global_up_peak_t_s": float(ekf_global_up_t - t0),
        "ekf_global_down_peak_m_s": ekf_global_down,
        "ekf_global_down_peak_t_s": float(ekf_global_down_t - t0),
        "beta": float(beta),
        "t0_s": t0,
        "ready_after_start_s": float(t_ready - t0),
        "first_5s_vz": stats(first5, vz),
        "first_5s_ekf_vz": stats(first5, ekf_vz),
        "quiet_windows": [[float(a), float(b)] for a, b in quiet],
        "quiet_vz": stats(quiet_mask, vz),
        "quiet_ekf_vz": stats(quiet_mask, ekf_vz),
        "motion_events": event_results,
        "final_10s": {
            "height_diff_mean_m": float(np.mean(final_diff)) if final_diff.size else NAN,
            "height_diff_max_abs_m": float(np.max(np.abs(final_diff))) if final_diff.size else NAN,
            "height_std_m": float(np.std(final_h)) if final_h.size else NAN,
            "vz_mean_abs_m_s": float(np.mean(np.abs(final_vz))) if final_vz.size else NAN,
            "vz_std_m_s": float(np.std(final_vz)) if final_vz.size else NAN,
            "ekf_height_std_m": float(np.nanstd(ekf_z[final_window])) if np.any(final_window) else NAN,
        },
        "alt_zero_m": float(replay_output["alt_zero"]),
        "az_bias_m_s2": NAN if replay_output["az_bias"] is None else float(replay_output["az_bias"]),
        "selected_samples": int(len(replay_output["selected"])),
        "selected_dt_s": {
            "median": float(np.median(replay_output["selected"][:, 1]))
            if len(replay_output["selected"]) else NAN,
            "p95": float(np.percentile(replay_output["selected"][:, 1], 95))
            if len(replay_output["selected"]) else NAN,
        },
        "v_baro_slope_span_s": {
            "median": float(np.nanmedian(replay_output["slope_span"][replay_output["v_baro_valid"]]))
            if np.any(replay_output["v_baro_valid"]) else NAN,
        },
        "baro_error": {
            "rms_m": float(np.sqrt(np.nanmean(replay_output["baro_error"] ** 2)))
            if np.any(np.isfinite(replay_output["baro_error"])) else NAN,
            "max_abs_m": float(np.nanmax(np.abs(replay_output["baro_error"])))
            if np.any(np.isfinite(replay_output["baro_error"])) else NAN,
        },
        "height_correction": {
            "max_abs_m": float(np.nanmax(np.abs(replay_output["h_correction"])))
            if np.any(np.isfinite(replay_output["h_correction"])) else NAN,
        },
        "vz_correction": {
            "max_abs_m_s": float(np.nanmax(np.abs(replay_output["vz_correction"])))
            if np.any(np.isfinite(replay_output["vz_correction"])) else NAN,
        },
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def set_style(ax, ylabel, title):
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    ax.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    handles, labels = ax.get_legend_handles_labels()

    if handles:
        legend = ax.legend(loc="upper right", frameon=False, fontsize=8)

        for text in legend.get_texts():
            text.set_color(INK_SECONDARY)


def plot_comparison(path, t, aligned, outputs, ekf, title_prefix):
    t_plot = t - aligned["t_ready"]
    colors = [COLOR_BETA0, COLOR_BETA001, COLOR_BARO, COLOR_ALERT]

    fig, axes = plt.subplots(4, 1, figsize=(12, 10.6), dpi=150, sharex=True)
    fig.patch.set_facecolor(SURFACE)

    axes[0].plot(t_plot, aligned["ekf_z"], color=COLOR_EKF, linewidth=1.5,
                 linestyle="--", label="EKF2 z")
    axes[1].plot(t_plot, aligned["ekf_vz"], color=COLOR_EKF, linewidth=1.5,
                 linestyle="--", label="EKF2 vz")

    for index, item in enumerate(outputs):
        beta = item["output"]["beta"]
        color = colors[index % len(colors)]
        axes[0].plot(t_plot, item["aligned"]["height"], color=color,
                     linewidth=1.7 if index == 0 else 1.4,
                     label=rf"custom $\beta$={beta:g}")
        axes[1].plot(t_plot, item["output"]["vz"], color=color,
                     linewidth=1.7 if index == 0 else 1.4,
                     label=rf"custom $\beta$={beta:g}")

    set_style(axes[0], "height [m] (down positive)",
              f"{title_prefix}: height (aligned on the same static segment)")
    set_style(axes[1], "vz [m/s] (down positive)",
              "Vertical speed: alpha-beta variants vs EKF2")

    axes[2].plot(t_plot, aligned["hb"], color=COLOR_BARO, linewidth=0.8,
                 label="HB (raw selected-input height)")
    set_style(axes[2], "HB [m] (down positive)",
              "Barometer height HB = H0 - baro_alt_meter")

    valid = outputs[0]["output"]["v_baro_valid"]
    axes[3].plot(t_plot, np.where(valid, outputs[0]["output"]["v_baro"], NAN),
                 color=COLOR_BETA001, linewidth=1.0, label="v_baro (diagnostic)")
    set_style(axes[3], "v_baro [m/s]",
              "8-point HB slope: diagnostic only, never used for the velocity update")

    for ax in axes:
        ax.axvline(0.0, color=INK_SECONDARY, linewidth=0.7, linestyle=":")

    axes[-1].set_xlabel("time since vertical ready [s]", color=INK_SECONDARY, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_corrections(path, t, output, title):
    t_plot = t - float(t[0])

    fig, axes = plt.subplots(5, 1, figsize=(12, 11.5), dpi=150, sharex=True)
    fig.patch.set_facecolor(SURFACE)

    axes[0].plot(t_plot, output["hb"], color=COLOR_BARO, linewidth=1.0, label="HB")
    axes[0].plot(t_plot, output["h"], color=COLOR_BETA001, linewidth=1.1, label="h_est")
    set_style(axes[0], "m", "Barometer height and estimated height (raw)")

    axes[1].plot(t_plot, output["v_baro"], color=COLOR_BARO, linewidth=1.0,
                 label="v_baro (diagnostic)")
    axes[1].plot(t_plot, output["vz"], color=COLOR_BETA0, linewidth=1.0, label="vz_est")
    set_style(axes[1], "m/s", "Diagnostic slope v_baro and estimated vz")

    axes[2].plot(t_plot, output["az_pred"], color=COLOR_BETA0, linewidth=0.9,
                 label="AZ_pred (full accel)")
    active = np.isfinite(output["az_pred"]) & (output["az_pred"] != 0.0)
    axes[2].plot(t_plot[active], output["az_pred"][active], color=COLOR_EKF,
                 linewidth=0.9, label="prediction active")
    set_style(axes[2], "m/s^2", "AZ_pred used by the IMU prediction")

    axes[3].plot(t_plot, output["baro_error"], color=COLOR_BARO, linewidth=1.0,
                 label="r = HB - h_pred")
    axes[3].plot(t_plot, output["h_correction"], color=COLOR_BETA0, linewidth=1.0,
                 label="alpha * r")
    set_style(axes[3], "m", "Height error and applied height correction")

    axes[4].plot(t_plot, output["vz_correction"], color=COLOR_EKF, linewidth=1.0,
                 label="beta * r / dt_baro")
    set_style(axes[4], "m/s", "Applied vertical-speed correction (zero when beta = 0)")

    axes[-1].set_xlabel("time since replay start [s]", color=INK_SECONDARY, fontsize=9)
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ulog", type=Path, help="PX4 .ulg file")
    parser.add_argument("--out", type=Path, default=None,
                        help="output directory (default: <ulog stem>_ab_replay)")
    parser.add_argument("--alpha", type=float, default=0.20,
                        help="height correction gain (default: 0.20)")
    parser.add_argument("--betas", default="0.01",
                        help="comma-separated beta values to replay (default: 0.01, "
                             "the selected configuration; use 0,0.01 for the bench comparison)")
    args = parser.parse_args()

    if not args.ulog.is_file():
        raise SystemExit(f"file not found: {args.ulog}")

    betas = [float(item) for item in args.betas.split(",") if item.strip()]
    out_dir = args.out or args.ulog.with_name(args.ulog.stem + "_ab_replay")
    out_dir.mkdir(parents=True, exist_ok=True)

    ulog = ULog(str(args.ulog))
    status = load_status(ulog)
    baro = load_baro(ulog)
    ekf = load_ekf(ulog)

    outputs = []
    reports = []

    for beta in betas:
        output = replay(status, baro, args.alpha, beta)
        aligned = align_heights(output["t_s"], output, ekf)
        report = summarize(output["t_s"], aligned, output, ekf, beta)
        outputs.append({"output": output, "aligned": aligned})
        reports.append(report)

    # Height alignment is shared: use the first replay's reference time.
    base = outputs[0]

    plot_comparison(out_dir / "height_vz_beta_compare.png", base["output"]["t_s"],
                    base["aligned"], outputs, ekf, args.ulog.stem)

    for item in outputs:
        beta = item["output"]["beta"]
        plot_corrections(out_dir / f"diagnostics_beta_{beta:g}.png",
                         item["output"]["t_s"], item["output"],
                         f"{args.ulog.stem}: beta={beta:g}, alpha={args.alpha:g}")

    summary = {
        "log": str(args.ulog),
        "alpha": args.alpha,
        "betas": betas,
        "baro_received": int(len(baro["t_us"])),
        "status_samples": int(len(status["t_us"])),
        "reports": reports,
    }
    (out_dir / "replay_metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=True) + "\n", encoding="utf-8")

    lines = [
        f"log: {args.ulog}",
        f"alpha: {args.alpha:g}",
        f"status samples: {len(status['t_us'])}, baro samples: {len(baro['t_us'])}",
        "",
    ]

    for report in reports:
        lines.append(f"beta = {report['beta']:g}")
        lines.append(f"  vertical ready: +{report['ready_after_start_s']:.3f} s after replay start")
        lines.append(f"  H0: {report['alt_zero_m']:.3f} m, AZ bias: {report['az_bias_m_s2']:.4f} m/s^2")
        lines.append(f"  selected baro samples: {report['selected_samples']}, "
                     f"dt median {report['selected_dt_s']['median'] * 1000:.1f} ms, "
                     f"p95 {report['selected_dt_s']['p95'] * 1000:.1f} ms, "
                     f"8-point span median "
                     f"{report['v_baro_slope_span_s']['median'] * 1000:.1f} ms")
        first = report["first_5s_vz"]
        ekf_first = report["first_5s_ekf_vz"]
        lines.append(f"  first 5 s vz std: custom {first.get('std', NAN):.4f} m/s, "
                     f"EKF2 {ekf_first.get('std', NAN):.4f} m/s")
        quiet = report["quiet_vz"]
        ekf_quiet = report["quiet_ekf_vz"]
        lines.append(f"  quiet-window vz std: custom {quiet.get('std', NAN):.4f} m/s, "
                     f"EKF2 {ekf_quiet.get('std', NAN):.4f} m/s "
                     f"({len(report['quiet_windows'])} windows)")
        lines.append(f"  per-fusion |r| max {report['baro_error']['max_abs_m']:.3f} m, "
                     f"|dh| max {report['height_correction']['max_abs_m']:.3f} m, "
                     f"|dvz| max {report['vz_correction']['max_abs_m_s']:.3f} m/s")
        lines.append(
            f"  global peaks: up custom {report['global_up_peak_m_s']:.3f} m/s @ "
            f"+{report['global_up_peak_t_s']:.2f} s vs EKF2 "
            f"{report['ekf_global_up_peak_m_s']:.3f} m/s @ "
            f"+{report['ekf_global_up_peak_t_s']:.2f} s; down custom "
            f"{report['global_down_peak_m_s']:.3f} m/s @ "
            f"+{report['global_down_peak_t_s']:.2f} s vs EKF2 "
            f"{report['ekf_global_down_peak_m_s']:.3f} m/s @ "
            f"+{report['ekf_global_down_peak_t_s']:.2f} s")
        return_time = report["return_to_zero_time_s"]
        return_text = (f"{return_time:.2f} s" if np.isfinite(return_time)
                       else "not reached (|vz| never < 0.05 m/s for 0.5 s)")
        lines.append(
            f"  after last motion (ends +{report['last_motion_end_s']:.2f} s): "
            f"return-to-zero {return_text}, "
            f"|vz| mean {report['post_motion_vz_mean_abs_m_s']:.4f} m/s, "
            f"height diff {report['post_motion_height_diff_mean_m']:+.3f} m")

        for event in report["motion_events"]:
            settle_txt = ""
            settle_residual = event["vz_mean_abs_1_to_3s_after"]

            if np.isfinite(settle_residual):
                settle_txt = (f"; |vz| 1-3 s after stop {settle_residual:.3f} m/s; "
                              f"height diff {event['height_diff_mean_1_to_3s_after_m']:+.3f} m")

            lines.append(
                f"  motion +{event['start_s']:.2f}..+{event['end_s']:.2f} s: "
                f"up peak custom {event['custom_up_peak_m_s']:.3f} m/s @ "
                f"+{event['custom_up_peak_t_s']:.2f} s vs EKF2 "
                f"{event['ekf_up_peak_m_s']:.3f} m/s @ "
                f"+{event['ekf_up_peak_t_s']:.2f} s; "
                f"down peak custom {event['custom_down_peak_m_s']:.3f} m/s vs EKF2 "
                f"{event['ekf_down_peak_m_s']:.3f} m/s" + settle_txt)

        final = report["final_10s"]
        lines.append(f"  final 10 s: height diff mean {final['height_diff_mean_m']:+.3f} m, "
                     f"max |diff| {final['height_diff_max_abs_m']:.3f} m, "
                     f"custom h std {final['height_std_m']:.3f} m, "
                     f"|vz| mean {final['vz_mean_abs_m_s']:.4f} m/s")
        lines.append("")

    text = "\n".join(lines)
    (out_dir / "replay_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
