#!/usr/bin/env python3
"""
Plot custom estimator diagnostics against EKF2 from a PX4 ULog.

The custom estimator logs custom_estimator_status; EKF2 attitude is logged as
vehicle_attitude and EKF2 height/vertical speed as vehicle_local_position.
Custom and EKF2 series are aligned on their sample timestamps.

The script plots as much valid data as the log contains. It only exits with an
error when the file cannot be read or none of the relevant topics exist. Short
logs, missing readiness transitions and insufficient statistics windows produce
a warning and the available data is still plotted.

Conventions: angles in the log are radians; plots default to degrees (--rad
keeps radians). Height and vertical speed are down positive for both the custom
estimate and EKF2. The custom height, baro HB and EKF2 z are all shifted to
zero using the mean of the same 1 s static segment after vertical-ready, so the
three curves can be compared directly.

Usage:
    python3 Tools/custom_estimator/plot_ulog.py log.ulg
    python3 Tools/custom_estimator/plot_ulog.py log.ulg --out out_dir --compare-after 2
    python3 Tools/custom_estimator/plot_ulog.py log.ulg --rad
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pyulog import ULog


# Categorical slots 1 and 2 from the validated reference palette.
COLOR_CUSTOM = "#2a78d6"
COLOR_EKF = "#eb6834"
COLOR_BARO = "#4a8f5c"
COLOR_AUX = "#8b5cb8"
COLOR_RAW = "#2a78d6"
COLOR_FILT = "#eb6834"
COLOR_ALERT = "#d03b3b"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#d9d8d4"
SURFACE = "#fcfcfb"

NAN = float("nan")


def _dataset(ulog, name):
    try:
        return ulog.get_dataset(name)
    except Exception:  # pylint: disable=broad-except
        return None


def _timestamp_us(dataset, preferred="timestamp_sample"):
    """Return the preferred sample timestamp, falling back to timestamp."""
    if dataset is None:
        return np.array([], dtype=np.int64)

    if preferred in dataset.data:
        timestamp = np.asarray(dataset.data[preferred], dtype=np.int64)

        if np.any(timestamp > 0):
            return timestamp

    if "timestamp" in dataset.data:
        return np.asarray(dataset.data["timestamp"], dtype=np.int64)

    return np.array([], dtype=np.int64)


def _data_length(dataset):
    if dataset is None:
        return 0

    for key in ("timestamp", "timestamp_sample"):
        if key in dataset.data:
            return len(dataset.data[key])

    return 0


def _array(dataset, name, default=NAN):
    """Return a float field, or a default-filled array of the dataset length."""
    length = _data_length(dataset)

    if dataset is not None and name in dataset.data:
        return np.asarray(dataset.data[name], dtype=float)

    return np.full(length, default, dtype=float)


def _bool_array(dataset, name, default=False):
    length = _data_length(dataset)

    if dataset is not None and name in dataset.data:
        return np.asarray(dataset.data[name], dtype=float) > 0.5

    return np.full(length, default, dtype=bool)


def _quaternion(dataset):
    if dataset is None:
        return None

    if not all(f"q[{i}]" in dataset.data for i in range(4)):
        return None

    return np.column_stack([np.asarray(dataset.data[f"q[{i}]"], dtype=float) for i in range(4)])


def _euler_from_quaternion(q):
    """Convert wxyz quaternions to roll, pitch, yaw in radians."""
    q = np.asarray(q, dtype=float)

    if q.size == 0:
        return np.array([]), np.array([]), np.array([])

    norm = np.linalg.norm(q, axis=1)
    norm[norm == 0] = 1.0
    q = q / norm[:, None]
    w, x, y, z = q.T

    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def _align(timestamp, **series):
    """Sort by timestamp, drop duplicate sample times and align every series."""
    timestamp = np.asarray(timestamp, dtype=np.int64)

    if timestamp.size == 0:
        return timestamp, {key: np.asarray(value) for key, value in series.items()}

    order = np.argsort(timestamp, kind="stable")
    timestamp = timestamp[order]
    aligned = {key: np.asarray(value)[order] for key, value in series.items()}
    unique_mask = np.concatenate(([True], np.diff(timestamp) > 0))
    timestamp = timestamp[unique_mask]
    aligned = {key: value[unique_mask] for key, value in aligned.items()}
    return timestamp, aligned


def _interp_masked(x_new, x, y, valid=None, max_gap_s=0.5):
    """Interpolate valid samples only; return NaN where no sample is close."""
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
    left_index = np.clip(index - 1, 0, x.size - 1)
    right_index = np.clip(index, 0, x.size - 1)
    distance = np.minimum(np.abs(x_new - x[left_index]), np.abs(x_new - x[right_index]))
    out[distance > max_gap_s] = NAN
    return out


def _first_time(timestamp, flag):
    index = np.flatnonzero(np.asarray(flag, dtype=bool))

    if index.size == 0:
        return None

    return float(timestamp[index[0]])


def _elevation_times(timestamp, flag):
    """Rising edges of a boolean flag."""
    flag = np.asarray(flag, dtype=bool)

    if flag.size == 0:
        return np.array([], dtype=float)

    previous = np.concatenate(([False], flag[:-1]))
    return np.asarray(timestamp, dtype=float)[flag & ~previous]


def _unique_by_time(timestamp_us, *series):
    """Keep the first sample for each distinct barometer timestamp."""
    timestamp_us = np.asarray(timestamp_us, dtype=np.int64)
    valid = timestamp_us > 0

    if not np.any(valid):
        return np.array([], dtype=np.int64), *[np.array([], dtype=float) for _ in series]

    timestamp_us = timestamp_us[valid]
    series = [np.asarray(item, dtype=float)[valid] for item in series]
    order = np.argsort(timestamp_us, kind="stable")
    timestamp_us = timestamp_us[order]
    series = [item[order] for item in series]
    unique_mask = np.concatenate(([True], np.diff(timestamp_us) > 0))
    return timestamp_us[unique_mask], *[item[unique_mask] for item in series]


def _set_style(ax, ylabel, title=None):
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    ax.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=9)

    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left")


def _legend(ax):
    handles, labels = ax.get_legend_handles_labels()

    if not handles:
        return

    legend = ax.legend(loc="upper right", frameon=False, fontsize=8)

    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)


def _label_end(ax, x, y, text):
    """Direct label in neutral ink; the colored line carries identity."""
    finite = np.isfinite(x) & np.isfinite(y)

    if not np.any(finite):
        return

    ax.annotate(text, xy=(x[finite][-1], y[finite][-1]), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=8, color=INK_SECONDARY, annotation_clip=True)


def _angle_scale(use_radians):
    if use_radians:
        return 1.0, "rad"

    return 180.0 / math.pi, "deg"


def _finite(values):
    values = np.asarray(values, dtype=float)
    return values[np.isfinite(values)]


def _stats_line(label, custom, ekf, unit, mask):
    mask = np.asarray(mask, dtype=bool) & np.isfinite(custom) & np.isfinite(ekf)
    count = int(np.count_nonzero(mask))

    if count < 2:
        return f"{label}: insufficient overlapping samples ({count})"

    diff = custom[mask] - ekf[mask]
    return (f"{label}: RMS {np.sqrt(np.nanmean(diff ** 2)):.3f} {unit}, "
            f"max |diff| {np.nanmax(np.abs(diff)):.3f} {unit}, samples {count}")


def _save(fig, path, lines):
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    lines.append(f"wrote {path}")


def _plot_comparison(path, t, custom, ekf, custom_label, ekf_label, ylabel, title, unit, extra=None,
                     lines=None):
    """One custom-vs-EKF2 figure; extra is an optional (label, series, color, style) tuple."""
    lines = [] if lines is None else lines
    has_custom = np.any(np.isfinite(custom))
    has_ekf = np.any(np.isfinite(ekf))
    has_extra = extra is not None and np.any(np.isfinite(extra[1]))

    if not (has_custom or has_ekf or has_extra):
        print(f"skipped {path.name}: no finite data")
        return

    fig, ax = plt.subplots(figsize=(11, 3.8), dpi=150)
    fig.patch.set_facecolor(SURFACE)

    if has_custom:
        ax.plot(t, custom, color=COLOR_CUSTOM, linewidth=1.8, label=custom_label)
        _label_end(ax, t, custom, custom_label)

    if has_ekf:
        ax.plot(t, ekf, color=COLOR_EKF, linewidth=1.6, linestyle="--", label=ekf_label)
        _label_end(ax, t, ekf, ekf_label)

    if has_extra:
        label, series, color, style = extra
        ax.plot(t, series, color=color, linewidth=1.2, linestyle=style, label=label)

    _set_style(ax, ylabel, title)
    ax.set_xlabel("time since reference [s]", color=INK_SECONDARY, fontsize=9)
    _legend(ax)
    _save(fig, path, lines)


def load_and_align(ulog):
    """Extract and align custom and EKF2 datasets."""
    custom = _dataset(ulog, "custom_estimator_status")
    attitude_ekf = _dataset(ulog, "vehicle_attitude")
    local_ekf = _dataset(ulog, "vehicle_local_position")

    if custom is None and attitude_ekf is None and local_ekf is None:
        raise SystemExit("none of custom_estimator_status, vehicle_attitude or "
                         "vehicle_local_position were found in the log.")

    # --- custom status -----------------------------------------------------
    t_custom_us = _timestamp_us(custom)
    q_custom = _quaternion(custom)

    if q_custom is not None:
        roll_c, pitch_c, yaw_c = _euler_from_quaternion(q_custom)
    else:
        roll_c = _array(custom, "roll")
        pitch_c = _array(custom, "pitch")
        yaw_c = _array(custom, "yaw")

    if custom is not None and "yaw_unwrapped" in custom.data:
        yaw_c_rel = _array(custom, "yaw_unwrapped")
    else:
        yaw_c_rel = np.unwrap(yaw_c) if yaw_c.size else yaw_c

    attitude_ready = _bool_array(custom, "attitude_ready")

    if custom is not None and "attitude_ready" not in custom.data and "ready" in custom.data:
        attitude_ready = _bool_array(custom, "ready")

    t_custom_us, custom_series = _align(
        t_custom_us,
        roll=roll_c,
        pitch=pitch_c,
        yaw=yaw_c,
        yaw_unwrapped=yaw_c_rel,
        attitude_ready=attitude_ready,
        static_conditions=_bool_array(custom, "static_conditions"),
        dt_us=_array(custom, "dt_us"),
        accel_ts_us=_array(custom, "timestamp_sample_accel"),
        baro_ts_us=_array(custom, "timestamp_sample_baro"),
        az_raw=_array(custom, "az_raw_m_s2"),
        az_bias=_array(custom, "az_bias_m_s2"),
        az_debias=_array(custom, "az_debias_m_s2"),
        az_pred=_array(custom, "az_pred_m_s2"),
        alpha=_array(custom, "alpha"),
        beta=_array(custom, "beta"),
        baro_height_error=_array(custom, "baro_height_error_m"),
        height_correction=_array(custom, "height_correction_m"),
        vz_correction=_array(custom, "vz_correction_m_s"),
        # Legacy 4 Hz-gate diagnostics: present only in old logs, harmless if missing.
        baro_rate_limited_count=_array(custom, "baro_rate_limited_count"),
        baro_skip_rate=_bool_array(custom, "baro_skip_rate"),
        az_bias_ready=_bool_array(custom, "az_bias_ready"),
        az_bias_samples=_array(custom, "az_bias_samples"),
        az_bias_window_s=_array(custom, "az_bias_window_s"),
        baro_alt=_array(custom, "baro_alt_meter"),
        baro_alt_zero=_array(custom, "baro_alt_zero_m"),
        baro_height=_array(custom, "baro_height_m"),
        baro_vz=_array(custom, "baro_vz_m_s"),
        baro_slope_span_s=_array(custom, "baro_slope_span_s"),
        baro_vz_valid=_bool_array(custom, "baro_vz_valid"),
        baro_dt_s=_array(custom, "baro_dt_s"),
        baro_received_count=_array(custom, "baro_received_count"),
        baro_update_count=_array(custom, "baro_update_count"),
        baro_invalid_count=_array(custom, "baro_invalid_count"),
        baro_duplicate_count=_array(custom, "baro_duplicate_count"),
        baro_zero_reset_count=_array(custom, "baro_zero_reset_count"),
        baro_interrupt_count=_array(custom, "baro_interrupt_count"),
        baro_interrupted=_bool_array(custom, "baro_interrupted"),
        baro_zero_ready=_bool_array(custom, "baro_zero_ready"),
        baro_stale=_bool_array(custom, "baro_stale"),
        ready_stage=_array(custom, "ready_stage"),
        height_fused=_array(custom, "height_m"),
        h_out=_array(custom, "h_out"),
        hout_d=_array(custom, "hout_d"),
        height=(_array(custom, "h_out")
                if custom is not None and "h_out" in custom.data
                and np.any(np.isfinite(_array(custom, "h_out")))
                else _array(custom, "height_m")),
        vz=_array(custom, "vz_m_s"),
        vertical_ready=_bool_array(custom, "vertical_ready"),
        vertical_valid=_bool_array(custom, "vertical_valid"),
        vertical_skip_count=_array(custom, "vertical_skip_count"),
        vertical_skip_dt_count=_array(custom, "vertical_skip_dt_count"),
        vertical_skip_stale_count=_array(custom, "vertical_skip_stale_count"),
        vertical_skip_not_ready_count=_array(custom, "vertical_skip_not_ready_count"),
        imu_accel_device_id=_array(custom, "imu_accel_device_id"),
        imu_gyro_device_id=_array(custom, "imu_gyro_device_id"),
        baro_device_id=_array(custom, "baro_device_id"),
        baro_calibration_count=_array(custom, "baro_calibration_count"),
    )

    # --- EKF2 attitude -----------------------------------------------------
    t_att_ekf_us = _timestamp_us(attitude_ekf)
    q_ekf = _quaternion(attitude_ekf)

    if q_ekf is not None and q_ekf.size:
        roll_e, pitch_e, yaw_e = _euler_from_quaternion(q_ekf)
    else:
        roll_e = _array(attitude_ekf, "roll")
        pitch_e = _array(attitude_ekf, "pitch")
        yaw_e = _array(attitude_ekf, "yaw")

    t_att_ekf_us, ekf_attitude = _align(
        t_att_ekf_us,
        roll=roll_e,
        pitch=pitch_e,
        yaw=yaw_e,
        reset_counter=_array(attitude_ekf, "quat_reset_counter"),
    )

    # --- EKF2 local position ----------------------------------------------
    t_loc_ekf_us = _timestamp_us(local_ekf)
    t_loc_ekf_us, ekf_local = _align(
        t_loc_ekf_us,
        z=_array(local_ekf, "z"),
        vz=_array(local_ekf, "vz"),
        z_valid=_bool_array(local_ekf, "z_valid"),
        v_z_valid=_bool_array(local_ekf, "v_z_valid"),
        z_reset_counter=_array(local_ekf, "z_reset_counter"),
        vz_reset_counter=_array(local_ekf, "vz_reset_counter"),
    )

    return {
        "custom_dataset": custom,
        "attitude_ekf": attitude_ekf,
        "local_ekf": local_ekf,
        "t_custom_us": t_custom_us,
        "custom": custom_series,
        "t_att_ekf": t_att_ekf_us.astype(float) * 1e-6,
        "ekf_attitude": ekf_attitude,
        "t_loc_ekf": t_loc_ekf_us.astype(float) * 1e-6,
        "ekf_local": ekf_local,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ulog", type=Path, help="PX4 .ulg file")
    parser.add_argument("--out", type=Path, default=None,
                        help="output directory (default: <ulog stem>_custom_estimator)")
    parser.add_argument("--rad", action="store_true",
                        help="plot angles in radians instead of degrees")
    parser.add_argument("--compare-after", type=float, default=2.0,
                        help="seconds after the reference time used for difference statistics "
                             "(default: 2; short logs fall back to the available window)")
    parser.add_argument("--align", action="store_true",
                        help="subtract the initial EKF2-custom roll/pitch offset before stats/plots")
    parser.add_argument("--no-inputs", action="store_true",
                        help="skip the vertical input and fusion diagnostic figures")
    args = parser.parse_args()

    if not args.ulog.is_file():
        raise SystemExit(f"file not found: {args.ulog}")

    out_dir = args.out or args.ulog.with_name(args.ulog.stem + "_custom_estimator")
    out_dir.mkdir(parents=True, exist_ok=True)

    ulog = ULog(str(args.ulog))
    data = load_and_align(ulog)

    custom = data["custom"]
    t_custom = data["t_custom_us"].astype(float) * 1e-6
    ekf_attitude = data["ekf_attitude"]
    ekf_local = data["ekf_local"]

    summary = [f"log: {args.ulog}", f"custom_estimator_status samples: {len(t_custom)}"]
    warnings = []

    if data["custom_dataset"] is None:
        warnings.append("custom_estimator_status dataset not found; only EKF2 curves are available")

    # --- readiness ----------------------------------------------------------
    att_ready = custom["attitude_ready"]
    vert_ready = custom["vertical_ready"]
    vert_valid = custom["vertical_valid"]
    baro_zero_ready = custom["baro_zero_ready"]
    az_bias_ready = custom["az_bias_ready"]

    t0_att = _first_time(t_custom, att_ready)

    if t0_att is None:
        t0_att = float(t_custom[0]) if t_custom.size else (
            float(data["t_att_ekf"][0]) if data["t_att_ekf"].size else 0.0)
        warnings.append("custom attitude never reported ready; using the first sample as reference")

    t0_vert = _first_time(t_custom, vert_ready)

    if t0_vert is None:
        t0_vert = float(t_custom[0]) if t_custom.size else (
            float(data["t_loc_ekf"][0]) if data["t_loc_ekf"].size else 0.0)
        warnings.append("custom vertical estimate never reported ready; using the first sample as reference")

    origin = float(t_custom[0]) if t_custom.size else min(
        [item for item in (t0_att, t0_vert) if np.isfinite(item)] or [0.0])

    if t_custom.size:
        summary.append(f"custom sample time range: {t_custom[0]:.3f} .. {t_custom[-1]:.3f} s "
                       f"({t_custom[-1] - t_custom[0]:.3f} s)")
    summary.append(f"EKF2 vehicle_attitude samples: {len(data['t_att_ekf'])}")
    summary.append(f"EKF2 vehicle_local_position samples: {len(data['t_loc_ekf'])}")

    for label, flag in (("attitude", att_ready), ("AZ bias", az_bias_ready),
                        ("baro zero", baro_zero_ready), ("vertical", vert_ready)):
        when = _first_time(t_custom, flag)
        summary.append(f"{label} ready: {'yes at +%.3f s' % (when - origin) if when is not None else 'never'}")

    if custom["baro_interrupted"].size:
        interrupt_times = _elevation_times(t_custom, custom["baro_interrupted"])
        interrupt_count = int(np.nanmax(custom["baro_interrupt_count"])) if custom["baro_interrupt_count"].size else 0
        summary.append(f"baro interruptions: {interrupt_count} events"
                       + (" at " + ", ".join(f"+{item - origin:.2f} s" for item in interrupt_times)
                          if interrupt_times.size else ""))

    if custom["baro_stale"].size:
        stale_times = _elevation_times(t_custom, custom["baro_stale"])
        summary.append("baro stale transitions: " + (
            ", ".join(f"+{item - origin:.2f} s" for item in stale_times) if stale_times.size else "none"))

    device_lines = []
    for key, label in (("imu_accel_device_id", "accel device"),
                       ("imu_gyro_device_id", "gyro device"),
                       ("baro_device_id", "baro device")):
        values = _finite(custom[key])
        device_lines.append(f"{label}: {int(values[-1]) if values.size else 'n/a'}")

    calibration = _finite(custom["baro_calibration_count"])
    device_lines.append(f"baro calibration count: {int(calibration[-1]) if calibration.size else 'n/a'}")
    summary.append("devices: " + "  ".join(device_lines))

    baro_counts = []
    for key, label in (("baro_received_count", "received"),
                       ("baro_update_count", "fused"),
                       ("baro_rate_limited_count", "4Hz-gated"),
                       ("baro_invalid_count", "invalid"),
                       ("baro_duplicate_count", "duplicate"),
                       ("baro_zero_reset_count", "zero resets")):
        values = _finite(custom[key])
        if key == "baro_rate_limited_count" and not values.size:
            continue

        baro_counts.append(f"{label} {int(values[-1]) if values.size else 0}")

    summary.append("baro samples: " + ", ".join(baro_counts))

    slope_span = _finite(custom["baro_slope_span_s"])

    if slope_span.size:
        summary.append(f"8-point slope window span: median {np.nanmedian(slope_span) * 1000.0:.1f} ms, "
                       f"range {np.nanmin(slope_span) * 1000.0:.1f}..{np.nanmax(slope_span) * 1000.0:.1f} ms")

    baro_dt = _finite(custom["baro_dt_s"])

    if baro_dt.size:
        summary.append(f"baro selected dt: median {np.nanmedian(baro_dt) * 1000.0:.1f} ms, "
                       f"p95 {np.nanpercentile(baro_dt, 95) * 1000.0:.1f} ms")

    az_bias = _finite(custom["az_bias"])
    altitude_zero = _finite(custom["baro_alt_zero"])

    if az_bias.size:
        summary.append(f"AZ bias: {az_bias[-1]:.4f} m/s^2")

    if altitude_zero.size:
        summary.append(f"H0 (static baro_alt_meter mean): {altitude_zero[-1]:.3f} m")

    vertical_skips = _finite(custom["vertical_skip_count"])

    if vertical_skips.size:
        summary.append(
            f"vertical skips: total {int(vertical_skips[-1])}, "
            f"dt {int(_finite(custom['vertical_skip_dt_count'])[-1]) if _finite(custom['vertical_skip_dt_count']).size else 0}, "
            f"stale {int(_finite(custom['vertical_skip_stale_count'])[-1]) if _finite(custom['vertical_skip_stale_count']).size else 0}, "
            f"not ready {int(_finite(custom['vertical_skip_not_ready_count'])[-1]) if _finite(custom['vertical_skip_not_ready_count']).size else 0}")

    scale, unit = _angle_scale(args.rad)

    # =====================================================================
    # Attitude comparison
    # =====================================================================
    ekf_t_att = data["t_att_ekf"]

    if t_custom.size:
        t_att = t_custom - t0_att
        roll_e_interp = _interp_masked(t_custom, ekf_t_att, ekf_attitude["roll"]) * scale
        pitch_e_interp = _interp_masked(t_custom, ekf_t_att, ekf_attitude["pitch"]) * scale

        if args.align:
            # Clamp the alignment time to the available log so short logs do not turn
            # the whole custom series into NaN.
            align_time = min(t0_att + args.compare_after, float(t_att[-1] + t0_att)) if t_att.size else t0_att
            align_time = max(align_time, t0_att)
            align_roll = float(_interp_masked([align_time], ekf_t_att,
                                              ekf_attitude["roll"])[0]
                               - _interp_masked([align_time], t_custom, custom["roll"])[0])
            align_pitch = float(_interp_masked([align_time], ekf_t_att,
                                               ekf_attitude["pitch"])[0]
                                - _interp_masked([align_time], t_custom, custom["pitch"])[0])

            if not np.isfinite(align_roll):
                align_roll = 0.0

            if not np.isfinite(align_pitch):
                align_pitch = 0.0
            roll_c_plot = custom["roll"] * scale - align_roll * scale
            pitch_c_plot = custom["pitch"] * scale - align_pitch * scale
            summary.append(f"--align applied: roll {align_roll * scale:.3f} {unit}, "
                           f"pitch {align_pitch * scale:.3f} {unit}")
        else:
            roll_c_plot = custom["roll"] * scale
            pitch_c_plot = custom["pitch"] * scale

        roll_c_plot = np.where(att_ready, roll_c_plot, NAN)
        pitch_c_plot = np.where(att_ready, pitch_c_plot, NAN)
        roll_e_interp = np.where(att_ready, roll_e_interp, NAN)
        pitch_e_interp = np.where(att_ready, pitch_e_interp, NAN)

    else:
        # No custom samples: still plot EKF2 so the log is not discarded.
        t_att = ekf_t_att - t0_att
        roll_c_plot = np.full(t_att.shape, NAN)
        pitch_c_plot = np.full(t_att.shape, NAN)
        roll_e_interp = ekf_attitude["roll"] * scale
        pitch_e_interp = ekf_attitude["pitch"] * scale

    duration_att = float(t_att[-1] - t_att[0]) if t_att.size else 0.0
    stats_start = args.compare_after

    if duration_att <= stats_start:
        warnings.append(f"attitude log window {duration_att:.2f} s is shorter than --compare-after "
                        f"{stats_start:.2f} s; using the whole window")
        stats_start = 0.0

    att_mask = t_att >= stats_start

    if not np.any(att_mask):
        warnings.append("attitude statistics window has no samples")

    summary.append("attitude reference: +%.3f s (t0=%.3f s)" % (t0_att - origin, t0_att))
    summary.append(_stats_line("roll diff (custom - EKF2)", roll_c_plot, roll_e_interp, unit, att_mask))
    summary.append(_stats_line("pitch diff (custom - EKF2)", pitch_c_plot, pitch_e_interp, unit, att_mask))

    _plot_comparison(out_dir / "roll_custom_vs_ekf2.png", t_att, roll_c_plot, roll_e_interp,
                     "custom Mahony", "EKF2", f"roll [{unit}]",
                     f"Roll: custom Mahony vs EKF2 ({unit})", unit)
    _plot_comparison(out_dir / "pitch_custom_vs_ekf2.png", t_att, pitch_c_plot, pitch_e_interp,
                     "custom Mahony", "EKF2", f"pitch [{unit}]",
                     f"Pitch: custom Mahony vs EKF2 ({unit})", unit)

    # =====================================================================
    # Vertical comparison
    # =====================================================================
    t_vert_us = np.asarray(custom["accel_ts_us"], dtype=float)

    if (not np.any(np.isfinite(t_vert_us) & (t_vert_us > 0))
            or (t_vert_us.size > 1 and np.any(np.diff(t_vert_us) <= 0))):
        t_vert_us = data["t_custom_us"].astype(float)

    t_vert = t_vert_us * 1e-6
    t_loc = data["t_loc_ekf"]
    vz_ref_note = ""

    if t_custom.size:
        vertical_mask = vert_valid & np.isfinite(custom["height"]) & np.isfinite(custom["vz"])
        t_vert_plot = t_vert - t0_vert

        # Deduplicated barometer intermediates.
        baro_t_us, baro_h, baro_vz = _unique_by_time(
            custom["baro_ts_us"], custom["baro_height"], custom["baro_vz"])
        baro_ok = _unique_by_time(
            custom["baro_ts_us"], custom["baro_vz_valid"].astype(float))[1].astype(bool) \
            if baro_t_us.size else np.zeros(0, dtype=bool)
        baro_zero_ok = _unique_by_time(
            custom["baro_ts_us"], custom["baro_zero_ready"].astype(float))[1].astype(bool) \
            if baro_t_us.size else np.zeros(0, dtype=bool)
        baro_t = baro_t_us.astype(float) * 1e-6
        baro_h_interp = _interp_masked(t_vert, baro_t, baro_h, max_gap_s=1.0)
        baro_vz_interp = _interp_masked(t_vert, baro_t, np.where(baro_ok, baro_vz, NAN),
                                        max_gap_s=1.0)
        z_interp = _interp_masked(t_vert, t_loc, ekf_local["z"], ekf_local["z_valid"])
        vz_e = _interp_masked(t_vert, t_loc, ekf_local["vz"], ekf_local["v_z_valid"])

        # One common static segment zeroes the custom height, baro HB and EKF2 z,
        # so all three curves are compared against the same reference data.
        align_end = min(t0_vert + 1.0, float(t_vert[-1]))
        static_window = (t_vert >= t0_vert) & (t_vert <= align_end)

        def _static_mean(values):
            selected = np.asarray(values, dtype=float)[static_window]
            selected = selected[np.isfinite(selected)]
            return float(np.mean(selected)) if selected.size else NAN

        h_ref = _static_mean(custom["height"])
        baro_zero_h = _static_mean(baro_h_interp)
        z_ref = _static_mean(z_interp)

        if not np.isfinite(h_ref):
            h_ref = 0.0

        if not np.isfinite(baro_zero_h):
            baro_zero_h = 0.0

        if not np.isfinite(z_ref):
            valid_z = _finite(ekf_local["z"][ekf_local["z_valid"]])
            z_ref = float(valid_z[0]) if valid_z.size else 0.0
            warnings.append("EKF2 z had no valid sample in the static alignment window; "
                            "using its first valid sample")

        vz_ref_note = ("height zero aligned on the static segment "
                       f"+0.0..+{align_end - t0_vert:.1f} s after vertical ready")

        height_c = np.where(vertical_mask, custom["height"] - h_ref, NAN)
        height_fused_c = np.where(vertical_mask, custom["height_fused"] - h_ref, NAN)
        vz_c = np.where(vertical_mask, custom["vz"], NAN)
        z_e = z_interp - z_ref
        baro_h_on_vert = baro_h_interp - baro_zero_h
        baro_vz_on_vert = baro_vz_interp

    else:
        # No custom samples: plot EKF2 local position on its own time base.
        t_vert = t_loc
        t_vert_plot = t_loc - t0_vert
        vertical_mask = np.zeros(t_vert.shape, dtype=bool)
        h_ref = 0.0
        valid_z = _finite(ekf_local["z"][ekf_local["z_valid"]])
        z_ref = float(valid_z[0]) if valid_z.size else 0.0
        height_c = np.full(t_vert.shape, NAN)
        height_fused_c = np.full(t_vert.shape, NAN)
        vz_c = np.full(t_vert.shape, NAN)
        z_e = np.where(ekf_local["z_valid"], ekf_local["z"] - z_ref, NAN)
        vz_e = np.where(ekf_local["v_z_valid"], ekf_local["vz"], NAN)
        baro_t = np.array([])
        baro_ok = np.zeros(0, dtype=bool)
        baro_h = np.array([])
        baro_vz = np.array([])
        baro_zero_h = 0.0
        baro_h_on_vert = np.full(t_vert.shape, NAN)
        baro_vz_on_vert = np.full(t_vert.shape, NAN)

    duration_vert = float(t_vert_plot[-1] - t_vert_plot[0]) if t_vert_plot.size else 0.0
    vert_stats_start = args.compare_after

    if duration_vert <= vert_stats_start:
        warnings.append(f"vertical log window {duration_vert:.2f} s is shorter than --compare-after "
                        f"{vert_stats_start:.2f} s; using the whole window")
        vert_stats_start = 0.0

    vert_mask = t_vert_plot >= vert_stats_start

    if not np.any(vert_mask):
        warnings.append("vertical statistics window has no samples")

    summary.append("vertical reference: +%.3f s (t0=%.3f s)" % (t0_vert - origin, t0_vert))

    if vz_ref_note:
        summary.append(vz_ref_note)

    summary.append(_stats_line("height diff (custom - EKF2)", height_c, z_e, "m", vert_mask))
    summary.append(_stats_line("h_out - h_fused", height_c, height_fused_c, "m", vert_mask))
    summary.append(_stats_line("vz diff (custom - EKF2)", vz_c, vz_e, "m/s", vert_mask))

    # Static stability over the first five seconds after vertical ready.
    static_end = t0_vert + 5.0
    static_mask = (t_vert >= t0_vert) & (t_vert <= static_end) & vertical_mask
    static_count = int(np.count_nonzero(static_mask))

    if static_count >= 2:
        h_static = height_c[static_mask]
        vz_static = vz_c[static_mask]
        summary.append(
            f"first 5 s after vertical ready: h mean {np.nanmean(h_static):.3f} m, "
            f"std {np.nanstd(h_static):.3f} m, range {np.nanmax(h_static) - np.nanmin(h_static):.3f} m; "
            f"vz mean {np.nanmean(vz_static):.3f} m/s, std {np.nanstd(vz_static):.3f} m/s")
    else:
        summary.append(f"first 5 s after vertical ready: insufficient samples ({static_count})")

    has_h_out = np.any(np.isfinite(custom["h_out"]))
    height_extra = (("h_fused (internal)", height_fused_c, COLOR_BARO, ":")
                    if has_h_out else ("baro HB", baro_h_on_vert, COLOR_BARO, ":"))
    _plot_comparison(
        out_dir / "height_custom_vs_ekf2.png", t_vert_plot, height_c, z_e,
        "custom h_out", "EKF2 z", "height [m] (down positive)",
        "Height: published h_out vs EKF2 z (both zeroed at static reference)", "m",
        extra=height_extra)
    _plot_comparison(
        out_dir / "vz_custom_vs_ekf2.png", t_vert_plot, vz_c, vz_e,
        "custom vz", "EKF2 vz", "vz [m/s] (down positive)",
        "Vertical speed: custom vs EKF2 vz", "m/s",
        extra=("v_baro", baro_vz_on_vert, COLOR_BARO, ":"))

    # =====================================================================
    # Diagnostics
    # =====================================================================
    if not args.no_inputs and t_custom.size:
        # Vertical inputs: acceleration, altitude, HB, diagnostic slope.
        vfig, vaxes = plt.subplots(4, 1, figsize=(11, 10.0), dpi=150, sharex=True)
        vfig.patch.set_facecolor(SURFACE)

        vaxes[0].plot(t_vert_plot, custom["az_raw"], color=COLOR_RAW, linewidth=1.0,
                      label="AZ raw")
        vaxes[0].plot(t_vert_plot, custom["az_debias"], color=COLOR_FILT, linewidth=1.0,
                      label="AZ debias")
        vaxes[0].plot(t_vert_plot, custom["az_pred"], color=COLOR_AUX, linewidth=1.4,
                      label="AZ_pred (used)")
        _set_style(vaxes[0], "m/s^2", "Vertical acceleration (down positive), full scale")
        _legend(vaxes[0])

        altitude_plot = np.where(custom["baro_update_count"] > 0, custom["baro_alt"], NAN)
        vaxes[1].plot(t_vert_plot, altitude_plot, color=COLOR_RAW, linewidth=1.0,
                      label="baro_alt_meter")
        vaxes[1].plot(t_vert_plot, np.where(baro_zero_ready, custom["baro_alt_zero"], NAN),
                      color=COLOR_BARO, linewidth=1.2, label="H0")
        _set_style(vaxes[1], "m", "vehicle_air_data.baro_alt_meter (PX4 compensated)")
        _legend(vaxes[1])

        if baro_t.size:
            vaxes[2].plot(baro_t - t0_vert, np.where(baro_zero_ok, baro_h - baro_zero_h, NAN),
                          color=COLOR_BARO, linewidth=1.2, label="HB")
        _set_style(vaxes[2], "m", "Barometer height HB = H0 - baro_alt_meter (down positive)")
        _legend(vaxes[2])

        if baro_t.size:
            vaxes[3].plot(baro_t - t0_vert, np.where(baro_ok, baro_vz, NAN),
                          color=COLOR_AUX, linewidth=1.1, label="v_baro (diagnostic)")
        _set_style(vaxes[3], "m/s", "8-point HB slope: diagnostic only (not used for vz)")
        vaxes[3].set_xlabel("time since vertical reference [s]", color=INK_SECONDARY, fontsize=9)
        _legend(vaxes[3])

        vfig.tight_layout()
        vfig.savefig(out_dir / "vertical_inputs.png", facecolor=SURFACE)
        plt.close(vfig)
        print(f"wrote {out_dir / 'vertical_inputs.png'}")

        # Fusion corrections and readiness.
        ffig, faxes = plt.subplots(4, 1, figsize=(11, 10.0), dpi=150, sharex=True)
        ffig.patch.set_facecolor(SURFACE)

        faxes[0].plot(t_vert_plot, custom["baro_height_error"], color=COLOR_BARO,
                      linewidth=1.0, label="r = HB - h_pred")
        faxes[0].plot(t_vert_plot, custom["height_correction"], color=COLOR_CUSTOM,
                      linewidth=1.0, label="alpha * r")
        _set_style(faxes[0], "m", "Height error and applied height correction")
        _legend(faxes[0])

        faxes[1].plot(t_vert_plot, custom["vz_correction"], color=COLOR_EKF,
                      linewidth=1.0, label="beta * r / dt_baro")
        _set_style(faxes[1], "m/s", "Applied vertical-speed correction (zero when beta = 0)")
        _legend(faxes[1])

        faxes[2].step(t_vert_plot, custom["ready_stage"], where="post", color=COLOR_CUSTOM,
                      linewidth=1.6, label="ready stage (0..4)")
        faxes[2].step(t_vert_plot, custom["az_bias_ready"].astype(float), where="post",
                      color=COLOR_AUX, linewidth=1.0, linestyle="--", label="AZ bias ready")
        faxes[2].step(t_vert_plot, baro_zero_ready.astype(float), where="post",
                      color=COLOR_BARO, linewidth=1.0, linestyle="--", label="baro zero ready")
        faxes[2].step(t_vert_plot, vert_valid.astype(float), where="post",
                      color=COLOR_EKF, linewidth=1.2, linestyle="--", label="vertical valid")
        faxes[2].set_ylim(-0.4, 4.4)
        _set_style(faxes[2], "stage / flags", "Readiness ladder and validity")
        _legend(faxes[2])

        faxes[3].plot(t_vert_plot, custom["baro_dt_s"] * 1000.0, color=COLOR_BARO,
                      linewidth=1.0, label="selected baro dt")
        faxes[3].plot(t_vert_plot, custom["dt_us"] / 1e3, color=COLOR_RAW,
                      linewidth=0.8, alpha=0.7, label="IMU dt")
        _set_style(faxes[3], "ms", "Selected barometer interval vs IMU interval")
        faxes[3].set_xlabel("time since vertical reference [s]", color=INK_SECONDARY, fontsize=9)
        _legend(faxes[3])

        ffig.tight_layout()
        ffig.savefig(out_dir / "vertical_fusion.png", facecolor=SURFACE)
        plt.close(ffig)
        print(f"wrote {out_dir / 'vertical_fusion.png'}")

    # --- EKF2 reset notes ---------------------------------------------------
    for label, counter in (("vehicle_attitude quat", ekf_attitude["reset_counter"]),
                           ("vehicle_local_position z", ekf_local["z_reset_counter"]),
                           ("vehicle_local_position vz", ekf_local["vz_reset_counter"])):
        values = _finite(counter)
        unique = np.unique(values) if values.size else np.array([])

        if unique.size > 1:
            summary.append(f"note: {label} reset counter changed: {', '.join(str(int(v)) for v in unique)}")

    summary.append("note: height and vz are down positive; EKF2 z/vz are masked by z_valid/v_z_valid.")

    if warnings:
        summary.append("")
        summary.append("WARNINGS:")
        summary.extend(f"- {item}" for item in warnings)

    summary_text = "\n".join(summary)
    (out_dir / "summary.txt").write_text(summary_text + "\n", encoding="utf-8")
    print(summary_text)
    print(f"\nwrote plots and summary to {out_dir}")


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(0)
