#!/usr/bin/env python3
"""
Verify that the custom estimator and EKF2 consume the same vehicle_air_data
barometer samples.

Reads a PX4 ULog and reports:

  * vehicle_air_data publish rate and device/calibration identity;
  * custom_estimator_status fusion timestamps, count, rate, and whether every
    fused timestamp exists in vehicle_air_data with the same altitude;
  * EKF2 air-data consumption from ekf2_timestamps (the absolute timestamp is
    timestamp + vehicle_air_data_timestamp_rel * 100 us) and the
    estimator_status_flags.cs_baro_hgt / estimator_status.baro_device_id state;
  * custom height/vz vs EKF2 vehicle_local_position.z/vz summary.

Historical 4 Hz logs are accepted: missing EKF2 diagnostic topics are reported
as "not logged" instead of failing.  Run after recording the 20 Hz bench log:

    python3 Tools/custom_estimator/check_baro_shared_input.py log.ulg \
        --out build/custom_estimator_baro_check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pyulog import ULog

RELATIVE_TIMESTAMP_INVALID = 32767


def _dataset(ulog, name):
    try:
        return ulog.get_dataset(name)
    except Exception:  # pylint: disable=broad-except
        return None


def _unique_sorted(t_us, *series):
    t_us = np.asarray(t_us, dtype=np.int64)
    order = np.argsort(t_us, kind="stable")
    t_us = t_us[order]
    series = [np.asarray(item)[order] for item in series]
    unique = np.concatenate(([True], np.diff(t_us) > 0))
    return t_us[unique], *[item[unique] for item in series]


def _rate_stats(t_us):
    t_us = np.asarray(t_us, dtype=np.int64)
    if t_us.size < 2:
        return {"count": int(t_us.size), "median_dt_ms": None,
                "p95_dt_ms": None, "rate_hz": None}
    dt = np.diff(t_us) * 1e-6
    span = (t_us[-1] - t_us[0]) * 1e-6
    return {
        "count": int(t_us.size),
        "median_dt_ms": float(np.median(dt) * 1000.0),
        "p95_dt_ms": float(np.percentile(dt, 95) * 1000.0),
        "rate_hz": float((t_us.size - 1) / span) if span > 0 else None,
    }


def _match_timestamps(candidate, reference, tolerance_us=100):
    candidate = np.asarray(candidate, dtype=np.int64)
    reference = np.asarray(reference, dtype=np.int64)
    if candidate.size == 0 or reference.size == 0:
        return 0, 0, np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    idx = np.searchsorted(reference, candidate)
    left = np.clip(idx - 1, 0, reference.size - 1)
    right = np.clip(idx, 0, reference.size - 1)
    choose_left = np.abs(candidate - reference[left]) <= np.abs(candidate - reference[right])
    nearest = np.where(choose_left, reference[left], reference[right])
    distance = np.abs(candidate - nearest)
    good = distance <= tolerance_us
    return int(np.sum(good)), int(candidate.size), candidate[good], nearest[good]


def _load_air_data(ulog):
    dataset = _dataset(ulog, "vehicle_air_data")
    if dataset is None:
        raise SystemExit("vehicle_air_data not found")
    t_us, alt, device, calibration = _unique_sorted(
        dataset.data["timestamp_sample"],
        dataset.data["baro_alt_meter"],
        dataset.data.get("baro_device_id", np.zeros_like(dataset.data["timestamp_sample"])),
        dataset.data.get("calibration_count", np.zeros_like(dataset.data["timestamp_sample"])),
    )
    return t_us, alt, device, calibration


def _load_custom(ulog):
    dataset = _dataset(ulog, "custom_estimator_status")
    if dataset is None:
        return None
    data = dataset.data
    t_key = "timestamp_sample_accel" if "timestamp_sample_accel" in data else "timestamp_sample"
    t_raw = np.asarray(data[t_key], dtype=np.int64)
    order = np.argsort(t_raw, kind="stable")
    t_sorted = t_raw[order]
    unique = np.concatenate(([True], np.diff(t_sorted) > 0))

    def get(name):
        return np.asarray(data[name])[order][unique]

    optional = {}
    for name in ("az_online_bias_m_s2", "az_ki", "baro_dt_s", "baro_height_error_m"):
        optional[name] = get(name).astype(float) if name in data else None

    return {
        "t_us": t_sorted[unique],
        "count": get("baro_update_count").astype(np.int64),
        "baro_t_us": get("timestamp_sample_baro").astype(np.int64),
        "baro_alt": get("baro_alt_meter").astype(float),
        "height": get("height_m").astype(float),
        "vz": get("vz_m_s").astype(float),
        "optional": optional,
    }


def _custom_fusions(custom):
    """Rows where baro_update_count increments; timestamp_sample_baro is the sample."""
    count = custom["count"]
    increments = np.flatnonzero(np.diff(count) > 0) + 1
    # The first row may already have count>0; include it when its count is 1.
    if count.size and count[0] > 0:
        increments = np.concatenate(([0], increments))
    timestamps = custom["baro_t_us"][increments]
    altitudes = custom["baro_alt"][increments]
    # Deduplicate repeated timestamp_sample_baro values (status is published faster
    # than the baro; only the row where the count changes is a fusion).
    if timestamps.size:
        unique = np.concatenate(([True], np.diff(timestamps) != 0))
        timestamps = timestamps[unique]
        altitudes = altitudes[unique]
    return timestamps, altitudes, increments


def _load_ekf2(ulog):
    timestamps = _dataset(ulog, "ekf2_timestamps")
    flags = _dataset(ulog, "estimator_status_flags")
    status = _dataset(ulog, "estimator_status")
    local = _dataset(ulog, "vehicle_local_position")

    out = {}

    if timestamps is not None and "vehicle_air_data_timestamp_rel" in timestamps.data:
        t = np.asarray(timestamps.data["timestamp"], dtype=np.int64)
        rel = np.asarray(timestamps.data["vehicle_air_data_timestamp_rel"], dtype=np.int64)
        valid = rel != RELATIVE_TIMESTAMP_INVALID
        abs_t = t[valid] + rel[valid] * 100
        out["air_data_t_us"] = abs_t
    else:
        out["air_data_t_us"] = None

    if flags is not None and "cs_baro_hgt" in flags.data:
        out["cs_baro_hgt_fraction"] = float(
            np.mean(np.asarray(flags.data["cs_baro_hgt"], dtype=float) > 0.5)
        )
        out["cs_baro_fault_fraction"] = float(
            np.mean(np.asarray(flags.data.get("cs_baro_fault", np.zeros(1)), dtype=float) > 0.5)
        ) if "cs_baro_fault" in flags.data else None
    else:
        out["cs_baro_hgt_fraction"] = None
        out["cs_baro_fault_fraction"] = None

    if status is not None and "baro_device_id" in status.data:
        out["baro_device_id"] = sorted(
            {int(v) for v in np.asarray(status.data["baro_device_id"], dtype=np.uint32)}
        )
    else:
        out["baro_device_id"] = None

    if local is not None:
        t_key = "timestamp_sample" if "timestamp_sample" in local.data else "timestamp"
        out["local_t_s"] = np.asarray(local.data[t_key], dtype=np.int64) * 1e-6
        out["local_z"] = np.asarray(local.data["z"], dtype=float)
        out["local_vz"] = np.asarray(local.data["vz"], dtype=float)
    else:
        out["local_t_s"] = out["local_z"] = out["local_vz"] = None

    return out


def summarize(ulog_path, air_t, air_alt, air_device, air_cal, custom, ekf2):
    result = {"log": str(ulog_path)}
    result["vehicle_air_data"] = _rate_stats(air_t)
    result["vehicle_air_data"]["device_ids"] = sorted({int(v) for v in air_device})
    result["vehicle_air_data"]["calibration_counts"] = sorted({int(v) for v in air_cal})

    if custom is None:
        result["custom"] = {"available": False}
        return result

    custom_t, custom_alt, _ = _custom_fusions(custom)
    custom_matched, custom_total, _, matched_ref = _match_timestamps(custom_t, air_t)
    alt_map = {int(t): float(a) for t, a in zip(air_t, air_alt)}
    alt_diff = [
        abs(float(a) - alt_map[int(t)])
        for t, a in zip(custom_t, custom_alt) if int(t) in alt_map
    ]
    result["custom"] = {
        "available": True,
        "fusion_counter_first": int(custom["count"][0]),
        "fusion_counter_last": int(custom["count"][-1]),
        "fusion_counter_delta": int(custom["count"][-1] - custom["count"][0]),
        "visible_fusion_timestamps": int(custom_t.size),
        "rate": _rate_stats(custom_t),
        "timestamps_matched_to_vehicle_air_data": int(custom_matched),
        "match_fraction": float(custom_matched / custom_total) if custom_total else None,
        "altitude_max_abs_diff_m": float(np.max(alt_diff)) if alt_diff else None,
        "az_ki_end": float(custom["optional"]["az_ki"][-1])
        if custom["optional"]["az_ki"] is not None else None,
        "az_online_bias_end_m_s2": float(custom["optional"]["az_online_bias_m_s2"][-1])
        if custom["optional"]["az_online_bias_m_s2"] is not None else None,
    }

    ekf_abs = ekf2["air_data_t_us"]
    if ekf_abs is not None:
        # ekf2_timestamps is published at the EKF rate; keep only changes.
        if ekf_abs.size:
            ekf_abs = ekf_abs[np.concatenate(([True], np.diff(ekf_abs) != 0))]
        matched, total, _, _ = _match_timestamps(ekf_abs, air_t)
        result["ekf2"] = {
            "air_data_timestamps_logged": True,
            "air_data_consumptions": int(ekf_abs.size),
            "rate": _rate_stats(ekf_abs),
            "timestamps_matched_to_vehicle_air_data": int(matched),
            "match_fraction": float(matched / total) if total else None,
            "cs_baro_hgt_fraction": ekf2["cs_baro_hgt_fraction"],
            "cs_baro_fault_fraction": ekf2["cs_baro_fault_fraction"],
            "baro_device_ids": ekf2["baro_device_id"],
        }
    else:
        result["ekf2"] = {
            "air_data_timestamps_logged": False,
            "cs_baro_hgt_fraction": ekf2["cs_baro_hgt_fraction"],
            "cs_baro_fault_fraction": ekf2["cs_baro_fault_fraction"],
            "baro_device_ids": ekf2["baro_device_id"],
        }

    if ekf2["local_t_s"] is not None and custom["t_us"].size:
        last = ekf2["local_t_s"][-1] - 10.0
        local_mask = ekf2["local_t_s"] >= last
        custom_mask = custom["t_us"] * 1e-6 >= last
        result["z_vz"] = {
            "custom_height_mean_m": float(np.mean(custom["height"][custom_mask])),
            "custom_vz_mean_m_s": float(np.mean(custom["vz"][custom_mask])),
            "custom_vz_abs_mean_m_s": float(np.mean(np.abs(custom["vz"][custom_mask]))),
            "ekf2_z_mean_m": float(np.mean(ekf2["local_z"][local_mask])),
            "ekf2_vz_mean_m_s": float(np.mean(ekf2["local_vz"][local_mask])),
            "ekf2_vz_abs_mean_m_s": float(np.mean(np.abs(ekf2["local_vz"][local_mask]))),
            "window_s": 10.0,
        }

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ulog", type=Path)
    parser.add_argument("--out", type=Path,
                        default=Path("build/custom_estimator_baro_check"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ulog = ULog(str(args.ulog))
    air_t, air_alt, air_device, air_cal = _load_air_data(ulog)
    custom = _load_custom(ulog)
    ekf2 = _load_ekf2(ulog)
    result = summarize(args.ulog, air_t, air_alt, air_device, air_cal, custom, ekf2)

    (args.out / "baro_shared_input.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )

    air = result["vehicle_air_data"]
    lines = [
        f"log: {args.ulog}",
        f"vehicle_air_data: {air['count']} samples, "
        f"median {air['median_dt_ms']:.2f} ms, p95 {air['p95_dt_ms']:.2f} ms, "
        f"{air['rate_hz']:.2f} Hz",
        f"vehicle_air_data devices: {air['device_ids']}  calibration: {air['calibration_counts']}",
    ]
    c = result["custom"]
    if c.get("available"):
        cr = c["rate"]
        lines += [
            f"custom fusion counter: {c['fusion_counter_first']} -> {c['fusion_counter_last']} "
            f"({c['fusion_counter_delta']} fusions; {c['visible_fusion_timestamps']} visible timestamps)",
            f"custom visible fusion rate: median {cr['median_dt_ms']:.2f} ms, "
            f"p95 {cr['p95_dt_ms']:.2f} ms, {cr['rate_hz']:.2f} Hz",
            f"custom timestamps matched to vehicle_air_data: "
            f"{c['timestamps_matched_to_vehicle_air_data']}/{c['visible_fusion_timestamps']} "
            f"({c['match_fraction'] * 100:.2f}%)",
            f"custom altitude max |diff| at matched timestamps: "
            f"{c['altitude_max_abs_diff_m']:.6f} m",
            f"custom az_ki / b_online end: {c['az_ki_end']} / "
            f"{c['az_online_bias_end_m_s2']} m/s^2",
        ]
    e = result["ekf2"]
    if e.get("air_data_timestamps_logged"):
        er = e["rate"]
        lines += [
            f"EKF2 air-data consumptions: {e['air_data_consumptions']} samples, "
            f"median {er['median_dt_ms']:.2f} ms, {er['rate_hz']:.2f} Hz",
            f"EKF2 timestamps matched to vehicle_air_data: "
            f"{e['timestamps_matched_to_vehicle_air_data']}/{e['air_data_consumptions']} "
            f"({e['match_fraction'] * 100:.2f}%)",
            f"EKF2 cs_baro_hgt fraction: {e['cs_baro_hgt_fraction']:.3f}, "
            f"cs_baro_fault fraction: {e['cs_baro_fault_fraction']}",
            f"EKF2 baro_device_id: {e['baro_device_ids']}",
        ]
    else:
        lines += [
            "EKF2 air-data timestamps: not logged (historical log)",
            f"EKF2 cs_baro_hgt fraction: {e['cs_baro_hgt_fraction']}",
            f"EKF2 baro_device_id: {e['baro_device_ids']}",
        ]
    if "z_vz" in result:
        z = result["z_vz"]
        lines += [
            f"last {z['window_s']:.0f} s: custom |vz| "
            f"{z['custom_vz_abs_mean_m_s']:.4f} m/s, EKF2 |vz| "
            f"{z['ekf2_vz_abs_mean_m_s']:.4f} m/s; custom vz "
            f"{z['custom_vz_mean_m_s']:+.4f}, EKF2 vz {z['ekf2_vz_mean_m_s']:+.4f} m/s",
        ]
    text = "\n".join(lines)
    (args.out / "baro_shared_input.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
