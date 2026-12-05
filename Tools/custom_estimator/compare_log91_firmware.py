#!/usr/bin/env python3
"""
log_91 parity check: real VerticalEstimator C++ vs offline ScheduledReplay.

The script reconstructs the same 200 Hz IMU stream and 20 Hz barometer stream
used by the offline analysis, writes them to CSV, compiles a small host driver
against the real VerticalEstimator, runs it, then runs the Python core with the
same 4 Hz selection gate.  It reports the difference in b_online, height,
vertical speed, per-fusion r/dh/dvz and the selected-sample timestamps.

Usage:
    python3 Tools/custom_estimator/compare_log91_firmware.py \
        "/path/to/log_91_2026-12-4-22-46-20.ulg" \
        --out build/custom_estimator_log91_host
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

# The script lives in Tools/custom_estimator; make the sibling modules importable
# when it is invoked from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import replay_experiments as E
from replay_core import ScheduledReplay
from pyulog import ULog


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8") as file:
        file.write(header + "\n")
        for row in rows:
            file.write(",".join(str(item) for item in row) + "\n")


def run_python_mirror(imu, baro):
    """Mirror CustomEstimator::process + VerticalEstimator's 4 Hz gate."""
    replay = ScheduledReplay(
        alpha=0.20, beta=0.01, ki_online=0.002, b_online_limit=0.02
    )
    bi = 0
    selected = []
    selected_rows = []
    rows = []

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
            bt = int(baro["t_us"][latest])
            alt = float(baro["alt"][latest])
            replay.update_baro_zero(bt, alt, bool(imu.static[i]))

            # New firmware behavior: every valid new sample is fused once after
            # initialization.  The duplicate/invalid checks live in the C++
            # updateBaro and in the input stream; ScheduledReplay.fuse() handles
            # the not-ready and stale-recovery cases.
            if replay.fuse(bt, alt, online_allowed=True):
                selected.append(bt)
                selected_rows.append(i)

        rows.append(
            (
                t,
                replay.h,
                replay.vz,
                replay.hb,
                replay.r,
                replay.h_correction,
                replay.vz_correction,
                replay.baro_dt_s,
                replay.b_online,
                int(replay.initialized),
            )
        )

    return (
        np.asarray(rows, dtype=float),
        np.asarray(selected, dtype=np.int64),
        np.asarray(selected_rows, dtype=np.int64),
    )


def compare(path, cpp, py, selected_py, selected_rows):
    t_cpp = cpp["t_us"].astype(np.int64)
    t_py = py[:, 0].astype(np.int64)
    if not np.array_equal(t_cpp, t_py):
        raise SystemExit("C++ and Python time grids differ")

    def stats(a, b):
        d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
        return {
            "rms": float(np.sqrt(np.mean(d ** 2))),
            "max_abs": float(np.max(np.abs(d))),
            "mean": float(np.mean(d)),
        }

    result = {
        "samples": int(len(t_cpp)),
        "cpp_b_online_end": float(cpp["b_online"][-1]),
        "python_b_online_end": float(py[-1, 8]),
        "b_online": stats(cpp["b_online"], py[:, 8]),
        "height": stats(cpp["height"], py[:, 1]),
        "vz": stats(cpp["vz"], py[:, 2]),
        "hb": stats(cpp["hb"], py[:, 3]),
    }

    # Map each applied barometer timestamp to the IMU row where the C++ output
    # first reports it, and the Python mirror's fused rows.
    cpp_event_rows = {}
    last_ts = 0
    for i, ts in enumerate(cpp["ts_baro"].astype(np.int64)):
        if ts > 0 and ts != last_ts:
            cpp_event_rows[int(ts)] = i
            last_ts = int(ts)

    py_event_rows = {int(ts): int(row) for ts, row in zip(selected_py, selected_rows)}
    common = np.intersect1d(
        np.asarray(list(cpp_event_rows.keys()), dtype=np.int64),
        selected_py, assume_unique=False,
    )
    result["selected_cpp"] = int(len(cpp_event_rows))
    result["selected_python"] = int(len(selected_py))
    result["selected_common"] = int(len(common))

    if len(common):
        r_diff = []
        hc_diff = []
        dt_diff = []
        for ts in common:
            ci = cpp_event_rows[int(ts)]
            pi = py_event_rows[int(ts)]
            r_diff.append(cpp["r"][ci] - py[pi, 4])
            hc_diff.append(cpp["hc"][ci] - py[pi, 5])
            dt_diff.append(cpp["dt"][ci] - py[pi, 7])
        result["fusion_r"] = stats(np.asarray(r_diff), np.zeros(len(r_diff)))
        result["fusion_hc"] = stats(np.asarray(hc_diff), np.zeros(len(hc_diff)))
        result["fusion_dt"] = stats(np.asarray(dt_diff), np.zeros(len(dt_diff)))

    # Compare the actual prediction acceleration at every row by reconstructing
    # it from the C++ az_debias and b_online: the Python core uses the same rule.
    az_pred_py = cpp["az_debias"] - py[:, 8]
    result["az_pred"] = stats(cpp["az_pred"], az_pred_py)

    (path / "firmware_offline_parity.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "log_91 C++ VerticalEstimator vs offline ScheduledReplay (20 Hz fusion, no gate)",
        f"samples: {result['samples']}",
        f"b_online end: C++ {result['cpp_b_online_end']:+.6f}  "
        f"offline {result['python_b_online_end']:+.6f} m/s^2",
        f"selected samples: C++ {result['selected_cpp']}  "
        f"offline {result['selected_python']}  common {result['selected_common']}",
        "",
        "all-sample differences (C++ - offline):",
        f"  b_online RMS {result['b_online']['rms']:.6f}  "
        f"max {result['b_online']['max_abs']:.6f} m/s^2",
        f"  height   RMS {result['height']['rms']:.6f}  "
        f"max {result['height']['max_abs']:.6f} m",
        f"  vz       RMS {result['vz']['rms']:.6f}  "
        f"max {result['vz']['max_abs']:.6f} m/s",
        f"  AZ_pred  RMS {result['az_pred']['rms']:.6f}  "
        f"max {result['az_pred']['max_abs']:.6f} m/s^2",
    ]
    if "fusion_r" in result:
        lines += [
            "",
            "common fusion events:",
            f"  r    RMS {result['fusion_r']['rms']:.6f}  "
            f"max {result['fusion_r']['max_abs']:.6f} m",
            f"  dh   RMS {result['fusion_hc']['rms']:.6f}  "
            f"max {result['fusion_hc']['max_abs']:.6f} m",
            f"  dt   RMS {result['fusion_dt']['rms']:.6f}  "
            f"max {result['fusion_dt']['max_abs']:.6f} s",
        ]
    text = "\n".join(lines)
    (path / "firmware_offline_parity.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ulog", type=Path)
    parser.add_argument("--out", type=Path,
                        default=Path("build/custom_estimator_log91_host"))
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    root = Path(__file__).resolve().parents[2]
    src = root / "Tools/custom_estimator/log91_host_compare.cpp"
    lib = root / "build/px4_sitl_test/src/modules/custom_estimator/libcustom_estimator_core.a"
    exe = args.out / "log91_host_compare"

    if not args.skip_build or not exe.exists():
        if not lib.exists():
            raise SystemExit(
                f"missing {lib}; build unit-VerticalEstimator first"
            )
        include_flags = [
            f"-I{root / 'boards/px4/sitl/src'}",
            f"-I{root / 'platforms/posix/src/px4/common/include'}",
            f"-I{root / 'build/px4_sitl_test'}",
            f"-I{root / 'build/px4_sitl_test/src/lib'}",
            f"-I{root / 'platforms/posix/src/px4/generic/generic/include'}",
            f"-I{root / 'platforms/common'}",
            f"-I{root / 'platforms/common/include'}",
            f"-I{root / 'src'}",
            f"-I{root / 'src/include'}",
            f"-I{root / 'src/lib'}",
            f"-I{root / 'src/lib/matrix'}",
            f"-I{root / 'src/modules'}",
            f"-I{root / 'src/modules/custom_estimator'}",
            f"-I{root / 'platforms/posix/include'}",
            f"-I{root / 'build/px4_sitl_test/external/Install/include'}",
        ]
        cmd = [
            "c++", "-std=c++17", "-O2", *include_flags,
            str(src), str(lib), "-lm", "-o", str(exe),
        ]
        print("compile:", " ".join(cmd))
        subprocess.run(cmd, check=True)

    ulog = ULog(str(args.ulog))
    status = E.load_status(ulog)
    baro = E.load_baro(ulog)
    imu = E.reconstruct_imu(ulog, status)

    imu_rows = [
        (int(imu.t_us[i]), float(imu.az_raw[i]), int(imu.static[i]),
         int(imu.attitude_ready[i]), float(imu.dt_s[i]))
        for i in range(len(imu.t_us))
    ]
    write_csv(args.out / "imu.csv",
              "t_us,az_raw,static,attitude_ready,dt_s", imu_rows)

    keep = (baro["t_us"] >= imu.t_us[0] - 100_000) & (baro["t_us"] <= imu.t_us[-1])
    baro_rows = [(int(t), float(a)) for t, a in zip(baro["t_us"][keep],
                                                    baro["alt"][keep])]
    write_csv(args.out / "baro.csv", "t_us,altitude", baro_rows)

    subprocess.run([str(exe), str(args.out / "imu.csv"),
                    str(args.out / "baro.csv"), str(args.out / "cpp.csv")],
                   check=True)

    cpp = np.genfromtxt(args.out / "cpp.csv", delimiter=",", names=True)
    py, selected_py, selected_rows = run_python_mirror(imu, baro)
    compare(args.out, cpp, py, selected_py, selected_rows)


if __name__ == "__main__":
    main()
