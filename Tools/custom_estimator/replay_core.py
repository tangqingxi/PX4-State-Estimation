#!/usr/bin/env python3
"""
Shared replay core for the log_91 vertical-estimator experiments.

This module mirrors src/modules/custom_estimator/VerticalEstimator.cpp but adds
an optional slow online residual-acceleration bias:

    r        = HB - h_pred
    h        = h_pred + alpha * r
    vz       = vz_pred + beta * r / dt_baro
    b_online <- clip(b_online - Ki * r * dt_baro, -limit, +limit)
    az_pred  = AZ_debias - b_online

The caller supplies the IMU samples and the exact barometer fusion schedule
(the firmware's logged ~4 Hz selected samples), so every experiment group sees
the same inputs.  No uORB dependency.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRAVITY = 9.80665
AZ_BIAS_TIME_S = 5.0
MIN_AZ_BIAS_SAMPLES = 100
MAX_AZ_DT_S = 0.1
BARO_TIMEOUT_US = 2_500_000
BARO_ZERO_SAMPLES = 32
ONLINE_MAX_DT_S = 0.75


def clampf(value: float, lower: float, upper: float) -> float:
    return lower if value < lower else (upper if value > upper else value)


@dataclass
class ReplayCounters:
    baro_fusions: int = 0
    online_updates: int = 0
    online_pause_gap: int = 0
    online_pause_dt: int = 0
    online_saturations: int = 0
    imu_updates: int = 0
    imu_skips_dt: int = 0
    imu_skips_stale: int = 0
    imu_skips_not_ready: int = 0


@dataclass
class FusionRecord:
    timestamp_us: int
    baro_timestamp_us: int
    r_m: float
    h_correction_m: float
    vz_correction_m_s: float
    baro_dt_s: float
    b_online_m_s2: float
    online_updated: bool
    online_pause_reason: str


class ScheduledReplay:
    """Deterministic vertical estimator with a caller-supplied fusion schedule."""

    def __init__(
        self,
        alpha: float = 0.20,
        beta: float = 0.01,
        ki_online: float = 0.0,
        b_online_limit: float = 0.0,
        height_output_tau_s: float = 0.0,
    ) -> None:
        self.alpha = clampf(float(alpha), 0.0, 1.0)
        self.beta = clampf(float(beta), 0.0, 1.0)
        self.ki_online = max(float(ki_online), 0.0)
        self.b_online_limit = max(float(b_online_limit), 0.0)
        self.height_output_tau_s = max(float(height_output_tau_s), 0.0)

        # Fixed startup acceleration bias.
        self.az_bias: float | None = None
        self._az_sum = 0.0
        self._az_window_s = 0.0
        self._az_samples = 0

        # Barometer altitude zero (H0).
        self.zero_ready = False
        self.h0 = 0.0
        self._zero_sum = 0.0
        self._zero_count = 0

        # Latest accepted barometer sample.
        self.last_baro_timestamp_us = 0
        self.last_applied_us = 0
        self.last_altitude = 0.0
        self.hb = 0.0
        self.baro_dt_s = 0.0
        self.r = 0.0
        self.h_correction = 0.0
        self.vz_correction = 0.0

        # Vertical state.
        self.initialized = False
        self.stale = False
        self.h = 0.0
        self.h_out = 0.0
        self.vz = 0.0
        self.az_pred = 0.0
        self.az_debias = 0.0

        # Online residual bias.
        self.b_online = 0.0
        self.counters = ReplayCounters()
        self.fusions: list[FusionRecord] = []

    # ------------------------------------------------------------------
    # IMU propagation
    # ------------------------------------------------------------------
    def update_imu(
        self,
        timestamp_us: int,
        az_raw: float,
        static: bool,
        attitude_ready: bool,
        dt_s: float,
    ) -> float:
        if not np.isfinite(az_raw) or not attitude_ready:
            az_raw = 0.0

        # Stale barometer handling mirrors the firmware: freeze the estimate,
        # clear the selection phase, and re-initialize on the first new sample.
        if (
            self.initialized
            and self.last_baro_timestamp_us
            and timestamp_us > self.last_baro_timestamp_us + BARO_TIMEOUT_US
        ):
            self.stale = True
            self.last_applied_us = 0
            self.baro_dt_s = 0.0

        valid_dt = bool(np.isfinite(dt_s) and 0.0 < dt_s <= MAX_AZ_DT_S)

        if self.az_bias is None:
            if attitude_ready and static and valid_dt:
                self._az_sum += az_raw
                self._az_window_s += dt_s
                self._az_samples += 1

                if (
                    self._az_window_s >= AZ_BIAS_TIME_S
                    and self._az_samples >= MIN_AZ_BIAS_SAMPLES
                ):
                    self.az_bias = self._az_sum / self._az_samples
                    if self.zero_ready and not self.initialized:
                        self.h = self.hb
                        self.vz = 0.0
                        self.initialized = True
                        self._sync_height_output()
            else:
                # The static window must be continuous.
                self._az_sum = 0.0
                self._az_window_s = 0.0
                self._az_samples = 0

        if self.az_bias is None:
            self.az_debias = 0.0
            self.az_pred = 0.0
        else:
            self.az_debias = az_raw - self.az_bias
            self.az_pred = self.az_debias - self.b_online

        if self.initialized:
            if self.stale:
                self.counters.imu_skips_stale += 1
            elif self.az_bias is None:
                self.counters.imu_skips_not_ready += 1
            elif not valid_dt:
                self.counters.imu_skips_dt += 1
            else:
                vz_pred = self.vz + self.az_pred * dt_s
                delta_h = 0.5 * (self.vz + vz_pred) * dt_s
                self.h += delta_h
                self.vz = vz_pred
                self._update_height_output(delta_h, dt_s)
                self.counters.imu_updates += 1

        return self.az_pred

    # ------------------------------------------------------------------
    # Smoothed output height (CUST_HOUT_TAU)
    # ------------------------------------------------------------------
    def _sync_height_output(self) -> None:
        self.h_out = self.h

    def _update_height_output(self, delta_h_imu: float, dt_imu_s: float) -> None:
        if self.height_output_tau_s <= 0.0:
            self.h_out = self.h
            return
        if not np.isfinite(dt_imu_s) or dt_imu_s <= 0.0:
            return
        self.h_out += delta_h_imu
        gain = 1.0 - np.exp(-dt_imu_s / self.height_output_tau_s)
        self.h_out += gain * (self.h - self.h_out)

    def _align_height_output_direct(self) -> None:
        if self.height_output_tau_s <= 0.0:
            self.h_out = self.h

    # ------------------------------------------------------------------
    # Barometer zero builder (H0).  Called for the newest received sample.
    # ------------------------------------------------------------------
    def update_baro_zero(self, timestamp_us: int, altitude_m: float, static: bool) -> None:
        if not np.isfinite(altitude_m):
            return

        self.last_baro_timestamp_us = int(timestamp_us)
        self.last_altitude = float(altitude_m)

        if not self.zero_ready:
            if not static:
                self._zero_sum = 0.0
                self._zero_count = 0
                return

            self._zero_sum += altitude_m
            self._zero_count += 1

            if self._zero_count < BARO_ZERO_SAMPLES:
                return

            self.h0 = self._zero_sum / self._zero_count
            self.zero_ready = True

        self.hb = self.h0 - altitude_m

    # ------------------------------------------------------------------
    # Explicit fusion at a recorded ~4 Hz sample.
    # ------------------------------------------------------------------
    def fuse(
        self,
        baro_timestamp_us: int,
        altitude_m: float,
        online_allowed: bool = True,
    ) -> bool:
        if not self.zero_ready or not np.isfinite(altitude_m):
            return False

        self.last_baro_timestamp_us = int(baro_timestamp_us)
        self.last_altitude = float(altitude_m)
        self.hb = self.h0 - altitude_m

        if self.stale:
            self.stale = False
            self.h = self.hb
            self.vz = 0.0
            self._sync_height_output()
            self.last_applied_us = int(baro_timestamp_us)
            self.baro_dt_s = 0.0
            self.r = 0.0
            self.h_correction = 0.0
            self.vz_correction = 0.0
            self.initialized = self.az_bias is not None
            return True

        if self.last_applied_us and baro_timestamp_us > self.last_applied_us:
            self.baro_dt_s = (baro_timestamp_us - self.last_applied_us) * 1e-6
        else:
            self.baro_dt_s = 0.0

        self.last_applied_us = int(baro_timestamp_us)

        if not self.initialized:
            if self.az_bias is None:
                return False

            self.h = self.hb
            self.vz = 0.0
            self.initialized = True
            self._sync_height_output()
            self.r = 0.0
            self.h_correction = 0.0
            self.vz_correction = 0.0
            self.counters.baro_fusions += 1
            return True

        height_pred = self.h
        vz_pred = self.vz
        error = self.hb - height_pred
        height_correction = self.alpha * error
        vz_correction = 0.0

        if self.baro_dt_s > 1e-4 and np.isfinite(self.baro_dt_s):
            vz_correction = self.beta * error / self.baro_dt_s

        self.h = height_pred + height_correction
        self.vz = vz_pred + vz_correction
        self._align_height_output_direct()
        self.r = error
        self.h_correction = height_correction
        self.vz_correction = vz_correction
        self.counters.baro_fusions += 1

        online_updated = False
        pause_reason = ""

        if self.ki_online > 0.0 and self.b_online_limit > 0.0:
            if not online_allowed:
                self.counters.online_pause_gap += 1
                pause_reason = "gap"
            elif not (1e-4 < self.baro_dt_s <= ONLINE_MAX_DT_S):
                self.counters.online_pause_dt += 1
                pause_reason = "dt"
            else:
                self.b_online -= self.ki_online * error * self.baro_dt_s
                clipped = clampf(
                    self.b_online, -self.b_online_limit, self.b_online_limit
                )
                if clipped != self.b_online:
                    self.counters.online_saturations += 1
                self.b_online = clipped
                self.counters.online_updates += 1
                online_updated = True

        self.fusions.append(
            FusionRecord(
                timestamp_us=int(baro_timestamp_us),
                baro_timestamp_us=int(baro_timestamp_us),
                r_m=float(error),
                h_correction_m=float(height_correction),
                vz_correction_m_s=float(vz_correction),
                baro_dt_s=float(self.baro_dt_s),
                b_online_m_s2=float(self.b_online),
                online_updated=online_updated,
                online_pause_reason=pause_reason,
            )
        )
        return True

    # ------------------------------------------------------------------
    # Log-gap bridge: carry the reference state change across an unobservable
    # interval, applied identically to every experiment group.
    # ------------------------------------------------------------------
    def bridge(self, delta_h: float, delta_vz: float, post_timestamp_us: int) -> None:
        self.stale = False
        self.h += float(delta_h)
        # The output receives the same unobservable displacement; its existing
        # lag relative to h_fused is preserved and decays afterwards.
        self.h_out += float(delta_h)
        self.vz += float(delta_vz)
        self.last_applied_us = int(post_timestamp_us)
        self.baro_dt_s = 0.0
