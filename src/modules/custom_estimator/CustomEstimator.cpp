/****************************************************************************
 *
 *   Copyright (c) 2026 PX4 Development Team. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in
 *    the documentation and/or other materials provided with the
 *    distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 * FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 * COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 * INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 * BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
 * OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED
 * AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
 * ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 *
 ****************************************************************************/

/**
 * @file CustomEstimator.cpp
 *
 * Runs the custom Mahony attitude estimator and the barometer vertical
 * estimator in parallel with the native EKF2. EKF2 remains the source of
 * vehicle_attitude/vehicle_local_position; this module only publishes its own
 * diagnostics and DEBUG_VECT streams for live QGC comparison.
 */

#include "CustomEstimator.hpp"

#include <lib/mathlib/mathlib.h>
#include <px4_platform_common/posix.h>

#include <cmath>
#include <cstring>

using matrix::Vector3f;

namespace
{
const char *onlinePauseReasonName(uint8_t reason)
{
	switch (reason) {
	case VerticalEstimator::kOnlinePauseNotReady: return "not ready";

	case VerticalEstimator::kOnlinePauseStale: return "baro stale";

	case VerticalEstimator::kOnlinePauseRecovery: return "stale recovery";

	case VerticalEstimator::kOnlinePauseDt: return "bad dt";

	case VerticalEstimator::kOnlinePauseDisabled: return "Ki=0";

	case VerticalEstimator::kOnlinePauseInvalid: return "invalid baro";

	case VerticalEstimator::kOnlinePauseDuplicate: return "duplicate baro";

	case VerticalEstimator::kOnlinePauseInterrupt: return "baro interrupt";

	case VerticalEstimator::kOnlinePauseInit: return "first fusion";

	default: return "none";
	}
}
} // namespace

CustomEstimator::CustomEstimator() :
	ModuleParams(nullptr),
	WorkItem(MODULE_NAME, px4::wq_configurations::nav_and_controllers)
{
	update_parameters(true);
}

bool CustomEstimator::init()
{
	if (!_sensors_sub.registerCallback()) {
		PX4_ERR("callback registration failed");
		return false;
	}

	return true;
}

void CustomEstimator::Run()
{
	if (should_exit()) {
		_sensors_sub.unregisterCallback();
		exit_and_cleanup();
		return;
	}

	if (_sensors_sub.updated()) {
		update_parameters();

		sensor_combined_s sensors;

		if (_sensors_sub.update(&sensors)) {
			process(sensors);
		}
	}
}

void CustomEstimator::process(const sensor_combined_s &sensors)
{
	if (sensors.timestamp == 0
	    || sensors.accelerometer_timestamp_relative == sensor_combined_s::RELATIVE_TIMESTAMP_INVALID) {
		return;
	}

	const Vector3f gyro_rad{sensors.gyro_rad};
	const Vector3f accel_m_s2{sensors.accelerometer_m_s2};

	float dt_s = 0.f;

	if (_last_timestamp == 0) {
		// First sample: only prime the filter.
		_last_timestamp = sensors.timestamp;

	} else if (sensors.timestamp > _last_timestamp) {
		dt_s = (sensors.timestamp - _last_timestamp) * 1e-6f;
		_last_timestamp = sensors.timestamp;

	} else {
		// Duplicate or non-monotonic timestamp. Leave the reference unchanged so the next
		// valid sample is measured from the last accepted time.
	}

	// Accelerometer sample time and interval drive the vertical prediction.
	const int64_t accel_timestamp_i64 = static_cast<int64_t>(sensors.timestamp)
					    + sensors.accelerometer_timestamp_relative;
	const uint64_t accel_timestamp = accel_timestamp_i64 > 0
					 ? static_cast<uint64_t>(accel_timestamp_i64) : 0;
	float accel_dt_s = 0.f;
	bool invalid_accel_dt = false;

	if (_last_accel_timestamp == 0) {
		_last_accel_timestamp = accel_timestamp;

	} else if (accel_timestamp > _last_accel_timestamp) {
		accel_dt_s = static_cast<float>(accel_timestamp - _last_accel_timestamp) * 1e-6f;
		_last_accel_timestamp = accel_timestamp;

	} else {
		invalid_accel_dt = true;
	}

	const AttitudeMahony::Output output = _estimator.update(dt_s, gyro_rad, accel_m_s2);

	VerticalEstimator::ImuSample vertical_sample;
	vertical_sample.timestamp_us = accel_timestamp;
	vertical_sample.q = output.q;
	vertical_sample.accel_filt = output.accel_filt;
	vertical_sample.attitude_ready = output.ready;
	vertical_sample.static_conditions = output.static_conditions;
	vertical_sample.dt_s = invalid_accel_dt ? 0.f : accel_dt_s;
	_vertical.updateImu(vertical_sample);

	// Apply a new barometer sample on top of the just-predicted state.
	poll_baro();

	publish(sensors, output, dt_s, accel_timestamp);
}

void CustomEstimator::poll_baro()
{
	if (_air_data_sub.update()) {
		// One count per new vehicle_air_data message actually received. Every one of
		// them is handed to the estimator at full rate; updateBaro() rejects samples
		// with a non-finite/out-of-range altitude or a non-increasing timestamp.
		_baro_received_count++;
		handle_baro(_air_data_sub.get());
	}
}

void CustomEstimator::handle_baro(const vehicle_air_data_s &air_data)
{
	if (air_data.timestamp_sample == 0) {
		return;
	}

	VerticalEstimator::BaroSample sample;
	sample.timestamp_us = air_data.timestamp_sample;
	// Use the same PX4-compensated altitude field that EKF2 consumes, not raw pressure.
	sample.altitude_m = air_data.baro_alt_meter;
	sample.device_id = air_data.baro_device_id;
	sample.calibration_count = air_data.calibration_count;
	_vertical.updateBaro(sample);
}

uint8_t CustomEstimator::readiness_stage(const AttitudeMahony::Output &attitude,
		const VerticalEstimator::Output &vertical)
{
	if (!attitude.ready) {
		return 0;
	}

	if (!vertical.az_bias_ready) {
		return 1;
	}

	if (!vertical.baro_zero_ready) {
		return 2;
	}

	if (!vertical.vertical_ready) {
		return 3;
	}

	return 4;
}

void CustomEstimator::publish(const sensor_combined_s &sensors, const AttitudeMahony::Output &output,
			      float dt_s, uint64_t accel_timestamp)
{
	const VerticalEstimator::Output &vertical = _vertical.output();

	custom_estimator_status_s status{};
	status.timestamp = hrt_absolute_time();
	status.timestamp_sample = sensors.timestamp;
	status.timestamp_sample_accel = accel_timestamp;
	status.timestamp_sample_baro = vertical.timestamp_sample_baro;
	status.dt_us = static_cast<uint32_t>(dt_s * 1e6f + 0.5f);

	sensor_selection_s selection{};
	_sensor_selection_sub.copy(&selection);
	status.imu_accel_device_id = selection.accel_device_id;
	status.imu_gyro_device_id = selection.gyro_device_id;
	status.baro_device_id = vertical.baro_device_id;

	output.q.copyTo(status.q);
	status.roll = output.roll;
	status.pitch = output.pitch;
	status.yaw = output.yaw;
	status.yaw_unwrapped = output.yaw_unwrapped;

	status.attitude_ready = output.ready;
	status.static_conditions = output.static_conditions;

	status.az_raw_m_s2 = vertical.az_raw_m_s2;
	status.az_bias_m_s2 = vertical.az_bias_m_s2;
	status.az_debias_m_s2 = vertical.az_debias_m_s2;
	status.az_pred_m_s2 = vertical.az_pred_m_s2;
	status.az_ki = _param_cust_az_ki.get();
	status.az_online_bias_m_s2 = vertical.az_online_bias_m_s2;
	status.az_online_updated = vertical.az_online_updated;
	status.az_online_pause_reason = vertical.az_online_pause_reason;
	status.az_online_update_count = vertical.az_online_update_count;
	status.az_online_pause_count = vertical.az_online_pause_count;
	status.az_bias_samples = vertical.az_bias_samples;
	status.az_bias_window_s = vertical.az_bias_window_s;

	status.alpha = _param_cust_alpha.get();
	status.beta = _param_cust_beta.get();

	status.baro_alt_meter = vertical.baro_alt_meter;
	status.baro_alt_zero_m = vertical.baro_alt_zero_m;
	status.baro_height_m = vertical.baro_height_m;
	status.baro_vz_m_s = vertical.baro_vz_m_s;
	status.baro_vz_valid = vertical.baro_vz_valid;
	status.baro_slope_span_s = vertical.baro_slope_span_s;
	status.baro_dt_s = vertical.baro_dt_s;
	status.baro_height_error_m = vertical.baro_height_error_m;
	status.height_correction_m = vertical.height_correction_m;
	status.vz_correction_m_s = vertical.vz_correction_m_s;
	status.baro_received_count = _baro_received_count;
	status.baro_update_count = vertical.baro_update_count;
	status.baro_invalid_count = vertical.baro_invalid_count;
	status.baro_duplicate_count = vertical.baro_duplicate_count;
	status.baro_zero_reset_count = vertical.baro_zero_reset_count;
	status.baro_calibration_count = vertical.baro_calibration_count;
	status.baro_interrupted = vertical.baro_interrupted;
	status.baro_interrupt_count = vertical.baro_interrupt_count;

	status.height_m = vertical.height_m;
	status.h_out = vertical.height_out_m;
	status.hout_d = vertical.height_out_minus_fused_m;
	status.vz_m_s = vertical.vz_m_s;
	status.az_bias_ready = vertical.az_bias_ready;
	status.baro_zero_ready = vertical.baro_zero_ready;
	status.vertical_ready = vertical.vertical_ready;
	status.vertical_valid = vertical.vertical_valid;
	status.baro_stale = vertical.baro_stale;

	status.ready_stage = readiness_stage(output, vertical);
	status.vertical_skip_count = vertical.vertical_skip_count;
	status.vertical_skip_dt_count = vertical.vertical_skip_dt_count;
	status.vertical_skip_stale_count = vertical.vertical_skip_stale_count;
	status.vertical_skip_not_ready_count = vertical.vertical_skip_not_ready_count;

	status.baro_skip_invalid = vertical.baro_skip_invalid;
	status.baro_skip_duplicate = vertical.baro_skip_duplicate;
	status.vertical_skip_dt = vertical.vertical_skip_dt;
	status.vertical_skip_stale = vertical.vertical_skip_stale;
	status.vertical_skip_not_ready = vertical.vertical_skip_not_ready;

	_status_pub.publish(status);

	const bool publish_debug = _last_debug_publish == 0
				   || hrt_elapsed_time(&_last_debug_publish) >= kDebugPublishIntervalUs;

	if (publish_debug) {
		const bool vertical_mode = _param_cust_qgc_mode.get() != 0;
		debug_vect_s debug{};
		debug.timestamp = sensors.timestamp;
		bool published = false;

		if (!vertical_mode && output.ready) {
			// Attitude mode: x=roll, y=pitch, z=relative yaw (unwrapped), rad.
			strncpy(debug.name, "CE_ATT", sizeof(debug.name));
			debug.name[sizeof(debug.name) - 1] = '\0';
			debug.x = output.roll;
			debug.y = output.pitch;
			debug.z = output.yaw_unwrapped;
			published = true;

		} else if (vertical_mode && vertical.baro_zero_ready) {
			// Vertical mode: x=smoothed output height, y=vz, z=baro height;
			// metres, down positive.
			strncpy(debug.name, "CE_VERT", sizeof(debug.name));
			debug.name[sizeof(debug.name) - 1] = '\0';
			debug.x = vertical.height_out_m;
			debug.y = vertical.vz_m_s;
			debug.z = vertical.baro_height_m;
			published = true;
		}

		if (published) {
			_debug_vect_pub.publish(debug);
			_last_debug_publish = hrt_absolute_time();
		}
	}
}

void CustomEstimator::update_parameters(bool force)
{
	if (_parameter_update_sub.updated() || force) {
		parameter_update_s parameter_update;
		_parameter_update_sub.copy(&parameter_update);

		updateParams();

		AttitudeMahony::Parameters attitude_parameters;
		attitude_parameters.kp = _param_cust_kp.get();
		attitude_parameters.accel_tau_s = _param_cust_tau.get();
		attitude_parameters.static_time_s = _param_cust_static_t.get();
		_estimator.setParameters(attitude_parameters);

		VerticalEstimator::Parameters vertical_parameters;
		vertical_parameters.alpha = _param_cust_alpha.get();
		vertical_parameters.beta = _param_cust_beta.get();
		vertical_parameters.az_ki = _param_cust_az_ki.get();
		vertical_parameters.height_output_tau_s = _param_cust_hout_tau.get();
		_vertical.setParameters(vertical_parameters);
	}
}

int CustomEstimator::print_status()
{
	uORB::SubscriptionData<custom_estimator_status_s> status_sub{ORB_ID(custom_estimator_status)};

	if (!status_sub.update()) {
		// The module publishes at the IMU rate, but the topic may be sampled between
		// two publications when this command starts. Give it one more chance.
		px4_usleep(50_ms);

		if (!status_sub.update()) {
			PX4_INFO("no status data yet");
			return 0;
		}
	}

	const custom_estimator_status_s &status = status_sub.get();
	const char *stage = "attitude";

	switch (status.ready_stage) {
	case 1: stage = "AZ bias"; break;

	case 2: stage = "baro zero"; break;

	case 3: stage = "vertical init"; break;

	case 4: stage = "complete"; break;

	default: break;
	}

	PX4_INFO("ready: attitude %s  AZ bias %s  baro zero %s  vertical %s (valid %s)  stage: %s",
		 status.attitude_ready ? "yes" : "no",
		 status.az_bias_ready ? "yes" : "no",
		 status.baro_zero_ready ? "yes" : "no",
		 status.vertical_ready ? "yes" : "no",
		 status.vertical_valid ? "yes" : "no",
		 stage);

	if (status.baro_interrupted) {
		PX4_WARN("baro data interrupted (device/calibration changed); waiting for a new static zero");
	}

	if (status.baro_stale) {
		PX4_WARN("barometer stale; vertical estimate frozen until it recovers");
	}

	PX4_INFO("devices: accel 0x%08x  gyro 0x%08x  baro 0x%08x (cal %u)",
		 (unsigned)status.imu_accel_device_id,
		 (unsigned)status.imu_gyro_device_id,
		 (unsigned)status.baro_device_id,
		 (unsigned)status.baro_calibration_count);

	if (status.attitude_ready) {
		PX4_INFO("attitude: static %s", status.static_conditions ? "yes" : "no");
		PX4_INFO("roll %.2f deg  pitch %.2f deg  yaw(rel) %.2f deg  q [%.4f %.4f %.4f %.4f]",
			 (double)math::degrees(status.roll),
			 (double)math::degrees(status.pitch),
			 (double)math::degrees(status.yaw_unwrapped),
			 (double)status.q[0], (double)status.q[1], (double)status.q[2], (double)status.q[3]);
	}

	PX4_INFO("vertical accel: raw %.3f  fixed bias %.3f  debias %.3f  b_online %.4f  AZ_pred %.3f m/s^2  (%u samples, %.1f s)",
		 (double)status.az_raw_m_s2,
		 (double)status.az_bias_m_s2,
		 (double)status.az_debias_m_s2,
		 (double)status.az_online_bias_m_s2,
		 (double)status.az_pred_m_s2,
		 (unsigned)status.az_bias_samples,
		 (double)status.az_bias_window_s);
	PX4_INFO("AZ online bias: Ki %.4f  updated %s  reason %s  updates %u  pauses %u",
		 (double)status.az_ki,
		 status.az_online_updated ? "yes" : "no",
		 status.az_online_updated ? "updated"
		 : onlinePauseReasonName(status.az_online_pause_reason),
		 (unsigned)status.az_online_update_count,
		 (unsigned)status.az_online_pause_count);

	PX4_INFO("baro: alt %.3f m  H0 %.3f m  HB %.3f m  alpha %.2f  beta %.3f",
		 (double)status.baro_alt_meter,
		 (double)status.baro_alt_zero_m,
		 (double)status.baro_height_m,
		 (double)status.alpha,
		 (double)status.beta);
	PX4_INFO("baro: v_baro %.3f m/s (%s)  slope span %.1f ms  dt %.1f ms  t_sample %llu us",
		 (double)status.baro_vz_m_s,
		 status.baro_vz_valid ? "valid" : "invalid",
		 (double)status.baro_slope_span_s * 1000.0,
		 (double)status.baro_dt_s * 1000.0,
		 (unsigned long long)status.timestamp_sample_baro);
	PX4_INFO("baro correction: error %.3f m  dh %.3f m  dvz %.3f m/s",
		 (double)status.baro_height_error_m,
		 (double)status.height_correction_m,
		 (double)status.vz_correction_m_s);

	PX4_INFO("vertical estimate: h_fused %.3f m  h_out %.3f m  diff %.4f m  vz %.3f m/s  (down positive)",
		 (double)status.height_m,
		 (double)status.h_out,
		 (double)status.hout_d,
		 (double)status.vz_m_s);
	PX4_INFO("output height: tau %.3f s", (double)_vertical.output().height_output_tau_s);

	PX4_INFO("baro samples: received %u  fused %u  invalid %u  dup %u",
		 (unsigned)status.baro_received_count,
		 (unsigned)status.baro_update_count,
		 (unsigned)status.baro_invalid_count,
		 (unsigned)status.baro_duplicate_count);
	PX4_INFO("baro zero resets: %u  interrupts: %u",
		 (unsigned)status.baro_zero_reset_count,
		 (unsigned)status.baro_interrupt_count);

	PX4_INFO("vertical skips: total %u  dt %u  stale %u  not ready %u",
		 (unsigned)status.vertical_skip_count,
		 (unsigned)status.vertical_skip_dt_count,
		 (unsigned)status.vertical_skip_stale_count,
		 (unsigned)status.vertical_skip_not_ready_count);
	PX4_INFO("last vertical skips: dt %s  stale %s  not ready %s",
		 status.vertical_skip_dt ? "yes" : "no",
		 status.vertical_skip_stale ? "yes" : "no",
		 status.vertical_skip_not_ready ? "yes" : "no");

	return 0;
}

int CustomEstimator::custom_command(int argc, char *argv[])
{
	return print_usage("unknown command");
}

int CustomEstimator::task_spawn(int argc, char *argv[])
{
	CustomEstimator *instance = new CustomEstimator();

	if (instance) {
		_object.store(instance);
		_task_id = task_id_is_work_queue;

		if (instance->init()) {
			return PX4_OK;
		}

	} else {
		PX4_ERR("alloc failed");
	}

	delete instance;
	_object.store(nullptr);
	_task_id = -1;

	return PX4_ERROR;
}

int CustomEstimator::print_usage(const char *reason)
{
	if (reason) {
		PX4_WARN("%s\n", reason);
	}

	PRINT_MODULE_DESCRIPTION(
		R"DESCR_STR(
### Description
Custom Mahony attitude and barometer vertical estimator running in parallel with EKF2.

Reads calibrated gyro/accelerometer data from sensor_combined and the selected,
PX4-compensated barometer from vehicle_air_data. Initializes roll/pitch after a
continuous 0.5 s static window, uses the Mahony gravity correction for attitude,
then projects the low-pass filtered specific force onto the local vertical axis.
A fixed 5 s static mean removes the AZ bias and the full AZ_debias drives the
vertical prediction. A 32-sample static mean of vehicle_air_data.baro_alt_meter
sets H0 and HB = H0 - baro_alt_meter (the same compensated altitude EKF2
consumes, down positive). After initialization every new valid barometer
sample is fused exactly once; the input rate is set by vehicle_air_data
(SENS_BARO_RATE, typically 20 Hz). The alpha-beta correction is:
h = h_pred + CUST_ALPHA * r, vz = vz_pred + CUST_BETA * r / dt_baro, where
r = HB - h_pred. With CUST_BETA = 0 the barometer only corrects height and
vertical speed is IMU-only. A least-squares slope over the recent 8-sample HB
window gives v_baro as a diagnostic; it never enters the velocity update.

A separate smoothed output height h_out is published. Every valid IMU update
adds exactly the same predicted displacement as the internal h_fused, then pulls
h_out toward h_fused with gain = 1 - exp(-dt_imu / CUST_HOUT_TAU). CUST_HOUT_TAU
= 0 publishes h_fused directly and reproduces the unfiltered curve. h_out is
reset to h_fused whenever the internal height is initialized or re-initialized.
Barometer corrections never write h_out directly, so a step is spread over the
following IMU samples. h_fused, vertical speed and the online bias keep using
the original update equations.

A slow online residual-acceleration bias removes the part of the vertical
acceleration that the 5 s startup mean did not capture. On each valid fused
barometer sample, b_online = clamp(b_online - CUST_AZ_KI * r * dt_baro,
-0.02, +0.02), and the prediction uses AZ_debias - b_online. Updates pause
while the estimate is not ready, while the barometer is stale, on the first
sample after a stale recovery, and when dt_baro is invalid or longer than
0.75 s. A device/calibration change clears b_online. CUST_AZ_KI = 0 disables
the loop and clears any accumulated bias, restoring the fixed-bias behavior.

EKF2 remains the source of vehicle_attitude/vehicle_local_position. This module
publishes custom_estimator_status for logging/diagnostics and one DEBUG_VECT at a
time for live QGC plots (CUST_QGC_MODE: 0 = CE_ATT roll/pitch, 1 = CE_VERT
h_out/vz/baro height). custom_estimator_status logs h_fused, h_out and their
difference separately.

### Examples
custom_estimator start
custom_estimator status
custom_estimator stop
param set CUST_QGC_MODE 1
param set CUST_AZ_KI 0.002
param set CUST_HOUT_TAU 0.05
)DESCR_STR");

	PRINT_MODULE_USAGE_NAME("custom_estimator", "estimator");
	PRINT_MODULE_USAGE_COMMAND("start");
	PRINT_MODULE_USAGE_DEFAULT_COMMANDS();

	return 0;
}

extern "C" __EXPORT int custom_estimator_main(int argc, char *argv[])
{
	return CustomEstimator::main(argc, argv);
}
