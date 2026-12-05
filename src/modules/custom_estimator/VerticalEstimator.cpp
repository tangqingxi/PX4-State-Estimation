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

#include "VerticalEstimator.hpp"

#include <cmath>

using matrix::Quatf;
using matrix::Vector3f;

namespace
{
constexpr int kSlopeIndexMask = VerticalEstimator::kBaroSlopeSamples - 1;
static_assert((VerticalEstimator::kBaroSlopeSamples &kSlopeIndexMask) == 0,
	      "slope window size must be a power of two");
} // namespace

float VerticalEstimator::clampf(float value, float lower, float upper)
{
	return value < lower ? lower : (value > upper ? upper : value);
}

void VerticalEstimator::setParameters(const Parameters &parameters)
{
	_parameters.alpha = clampf(parameters.alpha, 0.f, 1.f);
	_parameters.beta = clampf(parameters.beta, 0.f, 1.f);
	_parameters.az_ki = fmaxf(parameters.az_ki, 0.f);
	_parameters.height_output_tau_s = fmaxf(parameters.height_output_tau_s, 0.f);

	// Turning the loop off must remove any accumulated bias from the prediction
	// immediately, not only stop future updates.
	if (_parameters.az_ki <= 0.f) {
		_b_online = 0.f;
	}
}

void VerticalEstimator::reset()
{
	_output = Output{};

	_attitude_ready = false;
	_static_conditions = false;
	_az_raw = 0.f;
	_az_sum = 0.f;
	_az_window_s = 0.f;
	_az_samples = 0;
	_az_bias_ready = false;
	_az_bias = 0.f;
	_b_online = 0.f;
	_online_update_count = 0;
	_online_pause_count = 0;

	_baro_zero_ready = false;
	_altitude_zero = 0.f;
	_baro_zero_sum = 0.f;
	_baro_zero_count = 0;

	_last_baro_timestamp = 0;
	_last_applied_timestamp = 0;
	_baro_device_id = 0;
	_baro_calibration_count = 0;
	_have_baro_identity = false;
	_baro_interrupted = false;
	_baro_interrupt_count = 0;
	_last_altitude = 0.f;
	_baro_height = 0.f;
	_baro_vz = 0.f;
	_baro_slope_span_s = 0.f;
	_baro_vz_valid = false;
	_baro_dt_s = 0.f;
	_baro_height_error = 0.f;
	_height_correction = 0.f;
	_vz_correction = 0.f;

	clearSlopeWindow();

	_initialized = false;
	_baro_stale = false;
	_height = 0.f;
	_height_out = 0.f;
	_vz = 0.f;

	_baro_update_count = 0;
	_baro_rate_limited_count = 0;
	_baro_invalid_count = 0;
	_baro_duplicate_count = 0;
	_baro_zero_reset_count = 0;
	_vertical_skip_dt_count = 0;
	_vertical_skip_stale_count = 0;
	_vertical_skip_not_ready_count = 0;
}

void VerticalEstimator::syncHeightOutput()
{
	_height_out = _height;
}

void VerticalEstimator::updateHeightOutput(float delta_h_imu, float dt_imu_s)
{
	if (_parameters.height_output_tau_s <= 0.f) {
		// Direct output: reproduce the internal fused height exactly.
		_height_out = _height;
		return;
	}

	if (!std::isfinite(dt_imu_s) || dt_imu_s <= 0.f) {
		return;
	}

	// Apply exactly the same IMU-predicted displacement as h_fused, then pull
	// the output toward the internal height with one first-order step.
	_height_out += delta_h_imu;
	const float gain = 1.f - expf(-dt_imu_s / _parameters.height_output_tau_s);
	_height_out += gain * (_height - _height_out);
}

void VerticalEstimator::markOnlinePause(uint8_t reason)
{
	_output.az_online_updated = false;
	_output.az_online_pause_reason = reason;
	_online_pause_count++;
}

void VerticalEstimator::updateOnlineBias(float error, float dt_baro_s)
{
	if (_parameters.az_ki <= 0.f) {
		// Keep the disabled state authoritative even if the parameter changed
		// between barometer callbacks.
		_b_online = 0.f;
		markOnlinePause(kOnlinePauseDisabled);
		return;
	}

	if (!std::isfinite(dt_baro_s) || dt_baro_s <= 1e-4f || dt_baro_s > kMaxOnlineBiasDtS) {
		markOnlinePause(kOnlinePauseDt);
		return;
	}

	_b_online -= _parameters.az_ki * error * dt_baro_s;
	_b_online = clampf(_b_online, -kOnlineBiasLimit, kOnlineBiasLimit);

	_online_update_count++;
	_output.az_online_updated = true;
	_output.az_online_pause_reason = kOnlinePauseNone;
}

void VerticalEstimator::resetAzWindow()
{
	_az_sum = 0.f;
	_az_window_s = 0.f;
	_az_samples = 0;
}

void VerticalEstimator::resetBaroZero()
{
	if (_baro_zero_count > 0) {
		_baro_zero_reset_count++;
	}

	_baro_zero_sum = 0.f;
	_baro_zero_count = 0;
}

void VerticalEstimator::clearSlopeWindow()
{
	for (int i = 0; i < kBaroSlopeSamples; i++) {
		_slope_timestamp[i] = 0;
		_slope_height[i] = 0.f;
	}

	_slope_count = 0;
	_slope_head = 0;
	_baro_vz = 0.f;
	_baro_slope_span_s = 0.f;
	_baro_vz_valid = false;
}

void VerticalEstimator::pushSlopeSample(uint64_t timestamp_us, float height_m)
{
	_slope_timestamp[_slope_head] = timestamp_us;
	_slope_height[_slope_head] = height_m;
	_slope_head = (_slope_head + 1) & kSlopeIndexMask;

	if (_slope_count < kBaroSlopeSamples) {
		_slope_count++;
	}
}

void VerticalEstimator::computeBaroSlope()
{
	_baro_vz = 0.f;
	_baro_slope_span_s = 0.f;
	_baro_vz_valid = false;

	if (_slope_count < kMinBaroSlopeSamples) {
		return;
	}

	uint64_t reference_time = UINT64_MAX;

	for (int i = 0; i < _slope_count; i++) {
		if (_slope_timestamp[i] < reference_time) {
			reference_time = _slope_timestamp[i];
		}
	}

	double sum_t = 0.0;
	double sum_h = 0.0;
	double sum_tt = 0.0;
	double sum_th = 0.0;
	double t_min = 0.0;
	double t_max = 0.0;
	bool first = true;

	for (int i = 0; i < _slope_count; i++) {
		const double t = static_cast<double>(_slope_timestamp[i] - reference_time) * 1e-6;
		const double h = static_cast<double>(_slope_height[i]);

		sum_t += t;
		sum_h += h;
		sum_tt += t * t;
		sum_th += t * h;

		if (first) {
			t_min = t;
			t_max = t;
			first = false;

		} else {
			t_min = t < t_min ? t : t_min;
			t_max = t > t_max ? t : t_max;
		}
	}

	if (!(t_max - t_min > 1e-4)) {
		// All samples share one sampling instant; no slope can be fitted.
		return;
	}

	const double n = static_cast<double>(_slope_count);
	const double denominator = n * sum_tt - sum_t * sum_t;

	if (fabs(denominator) < 1e-9) {
		return;
	}

	const double slope = (n * sum_th - sum_t * sum_h) / denominator;

	if (!std::isfinite(slope)) {
		return;
	}

	_baro_vz = static_cast<float>(slope);
	_baro_slope_span_s = static_cast<float>(t_max - t_min);
	_baro_vz_valid = true;
}

VerticalEstimator::Output VerticalEstimator::updateImu(const ImuSample &sample)
{
	_output.imu_update_valid = false;
	_output.baro_update_valid = false;
	_output.baro_skip_invalid = false;
	_output.baro_skip_duplicate = false;
	_output.vertical_skip_dt = false;
	_output.vertical_skip_stale = false;
	_output.vertical_skip_not_ready = false;
	_output.az_online_updated = false;
	_output.az_online_pause_reason = kOnlinePauseNone;

	if (_parameters.az_ki <= 0.f) {
		_b_online = 0.f;
		_output.az_online_pause_reason = kOnlinePauseDisabled;
	}

	_attitude_ready = sample.attitude_ready;
	_static_conditions = sample.static_conditions;

	const bool sample_finite = std::isfinite(sample.dt_s)
				   && sample.q.isAllFinite()
				   && sample.accel_filt.isAllFinite();

	if (_attitude_ready && sample_finite) {
		const Vector3f local_accel = sample.q.rotateVector(sample.accel_filt);
		_az_raw = local_accel(2) + kGravity;

	} else {
		_az_raw = 0.f;
	}

	// Mark the estimate stale once the newest valid barometer sample is too old.
	if (_initialized && _last_baro_timestamp != 0
	    && sample.timestamp_us > _last_baro_timestamp + kBaroTimeoutUs) {

		if (!_baro_stale) {
			_baro_stale = true;
			// The old slope window describes a different altitude/time; do not use it again.
			// The first sample after recovery is always selected.
			clearSlopeWindow();
					_last_applied_timestamp = 0;
			_baro_dt_s = 0.f;
		}

		_output.az_online_updated = false;
		_output.az_online_pause_reason = kOnlinePauseStale;
	}

	// Fixed AZ bias: continuous static mean over the configured window.
	if (!_az_bias_ready) {
		if (_attitude_ready && sample.static_conditions && sample_finite
		    && sample.dt_s > 0.f && sample.dt_s <= kMaxAzDtS) {

			_az_sum += _az_raw;
			_az_window_s += sample.dt_s;
			_az_samples++;

			if (_az_window_s >= kAzBiasTimeS && _az_samples >= kMinAzBiasSamples) {
				_az_bias = _az_sum / static_cast<float>(_az_samples);
				_az_bias_ready = true;

				// The barometer may already have its zero; start the vertical filter here.
				if (_baro_zero_ready && !_initialized) {
					_height = _baro_height;
					_vz = 0.f;
					_initialized = true;
					syncHeightOutput();
				}
			}

		} else if (!sample.static_conditions || !_attitude_ready || !std::isfinite(sample.dt_s)
			   || sample.dt_s > kMaxAzDtS) {
			// The static window must be continuous.
			resetAzWindow();
		}
	}

	if (_az_bias_ready) {
		_output.az_debias_m_s2 = _az_raw - _az_bias;
		// The online residual bias is removed from the acceleration that drives
		// the next prediction step. With az_ki=0 it is forced to zero above.
		_output.az_pred_m_s2 = _output.az_debias_m_s2 - _b_online;

	} else {
		_output.az_debias_m_s2 = 0.f;
		_output.az_pred_m_s2 = 0.f;
	}

	// Propagate height/vertical speed with the full debiased vertical acceleration.
	if (_initialized) {
		if (_baro_stale) {
			_vertical_skip_stale_count++;
			_output.vertical_skip_stale = true;

		} else if (!_az_bias_ready) {
			_vertical_skip_not_ready_count++;
			_output.vertical_skip_not_ready = true;

		} else if (!sample_finite || sample.dt_s <= 0.f || sample.dt_s > kMaxAzDtS) {
			_vertical_skip_dt_count++;
			_output.vertical_skip_dt = true;

		} else {
			const float vz_pred = _vz + _output.az_pred_m_s2 * sample.dt_s;
			const float delta_h_imu = 0.5f * (_vz + vz_pred) * sample.dt_s;
			_height += delta_h_imu;
			_vz = vz_pred;
			updateHeightOutput(delta_h_imu, sample.dt_s);
			_output.imu_update_valid = true;
		}
	}

	fillOutput();
	return _output;
}

VerticalEstimator::Output VerticalEstimator::updateBaro(const BaroSample &sample)
{
	_output.baro_update_valid = false;
	_output.baro_skip_invalid = false;
	_output.baro_skip_duplicate = false;
	_output.baro_skip_rate = false;
	_output.az_online_updated = false;
	_output.az_online_pause_reason = kOnlinePauseNone;

	// A different barometer or a changed calibration invalidates the current zero,
	// slope window and vertical estimate. The zero is rebuilt from static samples.
	if (!_have_baro_identity) {
		if (sample.device_id != 0) {
			_baro_device_id = sample.device_id;
			_baro_calibration_count = sample.calibration_count;
			_have_baro_identity = true;
		}

	} else if (sample.device_id != 0
		   && (sample.device_id != _baro_device_id
		       || sample.calibration_count != _baro_calibration_count)) {

		_baro_device_id = sample.device_id;
		_baro_calibration_count = sample.calibration_count;
		_baro_interrupt_count++;
		_baro_interrupted = true;

		_baro_zero_ready = false;
		_baro_zero_sum = 0.f;
		_baro_zero_count = 0;
		clearSlopeWindow();
		_initialized = false;
		_baro_stale = false;
		_height = 0.f;
		_height_out = 0.f;
		_vz = 0.f;
		_baro_height = 0.f;
		_last_baro_timestamp = 0;
			_last_applied_timestamp = 0;
		_baro_dt_s = 0.f;
		_baro_height_error = 0.f;
		_height_correction = 0.f;
		_vz_correction = 0.f;

		// A different device or calibration may have a different residual bias.
		_b_online = 0.f;
		_output.az_online_pause_reason = kOnlinePauseInterrupt;
	}

	if (!std::isfinite(sample.altitude_m)
	    || sample.altitude_m < kBaroAltitudeMinM
	    || sample.altitude_m > kBaroAltitudeMaxM) {

		_baro_invalid_count++;
		_output.baro_skip_invalid = true;
		_output.az_online_pause_reason = kOnlinePauseInvalid;
		fillOutput();
		return _output;
	}

	if (_last_baro_timestamp != 0 && sample.timestamp_us <= _last_baro_timestamp) {
		_baro_duplicate_count++;
		_output.baro_skip_duplicate = true;
		_output.az_online_pause_reason = kOnlinePauseDuplicate;
		fillOutput();
		return _output;
	}

	_last_baro_timestamp = sample.timestamp_us;
	_last_altitude = sample.altitude_m;

	// Altitude zero H0: average the first 32 valid samples collected while still.
	// This uses every received sample; the same samples are fused after init.
	if (!_baro_zero_ready) {
		if (!_static_conditions) {
			resetBaroZero();
			markOnlinePause(kOnlinePauseNotReady);
			fillOutput();
			return _output;
		}

		_baro_zero_sum += sample.altitude_m;
		_baro_zero_count++;

		if (_baro_zero_count < static_cast<uint32_t>(kBaroZeroSamples)) {
			markOnlinePause(kOnlinePauseNotReady);
			fillOutput();
			return _output;
		}

		_altitude_zero = _baro_zero_sum / static_cast<float>(_baro_zero_count);
		_baro_zero_ready = true;
		_baro_interrupted = false;
		clearSlopeWindow();
	}

	// PX4 already gives the compensated altitude; only the sign/reference changes.
	_baro_height = _altitude_zero - sample.altitude_m;

	// Recovery after a barometer outage: rebuild from the new HB, keep H0.
	if (_baro_stale) {
		clearSlopeWindow();
		_baro_stale = false;
		_height = _baro_height;
		_vz = 0.f;
		syncHeightOutput();
		_last_applied_timestamp = sample.timestamp_us;
		_baro_dt_s = 0.f;
		_baro_height_error = 0.f;
		_height_correction = 0.f;
		_vz_correction = 0.f;
		_baro_update_count++;
		_output.baro_update_valid = true;

		if (_az_bias_ready) {
			_initialized = true;
		}

		pushSlopeSample(sample.timestamp_us, _baro_height);
		// One point cannot define a slope; v_baro stays invalid until the next sample.
		computeBaroSlope();
		// The recovery sample re-anchors height and zeroes vertical speed; do
		// not feed its artificial r into the online bias loop.
		markOnlinePause(kOnlinePauseRecovery);
		fillOutput();
		return _output;
	}

	// Every new valid sample is fused once. The duplicate-timestamp check above
	// already guarantees at-most-once handling. Samples that arrive before the
	// filter can initialize only advance the readiness state.
	if (!_initialized && !_az_bias_ready) {
		markOnlinePause(kOnlinePauseNotReady);
		fillOutput();
		return _output;
	}

	if (_last_applied_timestamp != 0 && sample.timestamp_us > _last_applied_timestamp) {
		_baro_dt_s = static_cast<float>(sample.timestamp_us - _last_applied_timestamp) * 1e-6f;

	} else {
		_baro_dt_s = 0.f;
	}

	_last_applied_timestamp = sample.timestamp_us;
	_baro_update_count++;
	_output.baro_update_valid = true;

	pushSlopeSample(sample.timestamp_us, _baro_height);
	computeBaroSlope(); // diagnostic only; v_baro never enters the velocity update

	if (!_initialized) {
		// The first fused HB initializes height and zeroes vertical speed.
		_height = _baro_height;
		_vz = 0.f;
		_initialized = true;
		syncHeightOutput();
		_baro_height_error = 0.f;
		_height_correction = 0.f;
		_vz_correction = 0.f;
		markOnlinePause(kOnlinePauseInit);
		fillOutput();
		return _output;
	}

	// Alpha-beta correction: both states use the same height error, and the IMU
	// prediction stays authoritative for vertical speed when beta is zero.
	const float height_pred = _height;
	const float vz_pred = _vz;
	const float error = _baro_height - height_pred;
	const float height_correction = _parameters.alpha * error;
	float vz_correction = 0.f;

	if (_baro_dt_s > 1e-4f && std::isfinite(_baro_dt_s)) {
		vz_correction = _parameters.beta * error / _baro_dt_s;
	}

	_height = height_pred + height_correction;
	_vz = vz_pred + vz_correction;

	_baro_height_error = error;
	_height_correction = height_correction;
	_vz_correction = vz_correction;

	// Use the pre-correction error and the actual fused-sample interval.
	updateOnlineBias(error, _baro_dt_s);

	fillOutput();
	return _output;
}

void VerticalEstimator::fillOutput()
{
	_output.az_bias_ready = _az_bias_ready;
	_output.baro_zero_ready = _baro_zero_ready;
	_output.vertical_ready = _initialized;
	_output.vertical_valid = _initialized && !_baro_stale;
	_output.baro_stale = _baro_stale;

	_output.az_raw_m_s2 = _az_raw;
	_output.az_bias_m_s2 = _az_bias;
	_output.az_online_bias_m_s2 = _b_online;
	_output.az_online_update_count = _online_update_count;
	_output.az_online_pause_count = _online_pause_count;
	_output.az_bias_samples = _az_samples;
	_output.az_bias_window_s = _az_window_s;

	_output.baro_alt_meter = _last_altitude;
	_output.baro_alt_zero_m = _altitude_zero;
	_output.baro_height_m = _baro_height;
	_output.baro_vz_m_s = _baro_vz;
	_output.baro_slope_span_s = _baro_slope_span_s;
	_output.baro_vz_valid = _baro_vz_valid;
	_output.timestamp_sample_baro = _last_applied_timestamp;
	_output.baro_dt_s = _baro_dt_s;
	_output.baro_height_error_m = _baro_height_error;
	_output.height_correction_m = _height_correction;
	_output.vz_correction_m_s = _vz_correction;
	_output.baro_device_id = _baro_device_id;
	_output.baro_calibration_count = _baro_calibration_count;
	_output.baro_interrupted = _baro_interrupted;
	_output.baro_interrupt_count = _baro_interrupt_count;

	if (_parameters.height_output_tau_s <= 0.f) {
		// tau = 0 publishes the internal fused height directly, so any barometer
		// correction is visible immediately and the original curve is reproduced.
		_height_out = _height;
	}

	_output.height_m = _height;
	_output.height_out_m = _height_out;
	_output.height_out_minus_fused_m = _height_out - _height;
	_output.height_output_tau_s = _parameters.height_output_tau_s;
	_output.vz_m_s = _vz;

	_output.baro_update_count = _baro_update_count;
	_output.baro_rate_limited_count = _baro_rate_limited_count;
	_output.baro_invalid_count = _baro_invalid_count;
	_output.baro_duplicate_count = _baro_duplicate_count;
	_output.baro_zero_reset_count = _baro_zero_reset_count;
	_output.baro_skip_count = _baro_invalid_count + _baro_duplicate_count
				  + _baro_rate_limited_count;

	_output.vertical_skip_count = _vertical_skip_dt_count + _vertical_skip_stale_count
				      + _vertical_skip_not_ready_count;
	_output.vertical_skip_dt_count = _vertical_skip_dt_count;
	_output.vertical_skip_stale_count = _vertical_skip_stale_count;
	_output.vertical_skip_not_ready_count = _vertical_skip_not_ready_count;

	// Per-call skip flags are managed by updateImu()/updateBaro().
}
