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

#include "AttitudeMahony.hpp"

#include <cmath>

using matrix::Eulerf;
using matrix::Quatf;
using matrix::Vector3f;
using matrix::wrap_pi;

namespace
{
float clampf(float value, float lower, float upper)
{
	return value < lower ? lower : (value > upper ? upper : value);
}
} // namespace

void AttitudeMahony::setParameters(const Parameters &parameters)
{
	_parameters.kp = clampf(parameters.kp, 0.f, 2.f);
	_parameters.accel_tau_s = fmaxf(parameters.accel_tau_s, 1e-6f);
	_parameters.static_time_s = fmaxf(parameters.static_time_s, 0.05f);
}

void AttitudeMahony::reset()
{
	_q = Quatf{};
	_accel_filt = Vector3f{};
	_gyro_prev = Vector3f{};
	_accel_prev_raw = Vector3f{};
	_static_accel_sum = Vector3f{};
	_last_correction = Vector3f{};

	_static_duration_s = 0.f;
	_trust = 0.f;
	_accel_norm_g = 0.f;
	_yaw_prev = 0.f;
	_yaw_unwrapped = 0.f;
	_static_samples = 0;
	_update_count = 0;
	_skip_count = 0;
	_gap_count = 0;
	_have_sample = false;
	_ready = false;
	_last_static_conditions = false;
}

AttitudeMahony::Output AttitudeMahony::update(float dt_s, const Vector3f &gyro_rad, const Vector3f &accel_m_s2)
{
	Output output{};
	output.kp = _parameters.kp;
	output.gyro_rad = gyro_rad;
	output.accel_raw = accel_m_s2;
	output.dt_s = dt_s;

	if (!std::isfinite(dt_s) || !gyro_rad.isAllFinite() || !accel_m_s2.isAllFinite()) {
		_skip_count++;
		output.update_skipped = true;
		output.invalid_dt = true;
		fillOutput(output);
		return output;
	}

	if (!_have_sample) {
		// The first sample only primes the filter; there is no interval to integrate yet.
		_have_sample = true;
		_accel_filt = accel_m_s2;
		_gyro_prev = gyro_rad;
		_accel_prev_raw = accel_m_s2;
		_accel_norm_g = accel_m_s2.length() / kGravity;
		_trust = computeTrust(_accel_norm_g);
		_last_static_conditions = staticConditions(gyro_rad, accel_m_s2, false);

		if (_last_static_conditions) {
			_static_accel_sum = accel_m_s2;
			_static_samples = 1;
			_static_duration_s = 0.f;

		} else {
			_static_accel_sum = Vector3f{};
			_static_samples = 0;
			_static_duration_s = 0.f;
		}

		fillOutput(output);
		return output;
	}

	if (dt_s <= 0.f) {
		// Duplicate or non-monotonic timestamp: do not advance the state.
		_skip_count++;
		output.update_skipped = true;
		output.invalid_dt = true;
		fillOutput(output);
		return output;
	}

	if (dt_s > kMaxUpdateDt) {
		// The document asks for the attitude update to be skipped above 50 ms and for the
		// integration endpoints to be rebuilt above 100 ms. Re-anchoring on every skipped
		// step also prevents the next averaging window from spanning the gap.
		_gap_count++;
		_skip_count++;
		output.update_skipped = true;
		output.large_gap = dt_s > kLargeGapDt;

		_gyro_prev = gyro_rad;
		_accel_prev_raw = accel_m_s2;
		_accel_filt = accel_m_s2;
		_accel_norm_g = accel_m_s2.length() / kGravity;
		_trust = computeTrust(_accel_norm_g);

		_static_accel_sum = Vector3f{};
		_static_samples = 0;
		_static_duration_s = 0.f;
		_last_static_conditions = staticConditions(gyro_rad, accel_m_s2, false);

		fillOutput(output);
		return output;
	}

	// First-order accelerometer low-pass: alpha = dt / (tau + dt).
	const float alpha = clampf(dt_s / (_parameters.accel_tau_s + dt_s), 0.f, 1.f);
	_accel_filt += (accel_m_s2 - _accel_filt) * alpha;

	_accel_norm_g = _accel_filt.length() / kGravity;
	_trust = computeTrust(_accel_norm_g);

	const bool static_conditions = staticConditions(gyro_rad, accel_m_s2, true);
	_last_static_conditions = static_conditions;

	if (!_ready) {
		if (static_conditions) {
			if (_static_samples == 0) {
				_static_accel_sum = Vector3f{};
				_static_duration_s = 0.f;
			}

			_static_accel_sum += accel_m_s2;
			_static_samples++;
			_static_duration_s += dt_s;

		} else {
			// The window must be continuous, so a single violating sample restarts it.
			_static_accel_sum = Vector3f{};
			_static_samples = 0;
			_static_duration_s = 0.f;
		}

		if (_static_duration_s >= _parameters.static_time_s && _static_samples >= kMinStaticSamples) {
			initialize(_static_accel_sum / static_cast<float>(_static_samples));
		}

		_accel_prev_raw = accel_m_s2;
		_gyro_prev = gyro_rad;
		fillOutput(output);
		return output;
	}

	// Gravity correction. e is dimensionless and points along the body rotation that
	// reduces the measured/predicted up-vector mismatch.
	Vector3f correction{};

	if (_accel_norm_g > 1e-3f) {
		const Vector3f up_pred = _q.rotateVectorInverse(Vector3f(0.f, 0.f, -1.f));
		const Vector3f accel_unit = _accel_filt / _accel_filt.length();
		correction = accel_unit % up_pred;
		correction *= _parameters.kp * _trust;
	}

	_last_correction = correction;

	// Adjacent gyro samples are averaged over the interval, as specified in the design note.
	const Vector3f omega = (_gyro_prev + gyro_rad) * 0.5f + correction;
	const Quatf q_last = _q;

	bool integrate = true;

	for (int axis = 0; axis < 3; axis++) {
		if (fabsf(omega(axis)) * dt_s > kMaxIntegralAngleRad) {
			integrate = false;
			break;
		}
	}

	if (integrate) {
		_q += _q.derivative1(omega) * dt_s;
		_q.normalize();

		if (!_q.isAllFinite()) {
			_q = q_last;
			integrate = false;
		}
	}

	if (integrate) {
		_update_count++;
		updateYawFromQuaternion();

	} else {
		_skip_count++;
		output.update_skipped = true;
	}

	_accel_prev_raw = accel_m_s2;
	_gyro_prev = gyro_rad;
	fillOutput(output);
	return output;
}

float AttitudeMahony::computeTrust(float accel_norm_g)
{
	if (accel_norm_g >= kTrustFullMinG && accel_norm_g <= kTrustFullMaxG) {
		return 1.f;
	}

	if (accel_norm_g >= kTrustZeroMinG && accel_norm_g < kTrustFullMinG) {
		return (accel_norm_g - kTrustZeroMinG) / (kTrustFullMinG - kTrustZeroMinG);
	}

	if (accel_norm_g > kTrustFullMaxG && accel_norm_g <= kTrustZeroMaxG) {
		return (kTrustZeroMaxG - accel_norm_g) / (kTrustZeroMaxG - kTrustFullMaxG);
	}

	return 0.f;
}

bool AttitudeMahony::staticConditions(const Vector3f &gyro_rad, const Vector3f &accel_m_s2,
				      bool check_accel_delta) const
{
	const float accel_norm_g = accel_m_s2.length() / kGravity;

	if (accel_norm_g < kStaticAccelMinG || accel_norm_g > kStaticAccelMaxG) {
		return false;
	}

	for (int axis = 0; axis < 3; axis++) {
		if (fabsf(gyro_rad(axis)) > kStaticGyroMax) {
			return false;
		}
	}

	if (check_accel_delta) {
		for (int axis = 0; axis < 3; axis++) {
			if (fabsf(accel_m_s2(axis) - _accel_prev_raw(axis)) > kStaticAccelDeltaMaxG * kGravity) {
				return false;
			}
		}
	}

	return true;
}

void AttitudeMahony::initialize(const Vector3f &mean_accel)
{
	const float accel_norm = mean_accel.length();

	if (accel_norm < 0.01f) {
		return;
	}

	// At rest a_meas = R(q)^T * [0, 0, -g]. With yaw fixed at zero:
	//   a_x =  sin(pitch)
	//   a_y = -sin(roll)  * cos(pitch)
	//   a_z = -cos(roll)  * cos(pitch)
	const Vector3f accel_unit = mean_accel / accel_norm;
	const float roll = atan2f(-accel_unit(1), -accel_unit(2));
	const float pitch = asinf(clampf(accel_unit(0), -1.f, 1.f));

	_q = Quatf(Eulerf(roll, pitch, 0.f));
	_q.normalize();

	if (!_q.isAllFinite()) {
		_q = Quatf{};
		return;
	}

	_ready = true;
	// Restart the low-pass from the same average used for the attitude so the
	// first corrected sample does not see a filter transient.
	_accel_filt = mean_accel;
	_accel_norm_g = accel_norm / kGravity;
	_trust = computeTrust(_accel_norm_g);
	_yaw_prev = 0.f;
	_yaw_unwrapped = 0.f;
}

void AttitudeMahony::updateYawFromQuaternion()
{
	const float yaw = Eulerf(_q)(2);
	_yaw_unwrapped += wrap_pi(yaw - _yaw_prev);
	_yaw_prev = yaw;
}

void AttitudeMahony::fillOutput(Output &output) const
{
	output.q = _q;
	output.accel_filt = _accel_filt;
	output.correction = _last_correction;
	output.trust = _trust;
	output.accel_norm_g = _accel_norm_g;
	output.static_time_s = _static_duration_s;
	output.static_conditions = _last_static_conditions;
	output.ready = _ready;
	output.update_count = _update_count;
	output.skip_count = _skip_count;
	output.gap_count = _gap_count;

	const Eulerf euler(_q);
	output.roll = euler(0);
	output.pitch = euler(1);
	output.yaw = euler(2);
	output.yaw_unwrapped = _yaw_unwrapped;
}
