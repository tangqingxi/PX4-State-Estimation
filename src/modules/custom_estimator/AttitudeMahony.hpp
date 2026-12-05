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

/**
 * @file AttitudeMahony.hpp
 *
 * Mahony attitude estimator with gravity-only (roll/pitch) correction.
 *
 * Conventions match PX4:
 *  - body frame is FRD (x forward, y right, z down)
 *  - local frame is NED-aligned, but yaw is zero at initialization
 *  - quaternion q rotates a body vector into the local frame (Hamilton, wxyz)
 *  - accelerometer measures specific force; at rest a_meas ~= R(q)^T * [0, 0, -g]
 *
 * The correction term is the same as PX4 attitude_estimator_q:
 *  - attitude_estimator_q: k = R(q)^T * [0, 0, 1] (earth down in body),
 *    corr = k x normalize(accel)
 *  - here: up_pred = R(q)^T * [0, 0, -1] = -k,
 *    e = normalize(accel) x up_pred = k x normalize(accel)
 * so the two formulations are algebraically identical.
 *
 * The implementation is intentionally free of uORB and PX4 scheduling so it can
 * be exercised with deterministic inputs on a host.
 */

#pragma once

#include <matrix/math.hpp>

#include <cstdint>

class AttitudeMahony
{
public:
	static constexpr float kGravity = 9.80665f;             ///< m/s^2
	static constexpr float kStaticAccelMinG = 0.70f;        ///< static window lower accel norm bound
	static constexpr float kStaticAccelMaxG = 1.30f;        ///< static window upper accel norm bound
	static constexpr float kStaticGyroMax = 0.10f;          ///< rad/s per axis
	static constexpr float kStaticAccelDeltaMaxG = 0.060f;  ///< g per axis between adjacent samples
	static constexpr float kTrustFullMinG = 0.85f;
	static constexpr float kTrustFullMaxG = 1.15f;
	static constexpr float kTrustZeroMinG = 0.70f;
	static constexpr float kTrustZeroMaxG = 1.30f;
	static constexpr float kMaxUpdateDt = 0.050f;           ///< skip attitude update above this step
	static constexpr float kLargeGapDt = 0.100f;            ///< re-anchor integration endpoints above this step
	static constexpr float kMaxIntegralAngleRad = 1.0f;     ///< per-axis angle per step
	static constexpr uint32_t kMinStaticSamples = 10;

	struct Parameters {
		float kp{0.5f};                 ///< Mahony proportional gain
		float accel_tau_s{0.005305f};   ///< accelerometer low-pass time constant
		float static_time_s{0.5f};      ///< continuous static window required for initialization
	};

	struct Output {
		matrix::Quatf q{};              ///< body-to-local quaternion
		matrix::Vector3f gyro_rad{};
		matrix::Vector3f accel_raw{};
		matrix::Vector3f accel_filt{};
		matrix::Vector3f correction{};  ///< Kp * trust * e, rad/s
		float roll{0.f};                ///< rad
		float pitch{0.f};               ///< rad
		float yaw{0.f};                 ///< rad, wrapped, relative to initialization heading
		float yaw_unwrapped{0.f};       ///< rad, continuous, relative to initialization heading
		float trust{0.f};               ///< 0..1 accelerometer correction confidence
		float accel_norm_g{0.f};
		float dt_s{0.f};                ///< measured step used for this update, 0 for the first sample
		float static_time_s{0.f};       ///< accumulated static window (or the window used to initialize)
		float kp{0.5f};
		uint32_t update_count{0};       ///< successful attitude propagation steps
		uint32_t skip_count{0};         ///< skipped attitude updates
		uint32_t gap_count{0};          ///< steps above kMaxUpdateDt
		bool ready{false};
		bool static_conditions{false};  ///< this sample satisfies the static criteria
		bool update_skipped{false};     ///< attitude update skipped on this sample
		bool large_gap{false};          ///< this sample exceeded kLargeGapDt
		bool invalid_dt{false};         ///< non-positive or non-finite dt (duplicate/invalid sample)
	};

	AttitudeMahony() = default;

	void setParameters(const Parameters &parameters);
	const Parameters &parameters() const { return _parameters; }

	/**
	 * Reset the filter state while keeping the configured parameters.
	 */
	void reset();

	/**
	 * Process one IMU sample.
	 *
	 * @param dt_s measured interval since the previous sample; ignored on the first sample
	 * @param gyro_rad body angular rate, FRD, rad/s
	 * @param accel_m_s2 body specific force, FRD, m/s^2
	 */
	Output update(float dt_s, const matrix::Vector3f &gyro_rad, const matrix::Vector3f &accel_m_s2);

private:
	static float computeTrust(float accel_norm_g);
	bool staticConditions(const matrix::Vector3f &gyro_rad, const matrix::Vector3f &accel_m_s2,
			      bool check_accel_delta) const;
	void initialize(const matrix::Vector3f &mean_accel);
	void fillOutput(Output &output) const;
	void updateYawFromQuaternion();

	Parameters _parameters{};

	matrix::Quatf _q{};
	matrix::Vector3f _accel_filt{};
	matrix::Vector3f _gyro_prev{};
	matrix::Vector3f _accel_prev_raw{};
	matrix::Vector3f _static_accel_sum{};
	matrix::Vector3f _last_correction{};

	float _static_duration_s{0.f};
	float _trust{0.f};
	float _accel_norm_g{0.f};
	float _yaw_prev{0.f};
	float _yaw_unwrapped{0.f};
	uint32_t _static_samples{0};
	uint32_t _update_count{0};
	uint32_t _skip_count{0};
	uint32_t _gap_count{0};
	bool _have_sample{false};
	bool _ready{false};
	bool _last_static_conditions{false};
};
