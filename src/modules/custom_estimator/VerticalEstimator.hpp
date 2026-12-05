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
 * @file VerticalEstimator.hpp
 *
 * Barometer / vertical-acceleration complementary filter.
 *
 * Conventions:
 *  - local frame is NED-like with Z pointing down (down is positive)
 *  - q rotates a body (FRD) vector into the local frame
 *  - specific force at rest is R(q)^T * [0, 0, -g]
 *
 * AZ_raw = (R(q) * a_filt)_z + g is therefore ~0 at rest. The static mean of
 * AZ_raw is used as a fixed bias and the full debiased acceleration,
 * AZ_pred = AZ_raw - bias, drives the vertical prediction.
 *
 * The barometer height is taken directly from vehicle_air_data.baro_alt_meter,
 * the same PX4-compensated altitude EKF2 consumes. A static mean of that
 * altitude gives H0 (sea-level-referenced), and HB = H0 - baro_alt_meter is
 * down positive. New barometer samples are fused at the vehicle_air_data rate
 * (SENS_BARO_RATE, typically 20 Hz); every valid new sample after initialization
 * is used once, with an alpha-beta correction:
 *
 *   r = HB - h_pred
 *   h = h_pred + alpha * r
 *   v = v_pred + beta * r / dt_baro
 *
 * A slow online residual-acceleration bias is layered on top:
 *
 *   b_online <- clamp(b_online - az_ki * r * dt_baro, -0.02, +0.02)
 *   AZ_pred  = AZ_debias - b_online
 *
 * b_online starts at zero and only updates on a valid barometer fusion with a
 * sane dt_baro. It is paused while the estimate is not ready,
 * while the barometer is stale, on the first sample after a stale recovery,
 * and when dt_baro is invalid or longer than 0.75 s. A barometer device or
 * calibration change clears it. Setting az_ki to 0 also clears it, restoring
 * the original fixed-bias behavior.
 *
 * A separate output height h_out is published while the internal fused height
 * h_fused above remains the state used for the residual and the alpha-beta /
 * online-bias updates. On every valid IMU propagation h_out receives exactly
 * the same predicted displacement as h_fused and is then pulled toward it:
 *
 *   h_out_pred = h_out + delta_h_imu
 *   gain       = 1 - exp(-dt_imu / tau_out)
 *   h_out      = h_out_pred + gain * (h_fused - h_out_pred)
 *
 * With tau_out = 0 the output is h_fused directly. Whenever the internal height
 * is (re)initialized - first vertical initialization, a barometer device or
 * calibration change, or a stale-barometer recovery - h_out is reset to the
 * same height. Barometer samples never write h_out directly, so an unconsumed
 * correction is carried into the following IMU samples.
 *
 * IMU samples always propagate height/vertical speed on their own sample
 * times. A straight line fitted to the recent HB samples provides v_baro,
 * which is a diagnostic only and never enters the velocity update.
 *
 * No uORB dependency, so the class can be exercised deterministically on a host.
 */

#pragma once

#include <matrix/math.hpp>

#include <cstdint>

class VerticalEstimator
{
public:
	static constexpr float kGravity = 9.80665f;              ///< m/s^2
	static constexpr float kAzBiasTimeS = 5.0f;              ///< static window used for the AZ bias
	static constexpr int kBaroZeroSamples = 32;              ///< samples averaged for the altitude zero
	static constexpr int kBaroSlopeSamples = 8;              ///< maximum samples in the slope fit
	static constexpr int kMinBaroSlopeSamples = 2;           ///< distinct samples needed for a slope
	static constexpr uint64_t kBaroTimeoutUs = 2500000;      ///< mark the estimate stale after 2.5 s without baro
	static constexpr uint64_t kMaxAzDtUs = 100000;           ///< skip integration if the last AZ is older than 100 ms
	static constexpr float kMaxAzDtS = 0.1f;
	static constexpr uint32_t kMinAzBiasSamples = 100;
	static constexpr float kBaroAltitudeMinM = -1000.f;      ///< sanity bounds for a baro altitude sample
	static constexpr float kBaroAltitudeMaxM = 20000.f;
	static constexpr float kOnlineBiasLimit = 0.02f;         ///< b_online clamp, m/s^2
	static constexpr float kMaxOnlineBiasDtS = 0.75f;        ///< pause online updates above this dt_baro

	// Per-fusion online-bias status. 0 means the fusion updated b_online.
	static constexpr uint8_t kOnlinePauseNone = 0;
	static constexpr uint8_t kOnlinePauseNotReady = 1;
	static constexpr uint8_t kOnlinePauseStale = 2;
	static constexpr uint8_t kOnlinePauseRecovery = 3;
	static constexpr uint8_t kOnlinePauseDt = 4;
	static constexpr uint8_t kOnlinePauseDisabled = 5;
	static constexpr uint8_t kOnlinePauseInvalid = 6;
	static constexpr uint8_t kOnlinePauseDuplicate = 7;
	static constexpr uint8_t kOnlinePauseInterrupt = 8;
	static constexpr uint8_t kOnlinePauseInit = 9;

	struct Parameters {
		float alpha{0.20f};               ///< height correction gain per fused baro sample
		float beta{0.01f};                ///< vertical-speed correction gain (0 = IMU-only velocity)
		float az_ki{0.002f};              ///< online residual-acceleration bias gain; 0 disables
		float height_output_tau_s{0.05f}; ///< output-height smoothing time constant; 0 = h_fused directly
	};

	struct ImuSample {
		uint64_t timestamp_us{0};         ///< accelerometer sample time
		matrix::Quatf q{};                ///< body-to-local quaternion
		matrix::Vector3f accel_filt{};    ///< low-pass filtered specific force, FRD, m/s^2
		bool attitude_ready{false};
		bool static_conditions{false};
		float dt_s{0.f};                  ///< interval since the previous accelerometer sample
	};

	struct BaroSample {
		uint64_t timestamp_us{0};         ///< vehicle_air_data.timestamp_sample
		float altitude_m{0.f};            ///< vehicle_air_data.baro_alt_meter (PX4 compensated, MSL)
		uint32_t device_id{0};            ///< vehicle_air_data.baro_device_id
		uint8_t calibration_count{0};     ///< vehicle_air_data.calibration_count
	};

	struct Output {
		// Readiness
		bool az_bias_ready{false};
		bool baro_zero_ready{false};
		bool vertical_ready{false};
		bool vertical_valid{false};
		bool baro_stale{false};

		// Vertical acceleration
		float az_raw_m_s2{0.f};
		float az_bias_m_s2{0.f};
		float az_debias_m_s2{0.f};
		float az_pred_m_s2{0.f};         ///< AZ_debias - b_online; actual acceleration entering the prediction
		float az_online_bias_m_s2{0.f};  ///< b_online residual acceleration bias
		bool az_online_updated{false};   ///< this barometer fusion updated b_online
		uint8_t az_online_pause_reason{kOnlinePauseNone}; ///< why this fusion did not update b_online
		uint32_t az_online_update_count{0};
		uint32_t az_online_pause_count{0};
		uint32_t az_bias_samples{0};
		float az_bias_window_s{0.f};

		// Barometer
		float baro_alt_meter{0.f};       ///< latest accepted vehicle_air_data.baro_alt_meter
		float baro_alt_zero_m{0.f};      ///< H0, static mean of baro_alt_meter
		float baro_height_m{0.f};        ///< HB = H0 - baro_alt_meter, down positive
		float baro_vz_m_s{0.f};
		float baro_slope_span_s{0.f};    ///< time actually covered by the slope window
		bool baro_vz_valid{false};
		bool baro_update_valid{false};    ///< this call fused a baro sample
		bool baro_skip_rate{false};       ///< legacy field; always false now that every valid sample is fused
		uint64_t timestamp_sample_baro{0}; ///< timestamp_sample of the last fused sample
		float baro_dt_s{0.f};            ///< actual interval between fused samples
		float baro_height_error_m{0.f};  ///< r = HB - h_pred at the last fused sample
		float height_correction_m{0.f};  ///< alpha * r applied by the last fusion
		float vz_correction_m_s{0.f};    ///< beta * r / dt_baro applied by the last fusion
		uint32_t baro_device_id{0};
		uint8_t baro_calibration_count{0};
		bool baro_interrupted{false};     ///< device/calibration changed; zero must be rebuilt
		uint32_t baro_interrupt_count{0};

		// Vertical estimate (down positive)
		float height_m{0.f};              ///< internal fused height h_fused
		float height_out_m{0.f};          ///< smoothed published height h_out
		float height_out_minus_fused_m{0.f}; ///< h_out - h_fused
		float height_output_tau_s{0.f};   ///< tau_out used for the current output
		float vz_m_s{0.f};
		bool imu_update_valid{false};     ///< this call propagated height/vertical speed

		// Counters and last-sample skip reasons
		uint32_t baro_update_count{0};   ///< valid samples fused
		uint32_t baro_skip_count{0};
		uint32_t baro_rate_limited_count{0}; ///< legacy field; always 0 (no internal rate gate)
		uint32_t baro_invalid_count{0};
		uint32_t baro_duplicate_count{0};
		uint32_t baro_zero_reset_count{0};
		uint32_t vertical_skip_count{0};
		uint32_t vertical_skip_dt_count{0};
		uint32_t vertical_skip_stale_count{0};
		uint32_t vertical_skip_not_ready_count{0};

		bool baro_skip_invalid{false};
		bool baro_skip_duplicate{false};
		bool vertical_skip_dt{false};
		bool vertical_skip_stale{false};
		bool vertical_skip_not_ready{false};
	};

	VerticalEstimator() = default;

	void setParameters(const Parameters &parameters);
	const Parameters &parameters() const { return _parameters; }

	/**
	 * Clear all filter state while keeping the configured parameters.
	 */
	void reset();

	/**
	 * Process one accelerometer/attitude sample. Updates the AZ bias window and
	 * propagates height/vertical speed.
	 */
	Output updateImu(const ImuSample &sample);

	/**
	 * Process one barometer sample. Every new valid sample updates H0 while it
	 * is being built and, once the estimate is initialized, enters the slope
	 * window and the alpha-beta correction. Each sample is used at most once
	 * (non-increasing timestamps are rejected as duplicates). There is no
	 * internal 250 ms selection gate; the input rate is set by vehicle_air_data
	 * (SENS_BARO_RATE, typically 20 Hz).
	 */
	Output updateBaro(const BaroSample &sample);

	const Output &output() const { return _output; }

private:
	static float clampf(float value, float lower, float upper);
	void resetAzWindow();
	void resetBaroZero();
	void clearSlopeWindow();
	void pushSlopeSample(uint64_t timestamp_us, float height_m);
	void computeBaroSlope();
	void fillOutput();
	void markOnlinePause(uint8_t reason);
	void updateOnlineBias(float error, float dt_baro_s);
	void syncHeightOutput();
	void updateHeightOutput(float delta_h_imu, float dt_imu_s);

	Parameters _parameters{};
	Output _output{};

	// Vertical acceleration
	bool _attitude_ready{false};
	bool _static_conditions{false};
	float _az_raw{0.f};
	float _az_sum{0.f};
	float _az_window_s{0.f};
	uint32_t _az_samples{0};
	bool _az_bias_ready{false};
	float _az_bias{0.f};
	float _b_online{0.f};
	uint32_t _online_update_count{0};
	uint32_t _online_pause_count{0};

	// Barometer zero (H0, static mean of baro_alt_meter)
	bool _baro_zero_ready{false};
	float _altitude_zero{0.f};
	float _baro_zero_sum{0.f};
	uint32_t _baro_zero_count{0};

	// Barometer samples
	uint64_t _last_baro_timestamp{0};       ///< newest valid sample received
	uint64_t _last_applied_timestamp{0};    ///< newest sample that initialized or fused
	uint32_t _baro_device_id{0};
	uint8_t _baro_calibration_count{0};
	bool _have_baro_identity{false};
	bool _baro_interrupted{false};
	uint32_t _baro_interrupt_count{0};
	float _last_altitude{0.f};
	float _baro_height{0.f};
	float _baro_vz{0.f};
	float _baro_slope_span_s{0.f};
	bool _baro_vz_valid{false};
	float _baro_dt_s{0.f};
	float _baro_height_error{0.f};
	float _height_correction{0.f};
	float _vz_correction{0.f};

	// Slope window (ring buffer)
	uint64_t _slope_timestamp[kBaroSlopeSamples] {};
	float _slope_height[kBaroSlopeSamples] {};
	int _slope_count{0};
	int _slope_head{0};

	// Vertical filter
	bool _initialized{false};
	bool _baro_stale{false};
	float _height{0.f};      ///< internal fused height h_fused
	float _height_out{0.f};  ///< smoothed output height h_out
	float _vz{0.f};

	// Counters
	uint32_t _baro_update_count{0};
	uint32_t _baro_rate_limited_count{0};   ///< legacy counter, kept at 0
	uint32_t _baro_invalid_count{0};
	uint32_t _baro_duplicate_count{0};
	uint32_t _baro_zero_reset_count{0};
	uint32_t _vertical_skip_dt_count{0};
	uint32_t _vertical_skip_stale_count{0};
	uint32_t _vertical_skip_not_ready_count{0};
};
