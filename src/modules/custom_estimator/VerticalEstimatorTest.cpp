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
 * Deterministic host tests for the custom vertical estimator.
 *
 * Run with: make tests TESTFILTER=VerticalEstimator
 */

#include <gtest/gtest.h>
#include <matrix/math.hpp>

#include <cmath>

#include "VerticalEstimator.hpp"

using matrix::Eulerf;
using matrix::Quatf;
using matrix::Vector3f;

namespace
{
constexpr float kDt = 0.005f;           // 200 Hz IMU
constexpr int kBaroEvery = 50;          // test barometer rate, 4 Hz
constexpr float kH0 = 100.f;            // static baro_alt_meter used as H0

class Rig
{
public:
	VerticalEstimator estimator;
	uint64_t now_us{0};
	float altitude{kH0};
	uint32_t baro_device_id{1};
	uint8_t baro_calibration_count{0};
	Quatf q{};
	Vector3f accel_sf{0.f, 0.f, -VerticalEstimator::kGravity};

	void setTilt(float roll, float pitch)
	{
		q = Quatf(Eulerf(roll, pitch, 0.f));
		// At rest: a_body = R(q)^T * [0, 0, -g].
		accel_sf = q.rotateVectorInverse(Vector3f(0.f, 0.f, -VerticalEstimator::kGravity));
	}

	void imu(float dt = kDt, bool static_conditions = true)
	{
		VerticalEstimator::ImuSample sample;
		sample.timestamp_us = now_us;
		sample.q = q;
		sample.accel_filt = accel_sf;
		sample.attitude_ready = true;
		sample.static_conditions = static_conditions;
		sample.dt_s = dt;
		estimator.updateImu(sample);
		now_us += static_cast<uint64_t>(dt * 1e6f + 0.5f);
	}

	void baro(float altitude_m)
	{
		VerticalEstimator::BaroSample sample;
		sample.timestamp_us = now_us;
		sample.altitude_m = altitude_m;
		sample.device_id = baro_device_id;
		sample.calibration_count = baro_calibration_count;
		estimator.updateBaro(sample);
	}

	void run(float seconds, bool with_baro = true)
	{
		const int steps = static_cast<int>(seconds / kDt + 0.5f);

		for (int i = 0; i < steps; i++) {
			imu();

			if (with_baro && ((i % kBaroEvery) == (kBaroEvery - 1))) {
				baro(altitude);
			}
		}
	}

	const VerticalEstimator::Output &out() const { return estimator.output(); }
};
} // namespace

TEST(VerticalEstimator, StaticInitializesAllStages)
{
	Rig rig;
	rig.run(10.f);

	const auto &out = rig.out();
	EXPECT_TRUE(out.az_bias_ready);
	EXPECT_TRUE(out.baro_zero_ready);
	EXPECT_TRUE(out.vertical_ready);
	EXPECT_TRUE(out.vertical_valid);
	EXPECT_FALSE(out.baro_stale);

	EXPECT_NEAR(out.az_raw_m_s2, 0.f, 1e-3f);
	EXPECT_NEAR(out.az_bias_m_s2, 0.f, 1e-3f);
	EXPECT_NEAR(out.az_pred_m_s2, 0.f, 1e-3f);
	EXPECT_NEAR(rig.estimator.parameters().alpha, 0.20f, 1e-6f);
	EXPECT_NEAR(rig.estimator.parameters().beta, 0.01f, 1e-6f);
	EXPECT_NEAR(out.baro_alt_zero_m, kH0, 1e-3f);
	EXPECT_NEAR(out.baro_height_m, 0.f, 1e-3f);
	EXPECT_NEAR(out.height_m, 0.f, 1e-3f);
	EXPECT_NEAR(out.vz_m_s, 0.f, 1e-3f);
}

TEST(VerticalEstimator, TiltedStaticBiasIsZero)
{
	Rig rig;
	rig.setTilt(0.35f, -0.20f);
	rig.run(6.f);

	const auto &out = rig.out();
	EXPECT_TRUE(out.az_bias_ready);
	EXPECT_NEAR(out.az_raw_m_s2, 0.f, 1e-3f);
	EXPECT_NEAR(out.az_bias_m_s2, 0.f, 1e-3f);
}

TEST(VerticalEstimator, AltitudeRiseMeansUpwardMotion)
{
	Rig rig;
	rig.run(10.f);

	ASSERT_TRUE(rig.out().vertical_ready);

	// Increase baro_alt_meter by 1 m every 0.25 s: HB decreases by 1 m per sample.
	for (int i = 0; i < 6; i++) {
		rig.run(0.25f, false);
		rig.altitude += 1.f;
		rig.baro(rig.altitude);
	}

	const auto &out = rig.out();
	EXPECT_TRUE(out.baro_vz_valid);
	EXPECT_LT(out.baro_height_m, -3.0f);
	EXPECT_LT(out.baro_vz_m_s, -2.0f);
	EXPECT_LT(out.height_m, -1.0f);
	EXPECT_LT(out.vz_m_s, 0.f);
}

TEST(VerticalEstimator, FullAccelerationDrivesHeightAndSpeed)
{
	Rig rig;
	rig.run(10.f);

	ASSERT_TRUE(rig.out().vertical_ready);
	ASSERT_NEAR(rig.out().vz_m_s, 0.f, 1e-4f);

	// Specific force = -g + a_down with a_down = 1 m/s^2. The full debiased
	// acceleration (scale 1.0) must enter the prediction.
	rig.accel_sf = Vector3f(0.f, 0.f, -VerticalEstimator::kGravity + 1.f);
	rig.run(1.f, false);

	const auto &out = rig.out();
	EXPECT_TRUE(out.vertical_valid);
	EXPECT_NEAR(out.az_pred_m_s2, 1.0f, 1e-4f);
	EXPECT_NEAR(out.vz_m_s, 1.0f, 2e-3f);
	EXPECT_NEAR(out.height_m, 0.5f, 2e-3f);
}

TEST(VerticalEstimator, BetaZeroCorrectsHeightOnly)
{
	Rig rig;
	VerticalEstimator::Parameters parameters;
	parameters.alpha = 0.20f;
	parameters.beta = 0.0f;
	rig.estimator.setParameters(parameters);
	rig.run(10.f);
	ASSERT_TRUE(rig.out().vertical_ready);
	ASSERT_NEAR(rig.out().vz_m_s, 0.f, 1e-4f);

	// Wait for a selected sample slot, then step HB by +2 m with beta = 0.
	rig.run(0.25f, false);
	rig.altitude = kH0 - 2.f;
	rig.baro(rig.altitude);

	const auto &out = rig.out();
	EXPECT_NEAR(out.baro_height_error_m, 2.f, 1e-4f);
	EXPECT_NEAR(out.height_correction_m, 0.4f, 1e-4f);
	EXPECT_NEAR(out.height_m, 0.4f, 1e-4f);
	EXPECT_NEAR(out.vz_correction_m_s, 0.f, 1e-9f);
	EXPECT_NEAR(out.vz_m_s, 0.f, 1e-6f);
}

TEST(VerticalEstimator, AlphaBetaAppliesBothCorrections)
{
	Rig rig;
	VerticalEstimator::Parameters parameters;
	parameters.alpha = 0.20f;
	parameters.beta = 0.01f;
	rig.estimator.setParameters(parameters);
	rig.run(10.f);
	ASSERT_TRUE(rig.out().vertical_ready);

	rig.run(0.25f, false);
	rig.altitude = kH0 - 2.f;
	rig.baro(rig.altitude);

	const auto &out = rig.out();
	EXPECT_NEAR(out.baro_dt_s, 0.25f, 1e-4f);
	EXPECT_NEAR(out.baro_height_error_m, 2.f, 1e-4f);
	EXPECT_NEAR(out.height_correction_m, 0.4f, 1e-4f);
	EXPECT_NEAR(out.vz_correction_m_s, 0.08f, 1e-5f);
	EXPECT_NEAR(out.height_m, 0.4f, 1e-4f);
	EXPECT_NEAR(out.vz_m_s, 0.08f, 1e-5f);
}

TEST(VerticalEstimator, EveryValidBaroSampleIsFusedAt20Hz)
{
	Rig rig;
	rig.run(10.f);
	ASSERT_TRUE(rig.out().vertical_ready);

	const uint32_t fused_before = rig.out().baro_update_count;
	const uint32_t gated_before = rig.out().baro_rate_limited_count;

	// 20 samples at 50 ms (~20 Hz): after initialization every valid new sample
	// must be fused exactly once; there is no internal 250 ms gate.
	for (int i = 0; i < 20; i++) {
		rig.run(0.05f, false);
		rig.altitude = kH0 - 0.001f * static_cast<float>(i + 1);
		rig.baro(rig.altitude);
	}

	const auto &out = rig.out();
	EXPECT_EQ(out.baro_update_count - fused_before, 20u);
	EXPECT_EQ(out.baro_rate_limited_count - gated_before, 0u);
	EXPECT_NEAR(out.baro_dt_s, 0.05f, 1e-4f);
	EXPECT_EQ(out.baro_vz_valid, true);
	EXPECT_NEAR(out.baro_height_m, 0.020f, 1e-3f);
}

TEST(VerticalEstimator, BaroSlopeUsesSampleTimes)
{
	Rig rig;
	rig.run(8.f);

	ASSERT_TRUE(rig.out().baro_zero_ready);

	// Linear height ramp: 0.5, 1.0, 1.5 m at 0.25 s spacing -> slope 2 m/s.
	const float heights[] = {0.5f, 1.0f, 1.5f};

	for (float h : heights) {
		rig.run(0.25f, false);
		rig.baro(kH0 - h);
	}

	const auto &out = rig.out();
	EXPECT_TRUE(out.baro_vz_valid);
	EXPECT_NEAR(out.baro_vz_m_s, 2.0f, 0.02f);
	EXPECT_NEAR(out.baro_height_m, 1.5f, 1e-3f);
	// The slope window was cleared when the 32-sample zero completed, so only the
	// samples collected after that are in it: 3 intervals at 0.25 s.
	EXPECT_NEAR(out.baro_slope_span_s, 0.75f, 1e-3f);
}

TEST(VerticalEstimator, BaroTimeoutAndRecovery)
{
	Rig rig;
	rig.run(10.f);
	ASSERT_TRUE(rig.out().vertical_ready);

	// No barometer samples for 3 s: the estimate is marked stale and frozen.
	rig.run(3.f, false);

	auto out = rig.out();
	EXPECT_TRUE(out.baro_stale);
	EXPECT_FALSE(out.vertical_valid);
	EXPECT_GT(out.vertical_skip_stale_count, 0u);

	// A new sample restarts from the new HB and clears the old slope window.
	rig.altitude = kH0 + 10.f;
	rig.baro(rig.altitude);

	out = rig.out();
	EXPECT_FALSE(out.baro_stale);
	EXPECT_TRUE(out.vertical_valid);
	EXPECT_NEAR(out.height_m, -10.f, 1e-3f);
	EXPECT_NEAR(out.vz_m_s, 0.f, 1e-4f);
	EXPECT_FALSE(out.baro_vz_valid);
}

TEST(VerticalEstimator, AzBiasWindowMustBeContinuous)
{
	Rig rig;
	rig.run(3.f);
	EXPECT_FALSE(rig.out().az_bias_ready);

	// One moving sample restarts the 5 s window.
	rig.imu(kDt, false);
	rig.run(4.f);
	EXPECT_FALSE(rig.out().az_bias_ready);

	rig.run(1.2f);
	EXPECT_TRUE(rig.out().az_bias_ready);
}

TEST(VerticalEstimator, InvalidAndDuplicateBaroSamplesAreSkipped)
{
	Rig rig;
	rig.run(8.f);
	ASSERT_TRUE(rig.out().baro_zero_ready);

	const uint32_t accepted_before = rig.out().baro_update_count;
	rig.baro(1e6f); // outside the plausible altitude range
	EXPECT_TRUE(rig.out().baro_skip_invalid);
	EXPECT_EQ(rig.out().baro_invalid_count, 1u);
	EXPECT_EQ(rig.out().baro_update_count, accepted_before);

	// Same timestamp as the last accepted sample.
	rig.baro(kH0);
	EXPECT_TRUE(rig.out().baro_skip_duplicate);
	EXPECT_EQ(rig.out().baro_duplicate_count, 1u);
	EXPECT_EQ(rig.out().baro_update_count, accepted_before);
}

TEST(VerticalEstimator, BaroDeviceChangeInterruptsAndRebuildsZero)
{
	Rig rig;
	rig.run(10.f);
	ASSERT_TRUE(rig.out().vertical_ready);

	rig.baro_device_id = 2;
	rig.altitude = 50.f;
	rig.baro(rig.altitude);

	auto out = rig.out();
	EXPECT_TRUE(out.baro_interrupted);
	EXPECT_FALSE(out.baro_zero_ready);
	EXPECT_FALSE(out.vertical_ready);
	EXPECT_FALSE(out.vertical_valid);
	EXPECT_EQ(out.baro_device_id, 2u);
	EXPECT_EQ(out.baro_interrupt_count, 1u);

	// Rebuild the zero from 32 static samples at 4 Hz.
	rig.run(8.f);

	out = rig.out();
	EXPECT_FALSE(out.baro_interrupted);
	EXPECT_TRUE(out.baro_zero_ready);
	EXPECT_TRUE(out.vertical_ready);
	EXPECT_NEAR(out.baro_alt_zero_m, 50.f, 1e-3f);
	EXPECT_NEAR(out.height_m, 0.f, 1e-3f);
}

TEST(VerticalEstimator, BaroCalibrationChangeInterrupts)
{
	Rig rig;
	rig.run(10.f);
	ASSERT_TRUE(rig.out().vertical_ready);

	rig.baro_calibration_count = 1;
	rig.baro(kH0);

	const auto &out = rig.out();
	EXPECT_TRUE(out.baro_interrupted);
	EXPECT_EQ(out.baro_interrupt_count, 1u);
	EXPECT_EQ(out.baro_calibration_count, 1u);
	EXPECT_FALSE(out.vertical_valid);
}

TEST(VerticalEstimator, LargeImuStepSkipsIntegration)
{
	Rig rig;
	rig.run(10.f);
	ASSERT_TRUE(rig.out().vertical_ready);

	const float height_before = rig.out().height_m;
	const float vz_before = rig.out().vz_m_s;

	rig.imu(0.2f);

	const auto &out = rig.out();
	EXPECT_TRUE(out.vertical_skip_dt);
	EXPECT_EQ(out.vertical_skip_dt_count, 1u);
	EXPECT_FALSE(out.imu_update_valid);
	EXPECT_NEAR(out.height_m, height_before, 1e-6f);
	EXPECT_NEAR(out.vz_m_s, vz_before, 1e-6f);
}

TEST(VerticalEstimator, OnlineBiasDefaultGainIsConfigured)
{
	Rig rig;
	EXPECT_NEAR(rig.estimator.parameters().az_ki, 0.002f, 1e-9f);
	EXPECT_NEAR(rig.estimator.parameters().alpha, 0.20f, 1e-9f);
	EXPECT_NEAR(rig.estimator.parameters().beta, 0.01f, 1e-9f);
}

TEST(VerticalEstimator, OnlineBiasPositiveResidualDirection)
{
	Rig rig;
	VerticalEstimator::Parameters parameters;
	parameters.alpha = 0.20f;
	parameters.beta = 0.01f;
	parameters.az_ki = 0.005f;
	rig.estimator.setParameters(parameters);

	rig.run(10.f);
	ASSERT_TRUE(rig.out().vertical_ready);
	EXPECT_NEAR(rig.out().az_online_bias_m_s2, 0.f, 1e-6f);

	// The startup fixed bias was learned with no residual. Add +30 mg of
	// residual vertical acceleration; the online loop must learn a positive
	// correction.
	rig.accel_sf(2) += 0.03f;
	rig.run(60.f);

	// Run one more IMU step so AZ_pred is evaluated with the latest b_online.
	rig.imu();

	const auto &out = rig.out();
	EXPECT_GT(out.az_online_bias_m_s2, 0.003f);
	EXPECT_LE(out.az_online_bias_m_s2, VerticalEstimator::kOnlineBiasLimit + 1e-6f);
	EXPECT_GT(out.az_online_update_count, 0u);
	EXPECT_NEAR(out.az_pred_m_s2, out.az_debias_m_s2 - out.az_online_bias_m_s2, 1e-6f);
	EXPECT_NEAR(out.az_debias_m_s2, 0.03f, 1e-4f);

	// A Ki=0 control with the same residual must drift at least as much.
	Rig control;
	VerticalEstimator::Parameters control_parameters;
	control_parameters.alpha = 0.20f;
	control_parameters.beta = 0.01f;
	control_parameters.az_ki = 0.0f;
	control.estimator.setParameters(control_parameters);
	control.run(10.f);
	control.accel_sf(2) += 0.03f;
	control.run(60.f);
	control.imu();

	EXPECT_NEAR(control.out().az_online_bias_m_s2, 0.f, 1e-9f);
	EXPECT_LT(std::fabs(out.vz_m_s), std::fabs(control.out().vz_m_s));
}

TEST(VerticalEstimator, OnlineBiasNegativeResidualDirection)
{
	Rig rig;
	VerticalEstimator::Parameters parameters;
	parameters.alpha = 0.20f;
	parameters.beta = 0.01f;
	parameters.az_ki = 0.005f;
	rig.estimator.setParameters(parameters);

	rig.run(10.f);
	ASSERT_TRUE(rig.out().vertical_ready);
	rig.accel_sf(2) -= 0.03f;
	rig.run(60.f);
	rig.imu();

	const auto &out = rig.out();
	EXPECT_LT(out.az_online_bias_m_s2, -0.003f);
	EXPECT_GE(out.az_online_bias_m_s2, -VerticalEstimator::kOnlineBiasLimit - 1e-6f);
	EXPECT_NEAR(out.az_pred_m_s2, out.az_debias_m_s2 - out.az_online_bias_m_s2, 1e-6f);
}

TEST(VerticalEstimator, OnlineBiasLimitClampsPositiveAndNegative)
{
	Rig rig;
	VerticalEstimator::Parameters parameters;
	parameters.alpha = 0.20f;
	parameters.beta = 0.01f;
	parameters.az_ki = 0.05f;
	rig.estimator.setParameters(parameters);

	rig.run(10.f);
	ASSERT_TRUE(rig.out().vertical_ready);

	// A large residual must not push b_online past +0.02 m/s^2.
	rig.accel_sf(2) += 0.20f;
	rig.run(30.f);
	rig.imu();
	EXPECT_NEAR(rig.out().az_online_bias_m_s2, VerticalEstimator::kOnlineBiasLimit, 1e-4f);

	// Reverse the residual; the clamp must stop at -0.02 m/s^2.
	rig.accel_sf(2) -= 0.40f;
	rig.run(60.f);
	rig.imu();
	EXPECT_NEAR(rig.out().az_online_bias_m_s2, -VerticalEstimator::kOnlineBiasLimit, 1e-4f);
}

TEST(VerticalEstimator, OnlineBiasZeroKiClearsAccumulatedBias)
{
	Rig rig;
	VerticalEstimator::Parameters parameters;
	parameters.alpha = 0.20f;
	parameters.beta = 0.01f;
	parameters.az_ki = 0.005f;
	rig.estimator.setParameters(parameters);

	rig.run(10.f);
	ASSERT_TRUE(rig.out().vertical_ready);
	rig.accel_sf(2) += 0.03f;
	rig.run(30.f);
	ASSERT_GT(rig.out().az_online_bias_m_s2, 0.001f);

	const uint32_t updates_before = rig.out().az_online_update_count;

	parameters.az_ki = 0.0f;
	rig.estimator.setParameters(parameters);
	rig.imu();

	const auto &out = rig.out();
	EXPECT_FLOAT_EQ(out.az_online_bias_m_s2, 0.f);
	EXPECT_NEAR(out.az_pred_m_s2, out.az_debias_m_s2, 1e-6f);
	EXPECT_EQ(out.az_online_pause_reason, VerticalEstimator::kOnlinePauseDisabled);

	rig.run(5.f);
	EXPECT_FLOAT_EQ(rig.out().az_online_bias_m_s2, 0.f);
	EXPECT_EQ(rig.out().az_online_update_count, updates_before);
}

TEST(VerticalEstimator, OnlineBiasPausesOnStaleRecovery)
{
	Rig rig;
	VerticalEstimator::Parameters parameters;
	parameters.alpha = 0.20f;
	parameters.beta = 0.01f;
	parameters.az_ki = 0.005f;
	rig.estimator.setParameters(parameters);

	rig.run(10.f);
	ASSERT_TRUE(rig.out().vertical_ready);
	rig.accel_sf(2) += 0.03f;
	rig.run(30.f);
	const float bias_before = rig.out().az_online_bias_m_s2;
	ASSERT_GT(bias_before, 0.001f);

	// Baro outage: stale, then the first recovery sample must not update b_online.
	rig.run(3.f, false);
	ASSERT_TRUE(rig.out().baro_stale);

	rig.altitude = kH0;
	rig.baro(rig.altitude);

	const auto &out = rig.out();
	EXPECT_FALSE(out.az_online_updated);
	EXPECT_EQ(out.az_online_pause_reason, VerticalEstimator::kOnlinePauseRecovery);
	EXPECT_NEAR(out.az_online_bias_m_s2, bias_before, 1e-6f);

	// The next selected fusion resumes updates.
	rig.run(0.25f, false);
	rig.baro(rig.altitude);
	EXPECT_TRUE(rig.out().az_online_updated);
}

TEST(VerticalEstimator, OnlineBiasPausesOnLongBaroDt)
{
	Rig rig;
	VerticalEstimator::Parameters parameters;
	parameters.alpha = 0.20f;
	parameters.beta = 0.01f;
	parameters.az_ki = 0.005f;
	rig.estimator.setParameters(parameters);

	rig.run(10.f);
	ASSERT_TRUE(rig.out().vertical_ready);
	rig.accel_sf(2) += 0.03f;
	rig.run(30.f);
	const float bias_before = rig.out().az_online_bias_m_s2;
	ASSERT_GT(bias_before, 0.001f);

	// 1 s without a sample is shorter than the 2.5 s stale timeout, but the
	// selected-sample dt is longer than the 0.75 s online-update limit.
	rig.run(1.f, false);
	rig.baro(kH0);

	const auto &out = rig.out();
	EXPECT_FALSE(out.az_online_updated);
	EXPECT_EQ(out.az_online_pause_reason, VerticalEstimator::kOnlinePauseDt);
	EXPECT_NEAR(out.az_online_bias_m_s2, bias_before, 1e-6f);
}

TEST(VerticalEstimator, OnlineBiasClearsOnDeviceChange)
{
	Rig rig;
	VerticalEstimator::Parameters parameters;
	parameters.alpha = 0.20f;
	parameters.beta = 0.01f;
	parameters.az_ki = 0.005f;
	rig.estimator.setParameters(parameters);

	rig.run(10.f);
	ASSERT_TRUE(rig.out().vertical_ready);
	rig.accel_sf(2) += 0.03f;
	rig.run(30.f);
	ASSERT_GT(rig.out().az_online_bias_m_s2, 0.001f);

	rig.baro_device_id = 2;
	rig.baro(kH0);

	const auto &out = rig.out();
	EXPECT_FLOAT_EQ(out.az_online_bias_m_s2, 0.f);
	EXPECT_TRUE(out.baro_interrupted);
	EXPECT_FALSE(out.vertical_ready);
}

TEST(VerticalEstimator, OnlineBiasPausesBeforeInitialization)
{
	Rig rig;
	VerticalEstimator::Parameters parameters;
	parameters.alpha = 0.20f;
	parameters.beta = 0.01f;
	parameters.az_ki = 0.005f;
	rig.estimator.setParameters(parameters);

	rig.run(1.f);

	const auto &out = rig.out();
	EXPECT_FALSE(out.az_online_updated);
	EXPECT_EQ(out.az_online_pause_reason, VerticalEstimator::kOnlinePauseNotReady);
	EXPECT_GT(out.az_online_pause_count, 0u);
	EXPECT_NEAR(out.az_online_bias_m_s2, 0.f, 1e-9f);
}

// --- smoothed output height -------------------------------------------------
TEST(VerticalEstimator, OutputHeightZeroTauIsFusedDirectly)
{
	Rig rig;
	VerticalEstimator::Parameters parameters;
	parameters.alpha = 0.20f;
	parameters.beta = 0.01f;
	parameters.height_output_tau_s = 0.f;
	rig.estimator.setParameters(parameters);

	rig.run(10.f);
	ASSERT_TRUE(rig.out().vertical_ready);

	// One 3.5 cm barometer step: h_fused takes alpha * r immediately.
	rig.run(0.25f, false);
	rig.altitude = kH0 - 0.035f;
	rig.baro(rig.altitude);

	const auto &out = rig.out();
	EXPECT_NEAR(out.height_m, 0.007f, 1e-6f);
	EXPECT_FLOAT_EQ(out.height_out_m, out.height_m);
	EXPECT_FLOAT_EQ(out.height_out_minus_fused_m, 0.f);
	EXPECT_FLOAT_EQ(out.height_output_tau_s, 0.f);
}

TEST(VerticalEstimator, OutputHeightSmoothsSingleBaroStep)
{
	Rig rig;
	VerticalEstimator::Parameters parameters;
	parameters.alpha = 0.20f;
	parameters.beta = 0.01f;
	parameters.height_output_tau_s = 0.05f;
	rig.estimator.setParameters(parameters);

	rig.run(10.f);
	ASSERT_TRUE(rig.out().vertical_ready);
	ASSERT_NEAR(rig.out().height_out_m, rig.out().height_m, 1e-9f);

	// 3.5 cm barometer step at fixed height. The internal height applies the
	// original alpha-beta equation; the output does not jump with it.
	rig.run(0.25f, false);
	rig.altitude = kH0 - 0.035f;
	rig.baro(rig.altitude);

	const auto fused_after_step = rig.out().height_m;
	EXPECT_NEAR(fused_after_step, 0.007f, 1e-6f);       // alpha * 0.035
	EXPECT_NEAR(rig.out().height_out_m, 0.f, 1e-9f);    // no IMU sample yet
	EXPECT_NEAR(rig.out().height_out_minus_fused_m, -0.007f, 1e-6f);

	// The next IMU frame adds the same displacement and only a small part of
	// the gap: gain = 1 - exp(-0.005 / 0.05) = 0.09516.
	const float vz_after_fusion = rig.out().vz_m_s;
	rig.imu();
	const float delta_h_imu = vz_after_fusion * kDt;
	const float expected_first = delta_h_imu
				     + (1.f - std::exp(-kDt / 0.05f)) * fused_after_step;
	EXPECT_NEAR(rig.out().height_out_m, expected_first, 1e-6f);
	EXPECT_LT(rig.out().height_out_m, rig.out().height_m);

	// The fused height and vertical speed keep following the original update;
	// the output catches up over the following IMU frames without barometer help.
	const float fused_hold = rig.out().height_m;
	const float vz_hold = rig.out().vz_m_s;
	const float az_pred_hold = rig.out().az_pred_m_s2;
	rig.run(0.5f, false);

	const float vz_expected = vz_hold + az_pred_hold * 0.5f;
	const auto &out = rig.out();
	EXPECT_NEAR(out.height_m, fused_hold + 0.5f * (vz_hold + vz_expected) * 0.5f, 2e-4f);
	EXPECT_NEAR(out.vz_m_s, vz_expected, 1e-5f);
	// First-order tracking of a slowly moving fused height keeps a small
	// steady-state lag of about tau * dh/dt.
	EXPECT_NEAR(out.height_out_m, out.height_m, 2e-4f);
	EXPECT_LT(std::fabs(out.height_out_minus_fused_m), 2e-4f);
}

TEST(VerticalEstimator, OutputHeightFollowsImuDisplacementWithoutBaro)
{
	Rig rig;
	VerticalEstimator::Parameters parameters;
	parameters.alpha = 0.20f;
	parameters.beta = 0.01f;
	parameters.height_output_tau_s = 0.05f;
	rig.estimator.setParameters(parameters);

	rig.run(10.f);
	ASSERT_TRUE(rig.out().vertical_ready);
	ASSERT_NEAR(rig.out().height_out_m, rig.out().height_m, 1e-9f);

	// 1 m/s^2 down for 1 s with no barometer correction: h_out receives exactly
	// the same predicted displacement as h_fused and must stay on top of it.
	rig.accel_sf = Vector3f(0.f, 0.f, -VerticalEstimator::kGravity + 1.f);
	rig.run(1.f, false);

	const auto &out = rig.out();
	EXPECT_NEAR(out.height_m, 0.5f, 2e-3f);
	EXPECT_NEAR(out.vz_m_s, 1.0f, 2e-3f);
	EXPECT_NEAR(out.height_out_m, out.height_m, 1e-6f);
	EXPECT_NEAR(out.height_out_minus_fused_m, 0.f, 1e-6f);
}

TEST(VerticalEstimator, OutputHeightFreezesOnSkippedImuStep)
{
	Rig rig;
	VerticalEstimator::Parameters parameters;
	parameters.height_output_tau_s = 0.05f;
	rig.estimator.setParameters(parameters);
	rig.run(10.f);
	ASSERT_TRUE(rig.out().vertical_ready);

	const float fused_before = rig.out().height_m;
	const float out_before = rig.out().height_out_m;

	rig.imu(0.2f); // > 100 ms: the whole vertical update is skipped

	const auto &out = rig.out();
	EXPECT_TRUE(out.vertical_skip_dt);
	EXPECT_FALSE(out.imu_update_valid);
	EXPECT_NEAR(out.height_m, fused_before, 1e-9f);
	EXPECT_NEAR(out.height_out_m, out_before, 1e-9f);
}

TEST(VerticalEstimator, OutputHeightResyncsOnStaleRecovery)
{
	Rig rig;
	VerticalEstimator::Parameters parameters;
	parameters.height_output_tau_s = 0.05f;
	rig.estimator.setParameters(parameters);
	rig.run(10.f);
	ASSERT_TRUE(rig.out().vertical_ready);

	const float out_before = rig.out().height_out_m;
	rig.run(3.f, false); // stale: both internal and output are frozen
	ASSERT_TRUE(rig.out().baro_stale);
	EXPECT_NEAR(rig.out().height_out_m, out_before, 1e-9f);

	// Recovery re-anchors the internal height; h_out must follow immediately.
	rig.altitude = kH0 + 10.f;
	rig.baro(rig.altitude);

	const auto &out = rig.out();
	EXPECT_NEAR(out.height_m, -10.f, 1e-3f);
	EXPECT_NEAR(out.height_out_m, out.height_m, 1e-9f);
	EXPECT_NEAR(out.height_out_minus_fused_m, 0.f, 1e-9f);
}

TEST(VerticalEstimator, OutputHeightResyncsOnDeviceChange)
{
	Rig rig;
	VerticalEstimator::Parameters parameters;
	parameters.height_output_tau_s = 0.05f;
	rig.estimator.setParameters(parameters);
	rig.run(10.f);
	ASSERT_TRUE(rig.out().vertical_ready);

	rig.baro_device_id = 2;
	rig.altitude = 50.f;
	rig.baro(rig.altitude);

	auto out = rig.out();
	EXPECT_TRUE(out.baro_interrupted);
	EXPECT_FALSE(out.vertical_ready);
	EXPECT_FLOAT_EQ(out.height_m, 0.f);
	EXPECT_FLOAT_EQ(out.height_out_m, 0.f);

	// Rebuilding the zero and re-initializing keeps output and fused height equal.
	rig.run(8.f);
	out = rig.out();
	EXPECT_TRUE(out.vertical_ready);
	EXPECT_NEAR(out.height_m, 0.f, 1e-6f);
	EXPECT_NEAR(out.height_out_m, out.height_m, 1e-6f);
}
