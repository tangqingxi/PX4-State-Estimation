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
 * Deterministic host tests for the custom Mahony attitude estimator.
 *
 * Run with: make tests TESTFILTER=AttitudeMahony
 */

#include <gtest/gtest.h>
#include <matrix/math.hpp>

#include "AttitudeMahony.hpp"

using matrix::Quatf;
using matrix::Vector3f;

namespace
{
constexpr float kDt = 0.005f;

Vector3f accelFor(float roll, float pitch)
{
	// At rest a_meas = R(q)^T * [0, 0, -g] with yaw = 0.
	return Vector3f{sinf(pitch), -sinf(roll) *cosf(pitch), -cosf(roll) *cosf(pitch)}
	       * AttitudeMahony::kGravity;
}

AttitudeMahony::Output feed(AttitudeMahony &estimator, int samples, const Vector3f &gyro_rad,
			    const Vector3f &accel_m_s2, float dt = kDt)
{
	AttitudeMahony::Output output{};

	for (int i = 0; i < samples; i++) {
		output = estimator.update(dt, gyro_rad, accel_m_s2);
	}

	return output;
}

AttitudeMahony::Output makeReady(AttitudeMahony &estimator, float roll = 0.f, float pitch = 0.f,
				 float kp = 0.5f, float tau = 0.005305f)
{
	AttitudeMahony::Parameters parameters;
	parameters.kp = kp;
	parameters.accel_tau_s = tau;
	parameters.static_time_s = 0.5f;
	estimator.setParameters(parameters);

	// 200 samples at 5 ms = 0.995 s, comfortably beyond the 0.5 s static window.
	return feed(estimator, 200, Vector3f{}, accelFor(roll, pitch));
}

void expectQuaternionNear(const Quatf &actual, const Quatf &expected, float tolerance)
{
	for (int i = 0; i < 4; i++) {
		EXPECT_NEAR(actual(i), expected(i), tolerance) << "component " << i;
	}
}
} // namespace

TEST(AttitudeMahony, StaticLevelStaysLevel)
{
	AttitudeMahony estimator;
	const AttitudeMahony::Output output = makeReady(estimator);

	EXPECT_TRUE(output.ready);
	EXPECT_TRUE(output.static_conditions);
	EXPECT_NEAR(output.roll, 0.f, 1e-4f);
	EXPECT_NEAR(output.pitch, 0.f, 1e-4f);
	EXPECT_NEAR(output.yaw_unwrapped, 0.f, 1e-4f);
	EXPECT_NEAR(output.trust, 1.f, 1e-5f);
	EXPECT_NEAR(output.q.norm(), 1.f, 1e-6f);

	// Keep the board still for another 2 s: the attitude must not drift.
	const AttitudeMahony::Output settled = feed(estimator, 400, Vector3f{}, accelFor(0.f, 0.f));
	EXPECT_NEAR(settled.roll, 0.f, 1e-4f);
	EXPECT_NEAR(settled.pitch, 0.f, 1e-4f);
}

TEST(AttitudeMahony, InitializationRecoversKnownTilt)
{
	const float roll = 0.34906585f;   // 20 deg
	const float pitch = -0.17453293f; // -10 deg

	AttitudeMahony estimator;
	const AttitudeMahony::Output output = makeReady(estimator, roll, pitch);

	EXPECT_TRUE(output.ready);
	EXPECT_NEAR(output.roll, roll, 1e-4f);
	EXPECT_NEAR(output.pitch, pitch, 1e-4f);
	EXPECT_NEAR(output.yaw_unwrapped, 0.f, 1e-4f);
	EXPECT_NEAR(output.accel_norm_g, 1.f, 1e-5f);
	EXPECT_NEAR(output.q.norm(), 1.f, 1e-6f);
}

TEST(AttitudeMahony, PureGyroIntegrationMatchesExpectedAngle)
{
	// Kp = 0: gyro integration only, no gravity correction.
	AttitudeMahony estimator;
	makeReady(estimator, 0.f, 0.f, 0.f);

	const AttitudeMahony::Output roll_output = feed(estimator, 200, Vector3f{0.5f, 0.f, 0.f},
			accelFor(0.f, 0.f));

	// The first interval averages the previous (zero) and current rate, hence
	// 0.5 rad/s * (1.0 - 0.0025) s = 0.49875 rad.
	EXPECT_NEAR(roll_output.roll, 0.49875f, 1e-2f);
	EXPECT_NEAR(roll_output.pitch, 0.f, 1e-3f);
	EXPECT_NEAR(roll_output.yaw_unwrapped, 0.f, 1e-3f);

	AttitudeMahony estimator_pitch;
	makeReady(estimator_pitch, 0.f, 0.f, 0.f);
	const AttitudeMahony::Output pitch_output = feed(estimator_pitch, 200, Vector3f{0.f, 0.5f, 0.f},
			accelFor(0.f, 0.f));

	EXPECT_NEAR(pitch_output.pitch, 0.49875f, 1e-2f);
	EXPECT_NEAR(pitch_output.roll, 0.f, 1e-3f);

	// Opposite rate must produce the opposite angle.
	AttitudeMahony estimator_negative;
	makeReady(estimator_negative, 0.f, 0.f, 0.f);
	const AttitudeMahony::Output negative_output = feed(estimator_negative, 200, Vector3f{-0.5f, 0.f, 0.f},
			accelFor(0.f, 0.f));

	EXPECT_NEAR(negative_output.roll, -0.49875f, 1e-2f);
}

TEST(AttitudeMahony, AbnormalStepIsSkipped)
{
	AttitudeMahony estimator;
	makeReady(estimator);

	const AttitudeMahony::Output before_output = estimator.update(kDt, Vector3f{}, accelFor(0.f, 0.f));
	const Quatf before = before_output.q;
	const uint32_t updates_before = before_output.update_count;

	// 50 ms < dt <= 100 ms: skip but no large-gap flag.
	AttitudeMahony::Output output = estimator.update(0.060f, Vector3f{}, accelFor(0.f, 0.f));
	EXPECT_TRUE(output.update_skipped);
	EXPECT_FALSE(output.large_gap);
	EXPECT_FALSE(output.invalid_dt);
	EXPECT_EQ(output.update_count, updates_before);

	// dt > 100 ms: skip and flag the large gap.
	output = estimator.update(0.110f, Vector3f{}, accelFor(0.f, 0.f));
	EXPECT_TRUE(output.update_skipped);
	EXPECT_TRUE(output.large_gap);
	EXPECT_EQ(output.update_count, updates_before);

	// Duplicate / non-monotonic interval.
	output = estimator.update(0.f, Vector3f{}, accelFor(0.f, 0.f));
	EXPECT_TRUE(output.update_skipped);
	EXPECT_TRUE(output.invalid_dt);

	output = estimator.update(-0.010f, Vector3f{}, accelFor(0.f, 0.f));
	EXPECT_TRUE(output.update_skipped);
	EXPECT_TRUE(output.invalid_dt);

	expectQuaternionNear(output.q, before, 1e-6f);

	// A valid sample resumes propagation.
	output = estimator.update(kDt, Vector3f{}, accelFor(0.f, 0.f));
	EXPECT_FALSE(output.update_skipped);
	EXPECT_EQ(output.update_count, updates_before + 1);
	EXPECT_EQ(output.gap_count, 2u);
}

TEST(AttitudeMahony, CorrectionDrivesTiltBackToLevel)
{
	AttitudeMahony estimator;
	makeReady(estimator, 0.f, 0.f, 0.5f);

	// Temporarily disable correction and roll the estimate with the gyro.
	AttitudeMahony::Parameters parameters = estimator.parameters();
	parameters.kp = 0.f;
	estimator.setParameters(parameters);

	const AttitudeMahony::Output tilted = feed(estimator, 200, Vector3f{0.5f, 0.f, 0.f},
					      accelFor(0.f, 0.f));
	EXPECT_GT(tilted.roll, 0.45f);

	// With Kp = 0 the estimate holds the integrated angle even though gravity says level.
	const AttitudeMahony::Output held = feed(estimator, 400, Vector3f{}, accelFor(0.f, 0.f));
	// The first held interval averages the last 0.5 rad/s gyro sample with zero,
	// adding 0.5 * 0.5 rad/s * 5 ms = 1.25 mrad.
	EXPECT_NEAR(held.roll, tilted.roll + 0.00125f, 1e-3f);

	// Re-enable correction: gravity must pull the estimate back.
	parameters.kp = 0.5f;
	estimator.setParameters(parameters);
	const AttitudeMahony::Output corrected = feed(estimator, 1600, Vector3f{}, accelFor(0.f, 0.f));

	EXPECT_LT(fabsf(corrected.roll), fabsf(tilted.roll));
	EXPECT_LT(fabsf(corrected.roll), 0.03f);
}

TEST(AttitudeMahony, TrustFollowsAccelNorm)
{
	AttitudeMahony estimator;
	makeReady(estimator, 0.f, 0.f, 0.5f, 1e-6f);

	const Vector3f direction = accelFor(0.f, 0.f).normalized();

	AttitudeMahony::Output output = estimator.update(kDt, Vector3f{}, direction * (1.0f * AttitudeMahony::kGravity));
	EXPECT_NEAR(output.trust, 1.f, 1e-4f);

	output = estimator.update(kDt, Vector3f{}, direction * (0.5f * AttitudeMahony::kGravity));
	EXPECT_NEAR(output.trust, 0.f, 1e-4f);

	output = estimator.update(kDt, Vector3f{}, direction * (0.775f * AttitudeMahony::kGravity));
	EXPECT_NEAR(output.trust, 0.5f, 1e-3f);

	output = estimator.update(kDt, Vector3f{}, direction * (1.225f * AttitudeMahony::kGravity));
	EXPECT_NEAR(output.trust, 0.5f, 1e-3f);
}

TEST(AttitudeMahony, AccelLowPassUsesDocumentedTimeConstant)
{
	AttitudeMahony estimator;
	const AttitudeMahony::Output ready = makeReady(estimator, 0.f, 0.f, 0.f);

	// tau = 5.305 ms, dt = 5 ms -> alpha = 0.005 / 0.010305 = 0.4852.
	const float alpha = kDt / (0.005305f + kDt);
	const Vector3f step{0.f, 0.f, -2.f *AttitudeMahony::kGravity};
	const AttitudeMahony::Output output = estimator.update(kDt, Vector3f{}, step);

	const float expected_z = ready.accel_filt(2) + alpha * (step(2) - ready.accel_filt(2));
	EXPECT_NEAR(output.accel_filt(2), expected_z, 1e-3f);
}

TEST(AttitudeMahony, StaticWindowMustBeContinuous)
{
	AttitudeMahony estimator;

	AttitudeMahony::Parameters parameters;
	parameters.kp = 0.5f;
	estimator.setParameters(parameters);

	// 60 static samples (about 0.3 s): not ready.
	AttitudeMahony::Output output = feed(estimator, 60, Vector3f{}, accelFor(0.f, 0.f));
	EXPECT_FALSE(output.ready);

	// One moving sample resets the window.
	output = estimator.update(kDt, Vector3f{0.5f, 0.f, 0.f}, accelFor(0.f, 0.f));
	EXPECT_FALSE(output.ready);
	EXPECT_FALSE(output.static_conditions);

	// Another 0.3 s is not enough.
	output = feed(estimator, 60, Vector3f{}, accelFor(0.f, 0.f));
	EXPECT_FALSE(output.ready);

	// A full 0.5 s window after the reset makes it ready.
	output = feed(estimator, 110, Vector3f{}, accelFor(0.f, 0.f));
	EXPECT_TRUE(output.ready);
}
