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
 * @file CustomEstimator.hpp
 *
 * Parallel custom Mahony attitude + barometer vertical estimator.
 */

#pragma once

#include <drivers/drv_hrt.h>
#include <px4_platform_common/module.h>
#include <px4_platform_common/module_params.h>
#include <px4_platform_common/px4_work_queue/WorkItem.hpp>
#include <uORB/Publication.hpp>
#include <uORB/Subscription.hpp>
#include <uORB/SubscriptionCallback.hpp>
#include <uORB/topics/custom_estimator_status.h>
#include <uORB/topics/debug_vect.h>
#include <uORB/topics/parameter_update.h>
#include <uORB/topics/sensor_combined.h>
#include <uORB/topics/sensor_selection.h>
#include <uORB/topics/vehicle_air_data.h>

#include "AttitudeMahony.hpp"
#include "VerticalEstimator.hpp"

using namespace time_literals;

class CustomEstimator : public ModuleBase<CustomEstimator>, public ModuleParams, public px4::WorkItem
{
public:
	CustomEstimator();
	~CustomEstimator() override = default;

	/** @see ModuleBase */
	static int task_spawn(int argc, char *argv[]);

	/** @see ModuleBase */
	static int custom_command(int argc, char *argv[]);

	/** @see ModuleBase */
	static int print_usage(const char *reason = nullptr);

	/** @see ModuleBase */
	int print_status() override;

	bool init();

private:
	static constexpr uint64_t kDebugPublishIntervalUs = 50000; ///< 20 Hz for live QGC plots

	void Run() override;

	void update_parameters(bool force = false);
	void process(const sensor_combined_s &sensors);
	void poll_baro();
	void handle_baro(const vehicle_air_data_s &air_data);
	void publish(const sensor_combined_s &sensors, const AttitudeMahony::Output &output,
		     float dt_s, uint64_t accel_timestamp);
	static uint8_t readiness_stage(const AttitudeMahony::Output &attitude, const VerticalEstimator::Output &vertical);

	uORB::SubscriptionCallbackWorkItem _sensors_sub{this, ORB_ID(sensor_combined)};
	uORB::SubscriptionInterval _parameter_update_sub{ORB_ID(parameter_update), 1_s};
	uORB::SubscriptionData<sensor_selection_s> _sensor_selection_sub{ORB_ID(sensor_selection)};
	uORB::SubscriptionData<vehicle_air_data_s> _air_data_sub{ORB_ID(vehicle_air_data)};

	uORB::Publication<custom_estimator_status_s> _status_pub{ORB_ID(custom_estimator_status)};
	uORB::Publication<debug_vect_s> _debug_vect_pub{ORB_ID(debug_vect)};

	AttitudeMahony _estimator{};
	VerticalEstimator _vertical{};

	hrt_abstime _last_timestamp{0};
	uint64_t _last_accel_timestamp{0};
	hrt_abstime _last_debug_publish{0};

	uint32_t _baro_received_count{0};

	DEFINE_PARAMETERS(
		(ParamFloat<px4::params::CUST_KP>)        _param_cust_kp,
		(ParamFloat<px4::params::CUST_TAU>)       _param_cust_tau,
		(ParamFloat<px4::params::CUST_STATIC_T>)  _param_cust_static_t,
		(ParamFloat<px4::params::CUST_ALPHA>)     _param_cust_alpha,
		(ParamFloat<px4::params::CUST_BETA>)      _param_cust_beta,
		(ParamFloat<px4::params::CUST_AZ_KI>)     _param_cust_az_ki,
		(ParamFloat<px4::params::CUST_HOUT_TAU>)  _param_cust_hout_tau,
		(ParamInt<px4::params::CUST_QGC_MODE>)    _param_cust_qgc_mode
	)
};
