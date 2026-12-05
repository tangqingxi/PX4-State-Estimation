/**
 * Host driver for a log_91 parity check.
 *
 * Reads the 200 Hz IMU CSV and the 20 Hz barometer CSV produced by
 * compare_log91_firmware.py, feeds them to the real VerticalEstimator, and
 * writes one row per IMU sample.  The Python driver runs the offline
 * ScheduledReplay with the same gate and compares the two outputs.
 *
 * Build (from the repository root):
 *   c++ -std=c++17 -O2 -Isrc/lib/matrix \
 *       Tools/custom_estimator/log91_host_compare.cpp \
 *       build/px4_sitl_test/src/modules/custom_estimator/libcustom_estimator_core.a \
 *       -o build/custom_estimator_log91_host/log91_host_compare
 */

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <matrix/math.hpp>

#include "VerticalEstimator.hpp"

namespace
{
struct ImuRow {
	uint64_t t_us;
	float az_raw;
	bool static_conditions;
	bool attitude_ready;
	float dt_s;
};

struct BaroRow {
	uint64_t t_us;
	float altitude_m;
};

bool readImu(const std::string &path, std::vector<ImuRow> &rows)
{
	std::ifstream file(path);

	if (!file) {
		std::cerr << "cannot open " << path << '\n';
		return false;
	}

	std::string line;

	while (std::getline(file, line)) {
		if (line.empty() || line[0] == '#' || line[0] == 't') {
			continue;
		}

		ImuRow row{};
		unsigned long long timestamp_us = 0;
		int static_int = 0;
		int ready_int = 0;

		if (std::sscanf(line.c_str(), "%llu,%f,%d,%d,%f",
				&timestamp_us, &row.az_raw,
				&static_int, &ready_int, &row.dt_s) == 5) {
			row.t_us = timestamp_us;
			row.static_conditions = static_int != 0;
			row.attitude_ready = ready_int != 0;
			rows.push_back(row);
		}
	}

	return true;
}

bool readBaro(const std::string &path, std::vector<BaroRow> &rows)
{
	std::ifstream file(path);

	if (!file) {
		std::cerr << "cannot open " << path << '\n';
		return false;
	}

	std::string line;

	while (std::getline(file, line)) {
		if (line.empty() || line[0] == '#' || line[0] == 't') {
			continue;
		}

		BaroRow row{};
		unsigned long long timestamp_us = 0;

		if (std::sscanf(line.c_str(), "%llu,%f",
				&timestamp_us, &row.altitude_m) == 2) {
			row.t_us = timestamp_us;
			rows.push_back(row);
		}
	}

	return true;
}
} // namespace

int main(int argc, char *argv[])
{
	if (argc != 4) {
		std::cerr << "usage: " << argv[0] << " imu.csv baro.csv out.csv\n";
		return 1;
	}

	std::vector<ImuRow> imu;
	std::vector<BaroRow> baro;

	if (!readImu(argv[1], imu) || !readBaro(argv[2], baro)) {
		return 1;
	}

	VerticalEstimator estimator;
	VerticalEstimator::Parameters parameters;
	parameters.alpha = 0.20f;
	parameters.beta = 0.01f;
	parameters.az_ki = 0.002f;
	estimator.setParameters(parameters);

	std::ofstream out(argv[3]);

	if (!out) {
		std::cerr << "cannot open " << argv[3] << '\n';
		return 1;
	}

	out << "t_us,height,vz,hb,r,hc,vc,dt,b_online,updated,pause,updates,pauses,"
	    << "az_pred,az_debias,ts_baro\n";
	out.precision(9);
	out << std::fixed;

	size_t baro_index = 0;

	for (const ImuRow &row : imu) {
		VerticalEstimator::ImuSample sample;
		sample.timestamp_us = row.t_us;
		sample.q = matrix::Quatf{};
		// q is identity, so the estimator computes AZ_raw = accel_filt.z + g.
		sample.accel_filt = matrix::Vector3f(0.f, 0.f,
						     row.az_raw - VerticalEstimator::kGravity);
		sample.attitude_ready = row.attitude_ready;
		sample.static_conditions = row.static_conditions;
		sample.dt_s = row.dt_s;
		estimator.updateImu(sample);

		// The module polls at most one new air-data message per IMU callback;
		// keep only the newest sample at or before this IMU time.
		int latest = -1;

		while (baro_index < baro.size() && baro[baro_index].t_us <= row.t_us) {
			latest = static_cast<int>(baro_index);
			baro_index++;
		}

		if (latest >= 0) {
			VerticalEstimator::BaroSample baro_sample;
			baro_sample.timestamp_us = baro[latest].t_us;
			baro_sample.altitude_m = baro[latest].altitude_m;
			baro_sample.device_id = 1;
			baro_sample.calibration_count = 0;
			estimator.updateBaro(baro_sample);
		}

		const VerticalEstimator::Output &o = estimator.output();
		out << row.t_us << ',' << o.height_m << ',' << o.vz_m_s << ','
		    << o.baro_height_m << ',' << o.baro_height_error_m << ','
		    << o.height_correction_m << ',' << o.vz_correction_m_s << ','
		    << o.baro_dt_s << ',' << o.az_online_bias_m_s2 << ','
		    << (o.az_online_updated ? 1 : 0) << ','
		    << static_cast<unsigned>(o.az_online_pause_reason) << ','
		    << o.az_online_update_count << ',' << o.az_online_pause_count << ','
		    << o.az_pred_m_s2 << ',' << o.az_debias_m_s2 << ','
		    << o.timestamp_sample_baro << '\n';
	}

	return 0;
}
