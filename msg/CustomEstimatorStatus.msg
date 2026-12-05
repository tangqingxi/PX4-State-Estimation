# Diagnostics from the custom estimator running in parallel with EKF2.
# Angles are radians. The yaw is relative to the heading at initialization because
# the attitude branch uses gravity only (no magnetometer).
#
# Down is positive for all vertical quantities: height_m, vz_m_s, baro_height_m and
# baro_vz_m_s. A positive vertical speed therefore means the board is moving down.

uint64 timestamp                # time since system start (microseconds)
uint64 timestamp_sample         # sensor_combined timestamp (gyro sample time) used for this update
uint64 timestamp_sample_accel   # accelerometer sample time: timestamp_sample + accelerometer_timestamp_relative
uint64 timestamp_sample_baro    # vehicle_air_data.timestamp_sample of the last sample fused
uint32 dt_us                    # measured interval from the previous IMU sample (microseconds)

uint32 imu_accel_device_id      # sensor_selection.accel_device_id (selected IMU)
uint32 imu_gyro_device_id       # sensor_selection.gyro_device_id (selected IMU)
uint32 baro_device_id           # vehicle_air_data.baro_device_id (selected barometer)
uint8 baro_calibration_count    # vehicle_air_data.calibration_count for the selected barometer

# --- attitude (custom Mahony) ------------------------------------------------
float32[4] q                    # body-to-local quaternion, Hamilton, (w, x, y, z)
float32 roll                    # rad, FRD body vs local horizontal
float32 pitch                   # rad, FRD body vs local horizontal
float32 yaw                     # rad, relative to initialization heading, wrapped to [-pi, pi]
float32 yaw_unwrapped           # rad, relative to initialization heading, continuous

bool attitude_ready             # attitude initialized and available
bool static_conditions          # this sample satisfies the static criteria

# --- vertical acceleration ---------------------------------------------------
float32 az_raw_m_s2             # (R(q) * accel_filt)_z + g, m/s^2, down positive
float32 az_bias_m_s2            # fixed startup static bias of az_raw, m/s^2
float32 az_debias_m_s2          # az_raw - az_bias, m/s^2
float32 az_pred_m_s2            # actual acceleration entering the prediction = az_debias - az_online_bias, m/s^2
float32 az_ki                   # CUST_AZ_KI used for the online residual-bias update
float32 az_online_bias_m_s2     # b_online residual acceleration bias, m/s^2, clamped to ±0.02
bool az_online_updated          # this barometer fusion updated b_online
uint8 az_online_pause_reason    # 0=updated/none, 1=not ready, 2=baro stale, 3=stale recovery, 4=dt, 5=Ki=0, 6=invalid baro, 7=duplicate, 8=device/cal interrupt, 9=first fusion init
uint32 az_online_update_count   # fusions that updated b_online
uint32 az_online_pause_count    # valid fusion opportunities that did not update b_online
float32 alpha                   # CUST_ALPHA used for height updates
float32 beta                    # CUST_BETA used for vertical-speed updates (0 = IMU-only vz)
uint32 az_bias_samples          # samples used by the accepted 5 s bias window
float32 az_bias_window_s        # duration of the accepted bias window, s

# --- barometer ---------------------------------------------------------------
float32 baro_alt_meter          # latest accepted vehicle_air_data.baro_alt_meter, m (PX4 compensated)
float32 baro_alt_zero_m         # H0, mean of the first 32 valid static baro_alt_meter samples, m
float32 baro_height_m           # HB = H0 - baro_alt_meter, m, down positive
float32 baro_vz_m_s             # least-squares slope of the recent HB window (diagnostic only), m/s
float32 baro_slope_span_s       # time actually covered by the 8-sample slope window, s
bool baro_vz_valid              # slope window has at least two distinct sample times
float32 baro_dt_s               # actual interval between fused samples, s (about 50 ms at 20 Hz)
float32 baro_height_error_m     # r = HB - h_pred at the last fused sample, m
float32 height_correction_m     # alpha * r applied by the last fusion, m
float32 vz_correction_m_s       # beta * r / dt_baro applied by the last fusion, m/s
uint32 baro_received_count      # new vehicle_air_data messages received
uint32 baro_update_count        # valid new samples fused (one per sample after init; input rate SENS_BARO_RATE)
uint32 baro_invalid_count       # rejected: non-finite or out-of-range altitude
uint32 baro_duplicate_count     # rejected: timestamp not increasing
uint32 baro_zero_reset_count    # altitude-zero window restarted because the board was not static
uint32 baro_interrupt_count     # times the barometer device or calibration changed
bool baro_interrupted           # current zero/slope/estimate invalidated; waiting for a new static zero

# --- vertical estimate -------------------------------------------------------
float32 height_m                # internal fused height h_fused, m, down positive
float32 h_out                   # smoothed output height h_out (published, CE_VERT.x), m
float32 hout_d                  # h_out - height_m, m (negative = output lags)
float32 vz_m_s                  # custom vertical speed estimate, m/s, down positive
bool az_bias_ready              # fixed 5 s static AZ bias available
bool baro_zero_ready            # static altitude zero H0 available
bool vertical_ready             # barometer zero and AZ bias ready; filter initialized
bool vertical_valid             # vertical_ready and the barometer is not stale
bool baro_stale                 # no accepted barometer sample for more than 2.5 s

# --- readiness ladder / skips ------------------------------------------------
uint8 ready_stage               # 0=attitude, 1=AZ bias, 2=baro zero, 3=vertical, 4=complete
uint32 vertical_skip_count      # IMU samples that did not propagate the vertical estimate
uint32 vertical_skip_dt_count   # skipped because dt was invalid or > 100 ms
uint32 vertical_skip_stale_count # skipped because the barometer was stale
uint32 vertical_skip_not_ready_count # skipped because the AZ bias was not ready

bool baro_skip_invalid          # this barometer call rejected an invalid altitude
bool baro_skip_duplicate        # this barometer call rejected a duplicate timestamp
bool vertical_skip_dt           # this IMU call skipped propagation due to dt
bool vertical_skip_stale        # this IMU call skipped propagation because baro was stale
bool vertical_skip_not_ready    # this IMU call skipped propagation because AZ bias was not ready
