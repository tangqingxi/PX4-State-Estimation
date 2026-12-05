# custom_estimator：Mahony 姿态 + 全量加速度 α–β 垂直估计（并行 EKF2）

自定义模块与原生 EKF2 并行运行：EKF2 继续发布 `vehicle_attitude` 和
`vehicle_local_position`，自定义模块只发布自己的诊断和实时曲线，不参与控制、
不改写 EKF2 输出。

- 固件目标：`px4_fmu-v5_default`（CUAV V5 Nano 使用该目标）
- 姿态输入：`sensor_combined`（校准后的 FRD 角速度、比力、采样时间）
- 气压输入：`vehicle_air_data`（PX4 已选定并补偿的气压计）
- 自定义输出：`custom_estimator_status`（ULog 诊断，含内部 `height_m`、
  发布 `h_out` 和差值 `hout_d`）
- 实时输出：`debug_vect`，按 `CUST_QGC_MODE` 在 `CE_ATT` / `CE_VERT` 之间切换
- 对照输出：`vehicle_attitude`（EKF2 姿态）、`vehicle_local_position`（EKF2 z/vz）

```text
sensor_combined gyro/accel ─→ Mahony 姿态 ─→ AZ_pred（全量加速度） ─┐
                                                                  ├→ α–β 融合 → 高度、垂速
vehicle_air_data.baro_alt_meter ─→ HB ─→ 20 Hz 逐笔融合 ─→ r ────────┘
                                              └→ 8 点拟合 v_baro（仅诊断）
```

主要文件：

```text
src/modules/custom_estimator/AttitudeMahony.{hpp,cpp}      姿态算法（无 uORB 依赖）
src/modules/custom_estimator/VerticalEstimator.{hpp,cpp}   高度/垂速算法（无 uORB 依赖）
src/modules/custom_estimator/CustomEstimator.{hpp,cpp}     模块、uORB、发布
src/modules/custom_estimator/AttitudeMahonyTest.cpp        姿态确定性主机测试
src/modules/custom_estimator/VerticalEstimatorTest.cpp     垂直确定性主机测试
src/modules/custom_estimator/{CMakeLists.txt,Kconfig,module.yaml}
msg/CustomEstimatorStatus.msg                              诊断消息
Tools/custom_estimator/plot_ulog.py                        新固件 ULog 对比出图
Tools/custom_estimator/replay_ab.py                        log_89/log_90 离线 α–β 回放与指标
Tools/custom_estimator/replay_core.py                      log_91 回放核心（α–β + 在线残余零偏）
Tools/custom_estimator/replay_experiments.py               log_91 三组离线实验、缺口处理、指标与出图
Tools/custom_estimator/verify_online_bias.py               在线零偏正负方向合成校验
Tools/custom_estimator/log91_host_compare.cpp              真实 VerticalEstimator 的 log_91 主机回放
Tools/custom_estimator/compare_log91_firmware.py           C++ 固件与离线核心逐拍一致性校验
Tools/custom_estimator/plot_firmware_round.py              台架默认 Ki=0.002 的预期对照图
Tools/custom_estimator/check_baro_shared_input.py          新日志 20 Hz 同源气压核对
Tools/custom_estimator/replay_output_smoothing.py          log_92/log_93 的 h_out τ 对比与 3.5 cm 验收
```

## 1. 约定与算法

机体 FRD（X 前、Y 右、Z 下），自定义四元数 `q=[w,x,y,z]` 从机体系转到局部水平系，
偏航以启动时机头方向为零。**所有垂直量统一向下为正**：抬升时高度和垂速为负。

### 1.1 Mahony 姿态（沿用第一阶段）

```text
alpha   = dt / (tau + dt)
a_f     = a_f + alpha * (a_meas - a_f)

up_pred = R(q)^T * [0, 0, -1]
e       = normalize(a_f) x up_pred
omega   = (omega_prev + omega_now) / 2 + Kp * trust * e
q_next  = normalize(q + 0.5 * (q ⊗ [0, omega]) * dt)
```

初值：`tau=5.305 ms`、静置窗口连续 0.5 s、`Kp=0.5`、积分增益 0。静置判据与
trust 曲线与文档一致。`dt>50 ms` 跳过姿态更新，`dt>100 ms` 重建积分端点，
任一轴单步积分角超过 1 rad 时跳过。

### 1.2 垂直加速度

用当前 Mahony 四元数把低通后的比力转到局部水平系，取 Z 轴并加回重力：

```text
AZ_raw    = (R(q) * a_f)_z + g
b_AZ      = mean(连续静置 5 s 的 AZ_raw)
AZ_debias = AZ_raw - b_AZ
AZ_pred   = AZ_debias                        # 全量加速度，无 0.25 缩放
```

AZ 零偏只使用与姿态相同的静置判据；窗口必须连续，中途运动或 `dt>100 ms`
会重新计时。姿态和 AZ 零偏分别有就绪标志。

### 1.3 气压高度与 20 Hz 同源输入

输入是 `vehicle_air_data.baro_alt_meter`，即 PX4 已选定气压计、已完成温度和
`SENS_BARO_QNH` 补偿的高度，与 EKF2 读取的是同一个字段；采样时间为
`vehicle_air_data.timestamp_sample`。共享发布上限由 `SENS_BARO_RATE`（默认
**20 Hz**）决定，最终以日志中 `vehicle_air_data` 的实际频率为准。

自定义估计器**不再做内部 250 ms 选样**。初始化完成后，每条有效新气压样本
（时间戳递增、高度有效）最多融合一次；重复、无效、断流和标定变化仍按原逻辑
处理。`baro_received_count` 记录收到的新消息数，`baro_update_count` 记录真正
参与融合的样本数，两者在 20 Hz 下应接近。修复 ULog 主题格式长度后，
只有旧日志仍记录固定值字段 `baro_rate_limited_count` 和 `baro_skip_rate`。

> 重要：`CUST_ALPHA=0.20`、`CUST_BETA=0.01`、`CUST_AZ_KI=0.002` 是在约 4 Hz
> 选样下验证的。改成 20 Hz 后，α 每秒校正次数变为约 5 倍；β 的
> `β*r/dt_baro` 每笔约 5 倍大、且每秒约 5 倍频繁，等效垂速回路强约 25 倍；
> `b_online` 的积分每秒总增量基本不变，但因 `r` 变小，实际作用会减弱。
> 首轮只记录效果，不要同时改频率和增益。

```text
H0     = mean(静置状态下前 32 条有效 baro_alt_meter)
HB     = H0 - baro_alt_meter                 # 向下为正
v_baro = Σ[(ti - t_mean) * (HBi - HB_mean)] / Σ[(ti - t_mean)^2]
```

内部融合高度记为 `h_fused`（日志字段 `height_m`），它继续使用下面的 α–β 和
在线零偏公式，不因对外平滑而改变。

- `H0`：估计器启动后、静置状态下前 **32 条有效 `baro_alt_meter`** 的均值。
  20 Hz 时约 1.6 s；这一步使用所有收到的样本。
- `v_baro`：最近最多 **8 个融合 HB**、至少 **2 个不同采样时刻**的最小二乘斜率。
  20 Hz 时 8 点实际覆盖约 0.35 s，写入 `baro_slope_span_s` 供核对。
  **`v_baro` 仅作诊断，不参与垂速更新。**
- 设备/标定变化、断流恢复：沿用原逻辑。`baro_device_id` 或 `calibration_count`
  变化时清空零点、斜率和估计，静置后重建 `H0`；最新有效气压超过 **2.5 s**
  未更新时 `baro_stale` 置位、估计冻结，恢复后的第一条 HB 重新初始化高度
  （垂速清零）。

### 1.4 全量加速度 + α–β 气压校正

IMU 每拍先预测，每条有效新气压样本再校正：

```text
v_pred = vz + AZ_pred * dt_imu
h_pred = h + 0.5 * (vz + v_pred) * dt_imu
vz     = v_pred

r  = HB - h_pred
h  = h_pred + CUST_ALPHA * r
vz = v_pred + CUST_BETA  * r / dt_baro
```

- 默认 `CUST_ALPHA = 0.20`、`CUST_BETA = 0.01`；两者都可在 QGC 参数中修改。
- `CUST_BETA = 0` 是台架模式：气压只改高度，垂速完全由 IMU 全量加速度推进。
- 最终配置固定为 `CUST_BETA = 0.01`，也是固件默认值。`CUST_BETA = 0`
  仅保留为可选诊断模式（气压只改高度、垂速纯 IMU），不再作为正式实验轮次。
- 首条有效 HB 初始化高度，垂速置零；`dt_baro` 是相邻两条**融合**样本的真实
  时间差（20 Hz 时约 50 ms）。
- 上一条 AZ 距预测时刻超过 100 ms、`dt` 无效或气压过期时跳过该段积分。
- 每次融合的 `r`、`CUST_ALPHA * r`、`CUST_BETA * r / dt_baro` 都写入日志。

在 α–β 校正之上还有一层慢速在线残余零偏，用来消除 5 s 启动均值没有覆盖的
竖直加速度漂移：

```text
b_online = clamp(b_online - CUST_AZ_KI * r * dt_baro, -0.02, +0.02)
AZ_pred  = AZ_debias - b_online
```

- `b_online` 初值 0，只使用**校正前**的 `r = HB - h_pred` 和真实融合间隔
  `dt_baro`；更新后从下一拍 IMU 开始影响预测。
- 初始化未完成、气压失效、恢复后的第一笔气压、`dt_baro` 无效或超过 0.75 s
  时暂停更新；设备/标定变化触发重新初始化时清零。
- `CUST_AZ_KI = 0` 会清空此前累计的 `b_online` 并恢复纯固定零偏行为。
- `custom_estimator_status` 中记录 `az_ki`、`az_online_bias_m_s2`、
  `az_online_updated`、`az_online_pause_reason`、更新/暂停计数；
  `az_pred_m_s2` 是实际进入 IMU 预测的加速度（已扣除 `b_online`）。

### 1.5 平滑对外高度 h_out（CUST_HOUT_TAU）

对外发布和画图使用单独的 `h_out`；内部残差、垂速和在线零偏仍只使用
`h_fused`。每个**有效** IMU 预测拍：

```text
delta_h_imu = 0.5 * (vz + vz_pred) * dt_imu
h_fused    += delta_h_imu
h_out_pred  = h_out + delta_h_imu           # 与 h_fused 完全相同的位移
gain        = 1 - exp(-dt_imu / CUST_HOUT_TAU)
h_out       = h_out_pred + gain * (h_fused - h_out_pred)
```

- 气压样本到来时**不直接写 h_out**。它只按原公式更新 `h_fused`、`vz` 和
  `b_online`；未补完的差值留在随后的 IMU 拍中逐步消化。
- `CUST_HOUT_TAU = 0` 时直接令 `h_out = h_fused`，用于复现原曲线。
- 首次垂直初始化、气压计设备/标定切换、断流恢复等任何重新设定内部高度的
  路径，都会同时把 `h_out` 置为同一个高度；`reset()` 清零。
- 被跳过的 IMU 拍（`dt` 无效、气压过期、AZ 零偏未就绪）不会推进
  `h_fused`，也不会推进 `h_out`。
- 发布：`CE_VERT.x` 使用 `h_out`；ULog 中 `height_m` 仍为 `h_fused`，
  另记 `h_out` 和 `hout_d = h_out - h_fused`；实际 τ 在 `custom_estimator status`
  中显示。
- `CUST_HOUT_TAU` 只影响输出，不改变内部高度和垂速。log_92/log_93 回放中
  三组 τ 的 `h_fused`、`vz`、`b_online` 最大差均为 0。

### 1.6 就绪阶梯

`ready_stage` 和设备状态可直接看出模块在等哪一步：

| `ready_stage` | 含义 | 诊断标志 |
| --- | --- | --- |
| 0 | 等待姿态初始化 | `attitude_ready=false` |
| 1 | 等 AZ 零偏（连续静置 5 s） | `az_bias_ready=false` |
| 2 | 等高度零点 H0（静置 32 点，20 Hz 约 1.6 s） | `baro_zero_ready=false` |
| 3 | H0 和 AZ 零偏已就绪，等待首条有效 HB 初始化垂直滤波 | `vertical_ready=false` |
| 4 | 完整估计运行中 | `vertical_ready=true` |

`vertical_valid` 在 `vertical_ready` 且气压未过期时为真；气压中断/过期时为假。

## 2. 构建与烧录

```bash
cd /home/qingxitangt/Projects/PX4-Autopilot
make px4_fmu-v5_default
```

产物：

```text
build/px4_fmu-v5_default/px4_fmu-v5_default.px4
build/px4_fmu-v5_default/px4_fmu-v5_default.bin
build/px4_fmu-v5_default/px4_fmu-v5_default.elf
```

烧录：QGC → Vehicle Setup → Firmware → 选择自定义固件文件，或：

```bash
make px4_fmu-v5_default upload
```

> 固件大小与 Flash 余量见第 8 节“已验证结果”。

## 3. 启动、记录与参数

模块不会自动启动。建议顺序（也是本轮的验证顺序）：

1. 先启动 PX4 和 SD 卡 logger（默认已启动；确认 `logger status` 为 running）。
2. 再通过 QGC MAVLink Console 或 USB NSH 启动估计器：

```text
custom_estimator start
custom_estimator status
```

录制命令（板载 SD 卡；SITL 默认会自动启动 logger，可跳过 start）：

```text
logger status
logger start -m file -f     # 若未运行；-f = 从启动记录到关机
logger stop                 # 结束录制并关闭文件
```

`-f` 会在未解锁时也持续记录，适合台架试验；若只想在解锁期间记录，改用
`logger start -m file -e`。

因为 logger 在开机时就无条件登记了 `custom_estimator_status`，先启动 logger、
后启动估计器时，ULog 仍会同时包含自定义状态和 EKF2 状态。

平放静置约 10 s，`custom_estimator status` 应依次显示：

```text
ready: attitude yes  AZ bias yes  baro zero yes  vertical yes (valid yes)  stage: complete
AZ online bias: Ki 0.0020  updated yes  reason updated  updates N  pauses M
```

参数：

| 参数 | 默认值 | 单位 | 说明 |
| --- | --- | --- | --- |
| `CUST_KP` | 0.5 | – | Mahony 比例增益；0 为纯陀螺积分 |
| `CUST_TAU` | 0.005305 | s | 加速度一阶低通时间常数 |
| `CUST_STATIC_T` | 0.5 | s | 姿态初始化连续静置窗口 |
| `CUST_ALPHA` | 0.20 | – | 高度校正增益，`h += alpha * (HB - h_pred)` |
| `CUST_BETA` | 0.01 | – | 垂速校正增益；0 = 气压只改高度、垂速纯 IMU |
| `CUST_AZ_KI` | 0.002 | 1/(m·s) | 在线残余零偏增益；0 关闭并清零 `b_online` |
| `CUST_HOUT_TAU` | 5.7 | s | 对外高度一阶平滑时间常数，范围 0–7 s；0=直接输出 `h_fused` |
| `CUST_QGC_MODE` | 0 | – | 0=`CE_ATT` 姿态模式；1=`CE_VERT` 垂直模式 |

本轮固定配置（也是固件默认值）：
```text
param set CUST_ALPHA 0.20
param set CUST_BETA 0.01
param set CUST_AZ_KI 0.002
param set CUST_HOUT_TAU 5.7
```
修改 `CUST_ALPHA`/`CUST_BETA`/`CUST_AZ_KI`/`CUST_HOUT_TAU` 无需重启模块，
参数更新会在 1 s 内生效。开始记录前
静置到 `stage: complete`；若要重新观察初始化过程，先 `custom_estimator stop` 再
`start`。`CUST_ALPHA`/`CUST_BETA` 会写入每条 `custom_estimator_status`，日志中
可直接确认本轮参数。可选诊断：`param set CUST_BETA 0` 只用于观察“气压只改高度、
垂速纯 IMU”的对照行为，不是正式配置。

## 4. QGC 实时对照（两个模式）

实时曲线使用 QGC 的 **Analyze Tools → MAVLink Inspector**。模块只发布一个
`DEBUG_VECT` 名称（避免同一 MAVLink 消息类型的 x/y/z 混流），用
`CUST_QGC_MODE` 切换模式。可在 MAVLink Console 执行 `param set`，也可在
**Vehicle Setup → Parameters** 中搜索 `CUST_QGC_MODE` 直接改为 0 或 1。

先提高相关流速率（USB 直连通常是 `/dev/ttyACM0`；数传先用 `mavlink status`
查看设备名）：

```text
mavlink stream -d /dev/ttyACM0 -s DEBUG_VECT -r 30
mavlink stream -d /dev/ttyACM0 -s ATTITUDE -r 30
mavlink stream -d /dev/ttyACM0 -s LOCAL_POSITION_NED -r 30
```

### 模式 0：姿态（默认）

```text
param set CUST_QGC_MODE 0
```

| 曲线 | 消息 | 字段 | 单位 |
| --- | --- | --- | --- |
| 自定义横滚 | `DEBUG_VECT`（`name=CE_ATT`） | `x` | rad |
| 自定义俯仰 | `DEBUG_VECT`（`name=CE_ATT`） | `y` | rad |
| 自定义相对偏航 | `DEBUG_VECT`（`name=CE_ATT`） | `z` | rad（启动时为零，连续值） |
| EKF2 横滚 | `ATTITUDE` | `roll` | rad |
| EKF2 俯仰 | `ATTITUDE` | `pitch` | rad |

勾选步骤：

1. Q → **Analyze Tools → MAVLink Inspector**。
2. 展开 **DEBUG_VECT**，确认 `name` 为 `CE_ATT`；勾选 `x` 到 **Plot 1**、`y` 到 **Plot 2**。
3. 展开 **ATTITUDE**；勾选 `roll` 到 **Plot 1**、`pitch` 到 **Plot 2**。
4. Plot 1 = 横滚（自定义 `DEBUG_VECT.x` vs EKF2 `ATTITUDE.roll`），
   Plot 2 = 俯仰（`DEBUG_VECT.y` vs `ATTITUDE.pitch`）。
5. `DEBUG_VECT.z` 是相对偏航，不能直接和绝对 `ATTITUDE.yaw` 比较；偏航只看 ULog 相对变化。

### 模式 1：垂直

```text
param set CUST_QGC_MODE 1
```

| 曲线 | 消息 | 字段 | 单位 |
| --- | --- | --- | --- |
| 自定义输出高度 `h_out` | `DEBUG_VECT`（`name=CE_VERT`） | `x` | m，向下为正 |
| 自定义垂速 | `DEBUG_VECT`（`name=CE_VERT`） | `y` | m/s，向下为正 |
| 自定义气压高度 HB | `DEBUG_VECT`（`name=CE_VERT`） | `z` | m，向下为正 |
| EKF2 高度 | `LOCAL_POSITION_NED` | `z` | m，向下为正 |
| EKF2 垂速 | `LOCAL_POSITION_NED` | `vz` | m/s，向下为正 |

勾选步骤：

1. 在 MAVLink Console 执行 `param set CUST_QGC_MODE 1`，等 1 s。
2. 展开 **DEBUG_VECT**，确认 `name` 变为 `CE_VERT`；勾选 `x` 到 **Plot 1**、`y` 到 **Plot 2**。
3. 展开 **LOCAL_POSITION_NED**；勾选 `z` 到 **Plot 1**、`vz` 到 **Plot 2**。
4. Plot 1 = 高度（`CE_VERT.x` vs `LOCAL_POSITION_NED.z`），
   Plot 2 = 垂速（`CE_VERT.y` vs `LOCAL_POSITION_NED.vz`）。
5. `CE_VERT.z` 是气压 HB，用来判断高度是否紧跟气压；可单独勾选到 Plot 3。

注意：

- EKF2 的 `z` 以 EKF 原点为零，自定义高度以静置气压零点为零，两者存在固定偏置。
  实时图看形状和变化量；要对齐零点请用 ULog 脚本（第 5 节）。
- 抬升时高度和垂速都应向负方向变化，下降时向正方向变化。
- 垂直模式要等 `ready_stage=4` 才有意义；`custom_estimator status` 可确认。
- QGC Inspector 每个图最多 6 条曲线；以上每图 2 条。
- `CE_VERT.x` 是平滑后的输出高度 `h_out`；内部 `h_fused` 与二者之差只在
  ULog/离线图中可见。`CE_VERT.z` 是 HB；`v_baro`、`az_pred_m_s2`、
  `baro_height_error_m` 和 β 修正量也只在 ULog/离线图中可见。
- 正式配置 β=0.01 时，`CE_VERT.y` 会被 20 Hz 气压样本拉回零；若临时设
  `CUST_BETA 0`，`CE_VERT.y` 完全跟随 IMU，停住后可能长时间不回零（仅诊断用）。

## 5. ULog 取数与出图

记录前确认 `logger status` 为 running。默认日志包含：

```text
custom_estimator_status   全速率（logger 间隔 0 ms）
vehicle_attitude          20 Hz
vehicle_local_position    10 Hz
vehicle_air_data          全速率（logger 间隔 0 ms）
sensor_combined           全速率（logger 默认间隔 0）
```

拿到 `.ulg` 后：

```bash
ulog_info log.ulg | grep -E 'custom_estimator_status|vehicle_attitude|vehicle_local_position|vehicle_air_data'

python3 Tools/custom_estimator/plot_ulog.py log.ulg --out log_custom
```

输出：

```text
roll_custom_vs_ekf2.png      横滚：自定义 vs EKF2
pitch_custom_vs_ekf2.png     俯仰：自定义 vs EKF2
height_custom_vs_ekf2.png    高度：发布 h_out vs EKF2 z，附 h_fused（旧日志回退 height_m）
vz_custom_vs_ekf2.png        垂速：自定义 vs EKF2 vz，附气压 v_baro
vertical_inputs.png          AZ、baro_alt_meter/H0、HB、v_baro
vertical_fusion.png          高度误差/修正量、垂速修正量、就绪阶梯、选样间隔
summary.txt                  样本、就绪时刻、设备 ID、跳过原因、统计结果
```

脚本行为：

- 按采样时间对齐：姿态用 `timestamp_sample`，垂直用 `timestamp_sample_accel`；
  EKF2 曲线插值到自定义采样时刻。
- EKF2 `z`/`vz` 分别用 `z_valid`/`v_z_valid` 屏蔽无效样本。
- 新日志的高度图使用 `h_out`，并叠加内部 `h_fused`；旧日志没有 `h_out`
  时自动回退到 `height_m`。`summary.txt` 同时给出 `h_out - h_fused`。
- 高度统一静置零点：自定义高度、气压 HB 和 EKF2 `z` 都减去
  `vertical_ready` 后同一段 1 s 静置数据的均值，保证三条曲线零点一致。
- 自定义高度/垂速只在 `vertical_valid` 为真时绘制；气压中断或过期处曲线断开。
- **短日志不再退出**：没有 `ready` 时给出警告并把第一个样本作为参考；统计窗口不足时
  打印提示并使用可用窗口；某张图没有有效数据时跳过该图，其余图照常生成。
- 角度默认 deg，`--rad` 保持 rad；`--compare-after N` 控制统计起点；
  `--align` 仅在观察跟踪形状时扣除初始横滚/俯仰偏置；`--no-inputs` 跳过诊断图。

`summary.txt` 中可直接追查：

- `imu_accel_device_id`、`imu_gyro_device_id`、`baro_device_id`、`calibration_count`
- 姿态/AZ 零偏/H0/垂直估计各自的就绪时刻
- 气压接收/融合/rate-limited 历史字段/无效/重复/零点重置/中断次数、融合间隔和 8 点跨度
- 气压过期区间、`vertical_*_skip_count` 及原因
- 横滚/俯仰/高度/垂速的 RMS 与最大差

`custom_estimator_status` 关键列：

| 列 | 单位 | 用途 |
| --- | --- | --- |
| `timestamp_sample` / `timestamp_sample_accel` | us | 陀螺/加速度采样时间 |
| `timestamp_sample_baro` | us | 最后一条**参与融合**的气压采样时间 |
| `imu_accel_device_id`/`imu_gyro_device_id` | – | `sensor_selection` 选中的 IMU |
| `baro_device_id`/`baro_calibration_count` | – | `vehicle_air_data` 的气压计与标定计数 |
| `q[0..3]` / `roll`/`pitch`/`yaw_unwrapped` | –/rad | 自定义 Mahony 姿态 |
| `attitude_ready`/`static_conditions` | bool | 姿态/静置状态 |
| `az_raw_m_s2`/`az_bias_m_s2`/`az_debias_m_s2`/`az_pred_m_s2` | m/s² | 垂直加速度链；`az_pred = az_debias - b_online` 是实际进入预测的加速度 |
| `az_online_bias_m_s2`/`az_online_updated`/`az_online_pause_reason` | m/s²/bool/u8 | 在线残余零偏、本次融合是否更新、暂停原因 |
| `az_online_update_count`/`az_online_pause_count` | – | 在线零偏更新/暂停计数 |
| `alpha`/`beta`/`az_ki` | – | 本轮实际使用的 α–β–Ki 参数（默认 0.20/0.01/0.002） |
| `az_bias_ready` | bool | AZ 零偏就绪 |
| `baro_alt_meter`/`baro_alt_zero_m` | m | `vehicle_air_data.baro_alt_meter` 与 H0 |
| `baro_height_m` | m | HB = H0 - baro_alt_meter，向下为正 |
| `baro_vz_m_s`/`baro_vz_valid` | m/s/bool | 8 点拟合 v_baro（诊断）及有效标志 |
| `baro_slope_span_s` | s | 8 点窗口实际覆盖时间 |
| `baro_dt_s` | s | 相邻**融合**气压样本的真实间隔（20 Hz 约 50 ms） |
| `baro_height_error_m` | m | `r = HB - h_pred` |
| `height_correction_m` / `vz_correction_m_s` | m, m/s | `alpha*r` 与 `beta*r/dt_baro` |
| `baro_zero_ready`/`baro_interrupted`/`baro_stale` | bool | 气压状态 |
| `height_m`/`vz_m_s` | m, m/s | 内部融合高度 `h_fused` / 垂速，向下为正 |
| `h_out` | m | 平滑对外高度 `h_out`（`CE_VERT.x` 使用此值） |
| `hout_d` | m | `h_out - h_fused`，负值表示输出滞后；τ 见 `status` 输出 |
| `vertical_ready`/`vertical_valid` | bool | 垂直估计就绪/当前有效 |
| `ready_stage` | 0..4 | 就绪阶梯 |
| `baro_received_count`/`baro_update_count` | – | 收到/融合计数 |
| `baro_invalid_count`/`baro_duplicate_count` | – | 非法/重复计数 |
| `baro_zero_reset_count`/`baro_interrupt_count` | – | 零点重置/设备或标定中断次数 |
| `vertical_skip_count`/`vertical_skip_dt_count`/`vertical_skip_stale_count`/`vertical_skip_not_ready_count` | – | 垂直积分跳过计数 |

也可以直接转 CSV：

```bash
ulog2csv -m custom_estimator_status,vehicle_attitude,vehicle_local_position,vehicle_air_data \
  -o csv_out log.ulg
```

### 5.1 锯齿来源判定

拿到实测 ULog 后按下面顺序看同一段时间窗口（建议取一段匀速升降或静置）：

1. **`vertical_inputs.png` 第 2/3 面板**：先看 `baro_alt_meter` 与 `HB`。
   如果锯齿已经出现在 `HB`，源头在气压输入/PX4 补偿层，后面的拟合只会放大。
2. **同一张图第 3 面板的 `v_baro`**：若 `HB` 较平滑而 `v_baro` 出现明显锯齿，
   说明 8 点最小二乘差分把气压噪声放大；对照 `baro_slope_span_s`（全速约 140 ms）
   判断窗口是否过短。
3. **`height_custom_vs_ekf2.png` / `vz_custom_vs_ekf2.png`**：若 `HB` 和 `v_baro`
   都相对平滑，而 `height_m`/`vz_m_s` 锯齿更大，则是 0.95 融合权重在逐样本
   校正时把输入噪声直接搬进了状态；比较同一时刻的 `HB`、`v_baro` 与
   `height_m`、`vz_m_s` 的峰峰值即可量化放大倍数。
4. EKF2 `z`/`vz`（虚线，受 `z_valid`/`v_z_valid` 屏蔽）作为参照：若它同样跟随
   `HB` 的锯齿，说明问题在公共气压输入；若 EKF2 平滑而自定义状态锯齿，问题在
   自定义拟合/融合环节。

### 5.2 离线回放（log_89 / log_90）

`replay_ab.py` 直接读取旧 ULog 里的 `custom_estimator_status`（Mahony 四元数
和蒙皮后的 AZ_raw）与 `vehicle_air_data`，只重跑垂直级：全量加速度、4 Hz 选样、
α–β 校正。默认只回放正式配置 β=0.01：

```bash
python3 Tools/custom_estimator/replay_ab.py log_89.ulg \
    --alpha 0.2 --out replay_log89
python3 Tools/custom_estimator/replay_ab.py log_90.ulg \
    --alpha 0.2 --out replay_log90
```

如需与 β=0 的台架模式对照，显式加 `--betas 0,0.01`；两次回放使用完全相同的
选中气压样本和 α。

输出：

```text
height_vz_beta_compare.png   高度（β=0.01 vs EKF2 z）、垂速（vs EKF2 vz）、HB、v_baro
diagnostics_beta_0.01.png    本轮：HB/h_est、v_baro/vz、AZ_pred、r/修正量
replay_metrics.json          机器可读的完整指标
replay_summary.txt           静置波动、峰值与时间、停住回零、停稳高度差
```

回放使用模块实际记录的 IMU 状态时间（log_89 为 100 Hz 记录、log_90 约 100 Hz），
`dt` 取相邻记录行的真实时间差，而不是状态里可能被 logger 抽样过的 `dt_us`。
动态时间均以回放起点为零点。

### 5.3 log_91 离线实验：降低 α vs 在线残余零偏

> 本节前半部分是**历史 4 Hz 固件** log_91 的离线分析，继续用于对照和复现。
> 当前固件已去掉内部 250 ms 门限，新日志按 `SENS_BARO_RATE=20` 逐笔融合；
> 用 `plot_firmware_round.py`（所有 20 Hz 样本）和 `check_baro_shared_input.py`
> 分析新日志。

`replay_experiments.py` 面向 log_91，三组共用同一份 IMU、同一组**固件记录的**
约 4 Hz 气压样本和同一套初始化，只改变 α 或增加在线残余零偏：

```text
baseline   α=0.20 β=0.01，固定启动零偏
alpha010   α=0.10 β=0.01，固定启动零偏
online     α=0.20 β=0.01，固定启动零偏 + b_online
           b_online ← clip(b_online - Ki * r * dt_baro, ±limit)
           AZ_pred = AZ_debias - b_online
```

- IMU：由 `sensor_combined` 加速度和日志中的 Mahony 四元数重建到约 200 Hz；
  重建 `az_raw` 与日志 `az_raw_m_s2` 的 RMS 差约 0.0002 m/s²。
- 气压：直接使用固件记录的 `timestamp_sample_baro` / `baro_update_count`，
  保证三组使用完全相同的 ~4 Hz 样本；HB 为原始 `baro_alt_meter`，不平滑。
- 日志缺口：从状态/传感器时间戳不连续处检测，图中阴影标出，指标全部排除；
  缺口期间用固件参考状态增量桥接，三组施加相同增量。
- 在线零偏：遇到缺口、无效气压或 `dt_baro > 0.75 s` 暂停更新。

命令：

```bash
python3 Tools/custom_estimator/replay_experiments.py \
    "/path/to/log_91_2026-12-4-22-46-20.ulg" \
    --out build/custom_estimator_log91_experiments
python3 Tools/custom_estimator/verify_online_bias.py \
    --out build/custom_estimator_log91_experiments
python3 Tools/custom_estimator/plot_firmware_round.py \
    "/path/to/log_91_2026-12-4-22-46-20.ulg" \
    --out build/custom_estimator_log91_experiments
python3 Tools/custom_estimator/compare_log91_firmware.py \
    "/path/to/log_91_2026-12-4-22-46-20.ulg" \
    --out build/custom_estimator_log91_host
python3 Tools/custom_estimator/check_baro_shared_input.py \
    "/path/to/new_20hz_log.ulg" \
    --out build/custom_estimator_baro_check
```

`plot_firmware_round.py` 使用**所有** 20 Hz 气压样本，画 20 Hz 基线（Ki=0）
与 20 Hz 新固件（Ki=0.002）两组；`compare_log91_firmware.py` 把同一份 log_91
的 200 Hz IMU 和 20 Hz 气压输入真实 `VerticalEstimator`（无内部门限），与
离线核心逐拍比较。当前 20 Hz 结果：融合 3033/3033 相同，`b_online` 最大差
< 2e-9 m/s²，高度最大差 < 5e-7 m，垂速最大差 < 2e-6 m/s。
历史 4 Hz 版本的 612/612 对照仍保留在旧交付记录中；`replay_experiments.py`
仍按日志记录的 4 Hz 事件回放。

主要产物：

```text
height_vz_compare.png        左栏高度、右栏垂速；三组 vs EKF2；含全程和放大段
diagnostics.png              HB、r、AZ_pred、b_online
online_bias_sweep.png        Ki 扫描：停稳收益 vs 动作段跟踪代价
metrics.json                 完整指标
baseline_validation.json     与实机固件记录的对照
replay_summary.txt           简明文本汇总
REPORT.md                    指标表、结论、缺口与产物说明
verify_online_bias.{txt,json,png}  正负 0.03 m/s² 残余零偏的反馈方向校验
firmware_expected_ki0002_vs_baseline.png  台架默认 Ki=0.002：左高度、右垂速
firmware_expected_diagnostics.png         台架默认 Ki=0.002：HB、r、加速度、b_online
firmware_expected_summary.txt             20 Hz 预期停稳/峰值/零偏摘要
firmware_expected_metrics.json            20 Hz 基线/新固件完整指标
baro_shared_input.{txt,json}              新日志同源气压核对结果
```

`check_baro_shared_input.py` 输出：`vehicle_air_data` 实际频率、自定义融合笔数
和频率、自定义 `timestamp_sample_baro` 与 `vehicle_air_data.timestamp_sample`
的匹配率/高度差、EKF2 `ekf2_timestamps.vehicle_air_data_timestamp_rel` 的消费
笔数和匹配率、`estimator_status_flags.cs_baro_hgt`、`estimator_status.baro_device_id`，
以及两套最后 10 s 的 z/vz。历史 4 Hz 日志缺少 EKF2 诊断主题时会显示
“not logged”，不会报错。

固件集成后，`custom_estimator_status` 和 `custom_estimator status` 直接显示
`az_ki`、`az_online_bias_m_s2`、`az_online_updated`、`az_online_pause_reason`
以及实际进入预测的 `az_pred_m_s2`。

历史 4 Hz log_91 结果：Ki=0.002、限幅 ±0.02 m/s²，b_online 末值约
-0.0124 m/s²；末段静置平均 |vz| 由基线 0.0786 m/s 降到 0.0170 m/s，
升降峰值基本不变。α=0.10 把气压台阶中位数减半（0.0195→0.0100 m），
但气压跟踪时间常数由约 1.20 s 增到约 2.54 s，动作后稳定时间增加 0.5–1.3 s。

当前 20 Hz 固件（同一份 log_91 的 20 Hz 输入离线预测）：自定义融合
约 3028 笔/18.3 Hz；20 Hz 基线末段 |vz| 约 0.0295 m/s，新固件约
0.0293 m/s，`b_online` 末值约 -0.00115 m/s²；抬升峰值 -2.153 m/s
@210.70 s（基线）/ -2.152 @210.70 s（新），EKF2 -2.076 @211.61 s；
下降峰值 +2.069/+2.070 @212.17 s，EKF2 +2.021 @212.17 s。
20 Hz 下 α/β 每秒校正次数和 β 的 `r/dt` 项显著增大，4 Hz 调好的增益
使高度/垂速更嘈杂、抬升峰值提前约 0.9 s；在线零偏因 `r` 变小而作用减弱。
首轮只记录，不应同时改频率和增益。

### 5.4 log_92 / log_93：输出高度 τ 对比

`replay_output_smoothing.py` 从 ULog 重建同一份约 200 Hz IMU 和气压融合时序，
每个日志使用其**原始** α/β/Ki，分别回放 `CUST_HOUT_TAU = 0 / 0.05 / 0.10 s`。
三组共用输入、初始化和高度零点，只有 `h_out` 递推不同。

```bash
python3 Tools/custom_estimator/replay_output_smoothing.py \
    "/path/to/log_92.ulg" "/path/to/log_93.ulg" \
    --out build/custom_estimator_height_out
```

产物（每个日志一个子目录）：

```text
height_vz_tau_compare.png   左栏只比较高度，右栏只比较垂速；主过程/抬升/平台/尾段
diagnostics_tau.png         HB+h_fused、h_out-h_fused、最大单次气压校正放大、b_online/AZ_pred
metrics.json                完整指标
summary.txt                 简明文本
synthetic_output_check.png  3.5 cm 单次气压校正 + 纯 IMU 位移合成验收
```

log_92 原始参数 α=0.20、β=0.01、Ki=0.002；log_93 原始参数 α=0.16、
β=0.006、Ki=0.002。下表中“静置单拍跳变”是静置窗口内相邻 IMU 帧
（约 5 ms）`h_out` 差值的 p95/最大值；“抬升延迟”以融合高度达到总抬升量
20 % 的时刻为基准；“尾段”为日志最后 10 s。

| 指标 | log_92 τ=0 | log_92 τ=0.05 | log_92 τ=0.10 | log_93 τ=0 | log_93 τ=0.05 | log_93 τ=0.10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 静置单拍跳变 p95 [m] | 0.0137 | **0.0033** | 0.0022 | 0.0104 | **0.0025** | 0.0017 |
| 静置单拍跳变 max [m] | 0.0823 | **0.0092** | 0.0052 | 0.0588 | **0.0064** | 0.0038 |
| 抬升 20 % 相对 τ=0 延迟 [s] | 0 | −0.005 | +0.005 | 0 | +0.015 | +0.020 |
| 抬升段输出滞后最大值 [m] | 0 | 0.055 | 0.061 | 0 | 0.047 | 0.053 |
| 到达高处后稳定时间 [s] | 1.098 | **0.324** | 0.354 | 0.210 | **0.160** | 0.240 |
| 尾段高度均值 / 标准差 [m] | +0.094/0.048 | +0.092/0.047 | +0.091/0.045 | +0.039/0.037 | +0.038/0.036 | +0.037/0.034 |
| 尾段相对 EKF2 均值 [m] | +0.134 | +0.133 | +0.132 | +0.045 | +0.044 | +0.044 |

三组内部状态完全一致：`h_fused`、`vz`、`b_online` 的最大差均为 **0**。
回放内部状态与固件日志的对照：log_92 高度 RMS 5.0 mm（最大 103 mm）、
垂速 RMS 14.3 mm/s；log_93 高度 RMS 2.4 mm（最大 25.9 mm）、垂速 RMS
5.4 mm/s。最大值出现在快速升降与日志丢帧附近。

合成验收：

| 场景 | τ=0 | τ=0.05 | τ=0.10 |
| --- | ---: | ---: | ---: |
| 3.5 cm 气压校正：首帧最大跳变 [mm] | 7.00 | **0.83** | 0.58 |
| 3.5 cm 气压校正：到 90 % 用时 [s] | 0.395 | **0.415** | 0.460 |
| 纯 IMU 位移：输出与内部高度绝对差 max [m] | 0 | **0** | **0** |

结论：

- `h_out` 只平滑短时气压台阶：τ=0.05 把静置单拍跳变 p95 降到约 1/4、
  最大值降到约 1/9；τ=0.10 再降一半左右。
- 抬升开始时间几乎不变（相对 τ=0 为 −5…+20 ms）；快速抬升过程中
  `h_out` 相对 `h_fused` 的最大滞后约 5–6 cm，τ=0.10 只比 τ=0.05 多约 6 mm。
- 在这些日志中，τ=0.05 的“停在高处后稳定时间”反而短于 τ=0，因为输出
  过滤掉了平台段的单次气压台阶；τ=0.10 没有进一步明显收益。
- 尾段长期漂移在三组之间几乎不变，且与 τ 无关；漂移来自气压/在线零偏，
  不能靠输出平滑消除。
- **推荐默认 τ=0.05 s**：短时跳变显著减小，抬升延迟和过程滞后都很小；
  τ=0.10 仅在需要更平滑的静态显示时选用。τ=0 保留用于复现原始曲线。

## 6. 主机测试（已运行）

```bash
cmake -S . -B build/px4_sitl_test -G Ninja -DCONFIG=px4_sitl_test \
      -DPYTHON_EXECUTABLE=$(which python3)
cmake --build build/px4_sitl_test --target unit-AttitudeMahony unit-VerticalEstimator -j 8
./build/px4_sitl_test/unit-AttitudeMahony
./build/px4_sitl_test/unit-VerticalEstimator
```

### 姿态测试（8/8 通过，沿用第一阶段）

| 用例 | 检查内容 |
| --- | --- |
| `StaticLevelStaysLevel` | 平放静止初始化后就绪，横滚/俯仰保持 0，四元数归一 |
| `InitializationRecoversKnownTilt` | 已知 20° 横滚、-10° 俯仰输入，初始化角度与符号正确 |
| `PureGyroIntegrationMatchesExpectedAngle` | Kp=0 时绕 X/Y 轴积分 1 s 得到 ±0.49875 rad |
| `AbnormalStepIsSkipped` | 60/110 ms 跳过、0/负 dt 无效、随后恢复 |
| `CorrectionDrivesTiltBackToLevel` | Kp=0 保持角度；Kp=0.5 回到水平 |
| `TrustFollowsAccelNorm` | 1 g→1，0.5 g→0，0.775/1.225 g→0.5 |
| `AccelLowPassUsesDocumentedTimeConstant` | dt=5 ms、tau=5.305 ms 时 alpha≈0.4852 |
| `StaticWindowMustBeContinuous` | 中途运动重置 0.5 s 窗口 |

### 垂直测试（29/29 通过）

| 用例 | 检查内容 |
| --- | --- |
| `StaticInitializesAllStages` | 静置后 AZ 零偏/H0/垂直估计就绪，h≈0、vz≈0，α=0.20、β=0.01 |
| `TiltedStaticBiasIsZero` | 已知倾斜静置时 AZ_raw 和零偏≈0 |
| `AltitudeRiseMeansUpwardMotion` | `baro_alt_meter` 上升 → HB、h、vz 均为负（向上） |
| `FullAccelerationDrivesHeightAndSpeed` | 全量 1 m/s² 积分 1 s → vz≈1.0 m/s、h≈0.5 m，确认无 0.25 缩放 |
| `BetaZeroCorrectsHeightOnly` | β=0 时 HB 阶跃只改高度（α*r），垂速和 `vz_correction` 保持 0 |
| `AlphaBetaAppliesBothCorrections` | r=2 m、dt=0.25 s → dh=0.4 m、dvz=0.08 m/s |
| `EveryValidBaroSampleIsFusedAt20Hz` | 20 条 50 ms 样本在就绪后全部融合一次，rate-limited 为 0 |
| `BaroSlopeUsesSampleTimes` | 0.5 m/0.25 s 线性高度 → v_baro≈2 m/s，跨度正确 |
| `BaroTimeoutAndRecovery` | 3 s 无气压 → stale/valid=false；新 HB 恢复并清零垂速 |
| `AzBiasWindowMustBeContinuous` | 中途一次运动即重置 5 s 窗口 |
| `InvalidAndDuplicateBaroSamplesAreSkipped` | 非法高度/重复时间戳计数且不更新 |
| `BaroDeviceChangeInterruptsAndRebuildsZero` | 设备变化清空零点/估计，静置重建新 H0 |
| `BaroCalibrationChangeInterrupts` | 标定计数变化触发中断 |
| `LargeImuStepSkipsIntegration` | dt=200 ms 跳过积分并保留上一状态 |
| `OutputHeightZeroTauIsFusedDirectly` | τ=0 时 3.5 cm 气压台阶后 `h_out == h_fused` |
| `OutputHeightSmoothsSingleBaroStep` | τ=0.05 时 `h_fused` 先按 α·r 跳变，`h_out` 分拍追上 |
| `OutputHeightFollowsImuDisplacementWithoutBaro` | 无气压校正时 `h_out` 与 `h_fused` 同步移动 |
| `OutputHeightFreezesOnSkippedImuStep` | 无效 IMU 拍不推进内部高度，也不推进输出 |
| `OutputHeightResyncsOnStaleRecovery` | 断流恢复重新锚定内部高度时同步 `h_out` |
| `OutputHeightResyncsOnDeviceChange` | 气压计切换清零并重建后 `h_out` 与 `h_fused` 一致 |

### SITL 启动顺序检查

在 SITL 中先启动 logger、再启动估计器，确认同一份 ULog 同时包含
`custom_estimator_status` 和 EKF2 的 `vehicle_attitude`/`vehicle_local_position`。
（结果见第 8 节。）

## 7. 上板验收步骤

正式配置为 β=0.01（固件默认值），一次记录即可：

```text
param set CUST_ALPHA 0.20
param set CUST_BETA 0.01
param set CUST_AZ_KI 0.002
custom_estimator status      # 确认 alpha=0.20 beta=0.01 Ki=0.002，stage: complete
```

β=0 仅作为可选诊断：确认“气压只改高度、垂速纯 IMU”的行为时可临时
`param set CUST_BETA 0`，看完后恢复 `0.01`。

建议的动作序列（一次记录，记下动作时刻）：

1. **平放静置 30–60 s**：等待 `stage: complete`、`vertical_valid yes`。
   检查静置高度漂移、垂速波动和 `AZ_debias` 均值。观察 `b_online` 缓慢收敛、
   `az_online_updated` 在融合拍为 yes；`AZ_pred` 应等于 `AZ_debias - b_online`。
2. **原地倾斜并停住**：绕板中心缓慢倾斜 ±20–30°，每个角度停稳约 5 s，回正。
   检查横滚/俯仰方向和幅值；固定高度倾斜时自定义高度不应随角度明显偏离气压 HB。
3. **已知高差**：在两个尺量过的水平位置之间慢速/快速往返几次。
   检查高度跟随、停止后的过冲和回到原位的残差、垂速过零时间。
4. **快速换向**：手持快速抬升/放低并短暂停住，观察 `vz_est` 的方向、
   过零时间和停住后的波动；正式 β=0.01 下垂速应由气压样本按
   `β * r / dt_baro` 修正。若临时切到 β=0，则垂速只由 IMU 推动。
   重点看 `b_online` 在升降过程中是否被明显带偏：单次升降内变化应远小于
   ±0.02 m/s² 限幅。
5. **气压超时恢复**：拔掉/遮挡气压计（或停止其数据）超过 2.5 s，确认
   `baro_stale` 置位、`vertical_valid` 变 false；恢复后确认从新 HB 重新初始化。
   `az_online_pause_reason` 应为 `baro stale`/`stale recovery`，且 `b_online`
   在恢复的第一笔不更新。若设备或标定变化，确认 `baro_interrupted` 置位、
   `b_online` 清零且静置后重建零点。

向下为正的验收判据：

| 动作 | 输出高度 `h_out` | 垂速 `vz_m_s` |
| --- | --- | --- |
| 静置 | 接近 0，漂移小 | 接近 0 |
| 抬升 | 向负方向变化 | 负值 |
| 下降 | 向正方向变化 | 正值 |

常见判据：

| 现象 | 优先检查 |
| --- | --- |
| 静置高度缓慢漂移 | H0 是否在真正静置时建立、AZ 零偏、`CUST_ALPHA` |
| 垂速换向明显迟缓 | 先看 `az_pred_m_s2`、`CUST_BETA` 和融合间隔；20 Hz 下 β 回路显著增强 |
| β=0 时垂速长期漂移 | 预期行为：速度无气压修正；看 `AZ_debias` 残差，改用 β=0.01 |
| β=0.01 时高度/垂速同步性差 | `CUST_ALPHA`/`CUST_BETA` 比例、20 Hz 融合频率和气压噪声 |
| 倾斜时高度跟着角度变化 | Mahony 姿态/坐标方向/投影时间/AZ 零偏 |
| 气压恢复后高度跳变 | 预期行为：恢复时从新 HB 重新初始化；看 `baro_stale` 区间 |
| `baro_interrupted` 反复置位 | `vehicle_air_data` 的气压计选择或标定计数在变化 |
| 垂直估计长期不就绪 | 看 `ready_stage` 停在哪一级；静置判据是否被动作打断 |

## 8. 已验证结果

以下为本次构建和测试的实际结果；实机曲线仍需刷机后按第 7 节验证。

### 8.1 主机测试

| 测试 | 结果 |
| --- | --- |
| `unit-AttitudeMahony` | **8/8 通过** |
| `unit-VerticalEstimator` | **29/29 通过** |

垂直测试覆盖：静置全流程就绪、倾斜静置零偏、`baro_alt_meter` 上升对应向上、
全量加速度（1 m/s² → vz 1 m/s、h 0.5 m）、β=0 只改高度、α–β 公式、
20 Hz 下 20 条间隔 50 ms 的样本全部融合一次、气压斜率拟合与窗口跨度、2.5 s 超时恢复、
AZ 窗口连续性、非法/重复气压样本、设备变化重建零点、标定变化中断、
200 ms 大步长跳过；在线零偏默认增益、正/负残余方向、±0.02 限幅、
Ki=0 清零、气压超时恢复暂停、长 dt 暂停、设备变化清零、初始化前暂停；
以及 τ=0 直通、3.5 cm 台阶逐拍平滑、纯 IMU 位移同步、无效拍冻结、
断流恢复和气压计切换时输出同步。

### 8.2 固件

```bash
make px4_fmu-v5_default
```

| 项 | 结果 |
| --- | --- |
| 固件 | `build/px4_fmu-v5_default/px4_fmu-v5_default.px4`（1,772,810 B，md5 `49a8a210481e5358c31b4aac90db0c8b`） |
| 原始镜像 | `build/px4_fmu-v5_default/px4_fmu-v5_default.bin`（1,889,188 B，md5 `f5c34426f3c18012f469099d47409671`） |
| FLASH_AXIM | 1,889,188 / 2,064,384 B = **91.51%** |
| Flash 余量 | **175,196 B（约 171.1 KiB，8.49%）** |
| ULog 格式 | 本主题 1507 B；全局最大 1535 / 1600 B（含 heatshrink 32 B 余量） |
| SRAM1 | 46,000 / 376,832 B = 12.21% |
| 模块符号 | `custom_estimator_main`、`__orb_custom_estimator_status` 均在 ELF 中 |

裁剪前后（加入 h_out 之前的历史记录；同一分支、同一 20 Hz + 在线零偏代码；仅切换 8 个板级选项）：

| 项 | 裁剪前 | 裁剪后 | 节省 |
| --- | ---: | ---: | ---: |
| FLASH_AXIM | 2,038,332 B（余量 26,052 B / 1.26%） | 1,888,580 B（余量 175,804 B / 8.52%） | **149,752 B（约 146.2 KiB）** |
| `.px4` | 1,894,770 B | 1,772,022 B | 122,748 B |
| SRAM1 | 46,708 B | 46,000 B | 708 B |

停用的 8 项：

```text
CONFIG_MODULES_UXRCE_DDS_CLIENT=n
CONFIG_MODULES_SIMULATION_SIMULATOR_SIH=n
CONFIG_MODULES_UUV_ATT_CONTROL=n
CONFIG_MODULES_UUV_POS_CONTROL=n
CONFIG_MODULES_GIMBAL=n
CONFIG_DRIVERS_CAMERA_CAPTURE=n
CONFIG_DRIVERS_CAMERA_TRIGGER=n
CONFIG_MODULES_CAMERA_FEEDBACK=n
```

启动条件核对：`simulator_sih` 仅在 `SYS_HITL=2` 启动；相机触发/反馈仅在
`TRIG_MODE>0` 启动；`camera_capture` 仅在 `CAM_CAP_FBACK>0` 启动；`gimbal`
仅在 `MNT_MODE_IN>-1` 启动；UUV 控制仅在 UUV 机型；`uxrce_dds_client` 在
NuttX 上不会自动启动。普通 USB 台架默认 `SYS_HITL=0`、`TRIG_MODE=0`、
`CAM_CAP_FBACK=0`、`MNT_MODE_IN=-1`，不会尝试启动这些已裁剪模块。
保留 EKF2、自定义估计器、IMU/气压驱动、温度补偿、MAVLink、USB CDC、
SD logger、控制台诊断和固定翼/多旋翼/执行器链路。若以后要用相机、云台、
UUV、SIH 或 DDS，需要恢复对应板级选项并重新构建。

### 8.3 log_89 / log_90 离线回放（α=0.20，正式 β=0.01）

两份日志均为台架抬升/放低试验，`SENS_BARO_RATE ≈ 20 Hz`；最终配置 β=0.01，
选中间隔中位数 **268.5 ms**，8 点诊断窗口中位数约 **1.87 s**。下表同时保留
β=0 的台架对照列，仅用于说明 β 的作用，不是正式配置。
以下时间均为回放起点后的秒数，高度差为自定义 h − EKF2 z（同一静置段对齐零点）。

| 指标 | log_89 β=0 | log_89 β=0.01 | log_90 β=0 | log_90 β=0.01 |
| --- | --- | --- | --- | --- |
| 前 5 s 静置 vz 标准差 | 0.0010 m/s | 0.0051 m/s | 0.0006 m/s | 0.0040 m/s |
| 静置窗口合并 vz 标准差 | 0.0727 m/s | **0.0133 m/s** | 0.4560 m/s | **0.0452 m/s** |
| 抬升峰值（自定义 / EKF2） | −1.278 / −1.138 m/s | −1.160 / −1.138 m/s | −2.470 / −1.702 m/s | −1.992 / −1.702 m/s |
| 抬升峰值时刻（自定义 / EKF2） | +104.96 / +101.82 s | +104.96 / +101.82 s | +60.53 / +60.53 s | +60.52 / +60.53 s |
| 下降峰值（自定义 / EKF2） | 0.800 / 0.940 m/s | 0.911 / 0.940 m/s | 1.223 / 1.465 m/s | 1.287 / 1.465 m/s |
| 最后动作后回零（<0.05 m/s 持续 0.5 s） | 未达到 | **1.96 s** | 未达到 | **0.01 s** |
| 停稳后 1–3 s 平均 |vz| | — | 0.0171 m/s | — | 0.0114 m/s |
| 最后 10 s 高度差（均值 / 最大） | −0.249 / 0.348 m | **+0.011 / 0.113 m** | −1.190 / 1.397 m | **−0.033 / 0.120 m** |

结论：

- β=0 时气压只拉高度，垂速完全由 `AZ_pred` 积分；两份日志在停稳后垂速都不回零，
  log_90 的 AZ 零偏约 0.018 m/s²，漂移更明显。这是预期的台架模式行为，不是滤波错误。
- β=0.01 时静置垂速波动和停稳高度差都回到 EKF2 量级；log_89 的升降峰值与 EKF2
  相差约 0.02–0.03 m/s、时刻一致。
- log_90 快速动作时 `AZ_pred` 出现 ±8 m/s² 级尖峰，β=0.01 的抬升峰值仍比 EKF2
  大约 0.29 m/s；这属于全量加速度输入本身的动态误差，需要在实机上结合
  `az_pred_m_s2` 和 `baro_height_error_m` 继续观察。
- `v_baro` 仅作诊断；β=0 与 β=0.01 的曲线差异全部来自 `vz_correction_m_s`，
  日志中的 `alpha`/`beta` 字段可直接确认本轮参数。最终选用 β=0.01。

本次生成的正式配置图：

```text
build/custom_estimator_log89_beta001/height_vz_beta_compare.png
build/custom_estimator_log89_beta001/diagnostics_beta_0.01.png
build/custom_estimator_log90_beta001/height_vz_beta_compare.png
build/custom_estimator_log90_beta001/diagnostics_beta_0.01.png
```

`build/custom_estimator_log89_ab`、`log90_ab` 中的双 β 图保留为台架对照证据。

### 8.4 SITL：先 logger、后估计器

SITL（Gazebo x500，`PX4_GZ_HEADLESS=1`）启动时 logger 自动运行并先打开日志，随后才启动
`custom_estimator`。对生成的 ULog 检查结果：

| 话题 | 是否在 ULog 中 |
| --- | --- |
| `custom_estimator_status` | 是（1662 个样本） |
| `vehicle_attitude` | 是 |
| `vehicle_local_position` | 是 |
| `vehicle_air_data` | 是 |
| `sensor_combined` | 是 |

同一份日志中的就绪过程：

```text
attitude ready      ：启动即就绪（模块启动前板子已静置）
AZ bias ready       ：约 +4.9 s
baro zero ready     ：约 +7.3 s
vertical ready      ：约 +7.3 s，ready_stage=4
baro device / cal   ：6619404 / 1
```

SITL 启动阶段 `vehicle_air_data` 的 `calibration_count` 发生过一次变化，日志中
`baro_interrupted=1`、`baro_interrupt_count=1`，随后静置重建了零点；这正好验证了
“设备/标定变化 → 中断 → 静置重建 H0”的路径。

注意：该 SITL 结果来自上一版 95% 气压权重固件，仅用于确认日志/启动顺序；新 α–β
版本的静置表现由第 8.1 节确定性测试和 8.3 节离线回放给出，实机仍需按第 7 节记录。

### 8.5 QGC 模式切换（SITL 验证）

在 SITL 中用 `param set CUST_QGC_MODE` 切换后，`listener debug_vect` 实际读到：

```text
CUST_QGC_MODE=1 -> name: "CE_VERT"  x≈0.10 m, y≈0.04 m/s, z≈0.11 m
CUST_QGC_MODE=0 -> name: "CE_ATT"   x≈roll, y≈pitch, z≈relative yaw
```

两个模式按第 4 节的字段和勾选步骤使用即可。

### 8.6 出图脚本

对上述 SITL ULog 运行：

```bash
python3 Tools/custom_estimator/plot_ulog.py <log>.ulg --out /tmp/sitl_plot
```

成功生成姿态/高度/垂速对比图、`vertical_inputs.png`、`vertical_fusion.png` 和
`summary.txt`。
另外验证了两种边界情况：

- 16.6 s 日志配 `--compare-after 20`：脚本打印“窗口短于统计起点，使用整个窗口”的警告，
  仍生成全部可用图，不退出。
- 完全没有 `custom_estimator_status` 的日志：脚本给出明确警告，并用
  `vehicle_attitude`/`vehicle_local_position` 画出 EKF2-only 图，不退出。

### 8.7 修复格式超长后的 SITL 录包

移除恒为 0/false 的 `baro_rate_limited_count`、`baro_skip_rate` 后：

```text
CustomEstimatorStatus fields_total_length : 1507 B
全局 orb_untokenized_fields_max_length   : 1535 B（其它主题）
logger 缓冲                               : 1600 B（含 heatshrink 32 B 余量）
```

SITL（`PX4_SIM_MODEL=sihsim_quadx`）启动 `custom_estimator` 后录制约 24 s：
logger 无 `Format custom_estimator_status too long`；pyulog 同时读出

```text
custom_estimator_status : 5533 samples（height_m / h_out / hout_d / vz_m_s 全部可读）
vehicle_local_position  : 2828 samples（z / vz 全部可读）
vehicle_air_data        : 228 samples
```

`plot_ulog.py` 对该日志生成高度图（`custom h_out` + `h_fused` + `EKF2 z`）和
垂速图（`custom vz` + `EKF2 vz` + `v_baro`），均正常；旧日志没有
`baro_rate_limited_count`/`baro_skip_rate` 时脚本自动跳过，不影响出图。

## 参考

- QGC MAVLink Inspector（实时图表）：
  <https://docs.qgroundcontrol.com/Stable_V4.4/en/qgc-user-guide/analyze_view/mavlink_inspector.html>
- PX4 debug values / DEBUG_VECT：
  <https://docs.px4.io/main/en/debug/debug_values>
- PX4 消息定义：`SensorCombined`、`SensorBaro`、`VehicleAirData`、
  `VehicleAttitude`、`VehicleLocalPosition`、`DebugVect`：
  <https://docs.px4.io/main/en/msg_docs/>
