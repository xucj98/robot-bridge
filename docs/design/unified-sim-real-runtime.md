# 统一仿真、真机与离线回放运行时

> 实施方案 · 2026-09-08 · 已审阅

## 1. 目标与交付

robot-bridge 提供统一的模型服务、调度和控制器接口，使同一 policy 能通过适配接入 RMBench 仿真、X1Pro 真机及数据回放。
OpenPI 的训练与推理实现统一维护在独立 openpi 仓库；RMBench 提供仿真环境；OpenDM 和 Mem-0 分别提供模型推理能力。

本阶段先完成运行时重构和模型迁移，再通过以下实验验收：

| 模型 | 任务或数据 | 验收规模 |
|---|---|---|
| Pi0.5 full key-state、serial-soft | RMBench rearrange_blocks | 每种 100 rollout |
| DM05 history、nohistory | RMBench swap_blocks | 每种 100 rollout |
| Mem-0 官方 m1mix | observe_and_pickup、put_back_block、rearrange_blocks、swap_T、swap_blocks | 每任务 100 rollout |
| Pi0.5 drawer S2M v2 full-state、serial-soft | 对应 drawer-sorting 数据 | 每种回放同一组 5 episode |

共计 900 次仿真 rollout 和两组离线测试。仿真记录任务成功率；离线回放记录动作误差、memory 预测与时序对齐。

## 2. 架构与职责

```text
                      Policy Server
                 OpenPI / DM05 / Mem-0
                            ↑
                      infer / metadata / reset
                            ↓
                   Policy-family Scheduler
                       SchedulerBase
                            ↑
              get_obs(wait_condition) / execute
                            ↓
                       Robot Server
                  ┌─────────┼─────────┐
               RMBench    X1Pro     Replay
```

| 组件 | 职责 | 实现位置 |
|---|---|---|
| Policy Backend | 加载 checkpoint、模型输入变换、归一化、推理及算法内部状态管理 | 各 policy 库，bridge 提供服务适配 |
| SchedulerBase | 服务连接、现有调度循环、episode 生命周期、上下文失效和资源释放 | robot-bridge |
| Policy Scheduler / Adapter | 推理时机、请求组装、动作片段选择、反馈状态更新 | robot-bridge |
| Controller | 采集观测、执行动作、报告进度、管理环境生命周期 | robot-bridge 控制器适配层 |
| Benchmark Runner | 任务配置、seed 筛选、episode 调度和服务/子进程生命周期事实 | robot-bridge 评测入口 |
| Result Recorder | 结果目录、文件、指标、视频、metadata/config/command 持久化 | RMBench |

模型的归一化、投影和采样由模型库完成。Adapter 根据模型 metadata 映射原始请求与动作；控制器根据自身的单位、坐标系和时钟执行动作。
新增 policy 时增加相应 Backend 和调度适配；新增环境时实现 Controller 接口。

## 3. 工作空间与进程环境

每个实施或 review 任务拥有 `Projects/workspace/<task-role-id>/`，按需创建各仓库的 worktree。
每个 worktree 固定 source commit，建立自己的 `.venv`，使用 uv 缓存硬链接安装依赖；editable 指向该任务 workspace 内对应源码。
运行进程使用固定的源码与环境，生命周期结束后统一回收工作空间。

数据、模型、训练产物和评测结果的实体保存在原仓库约定目录，worktree 通过软链接访问。
各仓库用自己的 AGENTS.md、环境说明和一键脚本定义依赖与共享目录：RMBench 复用已有入口，openpi 和 robot-bridge 补齐入口。
集群路径放在各仓库被 Git 忽略的 `.local/README.zh-CN.md`；命令中的相对路径以对应仓库根目录为起点。

运行环境按组件分别配置：OpenPI 使用 Python 3.11，bridge 服务使用其声明的 Python ≥3.11，RMBench 仿真使用现有 Python 3.10 profile；OpenDM、Mem-0 各用独立 policy 环境。
启动记录包含源码 commit、解释器、依赖锁文件 hash、模型路径、端口及 GPU 分配。

### RMBench 仿真进程

bridge 的 Robot Server 中运行 `SimulationController` 代理，由它启动 RMBench 环境中的 `sim_worker`。
worker 脚本放在 robot-bridge 仓库，使用兼容 Python 3.10 的标准库和 RMBench 依赖，负责 SAPIEN 的创建、动作推进、观测和关闭。

代理与 worker 使用本机带长度帧的 stdin/stdout RPC；图像和数组传输包含 dtype、shape 与字节载荷。
协议使用专用输出句柄，环境日志输出到 stderr。代理负责握手、请求编号、超时处理和子进程回收。
对 Scheduler 提供统一的 Robot Server 接口。

## 4. 服务协议

Policy Server 提供 `get_metadata`、`infer` 和 `reset`，由 Backend 实现相应行为；每个 Scheduler 同时连接一个 Robot Server 和一个 Policy Server。
Robot Server 提供 `get_metadata`、`get_obs`、`execute`、`clear_actions`，以及 episode 的 reset、status、close。

两端 metadata 描述以下内容：

| 类别 | 字段 |
|---|---|
| 观测 | shape、dtype、字段顺序、joint/pose 空间、单位、坐标系和时间戳 |
| 动作 | 字段布局、单位、坐标系、夹爪映射、action horizon |
| 图像 | 相机语义、顺序、分辨率与颜色格式 |
| 时间 | 观测频率、控制频率、时间戳时基、队列进度单位 |
| 能力 | 支持的命令、队列等待条件和 episode reset 方式 |
| 反馈 | memory/history 字段及其读取位置、更新时机 |

Scheduler 在启动时取得两端 metadata，检查物理空间、时间和字段匹配，生成本次运行的有效配置。
缺失字段或能力不匹配时，返回具体错误并结束初始化；已配置的显式映射会进入运行记录。
模型结构由 checkpoint 确定，执行步数、队列延迟等运行参数在模型和控制器允许的范围内配置。

## 5. SchedulerBase 与模型调度

SchedulerBase 复用现有调度循环，负责连接与握手、episode 生命周期、上下文失效和清理。
默认迭代流程为：

```text
get_obs(wait_condition) → 组装输入 → 推理 → execute → 下一轮 get_obs(wait_condition)
```

真机保留现有带时间戳的动作队列、历史与未来状态查询，以及观测时间基准上的等待条件。
`get_obs(wait_condition)` 在一次请求中完成等待和取观测，减少通信往返并保持现有延迟对齐机制。
模型适配复用现有输入与动作组装入口；memory/history 的更新位置按各模型已验证的行为保留。
控制器在运行时按服务地址选择；episode 开始、结束和数据耗尽使用通用生命周期事件。

| 调度 | 特有逻辑 | 状态归属 |
|---|---|---|
| OpenPI | 主从状态窗口、已知未来动作、执行延迟、dense/token memory | Scheduler |
| DM05 | 当前视图、历史图像窗口、采样间隔与实际执行步数对齐 | Scheduler |
| Mem-0 | 观测更新时机、动作平滑与执行进度对齐 | Backend 保留现有 MemoryBank、融合特征和动作历史；Scheduler 负责执行调度 |

各算法沿用现有推理行为与状态归属：OpenPI 的递推 memory 和 DM05 的历史图像由 Scheduler 维护，Mem-0 的算法内部记忆保留在 Backend。
每个 episode 开始时，Scheduler 清理自身 context 并调用 Policy Backend 的 `reset`，成功后开始推理。
Backend 的 `reset` 清理跨次推理的 episode 状态；无此类状态的 Backend 返回成功即可。模型权重、计算图和可复用计算资源保持常驻。
验收通过连续多次推理对齐算法行为，并验证 reset 后新 episode 的输出与独立初始化一致。

## 6. 动作队列与反馈

真机由硬件 worker 随实际时钟执行动作，保留现有 `execute`、`get_obs(wait_condition)` 和 `clear_actions` 语义。
仿真参考现有 offline controller：`execute(blocking=False)` 将动作入队，随后 `get_obs(wait_condition)` 推进逻辑时间至队列满足条件，再返回观测。
`execute(blocking=True)` 在返回前推进队列；首次观测从初始化状态取得。
逻辑时间推进期间按视频和 policy 观测需求渲染；控制频率、图像采样、seed 和任务初始化沿用验收基线。
需要定位反馈的仿真调度从同一次响应取得观测对应的逻辑步数及 episode 结束状态。

反馈规格由 checkpoint metadata 描述，运行值由 Scheduler 持有：

```text
feedback.version
feedback.fields[] = {name, source, slice或token_index, mode, sample_index}
mode = query | executed_step
sample_index = 0 | executed_last
```

query 反馈沿用现有模型调度的更新时机；executed_step 反馈根据推进后的逻辑步数选择对应预测。
已部署 X1Pro query-level dense memory 取 `actions[0]`，RMBench full memory 取实际执行步对应的 tail；serial 根据模型协议递推预测 token。
drawer 的 `execution_end` 表示数据中子任务区间结束，其监督规则从 schema 恢复，并与一次动作 RPC 的结束分别记录。
DM05 历史图像按实际观测时刻和已执行步数建立窗口，沿用 checkpoint 的 history 开关、视图和间隔配置。
仿真 worker 沿用任务动作接口，逻辑步数与返回观测对齐。

reset、手动阶段切换和模式切换递增 epoch，清理排队动作及待提交反馈；回调仅接纳当前 epoch 的结果。
执行通信异常时沿用真机的停止与恢复流程；仿真记录错误并终止当前 episode。
失败处理考虑 Scheduler 与 Backend 的状态是否已更新；仿真无法确认状态一致时记录原因并结束当前 episode，下一 episode 完成双方 reset 后继续。真机沿用既有停止与恢复流程。
主臂接管与 homing 保留现有交互行为，teleop 断线进入 hold，重连后等待明确的模式切换。

## 7. 模型迁移与 checkpoint

独立 openpi 统一承载 Pi0.5 模型、输入输出变换、训练配置和 checkpoint 加载。
迁移时登记以下模型布局，并通过保存的配置恢复具体类型：

| 模型 | 布局与语义 |
|---|---|
| rearrange full | 14D 机器人状态、9D dense memory，补齐到 32D；phase、empty_mat_side、button_press_status 三字段 |
| rearrange serial | 14D 机器人状态补齐到 32D，三个离散 memory 字段作为 sidecar 输入 |
| drawer S2M v2 full | 14D 从臂输入、14D 主臂动作；completed_layers 位于 14:17，drawer_target 位于 17:20，补齐到 32D |
| drawer S2M v2 serial | S2M 机器人布局与两个离散 memory 字段；按已保存 transform 裁切和补齐 |

复用 openpi 对 tagged YAML 和 safe YAML 的加载路径，补齐对应配置模板和 schema。
迁移后的推理链保持 checkpoint 的参数、norm stats、图像处理、采样方式和动作含义。
正式仿真前，用相同观测、prompt、噪声和采样参数比较模型输出，并逐 query 检查反馈轨迹。

checkpoint 目录包含权重、assets/norm stats 和 metadata；metadata 保存训练配置、命令、数据说明及其更早的转换记录。
缺少 step metadata 时，将对应 `<run>/metadata` 原样复制到 `<run>/<step>/metadata`；已有文件保留，复制过程记录来源与 hash。

本轮使用的模型路径以 `RMBench/policy/pi05/checkpoints/` 为根：

```text
pi05_full_key_state/shared_memory_full_key_state_seed0/30000
pi05_rearrange_state_token_boundary_ablation/shared_memory_serial_soft_seed0/30000
pi05_x1pro_drawer_sorting_s2m_full_state/s2m_full_state_v2_seed42/30000
pi05_x1pro_drawer_sorting_s2m_serial_soft/s2m_serial_soft_v2_seed42/30000
```

前两组从 wuwen-11 收集权重及 run metadata；后两组在本集群已有 step metadata。
DM05 使用已有 history/nohistory 正式 checkpoint；Mem-0 使用官方 m1mix checkpoint，启动时固定路径与 hash。
每个迁移后 checkpoint 验证通过单一路径恢复模型、变换及推理配置。

## 8. 离线数据与实验记录

两个 drawer 模型共同引用 `drawer_sorting_x1pro_shared_memory_s2m_15hz_v2`：119 episode，15 Hz，horizon 30，query stride 15。
从 metadata 中固定同一组 5 个 episode，核对原始视频、状态、时间戳与 `anno/sort.json` 后执行回放。
两个集群的数据路径按 `/mnt/public3/` → `/mnt/public/` 镜像映射，映射配置保存在 `.local/README.zh-CN.md`，checkpoint metadata 保留原值。

回放将记录的机器人观测作为输入，递推预测 memory；未来上下文按执行队列中已知的动作构建。
真实轨迹和标注用于计算位置、旋转、夹爪误差，以及逐字段准确率、转移和时间对齐指标。
需要真实标签作为输入的诊断另行标注其输入来源。离线结果用于模型与部署链路检查，真机任务成功率由现场闭环测试衡量。

每次运行保存有效配置、命令、源码 commit、checkpoint 和输入 hash，并继承此前 metadata/config/command。
服务启动时记录各进程实际加载的源码与环境；结果同时保留模型产生时和本次运行时的来源。
正式 rollout 保存每个 episode 的 seed、初始化筛选结果、成功与失败信息、动作进度和视频引用。
开启视频时按视频帧率持续渲染；关闭视频时按 policy 观测需求渲染。
评测产物由 RMBench recorder 写入原 RMBench 根目录：

```text
eval_result/<experiment_group>/<run>/
  _result.txt                 # 最终指标
  eval_log.txt                # episode 结果
  stdout.log                 # 本次运行日志
  command.txt                # 命令、各组件 commit 与环境入口
  config.yaml                # 最终有效配置、模型引用与输入 hash
  episode_diagnostics.jsonl  # 逐 episode 诊断
  diagnostics_summary.json   # 诊断汇总
  checkpoint_metadata/       # 按原相对结构继承的 metadata/config/command
  episode0.mp4               # 已启用视频的 episode
```

`experiment_group` 是稳定实验目的，例如 `unified_runtime_reproduction_20260908`；同组容纳 model、history、smoke 与正式 run，时间戳只放在 run 名。
bridge 只把 reset、进程、视频和 episode 生命周期事实交给 recorder，不解释 RMBench 文件或指标。
字段含义、episode 编号和结果统计沿用 RMBench 约定，复用现有结果读取与汇总工具验证兼容性。
服务侧的 checkpoint metadata 连同更早的数据转换记录传递到结果目录；额外进程日志集中保存在同一 run 的子目录中。
每次运行使用唯一目录，启动和退出记录包含进程身份、返回码及已捕获的异常信息。
开发决策和失败定位结论写入 Git 管理的 `.worklogs/`，正式实验覆盖并验收后清理 smoke 与临时工作空间，正式产物保留在原仓库。

### 正式评测前的 smoke

每个待启动的正式 run 先执行一个 smoke test，其中包含两个串行 rollout：第一个开启 video，第二个关闭 video。两个 rollout 归属同一个 smoke run，分别记录有效配置与产物。
检查模型加载、episode reset、推理与执行、结果汇总、进程退出，以及各级 metadata/config/command 的继承。
视频检查包括文件可解码、帧数与执行过程匹配；关闭视频的 rollout 检查视频开关生效及按观测需求渲染。

流程为：完成修改与 review → 一个包含两个 rollout 的 smoke test → 核对保存产物 → 提交相关代码 commit → 启动正式 100 rollout。
smoke 记录实际源码基线及未提交状态；检查通过后提交经过测试的内容，正式运行从对应的干净 commit 启动。
若 smoke 后又修改影响实验的代码或配置，重新完成对应 smoke 与产物核对后提交。

## 9. 实施与 48 小时排期

T0 为方案确认、开始实施的时间。模型适配与控制器工作并行开发，共用接口通过 review 后进入正式评测。

| 时间 | 工作与交付 |
|---|---|
| T0–T4 | 补齐 openpi、robot-bridge 的 AGENTS.md、中文环境说明和一键 worktree 脚本；空白 agent 验证独立环境、import 与最小通信；准备模型和数据映射 |
| T4–T20 | 复用 SchedulerBase 调度循环并补齐生命周期、统一控制器，以及 OpenPI、DM05、Mem-0 适配；完成各模型数值与多 query 对齐 |
| T20–T24 | 独立 review；验证接管、reset、超时及 history；各正式 run 完成一个 smoke test（含 video 开/关各一个 rollout），核对产物后提交 commit；冻结评测配置 |
| T24–T42 | 并行执行 900 次仿真 rollout 与两组 drawer offline，持续汇总每项完成进度 |
| T42–T48 | 完成结果核对、问题复查、模型加载验收和文档移交 |

每个正式仿真 run 固定一张 GPU，串行完成全部 100 次 rollout；该 GPU 同时承担模型推理与仿真，各 policy 进程使用对应环境。不同 run 可以分配不同 GPU 并行运行。
调度基于可用显存和已有任务占用，优先分配空闲 GPU。
启动正式评测前分别计算 `任务剩余 episode ÷ 实测 episode/小时`，据此分配并发资源并更新完成时间。
900 rollout 若集中在 18 小时窗口，集群总吞吐需达到 50 episode/小时；最慢任务另核对完成时间。
每个 run 的 seed 筛选、episode 序列和结果汇总由该 run 的 runner 连续管理。
若短测显示 48 小时窗口不足，立即列出具体任务、资源缺口和调整后的预计完成时间。

## 10. 验收标准

- 空白 agent 按各库文档建立环境并启动服务，确认源码、解释器和 editable 路径正确。
- OpenPI、DM05、Mem-0 使用同一生命周期与执行协议，模型调度分别通过输入、动作和状态反馈检查。
- 关节/末端空间、单位、相机、时钟与模型 metadata 匹配；仿真初始化及动作执行与基线一致。
- 真机队列等待、观测时间对齐及 takeover 保持既有行为；仿真 execute → get_obs 的推进、提前结束和 reset 有可重放证据。
- episode 开始前完成 Scheduler context 清理与 Policy Backend reset；固定输入序列和随机条件时，各算法连续推理及 reset 后的结果与原实现一致。
- run 结束或异常退出时，释放所属子进程、仿真环境和视频资源。
- takeover 的自动/人工切换、主从同步、夹爪映射、homing、队列清理和断线 hold 通过回归验证。
- 每个正式 run 的一个 smoke test（含 video 开/关各一个 rollout）及产物检查通过，相关代码已提交，正式运行记录该 commit。
- Pi0.5 两组、DM05 两组和 Mem-0 五任务各在单 GPU 上串行完成 100 rollout，结果与同版本环境中的基线逐项比较。
- eval_result 的目录、字段和统计可由 RMBench 现有结果工具读取，上游 metadata/config/command 完整继承。
- 两个 drawer 模型完成同组 5 episode 回放，提交逐 episode 动作、memory 指标及可视化。
- 在独立工作目录中仅提供 checkpoint 路径即可恢复推理，结果可追溯至训练及数据转换配置。

## 11. 后续训练

运行时与评测验收后推进 wash-cup 的 full key-state、serial-soft 训练，full 优先。
除出现 label 6 的 episode 整集排除外，使用全部可用数据训练，norm stats 基于同一训练数据计算。
标注空隙和缺损数据在转换前明确处理规则；drawer 数据按自身 schema 解释标签。
两种训练均采用单卡 batch 32、20k steps，参考耗时约 18 小时；offline 固定使用同组 5 个训练 episode。
训练前验证 memory 布局、预训练投影初始化、action loss mask 和 token CE 的梯度，以及与部署接口的一致性。
