# openpi takeover 控制状态机

> 与代码同步维护的 as-built 文档；最后核对：2026-07-19。

梳理 `OpenPiTakeoverScheduler` 需要维护的状态、所有会改变状态的事件、
以及两者的耦合关系。

> 2026-07 修订：phase 从 per-step 的 PhaseTracker 简化为**单个标量**——openpi
> 训练管线对每个样本窗口只写一个 phase 值，不存在窗口内的 per-step phase 变化，
> 因此推理侧也只需维护 last phase。这消除了"步数对齐"这一整类状态，
> teleop→auto 的处理相应从"重置"弱化为"重同步"。

## 1. 状态清单

### scheduler 侧

| 状态 | 内容 | 谁改它 |
|------|------|--------|
| **phase**（标量） | 当前 phase 值，铺满 state 窗口所有行 | 每个执行的 chunk 推进（取 `end−latency−1` 步的预测 = 下次 obs 时正在执行的步）；手动 0-9；homing 归零 |
| **phase 锁定** | 锁定时 chunk 执行不推进 phase | l 键 / UI；homing（任务重置）清除 |
| **context epoch** | 上下文版本号，用于判定在飞 chunk 的推理结果是否过期 | 手动 phase/prompt、homing 自增；每次 obs 快照 |
| **prompt** | 当前任务指令 | 手动 0-9（prompt 模式） |
| **digit_mode** | 0-9 目标是 phase 还是 prompt | p 键 |
| **latency_step** | 管线延迟步数 | [ / ] 键 |
| **single_step / step_event** | 暂停态（单步门） | s 键、Enter；homing 强制置位；进 auto 强制清除 |
| **auto_starting** | 下一次迭代是否按"全新自主起步"处理（无 wait_condition、drop-master 形态 state） | start auto / homing 置位；chunk 执行后清除 |
| **mode / pending_mode** | idle / teleop / autonomous | i/t/a 键 / UI，迭代边界生效 |
| **homing_requested** | homing 排队标志 | h 键置位；执行后清除 |
| **recording** | 录制状态（robot 侧为准，scheduler 镜像） | r 键 / UI |
| **gripper 映射**（scale/offset） | teleop 时 `slave = scale × master(0-1) + offset`，relay 转发时应用（master 上报原始行程）；任务语义——有的任务不需要张满，调小更顺手 | UI `set_gripper_map`；默认 4.5 / 0（config 可覆盖）；与模式切换无关，不影响 autonomous |

### robot 侧（scheduler 的假设依赖它们）

| 状态 | 内容 | 备注 |
|------|------|------|
| **动作执行队列**（pending） | 未执行的指令 | wait_condition 计数、未来 master 的来源；**每次模式切换被清空**（`clear_actions`，主从两臂——切换立即生效，也让录进 mcap 的动作来源边界准确） |
| **动作历史缓冲**（`_action_queue`） | 已下发指令的时间序列 = **master 历史** | policy chunk 和 teleop `push_action` 都写入 → teleop 期间 master 历史无缝；`clear_actions` 只截未来、历史不动；homing 后清空（回退到实测 slave 位姿，等价于开机初始化） |
| **动作来源**（`/robot_bridge/action_source`） | idle / teleop / autonomous | scheduler 每次切换下发（`set_action_source`），robot 发布为 ROS2 topic 并录进 mcap；纯遥测，不参与控制 |
| 实测 slave / 图像缓冲 | 传感器流 | 始终新鲜，无需维护 |

隐式状态是 auto_starting 和 context epoch，历史上的 bug（homing 摆回、手动 phase
被旧推理覆盖）都源于此，现在都有专门机制覆盖。

## 2. start auto（auto_starting）与任务重置

**任何进入 autonomous 的路径**（开机启动、homing 之后、idle/teleop → auto）
都是同一件事：`auto_starting = True`，下一次迭代按"全新自主起步"处理——

- obs 请求**不带** wait_condition（队列里没有 policy 动作在飞）；
- obs 请求**不要 master**，state 按训练的 **drop-master 增广形态**构造：
  master 列全部行 = 当前帧 slave，mask 全 1（对齐 ArxInputs 的
  `random_drop_master`），不依赖 robot 侧的空队列回退行为；
- 插值锚点用实测 slave 当前位姿（机器人此刻停在哪就从哪起步）。
- 首个 chunk 从 `action[0]` 开始执行；稳态才跳过 `latency_step` 个预测。
  fresh auto 推理期间没有旧 chunk 在执行，若仍从 `action[latency_step]`
  起步，会在一个 policy 周期内从实测位姿直追未来目标。

**任务重置**（homing）= start auto 之外额外做：phase→initial、清锁、epoch
自增（废弃在飞 chunk）、robot 清动作历史、保持暂停（Enter 放行）。
teleop/idle → auto 则不碰 phase/锁定/prompt/latency（普通成员变量，天然
存活），且立即运行（切 auto 即开跑指令）。

## 3. 事件 × 状态矩阵

"—" = 不影响。

| 事件 \ 状态 | phase | 锁定 | prompt | 暂停态 | auto_starting | robot 队列/历史 | 在飞 chunk |
|---|---|---|---|---|---|---|---|
| idle→teleop / teleop→idle | — | — | — | — | — | **未执行的清空**、历史保留 | 无（非 auto 无推理） |
| idle/teleop→auto | 保留 | 保留 | — | **强制清除** | 置位 | 同上；历史沿用（teleop 轨迹即 master 历史） | 无 |
| auto→idle/teleop | — | — | — | — | — | **未执行的清空**（2026-07-27 起，此前是"残余走完 ~latency 步"）、历史保留 | **丢弃** |
| homing（任意模式；**先降 idle**，2026-07-27 起含 autonomous） | **→initial** | **清除** | — | **强制暂停** | 置位 | **清空** | **丢弃** |
| 手动 phase（0-9） | →手动值 | — | — | 单步门放行（旧 chunk 丢弃、重推、重新暂停） | — | 残余走完 | **丢弃**（epoch） |
| 锁定/解锁（l） | —（锁定期 chunk 不推进它） | 切换 | — | — | — | — | 不丢 |
| 手动 prompt | — | — | →选中值 | 单步门放行（旧 chunk 丢弃、重推、重新暂停） | — | 残余走完 | **丢弃**（epoch） |
| 单步（s/Enter）、latency（[ ]）、录制（r） | — | — | — | 对应切换 | — | — | — |

耦合大幅收敛：phase 相关状态只剩 {phase, 锁定, epoch} 三个标量，改动入口是
chunk 执行、手动设置、homing 三处。recording / prompt / latency / digit_mode
均独立。

## 4. 遗留疑点

1. **homing 在 takeover 下结束于 idle+暂停**：需再按 a 进 auto。语义自洽，
   数采员培训时讲清"h 然后 a"。
2. **训练侧 phase 语义现状**：ArxInputs 目前只在 `smw2smw` 模式统一窗口 phase
   （`state[:, 28] = state[0, 28]`，取窗口最老帧），sm2sm+key_state（v2/v3）
   实际是逐帧 phase 进窗口。推理侧已按统一标量实现（当前步语义）；训练侧
   后续对齐时注意"最老帧 vs 当前帧"的取值差异。离线评测对比见
   results_scalar_*（与 per-step 基线 0.00550/0.991、0.00990/0.971 对照）。
