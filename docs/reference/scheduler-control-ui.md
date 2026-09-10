# Scheduler 控制面与操作 Web UI

> 与代码同步维护的 as-built 文档；最后核对：2026-09-10。

面向数据采集员的操作界面 + 面向开发者的远程调试通道。scheduler 进程内嵌一个
control server（HTTP 页面 + JSON WebSocket 同端口），浏览器打开即用，无需在
操作机器上部署任何东西。

## 启用

端口是启动参数（不进 config yaml，与其他 server 端口约定一致）。
**默认关闭**——批处理/离线评测直接调 `run_scheduler.py` 时不会额外监听端口；
交互部署入口 `scripts/remote_server/run_scheduler.sh` 会显式开启：

```bash
# 手动开启（只有显式传参这一种开启方式，无环境变量兜底）：
python scripts/run_scheduler.py --config ... --control-port 8088
# run_scheduler.sh 总是开启，端口号取目标机器的 RB_CONTROL_PORT（缺省 8088）
```

启动 scheduler 后，任意能访问 scheduler 机器的浏览器打开：

```
http://<scheduler-host>:8088/
```

## UI 功能

按 scheduler 类型自适应显示：

| 区块 | 显示条件 | 功能 |
|------|---------|------|
| 模式 | takeover scheduler | 空闲 / 遥操作 / 自主运行 切换（快捷键 i/t/a） |
| 录制 | 总是 | 开始/停止录制（录制中红色脉冲）；采集人输入框——填写后录制包名为 `<person>@<model-name>@YYYY_MM_DD_hh_mm_ss.tar`（model-name 取 checkpoint 目录末两级 `<run>-<step>`，来自 policy metadata 的 `policy_dir`；未填写用默认 `episode_<时间戳>.tar` 命名） |
| Phase | 模型带 key_state | 0-9 阶段按钮（含标注名）、phase 锁定 |
| Prompt | 模型带 prompts 或支持 `set_prompt_text` | 预置指令选择、完整 instruction 输入、模板填目标、待应用预览与当前 VLA 指令 |
| 执行控制 | openpi scheduler | latency_step 加减、单步模式、下一步 |
| Gripper 映射 | openpi_takeover | teleop 夹爪映射 a/b 输入（停止输入 800ms 或 Enter/失焦自动应用） |
| 突发姿态控制 | robot server 声明支持 | 读取并设置从臂腰高、头部 yaw/pitch；takeover 必须先进入空闲，普通 openpi 必须先开启单步暂停 |
| Kp/Kd 实验调节 | robot server 声明支持 | idle 下以 ±1/±5/±10% 调整全部 12 轴；事务式重载、读回验证、失败回滚，不写厂商 YAML |
| 调试 | 总是 | scheduler / policy / robot / master 四路日志查看 |

UI 操作与终端快捷键调用**同一组方法**，两边可以混用；状态每 0.5s 刷新。
**UI 页面也支持与终端相同的快捷键**（0-9 / p / l / [ ] / s / Enter / r / h，
数字键经 `press_digit` 走 scheduler 侧同一状态机，phase/prompt 模式与终端一致，
页面顶部有当前数字模式指示）。

openpi scheduler **启动即暂停**（单步模式）：第一条动作要按 Enter（或 UI
"下一步"）放行，或按 s 切到连续执行。例外：`debug_iterations > 0` 的批处理
运行（冒烟测试等无人值守场景）不暂停。

**homing = 任务重置**（快捷键 h，UI 有确认框）：请求后立即强制暂停并丢弃
飞行中的预测 chunk（它基于 homing 前的观测，直接执行会导致机器人摆回原轨迹），
实际的 homing 调用与管线重置发生在主循环的下一次迭代起点——phase 回到
initial_phase、phase 锁定清除、步数对齐重建、prompt 保留；完成后保持暂停，
按 Enter 开始新任务。

**手动 phase 切换立即生效**：按下 0-9 时若有一条用旧 phase 上下文推理中的
chunk，它会被丢弃（epoch 机制），旧 phase 的预测不会进入 phase 历史；代价
是切换后机器人有零点几秒的动作暂停（队列残余走完、新推理接上）。

**takeover 的模式切换保留 phase 与锁定**：teleop/idle → autonomous 时，
接管前的 phase（或期间手动设置的值）作为新任务上下文的种子，锁定状态原样
保留；与 homing 的"全量重置"语义区分。

**突发姿态控制不会修改部署默认值**。页面先读取当前值，操作者确认后才下发；服务端
再次校验腰高 `0～0.78 m`、yaw `-1.2～1.2 rad`、pitch `-0.06～0.9 rad`。
下发前要求 action source 已暂停，并清空未执行动作；腰高命令期间控制器短暂切换为
关节位置模式，到位或失败后都恢复末端位姿模式。要修改下一次启动姿态，应去启动器
`:8200` 的“机器人初始状态”面板。

### 自定义 instruction

在原控制台 `http://<scheduler-host>:8088/` 的 **Prompt（任务指令）** 区操作：

1. 选择“完整指令”并输入任务文本；或选择“模板填目标”，填写目标物体。
   模板预设提供“放到盒子里”和“放到盘子上”，也可以直接编辑模板文本。
   例如 `pick the {target} and put it into the box` + `red cup` 生成
   `pick the red cup and put it into the box`。
2. 核对“待应用指令”，点击“应用到 VLA”。成功后“当前 VLA 指令”显示 Scheduler
   返回的实际文本；之后按原有单步、连续执行或 autonomous 控制流程运行。
3. 要恢复训练指令，直接点击原有预置 prompt 按钮。自定义文本不会加入或改写预置列表。

完整指令最多 2000 个字符，去掉首尾空白，保留内部换行和花括号。模板只支持
`{target}` 占位符；用 `{{` / `}}` 表示普通花括号，目标内容不会再次展开。
模板最多 2000 字符、目标最多 200 字符，展开后的最终文本仍受 2000 字符限制。
模板和草稿保留在当前页面中，刷新页面后恢复默认；这里的模板独立于 loop YAML。

输入、切换输入方式、失焦与状态轮询均不会提交草稿，输入框、文本框、下拉框和
中文输入法组合输入期间不会触发全局机器人快捷键。外部 manual_bridge / 终端换
prompt 时，“当前 VLA 指令”同步更新，正在编辑的草稿保留。提交失败或连接中断时
显示错误并保留草稿；未收到响应的应用请求不会自动重发，重连后可核对实际状态。

`openpi` 与 `openpi_takeover` 都支持，即使模型 metadata 没有 `prompts`，仍显示
自定义输入区。连接不支持 `set_prompt_text` 的旧 Scheduler 时只显示预置列表。
更新 robot-bridge 源码/安装后，刷新控制台即可加载新版页面；旧 Scheduler 尚不支持
该接口时需更新并重启 Scheduler，保留原启动参数和 `--control-port`。

此页直接设置 **VLA** 的 prompt。Runtime/loop 的本轮 instruction 和 VLM Monitor
由 `/manual` 管理，需要两端同步时继续通过 `/manual` 提交任务。

浏览器回归测试使用真实控制服务、Policy 传输和模拟机器人，覆盖两类 Scheduler：

```bash
python -m pip install playwright
python -m playwright install chromium
python -m pytest -q tests/scheduler/test_prompt_ui.py
```

## JSON 协议

浏览器页面与 control server 之间是 JSON 文本帧（无 msgpack / numpy），
第三方工具（脚本、平板 app）也可以直接接入：

```jsonc
// 状态快照
{"id": 1, "cmd": "status"}
→ {"id": 1, "status": "ok", "state": {"scheduler": "...", "iteration": 42,
   "recording": false, "phase": 3, "prompt": "...", ...}}

// 触发动作（与键盘快捷键同一代码路径）
{"id": 2, "cmd": "action", "name": "set_phase", "args": {"phase": 3}}
→ {"id": 2, "status": "ok"}

// 日志（target: scheduler | policy | robot | master）
{"id": 3, "cmd": "get_log", "target": "policy", "lines": 200}
→ {"id": 3, "status": "ok", "lines": ["...", "..."]}
```

policy/robot/master 的日志通过 scheduler 已有的 transport 连接代理获取
（各 server 的 `get_log` 命令，读取进程内环形日志缓冲），浏览器不需要
直接访问那些机器。

动作一览（按 scheduler 支持情况注册，未注册的返回 error）：

| action | args | scheduler |
|--------|------|-----------|
| `toggle_recording` | — | 所有 |
| `set_person` | `{"person": str}` | 所有（采集人，写入录制包名；服务端净化为 `\w`/`-`，截断 64 字符） |
| `set_mode` | `{"mode": "idle"/"teleop"/"autonomous"}` | takeover 系列 |
| `homing` | — | takeover（主+从并行）、openpi scheduler（从臂） |
| `set_phase` | `{"phase": 0-9}` | openpi scheduler（带 phase 模型） |
| `toggle_phase_lock` | — | openpi scheduler（带 phase 模型） |
| `set_prompt` | `{"index": N}` | openpi scheduler（带 prompt 模型） |
| `set_prompt_text` | `{"prompt": "完整 instruction"}` | openpi / openpi_takeover，无需预置 prompts |
| `press_digit` | `{"digit": 0-9}` | openpi scheduler（按 digit_mode 设 phase 或选 prompt） |
| `toggle_digit_mode` | — | openpi scheduler（phase+prompt 模型） |
| `adjust_latency` | `{"delta": ±1}` | openpi scheduler |
| `adjust_move_steps` | `{"delta": ±1}` | openpi scheduler（与 latency 共享 horizon 约束：latency + move ≤ action_horizon） |
| `toggle_single_step` / `step` | — | openpi scheduler |
| `set_gripper_map` | `{"scale": a, "offset": b}` | openpi_takeover（teleop 夹爪映射 `slave = a × master + b`，master 上报原始 0-1 行程，映射在 relay 转发时应用；默认 a=4.5, b=0） |
| `get_robot_pose` | — | robot server 声明支持姿态能力时；返回 `pose` |
| `set_robot_pose` | `{"lift": m, "head_yaw": rad, "head_pitch": rad}` | 同上；仅安全暂停状态可调用，返回实际到位 `pose` |
| `get_controller_gains` | — | X1 Pro gain tuning；读取百分比、12 轴实际值和控制器状态 |
| `adjust_controller_gains` | `{"gain":"kp"/"kd","delta_percent":±1/±5/±10}` | 仅稳定 idle；重载并读回验证 |
| `reset_controller_gains` | — | 仅稳定 idle；Kp/Kd 恢复厂商基准 100%，不写 YAML |

`status` 返回的 `actions` 字段是当前 scheduler 注册的动作名列表，UI 据此
决定按钮显示与快捷键绑定。

外部 manual_bridge 操作页通过 `set_prompt_text` 传入自定义指令。支持最多 2000 个
字符，去掉首尾空白并保留内部换行；空文本及非字符串返回 error。
该动作更新 `status.prompt` 和下一次 policy 请求的 `prompt`，不改写训练 `prompts`
列表。与按索引换 prompt 一样，指令改变会使旧上下文推理出的 chunk 失效；重复设置
相同文本不会再次使预测失效。文本接口也适用于 metadata 不带预置 prompts 的模型。

## 远端 tmux 会话

`scripts/remote_server/run_*.sh` 现在把服务跑在目标机器的 tmux 会话里
（rb_policy / rb_robot / rb_master / rb_scheduler）：

- ssh 断链不再杀死服务；重跑同一脚本 = reattach 查看实时日志；
- Ctrl-B d 脱离（服务继续跑），Ctrl-C 停止服务（pane 停留显示退出信息，回车关闭）；
- pane 内用 `bash -lc` 重新加载 `~/.profile`，不受 tmux server 驻留旧环境变量影响；
- policy server 的 GPU 用目标机器的 `RB_POLICY_GPU` 选择（默认 0）。
