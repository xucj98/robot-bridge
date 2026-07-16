# Scheduler 控制面与操作 Web UI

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
| 模式 | takeover scheduler | 空闲 / 遥操作 / 自主运行 切换，homing |
| 录制 | 总是 | 开始/停止录制（录制中红色脉冲） |
| Phase | 模型带 key_state | 0-9 阶段按钮（含标注名）、phase 锁定 |
| Prompt | 模型带 prompts | 任务指令列表选择 |
| 执行控制 | smp2smp scheduler | latency_step 加减、单步模式、下一步 |
| 调试 | 总是 | scheduler / policy / robot / master 四路日志查看 |

UI 操作与终端快捷键调用**同一组方法**，两边可以混用；状态每 0.5s 刷新。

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
| `set_mode` | `{"mode": "idle"/"teleop"/"autonomous"}` | takeover |
| `homing` | — | takeover |
| `set_phase` | `{"phase": 0-9}` | smp2smp（带 phase 模型） |
| `toggle_phase_lock` | — | smp2smp（带 phase 模型） |
| `set_prompt` | `{"index": N}` | smp2smp（带 prompt 模型） |
| `adjust_latency` | `{"delta": ±1}` | smp2smp |
| `toggle_single_step` / `step` | — | smp2smp |

## 远端 tmux 会话

`scripts/remote_server/run_*.sh` 现在把服务跑在目标机器的 tmux 会话里
（rb_policy / rb_robot / rb_master / rb_scheduler）：

- ssh 断链不再杀死服务；重跑同一脚本 = reattach 查看实时日志；
- Ctrl-B d 脱离（服务继续跑），Ctrl-C 停止服务（pane 停留显示退出信息，回车关闭）；
- pane 内用 `bash -lc` 重新加载 `~/.profile`，不受 tmux server 驻留旧环境变量影响；
- policy server 的 GPU 用目标机器的 `RB_POLICY_GPU` 选择（默认 0）。
