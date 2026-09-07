# 九个仿真验收配置

`runs.json` 是启动配置索引，runner 的 `--manifest` 仍读取输入审计格式，不直接读取此索引。基于输入 commit `34854e2` 和 runner stage3 patch（SHA256 前缀 `d8e03769`）。复用现有 robot controller、OpenPI backend；新增三个 simulation scheduler 配置、DM05 30步裁剪配置、五个 Mem0 官方任务配置。

DM05 checkpoint 输出50步，backend显式裁剪前30步；scheduler随每次30步执行采集历史，history开关及最多5帧沿checkpoint metadata。Pi05 move_steps=30继承原pi0_step；Mem0 action_strip/action_horizon=30，global_task继承官方部署配置，attention沿已审计sdpa实验。

每run固定一张GPU连续串行100个accepted episode，seed=0。先用同一配置运行2集smoke（视频ON/OFF），正式只改变rollout数量和视频安排。50/100 gate双向比较完整历史baseline，绝对差>10个百分点立即排查；前50同seed记录仅辅助。不得据结果换seed/配置或拆成两个run。

Mem0 swap_T已核实8/100、swap_blocks已核实80/100；九run均有完整历史baseline。formal_gate_ready=true仅表示历史baseline完整，不表示GPU或环境验收已通过。新版只供下一新profile复制并冻结，已启动smoke/formal的executor manifest不更新。

Wegener评审集成本目录后使用其独立bridge/RM-sim/RM-mem0/OD/openpi环境执行。机器完整命令及派生launch manifest位于本worktree ignored `.local/launch-nine/`；路径见 `.local/README.zh-CN.md`。派生manifest仅拆分持久输入与recorder源码alias，原输入及hash证据不变。不新增运行时实现。
