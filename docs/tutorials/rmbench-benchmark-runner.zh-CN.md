# RMBench Benchmark Runner

入口编排 Runner → Robot Server → Simulation Scheduler → Policy Server。bridge 只记录
生命周期事实；RMBench recorder 写入评测产物。正式 GPU 运行由父任务分配。
独立环境由本库的 `.local/create_worktree.sh` 创建，见 [环境说明](../worktree_env/README.zh-CN.md)。实验路径通过启动参数和 manifest 指定。

## 实际 scheduler 入口

已有 Robot/Policy Server 启动并加载目标模型后，runner 使用 `--scheduler-config` 调用
`scripts/run_scheduler.py`，每个 accepted rollout 传独立 `--episode-file`。该文件保存
controller 实际 reset 响应，入口读取顶层 `instruction`，写入 simulation scheduler 的
`params.prompt`。无 instruction/task_args 时保留 accepted 失败记录并非零退出。
不再生成无人读取的 run_context.json。真机 scheduler 禁用 episode-file。

```bash
.venv/bin/python scripts/launch/rmbench_benchmark.py \
  --manifest "$MANIFEST" --run-id dm05_swap_blocks_history \
  --result-run dm05_swap_blocks_history_smoke_20260908T000000Z \
  --experiment-group unified_runtime_reproduction_20260908 \
  --result-recorder "$RMBENCH_ROOT/script/eval_diagnostics.py" --mode smoke \
  --source-root "RMBench=$RMBENCH_ROOT" --source-root "OpenDM=$OPENDM_ROOT" \
  --scheduler-config configs/scheduler/dm05.yaml \
  --robot-url "$RB_ROBOT_URL" --policy-url "$RB_POLICY_URL"
```

scheduler 配置和 simulation 注册由对应组件 patch 提供；当前独立基线没有这些组件。
controller v4 在实际 setup_demo 后按原 evaluator 的 RNG 顺序生成 instruction，并回传
解析后的 task_args。policy metadata 必须代表实际已加载模型；runner 会读取两端 metadata，
校验 policy_dir 并保存。checkpoint启动时按输入审计scope验证一次，state_stats实际路径/hash另检。DM05使用service_info.runtime，Mem0使用provenance；缺少source/interpreter/依赖证据会拒绝。OpenPI新字段仍待作者，不以manifest ready替代运行验收。

### RMBench 首帧状态探测

RMBench worker 对 `get_obs`、`execute`、`reset` 串行处理。某次观测尚在运行时，runner 的
`get_episode_status` 收到最后一次完整状态，并标记 `episode_status_source: cached`；它只说明
worker 仍在运行，不能被当作 terminal。worker 已退出会明确返回 `worker_state: lost`，runner
记录基础设施错误并回收子进程。这个处理不改变 scheduler 自身的 `get_obs` 预算，也不把超时
episode 计入正常结果；scheduler 的实际超时仍需保留其 traceback 和 worker 日志排查。

需要定位首帧时，独立诊断 launcher 可为 `params.worker_trace_path` 指向 run 的 `processes/`
目录。worker JSONL 记录每个 request id 的 `get_obs_enter`、实际 `get_obs_render_enter`、返回或
error；runner 在失败 episode 的 diagnostics 中保留至多 64 条 `bridge_rpc_timeline`，显示请求
写入、锁获取、非阻塞缓存状态探测和 worker lost。该 launcher 使用 `--mode diagnostic`
和指定 episode，只用于取证，不能作为 smoke 门禁或 formal 成绩。

## 结果与 smoke

RMBench recorder 在原仓库写入 `eval_result/<experiment_group>/<run>`，非空 run 拒覆盖。
smoke/formal 保留原 `_result.txt`；diagnostic 改写不含成功率入口的 `diagnostic_result.txt`，并保留
eval log、诊断、视频、config、command 与 metadata 继承；runtime 中单列 `rmbench_execution_tree` 的实际
source-root HEAD，与 `input_manifest.source_commit` 分开记录，不复制代码快照。`experiment_group` 按稳定实验目的命名，model、history、smoke
和正式 run 归在同组，时间戳只用于 run 名。

`--run-id` 只选择 manifest 中的 canonical run。可选 `--result-run` 是原样交给 recorder 的
结果 leaf 标签；未提供时由 recorder 使用其默认命名。bridge 不生成结果路径或时间格式。

smoke 固定两个 accepted rollout，视频分别 ON/OFF。`usr_args.test_num=2`，
profile 的100保留为输入审计值。只要求任务正常完成、产物有效，不要求模型两次成功。reset.overrides.test_num固定沿profile100供instruction生成。
专家预检 rejected 可换 seed；accepted 运行异常保留分母、总状态 failed、入口非零退出。
terminal后等待scheduler末帧update及正常退出，非零/超时才停止进程并判失败。
正常任务失败保留任务 diagnostics.primary_failure_reason，运行异常另存原原因与异常信息。

正式运行仍固定100集。smoke 比较 Git 可见源码内容 hash，dirty smoke 提交后相同内容可复用；
任意内容变化需重测。另比较启动命令/配置、实际两端 metadata、recorder来源、profile与run。
源码只记录 hash，不保存快照。内容/有效环境身份一致时允许正常commit变化，保留原始各时点commit。DM05/Mem0已按交接字段校验；OpenPI新字段与GPU组合smoke仍待验收。

第50与100集对完整历史 baseline 作主比较，绝对差严格大于10个百分点才记录触发，使用整数
交叉乘法避免浮点边界。first50 仅辅助，不 OR 主触发。Mem0 不完整 baseline 明确标注。
触发不会修改 seed/模型/配置或混跑。drawer 实际执行由独立 offline 入口负责；其结果归档与格式由 RMBench 持有，bridge 只保留兼容入口。

### 2026-09-08 Pi05 full-key-state 正式复现

`pi05_rearrange_full` 完成 100 个 accepted rollout，结果为 92/100（92%），`_result.txt`
完成时间为 10:03:53。产物位于
[`RMBench/eval_result/unified_runtime_reproduction_20260908/pi05_rearrange_full_formal_20260908`](../../../RMBench/eval_result/unified_runtime_reproduction_20260908/pi05_rearrange_full_formal_20260908)。原 bridge 结果叶保留为指向该实体的兼容软链。

| gate | 本次 | 历史 complete baseline | 差异 | 判定 |
| --- | ---: | ---: | ---: | --- |
| 50 accepted | 46/50 | 93/100 | 1pp | 在 10pp 内 |
| 100 accepted | 92/100 | 93/100 | 1pp | 在 10pp 内 |

来源为统一 bridge runtime `2a3bc0d`、RMBench `cb884f8` 与独立 OpenPI worktree
`4d2468f`；`config.yaml` 保留 checkpoint/输入 hash 和继承 metadata。该复现沿用相同
checkpoint、任务配置与门限，但 92/100 与历史 93/100 不能宣称位级相同。

### 2026-09-08 Pi05 serial-soft 正式复现

`pi05_rearrange_serial` 完成 100 个 accepted rollout，34/100（34%），`_result.txt` 时间为
12:16:29；产物位于
[`RMBench/eval_result/unified_runtime_reproduction_20260908/pi05_rearrange_serial_formal_20260908`](../../../RMBench/eval_result/unified_runtime_reproduction_20260908/pi05_rearrange_serial_formal_20260908)。原 bridge 结果叶保留为指向该实体的兼容软链。

| gate | 本次 | 历史 complete baseline | 差异 | 判定 |
| --- | ---: | ---: | ---: | --- |
| 50 accepted | 15/50 | 36/100；first50=15/50 | 6pp；辅助比较 0pp | 在 10pp 内 |
| 100 accepted | 34/100 | 36/100 | 2pp | 在 10pp 内 |

实际执行 source 为 bridge `f01586b`、RMBench `cb884f8`、OpenPI `4d2468f`；与历史 serial 使用同一
`shared_memory_serial_soft_seed0/30000` checkpoint、`demo_clean_eval`、seed 0、`pi0_step=30`、
`state_history_size=0`、`state_step=1`、`query_stride=20` 与 `eval_video_count=5`。
诊断为 completed，100 集无 `runtime_error`；66 个普通任务 Fail 保留 task reason，而非运行异常。
结果保留 source/checkpoint/metadata/输入 hash 及继承记录；CPU reader 测试与 episode0–4 解码均通过。
34/100 是同一配置下的复现值，不宣称与历史 36/100 位级相同。

## CPU 验证

bridge 生命周期测试使用 recorder 替身；RMBench fixture 用真实 recorder 和原 reader，不使用 GPU：

```bash
# robot-bridge worktree
.venv/bin/python -m pytest tests/benchmark -q

# RMBench worktree
.venv/bin/python -m unittest discover -s tests -p 'test_eval_diagnostics.py' -v
```

正式模式要求实际robot/policy启动命令，拒绝缺失或true等占位；scheduler命令由入口生成。
配置沿load_config/apply_overrides解析并保存无env_map的有效YAML，子进程只读该文件。
resolved task_args写顶层传统视图（附episode_id），每集完整原响应另留episodeN.json。
官方m1mix训练/转换metadata上游未提供时明确标注，保留official_release、实际权重/stats身份、
有效模型配置中Qwen来源与历史eval链；不伪造训练metadata，不据此永久拒绝官方模型。

Stage4：scheduler正常exit0可能晚于上一条非终态快照，runner仅补采一次状态确认终态；
仍非终态或非零则失败。Pi05独立metadata审计在复制前核验，继承记录逐文件SHA256。
传统RM读取器使用usr_args._runtime；同值batch_id仅为旧reader兼容，usr_args同时保存
实际生效horizon。已初始化gitlink必须clean且checkout等于pin；
未初始化且未参与执行的条目只保留状态，不下载、不当作已加载依赖证明。
