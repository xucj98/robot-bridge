# 统一仿真/真机运行时：输入准备阶段记录

本阶段只准备验收输入和既有结果索引；没有实现模型或控制器代码，也没有启动 GPU 训练或评测。

机器可读入口是 `configs/input_manifests/unified_sim_real_runtime.json`。其中路径使用 `RMBench`、`OpenDM`、`drawer_raw` 和 `wuwen11_RMBench` 别名；机器绝对路径只保留在忽略的 `.local/README.zh-CN.md`。

## Pi05 rearrange checkpoint 决策

对 `RMBench/policy/pi05/checkpoints` 做了浅层 run 索引，并比对候选的 `metadata/train_config.yaml`、`metadata/command.txt` 和 `params/ocdbt.process_0/manifest.ocdbt`。

| 目标 | 本地近似候选 | 结论 |
| --- | --- | --- |
| full key-state / `shared_memory_full_key_state_seed0` / rearrange | `swap_blocks_full_key_state_seed0` | 训练数据、实验名和参数 manifest 不同，不能复用。 |
| serial-soft / `shared_memory_serial_soft_seed0` / rearrange | `swap_blocks_serial_soft_seed0` | 模型配置、训练数据、实验名和参数 manifest 不同，不能复用。 |

因此两组精确 30k checkpoint 保持从 `wuwen-11` 向 RMBench 持久目录的补齐传输。两条命令均使用 `rsync -a --ignore-existing --partial`，先复制对应 run 的 `metadata` 到 step 目录；已有目标文件不覆盖。

| checkpoint | PID | 持久 pid/log | 完成判定 |
| --- | ---: | --- | --- |
| full key-state | 2974027 | `RMBench/policy/pi05/checkpoints/_input_audit_transfer/full_key_state_30000.rsync.pid` / `full_key_state_30000.rsync.log` | PID 以退出码 0 结束；仅执行 `rsync --dry-run --delete --exclude=/metadata/` 的权重/assets 检查且无 itemized change；权重/assets hash 与 run metadata → step metadata hash 分开一致。绝不执行真 delete。 |
| serial-soft | 2974028 | `RMBench/policy/pi05/checkpoints/_input_audit_transfer/serial_soft_30000.rsync.pid` / `serial_soft_30000.rsync.log` | PID 以退出码 0 结束；仅执行 `rsync --dry-run --delete --exclude=/metadata/` 的权重/assets 检查且无 itemized change；权重/assets hash 与 run metadata → step metadata hash 分开一致。绝不执行真 delete。 |

父 agent 可据此接管长传输监控；Pi05 rearrange runner 必须等待对应三项完成判定，不能用当前部分目录启动。

## Drawer 五集输入

同一组 raw drawer episode 已固定为 metadata 中首五个 `missing_observation_items=[]`：index `1, 22, 23, 24, 26`。每集已核对三路视频、轨迹 JSON、`anno/tags.json`、`anno/sort.json`；源频率均为 30 Hz，视频帧数与轨迹帧数一致。两个 S2M v2 checkpoint 使用相同顺序回放。全内容 hash 未作为阶段 gate，计划输出到忽略的 `.local/hashes/drawer5-inputs.files.sha256`。

## 仿真 baseline 与中期 gate

manifest 为九个仿真 run 逐项记录了 `success/total/source/commit`、已存在的 `first_50`、实际 eval 配置/命令引用和吞吐记录状态。Pi05 full/serial 的既有吞吐约为 55.1 / 50.2 episode/hour；DM05 与 Mem-0 保留结果没有可靠的完整起止时间，因此标为未记录，新的正式 run 必须记录。

所有 run 是一个连续的 100 accepted episode run。第 50 条首先报告相对完整历史 baseline 的差距，同时用固定 seed=0 的 `first_50` 作辅助比较；第 100 条与既有总 baseline 比较。任一方向的绝对成功率差超过 10 个百分点即开始排查，但继续当前 run，不能改 seed、配置、checkpoint 或采样设置。Mem-0 `swap_T`（6/85）和 `swap_blocks`（57/71）是已有但不完整 baseline，50 条仅保留其 `first_50` 辅助比较，100 条比较需明确没有完整历史 baseline 的限制。

## 只读运行态

唯一一次运行态快照在 `2026-09-08T02:13:31+08:00`：旧 Mem-0 单任务训练曾观测为使用 `execution_module_train_swap_blocks_batch48.yaml` 的 8-rank `torch.distributed.run`，该旧快照未保留 host 归属。m1mix baseline 的 formal metadata 指向 `wuwen-1`，但本输入审计没有查询远端 PID，因此运行态为 `unknown`；父的 GPU 快照仅表明 wuwen-1 物理 GPU0/5 各占用 27 GB，不能据此归属任务。未操作这些任务，也不再轮询。GPU 不重复检查，正式启动前再做一次资源复查。

## 最终输入哈希验收（2026-09-07T20:24:17.123829+00:00）

重新只读计算 wuwen-11 两组 params/assets 的 relative path、size、SHA-256，与 Confucius 当前本地 manifest 全项一致：full 19 文件、serial 18 文件。两组远端 run metadata 各 6 文件与本地 step metadata 完全相同。没有重新复制权重、覆盖文件或生成 datasets.json。进程退出码没有持久记录，完成判定使用内容全匹配证据。

drawer 旧 PID 1012270 仅有开始日志和空临时输出；本次重新计算五集的全部 30 个必需文件 SHA-256，并保存可机器读取证据。所有 checkpoint/data 输入标为 ready，正式运行仍依赖环境与运行代码验收。

m1mix 运行态采用父提供的 wuwen-1 20:15 UTC 记录：swap_T 完成 99/100、成功 8；swap_blocks 完成 82/100、成功 66；远端 PID 仍 running。本次未查询进程或 GPU，未将该进度升级为最终 baseline。
