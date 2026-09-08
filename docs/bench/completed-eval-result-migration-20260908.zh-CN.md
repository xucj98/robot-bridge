# 已完成评测结果的 RMBench stable 链接（2026-09-08）

bridge 保留以下旧入口，供原有 command、metadata 和人工定位继续读取。实体的 canonical 归属在
同级 RMBench checkout；旧入口都是软链接，原始实体也保留为相邻
`.migration-verified-backup-20260908` 备份目录。

| 已完成结果 | bridge 兼容入口 | RMBench canonical 入口 |
| --- | --- | --- |
| Pi05 full，92/100 | [`pi05_rearrange_full`](../../eval_result/bridge-pi05-smoke-execution-20260908-pi05-full-formal-f1_formal/pi05_rearrange_full) | [`pi05_rearrange_full_formal_20260908`](../../../RMBench/eval_result/unified_runtime_reproduction_20260908/pi05_rearrange_full_formal_20260908) |
| Pi05 serial，34/100 | [`pi05_rearrange_serial`](../../eval_result/bridge-remaining-evals-20260908-pi05-serial-f2-083400_formal/pi05_rearrange_serial) | [`pi05_rearrange_serial_formal_20260908`](../../../RMBench/eval_result/unified_runtime_reproduction_20260908/pi05_rearrange_serial_formal_20260908) |
| drawer offline replay，10/10 episode exit=0 | [`bridge-drawer-offline-execution-20260908-wuwen1-gpu1-20260907T234000Z`](../../eval_result/bridge-drawer-offline-execution-20260908-wuwen1-gpu1-20260907T234000Z) | [`pi05_drawer_offline_replay_20260907`](../../../RMBench/eval_result/pi05_drawer_offline_replay_20260908/pi05_drawer_offline_replay_20260907) |

drawer 是离线 replay 证据，未被写入 Pi05 simulation success-rate 组。两个 `policy_exit.json` 的
`returncode: -15` 与 `shutdown_requested: true` 表示十个 episode 已全部 `exit.json: 0` 后的受控
SIGTERM 清理。

最终逐文件复核在
[`RMBench/logs/completed_eval_result_migration_20260908/final_recheck_20260908/`](../../../RMBench/logs/completed_eval_result_migration_20260908/final_recheck_20260908/)。
该审计对每个 source backup、canonical target 和 bridge legacy-follow 路径比较 regular-file SHA-256
与 raw symlink-text SHA-256；full、serial 与 drawer 三者的 source/target/legacy tree hash 分别为
`bd99a922d25ac6466a2d34b8a5967062ace2cbb05d0207ba22e8b6e200d08152`、
`89dacdf7dbd486e6923105d63cd15c66ecae1b5b85b7de84263b6c580502e081` 和
`a69c49c73e6905cc06b17f380f54190a53980fad0420c47d69203acf98e006d3`。
