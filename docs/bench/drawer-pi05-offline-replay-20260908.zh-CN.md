# Drawer Pi0.5 两模型离线回放验收

> 实验快照：2026-09-08；执行 bridge `2a3bc0da862ec9657f63bef1d317c1f6bb85d523`、OpenPI `4d2468f7788c6d0aa0829be8dec2e34a0230fc13`。这是固定录制数据的 offline replay，不是机器人闭环测试，不报告或推断真机成功率。

## 范围与输入

- 模型：`pi05_x1pro_drawer_sorting_s2m_full_state/s2m_full_state_v2_seed42/30000`，以及 `pi05_x1pro_drawer_sorting_s2m_serial_soft/s2m_serial_soft_v2_seed42/30000`；训练 commit 均为 `3f7086271dbe49100323496218caf0ed69b761b3`。
- 数据：`drawer_sorting_x1pro_shared_memory_s2m_15hz_v2`（119 episode）中的 `[1, 22, 23, 24, 26]`，30 Hz 输入、15 Hz 回放、horizon 30、query stride 15。五集的 `anno/sort.json` 都含 label `6`，映射为 `item_3`。
- 输入内容树摘要：`9334f4bb4e096b95cd16dc6eb2a8e7e0de0721e64153f332404f2ae9fa2defa5`；manifest SHA-256：`9f33defc4e41666c265c2fbd33af4861d5d23b1424e5ab0a450b12ac7905529e`。

## 结果

10/10 episode 的 `exit.json` 都是 `{"returncode": 0}`，每个模型均有 17,393 个 replay execution action。`robot_mae` 对实际 execution target 评分；`action_supervision_mae` 对 query-horizon supervision target 评分，二者不可当作真机成功率。

| 模型 | robot MAE | action supervision MAE | completed accuracy / transition | drawer accuracy / transition | memory MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| full-state | 0.014099 | 0.014667 | 0.996608 / 0.600（15） | 0.994308 / 0.700（30） | completed 0.004141；drawer 0.005792 |
| serial-soft | 0.013627 | 0.014180 | 0.997418 / 1.000（15） | 0.994836 / 1.000（30） | 不适用：离散 token |

Full-state 的 memory 按每个 action frame 评分（17,393 行）；serial-soft 按唯一 policy query 评分（1,162 行）。两种表示不能把 memory 样本数混合比较。

## 执行与产物

执行于 `wuwen-1` 的 GPU1；launch-time `provenance.json` 记录的实际 launcher argv（cwd 为本 worktree）为：

```bash
/mnt/public/xcj/Projects/workspace/bridge-drawer-offline-execution-20260908/robot-bridge/.venv/bin/python scripts/launch/drawer_offline.py \
  --manifest configs/input_manifests/unified_sim_real_runtime.json \
  --raw-root /mnt/public/datasets/x1pro/table_clean --rmbench /mnt/public/xcj/Projects/RMBench \
  --policy-python /mnt/public/xcj/Projects/workspace/bridge-drawer-offline-execution-20260908/openpi/.venv/bin/python \
  --output eval_result/bridge-drawer-offline-execution-20260908-wuwen1-gpu1-20260907T234000Z --policy-port 18946 --robot-port 19946
```

外层 `CUDA_VISIBLE_DEVICES=1`、`PYTHONPATH=<bridge worktree>` 和 `MPLBACKEND=Agg` 只在后续审计中补录，未伪称为 launch-time 环境文件。结果根为：

`bridge-drawer-offline-execution-20260908-wuwen1-gpu1-20260907T234000Z` 是上方实际 launch argv 使用的原 bridge 入口；它保留为兼容软链。

归档后的 canonical 结果根为 [`RMBench/eval_result/pi05_drawer_offline_replay_20260908/pi05_drawer_offline_replay_20260907`](../../../RMBench/eval_result/pi05_drawer_offline_replay_20260908/pi05_drawer_offline_replay_20260907)。该组只表示离线回放证据，不属于 nine-simulation 正式 success-rate 组。

checkpoint 全树摘要：full `9c2a6eb51d5e76ed02ad5f04390d3b6dfc751e4b73e82fa427c4d438c0652906`；serial `e961bf623eb527a91b3609763edcab620aea1203da7d7e813e489a17d91fe6a5`。RMBench launch commit 为 `fd533233e4003d43dfe4506cba760e5fa23cddf9`；bridge/OpenPI lock SHA-256 分别为 `d0b8ab334df0387d2d53dcf7c6acc29a48252b733b0d6c187e46e19136180b58`、`5e3a9a0a12d9a6048afea5591f4520c98585499cbd4a8343dcabfe2aaed94e3d`。

## 独立审计结论与入口

独立 Huygens 审计 PASS：NPZ 指标和 checkpoint 全文件 hash 重算通过；11 个结果软链均指向持久原仓库或持久数据目录，没有 workspace target。静态路径复核确认 S2M 请求不发送 `master_state_ts`，不向策略输入未来 master GT。结果 metadata 不含代码快照；`stdout.log` 指向持久 runner log，SHA-256 为 `bc692f14e9df87db068b8ef8107e7440a6d5227e1043046203e95cde6f1d239e`。

- `provenance.json`：launch-time argv、bridge/RMBench commit、解释器和 manifest/lock hash。
- `execution_ancestor.json`：命令、配置、训练 metadata、输入和 checkpoint 祖先链；后续审计文件与 launch-time 文件分开标注。
- `offline_replay_validation.json`：10 个 NPZ 的独立重算和 full/serial 对齐规则。
- `symlink_target_audit.json`：11 个软链和 stdout 持久性检查。

这些 JSON 及每集的 config、metrics、NPZ、JPG 都在上述 RMBench canonical 结果根；不把任何源代码快照写入 metadata。
