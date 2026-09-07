# swap_T 最终baseline补齐

父21:16 UTC通知后只读swap_T现有结果：100连续episode，8成功；summary、_result、eval_log及diagnostics一致，末episode99/seed100107，first50=6/50。command/config/metadata源码commit一致为4827f83。小文件hash、配置核对及原metadata stale字段差异记录于configs/input_manifests/unified_sim_real_runtime.swap-t-final.json，原产物未改。

正式输入manifest、run索引及ignored launch-manifest同步swap_T=8/100 complete。swap_blocks仅采用父报告74/90、wuwen-1 PID2238606仍running，complete=false，旧进度保留；未轮询，下一次父检查不早于22:16 UTC。训练未查，GPU未启动。

自有RMBench文档worktree更新experiments主表及m1mix复现记录，待父集成回原repo；没有直接编辑主checkout。算法YAML、runtime和checkpoint hash证据未变。CPU交叉校验三个manifest/索引与主表一致通过。
