# swap_blocks 最终baseline及实体保留

父23:17 UTC通知后独立只读核验完整结果：100连续episode、80成功，summary/_result/eval_log/diagnostics一致；前50为38/50，末episode99 seed100194。command/config/metadata源码4827f83及评测参数一致，小文件hash见swap-blocks-final证据。原metadata stale字段保留；PID2238606退出归属父wuwen-1 SSH检查，本轮未查询其他任务/训练/GPU。

更新自有bridge manifest、runs和ignored launch-manifest为80/100 complete；九run已有完整历史baseline。自有RM主表和复现记录同步80%。不触碰已启动executor manifest/源码；下一新profile复制新版并冻结，自有旧launch副本已保留。

Mem0Inputs实体仍被新smoke/formal引用，旧run完成也禁止移动/清理。最终统一迁回原repo并保留必要旧入口，先解除实时realpath identity依赖；ignored retention.json已登记。没有移动、复制权重或runtime改动。
