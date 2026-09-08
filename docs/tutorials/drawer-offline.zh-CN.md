# Drawer S2M v2 offline

复用 `OpenPiOfflineScheduler` 和 `X2RobotOfflineController`。只有 metadata
`memory.dense_layout.mode=s2m` 启用新布局；原 SM2SM/真机路径维持原行为。
S2M 使用单帧 slave[0:14]，full memory[14:20] 或两字段 token；递推只在
execute 成功后提交，dense 仍取 actions[0]。不向模型提供 master GT 或标注。

GPU 分配、集成提交固定后，从仓库根运行：

```bash
.venv/bin/python scripts/launch/drawer_offline.py \
  --manifest <input_manifest.json> --raw-root <drawer_raw> \
  --rmbench <RMBench根目录> --policy-python <独立policy环境的python> \
  --output eval_result/<新run名称>
```

端口沿用 `RB_POLICY_PORT` / `RB_ROBOT_PORT`，CLI 可覆盖。两模型按 manifest
相同的 `[1,22,23,24,26]` 顺序逐集运行；policy 每模型常驻，episode 开始 reset。
入口固定 last_infer/last_infer、latency=0、move=15，核对 metadata 的 15Hz、
horizon=30、query_stride=15。输出目录必须不存在；失败保留记录并停止。
运行前要求 bridge、RMBench 的 tracked 修改已提交。当前补丁阶段仅做 CPU 验证。

结果继承 checkpoint metadata（排除代码快照），记录 manifest/输入/metadata/lock
hash、组件 commit、解释器、实际服务 metadata、配置、命令和退出状态。
每集仍产出 metrics.json/JPG，新增 NPZ 保存动作、memory 预测/GT 及时间索引。

- 原 `robot_mae` 按原队列执行帧评分，保留其定义。
- `action_supervision_mae` 与 drawer 动作曲线按 query+预测偏移评分。
- NPZ 同时保存 query、supervision、execution 的 target/source 索引；零基索引。
  原队列第一个动作执行到 query+1，不为监督对齐改变队列时序。
- dense memory 按 supervision 帧评分；serial 两 token 每 query 仅评分一次。
  dense 按离隐式零 one-hot 最近的类别解码（最大值 >0.5 才选非零类别），另报 MAE。
- 两字段 GT 复现 v2 半开标注规则；execution_end 是标注终点。
  无前置观察的 drawer_target dense 区间屏蔽评分，GT 不进入观测或递推。
- 每字段输出 accuracy、samples、transition_count 和 transition_accuracy。
  transition_accuracy 只衡量采样 GT 发生变化处的类别正确率，不表示事件检测精确率。
  汇总 accuracy/MAE 按有效样本数加权，转移按转移数加权。

worktree 的共享链接由 [环境入口](../worktree_env/README.zh-CN.md) 创建；数据位置通过 `--raw-root` 指定，实验产物位置遵循 RMBench 的实验规范。
