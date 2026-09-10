# Memory v1 scheduler 与旧 full 诊断

> 与代码同步维护的 as-built 文档；最后核对：2026-09-10。

带 `metadata.memory_config` 的 checkpoint 由 `openpi_client.memory_config` 解析。
真机、offline 和 RMBench simulation scheduler 都复用同一个 `MemoryContext`：每次
infer 在原有机器人 `state`、images 与 prompt 旁发送有序的 `memory_input_ids`（`(F,)`）；
checkpoint 的真实输入 transform 负责 full one-hot 或 serial token 编码。输出 transform
保留已解码的 `memory_prediction_ids`，full 为 `(H, F)`、serial 为 `(1, F)`，而 `actions`
始终只包含机器人动作。`MemoryContext` 检查该 layout 和类别范围，按 controller 确认的
transport handoff 轨迹位置提交 feedback；它不从动作尾部解码或重编码 padded state。`memory=[]` 不
要求任一 memory wire field。scheduler 不解析训练配置，也不复制编码或 decoder。

`synchronous_rows` 的已接受 chunk 会让下一次观测排空 controller queue；该轮同时
采用同步几何：不请求 pipeline future rows，并从模型 row 0 开始执行。其他轮次仍按
配置的非零 `latency_step` 保持原有流水线。完成证据是 controller 执行线程或 worker
成功 handoff 所确认的已消费轨迹前缀：实时插值 tick 可以跳过中间端点，因此它不是单纯
SDK 发送次数，也不是手臂已物理到位的声明。

`execution.rows` 是 Memory v1 checkpoint 的固定执行长度；控制面不会提供
`adjust_move_steps`。action-row 反馈的 index 是 0-based model index，必须小于 H；
diagnostics 同时记录人读的 1-based row number。`last_executed` 只在真实执行进度
确认后选择对应行。监督标签相同不表示模型的不同输出行相同，因此不会自动把
`first`、`last_executed` 或 `index` 互相替换。

## scheduler 侧安装 `openpi-client`

Memory v1 scheduler 只需要 `openpi_client.memory_config`，不需要 OpenPI 训练、JAX
或 Torch。发布时由经过 review 的 OpenPI 源树构建 wheel；不要让 scheduler 通过
`pip install openpi-client` 按名称从索引解析，因为同名旧包不保证包含该模块。当前
训练交付的来源 commit 是 `ffa308d5485a2c8222d3e7735b08723c6e93a237`。本任务
OpenPI worktree 的等价 cherry-pick 也可用于构建，只要 client package tree 与该
commit 相同。

在有固定 OpenPI 源树的构建机上：

```bash
OPENPI_ROOT=/path/to/openpi
OPENPI_COMMIT=ffa308d5485a2c8222d3e7735b08723c6e93a237
git -C "$OPENPI_ROOT" diff --quiet "$OPENPI_COMMIT" -- packages/openpi-client \
  || { echo "openpi-client source differs from reviewed commit"; exit 1; }
uv build --wheel --out-dir /tmp/openpi-client-wheel "$OPENPI_ROOT/packages/openpi-client"
sha256sum /tmp/openpi-client-wheel/openpi_client-*.whl
```

将该 wheel 按正常的已审计产物传到 scheduler 机器后，在 scheduler 本机执行：

```bash
cd "$RB_REPO"
RB_PY="$RB_PY" bash scripts/deployment/install_openpi_client.sh \
  /path/to/openpi_client-0.1.0-py3-none-any.whl
```

该入口复用 `run_scheduler.sh` 的 `RB_PY`，只从传入 wheel 安装且使用 `--no-deps`；
bridge 已有的 NumPy/PyYAML 即可支撑 `MemoryContext`。它不改 `x1pro.sh` 的
SDK/robot-server 部署，也不安装训练环境。脚本会创建一个本地 `MemoryContext` 做
导入检查，不发 RPC、不连接硬件。

发布前可在构建机运行隔离验证；它在 `/tmp` 新建 venv，安装 robot-bridge 和
openpi-client 的 wheel，实际创建 `MemoryContext`，并确认其中没有 `openpi`、JAX
或 Torch：

```bash
bash scripts/tests/local/test_openpi_client_wheel.sh \
  --openpi-root "$OPENPI_ROOT" --openpi-commit "$OPENPI_COMMIT"
```

## 旧 full checkpoint 的 F0 入口

旧 shared-full 权重没有 `memory_config` 时继续走原有 full-state dense 路径。它的
字段布局、原始输出、one-hot 投影、归一化和词表完全来自旧 checkpoint metadata；
不要为使用 selector 往 checkpoint 塞 `memory_config`，也不要把其编码改成新 schema
的 one-hot。

RMBench 的 `openpi_simulation` 可对这条旧路径显式开启诊断 selector：

```yaml
scheduler: openpi_simulation
params:
  move_steps: 30
  legacy_full_feedback_selector:
    kind: index
    value: 19
```

`move_steps: 30` 保持 F0 的 K30 执行长度。`value` 是 0-based model index，选择同一
条模型输出的所有 legacy memory 字段；它不改变送给 controller 的 30 条 robot
action。H50 的四个 F0 配置如下：

| F0 读取行（1-based） | `legacy_full_feedback_selector` |
|---:|---|
| 1 | `{kind: index, value: 0}` |
| 20 | `{kind: index, value: 19}` |
| 30 | `{kind: index, value: 29}` |
| 50 | `{kind: index, value: 49}` |

在比较 row20 前，先用 `{kind: last_executed}` 跑 row30 基线：实际 `K=30` 时 trace
应显示 `model_index: 29`、`row_number: 30`，随后显式 `{kind: index, value: 29}` 的
输入、输出和反馈才可作为同一基线。row50 是 K30 后尚未执行的模型预测，trace 会将
它标为 `was_executed: false`；它从不读取未来 GT。

该参数只允许 legacy `full_state` checkpoint。Memory v1 checkpoint 的反馈规则由
`memory_config` 持有，serial legacy checkpoint 也不能使用此参数。超出 H 的 index 或
缺少该输出行会在启动/首个 policy response 时明确失败。

## 诊断记录

启用 selector 后 `scheduler.get_status()["memory_diagnostics"]` 与 scheduler 日志保留
最多 64 条 query trace。每条包含 query source/observed logical step、计划 K、实际
advance、selector、选中的 model row、该行是否实际执行、以及每个旧字段的原始块和
可安全识别的 ordinary-one-hot 语义值。非普通 one-hot 块只记录原始值，不推测类别。
episode 在 chunk 内终止时 trace 仍记录实际 K，但标记没有下一 query；不会伪造一次
后续 feedback 消费。
