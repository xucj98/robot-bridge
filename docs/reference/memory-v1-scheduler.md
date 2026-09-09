# Memory v1 scheduler 与旧 full 诊断

> 与代码同步维护的 as-built 文档；最后核对：2026-09-10。

带 `metadata.memory_config` 的 checkpoint 由 `openpi_client.memory_config` 解析。
真机、offline 和 RMBench simulation scheduler 都复用同一个 `MemoryContext`：它按
metadata 的字段顺序写入 dense/token 输入，调用轻量包的解码器，并在 controller
确认实际执行后才提交 completion 反馈。scheduler 不解析训练配置，也不复制编码或
decoder。

`execution.rows` 是 Memory v1 checkpoint 的固定执行长度；控制面不会提供
`adjust_move_steps`。action-row 反馈的 index 是 0-based model index，必须小于 H；
diagnostics 同时记录人读的 1-based row number。`last_executed` 只在真实执行进度
确认后选择对应行。监督标签相同不表示模型的不同输出行相同，因此不会自动把
`first`、`last_executed` 或 `index` 互相替换。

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
