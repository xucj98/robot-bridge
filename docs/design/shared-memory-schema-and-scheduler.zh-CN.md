# 共享 memory schema 与 scheduler 扩展方案

> 设计提案 · 2026-09-09 · 本文描述目标实现，尚未实施；标注空白处理见第11节。
> 核对基线：OpenPI `71c80db`、robot-bridge `0095a3f`；历史模型和实验记录作为迁移验收依据。

## 1. 目标与边界

同一任务只定义一次 memory 的含义，转换、训练、checkpoint、推理、offline test 与 scheduler/UI 消费同一份定义。
wash-cup 使用一个 phase；drawer 使用 completed_layers、drawer_target；RMBench 各任务有自己的字段集合。
字段可为离散类别、标量或向量，例如物体位置和旋转。模型表示与字段语义独立选择。
首批训练实现为 Pi0.5 full-state 与 serial-soft；连续字段先走 full-state，serial 连续预测属于后续模型实验。
本轮交付设计；实施按第 10 节推进。低维 memory 的收益由实验验证。

## 2. 三份配置，各描述一件事

| 配置 | 内容 | 唯一维护位置 |
|---|---|---|
| memory schema | 字段名称、含义、取值、单位/坐标约定、初始值 | OpenPI `configs/memory/<task>.yaml` |
| converter config | 原始数据路径、标注映射、时间边界、采样与数据选择 | OpenPI `configs/converters/` |
| model representation | 编码、输入输出布局、loss、归一化、监督与反馈时点 | OpenPI 训练配置引用的表示配置 |

schema 是数据契约：字段顺序固定，名称在一个 schema 内唯一，枚举使用稳定字符串作为语义值。
编码序号、one-hot 宽度、token id、dense slice、padding 与模型 action_dim 均由表示配置生成。
依赖方向固定为 schema → converter/representation → dataset 快照 → checkpoint；产物快照不作为另一份手工配置。
转换保存规范化 schema 的 sha256；训练校验 dataset 快照与表示配置引用的 schema 内容/hash 一致，禁止按字段名称拼接不同来源。
标注缺失是样本覆盖情况；监督 mask 在转换结果中记录，属于数据质量信息。
允许的物理状态与实验性的预测转移限制分开：首版转移约束放在表示/实验配置，不由 schema 强制启用。

```yaml
version: 1
name: wash_cup
fields:
  - name: phase
    description: 当前正在进行的子任务
    type: categorical
    values: [pick_cup, pick_brush, insert_brush, rotate_brush, put_away]
    initial: pick_cup
```

连续字段示例：
```yaml
- name: object_position
  description: 目标物体中心在桌面坐标系中的位置
  type: vector
  components: [x, y, z]
  unit: m
  frame: table
  initial: null
```

`components` 表示物理量的组成，不是编码后的张量 shape。
旋转字段必须声明表示物理量的约定，例如 quaternion_xyzw、参考坐标系和单位范数；训练编码可再变换。
`null` 表示语义上的未知；表示配置必须声明如何编码未知，缺少支持时在启动前报错，不能默认为物理零点。
UI 的显示标签可使用 description；字段值保持稳定，不把界面文字作为训练类别 id。

## 3. 代码归属与依赖

| 位置 | 职责与主要改动 |
|---|---|
| OpenPI `packages/memory-spec/` | 小型纯 Python 数据契约包：加载、校验、规范化及 hash；无模型、传输或设备依赖 |
| OpenPI converter | 读取各来源原始数据、生成 LeRobot 与 schema 快照；迁入现有 RMBench/drawer converter |
| OpenPI 模型与 inference adapter | 表示编解码、loss、归一化、模型输入打包、输出拆分与语义显示值解码 |
| robot-bridge policy backend | 调用模型库 adapter，转发 metadata/infer/reset；保持服务分发层薄 |
| robot-bridge scheduler | 持有上下文，控制 memory 何时反馈、人工覆盖和 reset；组合实验组件 |
| robot-bridge replay reader / evaluator | 回放转换后的 LeRobot，输出物理观测，按 schema 比较预测和真值 |
| RMBench | 提供原始轨迹/标注、统一仿真接口、任务真值提取与结果记录 |

memory-spec 由 OpenPI 仓库发布并安装到转换与 bridge 环境；bridge 使用它不加载 JAX/模型依赖。
其他 policy 按需要使用该数据契约；DM05/Mem-0 的 history 和内部 cache 保留现有算法行为。
新增仿真器实现相同 controller 接口；policy 差异由模型 backend 和 scheduler 适配处理。
所有相对文件路径从执行命令的仓库根目录解析；checkpoint 内部资源引用以 checkpoint 根为基准。

## 4. 转换与训练

原始仿真、真机标注格式由提供方决定，converter 将其映射为规范的逐帧语义值。
每个转换结果保存 `memory_schema.yaml`、converter config、源 episode/帧映射及前序 command/config/metadata。
LeRobot 按字段保存 `memory.<name>`、`memory_valid.<name>`；枚举用 schema 索引，连续值用物理单位。
允许未知的字段另存 `memory_known.<name>`：valid 表示标注覆盖，known 表示该时刻的语义值是否已知；未知使用数值占位与 known=false，避免把占位当真值。
这些列由同一数据 transform 转成模型输入与监督；full-state 和 serial-soft 使用同一转换结果。
同一转换配置生成的物理 state/action 不随 memory 表示变化；S2M/SM2SM 是独立的数据配置。

训练 transform 按表示配置生成 dense tail 或 token 输入，模型布局由字段集合和编码计算一次。
编译布局校验物理列、memory 列、现有可用性标记和 padding 不重叠；宽度超过模型 action_dim 时在训练前报错，由训练配置显式调整模型维度。
full-state：拼接物理 state/action 与编码后的 memory，保留现有动作流匹配训练行为。
serial-soft：预测本次 query 对应的 memory，训练 action conditioning 与推理路径保持现有算法约定。
已有配置名映射到明确的表示配置；类别数、初始 ids、field slices 从 schema/表示配置生成，删除手工重复值。
必须修复独立 OpenPI 的 JAX compute_loss：消费 action_loss_mask、key-state CE 和 serial conditioning。
memory 监督缺失不自动取消物理 action 监督；移除 ArxSm2smInputs 从 memory_valid 无条件推导 robot action mask 的耦合；历史 drawer 的强制执行边界屏蔽作为该数据配置的显式 action mask 保留，不能扩展为所有缺标注场景的规则。两者有独立 mask，训练日志分别记录有效样本数与 loss。
各 loss 按自身有效元素归一化，分母为零时该项返回有限零且无梯度；已有完整标注配置的权重/缩放保持不变，并用固定样本核对。
向量字段首版整体监督：分量不全时该字段 valid=false；保留原始标注供后续实验，首版不引入分量级 mask。
旋转表示明确训练 target 的单位化与 q/-q 等价处理，评价使用旋转角误差；仅显示/评价时投影，不能因此改写已有 raw 反馈。
full-state 对可未知连续字段使用数值编码加 known 通道，数值 loss 仅在 valid 且 known 时计算，known 通道仅在 valid 时监督；统计量也只采已知有效值。

wash-cup 首轮固定要求：
- phase 表示当前子任务，沿用 drawer 的 S2M；训练 full-state 和 serial-soft，优先 full-state。
- 首轮沿用 30→15Hz、horizon=30、query_stride=15；训练 memory 输入取15个 policy 帧前的因果值，full target 逐帧、serial target 为 query 当前值。反馈按第6节时间公式，字段数量不改变该规则。
- 仅保留存在 subtasks.json、无 label 6、标签 1–5 各有恰好一个完整区间的 episode；缺失、重复、空区间或不完整端点均整集过滤。顺序不限，所有保留数据用于训练，不划分验证集。
- 默认初始值 pick_cup（表示首次观测前的先验，不借用首段真值）；标注空白保留物理动作监督、屏蔽 memory 监督。输入/serial conditioning 取截至该帧最近的已标注 phase，之前用 initial；不从未来标注补值。此处理需用户确认。
- 按上述规则只读扫描 244 个目录：16 个无文件、28 个含 label 6、23 个标签集合/次数不符、5 个有空区间或缺端点，候选 172 集（120 集顺序 1,2,3,4,5；52 集顺序 2,1,3,4,5）。转换仍须核验帧数、区间边界和原始数据完整性。
- 不按标准 SOP 次序额外删 episode；重叠、未知标签及时间越界形成转换诊断清单，避免静默修补。
- offline 五集在训练前固定：按 episode id 排序取前五个具有全部五类有效标注的保留 episode，允许不同步骤顺序；具体 id/源帧映射进入 manifest。
- 20k steps、单 GPU、batch 32 为训练目标；正式启动前核对数据报告并批准未决语义。

## 5. Checkpoint 是部署配置来源

checkpoint 保存完整 schema 快照、训练配置、norm stats 和逐步继承的转换 metadata。
新增 `metadata/inference_config.yaml` 作为 OpenPI loader 的直接输入：模型构造参数、物理输入输出 transform 参数、已解析表示/layout/反馈描述，以及 checkpoint 内 schema/norm stats 的相对引用和 schema hash。
它由训练配置导出，不另行手写；不复制 CLI/runtime 记录，也不依赖当前代码中的训练配置注册名或数据集路径。权重格式与加载器随模型代码维护。
推理只给 checkpoint 路径；启动解析 schema 与表示的匹配性、字段覆盖和布局边界。
运行 metadata 暴露 schema 与反馈描述，不依赖训练数据目录。实验 override 与 checkpoint 来源一起记录。
旧 checkpoint 的 run 级 metadata 一次性复制入 checkpoint；OpenPI 迁移入口使用已有 train config/snapshot 生成同义的 inference_config，保留原值及来源。缺少构造信息时明确报错，不猜测默认配置。
旧 checkpoint 不要求重训；旧解释在模型库的加载适配处集中处理，scheduler/controller 不按目录名猜模型格式。
新训练统一写入新格式，加载适配范围仅覆盖已有公开模型与本次要复现的历史 checkpoint。

## 6. 推理中的语义值与模型上下文

scheduler 持有每轮上下文；模型调用本身不持有 Pi0.5 跨轮 memory。
模型库提供 memory adapter，输入是物理 observation 加 memory context，输出是物理 action 和 memory prediction。
实际机器人 action 只包含物理控制量，例如 S2M 的 14 维；dense tail 在 policy 侧拆出。

```text
infer 请求.memory = {context: <上一轮原始反馈或 null>, overrides: {字段名: 语义值}, locked_fields: [字段名]}
infer 响应.memory = {
  contexts: <逐步或逐query的原始反馈>,
  values: <与 contexts 一一对应的语义字段值，供记录与UI>
}
```

context 是表示专属数据，field/shape/dtype 与 cadence 来自 checkpoint 表示配置；scheduler 只保存、选择和转交。
逐步输出的 contexts/values 与未裁剪的 action chunk 同长；逐 query 输出长度为 1。裁剪/跳过动作时保留原始 policy 索引，插值步不能直接索引模型输出。
`context=null` 时 adapter 按 schema.initial 初始化；overrides 仅覆盖指定字段的输入编码，不重编码其余字段。
locked_fields 必须是 overrides 的子集；adapter 对每个返回 context 只覆写锁定字段的编码，再由该 context 解码 values。一次性 override 只改输入，允许本次预测推进状态。
scheduler 保留尚待生效的语义覆盖供 UI 展示；新旧 epoch 隔离，锁定和解锁都使旧推理失效，因此无需额外 RPC 做 raw patch。
full-state 的原始连续预测原样反馈，UI 分类显示与实际反馈分离；不能把整条 dense 反馈 argmax 后回灌。
serial-soft 使用原有离散 memory ids 反馈；连续 serial 表示只有模型实际提供对应 head 后才能启用。
训练/推理共用同一 adapter 的字段顺序和编解码函数；schema 不承担调度频率。

反馈配置拆成模型事实与运行选择：表示配置记录监督时点、history lag、cadence；scheduler 配置记录反馈取样/提交策略，并进入 run config。
反馈必须对齐训练输入的时间含义，不能仅由 full/serial 或真机/仿真名称决定。
表示记录 `target_offset`（第一个输出相对 query 帧的偏移）、`input_lag`（输入 memory 落后 query 的帧数）和 per-frame/per-query 输出。
逐帧预测来自 query t，下一 query 为 t′ 时，需要的输出索引是 i=t′−input_lag−t−target_offset；均使用重采样后的 policy 帧坐标。索引越界说明当前 query 节奏不能复用该预测，暂停自动推理并明确报错，不能静默 clamp 或用相同缺失 context 反复 query。t′ 取真实观测映射坐标，不把计划的15步当实际已经推进15步。

| 已核对路径 | 训练时间关系 | 对反馈的约束 |
|---|---|---|
| drawer full-state | 通常输入 m[t−15]，action tail 逐帧监督 m[t+i]；部分 execution 区间强制覆盖输入 | query 恰推进15帧时 i=0 对齐；其他间隔或特殊覆盖区间不能据此保证一致 |
| RMBench full-state | 输入 m[t]，action tail 对应 m[t+i+1] | 执行 k 步后取 i=k−1；不能直接套用 drawer 的 first 策略 |
| serial-soft | 每 query 一组类别，输入 lag/target offset 来自该模型配置 | 与训练的 query 间隔对齐后反馈；动作接受与物理执行完成分开记录 |

chunk-level 若只监督 query 时刻同一个值，取第一个可作为约定，但多行数值不保证完全相同；必须明确它代表 query 当前状态还是 chunk 结束状态。
首批迁移固定上述时间关系并对照 checkpoint 元数据与原始训练样例；历史 accepted-first 仅在常规时间关系成立时采用，旧指标另存作对照。
drawer execution 区间的输入强制赋真值是已有 teacher-forcing 差异，普通推理无法从标注获知该覆盖；不增加 effective-lag 真值通道。部署仍使用预测 context，evaluator 分区记录差异，不声称这些区间与训练输入完全对齐。
MemoryContext pending 记录 query id、epoch、原始 policy index 到执行位置的映射；这些是 scheduler 运行状态，不写进 checkpoint。
仿真复用现有 logical_step；真机通过已有观测时间/队列映射校验 query 节奏，保留 get_obs(wait_condition) 与延迟补偿；本次不增加进度 RPC。
逐步反馈策略要求 controller 能提供执行证据，缺少能力时启动报错；不能静默退到 accepted 策略。
新 replay 复用已有 wait_condition/时间映射，按训练 lag 选反馈；drawer 验收包括 query_stride=15 与变化间隔的对齐检查。
记录 query/epoch、取样索引和可获得的执行位置；accepted 仅表示动作被接受，不标成执行完成。

## 7. Scheduler 的扩展方式

保留 SchedulerBase 的 get_obs(wait_condition) → infer → execute → 下一次 get_obs 循环与既有通信机制。
实验扩展首版使用显式组合：OpenPI scheduler 家族复用具体 MemoryContext 状态对象，已有 scheduler 方法调用它。
MemoryContext 的调度生命周期提供四个操作：`reset()`、`prepare()`、`stage(prediction, selection)`、`commit(execution)`。
prepare 提供当前 context 与 overrides；stage 保存尚未确认的反馈；commit 根据 scheduler 策略与执行事实更新状态。
组件另提供状态读取与字段 set/lock，供现有 control_actions 调用。锁定时保存当前有效语义值，每轮 prepare 重建锁字段的 overrides；只有非锁定的一次性覆盖在同 epoch 首次反馈后消费，解锁才移除持久锁值。
没有 memory 的模型使用现有路径；history 输入继续由 policy-family scheduler 准备。
预测/oracle、冻结 memory、人工覆盖等实验以组件参数与明确函数实现；增加第二种组合需求时再抽共同接口。
此阶段不引入插件发现、跨 server 注册表或通用事件总线；UI 通过 scheduler 既有控制接口访问该组件。

生命周期必须满足：
- 初始启动/episode reset/homing：清空 pending，按 schema 初始值初始化，调用 backend.reset。
- 人工覆盖：更新对应字段、增加已有 context_epoch，丢弃旧 epoch 的未执行推理结果；锁定只影响所选字段。
- takeover：沿用接管状态机和动作清队列机制；接管期间冻结模型反馈，恢复时保留人工修改后的 context，并重新 query。
- 执行失败/动作未接受：不提交 pending。部分执行只改变真实 query 坐标，取样仍按第6节的 lag/offset 公式；不统一改成最后执行索引。
- takeover/reset 后开启新 epoch，丢弃旧 pending，并以保留的人工 context 或初值启动新反馈链；无需旧 chunk 补齐帧数。
- policy 后端的既有 cache 按 reset 接口清理；一个 scheduler 对应一个 robot 和一个 policy，不增加 session 概念。

## 8. Offline test 与 UI

Replay 优先读取同一转换结果，避免再次在 controller 内解析 drawer 原始标注。
X1Pro replay 维持现有 wait_condition、队列、S2M 主从臂语义及时间映射；reader 适配现有图像/物理 state/action。
语义真值与有效性由 evaluator 使用；普通 replay 默认 model context，禁止沿用 legacy phase_source=dataset 默认值。S2M 物理输入仍按模型定义取从臂状态。
正常推理 observation 不携带 memory 真值；oracle 才由 scheduler 显式注入，并在请求、UI 和结果中标记 oracle=true，单独汇总。
评估 action 误差、分类字段逐字段准确率、连续字段物理单位误差；只在有效标注与正确时刻比较。未知真值单独评价 known，数值误差仅统计已知目标。
隔离测试：替换 evaluator 的真值，固定模型随机种子时普通 infer 请求及预测不变；oracle 输入和记录则明确变化。
五集回放属于训练数据上的离线诊断，不解释成泛化指标；full/serial 固定同一五集及源帧映射。
历史 drawer replay 保留原始读入适配作为验收入口，新任务统一使用转换结果。

UI 根据 schema.fields 渲染多字段：枚举选择器、标量输入、带分量名的向量输入；未知值明确显示。
显示预测值、当前有效值及是否锁定；物理 action 与 memory 分区展示，避免把 tail 当机器人 DoF。
人工操作调用统一 `set_memory({field: value})` / `lock_memory(field, enabled)`，键盘和 UI 复用 control_actions。
校验由 scheduler 使用 memory-spec 完成，模型编码由 adapter 完成；UI 不保存第二份枚举或初始值。
UI 展示依据 checkpoint schema；控制操作及实际生效的执行位置进入实验记录。

## 9. 迁移范围与后续扩展

先迁入 RMBench 的 drawer/RMBench converter，去掉固定两字段和固定编码输出；删除 OpenPI training config 中重复的字段维度/初始 ids。
OpenPI adapter 接管 bridge backend 的 schema 合并与 dense slicing；通用 replay 替换 controller 内按 drawer 字段名解析标注的路径。
下表描述迁移完成后的扩展；已有表示支持范围内新增字段只改配置，新增编码/head 才需要模型代码。

| 变化 | 必须修改 |
|---|---|
| wash-cup 一字段换 drawer 两字段 | schema、原始标注映射和任务数据配置；模型/UI/调度循环不按字段名改代码 |
| 新增 RMBench 任务 | 环境侧数据/真值提取、schema 与 converter 映射；复用统一仿真接口 |
| 同字段换 one-hot/数字/token | 模型表示配置及对应 adapter/head；转换出的语义数据与 UI 不变 |
| 加连续位置字段 | schema 物理约定、数据提取与表示支持；复用连续 UI 和误差计算 |
| oracle/冻结/人工纠正消融 | scheduler 组件配置、必要的实验函数及记录；两个 server 分发层不改 |

## 10. 实施顺序与验收

1. 固定历史输入输出样例：drawer 两模型、RMBench full/serial；记录 context、动作切片、执行位置和人工覆盖行为。
2. 建立 memory-spec、任务 schema 与数据映射；迁入 converter，验证旧数据物理轨迹和标注语义一致。
3. 统一模型表示与训练损失，生成 checkpoint 完整描述；先 CPU 小样本/必要的模型 smoke，再做训练前验证。
4. 接通模型 memory adapter、scheduler 组件、通用 replay evaluator 与多字段 UI；保留原调度时序。
5. 复现历史模型并验收，再启动 wash-cup 两种训练及相同五集 offline test；每一步继承前序 metadata。

关键验收：
- 同一语义样本经过 full/serial 编码再解码字段含义一致；验证未知值、初始值、连续量与字段顺序。
- 单步训练确认 memory head 获得梯度；memory 无效/action 有效、反向组合及全无效样本的 loss 行为正确。
- full dense 反馈无量化漂移；逐帧滞后输入、逐帧当前输入、逐 query 输出分别固定样例，覆盖短 chunk、插值、失败、部分执行、reset 和 takeover；只提交策略允许的 context。
- UI 同时修改 drawer 两字段，并显示连续向量；不出现任务名分支；不影响普通无 memory policy。
- drawer 两模型对固定五集回放；RMBench Pi0.5 full/serial 各 100 rollout。若改动共享调度/仿真接口，受影响的 DM05 两配置及 Mem-0 m1mix 五任务各 100 rollout；只改 Pi0.5 分支时复用既有结果并做接口 smoke。
- 每个仿真 run 在一张 GPU 串行完成；先一个含两次 rollout 的 smoke（一次有视频、一次无视频），核对产物后提交并正式运行。
- 第 50 rollout 对比历史成功率，差异超过 10 个百分点时排查；完成 100 次后记录实际差异，不以中途筛选替代完整结果。
- 仿真产物由 RMBench 记录到 `eval_result/<exp-group>/<run>`，说明到 `experiments/<exp-group>`；保存 command、commit、config 和各前序 metadata。

实施拆分为 schema/converter、模型训练推理、scheduler/replay/UI 三个提交组；各组先通过自身语义验收再联调。
预计主要重构既有路径；memory-spec 只含数据契约，不发展成通用插件框架。每组排期前提交具体净增/删除行数预算。

## 11. 需用户确认的数据语义

wash-cup 标注空白是否采用“保留 action 监督、屏蔽 memory 监督”；标签 1–5 各一次且顺序不限已确认。
其他工程选择按本文实施。若样本报告发现重叠标注，先给出受影响 episode 和区间，再决定纠正方式。
