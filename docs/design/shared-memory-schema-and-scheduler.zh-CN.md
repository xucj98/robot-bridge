# 共享 memory schema 与 scheduler 扩展方案

> 设计提案 · 2026-09-09 · 待审阅；本文描述目标实现。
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
| OpenPI `packages/memory-spec/` | 小型纯 Python 包：加载、校验 schema 与语义值；支持 Python 3.10+；无模型或设备依赖 |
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
LeRobot 增加按字段命名的 `memory.<name>` 与 `memory_valid.<name>`；枚举存 schema 中的索引，连续值保留物理单位。
这些列由同一数据 transform 转成模型输入与监督；full-state 和 serial-soft 使用同一转换结果。
同一转换配置生成的物理 state/action 不随 memory 表示变化；S2M/SM2SM 是独立的数据配置。

训练 transform 按表示配置生成 dense tail 或 token 输入，模型布局由字段集合和编码计算一次。
full-state：拼接物理 state/action 与编码后的 memory，保留现有动作流匹配训练行为。
serial-soft：预测本次 query 对应的 memory，训练 action conditioning 与推理路径保持现有算法约定。
已有配置名映射到明确的表示配置；类别数、初始 ids、field slices 从 schema/表示配置生成，删除手工重复值。
必须修复独立 OpenPI 的 JAX compute_loss：消费 action_loss_mask、key-state CE 和 serial conditioning。
memory 监督缺失不自动取消物理 action 监督；两者有独立 mask，训练日志分别记录有效样本数与 loss。
向量字段的有效性按一个语义字段处理；若源标注仅部分分量可用，converter 显式记录分量覆盖并由表示配置选择使用。

wash-cup 首轮固定要求：
- phase 表示当前子任务，沿用 drawer 的 S2M；训练 full-state 和 serial-soft，优先 full-state。
- 含 label 6 的 episode 整集跳过；其余数据用于训练，不划分验证集；offline 使用其中固定五集。
- 初始值 pick_cup；正常标注区间保持原义。标注空白保留物理动作监督、仅屏蔽 memory 监督，作为待确认的默认数据处理。
- 不按标准 SOP 次序额外删 episode；重叠、未知标签及时间越界形成转换诊断清单，避免静默修补。
- 20k steps、单 GPU、batch 32 为训练目标；正式启动前核对数据报告并批准未决语义。

## 5. Checkpoint 是部署配置来源

checkpoint 保存完整 schema 快照、解析后的表示配置、训练配置、norm stats 和逐步继承的转换 metadata。
推理只给 checkpoint 路径；启动解析 schema 与表示的匹配性、字段覆盖和布局边界。
运行 metadata 暴露 schema 与反馈描述，不依赖训练数据目录。实验 override 与 checkpoint 来源一起记录。
旧 checkpoint 的 run 级 metadata 一次性复制入 checkpoint，按原配置生成同义的新描述；原值及来源保留。
旧 checkpoint 不要求重训；旧解释在模型库的加载适配处集中处理，scheduler/controller 不按目录名猜模型格式。
新训练统一写入新格式，加载适配范围仅覆盖已有公开模型与本次要复现的历史 checkpoint。

## 6. 推理中的语义值与模型上下文

scheduler 持有每轮上下文；模型调用本身不持有 Pi0.5 跨轮 memory。
模型库提供 memory adapter，输入是物理 observation 加 memory context，输出是物理 action 和 memory prediction。
实际机器人 action 只包含物理控制量，例如 S2M 的 14 维；dense tail 在 policy 侧拆出。

```text
infer 请求.memory = {context: <上一轮原始反馈或 null>, overrides: {字段名: 语义值}}
infer 响应.memory = {
  contexts: <逐步或逐query的原始反馈>,
  values: <对应的语义字段值，供记录与UI>,
  cadence: action_step | query
}
```

context 是表示专属数据，field/shape/dtype 来自 checkpoint 表示配置；scheduler 只保存、选择和转交。
`context=null` 时 adapter 按 schema.initial 初始化；overrides 仅覆盖指定字段的编码，不重编码其余字段。
full-state 的原始连续预测原样反馈，UI 分类显示与实际反馈分离；不能把整条 dense 反馈 argmax 后回灌。
serial-soft 使用原有离散 memory ids 反馈；连续 serial 表示只有模型实际提供对应 head 后才能启用。
训练/推理共用同一 adapter 的字段顺序和编解码函数；schema 不承担调度频率。

反馈描述写入表示配置，明确监督取值时点、query 输入 history lag、输出索引和 commit 条件。
迁移逐项复刻各历史模型的行为：full-state/serial、真实异步/仿真/replay 的取样位置均以现有回归样例固定。
默认新同步流程：逐步 memory 在收到执行完成观测后，选最后已执行动作索引；query memory 在该 query 的动作片段被接受后提交。
异步真机沿用已验证队列进度与延迟补偿，按 policy 步索引映射已执行位置；不能把 execute 应答视为整段执行完成。
同一 schema 的值在日志中携带样本帧/query及对应执行位置，便于解释时间差异。

## 7. Scheduler 的扩展方式

保留 SchedulerBase 的 get_obs(wait_condition) → infer → execute → 下一次 get_obs 循环与既有通信机制。
实验扩展首版使用显式组合：构造 scheduler 时注入可选 MemoryContext 组件，已有 scheduler 方法调用它。
MemoryContext 只提供四个操作：`reset()`、`prepare()`、`stage(prediction, selection)`、`commit(execution)`。
prepare 提供当前 context 与 overrides；stage 保存尚未确认的反馈；commit 根据反馈描述与执行事实更新状态。
没有 memory 的模型使用现有路径；history 输入继续由 policy-family scheduler 准备。
预测/oracle、冻结 memory、人工覆盖等实验以组件参数与明确函数实现；增加第二种组合需求时再抽共同接口。
此阶段不引入插件发现、跨 server 注册表或通用事件总线；UI 通过 scheduler 既有控制接口访问该组件。

生命周期必须满足：
- 初始启动/episode reset/homing：清空 pending，按 schema 初始值初始化，调用 backend.reset。
- 人工覆盖：更新对应字段、增加已有 context_epoch，丢弃旧 epoch 的未执行推理结果；锁定只影响所选字段。
- takeover：沿用接管状态机和动作清队列机制；接管期间冻结模型反馈，恢复时保留人工修改后的 context，并重新 query。
- 执行失败/动作未接受：不提交 pending；部分执行以 controller 已报告的执行位置为准。
- policy 后端的既有 cache 按 reset 接口清理；一个 scheduler 对应一个 robot 和一个 policy，不增加 session 概念。

## 8. Offline test 与 UI

Replay 优先读取同一转换结果，避免再次在 controller 内解析 drawer 原始标注。
X1Pro replay 维持现有 wait_condition、队列、S2M 主从臂语义及时间映射；reader 适配现有图像/物理 state/action。
语义真值与有效性由 evaluator 使用；正常推理 observation 不携带真值，oracle 实验才由 scheduler 显式注入。
评估 action 误差、分类字段逐字段准确率、连续字段物理单位误差；只在有效标注与正确时刻比较。
五集回放属于训练数据上的离线诊断，不解释成泛化指标；full/serial 固定同一五集及源帧映射。
历史 drawer replay 保留原始读入适配作为验收入口，新任务统一使用转换结果。

UI 根据 schema.fields 渲染多字段：枚举选择器、标量输入、带分量名的向量输入；未知值明确显示。
显示预测值、当前有效值及是否锁定；物理 action 与 memory 分区展示，避免把 tail 当机器人 DoF。
人工操作调用统一 `set_memory({field: value})` / `lock_memory(field, enabled)`，键盘和 UI 复用 control_actions。
校验由 scheduler 使用 memory-spec 完成，模型编码由 adapter 完成；UI 不保存第二份枚举或初始值。
UI 展示依据 checkpoint schema；控制操作及实际生效的执行位置进入实验记录。

## 9. 新特性需要修改的范围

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
- full dense 反馈无量化漂移；短 chunk、延迟执行、失败、部分执行、reset 和 takeover 不提交错误时刻的 memory。
- UI 同时修改 drawer 两字段，并显示连续向量；不出现任务名分支；不影响普通无 memory policy。
- drawer 两模型对固定五集回放；RMBench Pi0.5 full/serial 各 100 rollout；DM05 两配置与 Mem-0 m1mix 五任务作共享运行时回归。
- 每个仿真 run 在一张 GPU 串行完成；先一个含两次 rollout 的 smoke（一次有视频、一次无视频），核对产物后提交并正式运行。
- 第 50 rollout 对比历史成功率，差异超过 10 个百分点时排查；完成 100 次后记录实际差异，不以中途筛选替代完整结果。
- 仿真产物由 RMBench 记录到 `eval_result/<exp-group>/<run>`，说明到 `experiments/<exp-group>`；保存 command、commit、config 和各前序 metadata。

实施拆分为 schema/converter、模型训练推理、scheduler/replay/UI 三个提交组；各组先通过自身语义验收再联调。
预计主要重构既有路径；memory-spec 只含数据契约，不发展成通用插件框架。每组排期前提交具体净增/删除行数预算。

## 11. 需用户确认的数据语义

wash-cup 标注空白是否采用“保留 action 监督、屏蔽 memory 监督”；非标准步骤顺序按原标注保留。
其他工程选择按本文实施。若样本报告发现重叠标注，先给出受影响 episode 和区间，再决定纠正方式。
