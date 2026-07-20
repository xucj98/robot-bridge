# 设计原则与开发规范

> 与代码同步维护；最后核对：2026-07-19。
> 这些原则多数是踩过坑之后定下的，改动它们之前先理解坑是什么。

## 1. 参数配置：四层与放置规则

一个参数的取值来源，优先级从低到高。理解这个次序的钥匙是
**进不进 git、谁持有、变化频率**——优先级越高的层，越接近"现场"：

| 层（优先级递增） | 进 git | 谁持有 | 变化频率 | 含义 |
|----------------|--------|--------|---------|------|
| 代码默认值 | ✓ | 仓库 | 最低 | 所有人共享的兜底事实 |
| config yaml | ✓ | 仓库 | 低（随任务/算法演进） | 共享约定，改它 = 改约定，要过 review |
| 环境变量 `RB_*`（含 env_map 注入） | ✗ | 每台机器 / 每个人 | 中（换部署机器、因人而异） | 现场状态：同一份代码在不同机器/不同人手里的差异都吸收在这一层 |
| CLI 参数 / `--overrides` | ✗ | 单次命令 | 最高 | 一次性实验。**日常操作不应需要手输 CLI**——脚本封装 + 环境变量就该够用 |

**什么参数放哪一层**，按参数的性质决定：

| 参数性质 | 放哪 | 例子 | 理由 |
|---------|------|------|------|
| 机器拓扑：端口、URL、ssh target、解释器路径 | `RB_*` 环境变量（CLI 可覆盖），**永不进 yaml** | `RB_ROBOT_PORT`、`RB_PY` | 同一份 config 要在不同拓扑下复用；机器相关的值属于机器（`~/.robot_bridge_env.sh`），不属于仓库 |
| 任务/算法参数 | scheduler yaml | `latency_step`、`move_steps`、`gripper_scale` | 跟任务走，跟机器无关；可被 `--overrides` 临时覆盖 |
| 模型结构参数 | checkpoint `metadata/`，yaml 只用于 override | `state_history_size`、`policy_hz`、`image_resolutions`、`prompts` | 训练侧是唯一事实源；config 与 metadata 冲突时 **warning + metadata 优先** |
| 设备接入 | controller yaml + env_map | `sdk_url` ← `RB_X1PRO_SDK_URL` | 结构在 yaml，机器差异经 env 注入 |
| 默认关闭的功能 | 只有显式 CLI 一种开启方式，**不给环境变量兜底** | `--control-port`（0=关闭） | 环境变量一设置，"默认关闭"就名存实亡 |

**没有必要不加参数。** 每个新参数（不论哪一层）都是使用者的认知负担和一处
将来会配错的地方。加之前先问：能不能用现有参数表达？能不能定死成固定行为？
（判例：start_paused 曾想做成参数，最终定死为固定行为；RB_MASTER_PORT、
RB_SCHEDULER_PY 曾存在，后被并入每机一份的通用变量。）

**环境变量按机器不按角色**：每台机器一份 `RB_ROBOT_PORT`（master 也是 robot，
将来 VR 设备同理）、一份 `RB_PY`。不发明 `RB_MASTER_PORT`、`RB_SCHEDULER_PY`
这类角色变量——角色变量的数量随部署组合爆炸，而且换机器部署时总会忘设某一个
（RB_SCHEDULER_PY 忘设、master 机被 x1pro.sh 写错端口，都是真实事故）。

## 2. 职责划分

```
policy/robot server：薄，无业务逻辑     controller：设备抽象      scheduler：任务语义
```

- **server 只做分发，`handle_` 前缀就是全部的远程命令面**。命令 `xxx` 由
  controller 的 `handle_xxx(request)` 服务；没有前缀的方法是进程内 API，永远
  不可远程调用（判例：曾经的"同名方法直调" fallback 让 `{"cmd": "shutdown"}`
  能远程拆掉真机控制器，已删）。marshalling（ndarray 转换、响应包装）在基类
  的 `handle_` 包装里，不在 server——新增设备命令不改 server，命令面
  `grep 'def handle_'` 一眼可数。server 不解释任何业务字段。
- **controller 拥有硬件细节**：SDK 封装、流采集、时间戳缓冲、执行队列、
  录制。它对外输出统一格式（14 维 `[pose_l, gripper_l, pose_r, gripper_r]`），
  硬件细节不外泄；但**不做任务级换算**。
- **scheduler 拥有任务语义**：phase/prompt、接管状态机、以及一切"和这个任务
  有关"的参数。判例：gripper 映射 `slave = a×master + b`——曾考虑放 master
  controller（"标定"），最终放 scheduler，因为"这个任务不需要张那么大"是任务
  语义；master 只上报原始 0-1 行程。**分不清标定还是任务参数时，问：换一个
  任务这个值会变吗？会变 → scheduler。**
- **操作入口走同一代码路径**：键盘快捷键和控制 UI 调 `control_actions()` 里
  同一组方法，永不实现两份。

## 3. Transport：按通信模式组织

- 三种模式各自成对：request-response（`websocket.py`，同步 `call`）、
  fire-and-forget 推送（`udp.py`）、将来的媒体流（WebRTC，自成一类）。
  共享的只有 `codec.py` 的消息契约（str-key dict + msgpack）。
- **当前不设抽象基类**——这是 §6 抽象时机的应用，不是禁令：websocket 和
  udp 是两种模式，本就不该共享接口；每种模式内部只有一个实现，没有东西
  可约束。曾有 `TransportServer/Client` 基类，各只有一个实现、类型标注还在
  撒谎，已删。等某模式出现第二个实现（如 MQTT 推送）再立接口。
- 换实现靠**鸭子类型**（"走起来像鸭子就是鸭子"——Python 的多态不需要共同
  基类，调用方只用 `call`/`close`，任何带这两个方法的对象都能换进去）。
- 编解码只在 transport 层发生，业务代码只见 dict——msgpack 出现在
  controller/scheduler 里就是分层泄漏。
- UDP 包长两档保护：>65507 抛错（装不下），>1472 warning 一次（IP 分片放大丢包）。
  UDP 监听**不设 SO_REUSEADDR**——端口冲突必须大声失败，静默吞包比报错难查得多。

## 4. 端口与网络

- 每个 server 拥有 TCP 端口 P 和 UDP 端口 P+1（`run_robot_server.py` 自动推导）。
  UDP 监听只在 controller 真正覆写 `on_udp` 时才绑定。
- **进程自己的监听端口自己挑，绝不从别人的端口空间推导**。scheduler 收 master
  推流用临时端口（bind 0），经 `start_state_push` 告知对方。判例：曾把该端口
  推导为 master TCP+1，与同机 master server 冲突且静默吞包。
- teleop 状态流走 UDP（可容丢包、低延迟），RPC 一律 WebSocket。
- **代码默认端口不承诺互通**：server 侧默认（policy 8000 / robot 9000）与
  scheduler 侧默认 URL（8946/9946/9948）各自独立，裸默认值连不上是预期的。
  实际部署一律经 `RB_*` 环境变量注入端口（§1 的环境变量层）。

## 5. 命名

- **对端资源和连向对端的 client 冠对端名**（`_master_client`、`_slave_udp_client`、
  `_slave_udp_port`——那真是 slave server 的端口）；
- **自己进程拥有的资源按职能命名，绝不冠对端名**（`_master_state_listener`，
  不是 `_master_udp_server`）。判例：`_master_udp_port` 这个名字让"从 master URL
  推导自己的监听端口"显得天经地义，是第 4 条事故的语言学根源。

## 6. 抽象时机

**等第二个实现出现再抽接口。** 从一个实现里抽出来的抽象，大概率把该实现的
偶然细节（如 host:port 寻址）烧进签名；错误抽象比重复代码贵。MQTT 到来时再从
UDP + MQTT 一起提炼推送接口；WebRTC 到来时再定义流接口。同理，功能默认值、
配置项也不为想象中的需求预留。

已知的待抽 seam：**master 本质是输入设备而非执行器**（`x1pro_master` 的
`get_obs` 只服务 `master_state_ts`，对其余观测字段直接报错），但"输入设备"
目前只有它一个实例——等 VR master 落地再决定是否从 `RobotControllerBase`
里拆出输入设备接口，现在按它的形状抽大概率抽错。

## 7. 测试与启动脚本的边界

- **`tests/`（pytest）**：能自动断言的逻辑都写在这里——进程内或 localhost 起
  mock/offline 服务，不碰真机和 GPU，跑完自己判对错。合入前必须全绿。
- **`scripts/tests/`**：需要真实环境或人眼判断（日志、UI、评测产物、机械臂
  行为）的验证脚本。
- **`scripts/launch/`**：日常启动整套系统的入口，**不是测试**——没有预期结果、
  没有断言的"e2e 测试脚本"实际上是启动器，按职能归位（判例：
  `test_pi0_x1pro_takeover_e2e.sh` 曾放在 tests 下，实为每天开工的入口）。

## 8. 文档

分类（tutorials/reference/design/bench）、as-built 与历史提案的维护约定、
溯源戳规则见 [../README.md](../README.md)。核心一条：**说不清测于哪个代码
状态的数字，不如没有**——bench 报告必须带日期，设计文档必须区分提案与现状。
