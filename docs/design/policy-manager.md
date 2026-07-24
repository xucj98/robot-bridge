# Policy Manager 实现设计

> 与代码同步维护的 as-built 文档；最后核对：2026-07-24（同日提案并落地，
> 代码在 `robot_bridge/policy_manager/`）。交互设计见
> [policy-manager-ux.md](policy-manager-ux.md)，协议字段明细见
> [reference/policy-manager-api.md](../reference/policy-manager-api.md)，
> 部署教程见 [tutorials/policy-manager.md](../tutorials/policy-manager.md)。

## 1. 定位与边界

Policy Manager 是运行在 **policy 机**（当前 jx-4090-2）上的独立常驻进程，
职责三件：

1. **模型库管理**：扫描训练服务器（当前 zx-data）上的 checkpoint 树，
   按需 rsync 到本地镜像目录；管理本地模型（列表、完整性、删除）。
2. **policy server 进程生命周期**：以指定 checkpoint 启动/停止/重启
   `run_policy_server.py` 子进程，探活、收集日志、报告崩溃。
3. **Web 控制面**：单端口 HTTP 页面 + JSON WebSocket API（复用
   `scheduler/control.py` 的成熟模式）。

**边界（同样重要）**：

- **不改 policy server**。它保持薄、单 checkpoint、启动时加载的现状；
  "换模型 = 换进程"而不是给 server 加 load/unload 命令。理由：JAX/orbax
  进程内反复加载释放显存的可靠性远差于进程重启；换进程还天然隔离了
  不同后端的 Python 环境差异。这同时解决了自启 backlog 里 policy 侧的
  前置问题——开机自启的对象从 policy server 变成 manager（无硬件、无模型
  状态，随时可起），模型加载变成运行时命令。
- **不碰任务语义**。phase/prompt/录制等仍归 scheduler；manager 不知道
  scheduler 的存在（换模型导致 scheduler 断连由操作者处理，见交互设计）。
- **网络拓扑不变**：浏览器 → manager（jx-4090-2），rsync 由 jx-4090-2
  直连 zx-data 拉取（两机互通），开发机不在数据路径上。

```
                       浏览器
                          │ http/ws (RB_POLICY_MANAGER_PORT)
                          ▼
   zx-data ◄──ssh/rsync── Policy Manager ──spawn/probe──► policy server 子进程
   (训练机)               (jx-4090-2)                      (RB_POLICY_PORT)
   /mnt/public3/xcj/      RB_OPENPI_CKPT_ROOT/                 ▲
   openpi/checkpoints     zx-data/<group>/<run>/<step>         │ infer/get_metadata
                                                           scheduler（不变）
```

## 2. 目录布局与命名

### 训练机（现状，只读）

```
/mnt/public3/xcj/openpi/checkpoints/          ← RB_OPENPI_TRAIN_URLS 中的路径
  <group>/                                     e.g. table_clean_sm2sm
    <run_name>/                                e.g. table_clean_sop_..._bs96_steps40k
      wandb_id.txt, *.log                      run 级散件
      <step>/                                  e.g. 30000 —— 部署单元
        params/ …                              orbax 权重（占体积大头，~12G）
        assets/ …                              norm_stats
        metadata/train_config.yaml …           新 checkpoint 才有；旧的为 legacy
        _CHECKPOINT_METADATA                   orbax 提交标记 = 训练侧写完
      <run_name>.tar                           历史手工产物，扫描时忽略
```

### policy 机本地镜像

每个后端有**自己的本地根目录**，经 env_map 注入（`RB_OPENPI_CKPT_ROOT`、
将来的 `RB_DP_CKPT_ROOT`……）。不设公共 `<backend>` 层——后端往往有自己的
项目路径（openpi 的自然位置就是 `~/Projects/openpi/checkpoints`），树深与
语义也由各自的后端描述符解释（见 §4）：

```
$RB_OPENPI_CKPT_ROOT/                          建议 ~/Projects/openpi/checkpoints
  <host>/<group>/<run_name>/<step>/            与训练机逐级同构
  <host>/<group>/<run_name>/<step>.rb_sync.json   ← sidecar 标记
```

- `<host>`：训练机的 **ssh 别名**（`~/.ssh/config` 里的名字，如 `zx-data`），
  同一后端多训练机靠它区分。
- `<step>` 目录内容与训练机**字节一致**（rsync 校验友好）；同步状态写在
  同级 sidecar `<step>.rb_sync.json`（`{"completed_at", "source", "bytes"}`），
  不污染 checkpoint 目录本身。**无 sidecar = 不完整**（同步中、被中断、或
  人工拷贝的目录），UI 标灰、不可部署、可续传。
- 现有扁平目录 `~/Projects/openpi/checkpoints/<run>/`（tar 解包产物）不迁移、
  不纳管，作为 legacy 由 `RB_OPENPI_POLICY_DIR` 老路径继续可用；需要时从
  训练机重新同步进新布局。两种布局可以共存于同一根目录：manager 只认
  `<host>/<group>/<run>/<step>` 深度 + sidecar 的条目，扁平旧目录自然被
  扫描忽略。

## 3. 进程与模块

新包 `robot_bridge/policy_manager/`，入口 `scripts/run_policy_manager.py`：

```
policy_manager/
  server.py      # HTTP+WS 控制面（websockets.sync，单端口，同 control.py 模式）
  store.py       # 本地模型库：扫描各后端 ckpt_root、sidecar 读写、删除、磁盘余量
  remote.py      # 训练机扫描：ssh find/du，一次调用拿全树，结果带时间戳缓存
  sync.py        # 同步队列：job 状态机、rsync 子进程、progress2 解析、并发上限
  runner.py      # policy server 生命周期：spawn、探活、日志、崩溃检测
  backends.py    # 后端描述符注册（openpi 为唯一实现，见 §4）
  static/manager.html
```

运行环境：robot-bridge venv（Python 3.12，依赖仅 websockets/yaml，不需要
openpi）。并发模型与代码库现状一致：**线程 + 锁**，不引入 asyncio——
`ManagerState` 单例持有全部可变状态（当前 server、job 列表、扫描缓存），
一把锁保护；rsync/policy 子进程各占一个看护线程，WS handler 只读快照。

部署方式复用现有约定：

- `scripts/remote_server/run_policy_manager.sh` → 目标机 tmux 会话
  `rb_policy_manager`（`_tmux_run.sh`）；
- `scripts/deployment/` 侧在 policy 机部署脚本里追加 manager 相关 RB_* 变量；
- 代码同步走 `scripts/utils/push_code.sh`（不变）。

## 4. 后端描述符

manager 需要知道每个后端四件事。按 conventions §6（等第二个实现再抽接口），
现在**不建 adapter 基类**，用"配置数据 + 模块内函数"表达，diffusion policy
落地时再决定抽象形状：

```yaml
# configs/policy_manager.yaml
backends:
  openpi:
    config: configs/policy_backends/openpi.yaml   # 传给 run_policy_server.py
    # 以下两项 yaml 值兼作格式参考与默认值，环境变量按机器覆盖：
    train_urls: [zx-data:/mnt/public3/xcj/openpi/checkpoints]
    ckpt_root: ~/Projects/openpi/checkpoints      # 本地模型库根目录
    # 部署单元的判定/启动细节在 backends.py 的 openpi 实现里（见下）
env_map:
  backends.openpi.train_urls: RB_OPENPI_TRAIN_URLS
  backends.openpi.ckpt_root: RB_OPENPI_CKPT_ROOT
```

| 职责 | openpi 实现 |
|------|------------|
| 训练机上"哪些目录是部署单元" | `<root>/<group>/<run>/<step>`，step 为纯数字目录且含 `_CHECKPOINT_METADATA`（orbax 提交标记，防止同步训练中途的半成品）；无 `metadata/` 的标记 legacy |
| 本地"这个模型怎么启动" | `RB_PY run_policy_server.py --config <config> --overrides params.policy_dir=<abs_step>`（legacy 追加 `params.policy_config=<name>`） |
| 就绪探测 | transport `call({"cmd": "get_metadata"})` 成功即 ready，响应顺带作为 UI 的 metadata 摘要 |
| 列表摘要字段 | run 名自带信息量，扫描不读 yaml；部署后从 get_metadata 取 |

`RB_OPENPI_TRAIN_URLS` 取值为 YAML 列表字符串（与 env_map 的
`yaml.safe_load` 注入一致）：

```bash
export RB_OPENPI_TRAIN_URLS="[zx-data:/mnt/public3/xcj/openpi/checkpoints]"
```

`host:path` 中 host 即 ssh 别名，认证/跳板全部交给 policy 机的
`~/.ssh/config`，manager 不管理凭据。

## 5. 训练机扫描（remote.py）

一次 ssh 调用拿全树，避免 N 次往返：

```bash
ssh <host> "cd <root> || exit 9; \
  find . -mindepth 3 -maxdepth 3 -type d -regex '.*/[0-9]+' -printf '%P\t%T@\n'; \
  echo ---; \
  find . -mindepth 4 -maxdepth 4 -name _CHECKPOINT_METADATA -printf '%P\n'; \
  echo ---; \
  find . -mindepth 4 -maxdepth 4 -type d -name metadata -printf '%P\n'"
```

（`|| exit`：裸 `&&` 只会短路第一个 find，后面的会静默扫描调用方的 cwd。）

- 输出解析为 `{group}/{run}/{step} → {mtime, committed, legacy}`；
- **扫描不做 du**（共享存储上逐目录遍历太慢）：远端列表不显示体积；单个
  step 的大小只在提交同步时按需查一次（见 §6），本地列表的体积来自
  sidecar 记录的 `bytes`；
- 结果整体缓存（内存 + 时间戳），页面显示"N 分钟前扫描"；**只有点
  [重新扫描] 才触发 ssh**，不做后台轮询——训练机是共享资源，不无谓打扰；
- ssh 失败（网络/权限）→ 该 host 标记不可达并附错误信息，不影响其他 host
  与本地功能。

## 6. 同步子系统（sync.py）

**Job 状态机**：`queued → running → done | failed | cancelled`。

- 并发上限 2（`threading.Semaphore(2)`），源头 zx-data 每连接限速 10MB/s，
  两路并行合计 ~20MB/s，不需要 `--bwlimit`；上限进 manager yaml（任务参数层）。
- 同一 step 已有活跃 job 时拒绝重复提交；对已完整的 step 重复同步 = rsync
  快速校验（幂等）。

**rsync 命令**（manager 在 policy 机本地执行，pull 模式）：

```bash
rsync -a --partial --info=progress2 --no-inc-recursive \
    <host>:<remote_root>/<group>/<run>/<step>/ \
    <ckpt_root>/<host>/<group>/<run>/<step>/
```

- `--info=progress2 --no-inc-recursive`：全量进度（总 %、速率），看护线程
  解析 stdout 更新 job 进度，经 status 推给页面；
- `--partial`：中断保留已传部分，重试即续传；
- rsync 退出 0 后：顺带用一条 `rsync -a --exclude='*/'` 同步 run 级散件
  （wandb_id.txt 等 maxdepth 1 普通文件，KB 级），随后**写 sidecar**——
  sidecar 是完整性的唯一判据，任何路径中断都不会产生"看似完整"的模型；
- 取消 = terminate rsync 进程，job 进 cancelled，本地留 partial（无 sidecar，
  显示不完整）。

**前置检查**：提交 job 时先对该 step 做一次
`ssh <host> du -s --block-size=1 <step>`（单目录，秒级；结果同时是 UI 上
该任务的体积展示），校验 `step_size > 磁盘可用 − 20G` 则拒绝（20G 余量
进 yaml）。磁盘余量取 `os.statvfs(<该后端的 ckpt_root>)`，header 常显
（多后端根目录若在不同磁盘，按设备去重后分别显示）。

## 7. policy server 生命周期（runner.py）

状态机：`stopped → starting → running → stopping → stopped`，异常路径
`starting|running → error`。

**启动**（deploy 命令）：

1. 若有实例在跑：先走停止流程（见下），确认端口释放；
2. spawn 子进程：
   ```
   env CUDA_VISIBLE_DEVICES=$RB_POLICY_GPU \
       $RB_PY scripts/run_policy_server.py \
       --config <backend.config> --port $RB_POLICY_PORT \
       --overrides params.policy_dir=<abs_step> [params.policy_config=<name>]
   ```
   stdout/stderr 重定向到 `logs/policy_server.log` + 进程内环形缓冲
   （`get_log` 用，与各 server 的日志约定一致）；
3. 探活线程每 2s `call get_metadata`（robot_bridge transport client），
   成功 → `running`，metadata 存入状态供 UI；超时 180s（冷启动实测 ~32s，
   SATA 盘 + JAX 初始化）或进程先退出 → `error`，保留日志尾部；
4. `RB_POLICY_PORT`/`RB_POLICY_GPU`/`RB_PY` 全部沿用现有机器级变量，
   不新增角色变量。

**停止**：SIGINT（等价 Ctrl-C，走 `server.shutdown()` 的既有清理路径），
5s 未退 SIGTERM，再 5s SIGKILL。空载实测 SIGINT 后 ~1.6s 退出；transport
的 `WebSocketServer.shutdown()` 会主动关闭活跃连接（websockets sync 的
handler 线程非 daemon，不关连接的话，有 client 挂着时进程会在 `recv()`
上悬住直到宽限期被补刀——2026-07-24 实测悬满 20s，据此修复并调低宽限期）。

**崩溃检测**：看护线程 `wait()` 到非预期退出（状态不是 stopping）→
`error`，UI 红色 + 日志。**不自动拉起**——推理服务挂了说明有问题，自动
重启只会掩盖它（与"端口冲突必须大声失败"同一原则）。

**与 tmux 旧流程 / launch 脚本的兼容**：`scripts/launch/*.sh` 的 policy
pane 走 `run_policy_server.sh`（tmux `rb_policy`）启动 policy server，与
manager 托管的实例抢同一个 `RB_POLICY_PORT`。兼容方案：

- 零改动路径：后启动的一方 bind 失败大声报错退出，manager 托管的实例不受
  影响——功能正确，但 launch 的 pane 每天停在一个"预期内的报错"上，还留下
  僵尸 tmux 会话，长期会麻痹操作者对真报错的敏感度；
- **采用**：`run_policy_server.sh` 的远端命令前加端口预检（约 3 行）——
  `RB_POLICY_PORT` 已被监听则打印"policy server 已在运行（可能由 manager
  托管），跳过启动"并 exit 0，否则走原路径。只改这一个 shell 脚本，Python
  零改动；手工兜底路径（机器上没有 manager 时）行为不变。

**开机自启**：manager 无硬件、无模型状态，可直接开机自启。用 systemd user
unit（`systemctl --user enable rb-policy-manager` + `loginctl enable-linger`，
日志走既有的文件 + 环形缓冲，不依赖 journald 查看），不复用 tmux 路径——
tmux 会话留给手工调试场景。配套教程见 §11 的 M3 交付物。

## 8. 控制面协议（server.py）

与 `scheduler/control.py` 同构：单端口，HTTP GET 发静态页，WS JSON 帧，
`{"id", "cmd", ...} → {"id", "status", ...}`。命令面：

```jsonc
{"cmd": "status"}
// → {"status":"ok","state":{"server":…, "jobs":…, "local":…, "remote":…,
//    "disk":…, "backends":…, "now":…}}
//    字段明细见 reference/policy-manager-api.md

{"cmd": "scan_remote", "backend": "openpi", "host": "zx-data"}  // 阻塞至扫描完成（秒级），两参数均可缺省 = 全部
{"cmd": "sync",   "backend": "openpi", "host": "zx-data", "path": "<group>/<run>/<step>"}
{"cmd": "cancel_sync", "job_id": 3}
{"cmd": "deploy", "backend": "openpi", "host": "zx-data", "path": "…", "policy_config": null}
{"cmd": "stop_server"}
{"cmd": "delete_local", "backend": "openpi", "host": "zx-data", "path": "…"}
{"cmd": "get_log", "target": "manager" | "policy", "lines": 200}
```

- `status` 全量快照、页面 1s 轮询（同 scheduler 控制台节奏；local/remote
  部分体量小，不做增量推送的复杂度）；
- 互斥规则在 manager 侧强制（deploy 进行中拒绝新 deploy；active/syncing 的
  step 拒绝 delete），UI 的按钮禁用只是提示，不是防线；
- 无鉴权，假设与 scheduler 控制台一致（内网）。破坏性命令（delete、覆盖式
  deploy）由 UI 确认框把关。

## 9. 配置与环境变量汇总

| 项 | 层 | 说明 |
|----|----|------|
| `RB_POLICY_MANAGER_PORT` | env（机器级） | manager 控制面端口，建议默认 8100（jx-4090-2 上 8000=anno-platform、8010=policy） |
| `RB_OPENPI_CKPT_ROOT` | env（机器级，经 env_map） | openpi 本地模型库根目录；yaml 里有默认值（`~/Projects/openpi/checkpoints`）兼作格式参考，env 按机器覆盖；每个后端一个同型变量（如将来 `RB_DP_CKPT_ROOT`） |
| `RB_OPENPI_TRAIN_URLS` | env（机器级，经 env_map） | YAML 列表 `[host:path, …]`；yaml 里有默认值兼作格式参考，env 按机器覆盖；每个后端一个同型变量 |
| `RB_POLICY_PORT` / `RB_POLICY_GPU` / `RB_PY` | env（既有，不变） | 子进程沿用 |
| 并发上限、磁盘安全余量、探活超时 | `configs/policy_manager.yaml` | 任务参数层，很少改 |
| backend → 启动 config 映射 | `configs/policy_manager.yaml` | 共享约定 |

新增 env 变量三个，均为机器拓扑性质（端口、路径、数据源），符合"机器的值
属于机器"的放置规则；不新增角色变量。

## 10. 测试策略

- `tests/policy_manager/`（pytest，全自动）：
  - store：造假目录树 + sidecar，验证扫描/完整性/删除/磁盘拒绝逻辑；
  - sync：`host:path` 用**本地路径**替身（rsync 本地模式不走 ssh），验证
    队列并发上限、progress 解析、取消续传、sidecar 时序（kill rsync 后无
    sidecar）；
  - runner：用 `mock` backend（`configs/policy_backends/mock.yaml`，秒起）
    验证状态机全路径：启动→探活→running、探活超时、崩溃检测、SIGINT 停止；
  - server：WS 客户端打全部命令，验证互斥规则。
- `scripts/tests/policy_manager/`（真实环境，人眼）：jx-4090-2 上对真
  checkpoint 走一遍 扫描→同步→部署→切换→删除，核对速率（~10MB/s/路）与
  冷启动时长。

## 11. 分期实施

> 2026-07-24：按用户要求一次性交付，M1–M3 全部落地；下表保留为范围划分的
> 记录。

| 期 | 内容 | 价值 |
|----|------|------|
| M1 | store + runner + 控制面（部署/停止/日志）+ `run_policy_server.sh` 端口预检跳过 | 立即消灭"手改 RB_OPENPI_POLICY_DIR + 手动重启"；数采员可自助起模型；launch 脚本共存 |
| M2 | remote 扫描 + sync 队列 + 进度 UI | 消灭 tar/scp 手工链路 |
| M3 | 删除 + 磁盘水位 + 任务历史 + 开机自启（systemd user unit）+ 文档 | 长期可维护；policy 机免 ssh 化闭环 |

M3 的文档交付物：`docs/tutorials/policy-manager.md`（部署、RB_* 变量、开机
自启配置、日常操作与故障排查）、`docs/reference/policy-manager-api.md`
（WS 命令面）、更新 quick-start / development 中的 policy 启动方式。

M1 先行的另一个理由：它是自启 backlog 的 policy 侧答案，可以独立验收。

## 12. 已决事项与遗留问题

设计评审（2026-07-24）已定：

- **本地布局不设 `<backend>` 层**：每个后端一个根目录变量
  （`RB_OPENPI_CKPT_ROOT` 等）经 env_map 注入，见 §2。
- **同步/部署总是手动选 step**：不做"同步最新 step"之类的 run 级快捷操作。
- **manager 开机自启**：systemd user unit，M3 交付并配教程，见 §7、§11。
- **launch 脚本兼容**：`run_policy_server.sh` 端口预检跳过，见 §7。

遗留（等触发条件出现再决定）：

- **多后端的 Python 环境**：openpi 用机器级 `RB_PY`；若 diffusion policy
  在同一台机器需要另一个 venv，"每机一个 RB_PY"的约定要松动（可能变成
  manager yaml 里 per-backend `python:` + env_map）。落地第二个后端时
  一并决定。
