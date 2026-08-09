# Policy Manager 实现设计

> 与代码同步维护的 as-built 文档；最后核对：2026-07-29（训练服务器动态增删；
> 代码在 `robot_bridge/policy_manager/`）。交互设计见 [policy-manager-ux.md](policy-manager-ux.md)，协议字段明细见
> [reference/policy-manager-api.md](../reference/policy-manager-api.md)，
> 部署教程见 [tutorials/policy-manager.md](../tutorials/policy-manager.md)。

## 1. 定位与边界

Policy Manager 是运行在 **policy 机**（当前 jx-4090-2）上的独立常驻进程，
职责三件：

1. **模型库管理**：扫描训练服务器（页面上增删，可多台）上的 checkpoint 树，
   按需 rsync 到本地镜像目录；管理本地模型（列表、完整性、删除）。
2. **policy server 进程生命周期**：以指定 checkpoint 启动/停止/重启
   `run_policy_server.py` 子进程，探活、收集日志、报告崩溃。
   同时管理**多个**这样的子进程，每个绑定自己的端口与 GPU。
3. **Web 控制面**：单端口 HTTP 页面 + JSON WebSocket API（复用
   `scheduler/control.py` 的成熟模式）。

**边界（同样重要）**：

- **不改 policy server**。它保持薄、单 checkpoint、启动时加载的现状；
  "换模型 = 换进程"而不是给 server 加 load/unload 命令（JAX/orbax 进程内反复
  加载释放显存的可靠性远差于进程重启）。多实例同样是**一进程一模型一卡**。
  这也是自启 backlog 里 policy 侧的答案：开机自启的对象是 manager（无硬件、
  无模型状态），模型加载变成运行时命令。
- **不碰任务语义**。phase/prompt/录制等仍归 scheduler；manager 不知道
  scheduler 的存在（换模型导致 scheduler 断连由操作者处理，见交互设计）。
- **不做跨机调度**：manager 只管本机的 GPU 与实例。
- **网络拓扑不变**：浏览器 → manager（jx-4090-2），rsync 由 jx-4090-2
  直连训练机拉取，开发机不在数据路径上。

```
                       浏览器
                          │ http/ws (RB_POLICY_MANAGER_PORT)
                          ▼
   训练机 A ◄─ssh/rsync─ Policy Manager ─spawn/probe─┬─► policy server :8946 GPU0
   训练机 B ◄─ssh/rsync─ (policy 机)                  ├─► policy server :8947 GPU1
                         RB_OPENPI_CKPT_ROOT/         └─► policy server :8948 GPU1
                         <host>/<group>/<run>/<step>       ▲ infer/get_metadata
                                                    scheduler（--policy-url 选实例）
```

## 2. 目录布局与命名

### 训练机（现状，只读）

```
/mnt/public3/xcj/openpi/checkpoints/          ← 训练服务器上的 root
  <group>/                                     e.g. table_clean_sm2sm
    <run_name>/                                e.g. table_clean_sop_..._bs96_steps40k
      wandb_id.txt, *.log                      run 级散件，不同步
      <step>/                                  e.g. 30000 —— 部署单元，同步的唯一对象
        params/ …                              orbax 权重（占体积大头，~12G）
        assets/ …                              norm_stats
        metadata/train_config.yaml …           新 checkpoint 才有；旧的为 legacy
        _CHECKPOINT_METADATA                   orbax 提交标记 = 训练侧写完
      <run_name>.tar                           历史手工产物，扫描与同步都忽略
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
  remote.py      # 训练机扫描：ssh find，一次调用拿全树，结果带时间戳缓存
  sync.py        # 同步队列：job 状态机、rsync 子进程、progress2 解析、并发上限
  runner.py      # PolicyInstance（单进程生命周期）+ InstanceRegistry
                 #   （端口分配、显存变量注入、聚合状态）
  gpus.py        # nvidia-smi 清点 + GB→份额换算（新增）
  backends.py    # 后端描述符注册（openpi 为唯一实现，见 §4）
  static/manager.html
```

运行环境：robot-bridge venv（Python 3.12，依赖仅 websockets/yaml，不需要
openpi）。并发模型与代码库现状一致：**线程 + 锁**，不引入 asyncio——
`InstanceRegistry` 一把锁保护实例字典与端口分配，每个 `PolicyInstance` 有
自己的看护/探活线程，rsync 子进程各占一个线程，WS handler 只读快照。

部署方式复用现有约定：

- 常驻用 systemd user unit `rb-policy-manager`（开机自启，见 §7.5）；
  `scripts/remote_server/run_policy_manager.sh` → tmux `rb_policy_manager`
  作手工调试备用；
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
    # yaml 值兼作格式参考与默认值，环境变量按机器覆盖：
    ckpt_root: ~/Projects/openpi/checkpoints      # 本地模型库根目录
    # 训练服务器列表不在这里——见 §4.1（运行态，页面上增删）
    # JAX 类后端声明显存限制机制；torch 类后端省略此项（见 §7.4）
    gpu_memory_env: XLA_PYTHON_CLIENT_MEM_FRACTION
    # 部署单元的判定/启动细节在 backends.py 的 openpi 实现里（见下）
env_map:
  backends.openpi.ckpt_root: RB_OPENPI_CKPT_ROOT
```

| 职责 | openpi 实现 |
|------|------------|
| 训练机上"哪些目录是部署单元" | `<root>/<group>/<run>/<step>`，step 为纯数字目录且含 `_CHECKPOINT_METADATA`（orbax 提交标记，防止同步训练中途的半成品）；无 `metadata/` 的标记 legacy |
| 本地"这个模型怎么启动" | `RB_PY run_policy_server.py --config <config> --port <port> --overrides params.policy_dir=<abs_step>`（legacy 追加 `params.policy_config=<name>`） |
| 就绪探测 | transport `call({"cmd": "get_metadata"})` 成功即 ready，响应顺带作为 UI 的 metadata 摘要 |
| 显存限制机制 | `gpu_memory_env: XLA_PYTHON_CLIENT_MEM_FRACTION`——JAX 会预分配 75% 显存，必须限制；manager 把操作者输入的 GB 按目标卡容量换算成份额注入该变量（§7.4）。**要多少显存不进配置**，由部署者在对话框里给；torch 类后端不声明这一项（按需分配，无需限制），对话框也就不显示显存输入 |
| 列表摘要字段 | run 名自带信息量，扫描不读 yaml；部署后从 get_metadata 取 |

### 4.1 训练服务器列表是运行态，不是配置（sources.py）

列表只存在一处：`<ckpt_root>/.rb_train_sources.json`，由页面
`add_source`/`remove_source` 增删，改完立即生效、重启后仍在。**没有 yaml 默认值
也没有 `RB_*_TRAIN_URLS`**：新机器从空列表开始，操作者在浏览器里把训练机加上。

配置层若同时存在就是第二个权威，而它表达不了"删除"——env/yaml 里写着的那台会在
每次重启后复活。既然增删本身已经是页面功能，配置层就没有职责了。

状态文件放在 `ckpt_root` 下而不是仓库里，两个理由：镜像目录
`<ckpt_root>/<alias>/<group>/<run>/<step>` 的 `<alias>` 只有靠这份映射才可解释，
两者应当同生共死；且 `push_code.sh` 是覆盖式同步，放仓库会被推码冲掉。
文件损坏时**启动即报错**而不是退化成空列表——空列表的含义是"都被删了"，
不能同时兼任"读不出来"。

`host:path` 中 host 即 ssh 别名，认证/跳板全部交给 policy 机的
`~/.ssh/config`，manager 不管理凭据。

- `alias` 兼作镜像目录名，因此按目录名校验（`[A-Za-z0-9][A-Za-z0-9._-]*`，
  不许以 `.` 开头），默认取 ssh host；只有同一台机器上要挂两个根路径时才需要
  显式指定，重名直接拒绝。
- **添加时先扫描一次**，扫不通就不落盘：连不上的服务器没有保存价值，且扫描结果
  正好是操作者接下来要看的列表。可达性检查与首次扫描是同一个动作，不另造探针。
- **删除不动本地镜像**：已同步的模型仍在列表里、仍可部署，只是不能再同步
  （`spec.source(alias)` 抛 KeyError）。删一台服务器顺手删几十 G 权重不是操作者
  的预期。响应里回报有多少个本地模型变成这种孤儿状态。
- 有该服务器的同步任务在排队/进行中时拒绝删除（`server.py` 的互斥规则，
  见 §8）。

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

- 并发上限 2（`threading.Semaphore(2)`），源头每连接限速 10MB/s，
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
- **只拉 `<step>/`**：run 级散件（wandb_id.txt、*.log）和 `<run>.tar` 一概
  不镜像——没有任何代码读它们，而 tar 是 12G 级的：真机上撞过一次，step 传完
  后又默默拉了 12G 的 tar，同步耗时翻倍且进度条停在 100%；
- rsync 退出 0 后**写 sidecar**——sidecar 是完整性的唯一判据，任何路径
  中断都不会产生"看似完整"的模型；
- 取消 = terminate rsync 进程，job 进 cancelled，本地留 partial（无 sidecar，
  显示不完整）。

**前置检查**：提交 job 时先对该 step 做一次
`ssh <host> du -s --block-size=1 <step>`（单目录，秒级；结果同时是 UI 上
该任务的体积展示），校验 `step_size > 磁盘可用 − 20G` 则拒绝（20G 余量
进 yaml）。磁盘余量取 `os.statvfs(<该后端的 ckpt_root>)`，header 常显
（多后端根目录若在不同磁盘，按设备去重后分别显示）。

## 7. 实例生命周期（runner.py）

### 7.1 实例身份 = 端口，生命周期 = 进程

`InstanceRegistry` 持有 `{port: PolicyInstance}`，**端口即实例 ID**——它是
scheduler 寻址实例的手段，一台机器上天然唯一。

**注册表里只有活着的实例**：

- 用户停止 → 进程结束后条目移除、端口释放、UI 卡片消失；
- **失败态（启动失败/崩溃）的条目保留**，直到用户显式关闭——红卡带错误原因与
  日志尾部，故障不能一闪而过。关闭时进程早已死亡，所以走的是同一个停止命令；
- 不持久化：manager 重启带走所有子进程，注册表从空开始，从模型库重新部署。

同一模型可同时部署在多个端口上（A/B、双机器人），所以模型不是唯一键：v1 的
`is_active(backend, host, path) -> bool` 变成 `instances_of(model) -> [port, ...]`，
删除守卫是"被任一实例占用即拒绝"。

### 7.2 端口分配

- **基准端口 = `RB_POLICY_PORT`**（jx-4090-2 上 8946）。默认取 ≥ 基准的最小空闲
  端口（8946 → 8947 → …，向上无封顶），所以第一个实例落在基准端口，现有
  scheduler 的 `RB_POLICY_URL` 不用改就能连上；停掉唯一实例再部署新模型，拿回
  的还是同一个端口。
- **"空闲"的两条判定**，部署时现场检查：注册表无该端口的条目（失败态条目仍占着
  端口，自动分配跳过，否则会覆盖掉用户还没看的故障信息）；bind 预检通过
  （`SO_REUSEADDR` 不设），即没有外部进程在监听。
- **端口冲突返回结构化错误**（§8），UI 弹框带建议端口让用户改，manager 不替他
  换端口——他要拿这个端口去配 scheduler。
- 显式指定一个跑着实例的端口 = 停它再启动，需 `replace: true`（[重启] 的路径）；
  指定失败态条目的端口则直接覆盖该条目。

### 7.3 单实例状态机

每个 `PolicyInstance` 独立跑：

```
(新建) → starting → running → stopping → (条目移除)
         starting|running → error → (用户关闭 → 条目移除)
                            ↑ crash, probe timeout, spawn 失败, 启动时 OOM
```

没有 `stopped` 终态——停下来的实例不再是一个对象（§7.1）。`error` 是唯一会
停留的非活跃态，因为它承载着"为什么失败"这个必须留给用户看的信息。

**启动**：

1. 若该端口上有实例（显式指定端口 / [重启]）：先走停止流程，确认端口释放；
2. spawn 子进程（**不做显存预检**——装不下就让它启动时 OOM 失败，见 §7.4）：
   ```
   env CUDA_VISIBLE_DEVICES=<gpu> [XLA_PYTHON_CLIENT_MEM_FRACTION=<fraction>] \
       $RB_PY scripts/run_policy_server.py \
       --config <backend.config> --port <port> \
       --overrides params.policy_dir=<abs_step> [params.policy_config=<name>]
   ```
   stdout/stderr → **每实例独立**的 `logs/policy_server_<port>.log` + 进程内
   环形缓冲（`get_log` 用）。日志绝不混流——多实例下混在一起就没法排查了。
   显存变量只在后端声明了 `gpu_memory_env` 且操作者填了值时才注入（§7.4）。
3. 探活线程每 2s `call get_metadata`，成功 → `running`，metadata 存入状态供
   UI；超时 180s（冷启动实测 ~20–32s，SATA 盘 + JAX 初始化）或进程先退出 →
   `error`，保留日志尾部（显存不足时 JAX 的 OOM 报错就在这里，红卡直接可见）。

**停止**：SIGINT（等价 Ctrl-C，走 `server.shutdown()` 的既有清理路径），
5s 未退 SIGTERM，再 5s SIGKILL。空载实测 SIGINT 后 ~1.6s 退出；transport
的 `WebSocketServer.shutdown()` 会主动关闭活跃连接（websockets sync 的
handler 线程非 daemon，不关连接的话，有 client 挂着时进程会在 `recv()`
上悬住直到宽限期被补刀——2026-07-24 实测悬满 20s，据此修复并调低宽限期）。

**崩溃检测**：看护线程 `wait()` 到非预期退出（状态不是 stopping）→ `error`，
UI 红色 + 日志。**不自动拉起**——推理服务挂了说明有问题，自动重启只会掩盖它
（与"端口冲突必须大声失败"同一原则）。崩溃**只影响该实例**，其余
实例状态不变——这是多进程隔离的主要收益，也是不做进程内多模型的理由。

`_generation` 计数器（每次 stop/deploy 自增，陈旧看护线程见状即退）保持
v1 的做法，现在是每实例一份。

### 7.4 显存限制（gpus.py）

**要解决的问题**：JAX 默认预分配 **75% 显存**（实测：一个实例在 GPU1 上占
18480 MiB，而 24564 × 0.75 = 18423 MiB——是预分配，不是模型需求），不限制的话
第二个实例起不来。manager 要做的就是把这个池子限制住。

**怎么限**：部署时操作者给出这个实例用多少显存（GB），manager 按目标卡的总容量
换算成份额传给子进程：

```
memory_gb      ← 部署对话框输入（UI 记住上次的值）
fraction(gpu)  = memory_gb × 2^30 / total_bytes(gpu)
XLA_PYTHON_CLIENT_MEM_FRACTION = fraction(gpu)
留空           ← 不注入该变量（JAX 默认预分配 75%）
```

输入的是绝对值而非份额，因为份额随卡容量变义：同一个 8G 在 24G 卡上是 33%、
在 80G 卡上是 10%，换算由 manager 按目标卡做。

| 机器 | 每卡总显存 | 输入 8G 折算份额 |
|------|-----------|-----------------|
| RTX 4090 | 24564 MiB | 0.333 |
| A100 80G | 81920 MiB | 0.100 |
| A100 40G | 40960 MiB | 0.200 |

**实测**（jx-4090-2、RTX 4090 24564 MiB、jaxlib 0.5.3、pi0 checkpoint、2026-07-28）：

| 配置 | 结果 |
|------|------|
| 池子 5G | 加载失败（进程 rc=1）——池子太小连权重都放不下 |
| 池子 8G，单实例 | 首次 ~16s（编译）后稳态 **86–93ms**（与 ~77ms 基线同量级）|
| 池子 8G × 2（同卡，剩 ~7G） | 两个都 **~85–95ms**，互不影响 |
| 池子 8G × 3（同卡，剩 238 MiB） | 三个都 **~85ms**——**能塞下**，前提见下 |
| 不设份额 | JAX 预分配 75% = 18.4G，第二个实例没位置 |

`fraction` 是**目标值不是硬预留**：剩余显存不足时 JAX 少拿一些照样启动（实测请求
8G、只剩 7.0G 时拿到 7182 MiB 并正常服务），所以"装不下"不会在启动时报错。

**关键坑：cuBLAS 的 workspace 在"首次推理"时才在池子外分配**。若那一刻卡上已被
占满，会报 `INTERNAL: Failed to initialize BLAS support`，而且**该进程之后会退化
到慢路径（实测 ~11s/次，约 130 倍），即使显存腾出来也不恢复，必须重启实例**。
实测两种顺序：三个实例都还没推理过就把卡占满 → 三个全部 BLAS 初始化失败并退化；
先让两个实例各推理一次（BLAS 已就绪）再塞第三个 → 三个都正常。

因此运维口径：**每张卡留出余量**（2 个 8G 实例 / 24G 卡 = 剩 7G，安全）；
要塞满就先让已有实例跑过一次推理再加新的，且新实例是唯一有风险的那个。
一个"莫名很慢（秒级）"的实例就是踩了这一条，重启它即可。

**按后端区分"用什么机制限"**：

| 后端类型 | 描述符 | 部署对话框 |
|---------|-------|-----------|
| JAX（openpi） | `gpu_memory_env: XLA_PYTHON_CLIENT_MEM_FRACTION` | 显示显存输入框 |
| torch（将来的 diffusion policy 等） | 不声明该字段 | 不显示，按需分配 |

**GPU 清点**（供对话框选卡与展示用量）：`nvidia-smi --query-gpu=index,name,
memory.total,memory.used,memory.free --format=csv,noheader,nounits`，几秒一次。
卡数与容量全部来自查询，2 卡 4090 与 8 卡 A100 同一套代码。无 GPU 的机器（开发、
CI）→ 空列表，GPU 选择沿用 `RB_POLICY_GPU`；某卡容量解析不出来（MIG 等）→
跳过并告警，MIG 不在支持范围。

**实测量级参考**（jx-4090-2、jaxlib 0.5.3、GPU1 空卡、2026-07-28），供填数参考：

| 设置 | 池子理论值 | nvidia-smi 进程占用 | 池子外 |
|------|-----------|--------------------|-------|
| `MEM_FRACTION=0.10` | 2456 MiB | 2804 MiB | +348 MiB |
| `MEM_FRACTION=0.30` | 7369 MiB | 7620 MiB | +251 MiB |
| `PREALLOCATE=false`（仅一次 trivial 运算） | — | 400 MiB | — |

份额是**总显存**的比例（两档与 `fraction × total` 逐 MiB 吻合）；池子之外另有
~250–400 MiB 的 CUDA context 与 cuBLAS/cuDNN kernel image（真实 pi0 实例填 8G 时
共占约 8.4G）。

**按后端区分"用什么机制限"**：

| 后端类型 | 描述符 | 部署对话框 |
|---------|-------|-----------|
| JAX（openpi） | `gpu_memory_env: XLA_PYTHON_CLIENT_MEM_FRACTION` | 显示显存输入框 |
| torch（将来的 diffusion policy 等） | 不声明该字段 | 不显示，按需分配 |

**GPU 清点**（供对话框选卡与展示用量）：`nvidia-smi --query-gpu=index,name,
memory.total,memory.used,memory.free --format=csv,noheader,nounits`，几秒一次。
卡数与容量全部来自查询，2 卡 4090 与 8 卡 A100 同一套代码。无 GPU 的机器（开发、
CI）→ 空列表，GPU 选择沿用 `RB_POLICY_GPU`；某卡容量解析不出来（MIG 等）→
跳过并告警，MIG 不在支持范围。

### 7.5 与 tmux 旧流程 / launch 脚本的兼容

`scripts/launch/*.sh` 的 policy pane 走 `run_policy_server.sh`（tmux
`rb_policy`），与 manager 抢同一个 `RB_POLICY_PORT`。该脚本的远端命令前有端口
预检（带 `timeout 2` 保护，避免被过滤的端口挂死探测）：`RB_POLICY_PORT` 已被
监听则打印"已在运行（可能由 manager 托管），跳过"并 exit 0，否则走原路径。
机器上没有 manager 时行为不变。该预检只看基准端口——手工 server 占了它，manager 的 bind 预检把它剔除，其余端口照常可用。

**开机自启**：systemd user unit（`systemctl --user enable rb-policy-manager` +
`loginctl enable-linger`），tmux 会话留给手工调试。unit 停止/重启会连带停掉托管
的全部实例（control-group kill），重启后从本地模型库重新部署（§7.1）。

## 8. 控制面协议（server.py）

与 `scheduler/control.py` 同构：单端口，HTTP GET 发静态页，WS JSON 帧，
`{"id", "cmd", ...} → {"id", "status", ...}`。命令面（`handle_` 前缀方法）：

```jsonc
{"cmd": "status"}
// → {"status":"ok","state":{"instances":…, "gpus":…, "port_base":8946,
//    "suggested_port":8947, "jobs":…, "local":…, "remote":…, "disk":…,
//    "backends":…, "now":…}}
//    字段明细见 reference/policy-manager-api.md

{"cmd": "scan_remote", "backend": "openpi", "host": "zx-data"}  // 两参数可缺省 = 全部
{"cmd": "sync",   "backend": "openpi", "host": "zx-data", "path": "<group>/<run>/<step>"}
{"cmd": "cancel_sync", "job_id": 3}

// 部署：port 缺省 = 取 ≥ 基准的最小空闲端口；
//   port 指向跑着的实例 → 需 replace:true（先停它再启动，[重启] 走这条路）
// memory_gb: 该实例的显存池（GB）；缺省/null = 不限制（JAX 默认预分配 75%）；
//            后端未声明 gpu_memory_env 时忽略该字段
{"cmd": "deploy", "backend": "openpi", "host": "zx-data", "path": "…",
 "port": 8947, "gpu": "1", "memory_gb": 8, "replace": false, "policy_config": null}
// 端口冲突返回结构化错误，UI 据此弹框让用户改端口（不静默换端口）：
// → {"status":"error", "reason":"port_in_use_external" | "port_in_use_by_instance",
//    "port":8946, "suggested_port":8947, "instance": {…占用者信息…},
//    "message":"端口 8946 已被外部进程占用，请换一个端口"}
// 停止 = 结束进程 + 移除条目 + 释放端口；对 error 态实例即"关闭"（进程已死）
{"cmd": "stop_instance", "port": 8947}

{"cmd": "delete_local", "backend": "openpi", "host": "zx-data", "path": "…"}
{"cmd": "get_log", "target": "manager" | "policy", "port": 8947, "lines": 200}
```

**协议是破坏性变更**（v1 → v2，不留兼容层）：`server: {...}` →
`instances: [...]`、`stop_server` → `stop_instance {port}`、`get_log` 的 policy
目标要带 `port`、`local[].active: bool` → `local[].instances: [port, ...]`。

`deploy` / `stop_instance` 两个动词覆盖全部实例操作：新建、重启、停止、关闭
失败卡片。

- `status` 全量快照、页面 1s 轮询；
- 互斥规则**全部在 manager 侧强制**，UI 的按钮禁用只是提示：
  - 同一端口 `starting`/`stopping` 中拒绝新的 deploy/stop；
  - 端口被外部进程监听 → 拒绝（`reason: port_in_use_external`）；被本管理器的
    活跃实例占用且未给 `replace: true` → 拒绝（`reason: port_in_use_by_instance`）；
  - 被任一活跃实例占用的模型拒绝 delete；同步中的模型拒绝 delete/deploy；
  - 有排队/进行中同步任务的训练服务器拒绝 `remove_source`；重名 alias 拒绝
    `add_source`（§4.1）；
  - 不完整（无 sidecar）拒绝 deploy；legacy 缺 `policy_config` 拒绝 deploy；
- 无鉴权，假设与 scheduler 控制台一致（内网）。破坏性命令由 UI 确认框把关。

## 9. 配置与环境变量汇总

| 项 | 层 | 说明 |
|----|----|------|
| `RB_POLICY_MANAGER_PORT` | env（机器级） | manager 控制面端口，默认 8100 |
| `RB_OPENPI_CKPT_ROOT` | env（机器级，经 env_map） | openpi 本地模型库根目录；yaml 有默认值兼作格式参考 |
| 训练服务器列表 | **不是配置** | `<ckpt_root>/.rb_train_sources.json` 里的运行态，页面上增删（§4.1）|
| `RB_POLICY_PORT` | env（既有，不变） | **端口基准**：默认取 ≥ 它的最小空闲端口，向上无封顶 |
| `RB_POLICY_GPU` | env（既有，不变） | 部署对话框未指定 GPU 时的兜底默认（无 GPU 清点信息时也用它） |
| `RB_PY` | env（既有，不变） | 子进程解释器 |
| `backends.<name>.gpu_memory_env` | yaml（新增，openpi = `XLA_PYTHON_CLIENT_MEM_FRACTION`） | 该后端的显存限制机制；torch 类后端省略。**显存数量不进配置**，由部署对话框逐次输入（§7.4） |
| 并发上限、磁盘安全余量、探活超时 | yaml | 任务参数层，很少改 |
| backend → 启动 config 映射 | yaml | 共享约定 |

**不新增 env 变量**：多实例的新参数都是任务参数层（yaml），机器差异仍只靠
既有的 `RB_POLICY_PORT`/`RB_POLICY_GPU`/`RB_PY`。特别是：

- **不引入 `RB_POLICY_PORTS` 之类的列表变量**——端口基准已有变量表达，宽度是
  策略不是机器拓扑；
- **不引入"GPU 数量/显存"这类机器描述变量**——这些是**查询得到的事实**，不是
  配置。写成配置就等于每换一台机器都要维护一份，且必然与现实漂移（conventions
  §1 的"没有必要不加参数"）。`RB_POLICY_GPU` 只作为"未指定时用哪张卡"的兜底，
  不承担描述机器的职责。

## 10. 测试策略

- `tests/policy_manager/`（pytest，全自动，无 GPU 无真机）：
  - store：造假目录树 + sidecar，验证扫描/完整性/删除/磁盘拒绝逻辑；
  - sync：`host:path` 用**本地路径**替身（rsync 本地模式不走 ssh），验证
    队列并发上限、progress 解析、取消续传、sidecar 时序（kill rsync 后无 sidecar）；
  - runner（单实例，已有）：`mock` backend 秒起，验证状态机全路径：
    启动→探活→running、探活超时、崩溃检测、SIGINT 停止、spawn 失败；
  - registry：**两个 mock 实例并发**跑在不同端口互不干扰；端口分配
    取最小空闲、耗尽报错、外部占用端口的 bind 预检；一个实例崩溃另一个状态
    不变；每实例日志不混流；**停止后条目移除且端口可复用**；error 态条目保留
    直到显式停止（关闭）且自动分配会跳过它占的端口；端口被外部进程监听时返回
    `port_in_use_external` + `suggested_port`（用一个真占端口的 socket 构造）；
    占用端口未给 `replace` 时返回 `port_in_use_by_instance`，给了则先停再起；
    **无实例数上限**：连开 3 个 mock 实例（端口自动 base..base+2）都成功；
  - gpus：用 fixture 字符串解析 nvidia-smi 输出（**2 卡 4090 与
    8 卡 A100 两组 fixture**）；GB→份额换算（同一个 8G 在 24G/80G/40G 卡上得到
    0.333/0.100/0.200）；容量解析失败的跳过与告警；无 GPU 机器的退化路径；
  - 显存变量注入：声明了 `gpu_memory_env` 的后端 + 填了 GB →
    子进程 env 里有该变量且值正确；留空 → **不注入**该变量；未声明该字段的
    后端（构造一个 mock 后端）→ 即使传了 memory_gb 也不注入；
  - sources：alias 校验的接受/拒绝集；状态文件存取往返、损坏即抛；
    列表**只**来自磁盘（新机器为空，没有 yaml/env 兜底）；
  - server：WS 客户端打全部命令，验证互斥规则、多实例 status 形状；训练服务器
    增删（加完立即可同步、扫不通不落盘、删除保留本地镜像、同步中拒绝删除、
    重启后读回改动后的列表）。
- `scripts/tests/policy_manager/`（真实环境，人眼）：jx-4090-2 上
  扫描→同步→部署→重启→删除全流程；显存与延迟实测（§7.4 的表格就是这么来的：
  各池子档位能否加载、稳态推理延迟、占满卡时的 BLAS 失败与退化）。

## 11. 遗留问题（等触发条件出现再决定）

- **多后端的 Python 环境**：openpi 用机器级 `RB_PY`；若 diffusion policy 在同一
  台机器需要另一个 venv，"每机一个 RB_PY"的约定要松动（可能变成 manager yaml 里
  per-backend `python:` + env_map）。落地第二个后端时一并决定，非 JAX 后端的显存
  限制机制也在那时进后端描述符（§4）。
- **legacy 模型的跨机限制**：`policy_config` 要求名字存在于**本机** openpi 训练
  配置注册表，别的 openpi 环境训的 legacy checkpoint 部署不了。治本靠训练侧写
  `metadata/train_config.yaml`（新 checkpoint 已经这样），不在 manager 侧解决。
