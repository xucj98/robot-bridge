# Launcher（启动器）设计与实现方案

> 与代码同步维护的 as-built 文档；最后核对：2026-08-25（已在 jx-x1pro-m-H1 上部署
> 验证，代码在 `robot_bridge/launcher/`）。参考实现见
> [policy-manager.md](policy-manager.md)，规范见 [conventions.md](conventions.md)。
> 待办：按 policy manager 的方式拆成交互设计 + 实现设计 + `reference/launcher-api.md`
> 三篇（§8 阶段 6）。

## 1. 定位与边界

运行在**主臂机**上的常驻进程（systemd user unit 开机自启），提供 Web 页面，
本质是**给非程序员用的 `scripts/launch/x1pro_takeover.sh`**。只做三件事：

1. **接入从臂机**：ssh 密钥授权与连通性检查；
2. **部署设置**：从臂机地址、推理服务地址与机器人初始姿态；
3. **一键启动**：应用初始姿态，再启动主臂 server / 从臂 server / scheduler。

**三个服务跑在 tmux 会话里常驻，启动器不是它们的父进程**——沿用
`scripts/remote_server/run_*.sh` + `_tmux_run.sh`。因此启动器重启、崩溃、升级都
不影响正在跑的服务；会话已存在时（不论谁起的）启动器接管它，有权停止和重启。

**出了问题就报错，让工程师看原文。** 启动器不诊断、不兜边界情况：机器人不在空闲
模式、端口被别的进程占着、SDK 连不上——全都是同一件事"服务起不来"，
把 tmux pane 里的原始输出摊在页面上即可。

边界：

- **不管 policy server**（policy manager 的职责），只在[测试]和一键启动时检查一次、
  显示当前模型并提供跳转链接；
- **不碰任务语义**（phase/prompt/录制/接管在 scheduler 控制台 `:8088`）；
- **不做代码同步**（`push_code.sh` 仍是开发者的事）；
- **主臂 server 与 scheduler 固定在启动器本机**。别的拓扑（如自主模式 scheduler
  跑在 policy 机）继续用 `scripts/launch/*.sh`；
- **三个服务不开机自启**，只有启动器自启；
- **不自动拉起**崩溃的服务，[重启]是操作者的显式动作。

```
                        浏览器
                             │ http/ws  (RB_LAUNCHER_PORT, 默认 8200)
                             ▼
                   Launcher（主臂机，常驻）
                       │ ssh + tmux（启动/停止/重启/抓 pane）
                       │ ssh + ss（被动读取监听表）
      ┌────────────────┼──────────────────┬───────────────────┐
      ▼                ▼                  ▼                   │ 显式 get_metadata
 tmux rb_master   tmux rb_scheduler   tmux rb_robot           ▼
 主臂 server:9948  scheduler:8088     从臂机 robot:9946   policy server（部署约定 :8946）
 （本机）          （本机）                                （policy manager 托管）
```

## 2. 设置存放：`~/.robot_bridge_env.sh`

启动器是本机 `~/.robot_bridge_env.sh` 的编辑器，不新造状态文件——机器拓扑与部署
初始姿态的权威位置都在那里。于是重启保留、
与手工路径（`run_*.sh`、`push_code.sh auto`）同源。

管理八个键：

| 页面项 | 键 | 值 |
|--------|----|----|
| 从臂机 | `RB_ROBOT_SSH` | `用户名@IP`（页面填） |
| 推理服务 | `RB_POLICY_URL` | `ws://IP:PORT`（页面填） |
| —（不显示） | `RB_ROBOT_URL` | `ws://<从臂IP>:9946`，由从臂机地址生成 |
| —（不显示） | `RB_MASTER_URL` | `ws://127.0.0.1:9948`，常量 |
| 应用初始状态 | `RB_ROBOT_INIT_POSE_ENABLED` | `0` / `1`；旧环境文件默认 `0`，避免升级后意外运动 |
| 腰高 | `RB_ROBOT_LIFT_POSITION` | `0.00`～`0.78` m |
| 头部 yaw | `RB_ROBOT_HEAD_YAW` | `-1.20`～`1.20` rad |
| 头部 pitch | `RB_ROBOT_HEAD_PITCH` | `-0.06`～`0.90` rad |

**启动器把该文件当数据解析**（永不读自己进程的 `RB_*`——那是 systemd 拉起时的
快照），解析出的值显式作为环境变量传给 `run_*.sh`。远端机器自己的
`RB_PY`/`RB_REPO`/`RB_ROBOT_PORT` 仍由 `_tmux_run.sh` 的 `bash -lc` 现场 source。

因此**改设置不用重启启动器，但要重启服务才生效**，页面明说并提供[保存并重启]。

写法：

- 只认这八个键，其余行一个字节不动（含注释与空行）；
- 逐键 upsert `export KEY=VALUE`，**只按键名定位，不依赖行位置**——
  `x1pro_master.sh:222-223` 重跑时会把它管理的键移到文件末尾；
- 原子写（`.tmp` + `replace`），写前留 `.bak`；
- 只解析朴素行 `^\s*export\s+(RB_[A-Z0-9_]+)=(.*)$`。某个键以其他形式出现
  （命令替换、条件赋值）或**出现多次**，标 `editable=False`、拒绝写入、页面说明
  ——shell 是后者生效，猜改哪一行会静默失效；
- **文件不存在 → 报错并指向 `x1pro_master.sh`**，不创建文件、不碰
  `~/.profile`/`~/.bashrc`（那是部署脚本的职责）。

## 3. 页面

单页，深色卡片，沿用 `scheduler/static/control.html` /
`policy_manager/static/manager.html` 的风格。页面每 1s 读取 Launcher 的内存快照，
只用于显示启动进度，**不会触发服务探活**。常规区域不出现 `RB_*`
变量名与 ssh/tmux 命令行；变量名、命令、日志路径放页尾「高级」折叠区。

```
┌──────────────────────────────────────────────────────────────────────┐
│ ● 机器人启动器        [刷新状态] [操作界面 ⧉] [模型管理 ⧉]         │
├──────────────────────────────────────────────────────────────────────┤
│  系统未启动                                        [ ▶ 一键启动 ]     │
│  ○ 主臂    本机                          未启动          [启动][日志] │
│  ○ 从臂    xr@192.168.31.174             未启动          [启动][日志] │
│  ○ 调度    本机                          未启动          [启动][日志] │
│  ◇ 推理    ws://192.168.31.51:8946   ● 可用 · table_clean_…/39999     │
│                                          （由「模型管理」启动）        │
├──────────────────────────────────────────────────────────────────────┤
│  现场设置                                        [ 保存 ]             │
│   从臂机       [ xr@192.168.31.174    ]  ● 已授权 · 可连通  [测试]    │
│   推理服务     [ ws://192.168.31.51:8946 ]  ● 可用          [测试]    │
│  机器人初始状态                              [ 保存配置 ]              │
│   ☑ 一键启动时应用  腰高 [0.40]m  yaw [0.00]rad  pitch [0.30]rad       │
├──────────────────────────────────────────────────────────────────────┤
│  ▸ 高级：变量与命令 · 会话名 · 日志路径 · 启动器日志                  │
└──────────────────────────────────────────────────────────────────────┘
```

服务是**固定三槽位**，未启动也占位显示（与 policy manager 的动态实例列表不同），
因此有 `idle` 态。运行中：卡片显示端口与已运行时长，大按钮变
[▶ 打开操作界面]，顶部为[■ 全部停止]，每张卡片有[停止][重启][日志]。

失败态（原始输出取自 tmux pane，默认展开 40 行，可展到 200 行、可复制）：

```
│  ✕ 启动失败：从臂 server 已退出                       [ 重试 ]        │
│  ● 主臂    本机 :9948                 运行 12s     [停止][重启][日志] │
│  ✕ 从臂    xr@192.168.31.174          进程已退出（rb_robot 会话）     │
│      ┌───────────────────────────────────────────────────────────┐    │
│      │ … Stream worker: connecting to x2://127.0.0.1:50051       │    │
│      │ Traceback (most recent call last):                        │    │
│      │   File ".../stream_worker.py", line 110, in …             │    │
│      │     robot.system.set_work_mode(...)                       │    │
│      │ <SDK 报出的拒绝原因>                                       │    │
│      │ …                                                         │    │
│      │ RuntimeError: Stream worker did not become ready within 30s│   │
│      │ [process exited — press Enter to close the session]       │    │
│      └──────────────────── 展开全部 200 行 · 复制 · 日志路径 ────┘    │
│  ○ 调度    本机                       未启动（等从臂）                │
```

## 4. 流程

### 4.1 接入从臂机

填 `用户名@IP` → [测试]：

| 结果 | 显示 | 动作 |
|------|------|------|
| 免密可用 | ● 已授权 · 可连通 | — |
| 需要密码 | ⚠ 需要授权 | [授权] → 输一次该机器的登录密码 |
| 连不上 | ✕ 连不上 | 提示检查开机与网络，[重试] |
| 主机密钥变了 | ⚠ 这个 IP 换过机器 | [清除旧记录并重试] = `ssh-keygen -R` |

[授权]：确保 `~/.ssh/id_rb_launcher` 存在 →
`ssh-copy-id -i ~/.ssh/id_rb_launcher.pub -o StrictHostKeyChecking=accept-new <target>`，
用 stdlib `pty` 在 `password:` 提示处写入密码。密码不落盘、不进日志、不进 status。

**本机也要授权自己**（`$(whoami)@127.0.0.1`）——主臂 server 与 scheduler 走同一套
ssh + tmux 路径（§5.2）。由 `launcher.sh` 部署时自动完成（本机 copy-id 无需密码）。

**不管理 `~/.ssh/config`**：目标字符串原样交给 ssh（写别名照样能用）。

**启动器的密钥是独立的一把**：`~/.ssh/id_rb_launcher`
（`ssh-keygen -t ed25519 -N '' -C rb-launcher@<hostname>`），
**永不读写 `~/.ssh/id_ed25519`**（现场遇到过"私钥在、公钥不在"的机器，那是机器
主人的密钥）。存在则复用；私钥在公钥缺 → `ssh-keygen -y -f` 反推
（带 `</dev/null` + 超时）。路径定死。

### 4.2 一键启动

1. 校验设置（地址格式、键可编辑）；
2. 探活推理服务（`get_metadata`）。**不可用即停在此步**，提示到[模型管理]部署模型
   （scheduler 构造时就硬连 policy，连不上直接退出）；
3. 若启用初始姿态，通过 SSH 在从臂机运行一次性 SDK 命令，等待腰部和头部到位；
   此时从臂服务必须未启动，否则拒绝并提示先全部停止；
4. 并行启动主臂与从臂，各自等就绪，超时 30s；
5. 启动 scheduler，等 8088 可连通，超时 30s；
6. 显示[打开操作界面]。

**已在跑的服务直接跳过**（不重启它，scheduler 直接连就行）。失败即停在该步，
**不回滚**；[重试]同样跳过已 running 的。**停止是反序**：scheduler → 主臂/从臂。

### 4.3 改设置

失焦即校验；[保存]写盘；若有服务在跑，出常驻横幅"设置已保存，[重启系统]后生效"，
不自动重启。

### 4.4 启动失败

不自动拉起。卡片变红，展示 tmux pane 里的原始输出，停留直到用户[重启]或[关闭]
（关闭 = `tmux kill-session`）。

`_tmux_run.sh` 在命令退出后**让 pane 停留**（`[process exited — press Enter …]`），
所以失败输出天然保留在会话里，抓 pane 就拿得到，启动器不用自己缓存。
**页面上看到的与工程师 tmux attach 进去看到的是同一屏。**

尾部行数定成 40/200 而不是"最后 5 行"，是因为有用的行常在输出中间。例：机器人
不在空闲模式时，`stream_worker.py:110` 与 `exec_worker.py:96` 都会在
`set_work_mode(SDK)` 上被拒、抛异常死掉；主进程**先等 stream 再等 exec**
（`x1pro/controller.py:152-155`，各 30s，串行最坏 60s），最终抛出的是毫无信息量的
`RuntimeError: Stream worker did not become ready within 30s`。真正的原因是第 1 秒
worker 打出的 traceback，在输出中间。且 worker 的未捕获异常 traceback 由
multiprocessing 直接打 stderr、**不经 logging**，所以它只在 pane 里，
不在 `logs/robot_server-stream_worker/*.log` 里。

## 5. 实现

### 5.1 模块

新包 `robot_bridge/launcher/`，入口 `scripts/run_launcher.py`：

```
launcher/
  server.py       # HTTP+WS 控制面 + handle_ 命令面
  services.py    # 三个服务的描述符（会话名、启动脚本、就绪端口）
  session.py     # tmux 会话：状态、启动、停止、重启、抓 pane
  settings.py    # ~/.robot_bridge_env.sh 解析与逐键 upsert
  ssh.py         # ssh 选项、连通性分类、keygen / copy-id / keygen -R
  probe.py       # TCP 可连通；policy 的 get_metadata
  robot_pose.py  # SSH 到从臂，在服务启动前应用初始姿态
  preflight.py   # 部署体检（纯函数，§7.2）
  static/launcher.html
```

运行环境：主臂机的 `RB_PY`，依赖仅 `websockets`/`yaml`。线程 + 锁，不引入 asyncio。

### 5.2 服务托管：复用 `run_*.sh` + tmux

| 服务 | 会话 | 启动脚本 | ssh 目标 |
|------|------|---------|---------|
| 主臂 | `rb_master` | `run_x1pro_master_server.sh` | `RB_MASTER_SSH` = `$(whoami)@127.0.0.1` |
| 从臂 | `rb_robot` | `run_x1pro_server.sh` | `RB_ROBOT_SSH`（设置项） |
| 调度 | `rb_scheduler` | `run_scheduler.sh configs/scheduler/openpi_takeover.yaml` | `RB_SCHEDULER_SSH` = `$(whoami)@127.0.0.1` |

**启动器不自己拼服务命令，直接调这三个脚本**（在
`scripts/remote_server/` 下），把解析出的值作为环境变量传进去
（`RB_ROBOT_SSH`、`RB_MASTER_SSH`、`RB_SCHEDULER_SSH`、`RB_POLICY_URL`、
`RB_ROBOT_URL`、`RB_MASTER_URL`、`RB_CONTROL_PORT=8088`）。服务命令定义只有一份，
启动器路径与手工路径逐字相同。

**本机两个服务也走 ssh 到自己**，不做"本机直接跑"的分支：三个服务一套代码路径。
主臂机上 sshd 必然在跑（部署脚本就是 ssh 进去的）。

既有脚本要加三处，**未设时行为完全不变**：

1. **`_tmux_run.sh` 的 detached 分支**（`RB_TMUX_DETACHED=1`）。现状的两个分支都
   **永不返回**：会话存在时 `exec tmux attach`、不存在时前台 `tmux new-session`，
   都是交互式阻塞；启动器是 daemon，调用必须立刻拿到退出码。

   | `RB_TMUX_DETACHED` | 会话存在 | 会话不存在 |
   |--------------------|---------|-----------|
   | 未设（手工路径，现状） | `exec tmux attach` | `tmux new-session`（前台） |
   | `=1`（启动器） | 打印 already running，exit 0 | `tmux new-session -d`，exit 0 |

2. **`run_*.sh` 认 `RB_SSH_OPTS`**：那三个脚本是裸 `ssh -t`，不带 `-i`，
   否则启动器的密钥根本用不上。
3. **`run_*.sh` 把 `RB_TMUX_DETACHED` 写进远端命令**
   （`… && export RB_TMUX_DETACHED=${RB_TMUX_DETACHED:-}; exec bash _tmux_run.sh …`）
   ——**ssh 不转发环境变量**，只在本地 export 的话远端看不到，会走 attach 分支报
   `open terminal failed: not a terminal`（真机踩过）。同时 `-t` 改成只在 stdin 是
   tty 时才加，免掉一句 `Pseudo-terminal will not be allocated` 的噪音。

ssh 选项（`ssh.py` 一处定义）：

```
-i ~/.ssh/id_rb_launcher -o IdentitiesOnly=yes
-o BatchMode=yes -o StrictHostKeyChecking=accept-new
-o ConnectTimeout=5 -o ServerAliveInterval=5 -o ServerAliveCountMax=3
```

`ssh-copy-id` 那次去掉 `BatchMode`（它就是要交互输密码），**并且去掉 `-i`**——
它自己用 `-i` 指定要安装的公钥，传两个会报
`-i option must not be specified more than once`（真机踩过）。

`IdentitiesOnly=yes` 让 ssh 不把 agent 里的每把密钥都递上去（会撞 `MaxAuthTries`，
报成莫名的 "Too many authentication failures"）。它**不排除默认身份文件**
（`~/.ssh/id_ed25519` 等仍是候选，实测如此），所以开发者机器上本来能免密的目标不会
因此变得连不上。真正保证[测试]与启动服务一致的是**两者共用同一组选项**。

### 5.3 状态与动作

启动器没有子进程，状态从两个可观测量推出：

| 会话 | 监听端口 | 状态 |
|------|------|------|
| 不存在 | — | `idle` |
| 存在 | `ss -ltn` 中存在 | `running` |
| 存在 | 不通，pane 含 `[process exited` | `error`（pane 内容即原始输出） |
| 存在 | 不通，无该标记 | `starting`（超 30s 判 `error`） |

**就绪 = 目标机内核监听表里存在端口**：三个 server 都是先把控制器/调度器构造完再
`serve_forever`，端口监听即可服务。scheduler 尤其成立——三个 `WebSocketClient` 在
`SchedulerBase.__init__` 里就 eager connect（`base.py:119-120`、
`openpi_takeover.py:114`），控制端口在 `run()` → `_startup()` 里才 bind
（`base.py:522`），所以 8088 一开就意味着 policy/robot/master 都已连上。

**查询时机**：Launcher 启动时取一次快照；一键启动期间每 1s 查询到服务就绪；
启动完成后不再常驻探活。操作者点[刷新状态]、启动/停止/重启服务时再查询。
每台机器用一次 SSH 同时运行 `tmux list-sessions` 和 `ss -H -ltn`，主臂与 scheduler
共用一份结果。`ss` 只读取内核监听表，不建立 TCP/WebSocket 连接，因此不会在服务
日志中产生 `connection closed`。推理服务不在这些 tmux 会话里，只在[测试]或一键
启动时建立一次正常 WebSocket 连接并调用 `get_metadata`。

| 动作 | 实现 |
|------|------|
| 启动 | `RB_TMUX_DETACHED=1 <env…> bash run_*.sh` |
| 停止 | `tmux send-keys -t <s> C-c`（与手工 Ctrl-C 同一清理路径）→ **等 pane 打出 `[process exited`，最多 180s** → `tmux kill-session` |
| 重启 | 停止 + 启动 |
| 关闭红卡 | `tmux kill-session -t <s>` |
| 日志 | `tmux capture-pane -p -S -200 -t <s>` |

不做 `ssh <host> pkill`。

**收尾完成的信号是 pane 里的 `[process exited`，不是端口关掉**（真机上验过两次）：
`WebSocketServer.serve_forever` 自己 catch 了 `KeyboardInterrupt` 并**立刻**关监听端口
（`transport/websocket.py`），而 `controller.shutdown()`——停录制（往 recorder 容器发
SIGINT）、把 episode 打成 tar——是之后才在 `run_robot_server.py` 的 `finally` 里跑的。
按端口判会在 ~1s 就以为停完了，然后 kill-session 把收尾拦腰砍断；最坏情况砍在
"给容器发 SIGINT"之前，那个 `ros2 bag record` 就再也没人停，一直写到磁盘满。

判据是 `_tmux_run.sh` 在命令返回后打的那行标记，等最多 180s（健康停止实测 ~4s，
其中大头是打包）。验证脚本 `scripts/tests/launcher/stop_check.py`：录制中点[停止]，
断言日志里出现 `X1ProController shut down`（它在打包**之后**才打印）。

顺带一条给操作者的事实：**没停录制就点[全部停止]是安全的**——robot server 自己
会在收尾里停掉录制并打包，不需要页面去管这件任务语义。

**日志**：启动器自己写 `logs/launcher/`（`configure_logging` 按入口脚本名推导）。
服务日志不经启动器——它们各自写 `logs/<角色>/`（从臂机与主臂机上都是
`logs/robot_server/`，worker 子进程 `logs/robot_server-{stream,exec}_worker/`、
主臂是 `robot_server-master_stream_worker`）。「高级」区列出这些路径。

### 5.4 控制面协议

单端口，HTTP GET 发静态页，WS JSON 帧，`handle_` 前缀方法即全部命令面
（沿用 `policy_manager/server.py:99-104` 的反射派发；`scheduler/control.py:56-81`
是 `if cmd == …` 链，不是这个形状）。

```jsonc
{"cmd": "status"}
// → {"status":"ok","state":{
//      "services": [{"name":"master","state":"running","session":"rb_master",
//                    "since":…,"location":"local"|"xr@…","port":9948,
//                    "pane_tail":[…]}, …],
//      "policy": {"url":…,"reachable":true,"model":…,"metadata":{…},"checked_at":…},
//      "settings": {"robot_ssh":{"value":…,"editable":true},
//                   "policy_url":{…}},
//      "ssh": {"robot":{"status":"ok"|"auth_required"|"unreachable"
//                       |"host_key_changed","message":…,"checked_at":…}},
//      "system": "idle"|"starting"|"running"|"error",
//      "pending_restart": true, "now": …}}

{"cmd": "start_service",   "name": "master"|"robot"|"scheduler"}
{"cmd": "stop_service",    "name": …}
{"cmd": "restart_service", "name": …}
{"cmd": "kill_session",    "name": …}      // 关闭红卡
{"cmd": "start_all"}                        // §4.2，异步，进度在 status 里
{"cmd": "stop_all"}                         // 反序
{"cmd": "save_settings", "values": {"robot_ssh":…, "policy_url":…}}
{"cmd": "test_ssh",        "name": "robot"}
{"cmd": "authorize_ssh",   "name": "robot", "password": "…"}
{"cmd": "forget_host_key", "name": "robot"}
{"cmd": "test_policy"}
{"cmd": "get_log", "target": "launcher"|"master"|"robot"|"scheduler", "lines": 200}
```

互斥规则在启动器侧强制，UI 按钮禁用只是提示：某服务 `starting`/`stopping` 中拒绝
对它的 start/stop/restart；`start_all` 进行中拒绝重复；`save_settings` 不受服务
状态限制，只置 `pending_restart`；不可编辑的键出现在 `save_settings` 里则拒绝。
无鉴权（内网假设，同 scheduler 控制台）。

## 6. 端口与参数

定死不给参数：从臂 9946、主臂 9948、操作界面 8088、scheduler 配置
`configs/scheduler/openpi_takeover.yaml`、ssh 密钥路径、tmux 会话名。

- **从臂端口定死 9946**：从臂 server 的监听端口来自**从臂机自己**的
  `RB_ROBOT_PORT`（`scripts/run_robot_server.py` 的 `--port` 默认值，
  `run_x1pro_server.sh` 不传端口）。启动器改主臂机上的 URL 端口对从臂机毫无作用，
  做成输入框就是个假开关。要换端口只能去跑从臂机的部署脚本。
- **操作界面 8088**：`--control-port 8088` 直接进命令。注意 `run_scheduler.py` 的
  `--control-port` 代码默认是 **0（关闭）**，8088 只是 `ControlServer` 类默认与
  `run_scheduler.sh` 的 `${RB_CONTROL_PORT:-8088}`。

新增环境变量只有一个：`RB_LAUNCHER_PORT`（机器级，默认 8200）。

`configs/launcher.yaml` 只放**就绪超时 30s**（先例：policy manager 的
`probe_timeout_s`）。服务状态没有常驻探活间隔；停止宽限期与启动等待间隔在代码中
固定。

## 7. 部署

### 7.1 `scripts/deployment/launcher.sh`

与 `x1pro.sh` / `x1pro_master.sh` 同形状：本机执行、ssh 到目标、幂等。

```bash
bash scripts/deployment/launcher.sh <master-ssh>              # 装/升级 + 开机自启
bash scripts/deployment/launcher.sh --check <master-ssh>      # 只体检
bash scripts/deployment/launcher.sh --force <master-ssh>      # 明知有冲突自启，继续
bash scripts/deployment/launcher.sh --uninstall <master-ssh>
bash scripts/deployment/launcher.sh --port 8201 <master-ssh>
```

只装启动器与自启，不装仓库/venv/SDK。前置三项，不满足则报错指向 `x1pro_master.sh`：

- 仓库存在；
- **实际会用的那个 python 可执行**——即 `${RB_PY:-~/Projects/sdk_robot/.venv/bin/python}`，
  与 unit 和 `run_*.sh` 用同一个兜底。查"RB_PY 设没设"是问错了问题：现场有机器
  就没设，靠的正是这个默认值；
- `~/.robot_bridge_env.sh` 里 **`RB_ROBOT_PORT` == 9948**（两个部署脚本写同名键、
  值不同——`x1pro.sh` 写 9946、`x1pro_master.sh` 写 9948，只查"存在"分不出跑的是哪个）。

七步：

1. 体检（§7.2），有冲突自启则停；
2. 生成/复用 `~/.ssh/id_rb_launcher`，并给本机自己授权；
3. 写 `~/.config/systemd/user/rb-launcher.service`；
4. `systemctl --user daemon-reload`；
5. `loginctl enable-linger $USER`（权限不够时用与其他部署脚本相同的 sudo 兜底）；
6. `systemctl --user enable rb-launcher` + **`restart`**——不用 `enable --now`，
   它对已在跑的旧 unit 不会重读新的 `ExecStart`；
7. 验证（§7.3）。

**重装不影响正在跑的服务**——它们在 tmux 会话里，不在 unit 的 control group 里。

脚本开头补 bus 兜底，否则非交互 ssh 下 `systemctl --user` 会以
`Failed to connect to bus` 失败（新增；policy manager 现状是手工 `cp` +
`enable --now`，没有部署脚本可参照）：

```bash
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
```

**不写 `RB_LAUNCHER_PORT`**（代码默认 8200），只有显式 `--port` 时才写。

`scripts/deployment/rb-launcher.service`（形状与 `rb-policy-manager.service` 逐项
一致，`RB_PY` 默认值换成主臂机的 sdk_robot venv）：

```ini
[Unit]
Description=robot-bridge launcher
After=network-online.target

[Service]
Type=simple
WorkingDirectory=%h/Projects/robot-bridge
ExecStart=/bin/bash -lc 'exec "${RB_PY:-$HOME/Projects/sdk_robot/.venv/bin/python}" scripts/run_launcher.py --config configs/launcher.yaml'
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
```

`Restart=on-failure` 保留：启动器崩溃重启不牵连服务，重启后从 tmux 会话重新发现状态。

### 7.2 残留状态

靠查现场判定，不写 `~/.robot_bridge_deploy.json` 之类的清单。检测在
`launcher/preflight.py`（纯函数 + `__main__`，用
`"$RB_PY" -m robot_bridge.launcher.preflight` 在目标机上跑），可喂 fixture 测试。

**判据只有一条：拦"别人的东西"，自己上一次装的一律当正常升级。** 这个脚本既装
新机器也升级老机器（代码升级就是重跑它），所以 unit 已存在、linger 已开、
`rb_*` 会话在跑、**8200 被启动器自己占着**，全都只报告不拦——拦住一台正常运行的
机器去升级它自己是没道理的（真机上就这么拦过一次）。

| 残留物 | 怎么查 | 怎么处理 |
|--------|--------|---------|
| 上次装的 unit | `~/.config/systemd/user/rb-launcher.service` | 覆盖 + restart（正常路径） |
| linger 已开 | `loginctl show-user -p Linger` | 无操作 |
| 正在跑的 `rb_*` 会话 | `tmux ls` | 只报告——重装不影响，启动器起来后接管 |
| 改了名字的自启 unit | 扫 `~/.config/systemd/user/*.service` 与 `/etc/systemd/system/*.service` 里 `ExecStart` 含 `run_launcher.py` 的（排除正规那一个） | 拒绝（exit 11）：两个自启抢同一端口，第二个 bind 失败 |
| 其他自启旁路 | `~/.config/autostart/*.desktop`、`crontab -l` 的 `@reboot`、`/etc/rc.local`、`~/.bashrc`/`~/.profile` 里含 `run_launcher.py` 的行 | 同上 |
| 端口被启动器自己占着 | `ss -ltnp` 的 pid == unit 的 `MainPID` | 只报告——正常升级路径 |
| 端口被手工起的启动器占着 | pid 的 cmdline 含 `run_launcher.py`，但不是 unit 的 | 拒绝（exit 11）：systemd 那份会 bind 失败 |
| 端口被别的进程监听 | `ss -ltnp`，按本次生效端口查 | 拒绝（exit 11） |

退出码：0 干净 / 1 前置缺失 / 11 有冲突自启或端口被占。

`--force` 只表示"我知道有冲突自启，继续装"，**不删任何第三方自启项**——
把文件路径与行号打出来，人去删。

`--uninstall`：`systemctl --user disable --now rb-launcher` → 删 unit →
`daemon-reload`。不动设置文件、仓库、密钥、tmux 会话。

### 7.3 验证

装完当场检查三项，任一不过则非零退出：

| 检查 | 命令 |
|------|------|
| unit 已启用 | `systemctl --user is-enabled rb-launcher` → `enabled` |
| linger 已开 | `loginctl show-user $USER -p Linger` → `Linger=yes` |
| 页面能开 | `curl -sf -m 5 http://127.0.0.1:<port>/ \| grep -q '<title'` |

这三项不等于真重启过一次；自启的真验证在 `scripts/tests/launcher/` 里 reboot 一次。
通过后打印页面 URL（目标机 IP）与"下一步：在页面上给从臂机授权"。

### 7.4 与 `x1pro_master.sh` 的关系

`x1pro_master.sh` 末尾调用 `bash scripts/deployment/launcher.sh "${host}"`。
新机器一条命令；升级启动器单跑 `launcher.sh`（第 6 步的 `restart` 让新代码生效，
不打断正在跑的服务）。`launcher.sh` 不碰网络，不需要 `--proxy`。

## 8. 测试与计划

`tests/launcher/`（pytest，无真机）：

- **settings**：其余行逐字节不变；带引号/空格的值；不可解析形式与重复键标
  `editable=False` 且拒写；只按键名定位（键在文件中间/末尾各一个的 fixture）；
  原子写 + `.bak`；**文件不存在 → 抛错且不创建任何文件、不碰 `~/.profile`**。
- **session**：假 `tmux`/`ssh`（PATH 注入）验证一次 SSH 解析会话 + IPv4/IPv6 监听
  端口、不连接业务端口，以及状态表四种组合；
  停止阶梯（C-c 后端口不释放 → 升级到 `kill-session`）；会话已存在时启动是 no-op。
- **`_tmux_run.sh` 的 detached 分支**（bash + 真 tmux）：未设变量时行为与现状一致；
  `=1` 且会话存在 → exit 0 且不 attach；不存在 → 创建 detached 会话并 exit 0。
- **pane 抓取**：假 tmux 返回含 traceback 与 `[process exited` 的多行文本 →
  判 `error`，尾部**包含中间那几行**而不只是最后一行。
- **ssh**：命令构造含 `-i`/`IdentitiesOnly`/`BatchMode`/`accept-new`/`ServerAlive*`；
  stderr fixture 验证四种分类；**断言密码不出现在任何日志与 status 里**。
- **密钥**（临时 `HOME`）：不存在 → 生成；已存在 → 内容与 mtime 不变；
  私钥在公钥缺 → 反推出匹配的公钥；**预置只有私钥的 `id_ed25519` → 断言全程一个
  字节没动**。
- **编排**：`start_all` 顺序、推理不可用即停、已 running 的被跳过、失败即停不回滚、
  `stop_all` 反序。
- **preflight**：每类残留物的识别（改名 unit、`.desktop`、`@reboot`、`.bashrc` 行、
  正规 unit 不被误报、`rb_*` 会话只报告不拦）与退出码。
- **server**：WS 打全部命令，验证互斥规则与 status 形状；断言 Launcher 启动只取
  一次快照、不创建常驻 poller，普通 `status` 只读缓存，[刷新状态]才查询现场。

`scripts/tests/launcher/ui_check.py`（无头 chromium 驱真页面，非破坏性）：
页面逻辑 pytest 测不到，而它恰恰最容易错——**"改完点一下别处，未保存的输入被 1s
轮询覆盖回去"就是这么漏出去的**。覆盖：轮询不许冲掉未保存的输入 + 未保存标记、
非法输入当场报错且不冲掉输入、授权弹框（password 类型、关掉清空）、失败卡片
（红卡、默认 40 行、展开全部、[重试][关闭]）、编排进度与待重启横幅、JS 报错。
改完 `launcher.html` 跑一次。

`scripts/tests/launcher/`（真实环境，人眼）：授权 → 改设置 → 一键启动 →
打开操作界面 → 全部停止；**故意把机器人留在数采模式启动一次**，核对卡片上能否
直接看到 SDK 那段 traceback（与 tmux attach 进去看到的对比）；手工用
`run_x1pro_server.sh` 起从臂后打开页面，验证被识别为 running 且可停止；
重启启动器 unit，验证三个服务不受影响；**reboot 一次**验证自启。

实现计划：

| 阶段 | 内容 |
|------|------|
| 1 | `settings.py` + `ssh.py` + 单测 |
| 2 | `_tmux_run.sh` detached 分支 + `session.py` + `services.py` + 单测 |
| 3 | `server.py` 命令面 + 编排 + `probe.py` + 单测 |
| 4 | `static/launcher.html` |
| 5 | `scripts/run_launcher.py`、`configs/launcher.yaml`、`rb-launcher.service`、`preflight.py`、`scripts/deployment/launcher.sh`、`x1pro_master.sh` 末尾调用 |
| 6 | 真机验证；文档：本文拆成 `launcher-ux.md` + `launcher.md` + `reference/launcher-api.md`，`docs/README.md` 补索引；`development.md` 补 `RB_LAUNCHER_PORT`（主臂机，默认 8200）与"主臂机接管场景的日常入口改为启动器页面"（`x1pro_takeover.sh` **保留**作开发者兜底） |
| 7（可选） | 抽 HTTP+WS 底座到 `robot_bridge/utils/webui.py`，三处共用 |

阶段 7 放最后：三份实现都在手上再抽，才不会按想象定签名（conventions §6）。
且"只搬运不改行为"做不到——`scheduler/control.py:88-99` 的 `_ws_handler` 在
`json.loads` 抛错时会 `UnboundLocalError`（缺 `request = None`，
`policy_manager/server.py:365` 已修），抽取时必须在这一点上选边。

## 9. 非目标与遗留

非目标：启动/管理 policy server；自主模式（`x1pro.sh` 三件套）；崩溃自动拉起；
代码同步与升级；管理 `~/.ssh/config`；错误诊断与原因推断；纯遥操（不跑模型）采集；
鉴权（`authorize_ssh` 会在内网明文 WS 上传一次登录密码；`id_rb_launcher` 无口令，
信任级别等于主臂机本身）。

遗留（等触发条件）：

- **会话名固定为 `rb_master`/`rb_robot`/`rb_scheduler`**，别的名字启动器认不出。
- 启动器依赖 `_tmux_run.sh` 的参数契约，改那个脚本要一起改。
- **"机器人不在空闲模式"要不要预检**。若这条占了失败的大多数，可在一键启动前查
  一次模式直接拦住（查询话题与模式枚举见
  [ros2-interface.md](../reference/ros2-interface.md)）。三个前提：非交互 ssh 里
  拿不拿得到 ROS2 环境；"哪些模式能切 SDK"目前只有一个样本；**且必须经 controller
  的 `handle_` 命令面拿模式，启动器绝不自己碰 ROS2**（否则硬件细节外泄，
  违反 conventions §2）。
- **多台从臂**会让"从臂"从固定槽位变回动态列表。
