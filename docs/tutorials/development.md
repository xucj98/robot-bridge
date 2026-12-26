# 开发指南

面向开发者：如何在本地改代码、同步部署到机器、配置环境变量、跑测试。首次部署机器见
[quick-start.md](quick-start.md)；设计原则与规范见
[conventions.md](../design/conventions.md)。

## 开发模式：本地是唯一事实源

两个前提决定了开发方式：

1. **部署机器上的代码不可靠、不稳定**——可能多人共用同一台机器开发，
   任何人的一次 push_code 都会覆盖远端；远端的改动随时会丢。
2. **部署目标随时切换**——机器人有多套（G1、G2、H1…），今天在这套上调，
   明天可能换另一套。

因此：**在本地维护一份 robot-bridge 仓库**（Windows 用 WSL2），代码修改、
git 提交都只在本地进行；远端机器只是部署目标，需要时用 push_code.sh 把本地
代码推过去。永远不要在部署机器上直接改代码——改了也会被下一次同步冲掉。

切换机器人套系 = 切换本机的一组 `RB_*_SSH` / `RB_*_URL` 环境变量（见下文
环境变量参考）。建议把每套机器的变量写成独立的 env 文件（如
`~/.rb_env_g1.sh`、`~/.rb_env_h1.sh`），切换时 source 对应文件，
然后 `push_code.sh auto` 即可把代码部署到当前这套的所有机器。

## 代码同步

改完代码不要手写 rsync/scp，用同步脚本：

```bash
bash scripts/utils/push_code.sh auto          # 推到所有 RB_*_SSH 机器（去重，连不上的跳过）
bash scripts/utils/push_code.sh <ssh-host>    # 只推一台
bash scripts/utils/push_code.sh -n auto       # dry-run 预览
```

`auto` 读取本机的 `RB_POLICY_SSH` / `RB_ROBOT_SSH` / `RB_MASTER_SSH` /
`RB_SCHEDULER_SSH`。同步是覆盖式的——远端的本地改动会被冲掉。

## 环境变量参考

**本机**（发起部署/同步/e2e 的机器）：

| 变量 | 作用 |
|------|------|
| `RB_POLICY_SSH` / `RB_ROBOT_SSH` / `RB_MASTER_SSH` / `RB_SCHEDULER_SSH` | 各服务机器的 ssh target（run_*.sh 和 push_code.sh auto 用） |
| `RB_POLICY_URL` / `RB_ROBOT_URL` / `RB_MASTER_URL` | scheduler 连接地址（`ws://ip:port`，在本机展开后传给远端 scheduler） |
| `RB_DEPLOY_PROXY`（或 `ALL_PROXY`） | 部署脚本 `--proxy` 用的 SOCKS 代理 |

**各机器**（写在 `~/.robot_bridge_env.sh`，由 `.bashrc`/`.profile` source；
部署脚本自动写入基础项）：

| 变量 | 哪台机器 | 作用 |
|------|---------|------|
| `RB_REPO` | 所有 | 仓库路径（默认 `~/Projects/robot-bridge`） |
| `RB_PY` | 所有 | python 解释器——**每台机器只有这一个**，robot/master 机 = sdk_robot venv，policy 机 = openpi venv。不按角色发明 RB_XXX_PY |
| `RB_ROBOT_PORT` | robot / master | 本机 robot server 端口（从臂 9946，主臂 9948；master 也是 robot，共用这个变量）。UDP 监听 = TCP+1 |
| `RB_X1PRO_SDK_URL` / `RB_X1PRO_MASTER_SDK_URL` | robot / master | x2robot SDK 地址（注入 config 的 `params.sdk_url`） |
| `RB_X1_CONTAINER` / `RB_X1_REPO` | robot（X1） | X1 的 docker 容器名（默认 `turtle2_release`）/ 仓库在容器内的路径（默认 `~/diversity/robot-bridge`），见 [x1.md](x1.md) |
| `RB_POLICY_PORT` | policy | policy server 端口（部署约定 8946）；多实例时是**端口基准**，后续实例用 8947、8948… |
| `RB_OPENPI_POLICY_DIR` | policy | checkpoint 目录（注入 `params.policy_dir`）。手工路径用；经 policy manager 部署时不需要 |
| `RB_OPENPI_POLICY_CONFIG` | policy | 仅老 checkpoint（无 metadata/）需要 |
| `RB_POLICY_GPU` | policy | 选卡（默认 0，进 CUDA_VISIBLE_DEVICES） |
| `RB_POLICY_MANAGER_PORT` | policy | policy manager 页面/API 端口（默认 8100） |
| `RB_OPENPI_CKPT_ROOT` | policy | 本地模型库根目录（缺省取 `configs/policy_manager.yaml`） |
| `RB_X2ROBOT_OFFLINE_DATASET_DIR` | 跑离线评测的机器 | 离线数据集目录 |
| `RB_CONTROL_PORT` | scheduler 机 | 控制 UI 端口（run_scheduler.sh 缺省 8088） |
| `RB_LOG_LEVEL` / `RB_ROOT_LOG_LEVEL` | 所有 | 本项目日志级别 / 其他库日志级别（默认都 INFO；调试时 `RB_LOG_LEVEL=DEBUG` 只放开我们自己的日志） |

## 远端服务与 tmux

`scripts/remote_server/run_*.sh` 在本机执行，ssh 到目标机器、把服务跑在远端
tmux 会话里（rb_policy / rb_robot / rb_master / rb_scheduler /
rb_policy_manager）：

- ssh 断链不杀服务；**重跑同一脚本 = reattach** 看实时日志；
- Ctrl-B d 脱离（服务继续跑）；Ctrl-C 停止（pane 停留显示退出信息，回车关闭）；
- pane 内用 `bash -lc` 重新加载 `~/.profile`——改了远端环境变量后重启服务即生效，
  不受 tmux server 驻留旧环境影响；
- 改了代码后：push_code 同步 → 各服务 Ctrl-C 停掉 → 重跑 run 脚本。
  **只 attach 不重启的话跑的还是旧代码。**

不进机房看日志：scheduler 控制 UI（`http://<scheduler>:8088/`）的调试面板可以
看四路服务日志（各 server 的 `get_log` 环形缓冲）。

### 日志落盘

tmux scrollback 和 `get_log` 环形缓冲都只活到进程/会话结束，**事后查崩溃要看
落盘日志**。每个进程（scheduler、各 server、robot server 的 worker 子进程）
启动时在 `<repo>/logs/<角色>/` 下开一个**属于这一次运行**的文件：

```
logs/scheduler/20260730-134700-12345.log     # <启动时间>-<pid>
logs/scheduler/latest.log -> ...             # 指向本次运行，方便 tail -f
logs/robot_server/…
logs/robot_server-stream_worker/…            # worker 子进程各自一份
```

一次运行一个文件（不是按角色共用一个）：同一台机器上会有多个进程同时写
（多实例 policy server、robot server 的 worker），共用文件轮转会丢行；而查
"15:01 崩的那次"时，一次运行对应一个文件最省事。

**目录、轮转、保留期都是定死的行为，没有对应的环境变量**（§1：没有必要不加
参数）：单个文件超过 32MB 轮转、保留 3 份，14 天前的文件在进程启动时清理。

## 测试

`tests/`（pytest 自动断言）与 `scripts/tests/`（人工验证脚本）、
`scripts/launch/`（日常启动入口）的边界见
[conventions.md](../design/conventions.md)。

单元/集成测试（本地，不需要机器人和 GPU）：

```bash
uv venv --python 3.12
uv pip install -e . pytest
.venv/bin/python -m pytest tests/ -q
```

这三条命令会在 robot-bridge 自己的虚拟环境中安装测试依赖，不需要机器人 SDK 或 openpi。

端到端脚本按依赖分级（都在 tmux 里拉起整套服务，Ctrl-C 各 pane 停止）：

| 脚本 | 依赖 | 用途 |
|------|------|------|
| `scripts/tests/local/test_mock_e2e.sh` | 无 | mock 三件套冒烟 |
| `scripts/tests/openpi/test_pi0_mock_e2e.sh` | openpi 环境 | 真模型 + mock robot |
| `scripts/tests/openpi/test_pi0_offline_e2e.sh` | openpi + 数据集 | 数据集回放评测（见 [policy-server.md](policy-server.md)） |

`scripts/tests/x1pro/` 下另有单服务的模块级测试脚本（sync/async/master）。

真机整套系统的**日常启动入口**在 `scripts/launch/`（不是测试）：

```bash
bash scripts/launch/x1pro.sh            # 自主运行（policy/从臂/scheduler）
bash scripts/launch/x1pro_takeover.sh   # 接管（+主臂，控制 UI）
```

改动合入前：跑 pytest；动了推理链路的话跑一次离线评测对比指标；动了
teleop/接管的话上真机验证。
