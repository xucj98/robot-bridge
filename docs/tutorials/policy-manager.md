# Policy Manager 部署与使用

> 与代码同步维护；最后核对：2026-07-29（训练服务器动态增删）。

Policy manager 是 policy 机上的常驻进程：浏览器里同步训练机上的
checkpoint、部署/停止 policy server 实例，不再手打 tar、scp、改
`RB_OPENPI_POLICY_DIR`。**支持同机多实例**——一张卡上可以跑多个模型（各自
一个端口），也可以按卡隔离（真机模型一张卡、离线评测另一张）。设计见 [design/policy-manager.md](../design/policy-manager.md)，
协议见 [reference/policy-manager-api.md](../reference/policy-manager-api.md)。

## 前置条件

- policy 机已按 [policy-server.md](policy-server.md) 装好 openpi 环境和
  robot-bridge（manager 与 policy server 共用 `RB_PY` 指向的 openpi venv）；
- policy 机能免密 ssh 到训练机（`~/.ssh/config` 配好别名，如 `zx-data`），
  且装有 rsync；
- policy 机 `~/.robot_bridge_env.sh`（经 `.profile` 加载）配置：

```bash
export RB_POLICY_PORT=8946                 # policy server 端口（已有）
export RB_POLICY_GPU=1                     # 选卡（已有）
export RB_POLICY_MANAGER_PORT=8100         # manager 页面端口（缺省 8100）
export RB_OPENPI_CKPT_ROOT=$HOME/Projects/openpi/checkpoints   # 本地模型库
```

后两个变量缺省时取 `configs/policy_manager.yaml` 里的参考值（当前部署
恰好一致，则可不配）。**训练服务器列表不是配置**，没有对应的环境变量：它是
`$RB_OPENPI_CKPT_ROOT/.rb_train_sources.json` 里的运行态，全部从页面上增删。

## 启动

Policy Manager 与 Launcher 在同一台管理机时，推荐由统一控制中心启动：

```bash
bash scripts/launch/control_center.sh
```

详见 [control-center.md](control-center.md)。该方式使用 systemd；不要再同时保留下面的
tmux Manager。

单独开发/调试 Manager 时，也可以走 tmux（会话 `rb_policy_manager`）：

```bash
RB_POLICY_SSH=<policy-ssh> bash scripts/remote_server/run_policy_manager.sh
```

浏览器打开 `http://<policy-ip>:8100/`。Ctrl-B d 脱离，重跑脚本 reattach。

**不要同时手动跑 `run_policy_server.sh`**：policy server 由 manager 作为
子进程拉起。旧脚本仍保留为无 manager 时的手工兜底——它启动前会探测
`RB_POLICY_PORT`，发现已被监听（通常就是 manager 托管的实例）会打印提示
并跳过，所以 `scripts/launch/*.sh` 整套启动脚本无需改动即可与 manager
共存。

## 开机自启（systemd user unit）

manager 无硬件、无模型状态，适合自启；模型按需从页面加载。在 policy 机上：

```bash
mkdir -p ~/.config/systemd/user
cp scripts/deployment/rb-policy-manager.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now rb-policy-manager
loginctl enable-linger $USER    # 无人登录也随开机启动
```

验证：`systemctl --user status rb-policy-manager`，浏览器能打开页面。
注意：**停止/重启 unit 会连带停掉托管的 policy server**（control-group
kill，进程树同生共死），重启后从页面重新部署模型即可。自启与 tmux 方式
二选一，同时跑第二个实例会因端口占用大声失败。

## 日常操作

1. **加/删训练服务器**："训练服务器"区块右上 [+ 添加]，填
   `ssh_host:/绝对路径`（同一台机器上挂两个根路径时再填别名，它就是本地镜像
   的目录名）。提交时会先扫一次，连不上/路径不存在/别名重名当场报错且不保存；
   成功即出模型列表，**不用重启 manager**。删除用服务器行上的 [✕ 移除]——
   **已同步到本地的模型不会被删**，只是不能再从这台同步；有同步任务在跑的
   服务器不允许移除。前提仍是 policy 机能免密 ssh 上去（`ssh <host> true`）。
2. **同步新模型**：训练完成后，页面"训练服务器"区块点 [重新扫描] →
   找到 run 展开 → 对应 step 点 [同步]。约 12G/模型、~10MB/s/路（源头
   限速），约 20 分钟；最多 2 路并行，多余排队。中断/取消后再点同步 =
   断点续传。
3. **部署**："本地模型库"点 step 的 [部署]，弹出对话框：
   - **GPU**：列出每张卡的型号、已用/总量、剩余、当前实例数，默认选剩余最多的；
   - **端口**：默认是最小空闲端口（第一个实例落在 `RB_POLICY_PORT` 上，所以
     现有 scheduler 的 `RB_POLICY_URL` 不用改）；
   - **显存**：该实例的显存池（GB），默认 8（openpi），记住上次填的值。
     留空 = 不限制（JAX 会预分配 75%，只适合单实例）。
   直接点部署即可。状态走 `启动中（约 20–60s，加载 checkpoint）→ 运行中`，
   就绪后卡片显示 metadata 摘要，核对是不是预期的模型。
4. **多实例**：重复第 3 步即可，端口自动 +1。一张 24G 的 4090 按 8G/实例**推荐
   放 2 个**（各 ~90ms 推理，剩 ~7G 余量）；3 个也塞得下但要小心——见下面的显存
   注意事项。**scheduler 连哪个实例由 URL 决定**：卡片上的 `ws://host:port` 可
   一键复制，用 `run_scheduler.py --policy-url ws://<host>:8947` 覆盖机器级
   `RB_POLICY_URL`。
5. **重启 / 停止**：卡片上的 [重启]（同端口同模型重来）、[停止]（结束进程，
   卡片消失、端口释放）。失败的红卡看完点 [关闭] 移除。换模型 = 停掉 + 从
   模型库重新部署。
6. **删除**：不用的模型点 [删除] 释放磁盘；header 常显磁盘余量（<40G 变黄、
   <20G 变红）。被任一实例占用或正在同步的模型不可删。
7. **显存注意事项**（实测于 4090 24G + pi0）：池子填 **8G 可用**，5G 连加载都
   失败；填的值是目标不是硬预留，剩余不足时 JAX 少拿一点也能启动，所以"装不下"
   不会在启动时报错。**务必给卡留余量**：cuBLAS 的 workspace 在首次推理时才在
   池子外分配，那一刻卡若占满会报 `Failed to initialize BLAS support`，且该实例
   之后会退化到秒级延迟、腾出显存也不恢复——**重启该实例**即可。要把卡塞满就先让
   已有实例各跑过一次推理，风险只落在新加的那个上。
8. **legacy checkpoint**（无 `metadata/` 的老模型）：可同步可部署，部署对话框
   会要求填 `policy_config`（记住上次的值）。该名字必须存在于本机 openpi 的
   训练配置注册表里——别的 openpi 环境训出来的 legacy checkpoint 部署不了。

## 故障排查

| 现象 | 排查 |
|------|------|
| 页面打不开 | policy 机上 `systemctl --user status rb-policy-manager` 或 tmux 会话是否在；`RB_POLICY_MANAGER_PORT` 是否被占 |
| 训练服务器"不可达" | policy 机上手动 `ssh <host> true` 验证免密；看错误信息（DNS/超时/权限） |
| 同步失败 | 任务行有 rsync 错误尾部；磁盘不足会在提交时直接拒绝 |
| 启动失败（红卡） | 卡片内错误 + [日志] 看该实例的输出。常见：显存不够（JAX 报 OOM——换卡、调小显存、或先停一个实例）、CUDA OOM、checkpoint 损坏、`RB_PY` 指错。超过 `probe_timeout_s`（默认 180s）未就绪会被杀掉 |
| 端口冲突弹框 | 被外部进程占用（如手工起的 policy server）→ 换端口；被本管理器实例占用 → 可选"停止并替换" |
| 某实例推理慢到秒级（正常 ~90ms） | 它的 cuBLAS 在卡占满时初始化失败并退化了：**重启该实例**（腾出显存本身不会让它恢复）|
| `Failed to initialize BLAS support` | 该实例首次推理时卡上没有池外余量了：停掉一个实例或调小显存后重启它 |
| 部署后 scheduler 连不上 | 等状态变"运行中"；确认 scheduler 侧 URL 的端口与目标实例的端口一致（多实例下最容易搞错这个） |
| 模型显示"不完整" | 同步中断产物：点 [同步（续传）] 补完，或删除 |
| launch 脚本 policy pane 显示 [skip] | 预期行为：基准端口已有实例在服务，跳过重复启动 |
| manager 重启后实例都没了 | 预期行为：实例是子进程，不做状态持久化，从模型库重新部署 |
| 训练服务器列表空了 | 列表存在 `$RB_OPENPI_CKPT_ROOT/.rb_train_sources.json`；换过 `RB_OPENPI_CKPT_ROOT` 或删过这个文件都会变空，从页面重新添加即可（本地已同步的模型不受影响）|
| manager 启动即报 `unreadable/malformed train source list` | 上面那个 json 被手工改坏了。修好，或删掉它从空列表重新添加 |
| 移除服务器后本地那些模型还在 | 预期行为：移除只忘掉服务器，不删已同步的权重；这些模型仍可部署，重新添加该服务器后又能同步 |
