# Policy Manager 部署与使用

> 与代码同步维护；最后核对：2026-07-24。

Policy manager 是 policy 机上的常驻进程：浏览器里同步训练机上的
checkpoint、一键部署/切换/停止 policy server，不再手打 tar、scp、改
`RB_OPENPI_POLICY_DIR`。设计见 [design/policy-manager.md](../design/policy-manager.md)，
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
export RB_OPENPI_TRAIN_URLS="[zx-data:/mnt/public3/xcj/openpi/checkpoints]"
```

后三个变量缺省时取 `configs/policy_manager.yaml` 里的参考值（当前部署
恰好一致，则可不配）。

## 启动

开发机上（走 tmux，会话 `rb_policy_manager`）：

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

1. **同步新模型**：训练完成后，页面"训练服务器"区块点 [重新扫描] →
   找到 run 展开 → 对应 step 点 [同步]。约 12G/模型、~10MB/s/路（源头
   限速），约 20 分钟；最多 2 路并行，多余排队。中断/取消后再点同步 =
   断点续传。
2. **部署**："本地模型库"点 step 的 [部署]。已有模型在跑会先确认（scheduler
   会断开）。状态走 `停止中 → 启动中（约 30–60s，加载 checkpoint）→ 运行中`，
   就绪后显示 checkpoint 的 metadata 摘要，核对是不是预期的模型。
3. **换模型**：直接对另一个 step 点 [部署]，等价停旧起新。操作顺序建议：
   先停 scheduler → 换模型 → 等"运行中" → 再起 scheduler。
4. **停止 / 重启**：当前服务卡片的按钮；停止后模型选择保留，[启动] 一键
   拉起（数采员早上开机的动作）。
5. **删除**：不用的模型点 [删除] 释放磁盘；header 常显磁盘余量（<40G 变黄、
   <20G 变红）；部署中/同步中的模型不可删。
6. **legacy checkpoint**（无 `metadata/` 的老模型）：可同步可部署，部署时
   会要求输入 `policy_config`（记住上次的值）。

## 故障排查

| 现象 | 排查 |
|------|------|
| 页面打不开 | policy 机上 `systemctl --user status rb-policy-manager` 或 tmux 会话是否在；`RB_POLICY_MANAGER_PORT` 是否被占 |
| 训练服务器"不可达" | policy 机上手动 `ssh zx-data true` 验证免密；看错误信息（DNS/超时/权限） |
| 同步失败 | 任务行有 rsync 错误尾部；磁盘不足会在提交时直接拒绝 |
| 启动失败（红色） | 卡片内错误 + [查看日志] 看 policy server 输出（CUDA OOM、checkpoint 损坏、`RB_PY` 指错等）。超过 probe_timeout_s（默认 180s）未就绪会被杀掉并报错 |
| 部署后 scheduler 连不上 | 等状态变"运行中"再起 scheduler；确认 scheduler 侧 `RB_POLICY_URL` 端口与 `RB_POLICY_PORT` 一致 |
| 模型显示"不完整" | 同步中断产物：点 [同步（续传）] 补完，或删除 |
| launch 脚本 policy pane 显示 [skip] | 预期行为：manager 托管的实例已在服务，跳过重复启动 |
