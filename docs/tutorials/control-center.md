# 统一控制中心

控制中心用一个脚本启动本机的 Policy Manager 与 Launcher。两个程序仍是独立的
systemd 用户服务；Launcher 的 `8200` 页面作为首页，跳转到模型管理和 Scheduler
操作界面。

## 前置条件

- `~/.robot_bridge_env.sh` 已配置 `RB_REPO`、`RB_PY`、checkpoint 根目录和端口；
- 本机能运行 `systemctl --user`；
- 旧的独立 Policy Server（tmux 会话 `rb_policy`）已经停止；
- `8100`、`8200` 没有被其他程序占用。

当前机器的典型配置：

```bash
export RB_REPO="$HOME/xcj/Projects/robot-bridge"
export RB_PY="$HOME/xcj/Projects/openpi/.venv/bin/python"
export RB_POLICY_MANAGER_PORT=8100
export RB_POLICY_PORT=8946
export RB_LAUNCHER_PORT=8200
export RB_OPENPI_CKPT_ROOT="$HOME/xcj/Projects/openpi/checkpoints"
```

## 启动

```bash
cd ~/xcj/Projects/robot-bridge
bash scripts/launch/control_center.sh
```

脚本幂等地安装/更新 `rb-policy-manager.service` 和 `rb-launcher.service`，依次启动并
等待 `8100`、`8200` 就绪。有桌面环境时自动打开 Launcher；无桌面环境时打印局域网
URL。首次运行若无法开启 linger，会提示执行：

```bash
sudo loginctl enable-linger "$USER"
```

首页提供三个入口：

| 入口 | 地址 | 用途 |
|------|------|------|
| 启动管理 | `http://<本机>:8200/` | 配置 SSH、启停主臂/从臂/Scheduler |
| 模型管理 | `http://<本机>:8100/` | 同步权重、部署/停止 Policy 实例 |
| 操作与采集 | `http://<scheduler>:8088/` | Prompt、接管、录制、Attention |

推荐流程：模型管理里先部署实例到 `8946`，回到 Launcher 一键启动三个服务，再进入
操作与采集页面。脚本只启动控制面，不擅自选择或部署 checkpoint。

## 日常命令

```bash
bash scripts/launch/control_center.sh start
bash scripts/launch/control_center.sh status
bash scripts/launch/control_center.sh restart
bash scripts/launch/control_center.sh logs
bash scripts/launch/control_center.sh open
bash scripts/launch/control_center.sh stop
```

`restart` 或 `stop` Policy Manager 会停止它拥有的 Policy 实例。停止 Launcher 不会
停止远端的主臂、从臂、Scheduler tmux 会话；这些服务仍从 Launcher 页面单独停止。

脚本不会杀掉旧进程。如果发现 `rb_policy`、`rb_policy_manager` 或端口冲突，会报出
明确错误，由操作者确认后处理。
