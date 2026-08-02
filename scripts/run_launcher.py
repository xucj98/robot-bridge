#!/usr/bin/env python3
"""启动器 —— 主臂机上的常驻进程（ssh 授权 + 现场设置 + 三个服务的启停）。

三个服务跑在 tmux 会话里常驻，所以本进程退出/重启都不影响它们。

用法：
    python scripts/run_launcher.py --config configs/launcher.yaml
    # --port 缺省取 RB_LAUNCHER_PORT，再缺省 8200
"""

import argparse
import logging
import os

from robot_bridge.config import load_config
from robot_bridge.launcher.server import Launcher, LauncherServer
from robot_bridge.utils.logging import configure_logging


def main():
    p = argparse.ArgumentParser(description="robot-bridge launcher")
    p.add_argument("--config", default="configs/launcher.yaml")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int,
                   default=int(os.environ.get("RB_LAUNCHER_PORT", 8200)))
    args = p.parse_args()

    configure_logging()
    logger = logging.getLogger(__name__)

    config = load_config(args.config) if os.path.exists(args.config) else {}
    launcher = Launcher(config)
    server = LauncherServer(launcher, host=args.host, port=args.port)

    launcher.start()
    logger.info("启动器已就绪（端口 %d）", args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        # 不停三个服务：它们在 tmux 会话里，与本进程无关
        launcher.shutdown()


if __name__ == "__main__":
    main()
