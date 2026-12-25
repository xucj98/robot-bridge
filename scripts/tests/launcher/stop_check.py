#!/usr/bin/env python3
"""真机验证停止阶梯：录制中直接点[停止]，收尾必须走完。

数采员没停录制就点[全部停止]是常见操作。robot server 的 ``shutdown()`` 会自己
``stop_recording()``（往 recorder 容器发 SIGINT）再把 episode 打成 tar；启动器要是
等不及就 ``kill-session``，最坏会砍在那个 SIGINT **之前**——``ros2 bag record``
就再也没人停，一直写到磁盘满。

判据是日志里的 **``X1ProController shut down``**：它在停录制 + 打包**之后**才打印，
出现即说明优雅收尾整段跑完了。单测替代不了这一条——"端口关掉 = 收尾完成"这个
想当然的判据就是在这里被推翻的（WS 端口在收到 Ctrl-C 时就关了）。

用法：
    python scripts/tests/launcher/stop_check.py <启动器host:port> <从臂ssh> <从臂ws>
例：
    python scripts/tests/launcher/stop_check.py 198.51.100.141:8200 \\
        x1pro.example.org ws://198.51.100.41:9946

会真的录一小段（~10s，约 90MB）并留下 tar，跑完机器上不会有残留进程。
"""

import json
import subprocess
import sys
import time

import websockets.sync.client

from robot_bridge.transport.websocket import WebSocketClient

RECORDER_CONTAINER = "ex001-recorder-1"
BAGS_DIR = "/home/xr/bagfiles/bags"


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    launcher_addr, robot_ssh, robot_ws = sys.argv[1:4]

    def launcher(cmd, **kw):
        with websockets.sync.client.connect(f"ws://{launcher_addr}/ws",
                                            open_timeout=10) as ws:
            ws.send(json.dumps({"id": 1, "cmd": cmd, **kw}))
            return json.loads(ws.recv(timeout=300))

    def ssh(command):
        return subprocess.run(["ssh", robot_ssh, command], capture_output=True,
                              text=True, timeout=60).stdout

    def wait_state(name, want, timeout=90):
        deadline = time.time() + timeout
        while time.time() < deadline:
            states = {s["name"]: s["state"]
                      for s in launcher("status")["state"]["services"]}
            if states[name] == want:
                return True
            time.sleep(2)
        return False

    print("1. 起从臂 server")
    launcher("start_service", name="robot")
    if not wait_state("robot", "running"):
        print("✗ 从臂没起来")
        return 1

    print("2. 开始录制")
    client = WebSocketClient(url=robot_ws, timeout=30)
    episode = f"stop_check_{int(time.time())}"
    resp = client.call({"cmd": "start_recording", "episode_name": episode})
    if resp.get("status") != "ok":
        print("✗ 起录制失败：", resp)
        return 1
    print("   episode:", resp["episode_dir"])
    time.sleep(10)
    if not client.call({"cmd": "is_recording"})["recording"]:
        print("✗ 没在录")
        return 1
    client.close()

    print("3. 不停录制，直接点[停止]")
    t0 = time.time()
    launcher("stop_service", name="robot")
    print(f"   停止耗时 {time.time() - t0:.1f}s")

    print("4. 检查收尾")
    log = ssh("tail -40 ~/Projects/robot-bridge/logs/robot_server/latest.log")
    stray = ssh(f"docker exec {RECORDER_CONTAINER} bash -c "
                f"\"pgrep -a 'ros2 bag' | grep -v pgrep\" 2>/dev/null")
    checks = [
        ("录制被自动停掉", "Recording stopped" in log),
        # 这一条是整个脚本的意义所在
        ("优雅收尾跑完（X1ProController shut down）",
         "X1ProController shut down" in log),
        ("容器里没有残留 ros2 bag record", "ros2 bag record" not in stray),
        ("episode 已打成 tar",
         bool(ssh(f"ls {BAGS_DIR}/{episode}.tar 2>/dev/null").strip())),
        ("没有 .tar.partial 残留",
         not ssh(f"ls {BAGS_DIR}/*.partial 2>/dev/null").strip()),
        ("没有残留 episode 目录",
         not ssh(f"ls -d {BAGS_DIR}/{episode} 2>/dev/null").strip()),
        ("会话已删除", "rb_robot" not in ssh("tmux ls 2>/dev/null")),
    ]
    failures = 0
    for label, passed in checks:
        print(("  ✓ " if passed else "  ✗ ") + label)
        failures += 0 if passed else 1

    size = ssh(f"du -h {BAGS_DIR}/{episode}.tar 2>/dev/null").split()
    if size:
        print("   tar 大小:", size[0])
    print()
    print("全部通过" if not failures else f"有 {failures} 项没过")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
