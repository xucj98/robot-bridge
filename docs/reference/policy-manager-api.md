# Policy Manager API

> 与代码同步维护的 as-built 文档；最后核对：2026-07-24。

Policy manager 的 Web 控制面协议（`policy_manager/server.py`）。与
scheduler 控制台同构：单端口（`RB_POLICY_MANAGER_PORT`，默认 8100），
HTTP GET 发操作页面，JSON WebSocket 文本帧走命令。第三方工具可直接接入：

```jsonc
{"id": 1, "cmd": "status"}
→ {"id": 1, "status": "ok", "state": {...}}      // 见下
{"id": 2, "cmd": "deploy", "backend": "openpi", "host": "zx-data",
 "path": "<group>/<run>/<step>", "policy_config": null}
→ {"id": 2, "status": "ok"}                       // 失败: {"status":"error","message":...}
```

命令面由 `PolicyManager` 的 `handle_` 前缀方法定义（与各 server 的
分发约定一致，`grep 'def handle_'` 一眼可数）。

## 命令一览

| cmd | 参数 | 说明 |
|-----|------|------|
| `status` | — | 全量状态快照（页面 1s 轮询）|
| `scan_remote` | `backend?`, `host?` | 阻塞扫描训练服务器（秒级）；缺省全部。只有此命令触发 ssh，无后台轮询 |
| `sync` | `backend`, `host`, `path` | 提交同步任务。提交时先对该 step 做一次远端 `du`（体积用于磁盘预检与展示）。返回 `job_id`、`size` |
| `cancel_sync` | `job_id` | 取消排队/进行中的任务（排队任务立即终态；进行中终止 rsync，已传部分保留可续传）|
| `deploy` | `backend`, `host`, `path`, `policy_config?` | 部署本地模型（先停当前实例）。立即返回，进度经 `status` 观察（starting → running \| error）|
| `stop_server` | — | 停止 policy server（`current` 保留，可一键重启）|
| `delete_local` | `backend`, `host`, `path` | 删除本地模型（step 目录 + sidecar）|
| `get_log` | `target`: `manager`\|`policy`, `lines?` | manager 进程日志 / policy server 子进程输出尾部 |

互斥规则在 manager 侧强制（UI 按钮禁用只是提示）：

- 部署中（starting/stopping）拒绝新的 deploy / stop；
- active（starting/running/stopping 的当前模型）拒绝 delete 和 sync；
- 同步中的模型拒绝 delete 和 deploy；同一模型拒绝重复 sync；
- 不完整（无 sidecar）的模型拒绝 deploy；
- legacy（无 `metadata/`）且未给 `policy_config` 的 deploy 报错；
- 磁盘预检：`step 大小 > 可用 − disk_reserve_gb` 拒绝 sync。

## status 返回结构

```jsonc
{
  "server": {                       // policy server 子进程
    "state": "stopped|starting|running|stopping|error",
    "current": {"backend": "openpi", "host": "zx-data",
                "path": "g/r/30000", "policy_config": null},  // 停止后保留
    "model": "zx-data/g/r/30000",   // host/path 拼接，null = 未选择
    "port": 8946, "gpu": "1", "pid": 12345,
    "since": 1784880000.0,          // 本次启动时刻
    "metadata": {...},              // 就绪后的 get_metadata 结果（JSON 化）
    "error": null                   // error 态的原因
  },
  "jobs": [{                        // 同步任务（含已结束的，倒序显示）
    "id": 3, "backend": "openpi", "host": "zx-data", "path": "g/r/30000",
    "size": 12100000000, "state": "queued|running|done|failed|cancelled",
    "progress": 0.64, "rate_bps": 9800000.0, "eta_s": 420.0,
    "error": null, "created_at": ..., "finished_at": ...
  }],
  "local": [{                       // 本地模型库（managed 条目）
    "backend": "openpi", "host": "zx-data", "group": "g", "run": "r",
    "step": "30000", "path": "g/r/30000",
    "size": 12100000000,            // sidecar 记录的 bytes；不完整为 null
    "synced_at": ..., "complete": true, "legacy": false,
    "active": true,                 // 是当前部署（starting/running/stopping）
    "syncing": false
  }],
  "remote": {                       // 训练服务器扫描缓存
    "openpi": {
      "zx-data": {
        "root": "/mnt/public3/xcj/openpi/checkpoints",
        "scanned_at": 1784880000.0, // null = 从未扫描
        "error": null,              // 不可达时的错误信息
        "models": [{
          "group": "g", "run": "r", "step": "30000", "path": "g/r/30000",
          "mtime": ..., 
          "committed": true,        // orbax 提交标记存在（训练侧写完）
          "legacy": false,          // 无 metadata/（部署需 policy_config）
          "local_state": "absent|complete|incomplete|syncing"
        }]                          // 无体积字段：扫描不做 du
      }
    }
  },
  "disk": {"openpi": {"free": ..., "total": ...}},  // 各后端 ckpt_root 所在盘
  "disk_reserve": 20000000000.0,
  "backends": ["openpi"],
  "now": 1784880100.0               // 服务端时钟（uptime/相对时间用它算）
}
```

## 本地目录与 sidecar

```
$RB_OPENPI_CKPT_ROOT/<host>/<group>/<run>/<step>/          # 与训练机字节一致
$RB_OPENPI_CKPT_ROOT/<host>/<group>/<run>/<step>.rb_sync.json
```

sidecar `{"completed_at", "source", "bytes"}` 在 rsync（step + run 级散件）
全部成功后才写入，是完整性的唯一判据；缺失/损坏 = 不完整（可续传、不可
部署）。扫描只认 `<host>/<group>/<run>/<数字 step>` 深度的条目，旧的扁平
tar 解包目录自然被忽略。

## 后端与训练源配置

`configs/policy_manager.yaml`（yaml 值兼作格式参考与默认值，机器差异经
env_map 注入）：

```yaml
backends:
  openpi:
    config: configs/policy_backends/openpi.yaml   # 传给 run_policy_server.py
    train_urls: [zx-data:/mnt/public3/xcj/openpi/checkpoints]
    ckpt_root: ~/Projects/openpi/checkpoints
max_concurrent_syncs: 2
disk_reserve_gb: 20
probe_timeout_s: 180
env_map:
  backends.openpi.train_urls: RB_OPENPI_TRAIN_URLS
  backends.openpi.ckpt_root: RB_OPENPI_CKPT_ROOT
```

`train_urls` 条目为 `host:path`（host = ssh 别名，认证走 `~/.ssh/config`）；
纯本地路径（测试用）也接受，别名记作 `local`。
