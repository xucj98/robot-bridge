# Policy Manager API

> 与代码同步维护的 as-built 文档；最后核对：2026-07-29（训练服务器动态增删）。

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
| `add_source` | `backend`, `url`, `alias?` | 添加训练服务器。`url` = `ssh_host:/绝对路径`；`alias` 缺省取 ssh host（兼作本地镜像目录名）。**先扫描一次作为可达性检查**，失败则不落盘；成功返回 `alias`、`models`（checkpoint 数）|
| `remove_source` | `backend`, `host`(=alias) | 移除训练服务器。**不删本地镜像**，返回 `orphaned_local`（仍在本地、不可再同步的模型数）|
| `sync` | `backend`, `host`, `path` | 提交同步任务。提交时先对该 step 做一次远端 `du`（体积用于磁盘预检与展示）。返回 `job_id`、`size` |
| `refresh_metadata` | `backend`, `host`, `path` | 只同步已完整本地模型的 `metadata/`，不重传 params；模型运行中拒绝。用于给旧 checkpoint 补部署清单 |
| `cancel_sync` | `job_id` | 取消排队/进行中的任务（排队任务立即终态；进行中终止 rsync，已传部分保留可续传）|
| `deploy` | `backend`, `host`, `path`, `port?`, `gpu?`, `memory_gb?`, `replace?`, `policy_config?` | 启动一个实例。`port` 缺省 = ≥ 基准端口的最小空闲端口；指向已有活跃实例时需 `replace: true`（先停再起，[重启] 走这条）。立即返回 `port`/`gpu`，进度经 `status` 观察 |
| `stop_instance` | `port` | 停止该实例：结束进程、移除条目、释放端口。对 `error` 态实例即"关闭"（进程已死，只清记录）|
| `delete_local` | `backend`, `host`, `path` | 删除本地模型（step 目录 + sidecar）|
| `get_log` | `target`: `manager`\|`policy`, `port`（policy 必填）, `lines?` | manager 进程日志 / 指定实例的子进程输出尾部 |

**端口冲突返回结构化错误**，页面据此弹框让用户改端口（manager 不静默换端口）：

```jsonc
{"status": "error",
 "reason": "port_in_use_external" | "port_in_use_by_instance",
 "port": 8946,
 "suggested_port": 8947,
 "instance": {…占用者的 status 条目，仅 by_instance…},
 "message": "端口 8946 被本机其他进程占用"}
```

互斥规则在 manager 侧强制（UI 按钮禁用只是提示）：

- 同一端口 `starting`/`stopping` 中拒绝新的 deploy/stop；
- 端口被外部进程监听 → 拒绝；被活跃实例占用且未给 `replace` → 拒绝（上面两个 reason）；
- 被任一活跃实例占用的模型拒绝 delete 与 sync；同步中的模型拒绝 delete/deploy；
- 不完整（无 sidecar）的模型拒绝 deploy；legacy（无 `metadata/`）且未给 `policy_config` 拒绝 deploy；
- 磁盘预检：`step 大小 > 可用 − disk_reserve_gb` 拒绝 sync；
- 有排队/进行中同步任务的训练服务器拒绝 `remove_source`；alias 重名或不是合法
  目录名（`[A-Za-z0-9][A-Za-z0-9._-]*`）拒绝 `add_source`。

**显存不做预检**：装不下就让实例在启动阶段 OOM 失败（`error` + 日志尾部）。

## status 返回结构

```jsonc
{
  "instances": [{                   // 活着的实例 + 未关闭的失败条目，按端口排序
    "port": 8946, "gpu": "0",
    "state": "starting|running|stopping|error",
    "backend": "openpi", "host": "zx-data", "path": "g/r/30000",
    "model": "zx-data/g/r/30000",   // host/path 拼接
    "policy_config": null,
    "memory_gb": 8,                 // 操作者输入的显存池（GB）
    "memory_fraction": 0.3335,      // 按该卡容量换算后传给子进程的值
    "pid": 12345, "since": 1784880000.0,
    "metadata": {…},                // 就绪后的 get_metadata 结果（JSON 化）
    "error": null                   // error 态的原因
  }],
  "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 4090",
            "total_mib": 24564, "used_mib": 16800, "free_mib": 7764}],
  "port_base": 8946,                // = RB_POLICY_PORT
  "suggested_port": 8947,           // 最小空闲端口（部署对话框预填）
  "suggested_gpu": "1",             // 剩余显存最多的卡
  "jobs": [{                        // 同步任务（含已结束的，倒序显示）
    "id": 3, "backend": "openpi", "host": "zx-data", "path": "g/r/30000",
    "size": 12100000000, "kind": "checkpoint|metadata",
    "state": "queued|running|done|failed|cancelled",
    "progress": 0.64, "rate_bps": 9800000.0, "eta_s": 420.0,
    "error": null, "created_at": …, "finished_at": …
  }],
  "local": [{                       // 本地模型库（managed 条目）
    "backend": "openpi", "host": "zx-data", "group": "g", "run": "r",
    "step": "30000", "path": "g/r/30000",
    "size": 12100000000,            // sidecar 记录的 bytes；不完整为 null
    "synced_at": …, "complete": true, "legacy": false,
    "deployment": {                  // deployment.json 的卡片摘要；旧模型为 null
      "family": "pi05", "mode": "smp2smp", "policy_hz": 15,
      "action_horizon": 20, "prompt_count": 3,
      "has_phase": true, "phase_count": 4
    },
    "metadata_error": null,          // 清单损坏/缺必要 phase 时不可部署
    "instances": [8946],            // 正在服务该模型的端口（可多个）
    "syncing": false
  }],
  "remote": {                       // 训练服务器扫描缓存
    "openpi": {
      "zx-data": {                  // key = alias = 本地镜像目录名
        "root": "/mnt/public3/xcj/openpi/checkpoints",
        "ssh_host": "zx-data",      // null = 本地路径（测试）
        "scanned_at": 1784880000.0, // null = 从未扫描
        "error": null,              // 不可达时的错误信息
        "models": [{
          "group": "g", "run": "r", "step": "30000", "path": "g/r/30000",
          "mtime": …,
          "committed": true,        // orbax 提交标记存在（训练侧写完）
          "legacy": false,          // 无 metadata/（部署需 policy_config）
          "local_state": "absent|complete|incomplete|syncing"
        }]                          // 无体积字段：扫描不做 du
      }
    }
  },
  "disk": {"openpi": {"free": …, "total": …}},  // 各后端 ckpt_root 所在盘
  "disk_reserve": 20000000000.0,
  "backends": {"openpi": {"gpu_memory_env": "XLA_PYTHON_CLIENT_MEM_FRACTION"}},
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
    ckpt_root: ~/Projects/openpi/checkpoints
    gpu_memory_env: XLA_PYTHON_CLIENT_MEM_FRACTION   # JAX 后端才需要
max_concurrent_syncs: 2
disk_reserve_gb: 20
probe_timeout_s: 180
env_map:
  backends.openpi.ckpt_root: RB_OPENPI_CKPT_ROOT
```

`gpu_memory_env` 是该后端限制显存的环境变量名：JAX 默认预分配 75% 显存，必须
限制，manager 把部署时输入的 GB 按目标卡的总容量换算成份额注入它
（8G 在 24564 MiB 的 4090 上 = 0.3335）。torch 类后端省略该项——按需分配，
部署对话框也不显示显存输入。

多实例的端口来自 `RB_POLICY_PORT`（基准）向上探测，无范围上限；实例数量没有
人为上限，能开几个由显存决定。

### 训练服务器列表：运行态，不在配置里

```
$RB_OPENPI_CKPT_ROOT/.rb_train_sources.json
{"sources": [{"alias": "zx-data", "ssh_host": "zx-data", "root": "/mnt/…"}]}
```

这是列表的**唯一**权威，由 `add_source`/`remove_source` 维护。没有 yaml
`train_urls` 也没有 `RB_*_TRAIN_URLS`——配置层表达不了"删除"，写在那里的服务器会
每次重启复活。文件不存在 = 空列表（新机器从页面上添加）；文件损坏则 manager
**启动即报错**，因为空列表的含义是"都被删了"，不能兼任"读不出来"。

条目的 `root` 前缀 `ssh_host` 即 ssh 别名（认证走 `~/.ssh/config`）；`alias` 是
本地镜像目录名，默认等于 ssh host。`ssh_host: null` 表示纯本地路径（测试用）。
