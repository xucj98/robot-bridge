# 九run配置阶段交付

输入34854e2不改、不重hash/复制权重。按stage3 d8e03769准备三个simulation scheduler、DM05 30步裁剪policy及五个Mem0任务policy，runs.json关联真实checkpoint及历史baseline。完整机器命令在ignored .local/launch-nine，最终只引用Wegener integration环境。

发现并补齐：DM metadata输出50，现有backend配置裁剪30；持久输入alias与recorder集成源码alias分离；Pi05两组历史command/config小文件镜像补齐，不覆盖已有文件。Mem0 symlink实际持久根单独映射，避免runner路径越界。

CPU验证通过：9 YAML解析、11 shell语法、9 CLI字段及全部checkpoint/历史command/config路径边界。未启动服务、GPU或旧任务轮询。两个Mem0完整baseline待父通知；正式执行还需固定集成commit、环境review及真实smoke。50gate主比较完整历史baseline，first50仅辅助。
