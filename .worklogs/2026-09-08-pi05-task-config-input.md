# Pi05历史task config补齐

r2 unknown task config定位为执行RM缺少demo_clean_eval.yml，此前CLI静态检查没有覆盖实际task配置。自有RM记录commit 763e9bd逐字节补入远端736bytes原文件并记录hash；两份历史eval config本地/远端hash一致。

与当前demo_clean唯一参数差别是eval_video_log=false；历史full/serial都显式覆盖true，其余基础字段及展开后共有task_args全部匹配。CPU抽取执行Jason实际_build_task_args验证通过。远端文件被忽略且不属于历史commit，已保留此溯源限制。

只改RM配置/记录，bridge算法与manifest任务名不改。私有来源及集成方式在.local/launch-nine/pi05-task-config-handoff.zh-CN.md。独立review待父安排；本轮未启动GPU、未轮询旧任务、未改原eval。
