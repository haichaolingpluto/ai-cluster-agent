# 原始数据目录

`cluster-trace-gpu-v2020/` 存放发行方原始表、原始压缩包及 `download-manifest.json`。
当前包含job、task、group_tag、machine_spec、instance五张表，用于任务请求、语义标签及历史实例结构审计。

```bash
cd /home/a/projects/ai-cluster-agent
./scripts/fetch-pai-tables.py
# 补充语义、机器及实例表：
python3 scripts/fetch-pai-tables.py --tables group_tag machine_spec instance
```

脚本校验压缩包和CSV的发行方SHA-256；已存在且正确的文件直接复用，错误文件拒绝覆盖。
来源：[Alibaba clusterdata 官方说明](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-gpu-v2020/README.md#pai_job_table)。
大文件不进入Git；导入与模板产物继续放在 `workloads/derived/`。
旧 `workloads/raw/pai-v2020` 是指向此处的兼容链接，保留用于历史记录复现。
目前未下载sensor/machine_metric；上述表不包含原作业GPU指令或完整通信轨迹。结构审计与筛选边界见 `doc/步骤说明文档/10_数据适用性审计.md`，正式结果在 `runs/data-audit-20261013-v2/`。
