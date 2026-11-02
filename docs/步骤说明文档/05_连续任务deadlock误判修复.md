> 历史步骤记录：其中“下一阶段”指当时安排；当前任务只以docs/START_HERE.md为准。

# 05 连续任务deadlock误判修复

记录日期：2026-10-13（Asia/Shanghai）。历史阶段补录；以下结果来自已有日志，不表示今天重新运行了全部历史实验。

## 1. 解决什么问题

同一个持久 GPU 实例连续第三个单 kernel 任务报告 deadlock，但最后一次指令写回仅在一个周期之前。

## 2. 如何解决与改动位置

定位 update_stats：gpu_sim_insn 归零后 last_gpu_sim_insn 保留旧采样值。将比较基线与统计 counter 一起归零，仍保留 50000 周期无进展检测。

## 3. 实际执行过程与失败修正

保留失败 run 与 daemon stderr → 对照写回和采样计数 → 保存原 gpu-sim.cc → 增加同步基线重置 → 重建模型库 → 连续 5 任务回归 → 完整 DAG 重跑。

## 4. 接口与协议

统计 epoch 不是全局时钟 epoch；重置比较 counter 不重置全局 PS 时间。错误/EOF 不能转换成默认 1 秒完成。

## 5. 验证结果与证据

连续 5 个任务均超过 50000 核心周期并完成；修复后的综合场景完成所有 3 作业，未关闭 deadlock 检测。失败历史保留了 1 个未完成作业，没有伪装成成功。

证据文件：
- runs/runtime-20261012T115357780107Z/result.json（失败）
- runs/gpu-reuse-20261012T120326776562Z/results.json（修复后）
- patches/runtime-progress-epoch.patch
- baselines/runtime-stage-pre/gpgpu-sim/src/gpgpu-sim/gpu-sim.cc

## 6. 如何复现

先确认 `/home/a/projects/ai-cluster-agent`、NS-3 3.37 动态库和本地 trace 路径存在。不要执行 git reset/clean；本项目依赖用户已有改造。

```bash
cd /home/a/projects/ai-cluster-agent
./scripts/build-accelsim.sh
./scripts/test-gpu-reuse.py
./scripts/project run --scenario configs/runtime-demo.json
```

命令使用当前版本验证同一行为；精确复刻历史版本需对应 baselines 快照及增量补丁，不能假定后来加入的修复不存在。结果保存在 runs/，不要将宿主机耗时当作模拟任务时长。

## 7. 范围与后续

通过的是此 trace 的重复任务行为；不能据此断言所有共享、缓存或长时状态隔离已验证。
