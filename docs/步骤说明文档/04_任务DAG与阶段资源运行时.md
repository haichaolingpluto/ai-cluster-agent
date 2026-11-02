> 历史步骤记录：其中“下一阶段”指当时安排；当前任务只以docs/START_HERE.md为准。

# 04 任务DAG与阶段资源运行时

记录日期：2026-10-13（Asia/Shanghai）。历史阶段补录；以下结果来自已有日志，不表示今天重新运行了全部历史实验。

## 1. 解决什么问题

上一实验写死了任务与数据量，无法运行用户配置的流程或观察资源竞争。

## 2. 如何解决与改动位置

scenario.py 预检、runner.py 启动；dag-runtime.cc 驱动 CPU/GPU/TCP；resource-manager.h 原子预留/释放；事件持续写 events.jsonl。

## 3. 实际执行过程与失败修正

加入无环/节点/容量预检 → 实现就绪/运行/完成状态 → TCP 实际字节接收 → 原子 gang 预留 → 快速场景 → GPU 综合场景。第一次综合运行暴露连续任务 false deadlock，详见第 05 步；修复后重跑通过。

## 4. 接口与协议

详见 ../RUNTIME.md。当前基线为 fcfs_feasible；完成必须依赖满足、真实接收完成和资源账本一致。

## 5. 验证结果与证据

17 项 Python 图/配置检查、C++ 资源检查通过；快速套件含 4 个成功对照和 1 个预期超时失败；GPU 综合 3 作业、9 阶段、5 kernel 完成，账本归零。pipeline JCT 793.061285 微秒，occupier 45.245584 微秒，gang 91.922846 微秒。

证据文件：
- runs/runtime-20261012T120328021913Z/result.json
- runs/runtime-suite-20261012T121547982007Z.json
- docs/步骤说明文档/04_任务DAG与阶段资源运行时.md

## 6. 如何复现

先确认 `/home/a/projects/ai-cluster-agent`、NS-3 3.37 动态库和本地 trace 路径存在。不要执行 git reset/clean；本项目依赖用户已有改造。

```bash
cd /home/a/projects/ai-cluster-agent
./scripts/build-runtime.sh
./scripts/project validate-scenario --scenario configs/runtime-demo.json
./scripts/project run --scenario configs/runtime-demo.json
./scripts/test-runtime.py
./scripts/test-runtime.py --gpu
```

命令使用当前版本验证同一行为；精确复刻历史版本需对应 baselines 快照及增量补丁，不能假定后来加入的修复不存在。结果保存在 runs/，不要将宿主机耗时当作模拟任务时长。

## 7. 范围与后续

这一阶段按 stage 释放额度，还不能表示通信期间常驻权重。CPU 为服务时长模型；VRAM/RAM 按声明请求计费。rank 屏障不等于 AllReduce。


## 合并的原阶段报告（历史原文，不是本次验证）

# DAG 与资源运行时阶段报告

项目位置：`/home/a/projects/ai-cluster-agent/`。本阶段已实现基础配置驱动运行时，尚未实现 RL/LLM Agent。

## 交付

- JSON 场景预检：依赖存在性、DAG 无环、唯一 ID、trace 文件/声明 profile、节点连通性与容量可满足性；错误字段不静默忽略。
- CPU、GPU 和网络三类阶段；依赖满足后就绪，资源不足时排队，阶段完成后释放。
- CPU/主存/显存请求额度与独占 GPU；多 GPU 组原子预留，全部 rank 完成后释放整组。
- 真正的 NS-3 TCP 传输：接收端收齐应用字节后，才解锁后续计算。支持多跳及并发流。
- 保留皮秒参考同步；每个 GPU 的下一内部边沿仍由 NS-3 事件队列驱动。
- FCFS feasible 确定性调度基线、资源峰值、作业/阶段时长、完成与未完成统计；事件流持续保存到 events.jsonl。
- 输入、构建、源码与模型库指纹，以及受控 GPU 服务的退出记录。

## 验证

17 项 Python 配置/图测试通过；C++ 原子预留、主存/CPU/显存容量和重复释放验证通过。5 个快速真实 NS-3 场景覆盖主存串行化、fork/join、并发 TCP、带宽对照、CPU 容量影响排队及预期虚拟超时失败；最后一项故意保留未完成任务，验证失败统计，不能将它理解为正常完成。

综合 GPU 场景：3 个作业、9 个阶段、5 次 kernel 执行全部完成。所有作业共同在 1 ms 到达，使用两张 V100 模型和 1 Gbps TCP 链路。

| 作业 | 从提交到完成的模拟时长 |
|---|---:|
| pipeline：准备、输入、计算 A、传输、计算 B、后处理 | 793.061285 微秒 |
| occupier：占用 GPU0 的独立任务 | 45.245584 微秒 |
| gang：双 GPU rank 组与 CPU 汇合 | 91.922846 微秒 |

pipeline 的计算 A 等待资源 22.338846 微秒；双 GPU 组等待 45.245584 微秒。失败的组预留没有占用空闲 GPU1；两个 rank 未全部完成时不会释放整组。最终 active_reservations=0，CPU、主存与显存请求账本均归零。

## 本阶段发现并修复的问题

综合场景最初触发了第三个连续任务的 deadlock 误报：update_stats 将 gpu_sim_insn 归零，但比较基线 last_gpu_sim_insn 仍来自上一轮。相同工作负载可能在相同采样点产生相同数值，尽管仍有指令写回，却被判定无进展。

修复是同步重置统计 epoch 的比较基线，未禁用 deadlock 检测。同一持久实例连续 5 个任务的专门回归通过；双 GPU 综合场景随后通过。失败运行保留诊断，未伪装成成功。

补丁：`patches/runtime-progress-epoch.patch`，已验证可应用于本阶段保存的源文件。源码、模型库及运行时构建指纹：`patches/runtime-stage-manifest.json`。原 NS-3 scratch 基线未修改。

## 使用

```bash
cd /home/a/projects/ai-cluster-agent
./scripts/build-runtime.sh
./scripts/project validate-scenario --scenario configs/runtime-demo.json
./scripts/project run --scenario configs/runtime-demo.json
```

更快的 CPU/TCP 示例：

```bash
./scripts/project run --scenario configs/runtime-cpu-network.json
./scripts/test-runtime.py
```

每次运行在 runs/runtime-* 保存结果。详细 GPU 综合回归用 `./scripts/test-runtime.py --gpu`；持久实例回归用 `./scripts/test-gpu-reuse.py`。运行格式与边界详见项目内 docs/RUNTIME.md。

## 边界与下一步

CPU 采用给定服务时长；主存/显存按阶段的声明请求计费，不是自动推导的实际 footprint。跨阶段常驻权重/缓冲区尚未建模，多 GPU rank 屏障也不等于 AllReduce。当前例子绑定微基准 trace，不代表已经恢复生产 AI 作业。

配置在实验开始前生效；运行中热更新、共享 GPU、异构准确度、PCIe/NVLink/RDMA、集合通信、完整同刻决策屏障、在线策略接口与 RL/LLM 仍待开发。少样本 P95/P99 仅作诊断。

下一阶段应补充可追溯的工作负载模板、跨阶段持久资源与异构验证，再接入集合通信和调度学习。

证据路径：
- 综合 GPU：`/home/a/projects/ai-cluster-agent/runs/runtime-20261012T120328021913Z/result.json`
- 套件：`/home/a/projects/ai-cluster-agent/runs/runtime-suite-20261012T121547982007Z.json`
- 连续任务回归：`/home/a/projects/ai-cluster-agent/runs/gpu-reuse-20261012T120326776562Z/results.json`
