# 配置驱动的任务 DAG 与资源运行时

当前实现基础运行时：有限 DAG、CPU 服务阶段、真实 NS-3 TCP 流、Accel-Sim GPU 阶段、GPU 联合预留、确定性 FCFS 可行调度和事件审计。没有实现 RL/LLM、AllReduce、共享 GPU 或热更新物理型号。

## 启动

```bash
cd /home/a/projects/ai-cluster-agent
./scripts/build-runtime.sh
./scripts/project validate-scenario --scenario configs/runtime-demo.json
./scripts/project run --scenario configs/runtime-demo.json
```

纯 CPU/网络场景更快：`./scripts/project run --scenario configs/runtime-cpu-network.json`。

场景中的 cluster_config 相对场景文件解析；命令行全局 `--config /absolute/cluster.json` 可以覆盖它。GPU trace 路径也相对场景文件解析。输出为独立 runs/runtime-* 目录，含源场景、展开配置、构建/输入指纹、daemon 日志/退出状态、事件流和完整结果。

运行前检查源代码及编译时 NS-3 路径，源码变化时要求重建，避免无意运行旧二进制。`--wall-timeout` 是宿主机运行预算，模拟截止由场景 time_limit_ps 控制，二者不等于任务 SLA。

## 场景结构

- schema_version=1。
- cluster_config：节点、GPU、模型和安装路径来源。
- node_overrides：覆盖初始 CPU 核数和主存容量（ram_bytes）；在实验开始前生效。
- gpu_memory_limits：GPU 显存准入限额，不能大于集群声明容量；不会改写 GPU 微架构。
- network：transport=tcp；links 显式指定 src、dst、rate_bps、delay_ps。每条连接是双向对称的 point-to-point 链路，NS-3 全局路由负责多跳。
- hosts：额外网络/CPU 节点，默认 host；工作节点来自集群配置。
- traces：命令列表 path 与声明兼容的 profiles。声明不代表已对真实硬件校准；命令列表和关联 kernel 文件必须存在。
- jobs：唯一 id、tenant、arrival_ps、可选 deadline_ps 及 stages。
- scheduler：当前只开放 fcfs_feasible。

作业内 stage id 唯一，depends_on 引用同一作业内的前置阶段。循环、未知依赖、未知资源、错误字段与不能满足的容量请求在启动模拟器前拒绝；循环迭代需要显式展开为有限 DAG。

## CPU 阶段

kind=cpu，node、duration_ps、cpu_cores，ram_bytes 可选。就绪后申请 CPU 和主存，完成后一次释放。duration_ps 是模型的服务时长，不是墙钟时间，也不是 CPU 指令级仿真。增加核数会改变准入和排队，当前不会自动缩短某阶段的服务时长。

## GPU 阶段

kind=gpu，trace 引用 traces，gpu_groups 指定候选组；可配置 cpu_cores_per_gpu、ram_bytes_per_gpu、vram_bytes_per_gpu。

例如 `gpu_groups: [["gpu-0", "gpu-1"]]` 要求同时预留两个 GPU，以及各节点上汇总后的 CPU/主存。资源检查全部通过才更新账本；失败不占部分 GPU。每个 rank 在独立 Accel-Sim 实例执行同一绑定 trace，阶段等待所有 rank 完成后释放整组资源。这是 rank 组与阶段屏障，尚未实现集合通信。

当前 GPU 独占；显存额度是声明的请求配额，不是从所有 trace 自动推导出的实际分配。主存账本也是请求配额，不包括模拟器宿主进程内存或 NS-3 协议对象的内存。无job.lease时配额按阶段预留/释放；配置job.lease后跨阶段保留声明的资源额度，详见下文常驻租约。实际权重装卸及细粒度缓冲区生命周期尚未建模。模板资源请求需要后续采集/校准。

input_stages 可声明直接网络依赖；其接收节点必须覆盖所有候选 GPU 组的节点。时序依赖与数据位置约束分开，系统不会自动给任意 GPU 放置补充数据搬迁。不声明 input_stages 的 GPU 阶段按独立 trace 模板执行。不同 profile 共用 trace 必须显式声明兼容；混合 profile 的同一 gang 暂不开放。

## 网络阶段

kind=network，dst、bytes，以及 src 或 src_stage/src_rank 中的一种。src_stage 必须是已完成的直接 GPU 依赖，实际源节点由此前选择的 GPU rank 决定。可配置源节点 cpu_cores/ram_bytes 预留。

TCP 连接、流控、分段、队列竞争及传输由 NS-3 执行。发送端入队不算完成；接收端 bytes 全部到齐后，才解锁下一阶段。网络服务的 CPU/主存需求默认零，需按模板显式建模；目前没有独立 H2D/D2H、PCIe、NVLink 或 RDMA 后端。

## 调度与状态

作业到达、依赖完成及资源释放触发调度。就绪阶段按首次 ready_ps 排序，同刻按场景声明顺序保持稳定；逐个选择第一个可原子预留的候选组。不可行阶段等待，可行阶段可以越过暂时阻塞项，因此是 FCFS feasible 基线，而不是严格队首阻塞。

阶段为 pending/running/done；ready、start、done、rank_done、resource_wait、job_done 等事件带序号与真实模拟时间。GPU 边沿由 NS-3 队列推进，内部下一事件不作为 Agent 的未来完成时间。调度沿用 NS-3 同刻插入顺序，完整的统一决策屏障与在线策略接口仍待实现。

`events.jsonl` 在每个运行时事件发生后刷新，可用于查看进展和诊断被终止的运行。它是观测记录，不是可执行的 Agent 控制 API。成功结果必须全部作业完成且资源账本清空；失败或虚拟时间上限记录未完成作业，不能伪造成功释放/完成。失败报告的资源快照表示停止前状态，退出时受控进程会清理。

## 指标与范围

结果包含 job JCT、阶段等待、收发字节、租户完成数、完成/未完成数、CPU/主存/显存峰值、GPU 原生边沿和核心周期、执行区间时间及预留时间。预留时间包括等待组内慢 rank，执行区间占比不等于 SM occupancy 或有效 FLOPS 利用率。

JCT 从作业提交到所有阶段结束；均值和分位数只包含完成作业，同时必须检查失败状态和未完成数。少样本 P95/P99 仅供诊断，不能作为论文尾延迟结论；不可据此把失败运行评为优于完整运行。当前没有归一化 slowdown、租户公平性目标或最终 SLA 优化策略。

## 验证入口

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
./scripts/test-runtime.py
./scripts/test-runtime.py --gpu
./scripts/test-gpu-reuse.py
```

快速套件验证 RAM 排队、fork/join、并发 TCP、带宽变化、CPU 容量改变等待和虚拟超时的未完成统计。--gpu 加入 3 作业/9 阶段/5 kernel 的真实 GPU 综合场景；详细参考模式较慢。

本阶段还修复了统计 epoch 的指令计数归零而 deadlock 比较基线未归零导致的误报。检测仍开启，连续 5 个任务回归通过。原有源码修改保留，并导出增量补丁。


## 常驻租约与闭合预算

### 输入

```json
"lease": {
  "gpu_group": ["gpu-0"],
  "vram_bytes_per_gpu": 131072,
  "cpu_cores_per_gpu": 0,
  "ram_bytes_per_gpu": 65536
}
```

整数单位：CPU 核数、B。固定组要求唯一、同 profile；GPU stage 的候选组必须等于此组。stage.vram 请求不得超过 lease 覆盖值，不重复计费。

### 展开与资源闭包

展开器为每节点派生 stage_host_budget，CPU与RAM各取所有阶段请求的最大值。GPU阶段按本节点 rank 数聚合；network按照实际来源节点。job准入请求=常驻额+stage预算，一次检查所有GPU/节点，失败不变更任何账本。

这里“最大值”不是并发阶段之和；内部阶段可能为此串行运行。该保守策略保证有限DAG可单阶段推进，避免后续跨节点资源的循环请求。stage budget不是 raw 可随意填的字段。

### 状态与归属

```mermaid
stateDiagram-v2
    [*] --> waiting
    waiting --> active: 原子准入成功
    active --> active: 内部阶段借用和归还
    active --> released: 所有阶段完成
    active --> diagnostic: 故障或超时
    released --> [*]
```

LeaseOwner=总 stage 数+job序号，与 stage owner 不重叠。Owns 检查GPU归属；currentStage检查执行占用。GPU完成只释放内部执行槽，不释放lease。所有CPU/TCP尾阶段完成后才释放整个lease。

### 事件与指标

lease_wait、lease_acquired、lease_released 加入 events.jsonl。Job结果含 lease.status/start_ps/release_ps/stage_host_budget。GPU.reserved_ps 包含CPU/通信间隙；active_execution_ps 仅包含已完成rank执行区间，两者不能等同SM利用率。

cpu_used/ram_used 是预留额度，包含尚未执行的阶段预算，不是物理CPU忙碌或宿主机RSS。失败的停止快照可有 active 租约，用于诊断；退出清理进程，但不伪造成功的释放事件。


数据与trace来源约束见[数据协议](DATA.md)。
