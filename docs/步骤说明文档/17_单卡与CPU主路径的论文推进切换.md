# 第17步：单卡与 CPU 主路径的论文推进切换

日期：2026-11-03。状态：主路径已切换，双 GPU 真实捕获降为可选增强。

## 决策

用户确认后续采用单卡 CUDA、CPU 双 rank 和明确标记的 synthetic 负载推进论文，不再等待双 GPU 环境。双 GPU 训练捕获仍可在未来作为附加验证，但不作为主线阻塞条件。

## 保留的证据边界

- 单卡 RTX 4060 Ti/SM89 只用于 CUDA 环境、单卡 kernel 和 profiler 验证。
- CPU 双 rank/Gloo 只用于通信协议、梯度同步、因果事件和数值一致性验证。
- synthetic GPU 模板只用于接口、资源契约、调度器和仿真回归。
- 不把单卡、CPU、Rodinia、ubench 或 synthetic trace 标记为 BERT、双 GPU 训练或真实生产训练。
- 不从历史墙钟或 CPU 时间推导 GPU 执行时间。
- 双 GPU、真实训练 SASS、Accel-Sim 仿真和真实模板绑定作为可选增强，不影响主路径继续开发。

## 新的实现顺序

1. 用现有 CPU/Gloo 证据固定通信事件协议和统一因果顺序。
2. 实现最小 AllReduce/通信阶段运行时，先使用 synthetic 事件和明确字节语义。
3. 在单卡/synthetic 场景下接入资源预留、等待队列和释放机会测量。
4. 实现等待队列驱动的释放集合通信调度候选算法及强基线。
5. 建立 CPU/synthetic 可复现实验、消融和结果检查。
6. 双 GPU 到位后，再增加真实 GPU 捕获作为附加验证。

## 当前验收

主路径的下一项不再是取得第二张 GPU，而是完成一个可验证的 CPU/synthetic 通信运行时最小闭环，并保持现有单卡和历史证据边界。AllReduce/co-simulation 只有在事件因果和资源语义通过独立检查后才可启用。

## 第二个实现：等待队列与基线调度器（2026-11-03）

新增 src/ai_cluster_agent/synthetic_scheduler.py 和 tests/test_synthetic_scheduler.py。

第一版运行时使用明确的 synthetic 作业输入，包含到达时间、GPU 请求数、执行时长和通信字节。实现了 FCFS 与 SJF 两个基线：FCFS 按到达顺序启动，SJF 在资源可用时优先启动预计时长较短的作业。作业完成后释放 GPU，并记录到达、启动、完成和等待时长。

3 项测试通过，覆盖 FCFS 顺序、SJF 顺序、GPU 容量拒绝和资源释放。该模块只用于论文实验模型，不使用 GPU 墙钟、历史时长或真实网络测量；下一步接入通信运行时的 collective 事件和争用成本。
