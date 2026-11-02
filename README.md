# 智算网络联合仿真 Agent

基于NS-3与Accel-Sim的计算—网络联合仿真研究。基础时钟、DAG/TCP和资源租约已建立；候选通信调度算法尚未实现，创新性与性能仍待验证。

**新窗口从 [docs/START_HERE.md](docs/START_HERE.md) 开始。** 无需遍历历史文档。

| 要做什么 | 唯一入口 |
|---|---|
| 继续开发、确定下一步 | [交接与下一任务](docs/START_HERE.md) |
| 确认已经实现什么 | [当前状态](docs/STATUS.md) |
| 向导师说明研究与算法 | [完整说明书](docs/项目完整说明书.md)（方法在第9章） |
| 查场景格式和租约 | [运行时](docs/RUNTIME.md) |
| 查时钟RPC | [时钟协议](docs/CLOCK_PROTOCOL.md) |
| 查数据与trace边界 | [数据协议](docs/DATA.md) |
| 查历史执行、失败与复现 | [步骤索引](docs/步骤说明文档/00_索引.md) |

## 基础检查

```bash
./scripts/project validate
./scripts/project doctor
./scripts/project status
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

`doctor`表示环境检查，不表示完整系统就绪。构建、GPU服务和场景复现命令见完整说明书第13章、运行时文档与对应步骤。

## 代码与数据位置

`src/ai_cluster_agent/`：CLI、配置、数据编译、预检与服务管理；`adapters/ns3/`：参考时钟场景和DAG/TCP运行时；`runtime/`：资源管理；`configs/`：场景；`scripts/`、`tests/`：构建和验证。

`data/`：原始数据；`workloads/`：派生产物和模板；`runs/`：运行证据；`baselines/`、`patches/`：源代码快照和补丁。`agents/`是后续扩展位置，目录存在不等于RL/LLM已经实现。
