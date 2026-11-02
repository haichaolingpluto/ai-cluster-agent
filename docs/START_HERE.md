# 新窗口从这里开始

这是开发入口。先读本文，再读[STATUS.md](STATUS.md)；不要默认遍历所有历史文档。

迁移参考：[Windows + WSL2 迁移指南](WINDOWS_WSL2_MIGRATION.md)。该指南尚未在用户Windows主机上实测。

## 当前目标

硕士论文候选方向：等待队列驱动的释放集合通信调度。固定准入、放置与路由，研究等待作业的完整GPU配置需求是否能改善通信调度。候选算法尚未实现，创新性尚未确认；不要将LLM/RL全流程旧方案恢复为当前目标。

## 已完成：第13步，job级候选映射与模板契约

已实现独立job级导入及有来源模板契约校验，保留全部role、原始请求与逻辑instance，不取整GPU，历史实例身份/放置/起止和状态仅进入离线标签。真实306个默认筛选候选中导入12个小样本，全部unbound；46项Python检查及重复导入验证通过。结果与复现命令见[第13步](步骤说明文档/13_job级候选映射与模板契约.md)。有候选产物不等于真实训练恢复或集合通信仿真。

## 第14步当前结果：部分验证，GPU资产仍缺失

已经实际完成2-rank PyTorch/Gloo CPU训练捕获与独立核验：2次迭代，212个FP32梯度，每rank通信输入848字节，SGD副本一致。54项Python检查通过；源码、配置、CPU计算/通信及梯度证据见[第14步](步骤说明文档/14_训练捕获与GPU模板绑定验证.md)。这是实际CPU训练观测，不能绑定GPU或称为BERT。

WSL2 GPU映射已通过，识别一张 NVIDIA GeForce RTX 4060 Ti；但当前只有1张卡，尚未满足2-rank多GPU捕获，计算能力与现有V100/A100模型也未核对。资产审计还发现了MLPerf/DeepBench训练或AllReduce源码，但没有rank级训练SASS与通信来源组合。GPU模板验收尚未完成；CPU捕获被现有GPU模板入口拒绝。原始研究候选继续unbound。

续步已建立并验证有真实SM70指令的Rodinia backprop GPU片段合成模板：2-rank复制和通信为人工构造，独立合成job成功绑定synthetic_template，真实bert仍unbound。59项检查通过。用户确认没有已有外部trace资产；本地CPU捕获与合成回退已执行，剩余真实GPU验收需外部资产或可用硬件。不能重复合成绑定后宣布第14步真实验收完成。

## 已完成：第15步，外部论文阅读汇总

已新增[MobiHoc 2022论文阅读汇总](步骤说明文档/15_MobiHoc22论文阅读汇总.md)，用于导师汇报。该文档是外部参考资料整理，不改变第14步GPU资产缺口，也不表示论文算法已在本项目实现。

## 下一任务：继续第14步，补齐GPU SASS来源与模板资产

1. 阅读[数据协议](DATA.md)、`src/ai_cluster_agent/job_workload.py`和第14步的阻碍/限制。只按需读取trace目录及现有trace检查器，不遍历历史步骤。
2. 先在 Ubuntu-22.04 安装项目依赖，执行 `capture-training.py probe` 并记录 `torch.cuda.get_device_capability()`。当前只识别1张 RTX 4060 Ti，先做单卡CUDA捕获链路和架构检查；不要将它当成2-rank多GPU模板。再核对`runs/training-capture-step14/asset-audit.json`、`training-assets-20261102-v2.json`与`capture-training.py probe`。MLPerf/DeepBench源码只能作为外部环境的捕获入口，不能作为已捕获资产。需要可读的rank级训练SASS及完整来源记录，或至少两张架构匹配GPU的捕获环境。未满足时明确报告外部依赖，不重复CPU捕获或同类合成资产来充当进展。不得重复CPU捕获后把它宣布为GPU模板成功。获取或实际捕获一个可核验AI训练计算trace与通信阶段记录。明确模型、输入形状、迭代、rank数、框架/捕获工具、硬件架构、通信操作/字节及依赖，保存来源和散列。优先小规模2-rank真实训练；不得将l1_bw或测试toy trace改名为BERT，不得从真实历史时长生成计算阶段。
3. 建立符合当前契约的模板及独立校验报告，审查trace与工作负载/rank/通信的一致性；对模板字段、证据缺失、架构不匹配、资源不匹配做有意义的负例验证。报告布尔项只表示外部证据声明，不自动证明真实性或硬件准确。
4. 在独立输出目录用实际CLI验证模板，精确匹配完整job角色资源及GPU类型，不改原始请求来适配模板。若只有明确合成负载则保留synthetic；若与bert候选不匹配则继续unbound并说明原因，不能为了绑定伪造需求或来源。没有可用捕获条件时记录实际阻碍和可复现证据。
5. 本步先完成可信模板资产和绑定；集合通信运行时、统一事件屏障及主算法另设后续步骤，未经因果验证不得启用co-simulation。

验收：至少一份有可审查真实来源、真实GPU指令的训练模板及独立核验产物，绑定/不匹配行为有实测证据，旧代理回归通过。若无真实资产，不宣布真实训练绑定成功。输出第14步说明、更新STATUS与本文下一任务。

## 按需读取，避免全量上下文

| 工作 | 读取位置 |
|---|---|
| job数据入口与模板（当前） | `src/ai_cluster_agent/job_workload.py`、`scripts/workload-data.py`、`tests/test_job_workload.py`、`src/ai_cluster_agent/trace_catalog.py`、`workloads/templates/`、`docs/DATA.md` |
| 当前训练捕获及阻碍 | `src/ai_cluster_agent/training_capture.py`、`scripts/capture-training.py`、`tests/test_training_capture.py`、`runs/training-capture-step14/`、`synthetic_training_template.py`、`build-synthetic-training-template.py`、`runs/training-template-step14-synthetic/` |
| 旧代理回归及审计（按需） | `src/ai_cluster_agent/workload.py`、`tests/test_workload.py`、`scripts/audit-pai-suitability.py`、`runs/data-audit-20261013-v2/` |
| 场景编译、资源及生命周期 | `docs/RUNTIME.md`、`src/ai_cluster_agent/scenario.py`、`runtime/resource-manager.h`、`adapters/ns3/dag-runtime.cc` |
| GPU同步 | `docs/CLOCK_PROTOCOL.md`及第02/03步 |
| 后续集合通信与控制 | `docs/protocols/通信控制接口草案.md`（未实现） |
| 研究方法与实验 | `docs/项目完整说明书.md`第8—11章；需要解析推导再读`docs/research/创新论证与解析验证.md` |

后续依次做集合通信因果运行时、统一事件决策接口、释放机会测量，最后实现候选算法和强基线。每次仅推进有明确验收的一步。

## 可以直接粘贴到新窗口

> 请在 /home/a/projects/ai-cluster-agent 继续开发。先按AGENTS.md读取docs/START_HERE.md和docs/STATUS.md，然后继续START_HERE中的第14步：补齐GPU SASS来源与模板资产。当前WSL2已映射一张RTX 4060 Ti，但GPU验收未完成。请先读取第14步阻碍证据，实际获取/捕获真实GPU指令及通信来源、建立契约资产并验证，不要只输出计划；保留旧代理回归与原始数据，无可信模板继续unbound，不伪造BERT或生产训练。完成后在docs/步骤说明文档记录过程、结果、失败修复和复现命令，并更新状态及下一任务。不要默认读取所有历史文档，也不要开展RL/LLM。
