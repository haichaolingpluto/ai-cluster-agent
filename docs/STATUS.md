# 当前实现状态

更新：2026-10-13。下一任务以[START_HERE](START_HERE.md)为准；研究与算法以[完整说明书](项目完整说明书.md)为准。

## 已实现与历史证据

- GPU多时钟域皮秒参考推进；NS-3真实TCP/DAG、确定性FCFS-feasible、GPU整组原子预留、跨阶段常驻租约和闭合CPU/RAM预算。
- 原始五表下载/散列核验、标签隔离、trace来源和架构标签检查。数据审计最终得到24,937个结构候选，其中跨主机17,854、bert标签7,761；单PyTorchWorker角色bert的2/4/8卡子集共306个。
- 历史CPU/TCP、GPU连续任务、租约与异构模型联通回归通过；数据审计阶段33项Python检查通过。具体日期、命令及证据见[步骤索引](步骤说明文档/00_索引.md)，不是本次文档清理重新跑出的结果。
- 审计产物：`runs/data-audit-20261013-v2/`。候选仅证明结构条件，不证明同步训练、Gang执行或通信阻塞。

## 尚未实现或验证

- 历史代理导入器仍保留task→job、GPU取整和固定微基准映射，供旧回归使用；新job级入口独立且旧编译器拒绝其schema。新入口尚无已验证AI训练模板，不能直接运行主论文训练负载。
- AllReduce、统一同刻决策屏障、在线通信控制、轻量反事实推演及第9章算法尚未实现；RL/LLM可选，非当前主线。
- 没有PCIe/NVLink/RDMA或通信SM/HBM竞争模型；A100使用Volta70 trace的跨ISA回放，硬件准确度未验证。
- CPU是服务时长模型，GPU执行区间比例不是SM利用率。资源额度不等于实际权重装卸。最大支持规模未实测。
- 原始统计不提供生产GPU指令与逐阶段通信，不能恢复原生产执行；job提交字段与最早task启动相等，不能用差值当真实排队。
- 原scratch墙钟脚本是旧基线，新运行时不使用它取GPU执行时间；`cosim_ready=false`仍正确。

## 第13步历史实测（2026-10-13）

- 新增`job_workload.py`及`import-jobs`/`validate-ai-template` CLI。保留job/全部roles/声明逻辑instances及原始资源字符串，缺失/分数GPU拒绝整job，不读取未来标签生成阶段。原观测实例身份、放置、起止、状态及分配GPU类型仅保存离线标签。
- 新增AI模板契约的来源/散列、rank资源覆盖、计算架构与kernel散列、通信字节及因果DAG检查。区分verified_template、synthetic_template、unbound；校验报告是待审查的外部声明，不能自动证明捕获真实性。本次未新增真实verified AI资产。
- 真实候选表共24,937行，默认单PyTorchWorker/bert/2,4,8卡筛选再次确认306个；按到达/job_name前缀导入12个（全部unbound）。严格模式无模板时拒绝所选job、CLI退出2；重复导入四个产物字节一致。
- 46项Python测试通过，其中13项新增检查；包括既有代理、资源/架构、场景及审计回归。首轮隔离断言误判模板status字段已修复，失败日志保留。原始四张导入源表及审计summary/候选表散列核验通过。
- 证据：`workloads/derived/job-candidates-step13-v2/`、`workloads/derived/job-candidates-step13-v2-repeat/`、`workloads/derived/job-candidates-step13-strict/`、`runs/job-candidates-step13/`；复现与边界见[第13步](步骤说明文档/13_job级候选映射与模板契约.md)。未重跑GPU/NS-3仿真，未实现集合通信或候选调度算法。后续进入第14步，当前任务详见START_HERE。


## 本次变化（第14步部分验证，2026-10-13）

- 新增`training_capture.py`、`scripts/capture-training.py`和8项训练捕获检查，实际运行2-rank PyTorch 2.7.0+cu126/Gloo CPU训练，MLP 8→16→4、batch=4、2次迭代、SGD/MSE、seeded随机输入。保存前向/反向CPU profiler、梯度归约、更新、依赖和来源SHA。
- 独立校验七类证据通过，且使用`python3 -S`重跑无需torch的校验。212个FP32梯度，每rank每次集合操作输入848字节；梯度均值及SGD副本一致。重复捕获的配置、两rank数值日志和源码字节相等；不声称真实profiler时间戳确定性。
- 完整54项Python检查通过，无跳过；既有GPU架构/模板/代理/场景检查保持通过。CPU捕获manifest通过实际CLI被GPU模板校验和导入入口拒绝（退出1），未发布错误导入目录。真实2-job重新导入仍unbound，与第13步前缀一致；原始导入源表SHA仍匹配。
- **GPU模板验收未完成**：`torch.cuda.init()`退出1，报告无NVIDIA驱动；CUDA设备数0，nvidia-smi和/dev/nvidia*缺失。现有25个commandlist来自ubench/Rodinia；未找到带所需2-rank训练通信证据的资产。有限官方资料检查不等于证明全网没有合适trace。没有升级模拟器或批量下载trace。
- 证据：`workloads/derived/training-capture-step14-cpu-final/`、`-cpu-repeat/`、`workloads/derived/job-candidates-step14-unbound/`、`runs/training-capture-step14/`；命令及限制见[第14步](步骤说明文档/14_训练捕获与GPU模板绑定验证.md)。CPU观测明确不可绑定GPU，不生成AI模板或GPU阶段时长；集合通信模拟器和co-simulation仍未实现/启用。
- 下一任务继续完成第14步的GPU SASS来源与契约资产，不能提前进入模板已验证的假设；具体入口以START_HERE为准。


## 第14步续：GPU片段合成回退（2026-10-13实测）

- 用户确认没有已有2-rank训练trace目录或下载地址。进一步检查官方多GPU研究及预收集trace入口，未取得有完整rank/训练/通信来源的资产；不声称证明全网无此类trace。GPU硬件前提仍不满足。
- 新增`synthetic_training_template.py`及`build-synthetic-training-template.py`，从现有Rodinia2.0-ft/backprop两kernel建立明确synthetic的2-rank GPU片段模板。原指令实际存在（280,576/90,135记录、SM70），源表/trace不复制不改写。rank复制、AllReduce依赖/1024字节和fixture资源都是明确人工参数。
- 实际CLI模板验证通过；独立合成job绑定为synthetic_template。给真实bert候选提供该模板，重新导入2个仍全部unbound且与第13步前缀相等。原源码包含CPU侧计算，board和捕获源码对应未验证，不能称为完整GPU训练或verified模板。
- 59项Python检查通过（本次新增5项），验证header-only拒绝、合成绑定、禁止覆盖、非法verified升级/trace修改及精确请求不匹配。证据在`runs/training-template-step14-synthetic/`与`workloads/derived/backprop-fragment-synthetic-step14/`、`-step14-bound/`、`job-candidates-step14-synthetic-unbound/`；过程与精确命令追加在第14步说明。
- 真实GPU训练验收仍待外部硬件/有来源资产；CPU捕获及合成回退的本地可执行工作已完成。没有实现AllReduce模拟器或启用co-simulation。当前下一任务仍按START_HERE，不将合成绑定当作真实训练恢复。

## 第15步：外部论文阅读汇总（2026-11-02）

- 新增[第15步论文阅读汇总](步骤说明文档/15_MobiHoc22论文阅读汇总.md)，基于 MobiHoc ’22 论文原文整理标题、作者、摘要、发表信息、系统模型、RAR 通信争用模型、RAR-DDLS 优化问题、SJF-BCO 算法、理论保证、仿真设置、结果和局限。
- 该文是外部参考资料，不代表本项目已经实现其算法、通信模型或真实训练仿真；本项目当前研究目标和第14步 GPU 资产边界保持不变。


## 第14步续：训练资产只读审计（2026-11-02）

- 新增 `scripts/audit-training-assets.py` 和 `tests/test_training_asset_audit.py`，区分源码候选、单应用计算trace、rank标记和collective标记，不会自动把源码升级为模板。
- 当前扫描发现59个训练/AllReduce相关源码候选（含5个MLPerf training入口、6个DeepBench/AllReduce候选）和26个可读commandlist；rank/collective标记均为0，rank级训练SASS、两rank通信捕获、可绑定AI模板均为false。
- 2026-11-02重新探测仍为CUDA设备0、`torch.cuda.init()`缺少NVIDIA驱动；60项Python检查通过。证据在 `runs/training-capture-step14/training-assets-20261102-v2.json`、`environment-20261102.json` 和 `unit-tests-20261102.log`。
- 本次只完成资产审计，没有修改旧模板、原始数据或模拟器，没有启用AllReduce/co-simulation。第14步真实GPU验收仍阻塞于外部GPU或有来源SASS资产。


## Windows + WSL2迁移准备（2026-11-02）

- 已新增 `docs/WINDOWS_WSL2_MIGRATION.md`，说明独立Ubuntu-22.04发行版、GPU验证、源码/改造版Accel-Sim迁移、路径重写和重新构建顺序。
- 用户当前 `wsl -l -v` 仅有 `docker-desktop`；尚未在Windows主机执行Ubuntu安装或GPU映射验证。本项目仍以Linux/WSL环境为目标，不改为原生Windows/MSVC。
- 迁移后的真实GPU捕获仍需至少两个可见CUDA设备及架构匹配的SASS来源；本次没有改变第14步GPU模板阻塞状态。
- 已新增 `scripts/relocate-config.py`，可从 `configs/local.json` 生成 WSL 路径副本且不覆盖源配置；路径工具测试和全量61项Python测试通过。


## Windows主机实测反馈（2026-11-02）

- 用户已安装并进入 Ubuntu-22.04 WSL2；内核为 `6.18.54.1-microsoft-standard-WSL2`，`/dev/dxg`存在。
- `/usr/lib/wsl/lib/nvidia-smi`成功识别一张 `NVIDIA GeForce RTX 4060 Ti`，Windows→WSL2 GPU映射已通过。
- 当前设备数为1，仍不满足第14步2-rank多GPU捕获条件；需要先获取计算能力并确认Accel-Sim模型匹配。下一步为WSL依赖安装、PyTorch CUDA探测和单卡捕获链路验证。
