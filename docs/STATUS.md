# 当前实现状态

[前置条件图](prerequisites.png)展示通信竞争示例；研究流程图保留为研究边界参考。当前执行入口和下一项任务见 [START_HERE](START_HERE.md)。

## 当前核对结果（第34步，2026-12-29）

第34步新增独立的 owner 数量压力网格，未覆盖第26—33步输入或结果。完整方法、命令和限制见[第34步说明](步骤说明文档/34_RSCS三owner有利机制压力条件实验.md)。

- 预设网格为 1/2/3 个 owner × 对称/非对称服务 × 集中/分散队列压力；240 个窗口（每格 20 个 seed）分别运行 `fifo`、`shortest`、`gpu_release`、`inherit`、RSCS `release_set` 和同预算 `search_all`，共 1,440 个策略窗口。所有作业完成、GPU lease 与串行链路检查通过，候选预算 mismatch 为 0。
- 网格内最佳格为三 owner、对称服务、集中队列。RSCS 平均 JCT 230.606 合成 μs，相对 `search_all` 270.881 低 14.87%（配对差 −40.274 μs，95% 配对 bootstrap 描述区间 [−43.067, −37.041]，20 胜/0 平/0 负）；P95 低 4.44%，makespan 低 3.66%，也均 20/20 改善。
- 不利格保留：分散队列下两个/三个 owner 的 RSCS 平均 JCT 高于 `search_all` 1.08%–1.80%。收益依赖集中竞争条件；目标 owner ID 又处在普通搜索的 ID 顺序候选靠后位置，固定预算会造成枚举顺序敏感。最佳格是在查看 12 格后识别，区间没有多重比较校正。
- 已生成三张论文风格 SVG 对比图：[最佳格六策略图](../runs/release-owner-count-step34/analysis/best-cell-baselines.svg)、[12 格改善热图](../runs/release-owner-count-step34/analysis/grid-improvement-heatmap.svg)、[配对差异区间图](../runs/release-owner-count-step34/analysis/grid-contrast-search-all.svg)。图表脚本和输入/输出散列见 [`figures.json`](../runs/release-owner-count-step34/analysis/figures.json)；仅使用冻结 CSV，未重跑实验。
- 证据目录为 `runs/release-owner-count-step34/`，输入 SHA-256 为 `5ec17745aa21ffb44d3f72c177767bb4d5d3f0084ab6358a2a45419844e3f294`。这是 CPU/synthetic 机制压力结果，不代表真实集群分布或硬件收益；独立 seed 全网格复现、owner-ID 顺序敏感性、validation/test 性能与真实工具联动尚未完成。

2026-12-30 [归档核对](步骤说明文档/34_RSCS三owner有利机制压力条件实验.md#8-代码与数据存档)：仓库保存第32至34步完整证据及早期精选数据，本地另存全部 `data/` 和 `runs/`。88 项调度相关测试通过，未重跑实验。

下一任务见 [START_HERE](START_HERE.md)：预先冻结独立 seed 全网格复现，并做 owner-ID 枚举顺序敏感性检查；之后回到资源状态通告 CPU/synthetic 因果原型。

## 历史核对结果（第32步，2026-12-29）

第31步和第32步均已完成。第32步使用独立 synthetic mechanism-stress 输入，没有改写第26—31步数据或历史结果。完整方法、命令和限制见[第32步说明](步骤说明文档/32_RSCS机制压力数据集与条件化收益分析.md)。

- 新冻结 80 个窗口、每窗 48 个 synthetic 作业，交叉比较一个/两个 GPU 占用者阻塞与对称/非对称服务时间；每格 20 个配对 seed。`inherit`、RSCS `release_set`、同预算普通搜索 `search_all` 共 240 个策略窗口，轨迹均完成，GPU lease 与串行链路配对检查通过。
- RSCS 相对 `search_all` 在单 owner 两格基本持平；在双 owner 两格平均 JCT 分别降低 25.856 和 30.333 合成微秒，20/20 窗口更快。双 owner 两格 P95 JCT 与 makespan 也较 `search_all` 低。相对 `inherit` 的均值改善在单 owner 场景也出现，因此不能把搜索本身的收益归给集合引导。
- 双 owner 场景的 baseline 轨迹平均每窗约 10–11 次存在多个 ready owner 同时阻塞同一等待作业；单 owner 场景为 0。RSCS 与 `search_all` 的发送顺序在双 owner 单元高度分歧（约 97–99%），低 owner 单元接近一致。结果仅说明这套 CPU/synthetic 机制压力模型中的条件化表现，不代表真实 trace、真实 GPU、NCCL、NS-3、Accel-Sim 或普遍集群收益。
- 22 项相关测试通过，两个新脚本 `py_compile` 通过，`git diff --check` 通过。未运行 validation/test 性能或完整回归。全部证据位于 `runs/release-mechanism-step32/`；冻结输入 SHA-256 为 `b64bd64fc9f4813128eab3a6a3b8892537da257c5ca4d87addd55cdc0bd51e41`。

下一任务见 [START_HERE](START_HERE.md)：冻结独立 seed 区间、保持四格规则和算法不变做一次配对复现；之后回到资源状态通告 CPU/synthetic 因果原型。

## 历史核对结果（第29步）

已完成 [RSCS 调度耗时分解与等价优化](步骤说明文档/29_RSCS调度耗时分解与等价优化.md)。证据见[分项图](../runs/release-cost-step29/analysis/cost.png)、[汇总表](../runs/release-cost-step29/analysis/summary.csv)、[配对比较](../runs/release-cost-step29/analysis/contrasts.csv)与[窗口影响](../runs/release-cost-step29/analysis/influence.csv)。

- 32 卡、上限 5，原 RSCS 比普通搜索多用 1.72% 调度时间，本次独立复测多用 2.05%。分段计时显示构造候选每组多用 0.504 ms，本地预测仅省 0.101 ms。历史差额对编号 18 的窗口很敏感。作业多时 RSCS 额外评了 92 个候选，作业少时少评了 1,631 个。
- 推迟复制状态、复用仍然有效的候选、直接更新预测输入后，RSCS 调度耗时从每组 17.786 降到 13.460 ms，下降 24.32%。同策略的候选、评分、动作及作业完成时间未变。相对同样优化的普通搜索平均低 1.47%，20 组中 14 组更快、6 组更慢。32 卡上限 3 仍多用 23.77%，未确认稳定优势。
- 仅限开发集 CPU 合成模拟和本机计时。84 项相关测试通过。完整回归 150 项，15 失败、6 错误，均涉及外部 Accel-Sim 命令清单缺失。未跑留出集性能或联合仿真。下一任务统一见 [START_HERE](START_HERE.md)。

## 历史核对结果（第28步）

已完成 [RSCS 搜索预算与多 GPU 调度开销实验](步骤说明文档/28_RSCS搜索预算与多GPU调度开销实验.md)。证据见 [曲线图](../runs/release-budget-step28/analysis/budget.png)、[全表](../runs/release-budget-step28/analysis/summary.csv)、[配对比较](../runs/release-budget-step28/analysis/contrasts.csv)、[同样跳过评分的对照](../runs/release-budget-step28/analysis/paired.csv)和[重放核验](../runs/release-budget-step28/verified/verification.json)。

- 复用 960 个开发作业，模拟 8、16、32 张 GPU。优化版 RSCS 上限 5 相对原 RSCS 13，每组决策累计耗时下降 8.10%、19.47%、37.64%，平均 JCT 变化 0.000%、+0.184%、−0.198%。相对普通搜索 13，三档平均 JCT 分别增加 0.022%、0.018%、0.488%。32 卡有 7/20 个窗口增加超过 1%，最差增加 4.06%。
- 双方均限制 5 个候选且跳过同一首动作的无效评分，32 卡下 RSCS 比普通搜索多用 1.72% 调度时间。尚不能认定释放集合有稳定的独立优势。主实验 2,640 个策略窗口、828,696 次决策重放一致，420 对跳过评分前后的事件完全相同。仅为 CPU 合成模拟与本机决策计时。留出集性能和联合仿真均未运行。
- 77 项相关测试通过。完整回归 143 项中 15 个失败、6 个错误，均涉及已有的外部 Accel-Sim 命令清单缺失。下一任务统一见 [START_HERE](START_HERE.md)。

## 历史核对结果（第27步）

基于第26步的 960 个开发作业，已完成 [RSCS 释放集合与普通搜索收益归因](步骤说明文档/27_RSCS释放集合与普通搜索收益归因.md)。证据见 [核验汇总](../runs/release-attribution-step27/verified/verification.json)、[配对差额](../runs/release-attribution-step27/verified/contrasts.csv) 和 [首次分歧干预](../runs/release-attribution-step27/first-choice.json)。

- 48 作业原通信量下，原 RSCS 较 `inherit` 平均节省 20.098 合成微秒，原普通搜索已节省 18.225。两种搜索相差 1.874，20 组中 RSCS 3 胜、15 平、2 负。额外节省的配对重采样描述性区间为 [−1.300, 6.963]。去掉编号 11 的窗口后方向反转。所有窗口均保留。
- 取消预算对等待队列的依赖后，上限 3、5、13 时集合引导较普通搜索平均节省 2.989、3.095、0.000 合成微秒。其他场景有退化，身份轮换对照也未显示稳定额外收益。原有改善大部分可由普通候选搜索复现，尚不能确认集合引导独立优势。
- 15 种策略与对照，1,800 个策略窗口、550,560 次发送决策，反向执行重放一致，第26步三种原方法逐项复现。额外 40 个首次分歧干预运行重复一致。70 项相关测试通过，完整回归 136 项中 15 个失败、6 个错误，均涉及缺失的外部 Accel-Sim 命令清单。仍为 CPU 合成模拟，未启用联合仿真，未运行留出集性能。

下一项任务统一见 [START_HERE](START_HERE.md)。以下是历史记录。

## 历史核对结果（第26步）

按用户要求扩大通信调度开发数据。新作业按第21步旧测试集之后的时间顺序选择，冻结 960 个开发、240 个验证、240 个测试作业。保留第21步原划分及所有旧证据。新版验证和测试只检查输入。详见 [第26步](步骤说明文档/26_扩大开发数据与通信调度机会验证.md)、[冻结清单](../runs/release-scale-step26/frozen/audit.json) 和 [核验结果](../runs/release-scale-step26/verified/verification.json)。

- 相同 960 个开发作业，保持原通信量，每组从 24 增至 48 个后，RSCS 的多发送者机会从 277/6278（4.41%）升至 350/6278（5.58%）。在候选中能选不同发送者的次数从 264 增至 326。双倍通信量的两个压力场景分别为 817/12074、1121/12074 次多发送者机会。
- 48/组原通信量下，RSCS 平均作业完成时间较 `inherit` 低 1.20%，20 个窗口中 12 个更快、2 个持平、6 个更慢。相对 `search_all` 只低约 0.11%。这批窗口仍是近批量合成模拟，不足以确认独立机制收益或硬件收益。
- 360 组策略窗口、110,112 次决策已核对。两次冻结和两次剥离宿主计时后的轨迹逐文件一致，未发现观察泄漏、GPU 或链路重叠、提前释放。60 项相关测试通过。完整回归 126 项中 15 个失败、6 个错误，均涉及外部 Accel-Sim commandlist 缺失。未启用联合仿真。

当前后续工作统一见 [START_HERE](START_HERE.md)。下文按原时间保留历史结论。

## 历史核对结果（2026-12-11，第25步）

第25步完成同一冻结 development job 的到达间隔敏感性与适用条件检查。原始结果 `runs/arrival-sensitivity-20261210/` 已存在并被只读核对，没有覆盖旧证据。独立重复和结构审计见 `runs/arrival-sensitivity-verification-20261211/`。

- 四档倍率 `1/100/1000/10000`、四个24-job窗口和七种策略全部完成，共112个窗口策略运行。倍率1的 events/jobs 与第22步 Fair结果、第24步单块结果逐项相同。
- 四窗口平均 `release_set/search_all - inherit` 为 `+1.592901/+1.312384/+1.179621/-0.574031` 合成 us。倍率10000的负差来自稀疏到达和较少可选择机会，不能写成算法普遍收益。简单 `inherit` 仍是当前最强基线。
- 未来到达排除、GPU lease不重叠、共享链路串行、send/receive匹配、release时序和重复性独立检查全部通过。重复运行去除宿主决策计时后完全一致。
- 相关目标测试51项通过。完整回归109项中15 failures、7 errors。6个error和15个failure与缺失外部commandlist `/home/a/accel-sim-framework/hw_run/ubench/11.0/l1_bw_32f/NO_ARGS/traces/kernelslist.g`有关，另1个error是CPU Gloo捕获无法解析 `127.0.0.1`。没有复制或伪造trace，不能称完整回归通过。
- validation/test没有运行性能指标。结果仍是CPU/synthetic合成时间、虚拟GPU和串行共享链路模型，不能称真实GPU、NCCL、NS-3、Accel-Sim或生产训练测量。WSL可访问的小论文PDF和大论文提纲已实际读取并核对，内容与通告机制、联合仿真、通信调度章节边界一致。

下一任务见START_HERE当前入口，转向资源状态通告的CPU/synthetic因果原型。第25步详细表格和导师汇报稿分别见 `docs/步骤说明文档/25_到达间隔敏感性与算法适用条件.md` 和 `docs/导师汇报-从小论文到第25步实验安排.md`。

本次文档审计删除了两个已被START_HERE和STATUS替代的2026-11-03旧汇报文件：`docs/项目当前进展与后续规划.md` 和 `docs/项目进度汇报.md`。步骤文档、完整说明书、协议和研究附录均保留为历史证据或当前按需材料。

## 当前核对结果（2026-11-18）

第24步已完成，下一任务见START_HERE的第25步。第21—23步证据保持不变；下文历史步骤“本次”指各自当时的验证，不当作最新完整回归结果。

- 第24步最终验证（2026-11-18）：新增独立单块评分模块、开发benchmark、核验及预测副本对照脚本。全部ready动作完整枚举，固定动作预算4且超额整体回退，不由等待组数量决定预算。每个评分快照同时计算shortest/inherit参考续策，仅所选参考控制动作；实际下一边界仍重新评分，Q只表示参考续策反事实值。
- 六种预测条件×七策略×四开发窗共168次运行。原预测单块后shortest平均JCT648.507171、单块后inherit646.899078、简单inherit646.758453（合成us）。后inherit版本相对简单inherit四窗差为[0,0,+0.5625,0]；半误差和常数收尾条件与简单inherit相同，其余条件也未优于它。完整动作域下两种候选排序的事件/完成完全相同，无集合特有收益证据。
- 具体反例：原预测窗口2在t=633.392090us仅一次偏离inherit，预测剩余完成时间和改善6.740657，但窗口实际平均JCT增加0.5625。因此“预测优于参考才切换”不能称为实际无退化保证；有限不确定性情景保护尚未实现。
- 本次51项目标测试通过；独立核验168次运行、10152次新控制器决策、532次双参考评分。最终repeat除宿主计时外完整一致，简单基线全部重放第23步结果。20组固定随机合成fixture的2302次新旧预测副本评分对照通过、120个job完成；该检查共用底层事件引擎，不是物理校准或真实流式性能实验。
- 本步历史初轮2026-11-17为49项测试通过及v1实验；随后发现并修复JSON owner键类型的观察重放问题，增加两项测试。最终所有事件/完成与v1一致。最终命令曾因自动审批服务额度耗尽未执行，2026-11-18恢复后已完成；原日志不改写。
- 最终证据：`runs/release-one-step-20261118/`，初轮：`runs/release-one-step-20261117/`；详见[第24步](步骤说明文档/24_单块评分与参考续策开发验证.md)。未运行validation/test性能指标，未重跑完整回归，未改变真实工具联动未完成的边界。当前近批量负载下尚无理由继续按同四窗叠加阈值；下一项为同ID到达密度单因素对照。

- 第23步本次：新增独立开发诊断模块、执行与核验脚本及9项测试；6种预测条件×5策略×4开发窗共120次运行。原预测五策略的全部事件/完成与第22步一致，三个不读预测的简单基线在各变体下不变。39项目标测试通过，final/repeat除宿主计时外完整一致；完整回归未重跑，validation/test没有性能运行。
- 仅原release轨迹423次选择中401次单ready、22次多ready；22次多ready均存在联合ready-owner阻塞。264个快照有多owner组。原轨迹22个多ready状态扩展当前owner长度≤3顺序，未发现比原池真实最优顺序更低的成本，不能泛化为任意负载/任意块序列无截断损失。
- 原预测release_set平均JCT648.351353；误差减半646.743260、加倍647.010141，单字段常数计算648.114857、常数收尾647.899505、双常数650.047704（合成us）。inherit始终646.758453。half_error消除窗口2退化，但search_all同步改善，仍无集合特有收益；误差幅度效果非单调，人工误差变体不是新预测器。
- 窗口2首次分歧t=152us，inherit动作已在两候选池内。持续偏好顺序的预测/真实成本排序翻转；但仅替换该块再恢复原预测release_set，成本反而更高。22处逐块干预均未改善固定原续策的真实完成成本，不能把整体退化归给一次错误动作，不能称全局最优。离线真实成本在原动作确定后计算，不回流在线策略；原动作续策副本与实际完成成本22处一致。
- 新明确限制：四开发窗口全部job均在首次通信之前到达，原/10000缩放导致近批量提交，不能声称持续到达主实验已验证。第22步匹配预算B依赖release池大小，search_all间接依赖等待组，不能称完全无等待信息消融。
- 证据：`runs/release-diagnosis-20261117/verification-final.json`、`development-final.json`、`targeted-tests-final.log`及原冻结重核验。设计、敏感性全表、首分歧成本、失败边界与复现见[第23步](步骤说明文档/23_开发集释放机会与预测误差诊断.md)。NS-3/Accel-Sim实际闭环与误差保护保证均未完成。

- 第22步本次验证：新增独立 `release_fair.py` 和开发集基准/核验脚本；仅执行冻结development的96 job、4窗口，纳入fifo/shortest/gpu_release/inherit/search_all/release_set，统一最老超时ready块保护。每个搜索快照两个候选池实际rollout次数相同，事件上限相同；实际事件数和宿主时间不保证相同。旧引擎/旧脚本未改。
- 开发集平均JCT（合成us）：shortest 648.366546，gpu_release 647.010141，inherit 646.758453，search_all=release_set 648.351353。释放集合相对inherit四窗差值为[0,0,+6.432373,-0.060771]，没有集合机制收益证据。44个配对快照（含两个策略相同轨迹）中14个候选集合相同，44个下一动作均相同；不是44个独立样本。
- 跳过只有单个合法发送者或仅基础候选的无效推演：两搜索策略平均每窗rollout 826→55.5、推演事件136745→8635。优化前后24个策略窗口的实际事件和完成记录全部一致；优化重复运行除宿主计时外一致。宿主决策时间仅为开销测量，未用于合成GPU时间。诊断模式含双池成本，不是部署开销估计。
- 本次30项目标测试通过（第21步22项+本次8项），首次29项日志保留。独立核验2538次决策、44个搜索配对快照、802次跳过以及GPU租约/发送接收因果。开发数据没有老化或预算回退触发，边界由人工fixture测试覆盖，不能宣称现实饥饿保证。未重跑完整回归，未运行validation/test性能指标。
- 证据：`runs/release-fair-20261117/`；步骤、精确命令与限制见[第22步](步骤说明文档/22_同预算搜索开发验证与开销优化.md)。本轮没有预测误差保护保证或真实工具联动结果。

当前任务只以[START_HERE 当前入口](START_HERE.md)为准。下方折叠部分为此前状态原文，历史“尚未实现”或“下一任务”不覆盖本节；第9章保留设计规格性质，不代表完整联合平台已实现。

- 本次第21步：新增 `release_inputs.py`、`audit-release-inputs.py`、`verify-release-inputs.py`；严格保留全部表内角色请求，分数实例/分数GPU/CPU角色/无效角色整job拒绝，重复身份拒绝。不改原始表、不更改旧导入器和历史结果。CPU/内存/GPU型号只保留供审计，当前模型未执行这些约束；不是通用生产作业重建。
- 本次重新计算两表 SHA 均与下载清单相符；严格2–8卡候选47,756，旧投影候选63,321。第19步192个中26个被严格规则拒绝；第20步8卡256个中34个、4卡256个中24个被拒绝。第20步24作业窗口与第19步完全重合192个，不能称独立验证。旧正负结果保留，只代表旧投影。
- 新冻结开发/验证/测试各96个，共288个新job，均在历史4/8卡前256样本的最大时间1113228之后；三个划分时间不重合、ID不相交。每划分4个24作业窗口；只检查输入，没有新调度性能或测试集调参。重复导入四文件字节一致，独立核验通过。时间分离不是统计独立性证明。
- 本次22项目标测试通过（含8项新检查：7项严格导入、1项隐藏时长/未来作业推演隔离）。没有重跑完整回归；历史80项中的15 failure/6 error仍是历史记录，不能称全量通过。证据：`runs/release-input-audit-20261117/`；设计、命令与限制见[第21步](步骤说明文档/21_输入可信度审计与新划分冻结.md)。
- 代码核对：`inherit` 已是 owner-aware；`search_all` 已有但两份旧主脚本未纳入，候选数上限相同不等于实际搜索预算相同。预测仍是 synthetic真值加扰动，epsilon无误差上界保证；旧消融和容量比较存在混杂，不能用于独立机制归因。
- 当前完成的是受限CPU/synthetic通信调度原型。单卡CUDA/SM89是历史环境证据，不能当双GPU；NS-3/改造后Accel-Sim重建、小规模联合闭环、在线控制及联合误差对照均未完成。真实双GPU捕获为可选增强，小规模实际工具联动仍是论文必需项。小论文资料存放位置未查明，本轮未接触桌面论文文件。

第21步曾指定的第22步任务现已完成；新的具体任务集中在START_HERE，不提前执行test性能实验。

<details>
<summary>截至2026-11-06的历史状态原文</summary>

更新：2026-11-06。下一任务以[START_HERE](START_HERE.md)为准；研究与算法以[完整说明书](项目完整说明书.md)为准。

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


## 第14步/第16步 WSL2 实测续验（2026-11-02）

- 在 WSL Ubuntu-22.04 项目专用 `.venv` 中安装项目 editable 包、numpy 和 torch 2.14.1+cu130；系统 Python 未用于项目 probe。
- `capture-training.py probe` 实测 CUDA 可用、设备数 1，设备为 NVIDIA GeForce RTX 4060 Ti，`torch.cuda.get_device_capability()` 为 `(8, 9)`/SM89。单卡 CUDA profiler tiny MLP 运行成功，证据在 `runs/training-capture-step14/wsl-probe-20261102.json`、`wsl-torch-direct-20261102.log` 和 `single-card-cuda-20261102/`。
- 新增 `configs/local-wsl-20261102.json` 作为迁移副本；原始 `configs/local.json` 未覆盖。副本中的 NS-3/Accel-Sim 路径在当前 WSL checkout 不存在；现有配置只有 V100/SM70、A100/SM80，均不匹配 SM89。核对证据为 `accelsim-model-check-20261102.json`。
- 本次只验证环境和单卡 CUDA 链路；没有双 GPU 训练捕获、Accel-Sim 仿真、AllReduce 运行时或真实训练模板绑定。不能把单卡或单进程结果当作双 rank，也不能标记为 V100/A100/BERT。
- 相关回归：`tests.test_relocate_config` 与 `tests.test_training_asset_audit` 共 2 项通过。更大范围旧测试在缺失迁移后外部 commandlist 时出现 5 failure/4 error，日志记录在 `runs/training-capture-step14/unit-tests-wsl-core-20261102.log`；失败原因是外部 trace 不存在，没有复制或改写 trace。


## WSL2 迁移 preflight（2026-11-02 后续）

- 使用 `configs/local-wsl-20261102.json` 执行 `scripts/project doctor`，结果 `environment_ok=false`、`cosim_ready=false`；NS-3 根目录、Accel-Sim 根目录/二进制/库、CUDA root、V100/A100 配置及 legacy CSV 均不存在。
- `scripts/project validate` 仅通过配置结构检查，并明确不代表模拟器或 Agent 已验证。
- 证据：`runs/training-capture-step14/project-doctor-wsl-20261102.log`、`project-validate-wsl-20261102.log`。下一步需在 WSL Linux 文件系统取得源码并重新构建 NS-3/改造后的 Accel-Sim，或取得外部架构匹配训练 SASS；不创建空目录、不复用旧二进制。


## WSL 训练资产审计续验（2026-11-02）

- 对迁移后的项目内 `data` 和 `workloads` 执行只读 `audit-training-assets.py`：源码候选 0、commandlist 0、rank 级训练 SASS false、两 rank collective capture false、可绑定 AI 模板 false。
- 这只说明当前 WSL checkout 没有随项目迁入训练资产；不会把源码或单卡 profiler 当作训练 trace。证据：`runs/training-capture-step14/training-assets-wsl-20261102.json` 和同名日志。
- 双 GPU 资产将在用户后续提供硬件后继续获取；当前仍保持环境验证/单卡 CUDA 结果，不进入真实模板绑定。


## 论文主路径切换（2026-11-03）

用户确认后续采用单卡 CUDA、CPU 双 rank 和明确标记的 synthetic 负载推进论文；双 GPU 真实捕获不再阻塞主路径。单卡结果仍不能标记为双 GPU、V100/A100、BERT 或真实生产训练。双 GPU/真实 SASS/Accel-Sim 作为未来可选增强。

新的下一任务是完成 CPU/synthetic 通信运行时最小闭环：固定事件因果、通信字节语义、资源预留与等待队列接口，然后实现候选调度算法和可复现实验。

## 第18步：真实工作负载驱动的基线实验（2026-11-04）

- 已下载并校验 Alibaba cluster-trace-gpu-v2020 的 job/task 表；当前使用 300 个 job/task 结构生成同一批 synthetic 作业，计算时长和通信字节由 job id 稳定散列生成，不使用历史 end_time。
- 已比较 FCFS、SJF、contention-aware 和 release-aware。当前参数下 contention-aware makespan 为 1,401,134 ps，为四种策略中最低；release-aware makespan 为 1,529,270 ps，暴露出固定保留规则导致等待过长的问题。
- 结果与边界见 docs/步骤说明文档/18_真实工作负载驱动的调度基线实验.md 和 runs/scheduling-experiment-20261104.json。该结果是 CPU/synthetic，不是 NS-3、Accel-Sim 或真实 GPU 测量。
- 下一任务：实现 RACCS 候选评分、validation 调参和冻结 test 对比；随后补充 instance/group tag/machine spec 表和消融实验。

## 第19步：释放集合反事实搜索调度实验（2026-11-06）

- 已实现 `src/ai_cluster_agent/release_search.py`：固定 GPU 放置和准入，只在共享通信链路空闲时搜索候选通信顺序；候选集合由等待作业所需 GPU 的当前占用者组成；策略快照不包含未来作业；作业只有在收尾完成后才释放 GPU。
- 已新增 `scripts/benchmark-release-search.py`，读取 Alibaba cluster-trace-gpu-v2020 的 job/task 表。job/task 文件 SHA-256 重新核验通过；只使用 job_name、start_time、inst_num、plan_gpu，未使用任何 end_time 生成执行时长。
- 为避免单 GPU 作业没有集合通信，主实验选取 192 个总 GPU 数为 2–8 的作业，分为 8 个 24 作业窗口；计算、通信、预测时间和虚拟放置均为稳定散列生成的 synthetic 字段。
- 对比 FIFO、shortest、gpu_release、inherit 和 release_set。验证集选出 k=6、l=2、epsilon=0；留出测试中 release_set 平均 JCT 1005.163 us，shortest 为 1008.751 us，gpu_release 为 1005.849 us。相对 shortest 的配对差为 -3.588 us，Bootstrap 95% 区间 [-8.330, -0.376] us；相对最强 gpu_release 的差为 -0.686 us，区间 [-2.058, 0.000] us。优势很小，不能称为全局最优或真实硬件收益。
- 新增 `tests/test_release_search.py`，目标调度和通信测试通过。完整 80 项回归仍有 15 failure、6 error，原因是既有测试引用的外部 Accel-Sim commandlist `/home/a/accel-sim-framework/hw_run/ubench/11.0/l1_bw_32f/NO_ARGS/traces/kernelslist.g` 在当前 WSL checkout 不存在；没有复制或伪造 trace。日志见 `runs/release-search-20261105-all-tests.log`。
- 详细设计、失败修复、结果、边界和复现命令见[第19步](步骤说明文档/19_释放集合反事实搜索实验.md)，结果证据为 `runs/release-search-20261105-final.json`。

下一任务是第20步：在同一冻结数据划分上做释放集合信息、预测值、老化保护和搜索深度的消融实验，并增加不同窗口规模和不同 GPU 容量的实验；通过后再决定是否接入 NS-3/Accel-Sim。双 GPU 真实捕获、真实 SASS 和真实模板绑定仍是可选增强，不得混入本 synthetic 结果。

## 第20步第一轮：消融与规模实验（2026-11-06）

- 新增 scripts/benchmark-release-search-ablation.py，在固定数据结构和 synthetic 通信模型下关闭释放集合信息、关闭预测值、关闭老化保护、限制搜索深度，并比较 4/8 虚拟 GPU 和 8/16/24/32 作业窗口。
- 消融结果没有证明稳定收益：8 个 24 作业窗口中，shortest 平均 JCT 为 1037.409 us，release_set 为 1044.639 us；无预测为 1037.906 us，浅搜索与 shortest 相同，无老化与正常策略相同。
- 规模结果有正有负。8 卡、24 作业窗口 release_set 比 shortest 高 7.230 us；8 卡、8 作业窗口低 6.580 us；4 卡、32 作业窗口低 4.450 us。当前算法对作业组合和预测误差敏感，不能写成稳定改进。
- 修复了消融脚本的配对均值错误，并将容量从窗口内最大 GPU 编号改为显式 4/8。最终证据见 runs/release-search-ablation-20261106-v2.json，过程和复现命令见第20步说明文档。

下一任务改为第21步：固定时间顺序的跨窗口验证，补充 owner-aware 强基线和带预测误差保护的评分；先确认算法是否能稳定优于强基线，再决定论文主贡献。当前仍不接入真实 GPU/NS-3/Accel-Sim，双 GPU真实捕获和真实模板绑定继续作为独立增强。

</details>
