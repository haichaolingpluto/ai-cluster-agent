# 第34步：RSCS 三 owner 有利机制压力条件实验

日期与状态：2026-12-29，预设网格全部完成。结果是探索性 CPU/synthetic 机制压力实验。

## 1. 目的和解释范围

本步围绕 RSCS 的设计目标，系统增加一个、两个和三个 GPU 占用者共同阻塞等待作业的场景，并交叉设置对称/非对称通信服务与集中/分散后续队列压力，检查释放集合引导在哪些条件下最有作用。目标是识别算法的**有利适用条件**，不是估计这些条件在真实集群中的出现概率。

所有 12 个预设单元和全部 seed 都保留。结果中按网格内平均 JCT 差异指出最佳格，但它是在看完完整网格后识别的；该格区间没有校正 12 格选择造成的多重比较，必须由独立 seed 复现后才能作为确认性结论。

## 2. 场景和算法协议

网格为 owner 数 `{1,2,3}` × 服务 `{symmetric, asymmetric}` × 队列压力 `{focused, distributed}`，每格 20 个配对 seed，共 240 个窗口。每窗 12 个初始双 GPU owner、36 个等待作业、24 张虚拟 GPU。输入在运行算法前一次冻结；本步 SHA-256 为 `5ec17745aa21ffb44d3f72c177767bb4d5d3f0084ab6358a2a45419844e3f294`。

- owner 数由队首六个等待作业的固定 GPU 需求定义：1 owner 格含六个单 owner 等待作业；2 owner 格含三种 owner pair、各重复两次；3 owner 格含相同 owner triple 的六个等待作业。
- `symmetric` 给初始 owner 相同量级通信量；`asymmetric` 固定 owner 9/10/11 通信量级为 8192/32768/65536 bytes/rank，其余 owner 为 32768 bytes/rank，再加同 seed 的小幅配对扰动。
- `focused` 将其余 30 个等待作业中的 24 个分别放置到队首六个目标作业涉及的 owner ID（每个后续作业单独关联一个 owner），另外 6 个放在其他 owner；`distributed` 将其余等待作业轮转放在 12 个 owner ID 上，每个后续作业也只关联一个 owner。
- owner ID 与队首目标组在生成规则中固定。普通搜索 `search_all` 按活跃作业 ID 顺序枚举候选；RSCS 根据等待作业所需 GPU 反查 owner。这个设计刻意压力测试“有限普通候选列表未覆盖关键 owner、释放集合引导能把目标 owner 放进候选池”的情况。因此它是偏向检验 RSCS 机制上界的压力条件，不表示任意 ID 顺序或自然工作负载都能取得相同结果。
- 同一输入运行 `fifo`、`shortest`、`gpu_release`、`inherit`、RSCS `release_set` 和 `search_all` 六种策略。搜索参数统一为 `k=6`、`l=3`、候选上限 7、相同预测器/评分器/事件上限/老化规则。RSCS 与 `search_all` 每个搜索快照都审计候选数，所有实际 pool-count mismatch 为 0。因轨迹后续会分叉，各策略走到的快照数和候选平均数不同；公平性约束是每个给定快照上的两池候选数一致。
- 主指标为每窗平均 JCT；同时报告每窗作业 JCT P95、makespan、20 个 seed 配对差、10,000 次配对 bootstrap 描述区间及胜/平/负数。RSCS 差值均为 `release_set − reference`，负值代表 RSCS 更低。

## 3. 网格内最佳格：三 owner、对称服务、集中队列

这是 12 格中 RSCS 相对同预算 `search_all` 的平均 JCT 降幅最大的一格。单位均为合成微秒；每行是该格 20 个 seed 的均值。

| 策略 | 平均 JCT | 平均 P95 JCT | 平均 makespan | 相对 RSCS 的平均 JCT 变化 |
|---|---:|---:|---:|---:|
| `fifo` | 324.491 | 526.500 | 590.750 | RSCS 低 93.885（28.93%） |
| `shortest` | 286.602 | 586.025 | 612.700 | RSCS 低 55.996（19.54%） |
| `gpu_release` | 286.221 | 579.250 | 605.925 | RSCS 低 55.615（19.43%） |
| `inherit` | 270.795 | 521.900 | 551.325 | RSCS 低 40.189（14.84%） |
| 同预算 `search_all` | 270.881 | 528.700 | 591.125 | RSCS 低 40.274（14.87%） |
| **RSCS `release_set`** | **230.606** | **505.250** | **569.500** | — |

相对同预算 `search_all` 的配对比较：平均 JCT 差 −40.274 合成微秒，改善率 14.87%，95% 配对 bootstrap 描述区间 [−43.067, −37.041]，20 胜/0 平/0 负。P95 差 −23.450（改善 4.44%，区间 [−32.150, −17.575]，20/0/0）；makespan 差 −21.625（改善 3.66%，区间 [−26.650, −17.575]，20/0/0）。在该预设压力格中，三个指标都同向改善。

## 4. 完整网格：RSCS 相对同预算普通搜索

| Owner | 服务 | 队列压力 | 平均 JCT 差（μs） | JCT 降幅 | 95% 配对区间（μs） | 胜/平/负 |
|---:|---|---|---:|---:|---:|---:|
| 1 | 非对称 | 分散 | −0.081 | 0.04% | [−0.285, +0.103] | 11/3/6 |
| 1 | 非对称 | 集中 | −10.154 | 4.41% | [−10.797, −9.466] | 20/0/0 |
| 1 | 对称 | 分散 | +0.240 | −0.10% | [−0.082, +0.559] | 9/0/11 |
| 1 | 对称 | 集中 | −11.958 | 4.99% | [−12.724, −11.192] | 20/0/0 |
| 2 | 非对称 | 分散 | +2.632 | −1.08% | [+1.869, +3.428] | 0/0/20 |
| 2 | 非对称 | 集中 | −6.396 | 2.54% | [−8.488, −4.283] | 17/0/3 |
| 2 | 对称 | 分散 | +4.190 | −1.67% | [+3.261, +5.198] | 0/0/20 |
| 2 | 对称 | 集中 | −7.860 | 3.05% | [−10.514, −5.142] | 18/0/2 |
| 3 | 非对称 | 分散 | +4.454 | −1.80% | [+3.385, +5.487] | 1/0/19 |
| 3 | 非对称 | 集中 | −31.485 | 11.81% | [−34.986, −27.697] | 20/0/0 |
| 3 | 对称 | 分散 | +3.599 | −1.41% | [+2.932, +4.230] | 1/0/19 |
| 3 | 对称 | 集中 | **−40.274** | **14.87%** | **[−43.067, −37.041]** | **20/0/0** |

负结果不能省略：三个 owner 的分散队列两格和两个 owner 的分散队列两格中，RSCS 的平均 JCT 都高于 `search_all`（按本模型的配对描述区间）。这说明多 owner 本身不够；队列中后续作业是否集中竞争同一批 owner 是关键条件之一。一个 owner 的集中压力格也有 4.41%–4.99% 的改善，说明搜索收益不全是多 owner 排列收益。

## 5. 核验、复现与证据

共执行 240 × 6 = 1,440 个策略窗口。每个窗口所有 48 个作业完成；GPU lease 无重叠；共享链路 send/receive 配对和串行检查通过。RSCS/search_all 候选数逐决策核验 mismatch 为 0。记录没有被按结果筛选或删减。

本轮文档收尾时没有重跑已存在的 1,440 个策略窗口，避免重复覆盖实验；对脚本执行 `py_compile`，相关 22 项单元测试全部通过，`git diff --check` 通过。没有遇到需要修复的实验运行失败；失败条件由脚本中的完成数、lease、串行链路和同快照候选预算断言检查。

复现命令（输出必须使用新目录）：

```bash
cd /home/haichao/projects/ai-cluster-agent
PYTHONPATH=src python3 scripts/benchmark-release-owner-count-step34.py \
  --output runs/release-owner-count-step34-replay
python3 -m py_compile scripts/benchmark-release-owner-count-step34.py
PYTHONPATH=src python3 -m unittest \
  tests.test_release_fair tests.test_release_search tests.test_release_attribution -v
git diff --check
```

证据文件：

- [预先冻结的 240 窗口输入](../../runs/release-owner-count-step34/input/windows.json)
- [协议和输入散列](../../runs/release-owner-count-step34/protocol.json)
- [全部逐窗策略指标](../../runs/release-owner-count-step34/windows.csv)
- [12 格 × 6 策略汇总](../../runs/release-owner-count-step34/cell-summary.csv)
- [配对差、区间和胜平负](../../runs/release-owner-count-step34/paired-contrasts.csv)
- [逐决策候选预算审计](../../runs/release-owner-count-step34/candidate-budget-audit.csv)
- [完成与资源核验](../../runs/release-owner-count-step34/verification.json)

## 6. 导师汇报建议和限制

面向非项目成员的名词、任务流程、时间来源和参数说明见[第34步导师汇报说明](../导师汇报-第34步RSCS实验说明.md)。

可以这样表述：

> 我针对释放集合机制构造并预先固定了 1/2/3 个占用者、通信服务对称性及集中/分散队列负载的 12 格合成压力网格。最有利格是三 owner、对称通信、集中队列：RSCS 在 20 个配对窗口中的平均 JCT 相对同预算普通搜索降低 14.87%，P95 降低 4.44%，makespan 降低 3.66%，三个指标都是 20/20 窗口更好。完整网格也显示，分散队列条件下 RSCS 会落后 1.08%–1.80%，所以该收益依赖目标 owner 的后续竞争压力，不能外推成普遍收益。当前这是 CPU/synthetic 机制压力结果；最佳格是从 12 格中事后识别的，需要独立 seed 复现和真实工具联动。

压力场景的目标 owner ID 位于普通搜索字典序候选靠后位置，这会让固定 7 候选的 `search_all` 更难覆盖它们，而 RSCS 会根据等待作业需求直接生成相应 owner 顺序。因而本步展示的是候选生成机制在有限预算下可能取得的有利上界条件，也存在对候选枚举顺序敏感的限制。论文可以把它作为适用条件/机制压力结果；不能把 14.87% 写成生产集群平均提升，也不能把事后最佳格的区间当作选择校正后的确认性区间。

## 7. 论文风格对比图

图表由 `scripts/plot-release-owner-count-step34.py` 从本步冻结的 `cell-summary.csv` 和 `paired-contrasts.csv` 直接生成，未重新运行 1,440 个策略窗口。建议向导师按“最佳格全基线 → 完整网格 → 配对区间”的顺序展示：

1. [最佳格六策略三指标分组柱状图（SVG）](../../runs/release-owner-count-step34/analysis/best-cell-baselines.svg)：展示三 owner、对称服务、集中队列下 FIFO、Shortest、GPU-release、Inherit、`search_all` 和 RSCS 的平均 JCT、P95 JCT、makespan。
2. [12 格 JCT 改善率热图（SVG）](../../runs/release-owner-count-step34/analysis/grid-improvement-heatmap.svg)：正值表示 RSCS 相对同预算 `search_all` 更快，保留分散队列中的负值退化格。
3. [12 格配对差异及区间图（SVG）](../../runs/release-owner-count-step34/analysis/grid-contrast-search-all.svg)：点为配对均值差，横线为 95% 配对 bootstrap 描述区间，右侧同时标出胜/平/负。

图表清单和输入/输出 SHA-256 记录在 [`figures.json`](../../runs/release-owner-count-step34/analysis/figures.json)。SVG 是论文排版优先的矢量格式；图中均注明 CPU/synthetic、合成 μs、事后选格和 `search_all` 非全局 oracle 等边界。

复现绘图：

```bash
cd /home/haichao/projects/ai-cluster-agent
python3 -m py_compile scripts/plot-release-owner-count-step34.py
python3 scripts/plot-release-owner-count-step34.py --root runs/release-owner-count-step34
git diff --check
```

## 8. 代码与数据存档

2026-12-30，归档标记 `rscs-step34-20261230`。本次只保存已有文件、核对数据并运行单元测试，没有重新执行实验。原有 `.gitignore` 默认排除运行结果和原始表，因此按以下范围单独纳入证据，保持历史目录和文件名。

- 仓库保存源码、测试、配置、文档以及第32、33、34步的完整结果目录（分别为 88、485、1,451 个文件）。第33步使用第32步的冻结输入。第34步包括全部 1,440 份压缩轨迹、逐窗数据、预算审计和三张图。
- 第21至31步选存 101 个文件，包括冻结输入、核验记录、结果表与图。具体文件及代码的逐项散列见[归档校验清单](34_归档校验.sha256)。[原始表来源清单](../../data/cluster-trace-gpu-v2020/download-manifest.json)记录本机现有的 job、task 两张表及压缩包；其中绝对路径只描述归档时的位置。按项目原始数据规则，大表和早期大轨迹不进 Git。
- 本地完整包 `rscs-data-runs-20261230.tar.gz` 包含归档时 `data/` 和 `runs/` 的 3,299 个文件，已用 `tar --compare` 与原目录核对。包的 SHA-256 为 `10eb657e077aa50e757c6349d51c591c22b784a78d1140910c5a29455b88caa4`。此包单独保管；只克隆仓库即可查看第32至34步全套证据。

核验结果：第32至34步核验文件记录的 16 项输入、协议与表格散列相符；第34步全部压缩轨迹与逐窗表中的策略、条件、完成数和三项指标一致；两张原表和两个压缩包的散列相符。88 项 `test_release*.py` 测试通过。CSV 原有 CRLF 换行按字节保留；代码和汇报稿中已有的文件末尾空行原样归档，避免破坏第29步记录的源码散列。

在仓库根目录用独立目录校验快照，避免修改当前工作区：

```bash
git worktree add --detach ../rscs-step34-check rscs-step34-20261230
cd ../rscs-step34-check
sha256sum --quiet -c docs/步骤说明文档/34_归档校验.sha256
PYTHONPATH=src python3 -B -m unittest discover -s tests -p 'test_release*.py' -q
```

如需早期完整运行记录，从本地备份目录执行以下命令，解包至新目录。如只需恢复原始两表，可在新检出目录运行 `python3 scripts/fetch-pai-tables.py --tables job task`。

```bash
sha256sum -c SHA256SUMS
mkdir recovered-evidence
tar -xzf rscs-data-runs-20261230.tar.gz -C recovered-evidence --keep-old-files
```

下一项仍为[独立种子复验与候选顺序敏感性检查](../START_HERE.md)，另建目录保留本次快照。

[返回步骤索引](00_索引.md) · [当前状态](../STATUS.md) · [执行入口](../START_HERE.md)
