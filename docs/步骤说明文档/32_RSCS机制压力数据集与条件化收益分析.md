# 第32步：RSCS 机制压力数据集与条件化收益分析

日期与状态：2026-12-29，已完成开发集机制压力实验。所有结果属于 CPU/synthetic 模型。

## 1. 目标与原问题

继续检查 RSCS 在什么结构下可能优于普通搜索。第26—31步显示，增加通信量或只统计多发送者机会，不能保证集合引导有稳定收益；按既有结果挑选窗口会把探索性结果误写成普遍提升。本步保留既有数据与结果，另建事先定义的机制压力集，测试“等待作业被多个 GPU 占用者共同阻塞”是否是集合引导产生额外价值的必要条件。

## 2. 设计与数据协议

数据为新生成的 synthetic mechanism-stress 输入，与 Alibaba 派生的第26步冻结数据分开。固定 16 张虚拟 GPU、每窗 48 个作业、8 个初始双 GPU 占用作业和 40 个等待作业；每个输入有 20 个种子。全因子为：

| 占用者覆盖 | 服务时间结构 | 窗口数 |
|---|---|---:|
| 一个占用者 | 对称 | 20 |
| 一个占用者 | 非对称 | 20 |
| 两个占用者 | 对称 | 20 |
| 两个占用者 | 非对称 | 20 |

同一 seed 跨因子单元复用随机序列。每格和所有 job 输入在运行策略前一次生成，并写入 `input/windows.json`；结果不会参与筛选、重采样或改写输入。双占用者场景中，队首等待作业请求 owner 6 和 owner 7 的 GPU，随后预先放入 owner 6 的排队负载；单占用者对照的每个等待作业只覆盖一个当前 owner。对称服务让八个初始 owner 有同一通信量级；非对称服务预设 owner 6 通信量较大、owner 7 较小。输入字段、固定参数及 SHA-256 见 `protocol.json`。

比较 `inherit`、RSCS 候选池 `release_set` 和同预算普通候选池 `search_all`。后两者使用 `FairEngine`，每个决策点两池生成相同数量候选，最多 13 个；资源准入、GPU 放置、评分模型、事件推进和老化保护相同。主要指标是合成平均 JCT；同时报告逐作业 P95 JCT、makespan、基线轨迹中可实际观察到的多 ready-owner 阻塞机会，以及发送顺序分歧率。宿主决策时间不进入模拟时间。

## 3. 实际执行过程

新增 `scripts/benchmark-release-mechanism.py` 生成冻结输入、运行全部 80 个窗口 × 3 种策略，并为每条轨迹核验作业完成、GPU lease 不重叠及串行链路 send/receive 配对。随后新增 `scripts/summarize-release-mechanism.py`，从冻结结果事件序列统计 RSCS 与普通搜索的逐次发送差异，不重跑或改动策略结果。

最初用 `python` 命令读取检查文件时，本环境没有 `python` 别名；后续统一使用 `python3`。一次辅助导入尝试也因脚本文件名含连字符而无法作为 Python 模块导入；正式验证改用脚本命令行入口完成。实验和汇总命令均以退出码 0 完成。

## 4. 验证结果与证据

共冻结 80 窗口、3,840 条 job 输入，执行 240 个策略窗口。`verification.json` 记录全部轨迹完成及资源/链路检查通过。输入 SHA-256 为 `b64bd64fc9f4813128eab3a6a3b8892537da257c5ca4d87addd55cdc0bd51e41`。

下表的 Δ 为 `RSCS release_set − 对照`，负数表示 RSCS 较短。JCT 与 P95、makespan 差值均为每窗配对后再按 20 个种子取均值；JCT 95% 区间为种子配对 bootstrap 描述区间。胜/平/负按每个窗口的平均 JCT 差严格计数，平局容差为 `1e-9`。

| 结构 | 对照 | 平均 JCT Δ（95% 区间） | P95 JCT Δ | makespan Δ | 胜/平/负 |
|---|---|---:|---:|---:|---:|
| 单 owner，对称 | inherit | −31.852（[−32.352, −31.325]） | +3.100 | +7.600 | 20/0/0 |
| 单 owner，对称 | search_all | +0.025（[−0.098, +0.116]） | −0.075 | +0.100 | 1/14/5 |
| 单 owner，非对称 | inherit | −45.376（[−46.026, −44.696]） | +5.300 | +15.225 | 20/0/0 |
| 单 owner，非对称 | search_all | +0.006（[0.000, +0.017]） | 0.000 | 0.000 | 0/19/1 |
| 双 owner，对称 | inherit | −10.978（[−12.186, −9.705]） | −1.250 | +2.575 | 20/0/0 |
| 双 owner，对称 | search_all | −25.856（[−28.091, −23.323]） | −24.250 | −31.850 | 20/0/0 |
| 双 owner，非对称 | inherit | −10.409（[−11.013, −9.755]） | −2.050 | +3.975 | 20/0/0 |
| 双 owner，非对称 | search_all | −30.333（[−32.706, −27.925]） | −94.100 | −99.050 | 20/0/0 |

这批合成压力数据中，单 owner 两格的 RSCS 和普通搜索结果接近；双 owner 两格里 RSCS 相对同预算普通搜索的平均 JCT、P95 和 makespan 都较低。相对 `inherit` 的均值改善也出现在单 owner 两格，而 `release_set` 与 `search_all` 基本相同，说明这部分主要是搜索相对简单基线的作用，不能算作集合引导的独立收益。

`inherit` 轨迹的实际结构审计中，单 owner 两格没有“双 ready owner 同时覆盖同一等待作业”的决策；双 owner 对称与非对称格分别平均有 11.20 次（10.55%）和 10.35 次（9.64%）。RSCS 与普通搜索的发送 job 序列平均分歧率依次为 11.00%、0.53%、98.59%、97.28%；双 owner 两格的 20 个窗口均发生过顺序差异。证据在 `analysis/actions.csv` 和 `analysis/summary.json`。

相关回归 `tests.test_release_fair`、`tests.test_release_search`、`tests.test_release_attribution` 共 22 项通过；两条新增脚本的 `py_compile` 通过，`git diff --check` 通过。没有重跑完整回归，也没有运行留出集指标。

证据目录：[runs/release-mechanism-step32](../../runs/release-mechanism-step32/)，包含冻结输入、协议、逐窗压缩轨迹、`windows.csv`、`contrasts.csv`、`cell-summary.csv`、动作分歧分析及验证记录。主要 SHA-256：协议 `6c293615783674a5eb680c8ffcab4aa7ebf6388ebb8621a5382c09969506c820`；逐窗表 `42c487f9b6e291c1a7bade812110796c6374a0d808e7557c4fcf71c87ea2dbbc`；配对差表 `0a8d79a27301ccc8994ffa97b4e1462ec720228b5ffe1e10a3bdfc8025a2e1e5`。

## 5. 复现命令

在项目根目录运行；输出目录必须是新的，不覆盖已有证据。

```bash
PYTHONPATH=src python3 scripts/benchmark-release-mechanism.py \
  --output runs/release-mechanism-step32-replay
PYTHONPATH=src python3 scripts/summarize-release-mechanism.py \
  --root runs/release-mechanism-step32-replay \
  --output runs/release-mechanism-step32-replay/analysis
PYTHONPATH=src python3 -m unittest \
  tests.test_release_fair tests.test_release_search tests.test_release_attribution -v
python3 -m py_compile scripts/benchmark-release-mechanism.py \
  scripts/summarize-release-mechanism.py
git diff --check
```

首次执行的运行目录是 `runs/release-mechanism-step32`。不同机器的宿主计时会变；本实验不以宿主耗时衡量 GPU 执行或通信时长。

## 6. 限制与下一步

本结果是按预先写明规则生成的 synthetic mechanism-stress，不是 Alibaba trace 子集、生产 GPU 轨迹、NCCL、NS-3 或 Accel-Sim 结果。高竞争形态是刻意构造的机制压力场景，只能说明在这套模型和参数下的条件化表现。20 个 seed 是同一生成公式下的配对扰动，不等价于真实集群总体样本；bootstrap 区间也不提供硬件或外部总体保证。双 owner 两格虽在均值和 P95 上优于 `search_all`，makespan 相对 `inherit` 仍增加，因而不能简化为所有指标普遍改善。

下一步应在不改算法、预算、评分器或四格规则的前提下，预先冻结独立 seed 区间并做一次复现；把全部单 owner 与双 owner 结果一起报告。随后回到 START_HERE 中的资源状态通告 CPU/synthetic 因果原型。留出集、历史第26—31步结果及真实工具联动均保持独立，不与本步合并。

[返回步骤索引](00_索引.md) · [当前状态](../STATUS.md) · [执行入口](../START_HERE.md)
