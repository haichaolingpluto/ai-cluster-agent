# 14_训练捕获与GPU模板绑定验证

日期：2026-10-13。状态：**部分验证；第14步GPU模板验收未完成**。实际完成2-rank CPU训练/通信捕获、独立核验与拒绝错误GPU绑定；缺少可用GPU及有来源的rank级SASS。没有将CPU profiler或微基准改称GPU/BERT训练trace。

## 1. 目标与原问题

按AGENTS先读START_HERE/STATUS，再读DATA、job_workload和trace_catalog，以及第13步限制；只按需检查本地trace和捕获工具。第13步有job级结构候选及契约，但没有真实训练计算/集合通信资产。第14步的完整验收需要真实GPU指令、rank级来源/通信/依赖和可审查模板，不能只填写verified布尔项。

本次实际探测：PyTorch=2.7.0+cu126，Gloo可用，但CUDA可用性false、设备数0；nvidia-smi不在PATH、/dev/nvidia*不存在，实际`torch.cuda.init()`退出1并报告未找到NVIDIA驱动。已编译NVBit tracer.so存在不等于可以捕获GPU。检查hw_run下25个commandlist，仅见ubench/Rodinia，没有与2-rank训练通信捕获对应的完整资产。

有限外部检查：官方[Accel-Sim MLPerf示例](https://github.com/accel-sim/accel-sim-framework/blob/dev/mlperf.md)明确执行BERT inference，不能直接当作训练来源。参考[PyTorch 2.7 distributed](https://docs.pytorch.org/docs/2.7/distributed.html)使用实际Gloo CPU all_reduce，以及[CPU profiler接口](https://docs.pytorch.org/docs/2.7/profiler.html)保存算子观测。没有升级模拟器、下载Docker或批量复制trace；有限检查不证明不存在其他公开训练trace。

## 2. 实现与协议

新增`src/ai_cluster_agent/training_capture.py`、`scripts/capture-training.py`及`tests/test_training_capture.py`。捕获与证据格式统一见[DATA](../DATA.md)，本页记录实测。

- `probe`记录torch/CUDA设备/Gloo可用性，不能用CUDA编译版本或NCCL支持代替硬件可用性。
- `cpu`实际启动两个独立进程，以相同初始化种子训练MLP：Linear(8,16)→ReLU→Linear(16,4)，每rank输入[4,8]/目标[4,4]，FP32，MSE、SGD lr=0.01，2次迭代。输入是明确seeded随机张量；这是实际训练执行，工作负载叫tiny_mlp_training，不是生产数据、BERT或性能标定。
- 每个迭代执行前向/反向，将完整212个梯度展平，调用阻塞`dist.all_reduce(SUM)`再除以2，复制平均梯度后实际optimizer.step。两个rank使用不同样本；不是DDP bucket自动捕获，不推定NCCL实现或网络wire字节。
- 保存rank级compute/allreduce/optimizer的begin/complete序列及依赖，torch.profiler的CPU前向/反向和Gloo/c10d算子，局部/平均梯度及更新前后权重，源码快照/配置/环境和所有证据SHA。进程组超时45秒，失败保留failure.json，不覆盖输出。
- 独立`verify`只用标准库：重新算SHA、rank/模型/shape/元素数、事件序列和局部profiler区间次序；核对两rank局部梯度均值、SGD公式和权重副本一致性。检查不依赖捕获器的成功布尔项，也不依赖torch，实际用`python3 -S`重跑通过。
- manifest为`kind=observed_training_capture`，状态`cpu_training_observed_gpu_trace_missing`；校验为`cpu_training_evidence_checked`。二者不是GPU AI模板，`gpu_template_bindable=false`。现有validate-ai-template/import-jobs明确拒绝CPU manifest；没有扩大旧AI契约以“通过”GPU验收。

CPU profiler的duration/timestamp、loss、梯度和权重全部为离线证据。本次不生成GPU阶段时长，不调用墙钟推导模拟GPU完成时间，不改在线候选请求。

## 3. 实际执行

1. 按入口读当前协议与实现，运行CUDA/Gloo探测，检查本地trace和NVBit；实际CUDA初始化失败，将命令、stderr、设备、trace路径列表、tracer散列及外部检查范围保存asset-audit.json。
2. 实现2-rank CPU捕获及独立检查。首次捕获/校验均退出0，随后加强独立验证：要求反向算子、CPU profiler阶段区间次序、固定模型shape及SGD元数据，并添加对重算SHA后伪造内容的负例。
3. 运行完整Python检查：54项通过（46项既有+8项新增，无跳过），退出0。新增测试自身实际启动子进程训练后再修改证据，不是仅断言配置标志。
4. 从最终代码捕获`training-capture-step14-cpu-final`并独立核验，重复捕获`-cpu-repeat`后同样核验。配置、两rank数值记录、源码快照字节相等；profiler时间戳及manifest SHA随真实执行变化，未声称整目录字节确定性。
5. 实际CLI将CPU manifest作为AI模板：validate退出1；带该模板的import-jobs退出1且未生成错误输出目录。另以原始CSV正常导入2个bert候选，仍unbound，与第13步首2个在线记录完全一致；四张源表SHA核验一致。
6. 更新DATA、START_HERE/STATUS和步骤索引，保留第14步未达GPU验收的状态。没有NS-3/GPU模拟器运行、没有通信调度算法或co-simulation启用。

## 4. 失败、修复与未解决项

真实失败为CUDA初始化：exit=1，`Found no NVIDIA driver on your system`。CUDA版torch和现成tracer.so无法修复缺少设备/驱动这一前提；没有以升级模拟器、取整请求、改名旧trace或伪造binary header绕过问题。当前修复范围是新增CPU实测及清晰拒绝路径，GPU来源缺失仍未解决。

本次CPU捕获和完整测试无失败。代码审查后加强证据内容检查并重跑54项检查通过；初期`training-capture-step14-cpu/`是较早源码捕获，最终验收只使用`-cpu-final`及`-cpu-repeat`，不能将初期源SHA混作最终。

两个实际CLI错误为预期拒绝，错误内容为不支持AI模板schema（CPU证据不是ai_job_template），退出1。没有“修复”这个拒绝使CPU资产被错误接受。新测试还验证了篡改字节、更新后参数、梯度输入、依赖或移除反向算子，即使修改manifest使SHA重新匹配，也会被独立校验拒绝。

## 5. 结果与证据

| 本次检查 | 结果 | 证据 |
|---|---|---|
| CUDA捕获前提 | CUDA设备0、init退出1，GPU条件不满足 | `runs/training-capture-step14/{environment.json,probe.log,asset-audit.json}` |
| 实际训练捕获 | 两rank、两迭代，前向/反向/归约/更新实际完成，CLI退出0 | `workloads/derived/training-capture-step14-cpu-final/`、`runs/training-capture-step14/capture-final.log` |
| 独立核验 | 七类检查通过，退出0 | `runs/training-capture-step14/{verification-final.json,verification-final.log}` |
| 无torch核验 | `python3 -S`运行通过，报告与常规核验一致 | `runs/training-capture-step14/{verification-stdlib.json,verification-stdlib.log}` |
| 重复训练 | 固定seed数值日志/配置/来源源码字节相同，独立核验通过 | `workloads/derived/training-capture-step14-cpu-repeat/`、`runs/training-capture-step14/capture-repeat.log`、`delivery-checks.json` |
| CPU误用GPU模板 | validate和import均退出1，未发布错误导入目录 | `runs/training-capture-step14/binding-rejections.json` |
| 真实job入口回归 | 原表重导入2个、全部unbound，与第13步前缀相等 | `workloads/derived/job-candidates-step14-unbound/`、`runs/training-capture-step14/import-unbound.log` |
| Python回归 | 54项通过，无跳过，退出0 | `runs/training-capture-step14/unit-tests.log` |

独立推导参数/梯度数：(8×16+16)+(16×4+4)=212。FP32元素4字节，所以每rank每次AllReduce输入848字节；跨两迭代共两次逻辑集合操作，各由两个rank调用。这不是Gloo网络传输量或AllReduce模拟器输出。检查两rank的梯度均值、更新公式、参数副本、真实前向/反向及collective算子，而非仅记录“通信已完成”。

最终捕获manifest SHA-256：`cdde365b5f85615aa5d7a0dc0d0ae00e33fa981fa3ba56bb872ba80c4e9e52bb`。
重复捕获manifest SHA-256：`54d63a9d6776c8734d9d82987d5622ee15829580ebb55f2dbaa2f80188190865`。
两者不同是profiler真实时间戳等字段所致。源码/CLI/测试散列见`runs/training-capture-step14/source-fingerprints.json`；每个捕获文件散列见对应manifest。raw CSV和第13步最终资产未改写。

## 6. 复现命令

环境：项目根目录，Python>=3.10；实际捕获需可导入torch且Gloo可用。本次使用已安装的2.7.0+cu126，不新增核心依赖或安装GPU驱动。独立verify不需要torch。所有新输出路径必须不存在，防止覆盖已有证据。

```bash
cd /home/a/projects/ai-cluster-agent
python3 scripts/capture-training.py probe \
  --output runs/training-capture-step14/environment-repro.json

python3 scripts/capture-training.py cpu \
  --output workloads/derived/training-capture-step14-cpu-repro --iterations 2

python3 -S scripts/capture-training.py verify \
  --capture workloads/derived/training-capture-step14-cpu-repro \
  --output runs/training-capture-step14/verification-repro.json

python3 scripts/capture-training.py cpu \
  --output workloads/derived/training-capture-step14-cpu-repro-repeat --iterations 2

python3 -S scripts/capture-training.py verify \
  --capture workloads/derived/training-capture-step14-cpu-repro-repeat \
  --output runs/training-capture-step14/verification-repro-repeat.json

PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_*.py' -v
```

以上预期退出0；当前环境54项测试通过。无torch时捕获测试会明确skip，不能把skip称为实测通过。CPU捕获会保存Profiler时间数据，但不输出可用GPU模板。

```bash
python3 scripts/workload-data.py import-jobs \
  --data data/cluster-trace-gpu-v2020 --audit runs/data-audit-20261013-v2 \
  --output workloads/derived/job-candidates-step14-unbound-repro \
  --source-kind pai_v2020_user_supplied --memory-unit GB --limit 2

python3 scripts/workload-data.py validate-ai-template \
  --template workloads/derived/training-capture-step14-cpu-repro/manifest.json

python3 scripts/workload-data.py import-jobs \
  --data data/cluster-trace-gpu-v2020 --audit runs/data-audit-20261013-v2 \
  --output workloads/derived/job-candidates-step14-forbidden-repro \
  --source-kind pai_v2020_user_supplied --memory-unit GB --limit 2 \
  --template workloads/derived/training-capture-step14-cpu-repro/manifest.json
```

第一条预期退出0、accepted=2/unbound=2；后两条预期退出1，禁止GPU误用，forbidden-repro目录不应存在。CUDA实际失败可复现：

```bash
python3 -c 'import torch; torch.cuda.init()'
```

本机预期退出1/无NVIDIA驱动，具体stderr已保存asset-audit.json。不要把CUDA构建版本或Gloo训练成功解释成CUDA捕获成功。

复核本次最终证据（只读，不再捕获）：

```bash
python3 runs/training-capture-step14/check-delivery.py
```

使用新的复现捕获/job目录核对时：

```bash
python3 runs/training-capture-step14/check-delivery.py \
  workloads/derived/training-capture-step14-cpu-repro \
  workloads/derived/training-capture-step14-cpu-repro-repeat \
  workloads/derived/job-candidates-step14-unbound-repro
```

检查脚本重新核验实测记录、源表SHA、当前源码指纹、重复数值记录和第13步job前缀；同时读取本次保存的CLI拒绝结果。不同机器/torch版本不要求与历史数值逐字节相等，需在该环境成对捕获、注明版本并独立核验。

## 7. 限制与下一任务

- 第14步最小GPU验收尚未实现：没有rank级训练GPU SASS、真实GPU架构与通信关联证据，没有verified AI模板及GPU绑定成功。CPU训练捕获有真实执行来源，但算子事件不等于GPU指令。
- MLP随机输入仅用于实际训练/通信协议检查；没有声称BERT、生产训练复原、真实性自动认证、硬件准确或算法收益。没有将CPU时长映射到模拟GPU阶段。
- Gloo实际all_reduce不等于项目的AllReduce模拟器；tensor输入bytes不等于网络wire bytes。只验证本地每rank事件次序、阻塞归约结果及参数同步，未实现模拟器统一时刻屏障。
- 当前须继续第14步补齐可审查训练SASS和通信来源，再构造/验证ai_job_template并精确匹配资源；不改原job请求来迎合MLP模板，不借CPU成功进入下一仿真阶段。
- 当前指导只放在[START_HERE](../START_HERE.md)。没有可用GPU或已有有来源训练SASS时，保留当前部分验证状态及unbound，不重复制造“GPU模板成功”报告。


## 8. 续步实测：有指令GPU片段的明确合成回退

日期：2026-10-13。用户确认没有已有2-rank训练trace目录或下载地址。本次按入口允许的synthetic回退实际建立GPU片段模板和绑定验证，真实GPU训练验收仍未完成；没有重复CPU训练来冒充GPU资产。

### 来源检查与实现

进一步查阅[官方MAccel-sim论文](https://engineering.purdue.edu/tgrogers/publication/bose-iiswc-poster-2024/bose-iiswc-poster-2024.pdf)，论文描述从硬件捕获多GPU workload，但本文及检查的公开入口未给出可直接接入本任务的rank级训练资产。查看本地get-accel-sim-traces.py及历史1.1.0.trace.summary.txt；历史DeepBench压缩包标为55G，是suite级计算基准，不能据此保证完整训练/通信来源；未运行下载器或下载套件。这是有限来源检查，不是全网不存在资产的结论。

实际选择本地Rodinia2.0-ft/backprop/4096已有kernel-1.traceg和kernel-2.traceg：分别包含280,576和90,135条文本指令记录，真实header均为SM70。源码backprop_cuda.cu同时存在CPU侧forward、hidden error及weight adjustment，因此两个GPU kernel不能当作完整训练迭代。board及捕获与该源码版本的对应关系未经验证，source.json如实记录此边界。

新增`synthetic_training_template.py`、`build-synthetic-training-template.py`：核对commandlist/kernel散列与架构，实际读取指令记录，拒绝只有header的文件。kernel名与源码上下文还须包含bpnn_，防止无关微基准被标为backprop；它只保证标签相容，不证明捕获真实性。引用原文件路径，不复制或改写trace。

生成模板工作负载为`rodinia_backprop_fragment_synthetic`、status=synthetic。两个rank各回放同一个单设备计算片段，之后人工添加一次AllReduce依赖；默认每rank输入1024字节，资源为每实例1GPU/1CPU核/1GB。rank复制、通信、字节、资源预算均为明确人工参数；1024不根据CPU捕获的848或PAI真实标签推导，不声称是生产梯度或wire字节。hardware标签标明board未知、model未选择，不声称V100校准。

生成fixture-data及fixture-audit仅为独立合成job绑定测试，source_kind=synthetic_fixture，不是PAI真实数据或经验审计。实际CLI验证模板退出0/status=synthetic；合成job完整请求匹配，导入退出0/synthetic_template=1。提供同一模板给真实bert候选，导入2个仍全部unbound，与第13步首2个在线记录相同，四张原始导入源表散列仍匹配。

### 验证、失败处理及证据

最终59项Python检查通过（54项既有+5项新增，无跳过），日志为`runs/training-template-step14-synthetic/unit-tests.log`。新测试覆盖header-only拒绝、无关kernel拒绝、合成绑定和禁止覆盖、非法verified升级/trace修改、完整资源不匹配。测试内伪造的小trace仅为接口负例/正例，不是训练资产。本次运行没有测试失败；代码审查补入防错误重命名检查后重新运行完整检查。

最终再次用当前builder建立`backprop-fragment-synthetic-step14-repeat`，source.json和template.json与初次产物逐字节一致。实际kernel/source散列、合成状态、绑定、真实job不匹配及源表完整性检查保存在`runs/training-template-step14-synthetic/delivery-checks.json`；代码指纹见同目录source-fingerprints.json。其他日志为build.log/build-repeat.log、validate.log、bind.log、real-jobs.log；新probe保存environment.json/probe.log，当前CUDA仍不可用。

默认产物：

- `workloads/derived/backprop-fragment-synthetic-step14/`：source.json、template.json和明确合成的fixture-data/fixture-audit。
- `workloads/derived/backprop-fragment-synthetic-step14-bound/`：绑定成功的合成job；不能用于主论文真实负载结论。
- `workloads/derived/job-candidates-step14-synthetic-unbound/`：提供合成模板后仍未绑定的两个真实bert候选。

### 精确复现

以下新目录必须不存在。前提是本机已有Rodinia trace及源码路径可读；不需要CUDA硬件，但也不会实际执行新的GPU训练或AllReduce仿真。

```bash
cd /home/a/projects/ai-cluster-agent
python3 scripts/build-synthetic-training-template.py \
  --commandlist /home/a/accel-sim-framework/hw_run/rodinia_2.0-ft/11.0/backprop-rodinia-2.0-ft/4096___data_result_4096_txt/traces/kernelslist.g \
  --source /home/a/accel-sim-framework/gpu-app-collection/src/cuda/rodinia/2.0-ft/backprop/backprop_cuda.cu \
  --output workloads/derived/backprop-fragment-synthetic-step14-repro \
  --message-bytes 1024

python3 scripts/workload-data.py validate-ai-template \
  --template workloads/derived/backprop-fragment-synthetic-step14-repro/template.json

python3 scripts/workload-data.py import-jobs \
  --data workloads/derived/backprop-fragment-synthetic-step14-repro/fixture-data \
  --audit workloads/derived/backprop-fragment-synthetic-step14-repro/fixture-audit \
  --output workloads/derived/backprop-fragment-synthetic-step14-bound-repro \
  --source-kind synthetic_fixture --memory-unit GB \
  --workload rodinia_backprop_fragment_synthetic --single-role SyntheticWorker \
  --gpu-counts 2 --require-template \
  --template workloads/derived/backprop-fragment-synthetic-step14-repro/template.json

python3 scripts/workload-data.py import-jobs \
  --data data/cluster-trace-gpu-v2020 --audit runs/data-audit-20261013-v2 \
  --output workloads/derived/job-candidates-step14-synthetic-unbound-repro \
  --source-kind pai_v2020_user_supplied --memory-unit GB --limit 2 \
  --template workloads/derived/backprop-fragment-synthetic-step14-repro/template.json

PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 runs/training-template-step14-synthetic/check-delivery.py
```

上述CLI预期均退出0，但各结果含义不同：契约synthetic、合成job绑定synthetic_template、真实bert仍unbound。不得把退出0解释为真实GPU训练恢复。检查脚本读取本次默认证据目录；重建与绑定的新目录本身也保存manifest/hash供检查。

### 剩余边界

本地可执行的CPU捕获和GPU片段合成回退已完成，剩余真实2-rank GPU训练SASS/通信来源是外部依赖。真实GPU验收仍false；不生成verified报告，不实现或声称已实现AllReduce模拟器，不启用co-simulation。下一任务仍以START_HERE中的真实来源前提为准，未变化时不能重复同类合成产物来宣布任务完成。

## 9. 续步实测：训练资产只读审计（2026-11-02）

### 问题

第14步的阻碍不能只依赖一次CUDA探测：Accel-Sim目录中可能同时存在训练源码、AllReduce源码、单应用计算trace和真正的多rank捕获。需要一个可复现的分类审计，避免把源码或单应用trace误当作训练SASS资产。

### 实现与协议

新增 `scripts/audit-training-assets.py`。它只读扫描显式目录，记录候选源码/脚本的路径、文件大小和SHA-256；对 `kernelslist.g` 调用现有trace检查器，记录kernel数量、二进制架构版本、路径中的rank/collective标记。报告明确输出四个布尔结果：是否发现rank级训练SASS、是否发现两rank集合通信捕获、是否存在可绑定AI模板，以及扫描边界。源码不等于trace，路径命名不等于通信证据，审计器不会自动提升模板状态。

### 实际执行与结果

重新执行 `capture-training.py probe` 和独立 `torch.cuda.init()`：CUDA构建为12.6、设备数0、初始化仍因缺少NVIDIA驱动退出1，`nvidia-smi`不在PATH。

对 `/home/a/accel-sim-framework`、项目 `data` 和 `workloads` 执行资产审计，发现：

| 项目 | 数量/结果 |
|---|---:|
| 训练/AllReduce相关源码候选 | 59 |
| 其中 MLPerf training 入口 | 5 |
| 其中 DeepBench/AllReduce源码候选 | 6 |
| 可读 commandlist | 26 |
| rank标记 commandlist | 0 |
| collective标记 commandlist | 0 |
| rank级训练SASS | false |
| 两rank通信捕获 | false |
| 可绑定AI模板 | false |

因此发现了更多“可作为捕获入口的源码”，但没有改变 GPU 模板验收结论。MLPerf/DeepBench源码仍需在可用的、架构匹配的GPU环境中实际执行并捕获；现有Rodinia/ubench trace仍不能改名为训练或BERT。

### 证据与复现

- 当前环境探测：`runs/training-capture-step14/environment-20261102.json`、`probe-20261102.log`、`cuda-init-20261102.log`、`nvidia-smi-path-20261102.txt`。
- 资产报告：`runs/training-capture-step14/training-assets-20261102-v2.json`。
- 文件清单：`runs/training-capture-step14/asset-files-20261102.txt`。
- 新增审计器测试：`tests/test_training_asset_audit.py`。
- 完整回归：`runs/training-capture-step14/unit-tests-20261102.log`，60项通过，无跳过。

```bash
cd /home/a/projects/ai-cluster-agent
python3 scripts/capture-training.py probe \
  --output runs/training-capture-step14/environment-repro-20261102.json
python3 scripts/audit-training-assets.py \
  --root /home/a/accel-sim-framework \
  --root data --root workloads \
  --output runs/training-capture-step14/training-assets-repro-20261102.json
PYTHONPATH=src python3 -m unittest tests.test_training_asset_audit -v
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_*.py' -v
```

输出目录必须不存在；审计只生成清单，不复制trace、不升级模拟器、不执行GPU训练。不同主机的文件数量可变化，结论必须以报告的扫描根目录、散列和布尔边界为准。

### 失败与限制

首次负例测试使用无扩展名的 `training_mlperf_bert` fixture，审计器初版只收集带后缀源码，导致测试失败；修复为显式纳入 `training_mlperf_*` 入口后，单测及完整60项回归通过。没有修改任何外部trace或模板状态。

本次仍未取得可绑定GPU训练模板。下一次真正改变第14步状态必须来自：可用NVIDIA GPU上实际捕获的rank级SASS与通信记录，或一份可核验的外部资产包；单纯发现源码、重新运行CPU捕获或重复合成模板都不能满足验收。

## 10. WSL2 单卡 CUDA 链路续验（2026-11-02）

### 实际环境与安装

本次严格在 Ubuntu-22.04 WSL2 的 /home/haichao/projects/ai-cluster-agent 执行。先创建项目专用 .venv，没有使用系统 Python：

    cd /home/haichao/projects/ai-cluster-agent
    python3 -m venv .venv
    . .venv/bin/activate
    python -m pip install --upgrade pip setuptools wheel
    python -m pip install numpy
    python -m pip install -e .
    python -m pip install torch

项目 pyproject.toml 的运行时依赖列表为空；本次额外安装 numpy 和用于 probe/单卡验证的 PyTorch。实际版本与设备结果由项目 probe 保存，不根据 nvidia-smi 或 CUDA wheel 名称推断 capability。

### Probe、架构和单卡 CUDA 结果

按用户给出的裸命令执行时，CLI 先因缺少必需的 --output 参数退出（证据：runs/training-capture-step14/probe-no-output-20261102.log）；因此实际成功命令为：

    . .venv/bin/activate
    python3 scripts/capture-training.py probe --output runs/training-capture-step14/wsl-probe-20261102.json > runs/training-capture-step14/wsl-probe-20261102.log 2>&1

输出关键字段：

| 字段 | 实测值 |
|---|---|
| Python | 3.10.12 |
| torch | 2.14.1+cu130 |
| CUDA build/version | 13.0 |
| cuda_available | true |
| device_count | 1 |
| GPU 0 | NVIDIA GeForce RTX 4060 Ti |
| capability | (8, 9)，即 SM89 |
| gpu_capture_blockers | fewer_than_two_visible_cuda_devices |

证据：runs/training-capture-step14/wsl-probe-20261102.json、wsl-probe-20261102.log。直接初始化和张量运算也成功，日志为 wsl-torch-direct-20261102.log；该日志记录 torch.cuda.init()、单卡张量计算结果 12.0 和同一 capability。

随后用项目脚本 scripts/capture-single-card-cuda.py 执行两次迭代的 tiny MLP 单卡捕获，产物为 runs/training-capture-step14/single-card-cuda-20261102/；用同一脚本在 single-card-cuda-20261102-repro/ 再次复现。Profiler trace 有 597 个事件，其中 100 个 CUDA 相关事件；metadata 明确标记 rank_count=1、collective_captured=false、gpu_template_bindable=false。这是单卡 CUDA 执行证据，不是 BERT、双 rank 训练、AllReduce 或 GPU 模板绑定，也没有从历史时长生成任何执行时间。独立核验结果在 verification.json。

### Accel-Sim 模型核对

用 scripts/relocate-config.py 生成了 configs/local-wsl-20261102.json，原始 configs/local.json 未覆盖。副本记录：

- 项目：/home/haichao/projects/ai-cluster-agent
- NS-3：/home/haichao/projects/ns-3.37
- 改造后的 Accel-Sim：/home/haichao/projects/accel-sim-framework/gpu-simulator
- CUDA root：/usr/local/cuda

迁移后的 WSL checkout 中上述 NS-3/Accel-Sim 源树和二进制均不存在。项目配置只声明 V100/SM70 和 A100/SM80；没有 RTX 4060 Ti/SM89 对应模型，两个声明路径也不存在。核对证据为 runs/training-capture-step14/accelsim-model-check-20261102.json。因此不能将 4060 Ti 的单卡结果标记为 V100/A100，也没有运行 Accel-Sim 仿真。

### 测试、失败与边界

与本次变更直接相关且不依赖外部 trace 的回归通过：

    PYTHONPATH=src python3 -m unittest tests.test_relocate_config tests.test_training_asset_audit -v

结果为 2 项通过，日志为 unit-tests-wsl-targeted-20261102.log。另一次核心回归尝试记录在 unit-tests-wsl-core-20261102.log：由于迁移 checkout 没有旧的 /home/a/accel-sim-framework/.../kernelslist.g，场景/持久租约/旧 workload 测试共出现 5 个 failure、4 个 error；错误原因是外部 trace 缺失，不是本次 probe 或单卡 CUDA 代码失败。没有复制、改名或伪造这些 trace。

当前结论必须分开：

1. 环境验证：通过。WSL2、/dev/dxg、nvidia-smi、PyTorch CUDA 和 SM89 capability 均有证据。
2. 单卡 CUDA 捕获：通过。单进程 tiny MLP 的 CUDA profiler 链路可执行；产物明确是单卡/合成小模型。
3. 双 GPU 训练捕获：未完成。只有 1 张可见 GPU，不能用同卡两个进程替代两个独立 GPU。
4. Accel-Sim 仿真：未完成。WSL 中没有重新构建的 NS-3/Accel-Sim，且现有配置没有 SM89 模型。
5. 真实训练模板绑定：未完成。没有 rank 级训练 SASS、两 rank 通信捕获或架构匹配模板；真实 BERT 候选继续 unbound。

### 复现与下一步

    cd /home/haichao/projects/ai-cluster-agent
    . .venv/bin/activate
    python3 scripts/capture-training.py probe --output runs/training-capture-step14/wsl-probe-repro-20261102.json
    python3 scripts/capture-single-card-cuda.py --output runs/training-capture-step14/single-card-cuda-repro-20261102
    python3 -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count()); print([(torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())]); torch.cuda.init()'
    PYTHONPATH=src python3 -m unittest tests.test_relocate_config tests.test_training_asset_audit -v

下一步只能来自至少两张独立、架构可核对的 GPU，或带完整来源的 rank 级训练 SASS/通信资产；取得前不重复 CPU 捕获、不重复合成模板，不进入 AllReduce/co-simulation 或主算法实现。
