# 协议 04：数据来源、标签隔离和trace绑定

2026-10-13。本协议分为当前job级候选入口与历史微基准代理路径；两者schema及编译入口隔离。

现有task→job、GPU向上取整规则仅用于历史代理回归，不得用于主论文负载。数据审计见[第10步](步骤说明文档/10_数据适用性审计.md)，当前实现与实测见[第13步](步骤说明文档/13_job级候选映射与模板契约.md)。

## 当前job级候选入口（schema_version=2）

`ai_cluster_agent.job_workload.import_jobs`及`scripts/workload-data.py import-jobs`读取审计的`summary.json`和`structural_candidates.csv`。候选表真实字段为`job_name,job_id,arrival,total_gpu,gpu_instances,roles,required_type,workload,group_id`；它不含完整资源请求，也不含逐实例记录。先按标签、单角色和GPU总需求筛选，按Decimal到达时间/job_name排序，选前N个；验证失败不回填。默认bert/PyTorchWorker/2,4,8；空字符串参数可关闭相应筛选。每个候选再连接原始job/task/tag/instance四表，散列须与审计summary一致。原表为headerless；实例列为`job_name,task_name,inst_name,worker_name,job_id,status,start_time,end_time,machine`。不复制原表、不写审计数据库。

每条在线`records.jsonl`只有一个job，含原job身份、提交时间、散列tenant、声明GPU类型、全部roles和requests。每个role保留原始`inst_num/plan_gpu/plan_cpu/plan_mem`字符串及转换后的请求，实例用`0..inst_num-1`逻辑索引表示。所有role都核对实例数量/worker唯一性/job身份；CPU辅助角色仍保留在同一job。GPU每实例须是非负整卡（CPU角色可为0），分数、缺失、非有限或负请求拒绝整个job，绝不取整。CPU可为分数核；内存不取整，CLI必须显式给GB或GiB。模板按数值精确匹配完整角色资源请求及声明GPU类型，允许`1`与`1.0`的等价表示，不扩大需求。

`labels.offline.jsonl`保存原job/task标签、观测实例身份及host、起止时间、状态、历史分配GPU类型、候选审计行。观测实例ID与物理放置来自未来执行，仅用于离线核对；不进入逻辑实例。模板选择只使用声明请求及工作负载标签，不读历史时长。改变历史标签并更新来源散列后，在线记录字节保持不变。原始job start字段与最早task start的历史重合不能解释为真实排队时间。

`manifest.json`记录四表路径/散列、审计文件散列、实现散列、模板路径/散列、确定性筛选、单位、分原因计数和绑定状态。`rejected`包含过滤、limit排除和所选job验证失败，其和加accepted等于候选总数；`rejections.json`只列所选job失败。输出目录禁止覆盖；源/schema检查失败不发布目录，完整产物暂存后发布。零接受的严格拒绝仍保存计数与空记录，CLI退出2；其他错误退出1。

该队列继承离线完成/结构通过条件和标签/资源筛选，不能称为代表性在线到达流。哈希核对证明原表与审计一致，不是独立发行方认证。当前入口不编译仿真场景，旧`compile`明确拒绝schema=2。

## AI模板契约（schema_version=1, kind=ai_job_template）

`scripts/workload-data.py validate-ai-template --template 文件.json`与模块`validate_template`执行同一校验。路径相对于模板文件。必需字段：

| 字段 | 语义与校验 |
|---|---|
| `status,workload,description` | status仅`synthetic`或`verified`；工作负载、描述非空。合成模板即使针对bert需求，也必须声明合成来源，不能称为生产BERT trace |
| `required_gpu_type` | 明确字符串或null，与job的声明类型相等；不是历史assigned_type |
| `rank_count,rank_mapping` | rank完整覆盖0..N-1；每项`rank,role,instance,gpu_slot`唯一，对应每个role声明的逻辑实例/GPU槽 |
| `resources_by_role` | role→`instances,gpu_per_instance,cpu_cores_per_instance,host_memory_per_instance:{value,unit}`；非负整卡GPU，无资源舍入，全部GPU槽恰好覆盖rank |
| `source` | `kind,description,artifacts:[{path,sha256}]`；synthetic要求`explicit_synthetic`，verified要求`training_capture`；所有证据文件核验SHA-256 |
| `stages` | 唯一ID、拓扑有序DAG，`id,kind,ranks,depends_on`；依赖须已出现且无重复；所有rank都有计算，至少一次通信 |
| compute `trace` | `path,sha256,kernels:[{sha256,binary_version}],hardware:{binary_versions,capture_gpu,model_profile}`；核对commandlist与每个kernel的SHA及真实架构header，硬件标签必填 |
| communication | `operation,bytes,byte_semantics`；operation为allreduce/allgather/reduce_scatter/broadcast/p2p，字节为正整数且语义固定`input_bytes_per_rank`；至少两rank，每个参与rank必须有计算祖先；p2p恰好两rank，broadcast还须`root_rank` |
| verified `verification` | `{path,sha256}`指向独立校验报告；报告须匹配workload/rank_count、`stages_sha256`以及三个检查项；详见下面边界 |

校验报告的`stages_sha256`为`sha256(json.dumps(stages, sort_keys=True).encode())`；`checks`必须严格等于`{"trace_workload_match":true,"rank_mapping":true,"communication_dependencies":true}`。这是外部证据声明与本地完整性检查的契约，程序不能仅凭报告证明捕获语义真实、硬件准确或算法创新；报告来源仍须人工审查。测试中合成报告只测接口，不构成真实verified资产。模型profile在本步是标签，不表示已核验模型配置或跨ISA可移植性。

导入绑定输出`verified_template`、`synthetic_template`或`unbound`，前两者记录模板SHA、rank数和`hardware_accuracy_validated=false`；unbound给出缺失原因。`--require-template`对无兼容模板的job明确拒绝。现有l1_bw微基准代理及design_only模板不满足该契约。当前没有可供研究候选绑定的已验证AI模板，因此真实样本全部unbound；不据真实时长生成阶段，不实现AllReduce流量。

## 实测训练捕获证据（第14步，非GPU模板）

`training_capture.py`和`scripts/capture-training.py`提供`probe`、`cpu`、`verify`三个命令。`cpu`实际启动两个PyTorch进程，以相同初始权重训练8→16→4的MLP，输入为明确声明的seeded随机张量，执行MSE反向、阻塞Gloo梯度SUM/均值及SGD；不是DDP bucket或BERT的复原。每rank/迭代记录计算、AllReduce、优化器的begin/complete序列及依赖，保存torch.profiler CPU算子、局部/归约后梯度、前后权重、来源源码和SHA。212个FP32梯度意味着每rank每次集合操作输入848字节；这个数不表示网络wire字节。

manifest使用独立`kind=observed_training_capture`、`status=cpu_training_observed_gpu_trace_missing`，不使用`ai_job_template`或synthetic/verified模板状态。实际计算/通信被观测，不意味着已存在GPU指令模板。其`gpu_template_bindable=false`，缺失原因包括rank级SASS及GPU捕获架构；GPU模板入口明确拒绝。未来CUDA捕获不得沿用CPU profiler替代指令trace。

独立`verify`不依赖torch，可用`python3 -S`执行：核对必要证据与SHA、模型/shape/rank、CPU前向反向与collective算子、阶段局部profiler区间顺序、212元素/848字节、跨rank梯度均值、SGD更新和副本一致性。校验返回`cpu_training_evidence_checked`，不是`verified_template`。时间戳、duration、loss、梯度和权重均是离线观测，不能用作GPU模拟时长或在线job特征。只比较固定seed下数值日志/配置/源码的重复性，profiler及其散列随真实时间戳变化，不要求字节相同。

本机CUDA初始化失败，当前没有合适的2-rank训练SASS与通信记录组合；第14步GPU模板验收尚未完成。当前任务仍见START_HERE，实测与失败证据见[第14步](步骤说明文档/14_训练捕获与GPU模板绑定验证.md)。

## 第14步合成回退：有指令的GPU片段，非真实分布式训练

`build-synthetic-training-template.py`读取已有commandlist、kernel与本地源码上下文，检查kernel存在/散列/架构header并计数实际文本指令记录；header-only trace拒绝；kernel名与源码上下文必须含bpnn_，防止将无关微基准重命名为backprop。名称核对不是捕获真实性认证。输出`status=synthetic`的`ai_job_template`，工作负载固定`rodinia_backprop_fragment_synthetic`。rank数2、复制单设备片段、一次AllReduce、每rank1024字节默认输入、1核/1GB每实例预算均为人工构造，不来自真实2-rank训练、历史时长或生产请求。通信字节可显式参数化，不解释为梯度或wire流量。

本次复用Rodinia2.0-ft/backprop已有两kernel，binary_version=70，指令记录280,576/90,135。源码上下文有CPU侧计算，因此计算片段不覆盖完整训练；原捕获board和源码与捕获的对应关系未经确认。template的hardware标签如实标注board未知/model未选择，不据此声明V100模型校准。source.json披露来源路径/SHA、指令记录、人工字段、遗漏与未验证边界；不复制原trace。

生成的fixture-data/fixture-audit只用于独立合成job的CLI绑定检查；不是原始PAI或经验审计。source_kind必须`synthetic_fixture`，结果只能`synthetic_template`。原bert候选与该workload/角色/资源不匹配，继续unbound，不修改生产请求适配代理。只改status为verified时来源检查拒绝；实际来源仍需要独立实测审查，不能靠修改布尔项升级真实性。

此回退完成GPU片段合成契约及绑定路径验证，未满足第14步真实GPU训练验收，也未实现集合通信运行时。当前可做的CPU捕获和合成回退已执行；剩余真实GPU来源依赖可用硬件或外部资产，继续执行时先检查该前提，不重复生成同类成功报告。

## 历史代理：原始统计与中间格式

任务表顺序：job_name,task_name,inst_num,status,start_time,end_time,plan_cpu,plan_mem,plan_gpu,gpu_type。
作业表顺序：job_name,inst_id,user,status,start_time,end_time。headerless 必须显式指定。

GPU与CPU百分比除以100得到每实例请求；实例数用于聚合。内存的GB/GiB字节约定必须记录，不能隐式混用。使用job.start_time作为提交时间；缺失或非有限值跳过计数。若用户不提供作业表，必须标为 task_launch_not_job_submission。

records.jsonl 只保存身份、到达、请求。labels.offline.jsonl 保存真实任务起止、时长、终止状态和历史分配GPU类型。编译模型不读标签数值；只核验标签散列，保证审计一致。模板不根据真实时长改变N、kernel规模或迭代数。

manifest.json 记录来源路径/散列、过滤原因、单位、选取方式；authenticity_verified 表示与发行方CSV散列一致。仅处理成功GPU任务与源顺序前缀的选择偏差必须披露。

## 历史代理：编译约定

模板指定trace、rank组、循环和人工通信字节。GPU总请求向上取整到独占rank数，CPU/RAM按rank向上取整。原实例拓扑和真实集合通信不自动恢复；无对应模板拒绝，不裁剪。time_scale 只压缩到达间隔，不声称保留原负载计算/网络比。

## Trace 校验

绑定字段为 path、profiles、可选 portability_experiment。检查每个kernel架构标签、文件与SHA-256，以及模型major/minor。

- architecture_tag_aligned：标签匹配，仍未对真实硬件校准。
- cross_isa_portability：显式实验性回放，不能改写header伪称原生。
- hardware_accuracy_validated：本阶段始终false。

原始统计不包含这些作业的GPU指令或逐阶段通信，最终场景必须保留 explicit_microbenchmark_proxy 等来源边界。

## 数据完整性

下载器验证发行方 tar.gz 与 CSV 散列，只复制目标regular CSV，不解压任意路径；已有不匹配文件拒绝覆盖。导入器拒绝覆盖已有输出目录；编译检查 records 与标签散列，容量/拓扑/模板不足明确失败。

原始和派生大文件默认不入Git，运行manifest及Markdown保存可复现路径与校验方法。更新数据必须重新生成/核验来源，不能只改文件保留旧散列。

参考：[发行方schema与校验和](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-gpu-v2020/README.md)。
