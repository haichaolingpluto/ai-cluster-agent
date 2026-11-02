# 13_job级候选映射与模板契约

日期：2026-10-13。状态：本步实现与Python/真实CSV导入验证完成；AI训练资产、集合通信运行时和主算法未实现。本页记本次实测，历史GPU/NS-3结果不计入本步。

## 1. 目标与原问题

按照START_HERE和STATUS读取当前任务，再按需读取DATA、现有workload导入/编译、审计脚本及测试、模板目录。没有遍历历史步骤。现有导入器一条task映射一个job，并对GPU向上取整，绑定l1_bw代理；这些行为只能供历史回归，不能直接支撑等待队列整job配置研究。

真实审计summary的结构通过数为24,937；候选CSV的九列为job_name/job_id/arrival/total_gpu/gpu_instances/roles/required_type/workload/group_id，没有完整CPU/RAM请求或实例列表。原表必须重新连接。此次按真实字段筛选并再次得到单PyTorchWorker角色、bert、2/4/8卡共306个，未根据未来时长调整模型。

## 2. 设计与接口协议

详细且唯一的当前数据/模板规范放在[DATA](../DATA.md)，本页记录实现证据。

- 新增`src/ai_cluster_agent/job_workload.py`，独立schema=2 job候选路径。读取审计候选并验证原job/task/tag/instance四表的SHA；每job保留全部role及资源原始字符串。实例声明使用逻辑索引；原观测实例ID/worker、host、起止和状态保存在离线标签，并核对role数量/身份。
- GPU必须为非负整卡每实例，CPU辅助角色的GPU=0可保留，分数/缺失/非有限/负请求拒绝整个job；CPU允许分数，内存GB/GiB显式，不进行资源舍入。原到达时间仅解释为job提交字段，不推出真实排队时长。
- 选择先按workload、角色、GPU总数过滤，再按Decimal到达/job_name排序取前N；后续验证失败不回填。manifest写来源及实现SHA、筛选和单位、计数及偏差。rejected包括过滤、limit排除和选中job失败；rejections只列选中job失败。临时目录写完整产物后发布，拒绝覆盖输出。
- 模板契约校验rank与完整角色GPU槽覆盖、精确资源匹配、来源证据/计算trace/每kernel散列和架构header、有序DAG、通信操作/输入字节以及参与rank的计算祖先。来源状态分verified和synthetic；无兼容资产输出unbound，严格模式拒绝。
- verified需要独立来源校验报告及散列匹配。该报告是待人工审查的外部声明；接口检查不能证明捕获真实性或硬件准确，测试中的合成报告也不构成研究资产。当前本地模板为design_only示例和历史微基准，没有提供可绑定的已验证AI模板。
- 新增CLI `import-jobs`、`validate-ai-template`；既有`import-pai`和`compile`保留，compile增加schema检查并明确拒绝新job候选，防止退回GPU取整代理。

## 3. 实际执行过程

1. 核对审计schema与raw表列顺序；核对现有代理编译器和trace_catalog校验能力。新入口直接流式扫描原表，只保留选中job的记录，无原始CSV大规模复制、不修改审计数据库。
2. 实现新模块和CLI；增加`tests/test_job_workload.py`。真实数据初次小样本导入12个接受，全部unbound；306个筛选数与当前审计一致。
3. 首轮运行42项测试，41通过/1失败；定位为隔离测试误判绑定status。修复后加强rank通信祖先、数值等价请求、外部报告、旧编译隔离等检查，最终46项通过。
4. 最终实现用原始CSV导入`job-candidates-step13-v2`及`-v2-repeat`，均退出0；四个产物逐字节相等。用`--limit 1 --require-template`真实运行，无模板拒绝该job，保存空记录及拒绝原因，退出2。
5. 保存test-only合成契约fixture，实际CLI校验返回synthetic，硬件准确度false；CLI校验历史模板拒绝，CLI用旧compiler编译新候选拒绝，均退出1，未生成错误场景。
6. 运行独立交付检查，原始四表及历史审计summary/候选散列一致，13项交付断言通过。更新DATA、模板目录说明、STATUS、START_HERE和步骤索引。未执行GPU/NS-3仿真。

## 4. 失败、定位与修复

实际首轮失败保存在`runs/job-candidates-step13/unit-tests-first-failure.log`：隔离测试通过全文搜索禁止`status`，误将`template_binding.status=unbound`视为历史终止状态。字节不变断言当时已通过。修复为检查job顶层和roles中无历史状态，并保留修改未来起止/终止状态/分配GPU类型/物理host后在线记录字节不变的断言；没有删除绑定状态，也没有放宽标签隔离。

代码审查还发现模板可用`instances="2.0"`表示合法整数，而资源匹配若直接int字符串会失败。修正为Decimal数值规范化后匹配，新增等价表示测试。最终要求资源数值与单位精确匹配，等价表示不会改变job原始请求。

以下是预期负例而非实验故障：无模板严格拒绝、分数/缺失GPU、错误kernel SHA/架构、通信缺少参与rank计算祖先、外部报告错配、legacy模板误用、legacy compiler误用新候选，均被测试或CLI明确拒绝。

## 5. 验证结果与证据

| 验证 | 本次结果 | 证据 |
|---|---|---|
| Python完整检查 | 46项通过，退出0；其中13项新job/模板测试，33项既有检查 | `runs/job-candidates-step13/unit-tests.log` |
| 真实候选筛选与导入 | 24,937候选，306符合默认筛选，取12，接受12，全部unbound | `workloads/derived/job-candidates-step13-v2/{manifest.json,records.jsonl,labels.offline.jsonl,rejections.json}`、`runs/job-candidates-step13/import.log` |
| 同源重复 | 两次CLI退出0，四个产物字节相同 | `workloads/derived/job-candidates-step13-v2-repeat/`、`runs/job-candidates-step13/repeat.log` |
| 无模板严格模式 | 选1拒绝1，no_compatible_template；records空，退出2 | `workloads/derived/job-candidates-step13-strict/`、`runs/job-candidates-step13/strict.log`、`strict-exit.json` |
| 实际CLI契约与隔离 | test-only synthetic契约退出0；legacy模板和legacy编译均退出1 | `runs/job-candidates-step13/cli-checks.json`、`template-contract-fixture/` |
| 交付断言 | 13项全部true，退出0 | `runs/job-candidates-step13/check-delivery.py`、`delivery-checks.json` |

12-job小样本的过滤计数：workload_filter=17,176；role_filter=7,312；gpu_filter=143；limit_excluded=294。无选中job的请求验证失败。accepted=12加rejected=24,925恰为24,937；这是源审计完成/结构通过集合中的偏置前缀，不是生产在线到达流。

最终在线记录SHA-256：`b5863e144321cc3ef7f64b44dc9391b695c2e511998fdf3a8257ba554b3d162a`。
离线标签SHA-256：`d15b4663262b817a2b8a507f5f95297e2141b36c5f8028985011c5ee87f9aa0e`。
导入实现SHA-256：`08613ef107c59e827ad2d756906340af913475d72123593ad42932f95dce1f8c`。
四张原始表和审计文件SHA详见manifest；源代码/CLI/测试指纹另存`runs/job-candidates-step13/source-fingerprints.json`。初期目录`job-candidates-step13`、`job-candidates-step13-final`及`job-candidates-step13-repeat`是开发过程产物，其实现指纹早于最终版本，不用于本步最终验收。

## 6. 从当前代码复现

前提：在项目根目录、Python>=3.10，现有`data/cluster-trace-gpu-v2020/`原始表及`runs/data-audit-20261013-v2/`审计产物可读。无需安装新模拟器、联网查找或复制trace。以下新目录必须尚不存在；已有目录会明确失败。GB是此次显式内存约定。

```bash
cd /home/a/projects/ai-cluster-agent
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_*.py' -v

python3 scripts/workload-data.py import-jobs \
  --data data/cluster-trace-gpu-v2020 \
  --audit runs/data-audit-20261013-v2 \
  --output workloads/derived/job-candidates-step13-repro \
  --source-kind pai_v2020_user_supplied --memory-unit GB --limit 12

python3 scripts/workload-data.py import-jobs \
  --data data/cluster-trace-gpu-v2020 \
  --audit runs/data-audit-20261013-v2 \
  --output workloads/derived/job-candidates-step13-repro-repeat \
  --source-kind pai_v2020_user_supplied --memory-unit GB --limit 12

python3 scripts/workload-data.py import-jobs \
  --data data/cluster-trace-gpu-v2020 \
  --audit runs/data-audit-20261013-v2 \
  --output workloads/derived/job-candidates-step13-repro-strict \
  --source-kind pai_v2020_user_supplied --memory-unit GB --limit 1 \
  --require-template
```

前两次导入预期退出0/12 accepted/12 unbound；第三次预期退出2/no_compatible_template=1，这是明确拒绝。不要把退出2当作导入成功并编译。

```bash
python3 runs/job-candidates-step13/check-delivery.py \
  workloads/derived/job-candidates-step13-repro \
  workloads/derived/job-candidates-step13-repro-repeat \
  workloads/derived/job-candidates-step13-repro-strict

python3 scripts/workload-data.py validate-ai-template \
  --template runs/job-candidates-step13/template-contract-fixture/template.json

python3 scripts/workload-data.py validate-ai-template \
  --template configs/workload-template.json

python3 scripts/workload-data.py compile \
  --import-dir workloads/derived/job-candidates-step13-repro \
  --template configs/workload-template.json \
  --output runs/job-candidates-step13/forbidden-repro-scenario.json
```

交付检查退出0；test-only合成契约校验退出0/status=synthetic；后两条命令预期退出1，分别报告不支持的AI契约和禁止legacy编译。不应生成forbidden-repro-scenario.json。合成fixture只有最小架构header，测接口/散列/DAG，不能提交给GPU模拟器或称为训练指令trace。CLI对任意真实模板可加`--template 路径`绑定，允许重复提供；未提供时如本次默认保持unbound。关闭单角色过滤使用`--single-role ''`，并不会将多个role拆成独立job。

无需重跑导入时，可直接检查本次最终证据：

```bash
python3 runs/job-candidates-step13/check-delivery.py
```

## 7. 限制与下一步

- 没有实际AI训练trace/通信捕获绑定，没有集合通信仿真；候选结构不能证明Gang或同步训练语义。在线记录完全保留声明实例层次，历史观测ID仅离线，未建立观测worker到训练rank的真实语义恢复。
- 只核对source与历史审计指纹，不独立重新认证发行方；继承审计结构/完成状态选择偏差。首12前缀不能代表全306，更不能代表全部原始job。扫描原始instance CSV的成本仍随全表大小增长。
- 本步模板校验是完整性、资源和依赖校验；架构header与标签不证明ISA可移植性、模型校准、通信字节真实性或实际kernel指令正确。verified外部报告须人工追溯来源。
- 不修改历史CSV/审计数据库，不恢复旧LLM/RL方案，不开启co-simulation，不调用模拟器墙钟推导GPU完成时间；未声明硬件规模或算法收益。
- 第14步建立首个可核验AI训练模板及独立来源验证，再做精确绑定/不匹配测试。当前指导只放在[START_HERE](../START_HERE.md)；后续集合通信运行时必须另行验证因果事件顺序。
