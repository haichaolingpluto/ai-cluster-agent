# 模板目录

当前`causal-validation.json`是design_only因果示例，不是可绑定的AI模板。
历史`configs/workload-template.json`是l1_bw微基准代理，不能当BERT使用。

第13步新增的AI模板格式、状态、来源散列、rank/资源和通信DAG校验统一记录在
[数据协议](../../docs/DATA.md)。目前没有经过真实训练捕获验证的AI模板；研究job保持unbound。
测试内生成的toy trace和报告仅验证契约接口，不注册为研究模板。
