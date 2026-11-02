# Reference clock protocol v2

此接口已用于小型 V100 + NS-3 因果验证；完整任务运行时、异构/共享模式和长期数值精度仍未验证。

## 时间语义

控制 RPC 本身不推进虚拟时间。GPU 时间来自底层 CORE/ICNT/L2/DRAM 的下一时钟域边沿；
绝对秒时间向上量化到皮秒。不同域在同一原生时刻触发时，一次 step 处理这些域。
`internal_edges` 是内部推进调用次数，`advanced_cycles` 是核心计数器实际增量；二者不等价。
底层仍使用 double 时钟，当前没有改写其全部数值表示；量化避免每一步舍入积累，但不消除底层长时浮点漂移。

空闲 GPU 重新提交时冻结的局部时间轴以当前提交时间重新锚定，下一局部边沿映射到该时刻。
这是明确的空闲相位策略，不表示已模拟空闲期间的刷新、功耗或真实时钟相位。
`reset-mode=none` 保留实例；`epoch` 调用原有 init 重置时钟/计数等，它并非彻底冷启动。
需要冷启动对照时必须使用新进程。global 与 native 两个锚点避免局部重置使全局时间倒退。

## 命令

每个 TCP 行是一个 JSON 对象；连接后首先收到 hello，包含 version=2、time_unit=ps 和 reference_event_step=true。

- submit：task_id、trace、submit_ps；不提供时间时使用 daemon 当前时间。空闲时可跳到未来；有未完成工作时禁止跳时提交。
- peek：返回 peeked，包含 pending 和 next_ps；空闲时 next_ps=null。就绪准备不推进时间。
- step：at_ps 必须等于 next_ps；只处理一个内部时钟域事件，先返回零个或多个 done，再返回 stepped。
- advance_ps：until_ps 是上限；在第一个任务完成处提前返回，或推进到上限。必须依据返回的 now_ps 继续，不能假定已走到请求上限。
- advance：until_ns 的旧单位入口，同样使用真实时钟域且可提前返回；这是 v2 语义变化，旧客户端需要根据返回时间继续。
- bye：断开当前会话，GPU 服务本身可接受下一个会话。

每个 done 含 finish_ps、submit_ps、核心周期数、完成 kernel 数量与总数。finish_ns 为 finish_ps 向上取整后的诊断值，参考同步使用 ps。
stepped/advanced 含 now_ps、next_ps、pending、internal_edges、advanced_cycles、stopped_on_done。
非法时间/重复进行中的 task ID 返回 error，不执行指定推进。模拟上限/异常返回 error 并停止该 daemon，不能复用部分推进的状态。

## 协调与边界

NS-3 参考程序在 PS 分辨率下把每个 GPU 的下一边沿安排成 NS-3 事件。网络与 GPU 共同由 DefaultSimulatorImpl 的事件队列按时间驱动。
每个 step 的 done 必须满足 finish_ps=NS-3 当前时间；因此不会在推进到较晚时刻后把完成塞回过去。
该原型沿用 NS-3 的同刻事件插入顺序，尚未实现完整运行时的分阶段同刻收集/决策屏障。
控制器知道下一内部时钟事件，但这些信息不会自动作为未来任务完成时间提供给 Agent。

当前是一边沿一 RPC 的慢速参考模式，不能直接作为大规模训练环境。后续批量推进需要安全前瞻或回滚，不能把提前返回单 GPU 的接口当作多 GPU 批处理保证。
