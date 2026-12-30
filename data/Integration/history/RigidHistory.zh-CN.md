# M220 刚体镜像、窄相与接触候选复核

**没有发现应原样补合的通用候选。** 复核以提交文件内容和同轮实测为准。下表均为原 RTX 3070 Laptop 六对进程的帧均耗时比，越小越快，方括号为双侧 95% 区间。涉及重叠、并发和更强假设的变体，优先对照已保留的同轮实现。每行只说明该实验的范围。

|旧试验|源代码对照|历史证据与决定|
|---|---|---|
|densenp|紧凑接触快照。ContactEvents 与 SceneContactRead 的四份源文件及头文件同 `4d69bbd2`。|np5 对 replay3，5 万 animstack PGS 0.947，TGS 0.937。已被 densepos 与 posecombo 承接。|
|densepos|增量刷新形状引用。在其上补入 `c6879a68` 的普通刚体镜像更改即得到 `4d69bbd2` 对应的三个文件差异。posecombo 与该提交的 physx/source 全部相同。|同轮 animstack PGS 0.902，TGS 0.890。已保留，后续还有 `4ad17716` 的逐形状重验。|
|overlap2|将拥有者快照移到提交与等待之间，ComputePass 的两个改动文件和 simultaneous 相同。|np5 对 densepos，5 万 animstack PGS 1.026 [1.018, 1.034]，其余三项跨 1。无独立优势。|
|simultaneous|在 posecombo 之上加 finishWhile 和 CPU 快照重叠，仅 ComputePass 两文件与 SceneDynamics 有别。|np7 对 posecombo，5 万 animstack PGS 0.985 [0.938, 1.033]，普通 PGS 0.987 [0.971, 1.004]，1 万 animstack PGS 和 5 万普通 TGS 也跨 1。保留原生命期边界。|
|parallel10|把槽位、逆映射与路由核验并行化，需要冻结图和额外任务。后续 `72fda0db` 采用拓扑失效与重验。|对 posecombo，5 万 animstack PGS 0.964 [0.931, 0.999]，TGS 与纯动画均跨 1。不叠加并发路径。|
|fourpgs|额外特化四点、非柔顺 PGS 的冲量延迟写回，和后来的接触行分块不同。|对 replay3，5 万 animstack PGS 0.990 [0.986, 0.993]，普通 5 万及 1 万分别 1.008、1.003，区间跨 1。放弃重复分支。|
|issued42|在 pose40 之上新增跨阶段姿态发布标志。pose40 的 SceneDynamics 新增行与 `72fda0db` 到 `4ad17716` 对应变化相符，该标志未进当前源码。|对 pose40，同轮三项 0.970～0.977，区间全部跨 1。对 frame37 的改善不能归于新增标志。|
|combo43|主干已有 graph40 和 pose40 的主要变化。相对 merge57 额外增加 ContactEvents::bindDense 和保留密集帧时跳过清零。|对 merge57 重算，原 5 万 animstack PGS 0.9525 [0.9347, 0.9707]，另四项及四个货架输入均跨 1。异高错序四项相对 frame37 也均跨 1。保留现行校验。|
|arena42|固定行区尝试在准备头时顺带产生行，需单独处理紧凑布局和错误状态。|stage42 对 frame37 的四个固定输入为 0.975～1.002，rigid47 的四个留出输入为 0.980～1.006，八个区间均跨 1。不合入。|
|packet48|SceneContactRead 两文件与 `8197a57d` 相同。其逐对 stageOwner 与后续 sparse59 对非活动槽的重新核验不同。|mixed48 和 churn49 共八项只有 30107 体 animstack TGS 为 0.946 [0.898, 0.998]，余项跨 1。后续 sparse59 对 merge57 在 32749 体稀疏 animstack TGS、PGS 为 0.702、0.681，已由 `8197a57d` 承接，不把收益归于旧 packet48。|

**复核边界**　np5 和 np7 的直接对比逐轮核对同一份对照样本，再用 `Assess.py / interval` 计算候选之间的区间。combo43 对 merge57 依原配对互换两列重算。后期若干累积补丁未包含当时新增的 TgsLaneRows.slangh，单凭补丁不能逐字节重建全部构建输入。留存的 frame、general-sdk 与集成源码的该头文件规范化换行后相同。表中未用最少差异文件数推断整版入库，也未把末态摘要相符当作全帧正确性证明。
