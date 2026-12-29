# 旧实验取舍与复测条件

先按补丁名或旧运行库名搜索本页。Git 分支与合并点见[来源](Audit.zh-CN.md)，非 M220 的更早工作树与实验见[遗漏排查](Omissions.zh-CN.md)。补充证据分为[普通刚体](RigidHistory.zh-CN.md)、[Direct 与提交](DirectHistory.zh-CN.md)、[粒子、FEM、蒙皮和 SDF](History.zh-CN.md)。本轮用新版本重测的结果以[集成报告](../README.zh-CN.md)为准。

**先排除无效和有反证的方案。** 无效表示实现遗漏语义，测量不能用于决策。有反证表示这版实现的通用提速假设已在明确负载上受挫。只有表中注明的前提发生变化才值得重开。承接表示已有同方向后继，可能只选了其中一部分。条件表示存在局部信号或更稳妥的替代路径。搁置表示证据不足，不据此断言算法在所有设备都无效。旧记录中最值得补测的 [curl 已在本轮单独核实](Curl/README.zh-CN.md)，结论随此次审计更新，旧计时数字不变。

[Registry.json](Registry.json) 保存原来每轮的成对进程帧均值（微秒）、对照和候选的核心 DLL 摘要、末态变化轮数与原始结果清单摘要。用 [QueryHistory.py](QueryHistory.py) 可离线重新计算和筛选。使用 Python 3.10 或更高版本，在本目录执行以下命令。

```powershell
python -IB QueryHistory.py --verify
python -IB QueryHistory.py --decision 反证
python -IB QueryHistory.py --label curl
python -IB QueryHistory.py --label sparse59 --base merge57
python -IB QueryHistory.py --label overlap2 --base densepos
```

* 在 221 份 Run.py 结果目录核过 7,587 条日志摘要，发现 6 份结果是联合时间线归档的整批副本。按结果 SHA-256 去重后有 215 批、7,203 个独立日志摘要。其中 108 批计时，107 批检查。计时包含 5 批单轮离线冒烟，未对它们估计置信区间。
* 留存 274 组配对，共 919 个场景比较，261 组核回原评估报告，13 组用同批原数据补算，包括 churn49 的 24 个 CUDA 进程及容易混淆的同代增量。去掉多个参照共用的逐轮序列后，覆盖 103 批多轮计时的全部 6,094 个进程。不同参照不能相加当成独立试验。关联检查按 DLL 散列和检查批次去重，不能代替每项算法的专项验证。状态摘要相同也无法证明每个分量相同。
* 帧时比为候选除以对照，越小越快。沿用仓库 Assess.py 的配对对数均值与双侧 95% t 区间。少于六对只作筛查。多项筛查未做多重比较校正，单个偶然信号不构成通用收益。CUDA、Vulkan 及不同时间窗各自保留，不能把改动的比值相乘。
* 对 181 份 lab 累计补丁，逐一用 45311305 的前像在隔离 Git 索引重建，并核对补丁声明的后像哈希。Registry 中 exact_source 只标记重建后 physx/source 路径与某个实际提交完全相同的情况。部分补丁缺当时的新增文件，例如 TgsLaneRows.slangh。空值不代表方案尚未合入。归档记录保留相对文件名供原机定位，未公开原机器路径、二进制和完整原日志。
* 本页的证据限于 RTX 3070 Laptop。设备差异应以同机新旧运行库交替测试确认。

## 按历史标签查找

|历史判定|实验名或对照|已进入历史的相关提交|处置与重开条件|
|---|---|---|---|
|参照|`cuda` `m210` `m219` `control` `accel` `integrated` `combined` `native` `combined19` `frame37` `candidate`|`4f5f4773` `f776ebeb` `4131c34b` `45311305` `d12d1295` `8345dad3` `01b26fe1` `89cc79bd`|不单独算作可合并算法。candidate 按批次和 DLL 区分，早期组合不能当作最后的发行包。|
|承接|`batch` `events` `cleared` `slots` `slotfree` `packedbp` `swift` `free` `finite`|`1059ff14` `9022dfdd` `2c1a2a9e` `65a32b59` `68c46bb8` `7ddc72c2`|Direct 单形状批量发布、事件、槽位、连续宽相输入和无约束路径各有后继。只在适用性检查成立时使用。|
|承接|`snapshot` `attrs` `reuse` `route`|`a06ec872` `956a8c64` `9c1b424e` `8ca5ce27`|迁移、体属性、上传头和形状索引复用已按不同条件落地。早期三四轮仅为筛查。|
|承接|`lane` `motionpack` `routing2` `slotfast` `fastlane` `lean` `rows` `npkeep`|`a57888f4` `8345dad3` `4d69bbd2`|主机镜像、窄相输入和设备接触读取的多代组合，收益不可相加，保留当前完整校验。|
|承接|`islandflag` `sleepmap` `mergenodes` `treekeep` `refit`|`ddcdf781` `e79c2fb6` `ab6b75c2`|岛屿和连续宽相更新有更晚的条件性复用。失活、睡眠、重建必须重新检查。|
|承接|`deviceheader` `routeresident` `replay3` `pipeline3` `stream1`|`394ab6cb` `3d39590c` `c6879a68`|设备路由、头核验和按需镜像已有合入路径，单项和组合不能叠加计收益。|
|承接|`densenp` `densepos` `onlyposes` `posecombo`|`4d69bbd2`|定位引用和快照已承接，完整组合的源码与提交相同。|
|承接|`ordinary9` `one16`|`91339911` `81fc8f2e`|稳定普通刚体路由与单块激活已有对应实现，不合入旧快照。|
|承接|`stable24` `owners25` `query24` `lane26` `integration32` `meta32`|`fda2341a` `3d394579` `b62b5090`|注册证明、反向稠密查询和按片分块的后继已在，32 为组合，写入宽度不代表子组宽度。|
|承接|`graph40` `pose40` `merge57`|`72fda0db` `4ad17716`|岛变化失效与唯一姿态重验已纳入。更激进的 issued42 另记。|
|承接|`sparse59`|`8197a57d`|稀疏映射的非活动槽复验，已通过 exp-sparse-contacts 合入。不要再次套用补丁。|
|承接|`phase` `radix` `both` `base2` `early` `transient9` `fluid55` `fluid61`|`e0a95b40` `8ed99c40` `043d3408` `09b01780`|均相、扫描、私有迭代、修正和向量存储已有后继。向量读写的单独分支已并入。不能把全组改善全归于排序。|
|承接|`plane` `shell13`|`5d7b8497` `01b26fe1`|静态平面和布料分区。保留原始 FEM 差异，提速不等于通过 CUDA 数值对照。|
|承接|`split` `overlap` `fieldgrow` `sdf28t48`|`45311305` `ff7b89a3` `60af98d1` `e1213396`|按层选择搜索、间接调度、队列预留和短前沿合作已有后继。修改阈值需新平台的跨尺寸证据。|
|无效|`fpeak`|—|旧峰值计算漏写编辑回调分数。保留原测量，禁止用其证明收益，先恢复完整语义。|
|反证|`delta30`|—|设备差量回传在三组 5 万体均慢 34% 到 45%。只有重做影子表访存并在相同窗口证明端到端收益才重开。|
|反证|`reduce64`|—|8 项对照中双 SDF 13 体独立负载慢 13.5%，标准组无可靠收益。仅在更换归约算法或硬件后重新立项。|
|反证|`frame66`|—|复用快照空间未产生通用收益，5 万体 TGS 慢 1.8%，余下区间含 1。仅在分配模式发生变化后重测。|
|条件|`gather`|—|对已选 plane 的 24 对末态均变化。8 体 PGS 慢 4.2%，但逐一去掉一对，8 个区间有 4 个包含 1。搁置此版，先核对数值，不能拿对早期 M219 的收益代替增量结果。|
|反证|`overlap2`|—|和同轮已选 densepos 比，5 万体动画堆叠 PGS 慢 2.6%，其余未确认。只否定该版叠加的通用收益，改依赖图后可重测。|
|条件|`team`|—|全程协作有筛查反例。小场景较快但 128 体三轮慢约 54%，只支持条件路由。三轮不估计长期比例。|
|条件|`gpuqueue` `batchmotion`|—|同一个核心 DLL 的两种用法。纯缓存读取局部有利，真实设备消费未成立，另有普通读取回退。只在明确批消费边界和依赖时复测。|
|条件|`combo43`|`4ad17716` `8197a57d`|对 merge57 的 5 万体动画堆叠 PGS 为 0.953 [0.935, 0.971]，其余八组包含 1。缺跨布局增量证据，不整包恢复。|
|条件|`arena42` `issued42` `bind40` `packet48`|`4ad17716` `8197a57d`|原始堆叠或单布局有信号，缺跨布局增量证据。对照简化后的 merge57 与 sparse59，不整包恢复。|
|条件|`planes67`|—|转置接触头仅 1/5 场景有利，改变几何、稀疏率或 GPU 后才考虑重测。|
|条件|`parallel10` `fourpgs`|—|部分单点小收益，未证明能覆盖额外分区或延迟写回的维护成本。保留独立对照，等新负载。|
|条件|`fused24`|`b62b5090`|提前融合对一组 PGS 有利，直接配对的堆叠动画更支持 stable24。勿叠加两套相同的证明。|
|反证|`sdf28t16`|`e1213396`|相对已选 sdf28t48，8 体单 SDF PGS 为 1.162 [1.084, 1.246]。保留 48 的后继，其他设备重新评估交叉点。|
|搁置|`curl`|—|新集成版已复测。标准负载、对撞流和反向复测中，合格场景均未证实稳定收益。长窗 10 万与 50 万流体均越界，排除整项计时。保留独立补丁及专项，无新设备或访存证据时不重复筛选。|
|搁置|`submit2` `motion31`|—|单独改提交 API、更新绑定并复用录制缺少稳定端到端收益。同步语义或设备能力变更时另测。|
|搁置|`packet68`|—|窄相固定复制量下降，五项端到端区间均覆盖 1。需实际总线或调度瓶颈证据再重开。|
|搁置|`simultaneous`|—|对 posecombo 同轮四项都未证明额外收益。新增重叠需关键路径变化证据。|
|搁置|`geometry51` `nodes50` `route52` `refit56`|—|几何、节点、路由、重拟合在变化工作负载未取得稳定增量收益。只随新工作负载和失效模型复测。|
|搁置|`threaded12` `zeros14`|—|自碰并行、删减清零方向缺跨输入证据。必须保留错误、写入和复用语义。|
|搁置|`ahead` `hash` `packed` `stores`|—|预取、哈希、法线打包和写回调整未证明相对同代实现的通用收益。需新访存剖析。|
|搁置|`fused` `ftaps` `sdtile` `sdscan` `smallscan`|—|SDF 融合、采样和分层扫描没有稳定增量结果。新实现需同时检查单、双 SDF 及大尺寸。|
|搁置|`slot23` `wake2` `target35` `sqlinear`|—|保留旧失效检查和结果可见性。历史专项没有足够的通用增量证据。|
|条件|`dense2`|—|对 refit 的 5 万体宽相 PGS 四对 0.979 [0.972, 0.986]，动画及另一批不同几何三项未确认。需要独立布局和同代增量实测。|
|搁置|`bitmap` `cap` `defer` `dynamic` `fixedposes` `fusedbp` `geometry` `gpuindex` `hostout` `isle` `mirror` `motion` `noslab` `outputs` `pipeline` `scenequery` `soa` `streambound` `tasks` `two`|—|早期独立试探，包含小样本和局部正信号。未证明在已选组合上仍有独立通用增益，不能当作负收益的证明。新证据需对最新同代对照。|
