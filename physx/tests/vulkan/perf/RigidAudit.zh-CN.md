# 刚体、碰撞和关节树性能审计

基线为官方 4f5f477 和 Vulkan f776ebe。以下日志相对工作区根，CUDA 源相对 upstream/PhysX/physx/source，Vulkan 源相对 engine/physx/source/vulkan。本文记录初筛和候选取舍，最终三方帧耗以同批完整采样为准。仅在 RTX 3070 Laptop、驱动 616.56 上有测量。

## 首轮实测

RigidBench.cpp 用相同场景源分别编译。强制 eGPU 宽相、GPU 动力学、PCM、保持唤醒。固定 1/60 秒。计时从 simulate 之前到阻塞 fetchResults 返回。两端均用两名 CPU 工作线程。实验没有关闭 CPU 上的 SDK 场景管理工作。下列 3 帧预热、10 帧采样的 PGS 单轮诊断只能定位数量级。GPU 是同步 ComputePass 时间戳总和，等待是 CPU 围栏时间，两者重叠。启动列为 M210 首帧，不含建场。单位 ms。

|工作负载|CUDA 帧均|M210 帧均|M210 GPU|M210 等待|M210 首帧|
|---|---:|---:|---:|---:|---:|
|stack 1000，100 个十层盒堆|1.431|5.122|0.640|0.998|61.018|
|broad 10000，上下交错移动的稀疏盒|1.635|16.527|0.912|1.353|69.903|
|trees 64，固定基座和四个串联转轴|1.248|1.031|0.337|0.476|3119.005|

证据见 out/m211/smoke.py 及 out/m212/{cuda,m210}-{场景}-{规模}.log。同一场景末帧的高度和、平动加转动加重力势能、峰速打印值均相同。输出精度有限，不能据此推断每个分量相同。上述三组 Vulkan 每帧均 3 次同步提交，释放后映射和设备分配统计归零。稀疏场景等待只占约 8%，即使全部消除也不能解释 14.9 ms 的差距。首帧受驱动管线缓存状态等影响，未归因到某个着色器。

### 几何与 Direct 实测

out/m212/geo/result.json 记录同样 3+10 帧 PGS 诊断，三方文件哈希在该文件中。单位 ms。早期候选与最终交付包可能不同，单轮数值不用于认定加速或回归。Direct 单样本为一批速度写入、逆序读取和主机读回，异步操作不在同步 ComputePass 统计范围内。

|场景|CUDA 帧均|M210 帧均|早期候选帧均|候选 GPU|候选等待|候选同步提交/帧|
|---|---:|---:|---:|---:|---:|---:|
|mesh 64|1.309|0.952|0.779|0.347|0.535|4|
|terrain 64|1.626|1.067|0.949|0.349|0.643|4|
|sdf 8|1.302|3.410|3.669|2.656|3.088|4.5|
|dual 8|1.222|1.422|1.369|0.731|0.971|4.2|
|ccd 64|1.613|1.350|0.756|0.225|0.402|4|
|direct 64|0.047|0.113|0.112|未计|未计|未计|

所有五种几何的候选和 M210 末帧摘要相同。out/m212/checked/result.json 另跑 3+16 帧候选检查，单场、双场分别报告 152 对，三角网格、高度场、CCD 各 1216 对，1000 体堆叠 PGS、TGS 各 19000 对。验证负载含通知开销，不混入计时。单场比双场耗时更长，两者遍历方向、候选数量及轨迹不同，不能根据场的个数线性推算耗时。

### 双场首差追踪

dual 8 PGS 的第 13 帧，CUDA 高度和 12.7762022018、最大速率 0.400497019，M210 与早期候选均为 12.7965801954、0.338535547。out/m212/first 和 eight 复查单个与八个实例，首帧汇总相同，第八帧均有差异。为区分既有零法线缺陷与其他原因，在 out/m211/trace 独立构建 RigidTrace.cpp。保持 1.622 m 初始高度、静止、重力、1/60 秒和原材料，启用接触点通知并逐帧导出。三方末帧高度和与速率复现原诊断。compare.py 的 summary.json 记录二进制、原始日志 SHA-256 和逐帧比较。

- 帧号自 0 起。帧 0、1 八个物体全部 13 个状态分量打印值相同。接触位置分量最大差 2.4e−7，法线、分离和冲量大小相同。
- 帧 2 首次出现刚体差异。CUDA 每体重复同一点 128 片，每片一点，法线、分离、冲量均为零。物体 0 的该点为 (2.69989181, 0.749935329, 1.63297462)。两个 Vulkan 版本对此物体均报告 4 片 8 点，在相同坐标取向上单位法线并产生 0.118595906 冲量。CUDA 的 y 速度由 −0.0843764991 降到 −0.24787651，符合仅受重力的增量。Vulkan 的 y 速度为 −0.129280597，与该冲量和单位质量相符。
- 帧 2、9、12 共 3072 个 CUDA 零法线，Vulkan 均为 0。M210 与候选的 104 条报告、960 个点和 104 个刚体样本数值一致。上游 sdfCollision.cuh 第 197 行在距离和偏移同时为零时归一化零向量，convexMeshMidphase.cu 第 901 行的法线投影筛选不能消费该零法线。SDFTriangles.slang 在这个条件下使用场梯度。此次首差与 M210 第 04 组证据吻合，保留物理解和原始差异。本次只解释这一轨迹，不对任意 SDF 误差作同样归因。

### 主机读回候选

out/m211/cache.patch 将宽相结果、普通刚体镜像、形状结果、接触报告等主机读取频繁的映射缓冲区改为优先 HOST_CACHED。Context.cpp 保留 memoryTypeBits、HOST_VISIBLE 和 HOST_COHERENT 要求，无缓存类型仍用首个兼容内存类型。本机 vulkaninfo.txt 有非缓存和缓存的可见一致类型，类型表本身不能证明每个分配实际命中。未修改 API 可见时刻、等待、设备驻留或排序。

out/m211/testcache.py 的 ABBA 初筛，6 帧预热、36 帧采样，无计时查询及验证层。每格为一次进程的算术平均帧耗，单位 ms。原始日志为 out/m212/ab-{0..3}-*.log。

|场景|M210 A1|缓存 B1|缓存 B2|M210 A2|
|---|---:|---:|---:|---:|
|broad 10000|16.386|3.894|3.502|16.870|
|stack 1000|5.289|2.342|2.059|5.082|
|stack 10000|44.259|13.771|14.390|44.010|

这组组合修改值得保留。未把改善分摊给各个缓冲区。SceneBodies::publish 逐刚体消费一个 112 字节 Result，SceneShapes 使用 64 字节 RigidShapeResult。万体万形状的结果布局合计 1.76 MB，未计管理表、事件和接触。布局字节不等于总线流量，Direct 常驻模式还会跳过普通镜像下载。

SDF 附加改动有相同的读取模式。SceneSDFPairs::run 在每次尝试后等待状态，字段路径读回 448 字节队列状态、16 字节接触状态及每管理器 32 字节 SdfLocation。bind 对每个位置核验槽、首片、首点和数量，SceneDynamics 又据此填写求解偏移、力和逐片路由。changes 另有 32 字节头、每管理器至多两项 8 字节变更、8 字节活动项及 16 字节位置，加上对齐和扫描工作区。两块均用于主机读取。分配偏好不改变重试依赖，单独收益未经隔离。

### 放弃宽相工作组内合并和树重拟合候选

普通非聚合未延迟路径，容量 C 为二的幂。BroadPhase.cpp 的 recordPasses 从历史合并边界构造按 (X 下界, ID) 排序的完全二叉树。更新数量驱动查询，建树仍按容量。各层二分求秩最坏合计 O(C log² C)，重拟合 O(C)。当 X 大量重合或跨度过大时，遍历可能访问大部分节点。out/m211/broad.patch 在 128 线程工作组用 4 KiB 共享内存完成前七轮归并和每批最多八层重拟合。保留各层整数节点、排序键、事件、聚合语义和回滚。按循环推算 C=65536 时完整更新派发由 37 降至 16。

out/m211/trials.py 的 cache 与 tiles 均有主机缓存调整。tiles 同时包含只在粒子求解使用的 ParticleSolve 改动，这两个刚体场景没有粒子系统。PGS 8 帧预热、48 帧测量。未插桩两轮 broad 10000 帧均从 3.434、3.609 变为 3.303、3.813 ms，stack 1000 从 2.049、2.025 变为 2.033、2.035 ms。另两轮 broad 诊断 GPU 从 0.856、0.938 变为 1.010、0.963 ms。未见稳定端到端收益。共享内存、组内同步和单一大管线的资源负担有待分离，不能把派发数直接当作收益。保留 M210 归并算法。极稀疏更新和同轴退化仍值得在专门场景复核。

## 覆盖与剩余风险

以下证据取自 out/m210/run/vk。组件数量是验证规模。只有标注时间的项目属于性能数据。对照时保留 RELEASE-EXCEPTIONS.zh-CN.md 第 1、2、3 组适用边界。

|CUDA 路径|Vulkan 工作及实证|分析和决定|
|---|---|---|
|gpubroadphase/PxgCudaBroadPhaseSap、PxgAABBManager、broadphase、aggregate|BroadPhase 的创建、更新、删除维护 previous/current。bp.log 独立 120 帧 57549 新增、53462 移除，集合一致。aggregate.log 3072 分量，broad_phase_selection.log 15360 分量无超差。|保留 publishPairs 场景降序，避免原子追加顺序扰动岛分配。聚合链有原子竞争，极密输出受容量限制，tgs.log 的 270 叶形状溢出重试恢复 62 对。未把 CUDA 重复事件计为吞吐量。|
|gpunarrowphase/cudaSphere、cudaBox、cudaGJKEPA、convexCoreCollision、pairManagement|PrimitiveManagers、PrimitiveNphase、BoxPcmNphase、HullPcmNphase、CoreNphase。tgs.log 原语 138788 对，峰差 9.54e−7，盒 4099 对，峰差 0。|PCM 命中、退化 GJK、裁剪和材料分支决定成本。单一盒堆不能代表所有凸核。保留分几何着色器和历史映射，主机报告改用缓存偏好。|
|gpunarrowphase/convexMesh*、convexHFMidphase、convexHeightfield|SceneMeshes、MeshMidphase、HeightField、MeshPost。bp.log 高度场 1999 点、1039 片。tgs.log 网格 1142 片、1218 点含 10 个四片对。|SceneDynamics 读取 MeshStatus 决定扩容重试，失败前不可提交部分历史。几何驻留减轻重复传输，候选总量、区域编辑和最坏栈深仍要跨卡观察。|
|gpunarrowphase/trimeshCollision、sdfCollision，gpusimulationcontroller/PxgSDFBuilder|SceneSDF、SceneSDFPairs、SDFQueue、SDFTriangles、SDFPatches。compare.log 查询 8462，普通 22 帧、修改 36 帧无超差。sdf_builder.log 构建 483248 样本，例 7 的 98304 点用时 1.710 ms。|双场根队列和候选流量不均，emitOnly 能避免部分重复遍历。保留溢出恢复、镜像和零法线控制，原版镜像漏 28、零法线后 10 帧超差。构建时间不等于场景帧耗。|
|ScScene/PxsCCD 公用扫掠及 gpusimulationcontroller 形状更新|SceneDynamics 及 SceneShapes 维护历史和推测距离。ccd.log 普通 7488 一致。direct_ccd.log 40/720、生命周期 112/864 超差，26 和 32 个普通控制均匹配。|扫掠重入、局部编辑和跨帧历史有严格依赖。保留现有 CCD 发布顺序，避免重放旧边界。全场景扫掠与 Direct 仍按 SDK 限制分开。|
|gpunarrowphase/compressOutputContacts、gpusolver/accumulateThresholdStream|ContactChanges、ContactEvents、ContactModify、ForceThreshold。tgs.log 对 1027 任务、17 键、33762 冲量及错误恢复通过。compare.log SDF 修改 176 个有序点完全相同。|CPU 的通知和修改会影响当帧实际求解，直接删除 np.finish 会过早读取。保留事件顺序，两个求解器各 9 处原版阈值标志已知差异单列。|
|gpusimulationcontroller/PxgBodySimManager、PxgShapeSimManager，gpusolver/preIntegration*、integration*|SceneBodies、SceneShapes、TgsFrame、RigidPartition。tgs.log 257 体的驻留场景，未编辑 0 行、编辑 1 行、回收 14 行。bp.log 唤醒 2/39/1 次发现、持续、丢失。|未改拓扑时 dirty.empty 提前返回。拓扑变化会验证全部边并复制状态，避免破坏已发布指针。高频断裂或休眠抖动的代价未由常醒栈覆盖。|
|gpusolver/constraintBlockPrep*、solverMultiBlock*、PxgSolverCore、PxgTGSCudaSolverCore|TgsBodies::solveContactIsland、TgsContacts、PgsContacts、TgsAverage、TgsRouting。tgs.log 28114 受力片，其中 12084 滑动、8899 黏着，未插桩重放逐位一致。|分区稀疏或静态负载偏斜影响并行度。保留 PGS 摩擦轮次、TGS 子步、恢复系数和速度轮前的 CCD 写回。32 位分区掩码不是子组宽度要求。|
|gpusolver/constraintBlockPrep、artiConstraintPrep2，gpuarticulation/forwardDynamic2、internalConstraints2、inverseDynamic|TgsJointPrep、TgsJointSolve、LinkD6、SceneArticulations、ArticulationImpulses。tgs.log 41632 关节、416595 行。设备内 8 次均值，2049 棵短树 16392 连杆 PGS timeline 2.329 ms，12 棵树 778 连杆的 TGS timeline 17.374–20.542 ms。|长树内部正反遍历限制并行度。两组拓扑和求解配置不同，不能解释为算法速度比。保留跨分区传播和冲量记账。多肌腱 42/320 原版差异仍记录。|
|gpuarticulation/articulationDirectGpuApi、gpusimulationcontroller/PxgSimulationController|SceneRead/Write、SceneArticulationRead/Write/Update。compare.log 树 19 读、14 写，2304 记录峰差 3e−8。articulation_events.log 9216 分量峰差 2.98e−8。|异步槽复用前须确认完成。保持等候信号、失败状态与 SDK 编辑可见性，无裸 CUDA 指针兼容。DirectBench 的全量读回应单列，不能代表渲染器只在设备消费的成本。|

## 使用新负载

- stack 持续承载重力，列距 1.25 m，宽 1 m 的方盒初始上下接触。broad 刻意隔离无接触下的移动开销，仍含完整积分和主机同步。trees 每棵共五个连杆，绕 Z 轴转动。
- mesh 和 terrain 采用相同高度采样值、0.5 m 间距，边长为 5 × ceil(√N) + 6 个样点。不同地形表示的三角划分不保证一致。每四个刚体依次为球、胶囊、盒和 64 顶点凸棱柱。sdf、dual 上方均为带场的斜切三角网格，下方分别为普通、带场网格。ccd 每步计时前重新放置球并向下发射，速度 240 m/s，单步越过 1 m 平台。
- time 与 diag 在末帧读全体状态。check 在每帧计时区间外检查，接触场景还打开通知，单列验证。minY 为质心高度，不能当作几何穿透深度。能量按单位质量、当前惯性张量、速度和重力计算。持续重发 CCD 包含外部做功。峰值只涵盖实际取样的帧。最终状态摘要用于发现异常，不能代替按原阈值逐字段的正确性回归。
