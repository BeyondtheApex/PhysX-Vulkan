# 粒子、后处理与 Direct 数据通路审计

本文的测量来自 RTX 3070 Laptop、驱动 616.56。上游为 4f5f477，M210 为 f776ebe。路径 `out/...` 相对于原工作区。以下早期试验用来解释选择，最终版本、轮数、异常和整体验收以对应批次原始日志为准。未在 AMD 或 Intel 运行。未将 CUDA 已知偏差改成通过。

## 负载和统计口径

- [FluidBench.cpp](FluidBench.cpp) 使用相同 SDK API 和初始值，PGS 或 TGS，步长 1/120 秒，4 次位置和 1 次速度迭代，96 邻域上限。选 1024、10000、100000 或 500000 个粒子。立方阵列沿 +X 滑向敞口箱，重力为 −9.81，5 个刚体箱面。初始间距 0.1，粒子间接触半径 0.18，内部点有 26 个几何近邻。fluid 含自碰撞、黏度、涡量、表面张力和内聚，granular 使用相同初态和自碰撞固体摩擦。两端预先上传 36N 字节，结束后下载 36N 字节。每帧计入 simulate、fetchResults 和 fetchResultsParticleSystem，排除首次上传和最终读回。检查全部活跃槽的相位、逆质量、位置和速度有限性、箱底及侧壁越界，输出末帧质心、动能和重力势能加动能。耗散场景中后者不守恒，也未包含材料储能。particleContacts 是场景公开的粒子接触统计，不能当作粒子近邻总数。
- [PostBench.cpp](PostBench.cpp) 每轮重复构建独立邻域并做一次平滑，读取主机结果。点云为单层规则薄片，点距 0.125，支持半径 0.25，强度 0.5。smooth 使用 0.25 网格，fine 使用 0.0625 网格。在接口中用 pgs 占位，无场景求解。两端均可运行 smooth。原版 `PxParticleNeighborhoodProvider.h` 推荐网格宽度为两倍接触偏移，`SmoothingClient.cpp` 有更细网格漏邻居的原版探针。fine 按 Vulkan 扩展语义与 M210、双精度几何计算对照。末次逐点复算仅在计时外检验输出。校验值为位模式滚动摘要，不能代替逐分量比较。
- [DirectBench.cpp](DirectBench.cpp) 首次模拟后保存设备索引。每轮在两份速度之间交替，写入后按逆序读取并传回主机，逐帧在计时外按位比较。含末端等待，不含初始模拟，不测穿插求解的吞吐。CUDA 使用两个事件，读请求失败时仍先等待已提交的写。Vulkan 用两个二进制信号量连接设备写、设备读和复用的传输命令缓冲，等待最后一个围栏并检查两个状态字。初始上传 32N B，包括正反索引和两份向量。每轮逻辑读写各 12N B，索引共 8N B，主机收回 12N B，Vulkan 另有 8 B 状态。这些是应用层有效字节数，未包含驱动搬运、SDK 内部元数据和缓存行为。
- 诊断模式的 GPU 时间只含已计时的同步 ComputePass。Direct 和独立后处理通过显式提交执行，计数器为零时 GPU、等待、提交数均无此项覆盖。显存峰值仅覆盖统计启用期间内部 Buffer，外部输入、命令、管线及驱动开销另计。校验层时长单列。

## 现场数据

早期全链路冒烟，PGS，预热 3 帧，再采 10 帧。表中是单轮均值，单位 µs。Vulkan 使用 diag，CUDA 未加时间戳，适合定位规模转折。日志在 `out/m212/{cuda,m210}-场景-规模.log` 和 `out/m212/geo/direct-64-pgs-0-*.log`。CUDA 100000 流体末帧动能 67617.4602487，M210 为 67617.4602484，两者越界数均为零。总量吻合不能证明每个粒子的轨迹相同。

|工作负载|CUDA|M210|观察|
|---|---:|---:|---|
|fluid 10000|2448.78|1676.37|末帧公开接触计数 484|
|fluid 100000|3579.08|5433.58|M210 每帧 4 个计时提交，GPU 4798.03、等待 5034.18，峰值 292089920 B。第一帧 3401953.7 µs，含首次建立管线等成本|
|granular 10000|2338.47|1393.44|同箱体、迭代、邻域和规模，保留固体冲量|
|direct 64|47.37|112.62|每轮回传 CUDA 768 B、Vulkan 776 B。每版含预热验证 832 个向量|

### 粒子 Jacobi 冲量

对照 `out/m211/trials.py`、`out/m212/trial-*-{cache,tiles}-*.log`。cache 先调整了部分映射内存选择。tiles 批次同时含宽相分块候选和粒子冲量候选，因此数字代表组合试验。每组预热 8、采样 48 帧，PGS。先对调顺序测 4 轮 diag，再同序测 4 轮 time。下表每版每种模式各两轮均值，单位 µs。三个工作负载分别检查了 8 份末态文本，每组内部均一致。

|负载|time 原|time 候选|diag GPU 原|diag GPU 候选|
|---|---:|---:|---:|---:|
|fluid 100000|6193.39|4807.14|5352.59|4062.79|
|fluid 500000|22501.92|17542.51|21536.79|16414.88|
|granular 100000|4343.48|4493.92|3795.35|4016.76|

**解释与决策。** `ParticleSolve.slang` 在 stage 0 依次检查所有邻居的两分量力，仅固体接触分支可能修改它。候选记下首次可能改写的 k，暂存和 stage 2 发布都只处理从 k 开始的后缀。将 k 放在临时 XYZ 校正量尾字，stage 1 保留它，stage 2 对外恢复原先的 +0。混合相中首个固体接触后的流体行照常复制。保留原始力读取和有限性检查、遍历顺序、迭代次数、内存容量、错误回滚和阶段屏障。全流体列中每个有向邻居每次迭代少 8 B 暂存写、8 B 暂存读、8 B 正式写，这是逻辑流量推算。100000 和 500000 的流体结果支持保留该方向。固体分支有额外索引逻辑，上表 time 增加约 3.5%，应在正式批次继续报告，现有两轮不足以外推到所有固体负载。

**内存边界。** `ParticleSimulation::prepare` 以总容量 C 和最大邻域 L 分配 contacts，按 4C(3L+1) 字节计算。fluid 至少需要 4(4+4G+16C+2CL) 字节，G 为组数。500001 槽、L=96 时，仅 contacts 已需 578001156 B。500000 组的候选诊断峰值为 1571560720 B。别的设备需同时核实单缓冲范围、可分配内存和实际峰值，不能下调邻居数掩盖分配失败。

### 独立点云邻域

对照 `out/m212/postab/result.json`，预热 6、采样 32、交替 4 轮 time。表中为各轮均值的中位数，括号内为范围，单位 µs。pcache 和 post 之间只改查询。重编记录见 `out/m211/post.log`，覆盖 ParticleSmoothing 和 ParticleCovariance。两个模块共用此查询，表中只计平滑。

|输入|pcache|post|对双精度几何峰差|
|---|---:|---:|---:|
|fine 1024|387.88 (350.57–420.97)|194.52 (178.13–240.16)|1.19e−7|
|fine 10000|2276.15 (2268.70–2288.29)|261.95 (244.28–284.38)|4.77e−7|
|fine 30000|5689.79 (5678.96–6601.93)|296.18 (257.46–306.55)|9.54e−7|
|smooth 10000|219.07 (190.26–258.07)|212.50 (184.67–261.63)|4.77e−7|

**解释与决策。** `ParticleNeighborhoodQuery.slangh` 的独立细网格分支原先逐点扫描整个相交 z 切片，单层时要检查 N² 个候选。修改后按有序 (z, y, x, 源索引) 查找第一个相交格，遇到不在范围的键时二分跳到严格更大的可行键。符号位翻转后按无符号范围饱和，保证坐标极值和空行跳转。保留累加次序。全部点都落在同一邻域时仍可能需要二次工作量。单层细网格有稳定收益，常规网格波动重叠。场景内回调继续直接用求解器邻居列表。

所有轮次同输入的状态和位校验值一致，fine 与 `out/m212/prepost` 的 M210 摘要也一致。另在 `out/m212/postcheck` 校验 fine 30000 和 smooth 10000。运行 `python -I -B CheckPostOrder.py` 可独立复验细网格跳转。种子 912733，2000 组稀疏整数坐标，包含非活动哨兵，两端极值及 9 种半径直至 UINT_MAX，18000 次查询共选中 282884 项，顺序与直接筛选相同。首次临时主机脚本误将哨兵位置当作数组末端，二分可能返回哨兵后一位，已修正测试边界。该模型只验证整数寻址和顺序，真实 shader 及设备可见性仍须实机测试。

## CUDA 与 Vulkan 对应和风险

下表源目录分别为 `physx/source/gpusimulationcontroller/src`、`physx/source/gpunarrowphase/src` 和 `physx/source/vulkan`。未单独计时的内部阶段不分摊场景均值。正确性记录来自 `out/m210/run/vk` 同名日志，偏差另见工作区 `RELEASE-EXCEPTIONS.zh-CN.md` 的 01、06–09、17–18。

|CUDA 源码|Vulkan 实现与证据|处置及剩余风险|
|---|---|---|
|PxgPBDParticleSystemCore、PxgParticleSystemCore、CUDA/particlesystem.cu|ParticleActor、Buffer、Bindings、Transfer、Frame。particles 记录 11 缓冲区、855 活跃，双系统 512 帧和 31 次重试。particle_phases 对比 38880 分量逐位一致，particle_phase_switch 仍有 1457 超差|保留已提交状态和候选双缓冲、脏标志优先级和重入语义。低活跃度时排序仍按容量调度，压缩必须保留非活动槽和旧邻居历史|
|CUDA/particlesystem.cu、PxgParticleNeighborhood|ParticlePredict、Order、Neighbors、Bounds。particles 中 33107242 个排序字和 3793100 个邻居项相同，49152 列超过 32 项|每位组 4 比特，偶数轮稳定排序，每轮直方图、扫描、散射各一次，另有清理和发布。128 线程组的 4 个 32 位掩码是数据布局，未依赖硬件 wave 宽度。扫描用单组处理 16×tiles，密集哈希冲突会增加 27 格遍历。先保序，待有分阶段数据再改|
|CUDA/particlesystem.cu|ParticleDensity、Solve、Vorticity、Parameters。particles 的 60 次迭代 8415736 项、12072376 个冲量分量一致，另含 8 类拒绝及恢复|采用上文候选，保留材料、涡量及 FP32 融合顺序。原版散度有 30174/78940 项不同，校正诊断 0 项不同，严格原版差异仍存在|
|CUDA/diffuseParticles.cu|ParticleDiffuse、ParticleTransfer。particle_diffuse_contacts、terrain、prior、order 合计 5280 个分量逐位相同|每切片平流、扫描和压紧，发布时每切片回传 4 B 计数。不能消除全系统错误合并。新 fluid 未开启弥散，不据此外推气泡或喷溅吞吐|
|CUDA/cudaParticleSystem.cu、particleSystemMeshMidphase.cu、particleSystemHFMidPhaseCG.cu|ParticlePrimitives、CoreContacts、MeshContacts、SDFContacts、Triangles。particle_terrain_stress 1382016 分量峰 4.77e−7，混合高度场和饱和场景有原版偏差|候选形状循环和接触上限会放大调度，按真实行数做间接派发需先验证饱和计数、稳定桶次序和失败重试。保留当前上限|
|CUDA/rigidDeltaAccum.cu、PxgParticleSystemCore|ParticleConstraints、Island、Links、SceneParticles。历史 `out/triple/plong/fast.log` 中 11340 行单次 GPU 求解中位 233.48 µs，范围 151.72–374.58|保持稳定分组和共享体反馈顺序。前述历史单内核级试验不代表本轮场景性能。关节传播、体积粒子流依赖和布料组合仍按 06、09 独立核对|
|PxgParticleSystemCore、PxgFEMClothCore、PxgSoftBodyCore|SceneParticles、SurfaceParticles、VolumeParticles、VolumeParticleSolve。particle_callback_grid、failure、retry 各 29400 分量逐位一致，callback_change 3958 超差。M210 双系统加布料 1024 粒子 PGS/TGS 1763.91/2133.50 µs，6/5 次同步提交|该场景每系统仅两个近场粒子。predict 会读错误字和包围盒，保留完成点。回调在录制时借用缓冲区，到 fetchResults 前禁止释放。不能在 begin、advance、post 之间随意复用旧视图|
|PxgSmoothing、PxgAnisotropy、CUDA/anisotropy.cu|ParticleSmoothing、Neighborhood、Covariance、Anisotropy。smoothing 55584、anisotropy 166752 分量逐位一致|独立点云按上文跳转。各向异性需额外中心化协方差和主轴处理，本轮平滑成绩不代表这些成本。保留外部设备输出以供渲染消费|
|PxgIsosurfaceExtraction、PxgSparseGrid、CUDA/isosurfaceExtraction.cu|IsosurfaceParticles、Grid、Mesh。稠密、稀疏分别 114176 分量，超差 11、6，稀疏另 1 项拓扑差|稀疏目录有原子探测和键归并，已对有效网格、顶点及三角形使用间接派发。保留活动索引、边界和法线顺序。未测独立网格生成吞吐，不能用平滑收益替代|
|PxgArrayConverter|ArrayConverter。array_converter 的 6 个打包流、保护区及位模式通过|保留步长和非对齐保护，需按真实属性格式单测带宽|
|PxgSimulationCore 的 get/setRigidDynamicData|SceneRead、SceneWrite。direct 64 冒烟见上，另有显式设备 0 的 1000 体校验，每帧比较全部 1000 个向量，共 19000 个|snapshot 和 prepare 每次遍历全场景动态体。小选集也有固定准备成本。若要缓存，需针对重插、休眠、索引复用、运动学和未提交编辑做失效验证。公开 API 保留二进制信号量和状态字，未来渲染器宜直接消费设备缓冲区|
