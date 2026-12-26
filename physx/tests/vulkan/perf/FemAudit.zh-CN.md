# 形变体与耦合路径审计

范围为 PhysX 5.9.1 基线、M210 与本阶段候选。下列路径在 physx/source 下，CUDA 原件在独立的 upstream/PhysX 树。实测数字限 RTX 3070 Laptop，所有输出路径相对工作区。单次诊断、带验证层的执行和正常计时分开使用。长期高度场误差见 [FemLong](FemLong.zh-CN.md)。

## 大布料在构建拓扑时丢失弯曲约束

官方 gpusimulationcontroller/src/PxgFEMCloth.cpp 的 initialTriangleData 和 M210 vulkan/SurfaceTopology.cpp 的 cook 对无向边两端点排序，较小者为 a、较大者为 b，再用 32 位无符号 a+n×b 降序排列。相邻的同边三角形产生弯曲对。顶点数 n 为 131,072 时 (0,1) 与 (0,32769) 的键都为 131,072。PxSort 可以把另一条边放在同一条边的两个记录之间，后续连续扫描遂将内部边当成边界。

使用 [FemEdges.cpp](FemEdges.cpp) 在同一物理网格上只改变索引编号。主机探针链接已有官方、M210 及集成候选的真实构建对象，无 GPU 上下文。规则网格的欧拉计数给出准确期望值，内部边数等于三倍三角形数减去边界边数后除以二。每个内部边恰好需要一对。两组 131,072 顶点网格均有 260,610 个三角形。

|顶点数与编号|理论对数|官方 CUDA 主机|M210|候选重编单元|集成对象|
|---|---:|---:|---:|---:|---:|
|65,536 置换|194565|194565|194565|194565|194565|
|131,072 常规|390149|390149|390149|390149|390149|
|131,072 置换|390149|324150|324150|390149|390149|

原版和 M210 在置换组各少 65,999 对，退出 1。两种修复构建退出 0。日志分别见 `out/m211/edge-cu3`、`edge-vk2`、`edge-fix1` 及 `out/m215/edge` 的 edges.log 和 exit.txt。仅当原键相等时再比较 b，键和 b 都相等时 a 必然相等，因此同一条边的等价类不再包含其他边。保留不同键原有顺序，特别是 65,536 顶点及以下的所有排序比较。该修复会增加原来被漏掉的计算，属于数据正确性修复。无需依赖设备扩展、波宽、额外缓冲或主机物理回退。

在 x64 MSVC 14.44 PowerShell 环境运行，输出目录必须是新目录。前两条会明确报告失败，分别执行。

```powershell
$p='engine/physx/tests/vulkan/perf'
& "$p/FemEdges.ps1" -Build out/cuda -Output out/verify-edge-cuda -Cuda
& "$p/FemEdges.ps1" -Build out/m210/run/vk -Output out/verify-edge-m210
& "$p/FemEdges.ps1" -Build out/m215/run/vk -Output out/verify-edge-new
```

另用 `FemBench edges 131072 0 3 pgs check` 在含修复的 pcache 候选检查应用路径。见 `out/m212/fix`，第 1 帧含冷建 1670.262 ms，后两帧 4.498 和 3.932 ms，7 次提交，设备和映射内部统计释放归零。仅验证能运行并检查有限性与固定点，约束数依据仍是主机独立检查。

## 负载与性能证据

FemBench 的 cloth 将上边固定，横向初速度激发膜与弯曲。self 使用同一表面中的上下两片，静止间隔 0.5，初始间隔 0.0234375，带相对法向速度。双片需要偶数边长的平方顶点数。solid 每个物体为 729 顶点、3,072 个四面体的剪切立方体，承受重力和静态平面接触，8 次位置求解、1 次速度求解。下表前两行取 `out/m212/geo/result.json` 单轮 diag，预热 3 帧后 10 帧。第三行取 `out/m212/checked/result.json` 验证层运行的 16 帧，不能混入正常计时。单位 ms，内存为内部统计峰值字节，等待和 GPU 耗时重叠。

|PGS 负载|CUDA 帧均|M210 帧均|候选帧均|候选 GPU / 等待|提交每帧|设备 / 映射|
|---|---:|---:|---:|---:|---:|---:|
|自碰 10,000|3.452|2.081|2.075|1.650 / 1.762|2|70943248 / 9434416|
|体积 4 个|3.539|5.519|5.825|4.705 / 5.021|4|11838512 / 9312128|
|布料 100,489 检查|—|—|3.517|2.178 / 2.362|2|99129712 / 54466224|

体积四物体是实际性能风险。SceneVolumes::iterate 按物体重复录制弹性、外部投影与刚体求解，各物体对同一全局迭代有依赖。该测量中设备区间占比约 81%，单独删除 CPU 等待无法消除主要成本。若后续以多角色软体为主，应先按迭代和材料布局标注调用，区分各体分区派发、接触散射和空闲，再考虑对同一迭代中互不依赖的物体批处理。跨物体接触、同一刚体反作用和附件共享质量时必须保留原有阶段顺序。没有将单轮 5.519→5.825 ms 或 2.081→2.075 ms 作为稳定变化。

## 四系统联合压力样本

[MixedBench.cpp](MixedBench.cpp) 同场包含 1,024 个自碰流体粒子、两边固定的 81 顶点 128 面水平布、四顶点软体、动态球及静态地面。首次运行使用 8 帧预热和 40 帧 diag，数据在 `out/m215/mixed`。三端均完成。校验最终状态有限、固定点、粒子数量相位逆质量、粒子最低高度、四面体未反转、刚体位姿与速度。Vulkan 两轮释放统计均归零。单位 ms。

|求解器|实现|平均|P50|P95|P99|GPU / 等待|提交每帧|
|---|---|---:|---:|---:|---:|---:|---:|
|PGS|CUDA|9.815|9.296|12.450|18.715|—|—|
|PGS|M210|42.549|8.114|11.147|1022.598|5.593 / 5.997|7|
|PGS|候选|53.260|8.417|11.414|1196.041|5.374 / 5.754|7|
|TGS|CUDA|13.493|12.661|18.910|26.454|—|—|
|TGS|M210|58.220|10.006|12.682|1438.202|6.416 / 6.884|6|
|TGS|候选|43.406|9.613|12.122|985.311|6.359 / 6.765|6|

两版 Vulkan 均于 PGS 模拟帧 15、23 及 TGS 帧 11、23 出现两个显著长帧，帧号从 0 起。首个模拟帧也分别耗数秒。40 帧的 P99 恰取极值，均值受后到的长帧主导。应核实首次触发的接触、管线创建与调度，不能用 P50 代表全部负载。此单轮与构建时序相关，不能归因为某个优化。候选 PGS 粒子、布料和软体接触统计分别为 259、1365、71，TGS 为 146、1140、62。最终球心高度 PGS 对 CUDA 为 0.46221 和 0.46761，TGS 为 0.44396 和 0.44391，三端的接触数和速度峰值均有差异。这里验证了真实负载和末态基本约束，未做逐帧轨迹一致性验收。

## 对照矩阵与处置

数值列来自 `out/m210/run/fem.tsv`、M210 客户端或 `out/m215/run/vk` 同名日志。M215 首次运行中途因同步修复停止，仅引用已完成的单项结果。表中“超”指原客户端的比较门限。混合工况的统计无法分解为每个内部函数的独占耗时。未测到独立耗时的路径保留功能证据和静态风险。

|官方责任|Vulkan 主要位置|已核对的证据|瓶颈判断与处置|
|---|---|---|---|
|PxgFEMCloth、PxgFEMClothCore 静止构形、膜、壳和阻尼|SurfaceTopology、SurfacePlan、SurfaceMembrane、SurfaceShell、SurfaceDamping|上表布料与索引回归|烹制、着色、分区和顶点转发有冷启动成本。不可改变八分区的传播顺序。已修索引冲突，材料未变时继续复用解算计划。|
|femClothClothMidPhase、FEMClothConstraintPrep 自碰及布料间碰撞|SurfaceSelf、SurfaceContact、SurfaceIncidence|M210 grid 0/229376 超，layers 48/1581056 超，自碰 1 万见上表|二叉树逐层 refit，候选顶点面、边边分池，求解按顶点归并。大树查询和高价顶点链长不均。粗暴移除逐层屏障会破坏父子依赖，不改。|
|布料对刚体、凸包、网格、高度场、SDF、运动学和过滤|SurfacePins、SurfaceTerrain、SurfaceSdf、SurfaceDynamic、SurfaceCore|M210 floor 全过，hullnet 284、heightnet 66607、maskheightnet 276134、fieldnet 809 超|投影包围盒覆盖的格数与裁剪开销不均。保留冻结顶点、带符号高度与元素过滤修正，历史证据见 [SurfaceTerrainTiming](../SurfaceTerrainTiming.zh-CN.md)。|
|PxgSoftBodyCore、softBodyGM 体积、五/六四面体单元、应力、运动学|VolumePlan、VolumeElastic、VolumeVoxel、VolumeMotion、VolumeStress、SceneVolumes|四个密实体积的设备耗时见上，StressRegression 与 VolumeActorRegression 覆盖其他布局|分区读写与 Jacobi 汇总有序。软体独立物体批处理为后续主要方向，应力仅启用时求值，保留奇异材料语义。|
|软体对地形、刚体、SDF，自身及体积间接触|VolumeTree、VolumeSelf、VolumePairs、VolumeRigid、VolumeTerrain、VolumeSolve、VolumeScatter|M210 mesh 1226、field 2951、sdfpair 20596 超。4 种 field 长程见独立报告|高度场每批 64 候选计算排名，活跃行争用同一顶点 CAS。历史重排使其他模式变差，维持已有次序。|
|附件、连杆、过滤重绑与跨场景迁移|VolumeAnchors、VolumeTetPairs、SurfaceLinks、SurfaceVolumeLinks、VolumeFilter|M210 tetpair 642/589824 超，批量附件控制 18760 项无超。M215 两类 link_multi_hit 共 23040 项逐位同|共享刚体快照、锚点反馈、端点重绑均影响依赖。保留端点失效检查，不能跨重绑复用资源。|
|软体与布料、动态球及双向反馈|SceneSurfaces、SceneVolumes、SurfaceVolumeFind、SurfaceVolumeSolve|M215 surface_volume_dynamic 21120 项逐位同，fem_coupled_flags 2270/31392 超|按体积与配对生成描述符，点映射有几何语义差异。保留真实世界点，见 [MixedFEM](../MixedFEM.zh-CN.md)。|
|PBD 与 FEM、关节反馈|SurfaceParticles、VolumeParticles、VolumePoint、ParticleDensity|M215 surface_particle_link 11056/44800、volume_particle_link 8233/33280 超|SurfaceParticles 每次准备重打包 16 B/面，VolumePoint 重写索引、摩擦和映射。缓存须跟踪网格、摩擦、场景基址及有效期，尚无独立传输收益证据。|
|回调、触发器、休眠、回滚和资源|SceneDynamics::notifyPostSolve、SceneSurfaces::complete、SceneVolumes::run|M215 每求解器回调 224 B 逐位同，trigger 8928、pair_flags 20160、filter_updates 4928 无超，filter_callback 406 超|所有参与者校验结束才发布，溢出时保留旧状态。布料体积共用一次可选回调提交，不可提前返回借用的资源。|
|变形蒙皮、法线、渲染消费|DeformableSkinning、PxVulkanDevice、PxVulkanDeformableSurface/Volume|M210 1047 法线和 131338 嵌入顶点，峰 9.54e−7|以设备范围直接消费，按步长检查别名。异队列使用信号量和必要的所有权转移，外部设备与 owner 须覆盖所有引用。|

## 同步与跨厂复核

* ParticleDensity::iterate 维持各阶段间设备写到着色器读写的依赖。ParticleSolve 的首个待更新行标记只占用临时校正向量的第四分量，第二阶段只写前三个分量，最终提交清零第四分量。未修改纯流体前缀的力值仍参与有限性验证。ParticleNeighborhoodQuery 按 z、y、x 排序，每次跳转均严格增加目标键，达到上界时先退出，未增加波宽约束。
* Context::init 对外部设备检查版本、队列族和声明的已启用能力，成功后才持有 owner。不能从物理设备支持推断应用在逻辑设备实际开启功能。QueueGuard 仅负责同一队列提交的外部同步。HOST_CACHED 偏好仍要求 HOST_VISIBLE 与 HOST_COHERENT，不能替代 GPU 到主机的内存依赖。
* 在 M210 与 b276cb8 审阅时，SceneSurfaces 的 PGS 预测将控制字复制到 report 后直接 finish、check，SceneVolumes 的 readPrediction 也有主机映射读取。按 [Khronos 同步规范](https://docs.vulkan.org/spec/latest/chapters/synchronization.html#synchronization-fences)，仅等待围栏不足以保证设备写入对主机可见。f129cc7 已在 ComputePass::finish 中建立 ALL_COMMANDS/MEMORY_WRITE 到 HOST/HOST_READ 的内存依赖，随后等待围栏。该修正不替代外部异步队列同步，也不缩短既有等待。
