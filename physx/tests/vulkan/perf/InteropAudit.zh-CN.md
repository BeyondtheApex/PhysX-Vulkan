# Vulkan 设备、提交与渲染互操作审计

源码路径相对 `physx`。对照版本为 CUDA 4f5f477 和 Vulkan f776ebe，M213 记录是阶段中的候选测量。本文不把未执行的跨队列渲染或非 NVIDIA 实机测试计为通过。

## 实测和可重复核对的事实

|来源|观察|边界|
|---|---|---|
|`out/m211/vulkaninfo.txt`、M210 `resources.log`|RTX 3070 Laptop 的物理 API 1.4.351。上下文生效版本 1.4.0，能力掩码支持 0xf，启用 0x3。时间戳 64 位，每格 1 ns。工作组至多 1024 次调用，共享内存 49152 B，push constant 256 B，单 storage buffer 范围 4294967295 B。subgroup 的最小、默认、最大值均为 32|仅该设备。该驱动同时报告图形计算组合、独立计算、专用传输队列族，默认选择第一个支持计算的队列族|
|`tests/vulkan/SharedDeviceRegression.h` 与 M210 `resources.log`|7 个无效借用请求被拒。两个上下文在同一外部队列上交叉提交 64+64 次，再加收尾围栏共 129 次。受限上下文未开启 Sync2 时 Submit2 返回缺少能力。支持的上下文用时间线信号并等待、读回 0x10001|并发用例是空提交，能检验互斥、能力拒绝和完成语义。未据此推断多引擎并行效率。受限上下文是通过版本声明模拟，未换成真正 1.2 驱动|
|M210 `resources.log`、`scene_lifecycle.log`、`sdk.log`|管线并发发布和 5 个派发，34 次故障注入、31 次 GPU 派发、6 次体积往返，生命周期 2720 分量逐位一致，外部 FEM 客户端含 257 个体积、257 个表面和两个 GPU 场景|只覆盖注入点和实测回收路径。驱动重置、设备热拔插及进程级显存压力需另测|
|M210 `bp.log`、`articulation_submit.log`、`articulation_events.log`|刚体读取 11 批，覆盖休眠、编辑、删除、整批拒绝和恢复。D6 读取覆盖重绑及 ID 复用。延迟生产者释放前异步提交均能返回。关节事件 9216 分量，峰 2.98e−8|非所有 CUDA 行为都一致。原版动作和形状编辑、运动学目标与肌腱数组等差异见 M210 `failures.tsv`。例如 `direct_shape_queued.log` 仍有 88/448 超差，预加载控制单列|
|M210 及 M215b `run/vk/fem_post_solve.log`、`articulation_submit.log`|PGS、TGS 各两次表面、两次体积通知，224 B 一致。异步提交在放行生产者前返回|原 `out/m215/interrupted.txt` 记录首次运行因主机可见性审查而中止，保留局部日志和 VALIDATION-SETTINGS 配置警告。这里采用修改后的 M215b 两个用例结果，完整回归另计|

### 栈场景时间线

`out/m211/trace.ps1` 用 Nsight Systems 2026.1.1 追踪 1000 个堆叠刚体，PGS，预热 8 帧、测 48 帧。用 [Trace.py](Trace.py) 核对 `out/m213/{m210,candidate}-stack-summary.json`。数据包含首次创建、预热和释放。以下累计时间单位是毫秒，间隔单位是微秒。只作为带跟踪开销的诊断。此处候选和 API Dump 均早于 f129cc7，屏障总数不能代表改动后的版本。

|指标|M210|候选|
|---|---:|---:|
|vkCreateDevice 1 次|38.13|32.81|
|分配 / 释放次数|28 / 28|28 / 28|
|vkCreateComputePipelines 20 次|55.44|62.70|
|vkUpdateDescriptorSets 839 次|0.281|0.162|
|vkQueueSubmit 169 次|4.25|3.31|
|vkWaitForFences 169 次|61.43|65.47|
|等待返回至下一次提交的中位间隔，168 对|1645.31|271.19|
|可观测相邻队列记录的中位间隔，31 对|1743.22|423.52|

两次跟踪均只有 34 条 workload 记录，覆盖率约 20.1%。只统计可配对的记录，不能反推整帧 GPU 空闲率，也不能用两个等待累计值判断吞吐改善。候选提交次数未变，等待返回至下次提交的间隔缩短，和 CPU 端映射内存访问改善方向一致。单份跟踪无法拆出每项改动的贡献。

另开 API Dump 对候选预热 2 帧、测 2 帧。按 `out/m213/dump-summary.json` 完整进程 13 次提交、13 次等待、395 次派发，其中 68 次只派一个工作组，453 次屏障、59 次更新描述符。显式 copy 中映射到非映射 144128 B，反向 560016 B，非映射之间 493440 B。分类依据是 vkMapMemory 存活状态，未包含 vkCmdUpdateBuffer、直接映射访问、shader 访问和驱动隐式流量。分配高水位 10628144 B，释放后余额 0。Nsight 的 API 事件数不能替代此完整命令计数。

## 所有权及 CUDA 迁移

- `include/cudamanager/PxCudaContextManager.h`、`PxScopedCudaLock` 管理 CUDA 上下文。对应的 `include/PxVulkanContext.h`、`include/PxVulkanDevice.h` 和 `source/vulkan/Context.cpp` 让场景显式持有上下文。SDK 自建设备时选择支持 Vulkan 1.2 的非 CPU 计算设备，默认优先独显。显式序号失效时报错。实际设备以进程报告的 vendor、device、driver、UUID 为准。不要将序号或设备名当作永久身份。
- `PxCreateVulkanContextFromDevice` 借用 Instance、PhysicalDevice、Device 和同族计算队列。检查非空句柄、版本、队列族和声明特性，全部通过后才增加 owner 引用。后续管线缓存创建失败仍释放 owner。它无法从原始句柄证明队列归属、保护模式或逻辑设备创建时真正启用的位，调用方必须提供配套句柄和启用清单。Foundation 最后释放。派发对象、粒子和 FEM 缓冲区销毁前先完成相关提交。
- `Context.h::QueueGuard` 在自有队列上使用上下文互斥，在借用队列上调用 owner 的 lockQueue/unlockQueue。锁覆盖 vkQueueSubmit 或 vkQueueSubmit2，随后立即释放。渲染器和所有借用该队列的上下文必须共用同一把锁。持锁时不调用 PhysX，不等待其他线程提交。此锁只保证主机访问互斥，数据依赖另由屏障和信号量建立。
- `PxDirectGPUAPI.h` 和 `NpDirectGPUAPI.cpp` 的 CUDA 指针及 CUevent 在 Vulkan 上不可直接使用。改用 `PxVulkanDirectGPUAPI.h` 的 VkBuffer、真实字节范围、状态偏移及二进制信号量。先成功模拟一次再提交驻留写。读写之间保证场景独占访问，重插后重新取索引。不能假定异步返回 true 即设备数据有效，等待信号后检查状态字，失败保留原结果。Direct 的 wait/signal 字段不接受时间线值。
- 刚体对应 SceneRead、SceneWrite。姿态写入还要校验形状和包围盒，速度写入也需检查目标唯一性和有效性。关节树对应 SceneArticulationRead、Write、Update。需要连续修改和计算时，`PxSubmitVulkanArticulationUpdateAndCompute` 在同一事务中传播和计算，失败保留待处理编辑。D6、接触及 SDF 查询分别由 SceneD6Read、SceneContactRead、SceneSDF 维护读队列。接触头携带字节需求、状态和计数，不能把偏移当作 CUDA 指针。旧图集与上传源由最后一位使用者保留至完成。
- `PxVulkanParticleBuffer.h` 中 onBegin 读取上次成功布局并可修改未排序位置和速度，脏上传优先。onAdvance 可调整已排序运动数据，onPostSolve 在写回后读取。`SceneParticles::publishLinks` 在含 FEM 的帧延迟发布，防止同帧重复回调。先完成 fetchResults 和 fetchResultsParticleSystem 再由主机消费。回调不能重入场景、提交、结束命令或保存借用视图。
- `PxVulkanDeformableSurface.h`、`PxVulkanDeformableVolume.h` 提供借用的字段范围和体积应力范围。外部读取在下次模拟或移除前完成，分离后重新查询。外部修改按各接口要求标脏。运动学目标缓冲由调用者持有。FEM 的 `PxVulkanPostSolveCallback` 只在成功发布后录制只读计算或传输，回调之间由 SDK 排序，回调内部的命令依赖由调用者负责。

## 等待点逐组复核

**主机可见性。** f129cc7 在 ComputePass::finish 结束录制前为全部命令的内存写入补上到 HOST 的 HOST_READ 屏障，覆盖计算和传输结果。等待围栏保证完成时间，映射的 HOST_COHERENT 属性免除显式失效操作。把设备写入发布到主机域仍需要内存依赖。该变更以同步安全为目的。未观察到可以归因于旧路径的 NVIDIA 错读。

**独立提交路径。** SceneReadPass::submitRead 单独结束命令缓冲。刚体、关节和接触读写的末条屏障包括 HOST 阶段和 MEMORY_READ，SceneSDF 的状态复制也有从传输到主机的依赖。特别核对 SceneD6Read.cpp 的成功请求。packet[0] 可能只由 vkCmdFillBuffer 清零，后续计算读取时不重写。此时 transfer → compute 和 compute → 包含 HOST 的 all 通过中间派发组成依赖链，首条的 MEMORY_WRITE 和末条的通用读访问覆盖状态字的写入和主机读取。失败时原子写入从计算阶段直接发布。按 [Khronos 同步规范](https://docs.vulkan.org/spec/latest/chapters/synchronization.html) 的依赖链、通用读写掩码和内存域规则，无需为此再重复添加同类屏障。此处为静态判断，修改这些屏障时须同时复核同步请求和延迟消费者。

在 `source/vulkan` 中搜索 vkWaitForFences，实际等待集中于 ComputePass::finish 和 SceneReadPass::wait。前者每次等待完成再允许重置命令池、更新描述符或读取映射数据。后者只在 pending 时等待，允许多个异步请求同时排队。下表按调用点拆解，合并建议均为待验证设计。

|调用点|等待后立即依赖|决策|
|---|---|---|
|BroadPhase::grow、execute、fetchBroadPhaseResults|扩容复制完成后才能释放旧表，增量配对需读取计数、检查容量、对接 SDK 成对事件|扩容可考虑延迟回收，常规更新保留 CPU 消费点。已有 recordShapes 和 commitShapes 可在上层缓冲内记录|
|SceneShapes::refresh、contactDistances|读取更新状态、发布包围盒或投机 CCD 接触距离，标记变动的 AABB|保留。若将来改成设备端距离表，仍需兼容 SDK 宽相和查询可见性|
|SceneDynamics.cpp 的 mesh.finish、np.finish|按实际网格遍历需求扩容重试，检查窄相状态、绑定旧缓存和报告、构造接触事件|保留。若把网格与普通窄相合并，必须先消除主机端的大小和报告偏移决策，不能推迟溢出检查|
|SceneSDFPairs::run、SDFBuilder.cpp|读取根队列、遍历和接触容量，选择重试范围或只重新输出。构建时检查非有限距离，读取活跃块计数与范围后分配图集|已有分阶段重试和上次帧容量提示。保留精确分配与错误处理，构建成本与运行帧分开|
|ContactModify::dispatch 两次|第一次后应用访问可编辑接触，第二次后读取修改结果、补丁和状态|用户可同步改动接触，不能跨越回调合并|
|SceneParticles::predict、run、complete|检查状态、记录历史、读取每系统叶节点和公开包围盒。独立求解或混合发布后才轮换工作缓冲区并更新脏标志|预测与宽相之间有真实 CPU 消费。保留回调边界、失败回滚和混合场景单次发布|
|SceneDynamics 的 solver.finish|空刚体池也可能需要上传新驻留刚体。刚体、树、粒子、布料、体积共享求解后读取状态、路由、关节和形状报告|已共享的大命令缓冲继续使用。移除等待会过早发布失败帧，或使重试读到已覆盖的数据|
|SceneSurfaces.cpp 的材料更新、模型重建、分组碰撞构建、预测|替换缓存前确认材料与拓扑可用，读取状态和边界后才能收集碰撞|模型重建属于低频路径。可研究把多个独立表面构建批量录制，需共同延迟旧资源释放|
|SceneSurfaces::run、SceneVolumes::run 及各自的 complete 或 commit|独立求解后检查总接触和每对象状态，耦合时共用刚体围栏。通过检查后再提交可见位置、速度和粒子结果|保留验证与发布两阶段。设备端条件发布需要为每个输出证明失败时无副作用|
|SceneVolumes 的预测、SurfaceActor.cpp 和 VolumeActor.cpp 的主机传输|预测期读取容量和包围盒。同步上传返回后释放 staging，下载返回前完成主机复制|常态渲染优先使用设备缓冲区。同步主机函数必须保留原有完成语义|
|SceneDynamics::notifyPostSolve|仅成功、活跃且已注册时触发，表面和体积共享一次额外提交，fetchResults 返回前保证完成|保留可选单次提交。不能在未知求解是否成功之前提前调用用户代码|
|SceneReadQueue::acquire/wait，SceneDynamics::write/updateTrees 和销毁|按队头查询围栏，未完成则另分配私有槽。阻塞写、开始下一步和销毁前排空冲突访问及待发布形状|绝不能等待尚需当前线程继续提交的异步生产者。突发请求后回收多余槽。需限制应用在途数量并记录峰值|
|SceneArticulations、SceneArticulationUpdate、SceneArticulationWrite、SceneD6Read、SceneContactRead、SceneSDF|重置关节表或报告代次、复用本地状态和矩阵、处理延迟姿态发布、复用图集时等待旧引用|保留逐请求完成和代次隔离。脏运动依赖可用组合提交处理。不要让一个全局设备等待阻塞其他场景|

## 能力选择与扩展建议

**保留 Vulkan 1.2 计算路径。** `source/vulkan/Vulkan.cmake` 使用 spirv_1_5 配置、精确浮点模式和 spirv-val --target-env vulkan1.2。只读解析 `out/m210/run/vk/vulkan` 与 `out/m214/vk/vulkan` 各 148 个 SPIR-V 模块的 OpCapability、OpMemoryModel 与 LocalSize。两批均只声明 Shader，内存模型为 Logical GLSL450。实际文件头为 SPIR-V 1.0 一份、1.3 一百二十七份、1.5 二十份。工作组 X 维为 128、64、32、6 的分别有 106、32、9、1 份，Y 和 Z 均为 1。工作组长度不限定硬件 subgroup。此检查不能单独证明内存竞争安全。

|能力|运行时事实及建议|
|---|---|
|Timeline semaphore、Synchronization2、vkQueueSubmit2|Context 取应用与物理设备版本较小者，版本和头文件允许时查询特性，区分 supportedFeatures 与 enabledFeatures。自建设备按支持情况启用时间线和 Sync2，动态加载 vkQueueSubmit2。外部设备按实际启用声明取交集，声明不受支持的位直接拒绝。继续允许 1.2 的 VkSubmitInfo 配时间线信息，1.3 以上启用 Sync2 时可用 PxSubmitVulkan2。单独替换提交函数不会取消读取结果的等待|
|Maintenance、Push Descriptor|运行时仅在核心 1.4 下探测 maintenance5 和 pushDescriptor。自建逻辑设备未自动启用两者。现有每个 ComputePass 至多 4 个 storage buffer，描述符更新在上述追踪中占时低。没有证据支持强制 1.4 或为此增加新路径|
|Buffer Device Address、Descriptor Indexing|本机支持但当前未启用。设备地址需要同步管理可寻址分配、地址更新、越界与资源失效，索引化还需逐项验证非一致索引、数组长度、更新时机和设备限制。现有 ABI 以显式范围检查和 4 个绑定为基础，建议保留|
|Subgroup、Size Control|不依赖固定 32 宽。32 位字掩码或 CUDA 的归约树分组属于数据布局。建议先在 RX 9070 XT 核验支持阶段、操作、最小最大宽度、共享内存及组资源，再决定是否添加标准变体。不同执行宽度不得改变外部顺序或依赖隐式锁步|
|Pipeline cache、Timestamp、Pipeline Statistics|缓存按上下文管理，程序按字节内容、常量布局和绑定数量共享，命令池、描述符和计时池归各使用者。并发未命中时允许重复构建，再在发布处去重。每个同步命令缓冲可选首尾时间戳，按有效位掩码和周期换算。物理设备支持 pipelineStatisticsQuery，当前自建设备未启用，不能报告调用数查询结果。若持续有冷启动问题，先测同一上下文预创建，跨进程缓存需验证设备与缓存 UUID 和驱动兼容性|

**面向渲染器的建议，尚未实测。** 每帧在独立应用缓冲区保留一份绘制所需字段，借由已成功完成的 FEM 回调、粒子 post 阶段或 Direct 的设备输出写入。Direct 读队列先消费二进制完成信号及状态，必要时用一次应用提交桥接到时间线。不同队列族按资源共享方式配对释放和获取，使用真实消费阶段及访问掩码，不能只靠队列互斥。等待绘制完成后才复用该帧槽。SDK 私有状态继续按原协议在下一步更新。时间轴跳转时重新确认对象和字段的有效代次，物理缓存以成功发布的帧和实际设备、驱动、输入配置为索引，回滚帧不得落盘为成功状态。测量渲染与物理同时运行的队列间隙之后再决定是否引入多队列调度。
