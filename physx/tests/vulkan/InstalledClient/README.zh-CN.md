# PhysX 5.9.1 Vulkan 开发快照

本包供 Windows x64 开发验证。源码位于工作区 engine 的 vulkan 分支，具体版本见 manifest.json。使用 MSVC 14.44、Release、动态 CRT，无 CUDA 构建。设备端需要可用的 Vulkan 驱动。后端未完成生产验收，目前在 NVIDIA GeForce RTX 3070 Laptop GPU 测试。

## 外部工程

安装 Vulkan SDK 后，在 MSVC x64 开发环境进入解压目录。使用 PowerShell 运行

```powershell
cmake -S example -B build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$PWD"
cmake --build build
$env:Path = "$PWD\bin;$env:Path"
& .\build\ParticleClient.exe
& .\build\DeformableClient.exe
```

### 共享渲染设备

原有 `PxCreateVulkanContext`、`PxVulkanContextDesc`、`PxVulkanDevice` 和 `PxSubmitVulkan` 仍可用。新接口在 `PxVulkanDevice.h`。示例 `RendererDevice.h` 从 SDK 上下文借用实例，在同一物理设备上由应用创建另一台逻辑设备，未启用任何可选特性。实际渲染器可直接传入已有实例和设备。

1. 用 `PxVulkanExternalDeviceDesc` 提供匹配的实例、物理设备、逻辑设备、队列族、该族内非保护的计算队列及所有者。填入应用的 API 版本和实际启用的核心特性位。设备创建参数无法通过物理设备支持列表反推。调用方需保证所有句柄有效且相互匹配。
2. 调用 `PxCreateVulkanContextFromDevice`。成功后每个上下文持有一份所有者引用。最后一个上下文引用释放时归还，SDK 不销毁外部设备或实例。所有者和 PhysX Foundation 的寿命需覆盖其全部引用。示例将所有者限定在同步完成的作用域内，异步引擎应使用真正的引用计数所有权。
3. 用同一上下文创建场景、系统和缓冲区。可以在应用命令中直接访问粒子视图，也可以向 Direct GPU 接口提供同一设备的存储缓冲区。为同一队列的全部主机访问共用一把锁。渲染器可调用 `PxSubmitVulkan`，也可按所有者协议自行加锁提交。禁止持锁进入 PhysX。SDK 等待 GPU 时不会占用队列锁。
4. 队列锁只序列化主机访问。应用仍要记录内存屏障，跨队列用信号量，跨族的独占资源还需成对转移所有权。应用提交退休前保留相关对象及上下文。现有 Direct GPU 读写接口的二值信号量约定不变。只有 `PxGetVulkanDeviceCapabilities` 返回的 `enabledFeatures` 含 `eSYNCHRONIZATION_2` 时才可用 `PxSubmitVulkan2`，否则返回 `VK_ERROR_FEATURE_NOT_PRESENT`。

运行 `ParticleClient.exe --benchmark` 可测量自管与借用设备的 1,024 粒子 TGS 稠密流体场景。预热 32 帧，统计后续 128 帧从 simulate 到 fetchResultsParticleSystem 返回的墙钟时间，仅在末帧计时结束后读回校验。完整数值回归应另行运行。

### 可变形体

`DeformableClient` 使用公开接口烘焙网格、创建独立的表面和体积形状、替换和读取材料，并验证两个 GPU 场景中的材料生命周期。`VolumeActorRegression.h` 演示了用 `PxCreateVulkanDeformableVolume` 创建可变形体、挂接碰撞及仿真网格、查询 `VkDescriptorBufferInfo` 和选择性读写四个数组。设备工作完成后才能分离网格。示例通过 `PxCreateVulkanScene` 创建 GPU 场景，调用 `addActor`，以空 CUDA 管理器调用原扩展的 `allocateAndInitializeHostMirror`，变换并更新质量后用默认流 `copyToDevice`。执行八帧 `simulate` 和 `fetchResults`，中途更换材料并单独上传速度。镜像由 `PxFreeVulkanVolumeHostMirror` 释放。示例使用默认自碰撞并在运行中关闭和重新开启。用 `createDeformableElementFilter` 创建同一体积的过滤器，测试带步幅的输入、通配组、模拟间编辑和先释放体积。多体及其他接触、塑性仍受限。

`SurfaceActorRegression.h` 演示 `PxCreateVulkanDeformableSurface`、独占三角网格形状、三种设备缓冲区和按掩码传输。烘焙时启用顶点映射。调用 `PxUploadVulkanSurfaceData` 会自动标记改动，外部设备写入后需要调用 `markDirty`。所有外部工作完成后才能分离或释放形状。示例还运行八次 TGS 模拟，在场景中替换材料并单独上传速度。当前仅支持关闭自碰撞的单个独立表面，模拟前需初始化三个数组。多表面和混合对象接触、附件与耦合仍待接入。

项目通过导入目标获取编译宏。使用默认错误回调需要链接 PhysXExtensions。四个运行时 DLL 在 bin 下，应用可以将它们放在可执行文件旁。

## 接入范围

- 可用原有 PxPhysics 接口创建和更新 PBD 材料。示例用 PxCreateVulkanContext 创建共享上下文，以 PxCreateVulkanScene、PxCreateVulkanPBDParticleSystem 和 PxCreateVulkanParticleBuffer 创建场景、系统和缓冲区。弥散缓冲区工厂为 PxCreateVulkanParticleAndDiffuseBuffer。
- 设备数据使用 getVulkanViews() 借用 VkBuffer。使用同一上下文和 PxSubmitVulkan，录制访问屏障，在对象或 SDK 释放前完成应用提交。CUDA 设备指针访问器会显式报错。
- 示例直接使用 PxPBDParticleSystem 和 PxScene 接口，验证 PGS 和 TGS 下的自由运动、成对自碰撞和两种密度的流体。每场 1,024 个粒子，固体运行 8 帧，流体运行 32 帧。测试为逐帧核对结果执行读回，应用可将粒子保留在设备上。
- 用 `PxSetVulkanParticleSystemCallback` 注册回调，传空指针注销。可将多个回调按顺序加入 `PxVulkanMultiCallback`，各子回调间由 SDK 同步。计算期间保持列表和成员有效且不变。`ParticleCallbacks.h` 示例在三个阶段向同一条命令缓冲区录制拷贝。首次 onBegin 只有输入元数据。以后可看到上一帧的结果。onAdvance 只对有活动粒子的系统调用，可修改排序后的位置和速度。onPostSolve 可以读取回写后的结果。邻域按 `i + k * neighborStride` 访问，只能读取有效项。命令缓冲区和数据均为借用，描述符内容及应用资源要保持到 fetchResults 完成。回调内禁止提交或重入场景。CUDA 的 CUstream 回调需要显式迁移。
- 在系统加入 Vulkan 场景后，调用 `PxGetVulkanParticleSystemIndex(system)` 获取场景内的编号，回调直接读取 `views.gpuIndex`。启用 `eENABLE_DIRECT_GPU_API` 时，`system.getGpuParticleSystemIndex()` 返回相同编号。未启用该标志或系统不属于任何场景时，标准接口返回 `PX_MAX_U32`。重新插入或迁移系统后要重新获取编号。
- `ParticleDiffuse.h` 演示用 `setDiffuseParticleParams` 和 `setMaxActiveDiffuseParticles` 配置喷雾、泡沫和气泡。位置和寿命位于 `diffusePositionLife`，速度位于 `diffuseVelocity`。在 `fetchResults` 与 `fetchResultsParticleSystem` 后调用 `getNbActiveDiffuseParticles()`，只读有效项。测试程序为核对 CUDA 结果在读回后排序，模拟在 GPU 上执行。达到上限时保留存活项优先的稳定前缀，CUDA 原子追加选择的子集可能不同。
- 系统先加入场景再绑定缓冲区。必须在场景空闲时修改或释放缓冲区。粒子系统可与刚体的盒、球、胶囊、平面、六类 `PxConvexCoreGeometry`、`isGpuCompatible()` 的凸包、普通三角网格及高度场配对。粒子与凸核接触沿用 CUDA 5.9.1 的核心距离定义，外扩半径参与粗筛，不从最终核心距离中扣除。烘焙凸包或三角网格时启用 `PxCookingParams::buildGPUData`。可用 `PxParticleFlag::eDISABLE_RIGID_COLLISION` 禁用。已用公开接口对照静态、动态和运动学盒体、静态和动态球、胶囊、凸核与凸包，静态平面，以及静态和运动学三角网格与高度场。带 SDF 的网格、连杆与粒子的碰撞和刚柔体耦合尚未接通。
- 其他已知差距及复现命令见对应提交的 physx/VULKAN.zh-CN.md。包含弥散势散度索引修正、SDF 零法线和部分 TGS 与多关节体对照差异。跨厂商结果待验证。

需要运动学目标时，在同一设备上创建支持传输源的缓冲区，为每个仿真顶点提供一个 `PxVec4`，使用 16 字节对齐偏移和精确字节数构造 `VkDescriptorBufferInfo`。调用 `PxSetVulkanVolumeKinematicTargets(volume, context, &range)` 并设置原版运动学标志。每次 `simulate` 前完成目标写入，等待 `fetchResults` 结束再修改。缓冲区归应用所有，释放前用 `nullptr` 解绑。

开启 `eCOMPUTE_STRESS_TENSOR` 后，在 `fetchResults` 成功后调用 `PxGetVulkanVolumeStressBuffer(volume, view, singular)`。按碰撞网格 GPU 顺序读取紧密排列的列主序 `PxMat33`，完成读取后再模拟、移除或释放。泊松比为 0.5 时 `singular` 为真，张量中含 NaN 或无穷，不能按有限值消费。

## 将 CUDA 工具迁移到 Vulkan

下列工厂使用 PxVulkanContext。应用在同一逻辑设备上分配缓冲区。命令录制类工具都需要在渲染通道外录制。应用负责外部生产者和消费者之间的同步、队列提交及跨队列所有权转移，直到 GPU 完成才能改写绑定、重用或销毁资源。绑定计算管线和描述符集后，应用应重新绑定渲染器自己的计算状态。

| 原功能 | Vulkan 入口和用法 | 可编译的迁移示例 |
|---|---|---|
| 数组交错 | 在 PxVulkanArrayConverter.h 调用 PxCreateVulkanArrayConverter。输入为两组 PxVec4，输出为逐顶点紧密排列的位置和法线 PxVec3。VkDescriptorBufferInfo 指定实际范围，偏移按 4 字节对齐，输出不得和输入重叠。调用 interleaveGpuBuffers 录制命令。 | [ArrayConverterClient](../ArrayConverterClient.cpp) |
| 邻域和平滑 | PxVulkanSmoothing.h 的 PxCreateVulkanParticleNeighborhoodProvider 先录制 buildNeighborhood。PxCreateVulkanSmoothedPositionGenerator 可直接消费点云邻域或注册到粒子系统回调。 | [SmoothingClient](../SmoothingClient.cpp) |
| 各向异性 | 在 PxVulkanAnisotropy.h 调用 PxCreateVulkanAnisotropyGenerator，指定三个结果数组。和平滑一样可选 setResultBufferHost 或 setResultBufferDevice。场景回调读回需等 fetchResults，独立录制需等命令完成。 | [AnisotropyClient](../AnisotropyClient.cpp) |
| 表面及体积蒙皮 | PxVulkanDeformableSkinning.h 提供 PxCreateVulkanDeformableSkinning。网格和嵌入缓冲区按描述设置，可在同一命令缓冲中先算引导法线再求表面嵌入。GPU 完成后用 getStatus 逐操作检查，无效的索引或非有限值将使结果不可用。 | [DeformableSkinningClient](../DeformableSkinningClient.cpp) |
| 构建距离场 | PxVulkanSDFBuilder.h 提供 PxCreateVulkanSDFBuilder。可直接构建或填入 PxSDFDesc 的 sdfBuilder。输入输出均为主机数组，调用同步完成，CUDA 流参数必须为空。 | [SDFBuilderRegression](../SDFBuilderRegression.cpp) |

这些工具的原版测试和 Vulkan 测试共用各自的场景源码。使用 Run-Windows.ps1 编译两套程序，离线机器可指定 -OfflineReference。原始设备地址、CUDA 流或其他设备的句柄不能直接传入这些 Vulkan 接口。

等值面使用 PxVulkanIsosurface.h 中的 PxCreateVulkanDenseGridIsosurfaceExtractor 或 PxCreateVulkanSparseGridIsosurfaceExtractor。可直接在粒子系统注册，或把平滑和各向异性输出填入 PxVulkanIsosurfaceInput。显式传活动索引时，每个被索引的数组均按最大粒子数分配。每个对象同时只录制一次未完成的抽取。等待完成并确认 getStatus 为零后再读取顶点、法线、索引和计数。容量错误的输出不可用。见 [稠密及稀疏示例](../IsosurfaceClient.cpp)。稀疏原版在活动索引与稠密路径之间存在拓扑差异，法线平滑在两条路径都有误差。
