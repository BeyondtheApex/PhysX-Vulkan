# Vulkan 后端开发记录

目标基线为 PhysX SDK 5.9.1 的 `4f5f47733d72bc0966af6b1e469eb76acbae7d69`。上游参考副本位于 `D:\physx\upstream\PhysX`，改动在 `D:\physx\engine` 的 `vulkan` 分支。范围覆盖原 CUDA 功能和既有接入语义。下面的验证记录只代表对应代码路径。

## 复现

在工作区根目录使用 PowerShell 7。默认使用 VS 中的 v143 14.44、Ninja、CMake、CUDA 12.8、Vulkan SDK 1.4.341.1 和 Python。`out/cuda` 与 `out/vk` 为两个独立 Release 构建目录。测试在独立进程加载各自的 DLL。

```powershell
& ./engine/physx/tests/vulkan/Run-Windows.ps1
```

仅测试 Vulkan 粗筛时可加 `-VulkanOnly`。重放 TGS 需要同时加 `-TgsReference D:\path\tgs.ref`，参考文件来自相同源码和测试版本的 `out/cuda/tgs.ref`。格式标记为 `PhysX-4f5f4773/TGS/2`，旧文件需重新生成。`-SkipBuild` 仅在已确认库是最新构建时使用。CUDA 参考机的目标架构可通过 `-CudaArch` 指定，本机为 86。脚本要求验证层，启用同步校验。验证层报错、任何 Vulkan 重复对、逐帧集合不同、TGS 数值检查不通过或构建丢失着色器依赖均应导致失败。

SDK 自身从 `engine/physx` 顶层 CMake 开启 `PX_GENERATE_VULKAN_PROJECTS=ON` 并关闭 `PX_GENERATE_GPU_PROJECTS` 即可选择 Vulkan。构建时将 SPIR-V 嵌入库，运行时使用 Vulkan 加载器。当前 Vulkan 构建仍保留上游的 `DISABLE_CUDA_PHYSX`，许多 CUDA 专有场景接口仍待改造。原 CUDA 配置保留，尚未验证两种后端同库共存。测试脚本的双构建方式是当前验证基准。

## 已接入和已验证的部分

- [公开上下文](include/PxVulkanContext.h)支持设备序号、硬件选择、验证层和引用计数。调用方先创建 Foundation，再创建上下文。静态描述符布局保持原样。独立粗筛调用 `PxCreateBroadPhase(desc, *context)`，指定 `eGPU` 并留空 CUDA 管理器。旧签名的 `desc.isValid()` 仍沿用上游 CUDA 校验，重载有自己的入口校验。
- 对只开启 GPU 粗筛的场景，既可调用 `PxCreateVulkanScene(physics, desc, *context)`，也可用原来的 `physics.createScene(desc)` 和默认 GPU。调用 `simulate/fetchResults` 的方法不变。这个设置按 PhysX 原有组合使用主机侧形状更新、任务调度、窄相和动力学。请求 GPU 动力学、Direct GPU 或聚合体的路径尚未接通，当前开发分支会报错。严禁将这个组合计入 GPU 动力学完成度。
- [粗筛着色器](source/vulkan/BroadPhase.slang)维护 GPU 常驻前后帧数据。每帧上传变化项，按新旧包围盒并集排序，构建平衡层次树，只由变化项发起查询。GPU 做分组与环境 ID 过滤、事件判断、规范化和去重。与 CUDA 独立接口的输出按场景语义比较。上游独立接口没有执行 `PxgAABBManager` 的去重步骤，原始轨迹保留在 `out/{cuda,vk}/bp.trace`。测试还会用独立枚举结果交叉验证。
- 独立接口在输出溢出后回滚 GPU 状态。场景无法重放整个仿真步骤，失败后标记损坏并通过 `fetchResults` 的错误状态报告，必须重建。已测试正常帧、扩容、密集重叠、删除、复用、空更新、距离变化、两种环境 ID 编码及容量溢出。尚需测试分拆的 fetch/advance 流程、设备丢失、长期并发及故障注入。
- [TGS 速度归约](source/vulkan/TgsAverage.slang)独立运行，通过共享内存实现分段归约，保留 6 分量更新、打包布局、多字位掩码与无引用时不写回的行为。CUDA 参考驱动直接链接上游 `solverMultiBlockTGS.cu.obj`。当前 Slang 版本直接发射 SPIR-V 时测试有乘加舍入差异，针对该内核采用 `-emit-spirv-via-glsl` 生成带 `NoContraction` 的模块。尚未进入场景求解器主循环。
- [TGS 刚体计算](source/vulkan/TgsBodies.cpp)在同一命令缓冲区录制初始化、重力和外加速度、归约、位置或速度传播及运动速度回写。每个刚体独立计算位姿，另一次调度并行写入各分区。输入位置和归约区域相互独立。提交前绑定一次描述符，完成前禁止重绑。调用方必须在提交结果前检查状态字。GPU 首先用位图检查目标范围与重复写入，失败时所有后续刚体和归约阶段都跳过写入。
- [刚体对照](tests/vulkan/TgsReference.cu)直接调用上游五个 CUDA 内核。测试输入含静态占位、运动学刚体、六轴锁、禁用重力、外力、奇异和非对角惯量、稀疏逆序映射和多字掩码。每例包含四个位置子步，分别测试首次位置迭代归约或最终速度迭代归约。约束输出使用双方共享的固定测试向量，真实约束生成和求解尚未接入。Vulkan 使用设备本地缓冲，子步中只录制设备侧快照，最终等待一次。不能据此认定场景 GPU 动力学已经可用。

## 当前实测基线

Windows，RTX 3070 Laptop 8 GiB，驱动 616.56。粗筛 120 帧逐帧匹配，新增 57,549 对，分离 53,462 对。CUDA 原始轨迹另有 1,303 条重复记录，Vulkan 无重复。普通环境与打包环境两组各 150 帧，双方球体最终高度均为 0.5。TGS 速度归约对照 135 组，测试数据逐位一致。设备和样本之外的行为仍待验证，未测得可发布的性能指标。

TGS 刚体对照覆盖 16 Hz 和 60 Hz，合计 224 组。子步速度池快照、最终速度池、掩码、位移、运动速度和只读字段逐位匹配。60 Hz 下角位移累加需要融合乘加，线位移需要先乘后加。CUDA 的 `__sincosf` 与 SPIR-V 三角函数实现存在差异，旋转四元数分量的最大绝对误差为 `2.23517418e-7`，分量误差及模长平方相对 1 的绝对偏差均要求不超过 8 个 FP32 epsilon。四组异常映射检查状态码及输出不变。以上误差界限仅针对这些固定样本，长时间积分漂移、近奇异矩阵、极端速度和其他硬件均需继续测试。

## 仍需持续解决

1. 粗筛当前按容量重排并重建树，提交后等待专用 fence。需要测量不同活跃率和密度，推进增量更新、异步执行、设备内结果消费、容量分页、聚合体和稳定次序，处理上游高层管理器的重试语义。
2. 继续沿 TGS 和 PGS 实际数据流接通刚体准备、接触生成与缓存、碰撞分桶、约束分区和求解、积分、睡眠、回调和设备驻留读写。保留标量精度、迭代数、摩擦与恢复规则及容量设置。
3. 分别追踪关节与多关节体、网格、高度场、SDF、CCD、PBD、FEM、附件、互相耦合、等值面及 Direct GPU API 的实现与测试。每项区分原有 CPU 责任和新增回退。没有通过对照的模块持续列为未完成。
4. 加入非 NVIDIA 硬件、无 CUDA 环境、Linux 和多构建配置验证。记录运行时 GPU 计时、内存、读回、错误及既有示例接入差异。仅在上述目标及生产使用要求均满足后才能完成持续目标。
