# 体积与地形接触的同序诊断

[VolumeTerrainOrder.py](VolumeTerrainOrder.py) 在两个独立目录中重建 CUDA 和 Vulkan 求解器，核对公开场景的全部 48 个网格模式与 48 个高度场模式。每模式运行 32 帧，每帧包括 72 个分量。正式验收始终使用未改动的库和原版参考。诊断不进入验证包。

## 运行

使用 x64 MSVC、CUDA、Vulkan SDK、Slang、SPIR-V Tools、CMake 与 Python。需要 Windows Release Ninja 构建及 compile_commands.json。CUDA 目录包含固定 SDK 编译的 PhysXGpu 和 volumepair.exe，Vulkan 目录对应当前检出。refs 应包含原始 particles.ref、volume-mesh-v1.ref、volume-field-v1.ref。命令在 D:/physx 下执行，输出目录必须尚不存在。架构号 86 仅适用于本机 CUDA 诊断，其他设备按 CUDA 构建选择，省略时保留原编译选项。

```powershell
python -B engine/physx/tests/vulkan/VolumeTerrainOrder.py out/cuda out/current/vk out/m148/refs out/triple/volume-order-new --arch 86
```

两次输出各保留完整的 CUDA 与 Vulkan 轨迹、原始日志及 controls.json。进程退出 0 仅表示这对诊断结果逐位相同且重复稳定。每轮 Vulkan 子进程仍单独读取未改官方参考，在原有 1e-5 门限下超差时返回 7，见 raw_exit 和 raw_over。两个构建都只适用于上述四顶点、静态地形、小接触集。若超出诊断容量则报错，禁止用于运行库或性能结论。

## 如何隔离次序

原版在 softBody.cu 的 solveRigidSoftBodyContact 中按 32 行打包约束。deformableUtils.cuh 中 writeSoftBody 对四角的位移分量进行浮点原子加。线程完成先后会影响舍入。诊断按四个重心权重的无符号位模式，再按法线与误差的绝对值位模式，最后按槽号排序。CUDA 保留原始约束行和线程索引，按秩依次运行同一求解代码。Vulkan 保留并行接触计算，在工作组共享内存记录每角贡献，再由顶点线程按秩累加。重复键仍以各自的原槽号打破平局，并未复制另一后端的结果或索引。

## 本机观测

RTX 3070 Laptop，试验在 out/triple/vproof2。表中的正式 Vulkan 轨迹由 out/triple/volold 的原求解器产生。同序两端的 SHA-256 在两轮均相同。

| 场景 | 正式 Vulkan 对原版超差 | 同序 Vulkan 对原版超差 | 同序两端 | 轨迹 SHA-256 |
|---|---|---|---|---|
| 网格 | 1226 | 5003 | 110592 项逐位一致 | fb518646bf8fa39516143f2559a52e3599f8eaf5ff02eec04fc09771d5b3318a |
| 高度场 | 3101 | 6312 | 110592 项逐位一致 | eb3ae5a7b5e4df76d9865700dced7fb39104c270dabec3cff497df98f4112b5e |

另一次只在 32 个以上接触时分批由顶点依次累加，未按几何排序。高度场两次输出完全相同，但对原版各 3258 项超差。六份未改 CUDA 轨迹的逐项极差峰值分别为 0.0186386164 和 0.0071460828，同一批正式 Vulkan 仍有 128 和 1623 项超出六次采样范围再加 1e-5。固定次序可以解释这对控制实验的差异，不能据此认定现有原版比较通过，也不能推广到动态刚体、多四面体或跨工作组的大接触集。

## 模式 39 的首差与激活阈值

[VolumeFieldPropagation.py](VolumeFieldPropagation.py) 单独重建高度场模式 39 的 TGS 客户端和 GPU 探针。沿用上述环境和原始 volume-field-v1.ref，输入及输出目录保持分离。可通过 --device 选择 Vulkan 设备。

~~~powershell
python -B engine/physx/tests/vulkan/VolumeFieldPropagation.py out/cuda out/current/vk out/m121/refs out/test-field-propagation --arch 86
~~~

保持相同的四面体、候选生成、过滤、时间步与迭代。一个控制按前述几何键升序，另一个对所有相邻排序位置交换累加次序，尾部单行不动。两端独立计算排序。所有帧与轮次均使用相同规则，既有参考只用于事后比较。输出目录保留四份 field.bin 和 probe.log。summary.json 记录与原始参考的逐项比较和 Vulkan 子进程退出码 7。外层退出 0 表示两组同序诊断均逐位一致。CUDA 日志中的 C、R、V、I、Q 分别记录候选行数、接触约束与位移、顶点增量与输入位置、冲量、尚未活跃的接触查询。全局轮号从 0 开始，每帧 8 轮位置与 1 轮速度。

RTX 3070 Laptop 上，常规 Vulkan 对原始参考的最大差异为第 27 帧字段 28 的 0.00690085441。单独使用未改 CUDA 重跑两次，相对同一参考峰值分别为 0.00687913597、0.00733768195，均在同一字段。受控两端每个顺序各 2304 项逐位一致。升序对原始参考仍有 290 项超差，交换后仍有 143 项超差。单元体积舍入修正前后的两个 Vulkan 版本在各自同序诊断中逐位一致。此处使用单位四面体，逆静息矩阵行列式为 1。

1. 每轮 34 个候选。第 0 轮全部 34 条活跃约束的重心、法线、误差、位移与累计冲量逐位相同。顶点 0 的累计 X 首先相差 1 ULP，升序为 3e10e565，交换后为 3e10e566。帧末字段 0 分别为 0.018940219655632973 与 0.018940221518278122，恰与常规比较中的那对值相同。
2. 第 27 帧第 7 轮位置求解，全局轮号 249。位于同一边、法线为 (−0.999755919, 0.015621054, 0.0156211881) 的接触，第三个重心分量分别为 0.314010113 与 0.314003319。首次激活判定 CN 小于零时成立。两种顺序测得 −0.0029129982 与 +0.00108003616，导致 15 行和 14 行活跃。顶点 2、3 的参考计数分别为 12 和 11。下一轮两边都变为 19 行活跃。
3. 帧末顶点 3 的速度 X 即字段 28 分别为 −0.07236132026 与 −0.08014020324，差值 0.00777888298。改变同一批接触的累加顺序足以重现峰值的帧、分量和量级。原始参考没有逐轮调度信息，不据此推断它使用了某个固定顺序。
