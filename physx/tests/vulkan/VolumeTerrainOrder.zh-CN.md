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
