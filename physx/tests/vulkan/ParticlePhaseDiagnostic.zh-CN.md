# 粒子相位、材料和缓冲区迁移

`ParticlePhaseClient.cpp` 使用公开 SDK 创建 1 或 2 个系统，每个系统包含 3 个主缓冲，映射相同组号到各自的材料表。每帧读出全部 4 个已初始化的槽，包括当前不活动的槽，以及活动数和扁平偏移。每个模式运行 8 帧，逐分量沿用 `SceneTrace.h` 的 1e-6 绝对门限。

默认 40 组包含固体、流体、固液混合、相位交错与共享、多系统、不同质量和零逆质量、相位更新、材料热改、活动数变化后完整刷新、解绑重绑、禁用和恢复自碰撞。使用现有公开程序的编译选项，CUDA 加 `/DTEST_CUDA`，依次让 CUDA 写入和 Vulkan 读取同一个 155520 字节的参考文件。

## 两项独立诊断

两端另加 `/DTEST_PARTICLE_PHASE_DIAGNOSTIC` 编译 8 组专项用例，将客户端放在各自 SDK 的 DLL 目录。以下命令使用 MSVC、CUDA 开发环境、原版 Release Ninja 构建目录、两端专项程序和一个未创建的目录。在 RTX 3070 Laptop 上可附加 `--arch 86` 只编本机代码。

```powershell
python -I -B ./ParticlePhaseDiagnostic.py $CudaBuild $CudaExe $VulkanExe $NewOutput
```

每份参考均为 27648 字节。脚本先记录原版，然后经 `SurfaceSdfDiagnostic.py` 在临时目录内只重编 `particlesystem.cu`。三个阶段的 CUDA 参考和逐模式日志独立保留。只要有一次超差就返回 2。两份私有对照不计为原版通过。

- 前四组将三缓冲分开放置，使邻居半径内没有其他粒子。1056、1057 在活动数变化后给所有缓冲标记完整刷新，1312、1313 仅改首个缓冲的活动数。CUDA 在第 2 帧把后两段起始偏移从 4、8 改为 2、6，但 `ps_updateUnsortedArrayLaunch` 仍依赖每个缓冲各自的更新位。旧平铺数组的值落到新的缓冲。PGS 的第二个缓冲首粒子横坐标应保持 1，实际为 0.494163483。Vulkan 按 ID 从已提交状态搬移。
- 后四组在第 2 帧关闭自碰撞，第 4 帧恢复。CUDA 的 `PxgParticleSystemCore::selfCollision` 跳过邻居生成，帧末 `ps_vorticityConfinementLaunch` 和 `ps_solveVelocityLaunch` 仍读取旧邻居计数。Vulkan 在禁用时把当前计数置零。
- 第一份独立对照仅让两个涡量内核在禁用时读到零计数。第二份还让汇入内核从公开缓冲重读位置、速度与相位。本组没有未标记的外部改写。脚本检查涡量修改未改变前四组、汇入修改未改变后四组，并要求汇入对照和显式完整刷新的原生行为一致。
