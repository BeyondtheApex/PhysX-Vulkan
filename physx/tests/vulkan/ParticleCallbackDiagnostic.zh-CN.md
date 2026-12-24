# 粒子回调、预测重试与系统重入

`ParticleCallbackClient.cpp` 使用公开 SDK 构建含两个主缓冲的流体系统，每个缓冲有六个活动粒子。把用户回调、平滑与各向异性生成器依次接入 `PxMultiCallback` 或 `PxVulkanMultiCallback`。每个模式运行七帧，调用 `fetchResultsParticleSystem()` 后比较邻居计数、两个主缓冲的位置和速度、平滑位置与三个各向异性轴。每帧 300 个浮点分量，沿用 `SceneTrace.h` 的绝对误差门限 1e-6。

## 已完成帧的回调视图

`PxPBDParticleSystem.h` 将 `onBegin` 描述为脏数据上传时的回调。在 5.9.1 的 `PxgPBDParticleSystemCore.cpp` 中，实际调用顺序是 `onBegin`、等待上一轮完成流、`createUserParticleData`、更新参数和材料。客户端在两端都显式等到上一帧粒子工作完成。每次连续更新时，在本端逐位检查 `onBegin` 和上次 `onPostSolve` 中两套位置、速度、相位、双向映射、邻居数及计数内所有邻居索引是否一致。首次入场与系统重入没有这项历史检查。跨后端的逐分量比较只包含上述 300 项。

默认 14 组涵盖 PGS、启用逐次外力的 TGS、持续关闭自碰撞、交换缓冲顺序、增建相位与查询材料、在 `onBegin` 和 `onAdvance` 分别写未排序和排序速度的 xyz。用现有公开客户端选项编译，CUDA 加 `/DTEST_CUDA`，先写 117600 字节参考，再用 Vulkan 读取。Vulkan 单独加 `/DTEST_PARTICLE_CALLBACK_RETRY` 可复用同一参考。这个变体用远离粒子的静态盒触发单独的预测提交。在编号 2 的帧，回调修改速度并上传非法相位，要求 `simulate` 连续两次在场景任务派发前拒绝。PGS 保持回调注册。TGS 在失败前解绑回调，第一次或第二次拒绝后重新注册，部分模式还临时加入容量 31、活动数为零的缓冲以触发扩容。修复输入后重新提交，要求历史与输出保持一致。这个重试仅针对预检拒绝，未承诺场景任务派发后失败仍可重试。

Vulkan 还可单独加 `/DTEST_PARTICLE_CALLBACK_FAILURE`，沿用同一份参考。七帧完成后，在不含刚体、没有单独预测提交的场景上传非法相位。要求场景接受派发、`fetchResults` 报告内部错误，再次注册后 `simulate` 在调用回调前拒绝下一步。这种失败使场景失效，测试只检查错误路径。

Vulkan 另加 `/DTEST_PARTICLE_CALLBACK_FEM_RETRY` 时，在第 2 帧临时加入布料并将两个粒子送入接触范围。场景只分配一个接触槽，每组连续触发两次容量溢出。PGS 保持注册，TGS 在失败前解绑回调，重试前再绑定。移除布料、恢复粒子输入后继续与同一份 117600 字节参考比较。混合 FEM 在求解提交后、发布前检查容量，允许回滚。SDK 保留旧排序和有效邻居供重试，用户自有资源中的回调写入仍须按失败帧丢弃。

## 独立 CUDA 对照

两端另加 `/DTEST_PARTICLE_CALLBACK_DIAGNOSTIC`，把各自的程序放在对应 SDK 的 DLL 目录内。准备 MSVC、CUDA 开发环境、原版 Release Ninja 构建目录、两端专项客户端和一个未创建的输出目录。可选 `--arch 86` 只为对应本机目标编译。

```powershell
python -I -B ./ParticleCallbackDiagnostic.py $CudaBuild $CudaExe $VulkanExe $NewOutput --arch 86
```

脚本保存三份独立的 84000 字节参考和逐模式日志。先运行未修改的 CUDA，随后使用 `SurfaceSdfDiagnostic.py` 在临时目录单独重编 `particlesystem.cu` 创建两份诊断 DLL。任何一次对照超差都返回 2，控制结果不改变原版验收。

- 模式 4、5、6、7 在第 2、5 帧切换 `eDISABLE_SELF_COLLISION`。原版跳过邻居重建时，回调仍可读到上次的计数。例如模式 4 第 2 帧首粒子 CUDA 为 6，Vulkan 为 0。平滑和各向异性也受影响。Vulkan 将关闭自碰撞时的当前计数清零。需要独立几何邻居的应用可以使用 `PxVulkanParticleNeighborhoodProvider`。
- 模式 16、17、48、49、112、113 在第 4 帧解绑两个缓冲，将系统移出场景再加入，补建相位，挂回缓冲并完整上传。原版 `ps_stepParticlesLaunch` 在 TGS 路径直接用 `blockIdx.y` 访问系统池，重入后的活动列表与池槽可能错位。本机模式 17 在重入帧的首个横坐标为 CUDA 0.0157320388、Vulkan 0.0188146401。一次未解绑缓冲直接重入的早期试验触发 CUDA 700，正式客户端只保留显式解绑的稳定路径。
- 第一份控制仅在 `ps_stepParticlesLaunch` 使用 `activeParticleSystems[blockIdx.y]` 间接访问系统池。第二份还让 `ps_preIntegrateLaunch` 在关闭自碰撞时清零活动粒子的邻居计数。脚本要求第一项改动不影响前四组和重入的三组 PGS，第二项改动不影响全部六组重入模式。

在 RTX 3070 Laptop 的一次原版交叉测试中，21000 个分量有 3958 个超差，峰值为 9。仅修正活动列表后剩下 1785 个超差，增加计数清零后全部逐位一致。
