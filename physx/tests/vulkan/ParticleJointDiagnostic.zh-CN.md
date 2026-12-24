# 多粒子系统与关节树的刚体反馈

`ParticleJointFeedbackClient.cpp` 用公开 SDK 创建 1 到 3 个粒子系统、1 或 2 个动态球和一棵两连杆关节树。每组 8 帧，逐帧比较所有粒子的位置和速度、刚体及连杆的位姿和线角速度，以及关节的传入力和力矩。所有模式沿用 `SceneTrace.h` 的绝对门限 1e-6，客户端退出码 2 表示超差。

默认 27 组覆盖 PGS、TGS、不同迭代数、相反入场顺序、第三系统远离接触却提高全岛迭代数、两球分别接触两连杆、四种关节、固定基座和延后解关节接触。CUDA 端增加 `/DTEST_CUDA`，Vulkan 端采用现有客户端的 SDK 编译选项。两端依次传入同一份参考的绝对路径，CUDA 写入，Vulkan 比较。默认原版参考 86016 字节。

## 子连杆独立诊断

两端另编上述程序并增加 `/DTEST_PARTICLE_JOINT_CHILD`。这 10 组让粒子直接接触子连杆，单列 CUDA 5.9.1 可能漏传的冲量。以启用 MSVC、CUDA 的开发者终端运行下列命令，参数依次为原版 CUDA 的 Ninja 构建目录、两端新编的客户端和一个尚未创建的输出目录。每个客户端应与其 SDK DLL 放在同一目录。

```powershell
python -I -B ./ParticleJointDiagnostic.py $CudaBuild $CudaChildExe $VulkanChildExe $NewOutput
```

脚本先对照官方库。再复用 `ParticleLinkDiagnostic.py` 在临时目录重编 `rigidDeltaAccum.cu`，把接收粒子冲量的最高连杆号计入 `mLinkWithDeferredImpulse`，子连杆的传入力交由传播阶段记账，避免重复累计。修正仅用于独立调查。两份参考均为 32768 字节，分别保存在输出目录下，任一对照超差均返回 2。保留全部原版结果。正式验收只认原版。
