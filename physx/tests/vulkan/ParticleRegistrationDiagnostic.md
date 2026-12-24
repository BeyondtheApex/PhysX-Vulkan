# 粒子系统入场时的碰撞开关

5.9.1 固定提交的 `ScParticleSystemSim.cpp` 中，`createLowLevelVolume` 检查 `eDISABLE_RIGID_COLLISION` 后仍无条件执行 `addToAABBMgr`。`ScElementSim.cpp` 的 `addToAABBMgr` 设置了宽相标记。已入场时再禁用则由 `ScParticleSystemCore.cpp` 的 `setFlags` 调用 `destroyLowLevelVolume`。结果是同样关闭碰撞，入场顺序不同会改变刚体过滤回调、粒子速度和 FEM 反力。

Vulkan 使用实际标志决定是否注册。需要两端一致时，可在入场后、首次模拟前关闭。官方原版入场前的结果仍参与同模式对照，不替换。该建议不涉及禁用再启用的帧间切换。

## 独立复现

使用 Windows MSVC x64 开发环境、对应的 CUDA Release Ninja 构建和 `Run-Windows.ps1` 编译的 CUDA 公共客户端。以下从工作区运行。`$stock` 指向未经改动的原版参考。每次选择全新目录，避免覆盖既有结果。

~~~powershell
$t = "engine/physx/tests/vulkan"
$build = "out/cuda"
$stock = "out/m111/refs"
$bin = (Get-ChildItem "$build/lib/bin/*/release/PhysX_64.dll").DirectoryName
python -B "$t/ParticleRegistrationDiagnostic.py" $build out/registration-only --stock $stock --rigid-include upstream/PhysX/physx/include --surface "$bin/surface_particle_many.exe" --volume "$bin/volume_particle_disable.exe"
python -B "$t/ParticleRegistrationDiagnostic.py" $build out/registration-wait --wait --volume "$bin/volume_particle_disable.exe"
$vk = (Get-ChildItem "out/current/vk/lib/bin/*/release/PhysX_64.dll").DirectoryName
& "$vk/volume_particle_disable.exe" out/registration-wait/control-volume.ref
~~~

脚本仅在新目录中重编链接一个控制器对象，并在完成常规初始化后调用运行时已有的注销路径。私有刚体过滤客户端要求两种禁用顺序都没有 pairFound 和 pairLost，仍逐帧比较整个过滤序列。`--wait` 另在独立的 GPU 模块加入 [PGS 反向等待](VolumeParticleEventDiagnostic.md)。`control.json` 记录库哈希。

## RTX 3070 Laptop 结果

- 刚体原版 128 分量中 93 项超 1e-5。独立注册控制只改变 17051 字节文件的入场前禁用段，其 128 项与入场后禁用原始段逐位一致。
- 双系统布料原始 790656 项中 197 项超差，限于 16、17。控制只改变这两个模式，65888 项与原版 18、19 逐位相同，Vulkan 的独立禁用控制也逐位一致。正式客户端会检查原始 16、17 与正常碰撞相同，不能向它传入修改后的文件作为原版。
- 体积原版一轮有 2141/9216 超差。只注销宽相后，两种禁用顺序 3072 项相同，启用碰撞的 PGS 仍有 694 项超差。另加等待后对 Vulkan 9216 项全逐位。数值波动不能由注册单独解释。

本机实测目录为 `out/triple/pd`，原版可执行文件直接放在该目录下，使用 `surface.exe` 和 `volume.exe`。独立输出在 `first`、`rigid`、`paired` 和 `together`。四个目录均与正式验收隔离。
