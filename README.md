# PhysX Vulkan

[中文](#中文) · [English](#english) · [Preview downloads](https://github.com/BeyondtheApex/PhysX-Vulkan/releases/tag/vulkan-89cc79b-preview) · [Benchmarks](data/Timing20.zh-CN.md) · [AMD guide](amd/README.zh-CN.md)

## 中文

基于 NVIDIA PhysX SDK 5.9.1 的社区移植。Vulkan Compute 后端覆盖刚体碰撞与求解、关节与多关节体、粒子、FEM、Direct GPU 数据访问和渲染器共享。可在没有 CUDA 的 Windows x64 机器上构建和运行。原 CUDA 实现保留为对照。

**当前是 89cc79b 预览版。** 在 RTX 3070 Laptop 上，[严格 CUDA 对照](amd/RTX3070.json)仍有失败，包括等值面和多系统耦合。性能目标为 Vulkan/CUDA 帧时比的配对 95% 置信区间上限不超过 1.10。20 组计时中 12 组达标，7 组明显慢于目标，1 组未能确认。AMD RX 9070 XT 和 Intel 实机验证尚未完成。

**先做离线验证。** 从本仓库[预发布页](https://github.com/BeyondtheApex/PhysX-Vulkan/releases/tag/vulkan-89cc79b-preview)下载下表中的四个文件，连同本仓库 main 源码一起带到目标机器。验证包已含 CUDA 参考数据，AMD 用户无需 CUDA、NVIDIA 显卡或重新生成参考。按下方[离线命令](#offline)先验包、确认显卡，再分别运行验证和计时。保留所有非零退出码、失败日志和结果包。详情见 [AMD 操作指南](amd/README.zh-CN.md)。

## English

A community port of NVIDIA PhysX SDK 5.9.1 to Vulkan Compute. It covers rigid-body collision and solving, joints and articulations, particles, FEM, Direct GPU access and renderer interop. You can build and run the Vulkan backend on Windows x64 without CUDA. The original CUDA implementation remains available for comparison.

**89cc79b is a preview.** [Strict comparisons with CUDA](amd/RTX3070.json) still fail in several areas, including isosurfaces and multiphysics coupling. The performance target requires the upper bound of the paired 95% confidence interval for Vulkan/CUDA frame time to be at most 1.10. On an RTX 3070 Laptop, 12 of 20 cases met this target, seven missed it and one was inconclusive. Hardware validation on AMD Radeon RX 9070 XT and Intel GPUs is pending.

For an offline run, take the main source tree and all four [release assets](https://github.com/BeyondtheApex/PhysX-Vulkan/releases/tag/vulkan-89cc79b-preview) below to the target PC. The validation package includes the CUDA reference data. AMD users can run the checks without CUDA, an NVIDIA GPU or rebuilding the references.

## Offline

|Release asset|用途 / Purpose|
|---|---|
|`PhysX-Vulkan-89cc79b-candidate-sdk.zip`|无 CUDA 的 SDK / Vulkan SDK binaries and headers|
|`PhysX-Vulkan-89cc79b-candidate-validation.zip`|验证程序及冻结参考 / Tests and frozen [reference hashes](data/references.json)|
|`PhysX-Vulkan-89cc79b-candidate-performance.zip`|M210 与候选对照 / Local M210 and candidate benchmarks|
|`SHA256SUMS.txt`|三包校验值 / SHA-256 checksums for all three archives|

从仓库根目录运行。将四个文件放入 `assets`，每次使用新的输出目录。需要 Windows x64、Python 3.10+、VC++ x64 运行库和支持 Vulkan 1.2 计算队列的 GPU 驱动。完整正确性验证还需要 Khronos 验证层。按实际设备序号替换 0。

Run from the repository root. Put all four files in `assets` and use a fresh output directory for each command. Install Python 3.10+, the x64 Visual C++ runtime and a Windows x64 GPU driver with Vulkan 1.2 compute support. Full correctness testing also needs the Khronos validation layer. Replace 0 with the intended device index.

```powershell
python -IB amd/RunAMD.py --assets assets --mode verify      --out results/verify
python -IB amd/RunAMD.py --assets assets --mode inventory   --out results/gpu   --device 0
python -IB amd/RunAMD.py --assets assets --mode validation  --out results/check --device 0
python -IB amd/RunAMD.py --assets assets --mode performance --out results/time  --device 0
```

检查 `summary.json` 和日志，保留同名 ZIP。实测速度请比较同机交替采样的 M210 与候选，历史 CUDA 数字只供参考。计时期间关闭其他 GPU 工作负载和强制验证层。

Inspect `summary.json` and the logs, and retain the result ZIP. Compare alternating M210 and candidate runs on the same device. Historical CUDA timings provide context only. Keep other GPU workloads and forced validation layers off during timing.

## Build without CUDA

Windows x64 源码构建使用 VS 2022 的 x64 开发者 PowerShell、CMake 3.21+、Ninja 和 Vulkan SDK。确保能找到 `slangc` 和 `spirv-val`。请使用独立构建目录。

Use an x64 Developer PowerShell for VS 2022 with CMake 3.21+, Ninja and the Vulkan SDK. Make `slangc` and `spirv-val` available. Configure a fresh build directory from the repository root.

```powershell
$build = Join-Path $PWD 'build/vulkan'
$compiler = (Resolve-Path 'physx/tests/vulkan/WindowsCompiler.cmake').Path
cmake -S physx -B $build -G Ninja -DCMAKE_BUILD_TYPE=release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release `
  -DPX_GENERATE_GPU_PROJECTS=OFF -DPX_GENERATE_VULKAN_PROJECTS=ON `
  "-DCMAKE_PROJECT_INCLUDE:FILEPATH=$compiler" "-DPX_OUTPUT_LIB_DIR=$build/lib" `
  "-DPX_OUTPUT_BIN_DIR=$build/bin" "-DPX_OUTPUT_DLL_DIR=$build/bin"
cmake --build $build --target PhysX PhysXCooking PhysXExtensions --parallel 6
```

接口与示例 / API and examples · [Context and scenes](physx/include/PxVulkanContext.h) · [External device and queue](physx/include/PxVulkanDevice.h) · [Direct GPU](physx/include/PxVulkanDirectGPUAPI.h) · [CMake clients](physx/tests/vulkan/InstalledClient) · [Backend notes](physx/VULKAN.zh-CN.md)

### 修改源码后复测 / Test a local build

[离线重建说明](amd/Rebuild.zh-CN.md) · [PowerShell 7.2+](amd/Rebuild.ps1)

先完成一次验包。下例使用上方 verify 解出的冻结参考和一个全新、位于仓库之外的输出目录。默认在 SDK 选择的 GPU 上运行。加上 `-Device 0` 可在日志完整后再做一轮指定设备验证。原有数值失败会保留非零退出码。

Run from the main checkout after the verify step. Use a new output path outside the checkout. The native test driver uses its default GPU. An optional `-Device 0` starts a second device-specific run after all native test logs are present.

```powershell
pwsh -NoProfile -File amd/Rebuild.ps1 -OfflineReference results/verify -OutputRoot ../physx-rebuild-01
```

### Compare a local build / 对照本地构建

[本地性能对照](amd/MeasureBuild.zh-CN.md) · [MeasureBuild.py](amd/MeasureBuild.py)

Use the same clients with the local and preview DLLs. The local build must have complete regression records. A strict failure remains visible even when timings are complete.

使用上面两个步骤的输出。可将 `--base 89cc79b` 换成 `--base m210`，正式计时用 `--mode full`。本机两套运行库都使用 Vulkan。

```powershell
python -IB amd/MeasureBuild.py --verified results/verify --build ../physx-rebuild-01 --base 89cc79b --mode quick --device 0 --out results/local-01
```

## Git

|Branch|用途 / Purpose|
|---|---|
|`main`|89cc79b 的 PhysX 源码、发布资料与测量数据 / PhysX sources from 89cc79b with release documentation and measurements|
|`vulkan-frame-m220`|预览版测量提交 / Measured revision `89cc79bd14f1e1fe8383c3ef4e688fe4ce28cb34`|
|`vulkan-resident-m220`|此前的设备驻留阶段 / Earlier residency work at `01b26fe`|
|`upstream-5.9.1`|官方 CUDA 对照 / Upstream comparison at `4f5f47733d72bc0966af6b1e469eb76acbae7d69`|

五个 Vulkan 历史标签 / Five historical Vulkan tags

|Tag|Commit|
|---|---|
|`physx-5.9.1-vulkan-baseline-m210`|`f776ebeb0183a3f36ca3ec36cd8d4d9a29a772b3`|
|`physx-5.9.1-vulkan-perf-m216`|`1ef5e0f`|
|`physx-5.9.1-vulkan-residency-m217`|`921de9a`|
|`physx-5.9.1-vulkan-hotpath-m218`|`e89b97a`|
|`physx-5.9.1-vulkan-packed-m219`|`4131c34`|

历史分支和标签含上游其他组件的 Git LFS 指针。只构建 PhysX 时，在切换前设置以下环境变量。使用独立工作树可保留主目录和离线工具。

Historical branches and tags contain Git LFS pointers for other upstream components. For a PhysX-only checkout, skip LFS downloads before switching. A separate worktree keeps the main checkout and offline tools available.

```powershell
$env:GIT_LFS_SKIP_SMUDGE = '1'
git worktree add --detach ../physx-m210 physx-5.9.1-vulkan-baseline-m210
```

[Original README](README.upstream.md) · [Repository license](LICENSE.md) · [PhysX license](physx/LICENSE.md)
