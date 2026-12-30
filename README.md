# PhysX Vulkan

> **主分支已集成 Vulkan 改动**　新代码需要从源码重建。先看[合并审计与本机复测](data/Integration/README.zh-CN.md)、[分支来源](data/Integration/history/Audit.zh-CN.md)和[实验取舍与检索](data/Integration/history/Decisions.zh-CN.md)。下方 GitHub 预览包仍对应 `89cc79b`。
>
> **Integrated main** · [Build and test the current source](#build-without-cuda). The release downloads and historical numbers below cover `89cc79b`. See the [integration audit](data/Integration/README.zh-CN.md) and [experiment index](data/Integration/history/Decisions.zh-CN.md) before retrying older changes.

**本轮 RTX 复测**　与预览 DLL 相比，[20 项持续帧时](data/Integration/Timing.zh-CN.md)有 10 项下降，10 项未能确认变化。混合场景首帧慢约 25%，Direct 初始化慢约 5%～10%，普通 Direct 持续读回仍有退化风险。[严格 CUDA 对照](data/Integration/Validation.zh-CN.md)保留原有 42 项失败，未新增失败项目。使用过实验版 `desc.buffers` 的程序需[迁移分配器入口](data/Integration/Compatibility.zh-CN.md)。

**RTX retest** · Sustained frame times fell in 10 of 20 comparisons. The other 10 were inconclusive. Mixed scenes took about 25% longer on the first frame. Direct setup took 5–10% longer and uncached readback remains a risk. The [strict comparison](data/Integration/Validation.zh-CN.md) retains the same 42 failures. Applications using the experimental `desc.buffers` field need the [new allocator entry point](data/Integration/Compatibility.zh-CN.md).

[一次打包源码、回退标签和六个数据附件 / Prepare an offline source and data bundle](amd/Transport.zh-CN.md)

[在目标机器复测新构建 / Test a fresh build against the preview on the same GPU](amd/Integration.zh-CN.md)

[原机离线复核 / Offline verification](data/OfflineCheck.zh-CN.md) · [布料高度场逐帧数据 / Surface heightfield traces](amd/SurfaceHeight/README.zh-CN.md)

[中文](#中文) · [English](#english) · [Preview downloads](https://github.com/BeyondtheApex/PhysX-Vulkan/releases/tag/vulkan-89cc79b-preview) · [Benchmarks](data/Timing20.zh-CN.md) · [AMD guide](amd/README.zh-CN.md)

## 中文

基于 NVIDIA PhysX SDK 5.9.1 的社区移植。Vulkan Compute 后端覆盖刚体碰撞与求解、关节与多关节体、粒子、FEM、Direct GPU 数据访问和渲染器共享。可在没有 CUDA 的 Windows x64 机器上构建和运行。原 CUDA 实现保留为对照。

**89cc79b 预览包的历史结果。** 在 RTX 3070 Laptop 上，[严格 CUDA 对照](amd/RTX3070.json)仍有失败，包括等值面和多系统耦合。性能目标为 Vulkan/CUDA 帧时比的配对 95% 置信区间上限不超过 1.10。旧版 20 组计时中 12 组达标，7 组明显慢于目标，1 组未能确认。本轮未在 AMD RX 9070 XT 或 Intel 显卡上复测。

**先做离线验证。** 从本仓库[预发布页](https://github.com/BeyondtheApex/PhysX-Vulkan/releases/tag/vulkan-89cc79b-preview)下载下表中的四个文件，连同本仓库 main 源码一起带到目标机器。验证包已含 CUDA 参考数据，AMD 用户无需 CUDA、NVIDIA 显卡或重新生成参考。按下方[离线命令](#offline)先验包、确认显卡，再分别运行验证和计时。保留所有非零退出码、失败日志和结果包。详情见 [AMD 操作指南](amd/README.zh-CN.md)。

## English

A community port of NVIDIA PhysX SDK 5.9.1 to Vulkan Compute. It covers rigid-body collision and solving, joints and articulations, particles, FEM, Direct GPU access and renderer interop. You can build and run the Vulkan backend on Windows x64 without CUDA. The original CUDA implementation remains available for comparison.

**89cc79b is a preview.** [Strict comparisons with CUDA](amd/RTX3070.json) still fail in several areas, including isosurfaces and multiphysics coupling. The performance target requires the upper bound of the paired 95% confidence interval for Vulkan/CUDA frame time to be at most 1.10. On an RTX 3070 Laptop, 12 of 20 cases met this target, seven missed it and one was inconclusive. Hardware validation on AMD Radeon RX 9070 XT and Intel GPUs is pending.

For an offline run, take the main source tree and the four required [release assets](https://github.com/BeyondtheApex/PhysX-Vulkan/releases/tag/vulkan-89cc79b-preview) below to the target PC. The validation package includes the CUDA reference data. AMD users can run the checks without CUDA, an NVIDIA GPU or rebuilding the references.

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

### 另外 19 个场景 / Optional holdouts

可在联网电脑上运行下列命令一次下载全部六个文件，随后把源码和 assets 一同复制到目标电脑。也可从预发布页手动下载。附加包覆盖接触变化、不同货架排列、剪切流、颗粒和单、双 SDF。包内有测试源码、历史数据和两套 Vulkan 运行库。下载后请对照[独立校验值](data/HOLDOUTS.sha256)。

On a connected machine, download all six files using GitHub CLI or the release page. Copy the source and assets to the offline PC. The extra archive includes client sources, historical results and two Vulkan runtimes for 19 additional workloads.

```powershell
gh release download vulkan-89cc79b-preview -R BeyondtheApex/PhysX-Vulkan -D assets
```

在离线电脑的仓库根目录执行。请使用新的目录。 / Run offline from the source root using fresh directories.

```powershell
$zip = 'assets/PhysX-Vulkan-89cc79b-candidate-holdouts.zip'
if ((Get-FileHash $zip).Hash -ne ((Get-Content data/HOLDOUTS.sha256) -split ' ')[0]) { throw 'SHA-256 mismatch' }
if (Test-Path holdouts) { throw 'Use a fresh destination' }
Expand-Archive -LiteralPath $zip -DestinationPath holdouts -ErrorAction Stop
python -IB holdouts/Offline54.py --verify-only
if ($LASTEXITCODE) { throw 'Verification failed' }
python -IB holdouts/Offline54.py --device 0 --validation --quick --out results/extra-01
```

去掉 `--quick` 可跑全部场景。请检查结果中 `requires_review` 和 `differences`。快速测试只检查执行链路。RTX 3070 Laptop 首次快速复测有 5 项与历史 CUDA 的状态摘要不同，需保留这些记录。

Omit `--quick` for the full set. Check `requires_review` and `differences` even after a successful run. The RTX 3070 Laptop smoke test recorded five state differences against historical CUDA. Keep the result ZIP for analysis.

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
|`main`|集成结果及审查修正，需本地重建 / Reviewed integration. Rebuild from source.|
|[integration-vulkan](https://github.com/BeyondtheApex/PhysX-Vulkan/tree/integration-vulkan)|本轮审查输入 `5d320257` / Integration before review fixes|
|[amd-parity-9070](https://github.com/BeyondtheApex/PhysX-Vulkan/tree/amd-parity-9070)|CCD 修复 `7f5d5379`。第二父提交 `601a0469` 在此之后还有 30 个提交 / CCD fix. The second parent continues 30 commits beyond this tip.|
|[dev-residency](https://github.com/BeyondtheApex/PhysX-Vulkan/tree/dev-residency)|刚体和粒子驻留，已进入集成历史 / Integrated residency changes|
|[exp-sparse-contacts](https://github.com/BeyondtheApex/PhysX-Vulkan/tree/exp-sparse-contacts)|稀疏接触，已在 `497273ca` 合入 / Contact reuse merged at `497273ca`|
|[exp-particle-vector](https://github.com/BeyondtheApex/PhysX-Vulkan/tree/exp-particle-vector)|粒子向量读写，已在 `438ee28f` 合入 / Vector particle access merged at `438ee28f`|
|`vulkan-frame-m220`|预览版测量提交 / Measured revision `89cc79bd14f1e1fe8383c3ef4e688fe4ce28cb34`|
|`vulkan-resident-m220`|此前的设备驻留阶段 / Earlier residency work at `01b26fe`|
|`upstream-5.9.1`|官方 CUDA 对照 / Upstream comparison at `4f5f47733d72bc0966af6b1e469eb76acbae7d69`|

**重开旧实验前先查[136 个历史标签的取舍记录](data/Integration/history/Decisions.zh-CN.md)。** RTX 测量在特定场景反驳了 `delta30`、`overlap2`、`frame66`、`reduce64` 和 `sdf28t16` 这五种实现的通用加速假设。`fpeak` 遗漏了编辑回调分数，不能用其帧时证明收益。旧 `curl` 补丁已在本次集成上复测，未确认稳定收益。查[本地遗漏排查](data/Integration/history/Omissions.zh-CN.md)和[涡量复测](data/Integration/history/Curl/README.zh-CN.md)可定位证据与重新测试的条件。

Before repeating an experiment, check the [decision index](data/Integration/history/Decisions.zh-CN.md). The five RTX counterexamples above apply to the tested implementations. The `fpeak` trial omitted callback data. The isolated `curl` trial showed no reproducible gain on this device.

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
