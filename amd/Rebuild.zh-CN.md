# 在离线 Windows 设备修改源码并重跑 Vulkan 回归

适用于 main 源码及 vulkan-89cc79b-preview 参考数据。先用 [RunAMD.py 发行包验证](README.zh-CN.md) 建立本机原始记录，之后用 [Rebuild.ps1](Rebuild.ps1) 编译当前工作树中的 PhysX。重建支持未提交修改。请保留改动文件、Git 版本和每次测试的输出目录，避免混用发行版与本地 DLL。

## 离线准备

* 完整仓库工作树需要包含 physx、amd、data 和根目录 LICENSE.md。在联网机器先取得源码、预发布三个压缩包、附件 SHA256SUMS.txt 和下列开发工具的离线安装文件。
* Windows x64、PowerShell 7.2 以上、Python 3.10 以上、Visual Studio 2022 的 C++ x64 工具、Windows SDK、Visual Studio Installer 的 vswhere。默认 MSVC 14.44。可用 -Toolset 指定另一个已安装的 14.xx 版本，须记录编译器变化。
* CMake 3.21 以上、Ninja、Vulkan 硬件驱动、Vulkan SDK 和 Khronos 验证层。检查 VULKAN_SDK 环境变量和 PATH，确保能直接调用 python.exe、cmake、ninja、slangc、spirv-val 和 spirv-dis。建议用本地 NTFS 卷和短路径。
* 无需 CUDA Toolkit、CUDA DLL、上游 CUDA 源码副本、Python 第三方包或网络。本地构建会把 CUDA 项目关闭，使用仓库内的 Vulkan 计算着色器。

## 执行

在仓库根目录用 PowerShell 执行。下面用 D:\packages 存放下载附件。已经有本版 verify、quick 或 full 输出时直接复用其中的 ref 即可。

    python -IB amd/RunAMD.py --assets D:\packages --mode verify --out D:\verify01
    pwsh -NoProfile -File amd/Rebuild.ps1 -OfflineReference D:\verify01 -OutputRoot D:\rebuild01
    $LASTEXITCODE

也可明确传入 D:\verify01\runtime\validation\ref。每次重建必须指定仓库和参考目录之外的全新输出目录。预留构建、程序、日志和轨迹空间，指定 -Device 时还需另存一套验证程序及约 2 GB 的参考数据。

编译前先核对仓库 data/references.json 的规范化摘要、版本及原版 Validate.py 声明的文件集合，再逐项比较 264 个输入文件的 SHA-256。增删文件或内容变化都会终止。不要以新机器生成的输出更新这些参考文件。新版本变更验证协议时须另行复核工具和摘要。

脚本在输出下创建 workspace/engine 目录联接，目标为当前仓库，从该路径直接运行原始 physx/tests/vulkan/Run-Windows.ps1，传入 -Workspace、-OutputRoot、-VulkanOnly 和 -OfflineReference。这样 TGS 内部头与回归客户端始终使用同一路径，避免同一头文件通过实际路径和联接路径重复进入 MSVC 而出现 C2011。无需修改仓库目录布局。正常返回时仅移除本次新建的联接。若断电留下目录联接，应先核实目标，不要递归清理联接下的文件。

Windows 下，部分 `slangc` 版本会修改调用方共享的控制台代码页。即使输出重定向到文件也可能如此。`Rebuild.ps1` 会分别还原输入和输出代码页。直接调用底层 `Run-Windows.ps1` 时，建议使用独立终端。分析 `run.log` 时请注意编译器和 PowerShell 的输出可能采用不同编码。请保留原始字节和退出码，使用 `rebuild.json` 和逐项日志复核判定。

## 选择物理设备

原始 Run-Windows.ps1 不提供设备索引参数，构建过程中各测试在 SDK 默认选择的 GPU 上运行。查看 rebuild.json 中的 native_devices，核对名称、UUID、驱动和厂商。指定 -Device **额外执行** 第二轮完整验证，不能改变第一轮设备。

    pwsh -NoProfile -File amd/Rebuild.ps1 -OfflineReference D:\verify01 -OutputRoot D:\rebuild02 -Device 1

第一轮产生完整的 179 份日志、没有缺失标记或验证错误且设备一致后，第二轮按仓库 Validate.py 的 PROGRAMS、REFERENCES、FILES 清单复制此次编译产物和原始参考，校验 448 份文件，调用未修改的 Validate.py --verify-only 和 Validate.py --device 1。该本地目录使用 local-sha256- 开头的实际文件集合标识，避免把开发版本误认成发布提交。正式 MakeValidationKit.py 要求独立、干净的上游源码仓库，因此本脚本不制作正式发行包。

第一轮若在编译或 GPU 测试中提前终止，脚本保留现场，不以不完整的产物继续验证。多 GPU 机器上若默认设备无法运行原始脚本，请先在可用的默认 Vulkan GPU 环境完成构建。完整重建后，可复用已暂存的本地目录验证其他设备。

    python -IB D:\rebuild02\local\Validate.py --device 0

## 判读

* run.log、run.exit.txt 保留原始构建及验收进程输出和退出码。run/vk/last-build.log 是 Ninja 构建日志，run/vk 下逐项日志、轨迹和 SPIR-V 产物保留原位。
* rebuild.json 汇总实际命令、散列、GPU、检查步数、缺失输出、验证标记、stock 计数和 FEM 结果。complete 只表示日志和设备证据完整。RTX 3070 Laptop 的既有严格差异仍可能让原脚本以非零退出。详见 [原机参考](RTX3070.json)。
* 额外复测保留 verify-local.log、device.log 和各自的 .exit.txt。逐步原始判定见 local/results-*/result.json。保留第一个原生失败退出码，第二轮通过也不会覆盖第一轮失败。输出不完整或工具异常同样返回非零。
* 先定位第一个有变化的客户端、帧和字段。把发行包复测、本地改动前和改动后的日志分别保留。不要将验证层或编译时间纳入正式性能测量。RunAMD.py 的 performance 使用发布二进制，不能据此声称当前源码改动获得加速。

### 粒子轨迹检查提前终止

原始脚本遇到粒子轨迹散列不一致会立即退出。此时后续测试尚未跑完，不能进行第二轮设备验证或把该构建用于配对计时。保留退出码及原始输出，按[粒子轨迹首差定位指南](FirstDifference.zh-CN.md)离线解析。
