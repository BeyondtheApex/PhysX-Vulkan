# 离线比较本地源码改动的性能

[MeasureBuild.py](MeasureBuild.py) 用预发布包的同一套客户端和矩阵着色器，比较两套 Vulkan DLL。默认对照为 89cc79b，也可选 M210。CUDA 只提供 RTX 3070 Laptop 上的历史数据。本机不需要 CUDA 或网络。

## 输入

1. 使用 [RunAMD.py](README.zh-CN.md) 解压并验证 vulkan-89cc79b-preview 附件。保留完整输出目录，例如 D:\verify01。脚本会核对其中的 performance.json 与预发布清单固定摘要，再逐文件核验可执行程序、着色器、运行库、脚本与历史数据。即使旧目录被修改，也不能仅靠修改其 summary.json 通过校验。
2. 使用 [Rebuild.ps1](Rebuild.zh-CN.md) 从修改后的源码构建 DLL。--build 传整个输出根目录，例如 D:\rebuild01。需保留 rebuild.json、run.log、原始退出码、run/vk 下完整 179 项回归日志和 Release 二进制。若指定过 -Device，还需保留 local 和第二轮复测日志。严格 CUDA 对比失败可以正常采集性能，失败仍然保留。缺失步骤、验证错误、混用设备或损坏的构建记录会阻止采集。
3. 使用 Windows x64、Python 3.10 以上、Visual C++ x64 运行库和支持本后端的 Vulkan 驱动。保留可信仓库内 amd 和 data 的相对路径。不需要安装 Python 第三方包。

## 命令

在仓库根目录打开 PowerShell。每次使用全新输出目录，放在输入目录之外。

    python -IB amd/MeasureBuild.py --verified D:\verify01 --build D:\rebuild01 --mode verify --out D:\preflight01
    python -IB amd/MeasureBuild.py --verified D:\verify01 --build D:\rebuild01 --base 89cc79b --mode quick --device 0 --out D:\measure01
    python -IB amd/MeasureBuild.py --verified D:\verify01 --build D:\rebuild01 --base 89cc79b --mode full --device 0 --out D:\measure02
    python -IB amd/MeasureBuild.py --assets D:\packages --build D:\rebuild01 --base m210 --mode full --device 0 --out D:\measure03
    $LASTEXITCODE

--assets 与 --verified 二选一。前者只需目录中的 PhysX-Vulkan-89cc79b-candidate-performance.zip 和随包 SHA256SUMS.txt，先核对仓库 data/SHA256SUMS.txt，再验证压缩包摘要。--require-amd 可限制为 AMD 设备，仍须核对 actual_gpu 中的名称与 UUID。指定设备索引从 0 开始。每次只运行一个实例，关闭外部采样器及强制验证层。

* verify 验证运行包、历史数据和本地构建，准备隔离目录，不调用 GPU。
* quick 对 PGS 的 8 个 FEM 体和 5 万体缓存 Direct 读取各测一轮，共 4 个进程，不推断统计显著性。
* full 按原 RTX 记录的四组参数执行 20 个场景，共 344 个进程。每项 8 轮，Direct 组 12 轮。每轮前后次序交替。另有一次设备探测，使用对照版本运行一个刚体帧，探测不参与计时。

## 构建身份与范围

每组进程在全新目录下运行。对照名称为 preview-89cc79b 或 m210。本地名称固定为 local- 加四个 DLL 所有文件名和内容散列计算出的摘要前缀。summary.json 的 local_build 记录完整标识、路径、工具集、各 DLL 的 SHA-256 及是否恰与对照相同。它标识实际二进制，不能代替源代码版本。请同时保存源码改动、构建参数和驱动版本。

对照和本地进程一律复制 performance 包内 candidate 目录的 RigidBench、FluidBench、FemBench、DirectBench、MixedBench、AnimationBench 和 Animation.spv。两边只更换 PhysX、PhysXCommon、PhysXCooking、PhysXFoundation 四个 DLL。因而 M210 测试使用的是 M210 运行库与 89cc79b 客户端的组合，不能当作 M210 原始整包复测。此方法适用于维持预发布客户端 ABI 的内部优化。更改公开 ABI、头文件内联行为或静态扩展的代码需要另行编译对应客户端验证。

工具要求四个 DLL 与重建结束时的散列一致。若 Rebuild.ps1 使用了 -Device，还会核对第二轮回归暂存清单。缺少 native_dll_sha256 的旧构建请使用配套 Rebuild.ps1 在新目录重建。不要替换构建目录中的文件。建议正式数据使用同一块 GPU 额外复测过的构建。

## 输出和退出状态

同名 zip 包含 summary.json、各轮原始日志、result.json、历史数据、构建证据、命令、退出码与 result-sha256.json。完整测试的 *-paired.log 来自原始 Assess.py。运行库和客户端保留在本地 runtime 子目录，不进入回传包。回传前注意本地路径和设备 UUID。

|退出码|含义|
|---:|---|
|0|所选步骤成功，输入回归记录没有失败。verify 不代表已计时。|
|10|本地构建原始回归非零。本次所选测量步骤已完成，必须复核原始失败。该码未判断是否属于既有差异。|
|11|原回归成功，但发现末态字段变化或计时设备与回归设备不同。|
|12|至少一项计时、数据核对或统计失败。|
|13|输入、历史、构建、设备探测或完整性检查失败，或运行被中断。|

严格判定见 strict 和随附原始记录。若已有严格失败又出现末态差异，仍返回 10，并在 state_differences 中保留变化。检查 timing_complete、same_device_as_strict 和 changed_state_by_round；每个变化字段保留对照与本地原值。末态摘要相同不足以证明轨迹一致。不得把新差异直接归因于舍入误差。

仅使用同机配对结果评价性能。paired.mean_us.ratio 是本地构建除以对照的帧时比，lo、hi 为区间。observed_local_over_control 是各自帧均中位数之比，两种统计量可不同。descriptive_only 是相对旧 RTX 设备的描述性时间比，不能据此判断跨机器优化收益。已知失败、数据缺口和数值差异应先查明，再考虑合入。
