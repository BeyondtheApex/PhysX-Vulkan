# 布料高度场独立取证包

用于核实 `Surface height full` 单三角形测试。**原版比较仍为 FAILED**。[复核报告](Review.zh-CN.md) 分开说明首超与峰值，原始参考、单项控制、联合控制和历史 Vulkan 文件可逐字段检查。没有打包任何 CUDA 程序、驱动或本机可执行文件。独立客户端已用 89cc79b 预览 SDK 在 RTX 3070 Laptop 上编译运行。AMD、Intel 结果待测。

evidence/preview.fp32 为本次独立采集的原始 90,112 个数值。带 --vulkan 复核其他显卡时，separate_capture.vs_preview 表示相对该机同一预览版的变化，vs_history 是与更早 Vulkan 档案的比较。严格返回码仍由 vs_stock 的原始 CUDA 对照决定。

## 一、只读重算

进入本目录，用 Python 3.10 或以上版本的标准库。无需网络、GPU、编译器或 CUDA。

```powershell
python -IB Replay.py
$LASTEXITCODE
```

结果可对照 [Archive.json](Archive.json)。默认命令返回 0 表示档案完整、能够重算，检查 `history_vs_references.stock.passed` 可见原始比较仍为 false。外部参考可指定解压验证包中的 ref 目录或单个 surface-height-v1.ref。其 SHA-256 必须与 M210 收录的原始 CUDA 参考相同。以下假定当前目录外的 verify01 已由仓库 amd/RunAMD.py 的 verify 模式生成。

```powershell
$run = (Resolve-Path ..\verify01\runtime).Path
python -IB Replay.py --ref "$run\validation\ref"
python -IB Replay.py --ref "$run\validation\ref" --vulkan evidence/history.fp32
$LASTEXITCODE
```

最后一条用历史 Vulkan 文件演示外部输入，预期退出 7。提供 --vulkan 时，0 表示该文件的原版数值比较通过，7 表示严格数值比较失败，文件无效、散列不符或脚本异常也返回非零。先看 `separate_capture.vs_stock`，再看 `vs_history`。位级不同、绝对差超限、精确字段错误、最大差及其位置分别输出。外部文件不携带执行环境或设备身份，请同时保留采集日志。

## 二、在 AMD 或其他 Vulkan GPU 上获取逐帧状态

Windows x64 需要本地 VS 2022 x64 C++ 编译器与 Windows SDK、Vulkan 驱动、Vulkan SDK 和 Khronos 验证层，推荐 MSVC 14.44。在能调用 cl.exe、已设置 VULKAN_SDK 的 x64 开发者 PowerShell 中执行。使用已由仓库 amd/RunAMD.py 校验并解压的 89cc79b 预览 SDK 和验证包。无需 CUDA、CMake、联网或重建 PhysX。--device 接受 Vulkan 物理设备索引，请按本机选择。

```powershell
$run = (Resolve-Path ..\verify01\runtime).Path
python -IB Capture.py --sdk "$run\sdk" --ref "$run\validation\ref" --device 0 --out ..\height01
$LASTEXITCODE
python -IB Replay.py --ref "$run\validation\ref" --vulkan ..\height01\actual.fp32
$LASTEXITCODE
```

* --out 必须是包外、SDK 之外的新目录。Capture.py 检查预览 SDK 的 manifest.json 固定摘要、头文件、链接库、四个 DLL 和选定参考，随后在独立目录编译、加载本版 SDK。--ref 省略时使用包内原始参考。仓库的完整发布校验仍需单独执行。
* 保存 build.log、capture.log、两个 .exit.txt、result.json 和 actual.fp32。capture.log 记录设备名称、UUID、厂商、驱动和 API，result.json 记录设备索引、程序和 DLL 散列以及完整文件的对照结果。异常中止可能只有部分文件。对外分享时先检查编译器日志的本机路径。
* 采集程序保持原始容差、精确字段、生命周期和状态检查。正常完成时 0 为本项通过，7 为严格超差。客户端 2、4、5、6 分别表示参数、基础库、上下文、接口或资源验证等失败。包装脚本也会对构建失败、验证层错误、记录不完整或判定矛盾返回非零，原生退出码另存。失败时不要覆盖记录。只有完整文件可复算，不能用后续 Replay 结果覆盖原生错误。
* 采集程序使用与原测试相同的场景设置、模拟、下载、比较和清理，增加在比较前保存 actual 数组的操作。它单独执行 capture 34，未复现完整 particles 程序此前产生的设备和缓存历史，不替代 179 项完整回归。新增主机文件输出也不用于计时。

## 三、字段、来源与可复核范围

归档均来自既有 RTX 3070 Laptop 项目记录。历史输出和独立诊断仅代表各自采集时的版本。[Hashes.json](Hashes.json) 固定 evidence 和 fixture 的内容，文本换行按 LF 归一，二进制逐字节计算。应从同一可信仓库提交获取脚本和清单。

* 官方 SDK 提交 4f5f47733d72bc0966af6b1e469eb76acbae7d69，M210 f776ebeb0183a3f36ca3ec36cd8d4d9a29a772b3。stock.fp32 来自 M210 的 surface-height-v1.ref，经核对与原始 stock、预览验证包和仓库 data/references.json 相同。该文件是 CUDA 参考，不表示 M210 Vulkan 的运行输出。
* history.fp32 来自历史布料地形诊断的 plain/tag-34.bin。vertex.fp32、height.fp32、both.fp32 分别来自独立 CUDA 诊断 control、hfFloat、hfBoth 的 surface-height-v1.ref。vertex 只在裁剪点精确等于三角形顶点时直接使用单位权重。height 只将布料高度场计数和写入使用的 miny、maxy 形参从 PxU32 改为 PxReal。both 使用这两个诊断对象。原始参考未作修改，诊断记录不能充当官方实现。
* cuda-4.fp32 与 cuda-16.fp32 来自独立接触探针 trace/34-4.bin 与 trace/34-16.bin，各为一个模式 704 个 FP32。脚本核对它们与 stock 中的对应切片逐字节相同。四个文本文件取自相同模式编号的 CUDA 和 Vulkan 历史接触记录，文件名末尾为帧号，首行是行数。只比较两侧共同的 4 个位置、4 个法线相关及 3 个重心权重分量，忽略前导编号和语义不同的末项，按打印值做含重复行的多重集差。该证据不包含完整候选对、逐轮求解或精确时间顺序。
* fixture 下包含 89cc79b 仓库 physx/tests/vulkan 的 SurfacePinCases.h、SurfaceTerrainCases.h、CookPrism.h、SDFCook.h、RegressionDevice.h 和从 SurfacePinRegression.h 提取的 surfacePinScenes。SurfaceHeight.h 仅为此函数增加输出流形参及逐帧写入，Capture.cpp 提供独立入口。许可见 [PhysX](LICENSE-PhysX.md) 和[仓库](LICENSE-Repository.md)。
* 完整轨迹是无头小端 FP32，128 个模式 × 16 帧 × 44 个标量，共 360,448 字节。模式优先、帧次之。字段 0–11 为三个位置和逆质量四元组，12–23 为速度四元组，24–35 为静止位置四元组，36–41 为世界包围盒最小与最大坐标，42 为唤醒计时，43 为休眠标记。字节偏移是 4 × ((模式 × 16 + 帧) × 44 + 字段)。遵循原客户端对 FP32 差值的舍入，绝对差严格大于 1e−5f 记超差。所有四元组的 w、静止位置和休眠标记要求数值精确相等。非有限值直接报错。
