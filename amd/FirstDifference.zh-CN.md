# AMD 调试附录 · 定位粒子轨迹首差

适用于 89cc79b 预发布包的 particle-scene-v4.trace。它记录公开粒子客户端的输出。下文的“首差”指文件顺序中首个不同的 32 位字。它能帮助缩小排查范围，不能直接证明哪个 GPU 内核最早计算错误。这里没有 AMD 的实测结果。

## 先看是哪一次运行失败

|入口|实际记录|首差位置|
|---|---|---|
|[RunAMD.py](RunAMD.py) 的 validation 或 full|指定物理设备，调用包内原始 Validate.py|原始 results-*/result.json 的 first_particle_difference。正常汇总时也在 summary.json 的 validation.first_particle_difference。|
|[Rebuild.ps1](Rebuild.ps1) 第一轮|原始 Run-Windows.ps1 在 SDK 默认 GPU 上编译和执行|只比较文件散列。如果报 Public particle scene traces differ，保留 run/vk/particle-scene-v4.trace，用下方工具单独解析。|
|Rebuild.ps1 指定 -Device 的追加轮|第一轮完整后运行本地暂存的原始 Validate.py|查看 rebuild.json 中 device_result 指向的 local/results-*/result.json。首差在该文件内，rebuild.json 本身没有此字段。|

发行包和本地修改版是两次独立运行。指定同一台机器上的设备索引，也要对照实际 GPU 的 UUID、名称、驱动、程序版本和输入散列。不能用发行包的结果补齐未完成的本地构建。

## 1. 无 CUDA 复现发行包

按[离线说明](README.zh-CN.md)准备仓库、三个压缩包和下载清单。完整验证需要 Khronos 验证层。在仓库根目录使用 PowerShell，把下列 0 替换成目标 Vulkan 设备索引。核对实际名称为 RX 9070 XT，--require-amd 只能限制厂商。

    python -IB amd/RunAMD.py --assets D:\packages --mode verify --out D:\verify01
    if ($LASTEXITCODE) { throw 'Package verification failed' }
    python -IB amd/RunAMD.py --assets D:\packages --mode validation --device 0 --require-amd --out D:\amd01
    $strictExit = $LASTEXITCODE
    $report = Get-Content -Raw -LiteralPath D:\amd01\summary.json | ConvertFrom-Json
    $strictExit
    $report.actual_gpu
    $report.errors
    $report.validation | ConvertTo-Json -Depth 12

verify、inventory、quick、performance 均不执行这项完整轨迹对比。validation 和 full 使用 CUDA 冻结参考文件，无需安装 CUDA 或访问公网。需要检查原始记录时，请选中此次运行唯一的 results-* 目录，不按时间猜测。

    $runs = @(Get-ChildItem -LiteralPath D:\amd01\runtime\validation -Filter 'results-*' -Directory)
    if ($runs.Count -ne 1) { throw 'Expected exactly one stock result directory' }
    $dir = $runs[0].FullName
    $raw = Get-Content -Raw -LiteralPath "$dir\result.json" | ConvertFrom-Json
    $raw.steps.particle_client | ConvertTo-Json -Depth 8
    $raw.first_particle_difference | ConvertTo-Json -Depth 8

若没有 result.json 或没有这个字段，先查 summary.json 的 errors、strict.log、particle_client.log、退出码、missing_output、validation_markers 和实际文件长度。没有首差字段并不能证明测试已完整执行。缺失或长度异常时可能仅有 invalid_size 与 expected_bytes，不能据此推断具体帧或粒子。保留原始输出和同名 zip，后续重试用全新目录。

## 2. 解析修改源码后的首差

[运行脚本](../physx/tests/vulkan/Run-Windows.ps1#L444)检查粒子客户端进程、验证标记与大小后，才把临时输出移为正式轨迹。[逐字节检查](../physx/tests/vulkan/Run-Windows.ps1#L1589)发现散列不同即抛出异常。此时 compare、particles、resources、tgs 可能尚未执行。[重建入口](Rebuild.ps1#L158)保持不完整状态，-Device 无法把第一轮改为指定设备，也不能通过追加轮补救。完整回归前 [MeasureBuild.py](MeasureBuild.py#L61) 会拒绝采样。

对已存在的正式轨迹运行 [FirstDifference.py](FirstDifference.py)。只依赖 Python 3.10 以上和可信仓库，CPU 只读解析二进制数据，不调用 SDK 或 GPU。--reference 可指向 verify 输出根目录、已核验的 ref 目录或该 CUDA 文件。--trace 必须明确指定需要诊断的 Vulkan 输出。

    python -IB amd/FirstDifference.py --reference D:\verify01 --trace D:\rebuild01\run\vk\particle-scene-v4.trace --out D:\rebuild01\first-difference.json
    $traceExit = $LASTEXITCODE

也可用上一节的 $dir 复核发行包原始结果。

    python -IB amd/FirstDifference.py --reference D:\verify01 --trace "$dir\particle-scene-v4.trace"

工具核对 [data/references.json](../data/references.json) 和 7,324,400 字节冻结参考的 SHA-256，并核对仓库 [Validate.py](../physx/tests/vulkan/Validate.py#L550) 的预发布版本，兼容 LF 与 CRLF。若当前工作树修改了验证脚本，可用 --repo 指向另一份可信、未改动的预发布源码根目录。--out 只创建新文件。工具返回 0 仅表示两条轨迹完全相同，1 表示内容不同，2 表示输入、长度、解码器或输出文件错误。此退出码与原验证进程相互独立。

## 3. 对照字段继续追踪

* 原解码器按 [客户端写出顺序](../physx/tests/vulkan/InstalledClient/main.cpp#L198)解释数据。普通段先写 free 和 pairs 的 PGS、TGS 各 8 帧，再写 sparse fluid 和 dense fluid 的 PGS、TGS 各 32 帧。每帧 1,024 个粒子，位置与逆质量、速度、相位共 36,864 字节。帧号从 1 开始，粒子下标从 0 开始。
* [回调段](../physx/tests/vulkan/InstalledClient/ParticleCallbacks.h#L148)从字节 5,898,240 开始。结合 callback_word、stage、field、particle、component 或 neighbor 核对 begin、advance、post_solve 的数据及排序映射。空帧和第一帧 begin 的记录布局不同。
* [弥散粒子段](../physx/tests/vulkan/InstalledClient/ParticleDiffuse.h#L102)从字节 7,009,440 开始。diffuse_word 是段内字序号，sorted_slot 是排序后的记录槽位，不能当作跨帧粒子 ID。解码器用冻结参考的计数划分记录。
* cuda 和 vulkan 保留原始十六进制字。相位、索引、计数应按整数解释。first_byte 是文件中首个不同字节的零基偏移，word_byte_offset 是向下对齐的 4 字节偏移，word_index 是全文件的字序号。先比对相应场景上一帧和本帧各阶段的同一数据，随后排查上传、排序、邻域、求解和回写。未定位原因前不要把差异直接归因于浮点舍入。

## 自测与完成条件

    python -IB amd/FirstDifference.py --reference D:\verify01 --self-test

自测使用冻结参考的内存副本，覆盖相同数据、截断、第一帧位置、稠密流体速度、回调头与弥散计数共六项。开发侧已通过这六项，并核对 RTX 3070 Laptop 上留存的一条 89cc79b 轨迹与冻结参考逐字节相同。该结论仅涉及这条轨迹。自测不会写回参考文件，也不运行仿真。

保存 run.log、run.exit.txt、rebuild.json、原始轨迹、诊断 JSON 及出现问题的版本信息。不能替换参考、截断比较、改写原判定或手工补造缺失步骤。定位并修复原因后，在新目录重跑完整 179 步，核对设备、日志、验证标记和所有原始退出码。首差消失不等于其他严格 CUDA 对照失败已解决。
