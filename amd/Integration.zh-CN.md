# 用本机新构建复测集成版

先核对 [AMD 设备与离线准备](README.zh-CN.md)。发布的预览程序、M210 和 CUDA 参考都保持原样。本页的本地构建使用当前源码。复测无需 CUDA 或联网。脚本的目标平台为 Windows x64。

## 1. 重建并保留严格判定

在仓库根目录运行。以下示例把六个附件放在相邻的 assets 目录下，使用有足够空间的新工作目录，参数按实际设备替换。若手工下载到了仓库内的 assets 目录，请将首行改为 `$assets=(Resolve-Path ./assets).Path`。使用 [Rebuild.ps1](Rebuild.zh-CN.md) 需要 PowerShell 7、x64 MSVC、CMake、Ninja、Vulkan SDK、Khronos 验证层和 Python 3.10+。

```powershell
$assets=(Resolve-Path ../assets).Path
$work='D:\vk-tests'
$gpu=0
python -IB amd/RunAMD.py --assets $assets --mode verify --out "$work/verify"
if ($LASTEXITCODE) { throw 'Archive verification failed' }
python -IB amd/RunAMD.py --assets $assets --mode inventory --out "$work/gpu" --device $gpu
if ($LASTEXITCODE) { throw 'Inventory failed' }
$identity=(Get-Content -Raw -LiteralPath "$work/gpu/summary.json" | ConvertFrom-Json).actual_gpu
if ($identity -notmatch '\buuid=([0-9a-fA-F]{32})\b') { throw 'Missing device UUID' }
$expected=$Matches[1]
$identity
```

先核对 inventory 的 GPU 名称、厂商、设备号和 UUID。多显卡机器如需换卡，改用新的输出目录再探测。以下命令沿用同一 PowerShell 会话。

```powershell
pwsh -NoProfile -File amd/Rebuild.ps1 -OfflineReference "$work/verify" -OutputRoot "$work/build" -Device $gpu
$strictCode=$LASTEXITCODE
$buildInfo=Get-Content -LiteralPath "$work/build/rebuild.json" -Raw -ErrorAction Stop | ConvertFrom-Json
if (-not $buildInfo.complete -or $buildInfo.errors -or $strictCode -notin 0,1 -or
    $buildInfo.exit -ne $strictCode -or $null -eq $buildInfo.device_regression_passed) {
    throw 'Native build or device replay incomplete'
}
"Strict exit $strictCode"
```

重建保留原有默认设备测试，指定 `-Device` 后还会额外重放一次。只有完整重建才能进入后续配对。若严格判定非零，先检查 `build/rebuild.json` 的完整性、第一项变化及验证标志，保留全部原始退出码。参考 [RTX 复核](../data/Integration/README.zh-CN.md)。

## 2. 新增专项

在已启用 x64 MSVC 的 PowerShell 7 开发者终端中调用。当前 `-Build` 需要保留中间产物的完整 Ninja 构建目录。粒子测试使用 `run/vk/vulkan` 的着色器，布料测试还链接 `run/vk/sdk_source_bin` 下的私有目标文件。只安装 SDK 或复制 DLL 无法编译这些专项。脚本按顺序编译并执行，要求各项实际 GPU 一致。前面的严格测试不会改判。

```powershell
pwsh -NoProfile -File amd/RunIntegration.ps1 -Build "$work/build" -Output "$work/special" -Device $gpu
if ($LASTEXITCODE) { throw 'Review the special test logs' }
```

* [RunIntegration.ps1](RunIntegration.ps1) 覆盖粒子邻居、密度、投影与法线，布料排序与分组接触，外部分配及失败回收，场景读取、批处理、复用、时间线、并发材质注册、计算区间和 Direct CCD。使用同步验证，日志单独保存。计算队列若没有有效时间戳位，检查日志中的跳过提示。
* 可追加 `-Baseline` 指向同机重建的合并前主分支 `5e8eeb24` 构建根目录或其 `run/vk`。这会用同一 Direct 客户端在两版 DLL 上复跑 CCD 并逐字比较。该参数只控制 CCD。旧版中文系统如遇 Ninja 依赖跟踪问题，可在该次构建前将独立终端的代码页改为 65001。
* 专项启动前会记录四个 DLL 的散列。标准重建目录还会逐个核对 `rebuild.json`，保留严格退出码。直接传入未附重建记录的 Ninja 目录时，重建记录散列和严格退出码为空。返回包的 `comparison` 取值为 `single`（未提供基准）、`same-core`（同一核心 DLL 的重复性检查）或 `different-core`（核心 DLL 散列不同）。构建时间和调试路径也会影响散列，不能仅凭散列不同证明源码版本不同。专项通过不会覆盖原生严格回归的失败。
* `special.zip` 包含各分项日志、输出表、原始轨迹及 `summary.json`。任一客户端退出非零、GPU 不一致、缺少设备信息或出现验证诊断都会令总脚本失败。日志中的原始设备标识和本机路径只供本地归因，公开前先处理隐私。
* 查看 `steps.Intervals.timestamp_wrap_skipped`。值为 true 时该队列没有有效时间戳位，环形覆盖部分没有执行。有 CCD 对照时，`steps.Ccd.runtimes` 分别记录当前和基准的 DLL、实际设备、196 条有序样本及 51,744 字节原始轨迹的散列。
* 设备不支持时间线信号量时，独立时间线客户端输出 `SKIP timeline semaphores unavailable` 并返回 77。这会导致专项汇总非零。保留这项能力缺口，不计为时间线通过。

## 3. 计时和留出负载

关闭强制验证层和其他 GPU 负载，分开执行以下命令。按 [20 项测试流程](MeasureBuild.zh-CN.md) 交替运行预览和本地构建。19 项留出组使用 [CompareHoldouts.py](CompareHoldouts.py) 和冻结的额外附件。它先检查归档 SHA-256、内部清单、重建所用的原始参考和本地 DLL，再建立独立的两套运行目录。两侧用同一份预览客户端和着色器。只有 SDK 的四个 DLL 不同。

```powershell
$codes=[ordered]@{}
python -IB amd/MeasureBuild.py --verified "$work/verify" --build "$work/build" --mode full --device $gpu --expect-uuid $expected --out "$work/main20"
$codes.main20=$LASTEXITCODE
if ($codes.main20 -notin 0,10,11) { throw 'Incomplete main20' }
python -IB amd/CompareHoldouts.py --assets $assets --build "$work/build" --mode check --device $gpu --expect-uuid $expected --out "$work/check19"
$codes.check19=$LASTEXITCODE
if ($codes.check19 -notin 0,10,11) { throw 'Incomplete check19' }
python -IB amd/CompareHoldouts.py --assets $assets --build "$work/build" --mode time --device $gpu --expect-uuid $expected --out "$work/time19"
$codes.time19=$LASTEXITCODE
$codes
if ($codes.time19 -notin 0,10,11) { throw 'Incomplete time19' }
if ($codes.Values -ne 0) { Write-Warning 'Retain all nonzero decisions and inspect each summary.json' }
```

可先用 `--mode verify` 只暂存、校验。GPU 模式可加 `--require-amd` 和 `--expect-uuid` 后接 32 位十六进制 UUID。按 `--groups steady54 rigid47 mixed48 flow52 sdf47` 选择部分组，未选的组不计覆盖。检查与计时均采用原计时负载的预热和帧数。检查运行 1 轮，计时按历史计划每项 6 轮，并反转相邻轮的版本顺序。

* `steady54`、`rigid47`、`mixed48` 检查每帧签名和末态。这里的 mixed48 指刚体布局，不能代替刚体、布料、粒子、软体混合求解测试。
* `flow52` 核验双柱交叉近邻、槽底接触条件、越界与末态签名，`sdf47` 核验几何标记和运动状态，检查模式还对照接触帧和末段接触计数。这两套客户端没有逐帧 FRAME47 输出。
* 结果 ZIP 包含原始日志、严格判定、比较摘要和文件散列。`summary.json` 中的 `differences` 和 `same_device_as_strict` 需独立检查。19 项工具退出 0 表示完整且未发现所查差异。10 保留本地重建的非零判定，可能同时存在其他待复核的末态或设备差异。11 表示严格结果为零但发现待复核差异。12 表示至少一组未完成，13 表示准备或运行环境失败。缺失数据不能按通过处理。

## 4. 核对回传包

在装有 Python 3.10 或更新版本的机器上从本版完整源码目录执行。工具检查结果文件、运行表、设备和退出状态，保持原始非零结论。

* 本地 `MeasureBuild` 的 quick 和 full 包核验发布清单、四个 DLL、每个实际命令、版本顺序、计时进程、严格结果及末态变化。完整模式另核对 20 项成对统计。留出包从日志重新解析帧时、末态、逐帧签名或接触统计，再和归档内的差异表核对。原始重建非零时仍需看 `state_differences`、`holdout_differences` 和 `same_device_as_strict`。
* 多轮测量核对均值、P50、P95、P99 的逐对数据、区间和判定。针对不同 Python 版本的数学库舍入，本地帧时的派生标准差允许相邻可表示值，配对的对数和指数运算结果使用相对误差 1e−12。原始样本、物理判定和验收容差不变。
* 专项包按每个 CCD 运行库分别核验日志与二进制，时间戳覆盖单独报告。

`--mode verify` 只校验测试包。回传复核要求实际校验命令、成功日志和固定参考一致，输出 `gpu_tested=false`。独立专项包中的 `strict_exit` 保留对应重建的结果。返回 2 表示证据缺失或不一致，不能当作物理验收通过。归档内散列用于检测记录缺损，无法认证档案来源。转交时另行核对整包散列。原始日志含本机目录和设备标识，按需限定转交范围。

```powershell
python -IB amd/TestVerifyResult.py
if ($LASTEXITCODE) { throw 'Verifier tests failed' }
$returns=[ordered]@{}
foreach ($name in 'verify','gpu','special','main20','check19','time19') {
    python -IB amd/VerifyResult.py "$work/$name.zip"
    $returns[$name]=$LASTEXITCODE
}
$returns
if ($returns.Values -ne 0) { throw 'Inspect each nonzero verification or original decision' }
```

## 5. 反馈

保留设备清单、驱动、源码提交、工具链、`rebuild.json`、原生运行日志和上述 ZIP。定位问题先比较同机、同版、同输入的重复结果，再比前后版本。跨机器的 RTX 历史时间仅供定位规模。用 [Study.py](../data/Integration/Study.py) 和 [QueryHistory.py](../data/Integration/history/QueryHistory.py) 可直接离线复算本次 RTX 帧时区间和旧实验，均无需执行 GPU 任务。
