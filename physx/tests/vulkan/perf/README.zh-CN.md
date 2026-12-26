# PhysX Vulkan 性能和正确性复测

## Windows x64 离线流程

准备同一提交的 performance.zip 和 validation.zip、独立取得的 SHA256SUMS.txt、Python 3.10+、VC x64 运行库、支持 Vulkan 的显卡驱动及 Khronos 验证层（含同步验证）。正确性和 check 的验证层必须可用。无需 CUDA、联网、编译、Nsight 或管理员权限。先用 Get-FileHash 核对两个压缩包，再分别解压到同级的 performance 和 verify 空目录。不要混放 DLL。为未压缩的参考、运行轨迹和打包结果保留至少 10 GB 可用空间。

进入 performance 目录，在 PowerShell 执行以下命令。Python 指本机已安装的解释器。可写的工作目录也可选在其他盘。

```powershell
python -IB Run.py --verify-only
python -IB ../verify/Validate.py --verify-only
python -IB Campaign.py --device 0 --validation ../verify
```

最后一条自动串行执行完整验证、计时、诊断、同步检查、长跑、关节访问、历史比较和打包。等待进程退出，长时间停留在 particles 可以是正常情况。目录名 campaign-日期-时间，每次新建。同名 zip 是回传件，含 validation 子目录的原始输出与 performance 子目录的日志、设备、命令、历史数据、计时及比较。保留 zip 和两个包的哈希。若校验失败则停止并检查包来源，不重新生成清单。运行中断时保留已有文件，换新目录重跑。

* --device 指 Vulkan 枚举序号，可省略让 SDK 选择。可先从 verify 执行 `bin\resources.exe --device 0`，核对 Regression GPU 的 name、vendor、device、driver、api、uuid，再选序号。一次运行始终使用同一物理设备。切换驱动后重新核实。CUDA 场景在开发机使用原版默认设备，序号不与 Vulkan 混用。
* 完整命令返回非零时查看 status.json、validation/result.json、strict-delta.json、strict-field-*.log、Comparison.zh-CN.md、states.tsv 和各组 result.json。即使验证报告已知差异，仍执行其他组。校验损坏、验证器未产生唯一结果等情况会中止。不要用空白项、退出 1 或已知差异推断通过。CUDA 严格比较预期有历史失败，新增失败、字段计数变化、设备不一致、VUID、同步危险、截断、非有限值均应逐项调查。strict-delta 对比本次 NVIDIA 冻结运行的失败集合和三份聚合计数，不能替代原始容差判断。长跑用同包 CUDA 轨迹和原始 32 帧参考，字段定义见源码 FemLong.zh-CN.md。
* 仅初筛可用 `python -IB Campaign.py --device 0 --groups quick access`。仅完整性能可省略 --validation。完整组名是 quick、core、large、particles、post、geometry、mixed、diagnostic、check、edges、endurance、field 和 access。不要用子集替代完整复测。一次只运行一个采样进程，固定供电和电源策略，暂停后台 GPU 作业，避免录屏、强制层、调试器及其他工具干扰。开发机可用 --monitor 记录 nvidia-smi 启停快照，不锁频，不作为逐帧利用率。
* 单项示例为 `python -IB Run.py --device 0 --backends m210 candidate --cases stack:10000 fluid:100000:tgs --rounds 4 --warmup 12 --frames 120`。可用 --mode diag、--mode check 分开采集。--timeout 是每进程秒数，默认 600。规模和场景必须符合各客户端约束，使用 Campaign.py 的 PLAN 可重复本轮参数。Run.py 也会写出单项 zip。缺少数据的组合不计算比值。性能包不包含官方 CUDA 二进制。历史相对值以均值之比表示，历史设备和本机可能不同，请优先对照本机 M210。不要据此推断其他厂商的收益。

## 可选的 GPU 动画矩阵测试

在已校验的性能包中检查所选后端目录是否同时包含 `AnimationBench.exe` 和 `Animation.spv`。两者齐备的后端可单独执行以下测项。旧包和原有 Campaign 分组不依赖这两个文件。原有 `--suite animation` 仍覆盖多类动画物理场景，新增的 `--suite render` 专测物理到渲染矩阵的链路。

```powershell
python -IB Run.py --device 0 --backends candidate --suite render --rounds 4 --warmup 8 --frames 64
python -IB Run.py --device 0 --backends candidate --cases animation:1000:tgs --mode check --rounds 1 --warmup 3 --frames 12
python -IB Run.py --device 0 --backends candidate --suite render-stack --rounds 4 --warmup 8 --frames 64
python -IB Run.py --device 0 --backends candidate --cases animstack:1000 --mode check --rounds 1 --warmup 3 --frames 12
```

每帧推进 1/64 秒。1 到 50000 个刚体按网格排列，匀速平移并交替正反自转。场景无重力、阻尼和接触，用于独立测量运动状态消费。先同步完成 simulate 和 fetchResults，再按逆序 GPU 索引异步读取全局位姿，在同设备的应用缓冲区生成逐实例、行主序的 3×4 世界矩阵。Vulkan 通过二进制信号量衔接应用计算，使用围栏确认槽位可复用。CUDA 通过事件和计算流衔接。最多三个消费槽，实际重叠取决于后端的场景同步。这里没有绘制图像或测量图形队列。

每批上限 64 帧，输出区上限 64 MiB，预热与采样分批。每批末帧计入所有未完成的消费等待，单帧耗时体现提交和必要等待，不能当作每个实例的显示延迟。批量回读和 CPU 校验在计时外，process_s 包含校验开销。客户端检查每个请求的返回值与设备完成、Vulkan 请求状态和所有矩阵。平移分量按二进制步长精确检查顺序，旋转分量对照解析轨迹，最大绝对误差上限 0.0002。STATE 的 checked_requests 和 checked_matrices 含预热。诊断模式的 SDK GPU 计数不覆盖应用命令和缓冲区。

另有 `animstack` 接触场景，使用同一条异步消费链和批量校验机制。单项写作 `--cases animstack:10000:tgs`，整组为 `--suite render-stack`。几何、地板、材料、惯量、1/60 秒时间步和重力与 RigidBench 的 stack 一致。每列最多 10 个单位立方体，列间距 1.25 米。首次 Direct 请求前另推进一步获取 GPU 索引，故 steps 为预热加采样再加 1。比较末帧时应给普通 stack 多设 1 帧预热。Direct GPU 场景会在 ScFiltering.cpp 中屏蔽接触通知，因此采用位置检查评估地面支撑。

对 animstack 的所有回读帧逐矩阵检查有限值、旋转矩阵各行的单位长度平方与正交性、行列式与 1 的偏差，后二类最大绝对误差均不得超过 0.0002。首个消费帧按逆序索引检查每个中心距初始位置小于 0.5 米，每帧要求所有箱体中心高于地板。末帧统计 minY、maxY 和 sumY，全部消费帧统计 lowestY、highestY、max_orth_error 和 max_det_error。中心高度检查只能检出明显坠落，无法证明无局部穿透。首个消费帧对应物理第 2 步，以高度 0.5 米、初速零、重力加速度 9.81 m/s² 的连续自由落体预测为对照。每个底层箱体中心须高出预测至少 1 毫米，最小高度差以 min_support_m 记录。这是支撑效果的间接证据，无法替代逐接触冲量检查。

从源码构建时，给下文的 `Build.ps1` 增加 `-Animation`，或使用 `BuildAnimation.ps1` 指定同样的 `-Build`、新目录 `-Output` 及可选 `-Sdk` 单独构建。CUDA 对照另加 `-Cuda` 并设置 CUDA_PATH，生成同目录的 `Animation.ptx`。开发机可用 `--root` 指向各后端目录的上一级并显式指定 `--backends cuda m216 candidate`。离线包仅收录完整的 Vulkan 客户端及其着色器，两者均校验哈希。

## 追加的水槽检查

完整离线流程还会运行 wall，也可以单独执行 `python -IB Campaign.py --device 0 --groups wall`。这项追加检查对任何一帧粒子中心穿入内壁都返回失败。查看 wall-comparison.json、每帧 WALL 和前五个越界粒子的 POINT 记录。帧号从 0 起。outer 计数按中心越过 0.5 米厚壁的外边界计算。逐帧读回会影响调度，不能混入计时。

额外 Nsight 采集的第 128 帧在三端都触发了原始末帧检查。用 `python -IB Run.py --cases fluid:100000 --backends m210 candidate --warmup 0 --frames 128 --rounds 1 --device 0` 复现。保留此失败。千帧诊断显示两版 Vulkan 都有 30 帧发生短暂穿入，CUDA 有 31 帧。千帧结束时三端都已回到内壁范围内，末帧检查和逐帧检查的退出码有区别。

开发机使用 TraceFluid.ps1，逐一指定 -Build、-Sdk 和新的 -Output（官方端另加 -Cuda）。脚本仅向副本插入读回。三端输出放在本轮根下的 traces/cuda、traces/m210、traces/candidate，再单独运行 Run.py --root 本轮根/traces --out 本轮根/wall --cases fluid:100000 --mode diag --rounds 1 --warmup 0 --frames 1000 --backends cuda m210 candidate --device 0。Pack.py 另核对三份逐帧日志与探针程序，离线包自动使用严格的 wall 模式。

## 统计范围

每轮启动独立进程，按正反顺序交替。setup_us 为客户端起始至首次计时，first_us 为首帧，均受驱动现有缓存影响。process_s 包含装载、初始化和清理。FRAMES 仅列预热后的单帧微秒，均值、总体标准差、最近秩 P50/P95/P99 和 FPS 按进程计算，跨轮取各指标中位数，另列均值范围。短序列的 P99 可能就是最大值。任一轮失败会保留日志并取消该端汇总。access 复用原 SDK 测试，只报告其原生 P50/P95。

time 保留常规应用读写与必要完成点，关闭额外 GPU 计数。CPU 时间为 GetProcessTimes 的用户态和内核态之和跨线程累计，受系统时钟粒度限制可能为零，附进程周期数。diag 的 GPU 和围栏等待只覆盖内部同步 ComputePass，二者重叠。没有完整时间戳时留空。峰值字节仅为被跟踪的 Buffer，可同时属于设备和映射内存。check 另启用验证层、同步验证和场景检查。field 的规模表示原版模式号，逐帧读回用于轨迹。fine 使用独立细网格，CUDA 客户端没有此测项，另以 smooth 做三方标准网格对照。几何、粒子、刚体、耦合和后处理场景的语义见各 *Bench.cpp 和模块审计。状态摘要不能证明全部逐分量相等。

## 开发机复现

在工作区根目录保留官方 upstream/PhysX、engine、out/m210 和原始 refs。使用 PowerShell 7、x64 MSVC 14.44、CMake、Ninja、Vulkan SDK 和 Slang，采用 VULKAN.zh-CN.md 的工具链。生成官方库另需 CUDA 工具链。用新输出根，防止参考被覆盖。示例中 out/cuda 是已固定的官方 Release，out/m210/run/vk 是冻结 Vulkan Release，out/m210/engine/physx 为同版本头。全套回归编译并生成候选 bp.exe 后再构建基准。下列 Build 命令在已初始化的 x64 MSVC 环境执行。

```powershell
$t='engine/physx/tests/vulkan'
$p="$t/perf"
$r="$PWD/out/repro"
pwsh -NoProfile -File "$t/Run-Windows.ps1" -Workspace $PWD.Path -VulkanOnly -OfflineReference "$PWD/out/m210/refs" -OutputRoot "$r/run"
& "$p/Build.ps1" -Cuda -Build out/cuda -Output "$r/perf/cuda"
& "$p/Build.ps1" -Build out/m210/run/vk -Sdk out/m210/engine/physx -Output "$r/perf/m210"
& "$p/Build.ps1" -Build "$r/run/vk" -Output "$r/perf/candidate"
python -IB "$p/Campaign.py" --local "$r/perf" --out "$r/results" --device 0 --monitor
python -IB "$p/Audit.py" inventory
python -IB "$p/Audit.py" spirv --build "$r/run/vk"
python -IB "$p/CheckPostOrder.py"
```

保留 Run-Windows 的合并标准输出为 $r/run.log，实际进程退出码为 $r/exit.txt。`python -IB "$p/Audit.py" regression --build "$r/run/vk"` 输出保存为 $r/audit.json。输出使用 UTF-8。先检查 issues，再人工检查 log_changes、fem、严格失败与原始日志。Run-Windows 无 -VulkanOnly 也无 -OfflineReference 时会在指定的新根构建官方端并重采参考，请勿指向现有档案。

诊断时另用 `MakeProbe.py 新目录` 从 Git HEAD 导出副本，按 Run-Windows 的 Vulkan Release CMake 参数编译。仅在此副本启用 pipelineStatisticsQuery，使用支持该特性的自建设备。将候选基准客户端复制到独立 perf/probe，换成探针版四个 DLL 并核对所有 SPIR-V。`Profile.py 根/perf 新目录 --tools query dump` 采集批次时间戳、调用数和 Vulkan API Dump。`Profile.py 根/perf 另一新目录 --nsys nsys.exe的完整路径 --tools nsys` 导出 Vulkan SQLite。Trace.py 可离线复算 API Dump JSON 和 Nsight SQLite。命令统计包含进程预热前的资源建立和结束读回，映射分类仅描述 vkCmdCopyBuffer 两端的映射状态。队列间隙只表示相邻可见提交间的空档。保留原始文件，不能用插桩运行的耗时替代性能数据。

在干净且已验证的同一提交上，依次运行 MakeSdkKit.py、MakeValidationKit.py 和 `Pack.py 包名.zip --validation 验证包.zip --build 本轮根目录 --baseline out/m210/verify`。Pack 核对原始参考、两版 DLL、bp.exe、基准程序及日志摘要。新包必须重新解压校验，旧测量不可与新编译的二进制拼接。

## M217 显存驻留对照

带有动画客户端的完整 Campaign 自动加入 render、render-large、render-check 和 render-diag。含 DirectErrors.exe 的候选包还自动执行 transactions，覆盖 PGS 与 TGS 异步队列、非法输入、槽位重用和失败后恢复。可单独运行以下命令。

```powershell
python -IB Campaign.py --device 0 --groups render render-check transactions
```

在源码工作区按上文为各版本构建客户端时添加 -Animation。若要复现上一冻结版对照，在 perf/m216 单独放入以 M216 SDK 构建的同款客户端及原 M216 动态库。另用 Build.ps1 -Build "$r/run/vk" -Output "$r/errors" -Client DirectErrors 构建事务验证程序，把 DirectErrors.exe 放入候选目录。在测量前完成所有构建与哈希核对。

```powershell
python -IB "$p/Campaign.py" --local "$r/perf" --out "$r/results" --device 0 --monitor --with-m216
```

本地 --with-m216 只扩展计时组，另两种模式仍使用既有对照。离线包只带 M210 和候选的 Vulkan 程序，历史文件保留 CUDA、M216 的已有数据。不同 GPU 间的比值包含驱动、时钟和平台差异。animstack 的 changed_frames 统计相邻两次矩阵输出不完全相同的次数，first_upper_drop_m 是首个消费帧上层箱体相对起点的最大下落量。多层堆叠需核对这两项及末帧高度，排查恒定快照。它们不要求静止或已收敛物体持续运动。

## M218 配对计时与读回内存

`directcached` 与 `direct` 均完整读回反序排列的数据并检查状态和字节。计时包含状态检查，逐字节校验在计时外。前者只在 Vulkan 应用端优先选择兼容的 HOST_CACHED 可见一致性内存，找不到时沿用首个兼容类型。日志 Readback flags 中的 0x8 位表示实际命中。CUDA 保留原读回实现。这个选项衡量应用端内存策略，请分开报告 SDK、应用与设备内直接消费的结果。

```powershell
python -IB ./Run.py --root . --out ./pairs --cases stack:10000 solid:8 directcached:50000 --warmup 12 --frames 96 --rounds 8 --backends m210 candidate --device 0 --monitor
python -IB ./Assess.py ./pairs --base m210 --test candidate > ./pairs-ci.json
```

在解压后的性能包目录运行，结果目录需全新。本地三方测试可将 --root 指向包含各版客户端的目录，并把两行中的 m210 换成 cuda。工具检查原始日志哈希及计时模式，以每轮两个独立进程为一对，对帧均值之比取对数，报告几何均值与双侧 95% Student t 区间。单列计时值是各轮统计量的中位数。至少六对才给出判定。上界低于 0.95 判为更快，整个区间落在 0.95 至 1.05 判为等效，其余上界不超过 1.10 判为达标。下界超过 1.10 为较慢，跨越 1.10 为证据不足。区间按场景计算，不能代替跨场景的联合推断或正确性验证。
