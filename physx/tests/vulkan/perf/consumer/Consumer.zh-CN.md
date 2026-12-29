# Direct GPU 读姿态与批量消费的配对试验

本工具放在 `physx/tests/vulkan/perf/consumer`。构建脚本用 Git 将补丁应用到输出目录内的 AnimationBench.cpp 副本，保留原客户端和历史记录。若放在别处，构建显式传入 `-Sdk`，检查显式传入 `--perf`。无需 CUDA，Windows 使用 Git、MSVC x64 开发环境和 Vulkan SDK。客户端仅动态查询新导出，以便同一可执行文件也能加载较早的主分支 DLL。缺失新导出时批量模式报错退出。

## 两条提交路径

- `separate` 用 `PxGetVulkanRigidDynamicData` 将状态和姿态写入设备缓冲。每个槽位对应一个二进制信号量，消费者以计算阶段等待它，通过 `PxSubmitVulkan` 独立提交，并在消费完成后递增应用自己的 timeline。
- `batch` 通过 `PxReadVulkanSceneBatch` 将同一条预录制消费命令接到读取之后，一起提交。整批完成后信号同一条应用 timeline。两侧都用三槽、按槽延迟主机等待，批末排空，不使用二次 CPU 上传或帧内读回。两侧都创建相同的池、二进制信号量、时间线与传输栅栏。

原 `AnimationBench.cpp` 在传统模式用栅栏确认消费完成。此专项把两侧的消费完成通知统一成 timeline，以隔离提交拓扑的影响。正常 `animation` 和 `animstack` 每帧都执行完整 simulate、fetchResults、姿态读取和原 `Animation.slang` 矩阵生成。倒序索引、输入、每个状态字、逐矩阵数值检查、批次上限、预热和正式帧排空保持原样。应用下载仅在每批计时结束后进行，验证覆盖预热及所有被测帧。该比较不代表写入与读取合并，也不测 D6、接触或跨队列。

可选后缀 `_snapshot` 仅支持 animation。先做一次真实模拟，再反复消费相同设备状态，并逐请求交替倒序和正序索引。初始化上传两份索引。与独立提交相比仅变更消费合并方式。计时反映三槽连续读＋消费吞吐和批末等待，不能当作完整物理帧时间或单请求阻塞延迟。两种负载须分开运行。

## 构建和调度

下例在仓库根目录执行。可选 `-Side` 对应带新接口的第二父提交，`-Baseline` 对应没有新接口的旧主分支。构建根目录各含 `lib/bin/win.x86_64.vc143.md/release`。输出必须为新目录。所有模式的 exe 与 SPIR-V 字节完全相同，按相邻 `consumer.mode` 读取显式配置。

```powershell
$perf='physx/tests/vulkan/perf'
$tools="$perf/consumer"
& "$tools/BuildConsumer.ps1" -Sdk physx -Build $candidateBuild -Side $sideBuild -Baseline $oldBuild -Output $kit
if ($LASTEXITCODE) { throw 'build' }
python -IB "$perf/Run.py" --root $kit --out check-frame --device 0 --mode check --rounds 1 --warmup 3 --frames 8 --backends old_separate side_separate side_batch separate batch --cases animation:4097 animstack:4097:tgs
if ($LASTEXITCODE) { throw 'frame check' }
python -IB "$tools/CheckConsumer.py" --root $kit --perf $perf check-frame > check-frame.json
if ($LASTEXITCODE) { throw 'frame review' }
python -IB "$perf/Run.py" --root $kit --out check-snapshot --device 0 --mode check --rounds 1 --warmup 3 --frames 8 --backends separate_snapshot batch_snapshot --cases animation:4097
if ($LASTEXITCODE) { throw 'snapshot check' }
python -IB "$tools/CheckConsumer.py" --root $kit --perf $perf check-snapshot > check-snapshot.json
if ($LASTEXITCODE) { throw 'snapshot review' }
python -IB "$perf/Run.py" --root $kit --out time-frame --device 0 --mode time --rounds 8 --warmup 12 --frames 64 --backends separate batch --cases animation:1000 animation:10000 animstack:10000:tgs
if ($LASTEXITCODE) { throw 'frame timing' }
python -IB "$tools/CheckConsumer.py" --root $kit --perf $perf time-frame > time-frame.json
if ($LASTEXITCODE) { throw 'frame review' }
python -IB "$perf/Run.py" --root $kit --out time-snapshot --device 0 --mode time --rounds 8 --warmup 64 --frames 512 --backends separate_snapshot batch_snapshot --cases animation:1000 animation:10000
if ($LASTEXITCODE) { throw 'snapshot timing' }
python -IB "$tools/CheckConsumer.py" --root $kit --perf $perf time-snapshot > time-snapshot.json
if ($LASTEXITCODE) { throw 'snapshot review' }
```

`Run.py` 依轮次正反序交替。若要比较父提交，可分别跑 `side_separate side_batch` 及其快照组。检查器核实构建清单、实用二进制、同一运行库配对、原始日志、设备、轮次、实际模式、状态、完整检查计数及验证错误。check 与 diag 对所有矩阵和状态字计算 SHA-256。time 不计算该摘要，保留原逐矩阵验证与 STATE 对照。摘要或 STATE 不同则输出冲突并以非零码退出，不作性能定论。time 模式仅对相同 DLL 的新旧消费方式使用 `Assess.py` 复算成对几何均值和区间。check 和 diag 计时不能作为性能成绩。

`COMPLETED` 表示成功走过的应用提交路径计数，含预热。SDK 自带的计算时间戳或提交统计不能覆盖所有外部消费命令。若要声称实际 GPU 空泡、显存总线流量或驱动开销有变化，还需独立时间线或计数器证据。
