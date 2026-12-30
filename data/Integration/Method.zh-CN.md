# 如何复现和解读本机比较

## 同机比较对象

所有本轮 GPU 记录来自同一块 NVIDIA GeForce RTX 3070 Laptop GPU。正式场景使用旧帧基准的原始客户端，Vulkan 版本之间复用相同的 EXE、输入和应用着色器。四个 PhysX 动态库按版本放入不同目录。服务器上的分支名或显卡型号都不能代替实际运行记录。

|数据标签|版本|在测试中的用途|
|---|---|---|
|`cuda`|`4f5f4773`|官方 CUDA 运行库与对应的 CUDA 客户端|
|`m210`|`f776ebeb`|冻结的 Vulkan 参考，仅用于指定的数值对照|
|`main`|`5e8eeb24`|合并前主干的本机构建，和预览版 `89cc79bd` 的 physx 子树一致|
|`resident`|`5a1f568b`|驻留分支，用于区分驻留与后续稀疏接触变动|
|`optim`|`438ee28f`|合并第一父。已含驻留、稀疏接触、粒子向量访问|
|`side`|`601a0469`|合并第二父。含插值保护及后续 30 个提交|
|`raw`|`5d320257`|其他机器提交的原始合并树，未经此次修正|
|`fix`|`919ece63`|恢复描述符布局、单独提供分配器接口后的中间构建|
|`health`|`a89c264e`|修正密度法线生成后的本轮运行库。与 `311b6906` 的后端、头文件和构建配置相同|
|`wide`|`0eff8691`|扩大私有网格向量访问范围。候选独立构建和本轮选定源码的 `physx` 树相同，均为 `5ef3160935a1c3b18f812c79055299e5d91ebad2`|
|`preview-89cc79b`|`89cc79bd`|原发布的 Vulkan 二进制。与 `main` 源码等价，作为另一组离线流程的同机基准|
|`local-…` 或 `rebuilt`|`0eff8691`|无 CUDA 完整重建运行库，分别由常规和留出包单独命名。与 wide 同源，独立构建|
|`hcurl`|health 加[试验补丁](history/Curl/Trial.patch)|仅用于复测旧线索，未进入 SDK|
|`vort`|fix 加同一实验|密度修正前的行为对照，不作为最终计时依据|

所有本次 Vulkan 对照均为 Windows x64 Release，MSVC 14.44.35207，Vulkan SDK 1.4.341.1。旧主干和原始合并提交使用独立构建目录。DLL 的 SHA-256 只识别实际参与的文件，路径、时间戳、链接顺序或调试记录都可能令独立重建二进制不同。各批实际文件散列、运行顺序和逐帧原值见[测量清单](timings/index.json)。全量无 CUDA 重建另列[严格回归](Validation.zh-CN.md)。

### 特殊输入和诊断

首轮比较、按规则复测和顺序轮换均保留当时的 `health`，作为 `Study.py` 的默认比较对象。这些数据早于私有网格变更。补测 `widepilot`、`widecheck` 单独验证该改动。最后由离线脚本对照完整重建和发布预览。不可将首轮数据直接视为最终 DLL 的成绩。

* 在单独的 [BuildBoundary.ps1](../../physx/tests/vulkan/perf/boundary/BuildBoundary.ps1) 输出目录生成容量边界客户端。它仅为原流体客户端增加可选的粒子数。分配容量为活动数加一，邻居上限仍是 96。分别使用 12 帧预热、72 帧采样和 12 帧预热、64 帧采样测试小容量及 65,536 附近的切换。精确命令参数见 [Timing](Timing.zh-CN.md) 中的 boundary 两组。给 [TankTrace.py](TankTrace.py) 加 `--boundary` 可逐帧检查这些输入，需安装 Git。
* [Sparse56](Sparse56/README.zh-CN.md) 每帧修改部分对象并定期唤醒、重置和休眠。独立于这组试验的 `broad` 使用原客户端。留出组 `mixed48` 是变化布局的刚体，与真实多系统耦合场景 `mixed` 分开解读。`smooth`、`fine` 补充组只比较两个 Vulkan 版本，不能从它们推断 CUDA 性能。
* [客户端消费试验](../../physx/tests/vulkan/perf/consumer/Consumer.zh-CN.md) 单独对照应用在同一队列用多次提交或批量提交消费设备数据。普通 Direct 流程每帧写入速度、按反向索引读回、下载状态并检查。逐向量比较在计时窗外，Vulkan 每帧多读两个 32 位状态字，故 CUDA 的传输字节摘要和 Vulkan 不同。

## 统计口径

1. 每个进程只跑一个场景、求解器和后端。冷启动、首帧、预热帧、稳定采样分开。帧边界按各基准原定义，动画含设备端姿态消费。冷启动的 setup 为客户程序启动至首帧开始，first 为首帧。两者均不同于进程总时长。Direct 固定快照仅表示设备状态消费吞吐。
2. 同场景同一轮的各版本依次运行。相邻轮次颠倒后端顺序，不在测量时并行运行其他 PhysX 测试、重建或性能追踪器。初审和候选试验在进程前后单独采集 nvidia-smi 温度、功耗、频率、利用率和显存读数。最终离线流程及其复测不调用厂商监测器。这些快照无法证明显存带宽或缓存命中率。笔记本没有锁定时钟和功耗，仍受系统调度与后台活动影响。
3. 使用原 [Run.py](../../physx/tests/vulkan/perf/Run.py) 的 time 模式，无验证层、额外阶段标记、逐帧物理读回或查询统计。程序在计时区域之外检查末态。各进程统计平均值和排序后上取整的 P50、P95、P99，表格显示各进程均值的中位数。每帧 CPU 时间是进程用户态和内核态累计时间，可能包含驱动和多线程，不能推断 CPU 等待。
4. 采用 [Assess.py](../../physx/tests/vulkan/perf/Assess.py) 的算法。以同轮候选帧均值除以基准帧均值，取自然对数，在各轮上求均值和双侧 95% t 区间后指数还原。每个独立进程贡献一次，长窗口不会变成数百个独立样本。不同配置之间不合并帧或连乘比值。不删慢轮，不去掉顺序不利的结果。
5. 区间跨 1 的结果不声称有确定方向。原 CUDA 目标是 Vulkan/CUDA 区间上限不超过 1.10。仅当整个区间位于 0.95 至 1.05 才称为落在 ±5% 等效带。相对于旧主干的变化另行判断，不能用 CUDA 目标替代回归判据。多负载区间未作多重比较校正。
6. 筛查需要复测的退化时，取相对旧主干平均帧时比至少 1.03，或区间下限超过 1，或 P95 比值至少 1.10 且区间下限超过 1 的场景。常规 20 项首轮结束后，追加两个比较方向，按相同规则筛查原合并版相对旧主干和修正版相对原合并版。保留首轮全部结果。相同客户端、输入和窗口合并复测，首轮把新库放在第一位。常规组复测 16 轮，另保留原合并版，其他组复测 12 轮。该筛查只用于追加采样，不改变物理验收、性能目标或既有测试。
7. 若进程退出非零，该负载的这一整组不作有效帧时对照，仍保留退出码与原始数据。时间可比较不表示物理结果相同。正式计时只提供有限末态摘要，另外使用检查模式、原始轨迹和同版本重复来识别数值差异。来源不明的变化不能按测量噪声处理。
8. 最终库与预览包直接对照时，另对 20 项常规和三项交叉双柱输入使用第 6 条的筛查规则。触发时以新库先运行，交替复测常规负载各 16 轮、双柱各 12 轮。原始 DLL 和时间窗不变，沿用预览程序作为比值分母。重算见 [Recheck.py](Recheck.py)。初审与最终版分开保存，不能合并为相同版本的重复。

**额外复核。** `extended-rigid47` 四项原始帧时比均大于 1，范围为 1.0119 至 1.0297。各项区间均包含 1，且没有单项触及上述复测阈值。观察到成组同向变化后，单独增加整组 12 轮对照。复核工具将这些行标成 `supplement`，避免与预先定义的筛查混淆。

稀疏宽相 `sparse56` 的 15,000 体 PGS 首次筛查下限大于 1。该组复测加入两个父版本和较早的驻留版。保持首末两侧为修正版与旧主干，按轮反转。

**第三组独立观测。** 复测时 `rigid47` 的 24,577 体无动画 TGS 出现变慢，`sparse56` 的 15,000 体 PGS 则改变方向。对前者和后者的两种求解器另做一次六个版本的顺序轮换。每负载三个区组，每组四轮。按 `main resident optim side raw health` 分别循环左移 0、2、4 位，每组隔轮反转，使每版在六个位置各出现两次。列出各区组，另按原始轮次配对汇总 12 轮。该方法平衡出场位置，不能消除时变后台负载和相邻版本的影响。这些补测与原先区间分开，结论仅适用于所测输入。

## 离线核验

从仓库根目录运行。核验脚本不需要 CUDA、GPU 或第三方 Python 包。

```powershell
python -IB data/Integration/history/QueryHistory.py --verify
python -IB data/Integration/ReviewEvidence.py
python -IB data/Integration/Study.py --verify
python -IB data/Integration/Recheck.py
python -IB data/Integration/Positions.py
python -IB data/Integration/Plot.py
python -IB data/Integration/Plot.py --release
python -IB data/Integration/Profile.py --verify
python -IB data/Integration/TestDiagnostics.py
python -IB data/Integration/DirectModules.py
python -IB data/Integration/QueueTrace.py data/Integration/evidence/nsys.json
python -IB data/Integration/Host/FrameStacks.py data/Integration/evidence/host.json
python -IB data/Integration/Host/TestGapStudy.py
python -IB data/Integration/Host/GapStudy.py replay data/Integration/evidence/gaps.json
python -IB data/Integration/Study.py --group full-motion
python -IB data/Integration/Study.py --group full-paired --base cuda --metric p95_us
python -IB data/Integration/Study.py --group full-production --base raw
python -IB data/Integration/Study.py --group widecheck-fluids --base health --test wide --metric first_us
python -IB data/Integration/Study.py --group final20-motion --base preview-89cc79b --test local-151b670b28a7dae3
python -IB data/Integration/Study.py --group finaljets-flow52 --base preview-89cc79b --test rebuilt
python -IB data/Integration/FieldStudy.py
python -IB data/Integration/MixedStudy.py
python -IB data/Integration/MixedStudy.py --pairs
```

[ReviewEvidence.py](ReviewEvidence.py) 逐项核对 [evidence 目录清单](Evidence.sha256)、严格失败集合、粒子比较、混合系统工作量和溃坝失败记录。脚本还检查最终 4 个 DLL 与常规、双柱及反向复测计时清单一致，并核对独立构建的 155 个后端模块。返回零只说明这些历史证据自洽。物理判定见[验证报告](Validation.zh-CN.md)。

[Study.py](Study.py) 核验文件清单、每项轮数和顺序、退出码、有限状态以及每一帧重算得到的均值和百分位。末态变化指 STATE 字段原文变化，包括表示法差异，不能直接换算成物理误差。[Recheck.py](Recheck.py) 复算复测筛选条件，核对输入、窗口、版本、文件和设备字段。归档时已用原始 Vulkan 设备串比对跨批 UUID 和驱动。CUDA 客户端只报告设备序号与名称，不能用它独立核对 UUID。

GPU 和 DLL 未随表格装入。SHA-256 将脱敏记录绑定到本机保存的原日志。这些摘要不能从删去设备 UUID 和路径的公开副本还原原日志。完整输入和重跑流程见[无 CUDA 复测](../../amd/Integration.zh-CN.md)。跨 GPU 历史数字只供定位问题与选择输入，跨厂商收益仍需实机测量。
