# 稀疏宽相联合追踪

5 万体，每次预热 32 帧，采集 96 帧。所有时间单位为毫秒。对照仅用于验证插桩前后结果，本表时间不可用作优化成绩。

|追踪|对照帧均|追踪帧均|已追踪 GPU 并集|同步并集|同步与 GPU 交集|帧内栈样本|
|---|---:|---:|---:|---:|---:|---:|
|pgs-tracecuda|4.3619|4.5417|1.5452|0.0479|0.0028|644|
|pgs-joint37|8.3572|9.1784|1.0413|1.4779|1.0379|1153|
|tgs-tracecuda|4.8875|4.5960|1.5983|0.0507|0.0041|633|
|tgs-joint37|9.3595|8.8360|1.1081|1.4660|1.1060|1112|

时间窗为 NVTX app.frame。显式排除帧间回位、唤醒与末态检查。同步按等待 API 并集合并，轮询另记。仅汇总同一计时窗内不少于 50 微秒的设备结束至后继提交间隔。缺失记录不视作空闲。区间重叠不可相加，CUDA 内核与 Vulkan 查询的归因粒度不同。CPU 采样是统计近似，进程总线程计数也包含帧间工作。

### pgs-tracecuda

同后端设备、STATE 与末帧全体状态指纹相同为 True。历史首轮状态差异 {}。QPC 最大残差 0.25 微秒，采样损失标记 [['0', '0', '0', '0', '0', '0']]。

* stages　radixSortMultiCalculateRanksLaunchWithCount 0.1523，radixSortMultiBlockLaunchWithCount 0.1032，performIncrementalSAP 0.0330，computeIncrementalComparisonHistograms_Stage1 0.0290，outputEndPtsHistogram 0.0287，computeAverageSolverBodyVelocity 0.0268，solveBlockPartition 0.0240，initializeSapBox1DLaunch 0.0200，integrateCoreParallelLaunch 0.0195，propagateSolverBodyVelocity 0.0194，preIntegrationLaunch 0.0178，updateTransformCacheAndBoundArrayLaunch 0.0164
* cuda　0.5974，区间重叠项 api_wait 0.0011



### pgs-joint37

同后端设备、STATE 与末帧全体状态指纹相同为 True。历史首轮状态差异 {}。QPC 最大残差 0.48 微秒，采样损失标记 [['0', '0', '0', '0', '0', '0']]。

* CPU　broad.execute 0.9181，broad.submitAndComplete 0.7794，broad.preflight 0.2486，broad.record 0.1371，broad.publish 0.0535
* GPU　broad 0.5352，solver 0.4521，np 0.0540
* stages　dispatch BroadPhase.cpp:255 0.5195，dispatch TgsFrame.cpp:49 0.0683，dispatch TgsContacts.cpp:140 0.0363，dispatch TgsBodies.cpp:321 0.0267，dispatch TgsPrep.cpp:260 0.0251，dispatch SceneBodies.cpp:255 0.0223，dispatch TgsRouting.cpp:75 0.0176，dispatch TgsAverage.cpp:46 0.0153，dispatch ContactChanges.cpp:31 0.0146，dispatch SceneShapes.cpp:531 0.0124，dispatch PrimitiveNphase.cpp:95 0.0107，dispatch TgsPrep.cpp:246 0.0080
* broad > np　0.5945，区间重叠项 broad.submitAndComplete 0.0873，np.record 0.0741，api_wait 0.0722，np.classifyPoses 0.0559，broad.publish 0.0535，np.geometry 0.0267，record_api 0.0119，np.submitAndComplete 0.0089
* np > solver　3.9018，区间重叠项 solver.partition 1.8427，solver.sampleRange 0.6620，solver.stageBodies 0.5781，solver.record 0.2604，solver.gather 0.2347，np.submitAndComplete 0.0490，api_wait 0.0444，record_api 0.0294



### tgs-tracecuda

同后端设备、STATE 与末帧全体状态指纹相同为 True。历史首轮状态差异 {}。QPC 最大残差 1.5 微秒，采样损失标记 [['0', '0', '0', '0', '0', '0']]。

* stages　radixSortMultiCalculateRanksLaunchWithCount 0.1562，radixSortMultiBlockLaunchWithCount 0.1033，propagateAverageSolverBodyVelocityTGS 0.0348，solveBlockUnified 0.0339，performIncrementalSAP 0.0328，computeIncrementalComparisonHistograms_Stage1 0.0292，outputEndPtsHistogram 0.0289，computeAverageSolverBodyVelocityTGS 0.0265，initializeSapBox1DLaunch 0.0200，integrateCoreParallelLaunchTGS 0.0190，preIntegrationLaunchTGS 0.0180，markActiveSlabTGS 0.0179
* cuda　0.5847，区间重叠项 api_wait 0.0005



### tgs-joint37

同后端设备、STATE 与末帧全体状态指纹相同为 True。历史首轮状态差异 {}。QPC 最大残差 1.32 微秒，采样损失标记 [['0', '0', '0', '0', '0', '0']]。

* CPU　broad.execute 0.9233，broad.submitAndComplete 0.7911，broad.preflight 0.2244，broad.record 0.1304，broad.publish 0.0498
* GPU　broad 0.5496，solver 0.4995，np 0.0589
* stages　dispatch BroadPhase.cpp:255 0.5338，dispatch TgsFrame.cpp:49 0.0691，dispatch TgsBodies.cpp:321 0.0492，dispatch TgsContacts.cpp:140 0.0455，dispatch TgsPrep.cpp:260 0.0308，dispatch SceneBodies.cpp:255 0.0233，dispatch TgsRouting.cpp:75 0.0178，dispatch TgsAverage.cpp:46 0.0159，dispatch ContactChanges.cpp:31 0.0146，dispatch SceneShapes.cpp:531 0.0125，dispatch PrimitiveNphase.cpp:95 0.0109，dispatch TgsPrep.cpp:246 0.0083
* broad > np　0.6108，区间重叠项 broad.submitAndComplete 0.1110，api_wait 0.0917，np.classifyPoses 0.0701，np.record 0.0673，broad.publish 0.0498，np.geometry 0.0359，record_api 0.0112，np.submitAndComplete 0.0079
* np > solver　3.7312，区间重叠项 solver.partition 1.7873，solver.sampleRange 0.6036，solver.stageBodies 0.5283，solver.record 0.2520，solver.gather 0.2227，np.submitAndComplete 0.0485，api_wait 0.0441，solver.route 0.0353




同后端对照与追踪检查通过。

## 与帧时相关的观察

这里使用 RTX 3070 Laptop、官方 CUDA 和 89cc79b 对应的 Vulkan 诊断构建。使用 Nsight Systems、主机标记、CPU 采样和 Vulkan 时间戳。每个后端都用相同输入的独立无插桩进程核对末态。开发分支改动未包含在这轮诊断中。首次生成依赖图时脚本未将 Windows 路径转换成字符串。修正后读取原始文件重新分析，不重录时间线。

两组 Vulkan 帧中，窄相结束到求解提交之间的时间分别为 3.902 和 3.731 毫秒。与 solver.partition 重叠约 1.843 和 1.787 毫秒，另有求解范围采样、刚体暂存和命令录制。与等待 API 重叠约 0.044 毫秒。该输入中优先复核主机分区及状态复用有直接依据。

Vulkan 同步调用的并集每帧约 1.47 毫秒，其中约 1.04 至 1.11 毫秒与已观测设备执行重叠。不得将围栏总长当作可直接消除的时间。CUDA 流的归因以实际内核标签为准，部分传输类别缺失，不能解释成没有数据搬运。没有可用的硬件缓存、DRAM 吞吐和停顿计数证据。
