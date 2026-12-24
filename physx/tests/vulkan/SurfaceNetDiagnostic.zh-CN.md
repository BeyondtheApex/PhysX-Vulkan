# 布料密网格与静态球体、盒体的 CUDA 时序诊断

适用 PhysX 4f5f4773 的 net 与 boxnet 模式 110。原版两份历史捕获都保留，以下控制不替换原始参考，也不改变验证门限。

## 复验

在配置了 VS x64、Vulkan SDK、CUDA 12.8 的 PowerShell 开发环境中运行。第一条命令的两个构建目录来自原版 CUDA 和 Vulkan 的 Release Ninja 构建。参考目录应包含 surface-net-v1.ref、surface-net-repeat-v1.ref 和对应 boxnet 两份文件。输出目录必须尚不存在。在其他目标上按实际 CUDA 架构选择 --arch，可给第一条命令加 --device N 选择 Vulkan 设备。

    $t = 'engine/physx/tests/vulkan'
    python -B "$t/SurfaceNetDiagnostic.py" out/cuda out/current/vk out/m121/refs out/net110 --watch --arch 86
    python -B "$t/SurfaceNetTiming.py" out/cuda out/net110 out/m121/refs out/net110-clock --arch 86 --repeat 2

第一步使用共享夹具 SurfacePinCases.h 创建 25 顶点、32 三角形的 PGS 密网格，每种条件均为独立进程。raw 保持原公开输入。filter 只在帧 1 增加三角形 1 与刚体的 PxDeformableElementFilter，帧 2 释放。第 5 帧移走刚体、第 9 帧加回不变。--watch 额外在隔离目录重链一个打印库，显示候选数量、三角形 1 的 3 个顶点位置和各三角的接触输出。打印可能改变执行时序。两步都写 measurements.json，含分别对两份参考的比较。

第二步只跑未加过滤的 raw。delayed 对预积分开始与中相叶测试结束分别加短暂、有上限的设备等待，默认目标 200 和 250 微秒，以扩大两次读取之间的时间窗口。fenced 重用全部相同的 CUDA 内核对象，仅在本地副本 PxgSimulationController.cpp 的 refitBound 后通过 synchronizeStreams 增加从 bpStream 到布料流的事件依赖。没有改动候选公式、接触、约束或迭代。时序取决于设备与负载，不能保证每次都触发。--delay-us 和 --tail-us 可在 0 到 1000 之间调节，其中两个 0 可观察只打印的对照。若没有触发，以候选数、坐标、时间戳与完整轨迹为准，不以命令退出码判定是否复现。

## 实测

RTX 3070 Laptop，驱动版本字段 0x9a0e0000。每个条件包含 16 帧和 4928 个单精度量。帧、三角和字段从 0 计数。第一次和重复两份原版参考帧 0 完全相同，帧 1 字段 9 首差。在 1e-5 绝对门限下，net 互比 1730 项超差、峰 2.54204559，boxnet 互比 1671 项、峰 5.95289230。

|条件|比较对象|net 峰值|boxnet 峰值|
|---|---|---:|---:|
|未改 CUDA，raw|原版第一份|逐位相同|2.33e-10|
|未改 Vulkan，raw|原版第一份|逐位相同|逐位相同|
|未改 CUDA，filter|原版第二份|逐位相同|逐位相同|
|未改 Vulkan，filter|原版第二份|逐位相同|4.66e-10|
|打印与短等待，raw，两轮|原版第二份|逐位相同|≤4.66e-10|
|相同内核加跨流事件，raw，两轮|原版第一份|逐位相同|≤2.33e-10|

公开过滤验证了轨迹差异等效于帧 1 的三角形 1 缺失。单独看过滤结果不足以定位阶段。两种形状的打印库在该帧均有 9 个候选，三角形 1 包含顶点 19、24、23。施加过滤后，球体恰少 1 个接触，盒体恰少 4 个接触，盒体面 4 的掩码为 0xF，排除凸盖最高位有符号判断。

时序实验中 PRE 记录 cloth_preIntegrateLaunch 写顶点 19 的时刻及新旧 X。MID 记录 ClothTreeTraverser 对三角形 1 取 AABB 后的时刻、相交标志和三顶点 X。二者用同一 GPU 的 globaltimer。无事件版的两轮里，MID 比 PRE 早 19.456 到 168.960 微秒。实读三顶点 X 依次为 2.50083、3.98943、2.21300，候选为 8。窄相不能从缺失的候选生成接触。加事件后，MID 比 PRE 晚 57.344 到 159.744 微秒，实读 1.39488、3.97886、1.42601，候选为 9。两种路径对应两份不同原版轨迹。原始历史文件没有保存内部时间戳，不能从轨迹单独推断当时的精确时序。

PxgFEMClothCore::preIntegrateSystems 及 refitBound 使用宽相流。现存刚体对经 PxgCMGpuDiscreteUpdateTask::runInternal 提交，syncNotRigidWithNp 同步窄相流和布料流，在此实测路径中未等到上述预积分与 BV32 更新完成。私有事件消除了该时间窗口。Vulkan 的 SurfaceSimulation::begin 在 pins.prepare 前调用 motion.prepare 和 PGS 的 motion.bounds，SurfaceMotion::dispatch 在派发前后有 surfaceBarrier。应保留预测后位置进行接触，不应为了匹配第二份参考而在 Vulkan 中遗漏有效候选。
