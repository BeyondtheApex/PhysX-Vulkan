# 两个四面体的接触累加顺序

[VolumeTetOrder.py](VolumeTetOrder.py) 为 [VolumeTetOrder.cpp](VolumeTetOrder.cpp) 分别重建两个受控 CUDA 和两个受控 Vulkan 运行目录。每端都运行同一对升序和降序测试。脚本另外读取两份未改动的 CUDA 参考，逐项列出原始误差。脚本退出 0 仅表示两种顺序下两端诊断轨迹各自逐位相同。正式验收仍保留原始结果和 1e-5 门限。

## 复现

在 Windows x64 MSVC 开发者终端准备 CUDA、Vulkan SDK、Slang、SPIR-V Tools、Python 和 CMake。需要保留完整对象文件、build.ninja 和 compile_commands.json 的 Release 构建。CUDA 对应固定上游，Vulkan 与检出源码匹配。参考目录包含 volume-tet-pair-v1.ref、volume-tet-pair-repeat-v1.ref，各 128 个模式。以下命令从包含 engine 和 out 的目录运行。输出目录必须尚不存在。可选的 --arch 86 仅适用于本机诊断，省略时沿用 CUDA 构建参数。可用 --device 指定 Vulkan 设备索引。

~~~powershell
python -B engine/physx/tests/vulkan/VolumeTetOrder.py out/cuda out/current/vk out/m121/refs out/test-tet-93 --arch 86
python -B engine/physx/tests/vulkan/VolumeTetOrder.py out/cuda out/current/vk out/m121/refs out/test-tet-77 --arch 86 --mode 77
~~~

每个输出目录有 summary.json。四个子目录都保留诊断源码、二进制、run.log 及 output.bin。每帧两体，每体四组四个 float4 依次为模拟位置、模拟速度、碰撞位置、静息位置，随后是包围盒六项、唤醒计数与休眠状态。32 帧共 4608 个值。first 和 first_over 依次给出帧、体、体内字段、两个实测值，索引从零起。

## 控制变量

两体各一个四面体，复用 [VolumePartners.h](VolumePartners.h) 的两处重心附件。TGS 每帧 1/128 秒，10 轮位置和 2 轮速度，第 20 帧模拟前释放附件。模式 77 和 93 仅交换附件端点。CUDA 的 PxgSoftBodyCore 先解附件并应用增量，再解体间接触并再次应用增量。Vulkan 的 SceneVolumes 同样分开处理。控制保持接触生成、附件、时间步、增量应用与同步不变，仅对后者的接触求解逐条指定执行顺序。

- CUDA 的 softBody.cu 在 sb_solveOutputSSDeltaVLaunchTGS 里按查询体和顶点取行。由 pairInd0 取得体号，查询重心中权重接近 1 的顶点经 mSimTetIndices 转回局部顶点号。原接触槽位继续索引约束和历史冲量。
- Vulkan 的 VolumeResponse.slang 在同一阶段通过紧凑接触中的全局查询顶点号取行。两端都先按体号升序，再按体内查询顶点升序或降序。顺序完全由几何索引定义，所有帧、轮次使用相同规则，无参考值参与。
- 控制在 GPU 上用一个线程执行原接触求解与累加，只适用于本例的八顶点、每顶点至多一次查询。诊断 DLL 不能用于正式运行库或性能结论。

CUDA 日志的 C 记录全局轮次及接触数。T 给出轮次、顺序、查询顶点、原接触槽位、体 0 顶点 0 累计 X 的前后值，再以十六进制记录法向和摩擦增量、速度乘子、法线与分离、双方各四个重心权重。P 和 D 的前两项是轮次与全局顶点号。P 是应用本轮接触增量前的位置、速度、累计位移 xyz，D 是本轮各接触已写入的 mSimDelta.xyzw。对比时按查询顶点匹配 T，不按分配槽位匹配。

## RTX 3070 Laptop 的测量

本次两份原始参考仅模式 93 有差别。1801 项数值不同，642 项超过 1e-5，峰值 0.0009286403656005859。模式 77 的两份原始参考相同。两种顺序在两端和两个模式的结果如下。

|体内顶点顺序|第 7 帧查询顺序|与模式 93 原始轨迹逐位一致|与模式 77 原始轨迹逐位一致|
|---|---|---|---|
|升序|0、4、7|tetrepeat|两份|
|降序|0、7、4|tetpair|均不一致|

第 0 至 5 帧各一个接触，第 6 帧两个，第 7 帧首次有三个。对两种 CUDA 控制按查询顶点对比，0 至 95 轮的 T 记录中，约束参数与两种冲量增量均逐位相同。各轮接触数量在整段轨迹一致。以下各对十六进制值按升序、降序列出。

1. 第 7 帧全局轮 85，体 0 顶点 0 的 D.z 首差为 3893e7c4 与 3893e7c3。原始 P 输入仍相同。
2. 全局轮 87 的 D.x 为 37a99d84 与 37a99d83。到轮 89，P 输入仍相同，D.x 为 b8aae218 与 b8aae217，D.w 均为 3。
3. 全局轮 90 的 P 首次出现差异。体 0 顶点 0 的位置 X 为 3aa2b8fb 与 3aa2b8fc，速度 X 为 3e10c96c 与 3e10c96d。帧末该体字段 0、16、32 相差各 1 ULP。第 8 帧轮 96 才在 T 中首次出现法线差异。第 8 帧体 1 字段 22 首次超出门限。

仅改变接触累加次序足以在两个后端逐位复现原始样本的两条分支。原始参考没有记录实际设备写入顺序，无法据此反推出每一轮的硬件调度。两份参考间峰值大于两倍门限，选定一种固定次序无法同时满足两者。这里不替换参考，不为运行库选择某一分支。
