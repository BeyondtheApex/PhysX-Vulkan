# 动态刚体附件的休眠与反力核验

## 输入与公开接口

用 Run-Windows.ps1 中 FemSleep.cpp 的参数，分别增加下表宏。程序的唯一必需参数为参考文件。未修改的 CUDA 客户端新建参考。Vulkan 客户端只读比较，误差门限仍为 1e-5，超差返回 2。每帧先记双方唤醒计数和休眠标志共 4 项，再模拟 1/128 秒。随后记录布料位置逆质量、速度和静息位置 36 项、包围盒 6 项、唤醒计数和休眠两项，刚体位置和姿态 7 项、线速度和角速度 6 项、唤醒计数和休眠两项。合计 63 个 FP32，每场景 16 帧。

|宏|文件|字节|原版超差 / 总数|峰值|
|---|---|---:|---:|---:|
|TEST_FEM_DRIVER_SLEEP|fem-driver-sleep-v1.ref|129024|1493 / 32256|1.33333349|
|TEST_FEM_DRIVER_SHAPE|fem-driver-shape-v1.ref|129024|0 / 32256|0|
|TEST_FEM_DRIVER_STRETCH|fem-driver-stretch-v1.ref|64512|0 / 16128|5.68434189e-14|

模式最低两位分别是 TGS 和三角形附件。其他情况使用 PGS 或顶点附件。三角形为 XY 平面单位直角三角形，三个顶点各质量 1，刚体质量 3/4。关闭重力和线性阻尼，初始无速度。位置满足附件约束。双方唤醒计数 1/64，阈值 1/4。带形状的两组只增加远处半径 1/8、局部 Z=2 的球，不更改质量和惯量，没有接触。下文帧和字段均从零计数。

前两组各运行模式 0 至 3。每个模式依次在第 7 帧执行下列编辑。

|序号|操作|带形状原版和两种 Vulkan 的观测|
|---|---|---|
|0|附件沿 Z 移动 1/128|布料和刚体立即反向位移|
|1|释放附件|布料醒，刚体继续睡，没有位移|
|2|刚体 Z 速度设为 1/8|第 7 帧全岛醒，第 8 帧布料响应|
|3|刚体沿 Z 移动 1/128|同上|
|4|质心局部 Z 改成 1/128 并唤醒刚体|按绑定时质量坐标求解，第 8 帧响应|
|5|改为运动学刚体并移动目标|第 8 帧响应，第 10 帧恢复动态并给负向速度|
|6|不唤醒地移动刚体，再显式唤醒布料|第 7 帧直接响应|
|7|修改质心并以原目标重新绑定|重算质量坐标，不产生 Z 漂移|

布料的 GPU 活动列表在宽相与岛传播前已经生成。外部仅移动刚体时，当前步先报告布料醒，下一步布料进入活动列表。两种 Vulkan 的完整输出相同，没有额外一帧延迟。

## 无形状刚体的原版差异

在 RTX 3070 Laptop 上，未改 CUDA 的两次记录 SHA-256 都是 0cebb530a1afb240b49efd408c59691ed4fb6ffb03c3547e0374a89e6cb28f28。模式 0 编辑 0 的刚体唤醒计数于第 1 帧已降至 0，但双方到第 3 帧仍醒。首差字段 47 为布料休眠标志，原版 0，Vulkan 1。第 7 帧只改刚体时，由于未曾入睡，原版会立刻解布料。

上游 4f5f4773 的 updateTransformAndBoundArray.cu 按形状循环写 active 和 deactivate。无形状时这一循环不会写刚体对应项。ScScene.cpp 的 PxgUpdateBodyAndShapeStatusTask 按刚体读这些项并通知岛管理器。PxgContext.cpp 的 PxgPostSolveWorkerTask 已把同一份休眠标志逐体写回 mInternalFlags。隔离脚本只改副本 ScScene.cpp，在 clearAllFrameFlags 前保留并读取逐体标志。PhysXGpu.dll 未变。未改原版加远处球、隔离 CUDA 无形状、Vulkan 有形状和无形状共四份输出 SHA-256 均为 36c5945f50510653e7fb59dbd99cbb5b67d6db4c53d0349e1c4da2e074f54238。独立检查排除运动学外力后的 Z 动量残差最大 4.47736e-7。保留未改无形状原版的失败。

在 x64 MSVC 开发环境运行以下复核。$build 是未修改 CUDA 的 Release Ninja 构建，$stock 含对应原版客户端，$probe 必须为不存在的目录。逐体诊断只适用于这里的 CPU 读回场景。

~~~powershell
python -B "$tests/FemDriverDiagnostic.py" $build $probe --client "$stock/fem_driver_sleep.exe"
python -B "$tests/FemSleep.py" --suite driver "$probe/diagnostic.ref"
python -B "$tests/FemSleep.py" --suite driver "$out/fem-driver-shape-v1.ref"
python -B "$tests/FemSleep.py" --suite stretch "$out/fem-driver-stretch-v1.ref"
~~~

## 面内拉伸、压缩与反力

第三组每个模式只改变一次附件。第 7 帧先把杨氏模量设成 256 或 4096（模式位 2），再沿 X 负向或正向移动附件 1/16（位 3）。负向拉伸，正向压缩。16 组的顶点 0 与刚体 X 位移均反向，8 对刚度控制中提高模量后边 0–1 的长度偏差都减小。两端唯一差别是模式 1 第 15 帧字段 53 的刚体四元数 Z 分量，相差一个 ULP。

以三个顶点 X 位移之和加 0.75 倍刚体 X 位移检查质量加权位移。首个受力帧绝对残差峰值 2.29571e-7。整段峰值 0.000684905，出现在模式 15 第 15 帧，两端均出现。该量为总质量乘以质心漂移量。脚本分别报告首次和整段峰值。全轨迹仍逐字段与原版比较。

## 全零外力时逐轮施力对照

在 TEST_FEM_DRIVER_STRETCH 上同时定义 TEST_FEM_DRIVER_EVERY。保持 PGS 原样，仅在 TGS 开启 PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS。仍没有重力和外力。原版 PxgFEMClothCore.cpp:1205 只在 TGS 的逐轮施力关闭时启用收尾速度修正。此时 FEMCloth.cu 的 cloth_finalizeVelocitiesLaunch 比较末子步的速度幅值和按整帧位移计算的平均速率。较快的顶点缩小速度，刚体端不做对应修正。SurfaceMotion.slang 的 finalize 同样处理。

公开对照的 CUDA 和 Vulkan 共 16128 项逐位一致，SHA-256 均为 671a491c496fdb26d5867c4d43067b72cda15e217e6615d03c9e831c62ed2287。两个设置下 PGS 全程不变。TGS 模式 15 的首次差异在第 9 帧字段 16。顶点 0 的平均速率由相邻帧位置估算为 0.01041007，默认收尾速度幅值 0.01041016，开逐轮施力后为 0.02365266。另两个顶点速度不变。该帧双方的质量加权 X 位移仍完全相同，默认的总 X 动量为 0.01226937，逐轮为 0.00008564。随后默认设置的总质量乘质心漂移量峰值 0.000684905，逐轮为 0.000025133。两种设置都保留可测的非零残差，不能声称严格守恒。此处不更改默认行为。
