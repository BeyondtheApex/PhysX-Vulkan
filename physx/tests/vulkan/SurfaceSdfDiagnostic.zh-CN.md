# 布料与静态 SDF 的独立诊断

固定上游 4f5f4773。仅在 RTX 3070 Laptop、CUDA 12.8 sm_86 和 Vulkan 1.2 目标实测。保留原版与修正诊断两条路径。此处的局部重链没有替代集成回归。

## 原版对照

完整场景 128 模式、每模式 16 帧，每分量绝对误差阈值 1e-5。两次网格采集的原版参考散列一致。用例编号 42 至 47 的结果如下。

| 用例 | 修正前超差 | Vulkan 修正后超差 | 修正后最大误差 |
|---|---:|---:|---:|
| fieldsurface | 2813 | 1843 | 4.05500318e15 |
| fieldnet | 1752 | 809 | 0.994937778 |
| maskfieldsurface | 262 | 0 | 5.92102879e-7 |
| maskfieldnet | 376 | 343 | 0.473001242 |
| fieldnetrepeat | 未重链复测 | 809 | 0.994937778 |
| maskfieldnetrepeat | 未重链复测 | 343 | 0.473001242 |

模式 16 帧 0 的三角形、初值、梯度、迭代与重心一致。逆转置归一化后，CUDA 的法线 z 和分离量为 3f7fffff 与 3cddfffc，旧 Vulkan 为 3f800000 与 3cddfffd。帧 1 接触位置和重心随之改变。按原版 getNormalized 及方向变换使用 FP32 rsqrt，保留搜索内部 normalize 的独立 sqrt。网格模式 71、75 的第 1 号三角形在支撑区外的梯度首次分歧，按 PxVolumeGrad 复用不变轴的平方，仅将取样轴的乘法与加法融合。两项变更仅适用布料。

模式 85 帧 0 的接触点等于第三顶点，逆质量为零。上游重算权重得到 (0, 0x3175b530, 1)，仅有第二顶点的极小残差进入有效质量，导致异常冲量。精确顶点采用单位权重。模式 91 帧 4、92 帧 3、网格 118 帧 9 和过滤网格 95 帧 12 的首差是有效梯度和零距离并存时，PxSdfSampleWithGrad 乘以绝对距离后归一化零向量。Vulkan 采用极限法线。上游只修精确顶点仍分别有 362、753、0、340 项超差。两项均修后四份诊断及相应重复的完整 Vulkan 轨迹逐字节与诊断相同，原版仍有五组失败。

## 复核

在配置了 Vulkan SDK、CUDA 12.8、Python 及 VS x64 v143 的 PowerShell 7 运行。所有输出目录都必须为新目录。以下变量分别指向开发版 physx、上游 physx、Vulkan 的 Release DLL 和导入库目录、原版 CUDA 的 Ninja 构建目录和新输出根。CUDA 编译数据库和全部对象须存在。原版 surface-pin.exe 由 Run-Windows.ps1 用当前 SurfacePinReference.cpp 链接到未修改 CUDA 库生成。

~~~powershell
$tests = Join-Path $dev 'tests/vulkan'
$ref = (Get-Item "$cudaBuild/lib/bin/*/release/surface-pin.exe").FullName
python -I "$tests/SurfaceSdfDiagnostic.py" $cudaBuild $ref "$out/vertex" --arch 86 --vertex
python -I "$tests/SurfaceSdfDiagnostic.py" $cudaBuild $ref "$out/both" --arch 86 --vertex --normal
& "$tests/CheckSurfaceSdfFace.ps1" -VulkanSdk $dev -VulkanBin $vkBin -CudaSdk $stock -CudaBuild $cudaBuild -Output "$out/face" -Arch 86
~~~

诊断脚本仅重编隔离副本的 femClothPrimitives.cu，--reflection 还修正副本 sdfCollision.cuh 的包围半径。文件 control-*.ref 及 diagnostic.json 均为诊断数据，不得代入原版目录。几何探针在任一路径超差时返回失败并保留三组日志。

## 几何核验

平面三角形以等质量、无重力、无初速接触矩形体顶面。轴对称盒反射不改变顶面。PGS 与 TGS 各测 8 种轴符号、2 种尺度与 -1/256、0、+1/256 三个距离。期望 z 位移为 1/32 减初始距离，PGS 速度对应整帧位移，TGS 多子步约束已在最后子步静止。首次实验曾错误地给两种求解器都套用整帧速度。修正判据后所有用例重跑，阈值仍为 1e-5。

Vulkan 与独立修正 CUDA 均 96/96 通过，最大误差 7.15255737e-7，日志 SHA-256 均为 1e11476ebfdf7ce303288de4f197cf94a2ecc9f2794b8deb1f5d1da3f489954a。原版 CUDA 的所有 84 组负尺度和正尺度下 4 组零距离失败。PxMeshScale 允许三角网格负尺度。包围半径及接触范围应除以最小绝对尺度，坐标及法线逆变换仍使用原符号。建议保留正确物理方向并单独审议兼容性，当前未获豁免。
