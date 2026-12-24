# 等值面的原版对照与分段重放

标准 `IsosurfaceClient.cpp` 的原始对照仍失败。下述控制实验不替代原版参考，不改变拓扑、误差检查或退出状态。实验基于 PhysX 提交 `4f5f47733d72bc0966af6b1e469eb76acbae7d69`、Vulkan 分支 `91527d5`、RTX 3070 Laptop GPU。

## 稀疏目录

在 `source/gpusimulationcontroller/src/PxgIsosurfaceExtraction.cpp` 的 `PxgSparseGridIsosurfaceExtractor::extractIsosurface` 中，`updateSparseGrid` 只接收粒子数组、数量和相位等参数，未接收 `activeIndices`。随后 `CUDA/isosurfaceExtraction.cu` 的 `computeParticleDensityUsingSDF` 先读取 `activeIndices[pNr]`，再校验相位并查找子网格。缺失的子网格使粒子或采样点被忽略。

模式 4 有 129 个活动 ID，16 个在前 129 行内，另 113 个位于前缀之外。定义 `TEST_SPARSE` 和 `TEST_UNUSED_PREFIX` 并用标准方法构建独立的诊断客户端。它只修改未选中的 113 行，使前 129 行与活动点集合一致。所有活动 ID、被选中的位置、相位、各向异性和运算参数均保持原样。模式 5 前恢复原始输入。为诊断参考使用独立文件名。

| 输入 | 官方 CUDA 顶点 / 三角形 | Vulkan 顶点 / 三角形 |
|---|---:|---:|
| 模式 4 原始索引 | 1294 / 2664 | 2090 / 4336 |
| 模式 4 补全未选中的前缀 | 2090 / 4336 | 2090 / 4336 |
| 模式 14 压紧 | 2090 / 4336 | 2090 / 4336 |

补全后的原版三角索引和顶点逐位等于原版压紧输入。Vulkan 在原始输入和补全输入都通过模式 4 与 14 的逐位等价检查。反向实验在私有构建中让 Vulkan 对前缀建表，并在密度阶段跳过未命中的块，模式 4 得到 1294 个顶点、2664 个三角形，全部索引相同，位置及法线峰差不超过 1.79e-7。该实验在模式 14 的等价断言处按预期失败。生产实现继续基于被选中的活动点建表。

## 顶点平滑与法线

原版 `CUDA/isosurfaceExtraction.cu` 的 `smoothVerts` 对每个三角形的三个顶点用 `PxRedAddGlobal` 和 `atomicAdd3` 累加角度权重与加权边中点。归一化之前，浮点加法顺序可以随调度变化。模式 5 使用 3 次顶点平滑和 1 次法线平滑，模式 7 分别为 4 和 4 次。其余模式不做顶点平滑。20 次原版重复分别测得以下逐分量最大跨度。每组有 5752 个顶点分量和 5752 个法线分量。

| 网格与模式 | 顶点峰跨度 | 法线峰跨度 | 法线跨度超过 2e-6 的分量 |
|---|---:|---:|---:|
| 稠密 5 | 5.96046e-7 | 2.98535e-6 | 9 |
| 稠密 7 | 1.07288e-6 | 1.97045e-6 | 0 |
| 稀疏 5 | 5.96046e-7 | 3.01097e-6 | 12 |
| 稀疏 7 | 1.07288e-6 | 2.63844e-6 | 6 |

稠密模式 5 的顶点 675 法线 y 在第 15 次为 0.00549539784，第 13 次为 0.005498383194。稀疏模式 5 的顶点 708 法线 y 在第 7 次为 −0.005547038279，第 13 次为 −0.005544027314。对上述分量，同一确定性结果无法同时满足两份参考的 1e-6 绝对误差。这个事实不能用来放宽验收。

`IsosurfaceNormalReplay.cpp` 读取同一份原始参考中的三角索引和完成顶点平滑后的顶点，直接派发本次 SDK 构建的 `IsosurfaceMesh.inl`，重建邻接、面法线，执行与原模式相同次数的法线平滑，并比较全部法线分量。独立重放只隔离法线阶段，不推断或替换原版原子加法顺序。40 份参考全部通过，无 Vulkan 同步验证报错。

| 重放 | 分量 | 超差 | 峰误差 | 位差 |
|---|---:|---:|---:|---:|
| 稠密 20 次 | 1141760 | 0 | 2.38419e-7 | 139394 |
| 稀疏 20 次 | 1245280 | 0 | 1.78814e-7 | 134574 |

## 复现

每种网格类型至少生成两份未修改的原版参考。稀疏需含模式 14 的 v2 格式。下列示例在测试源码目录下运行，文件名按实际配置填写。

```powershell
python IsosurfaceDiagnostic.py dense dense-v1.ref dense-run2.ref
python IsosurfaceDiagnostic.py sparse sparse-v2.ref sparse-run2.ref --prefix sparse-prefix.ref
```

按公开 Vulkan 客户端的编译方式构建 `IsosurfaceNormalReplay.cpp`，将 SDK 构建树中生成 `IsosurfaceMesh.inl` 的 `vulkan` 目录加入包含路径。重放工具使用同一个逻辑设备、Vulkan loader 和常规 PhysX 库。其退出码 1 表示输入、分配、录制或执行失败，2 表示法线超差。

```powershell
$env:VK_LAYER_VALIDATE_SYNC='1'
./IsosurfaceNormalReplay.exe dense dense-v1.ref --device 0
./IsosurfaceNormalReplay.exe sparse sparse-v2.ref --device 0
```

建议保留完整活动点语义和稳定的顶点累加顺序，将未修改原版、重复跨度、前缀控制和法线重放并列报告。未经明确验收决定，稀疏拓扑和原版数值差异均继续计入失败。

## 稠密格点的高侧边界

在间距 0.125 的 33³ 格点中，选取各轴为 −1.875、0、1.875 的 26 个非原点组合。半径 0.2 的球在每种位置都被盒面裁剪。逐边检查有符号距离线性插值、索引范围、绕序、定向边唯一性和开边所在平面。三面裁剪时盒角距离为 √3 个格距，超过球半径 1.6 个格距，角落还有独立三角片，欧拉示性数为 2。单面与双面裁剪为 1。

普通稠密 Vulkan 客户端自动执行检查。对于官方构建，额外定义 `TEST_CLIPPED_SPHERES` 编译一份独立稠密客户端，使用独立输出文件。下列命令假设位于测试目录且具有官方 CUDA Release Ninja 构建的编译数据库、对象文件和 MSVC 环境。诊断目录必须不存在。分别执行两个单选项和双选项，用不同的目录保存。

```powershell
python -B IsosurfaceCudaDiagnostic.py D:/physx/out/cuda D:/physx/out/triple/isoclip/clip.exe D:/physx/out/triple/isoclip/control --arch 86 --counts --edges
Push-Location D:/physx/out/triple/isoclip/control
./clip.exe private.ref
Pop-Location
```

| 实验 | 高 Z 内部球顶点 / 面 | 裁剪通过 |
|---|---:|---:|
| 未修改 CUDA 三次 | 21 / 52 | 7 / 26 |
| 只改最后格点计数 `--counts` | 54 / 104 | 7 / 26 |
| 只在格点按轴检查边 `--edges` | 21 / 52 | 17 / 26 |
| 两项同时修改 | 54 / 104 | 26 / 26 |
| Vulkan 修复前 | 54 / 104 | 7 / 26 |
| Vulkan 修复后 | 54 / 104 | 26 / 26 |

`denseGridStandalone.cuh` 的最后格点判据使用了立方体总数，早于实际扫描末尾。另一个问题在 `countCellVerts` 和 `createVerts`，它们都用立方体范围排除了整个高侧平面。Vulkan 保留完整扫描，按轴检查边，仅在完整立方体上发出面。应用若须避免此差异，应在密度场与网格高侧之间保留空白，且有效格点的线性编号需在原版计数末尾之前。诊断使用独立目录，正式轨迹未改，平滑和稀疏目录差异仍失败。
