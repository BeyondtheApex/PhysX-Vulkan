# 粒子与刚体地形的公开接口对照

`ParticleTerrainClient.cpp` 与 `SceneTrace.h` 的其他客户端使用同一套编译和设备选项。CUDA 构建设置 `TEST_CUDA`，Vulkan 构建设置 `DISABLE_CUDA_PHYSX` 与 `PX_SUPPORT_VULKAN_PHYSX=1`。两边链接 PhysX、Foundation、Common、Cooking 和静态 Extensions，Vulkan 另链接 Vulkan 加载器。以下命令使用不同目录内的两个可执行文件。参考文件请选择新路径。

```powershell
./cuda/terrain.exe terrain.ref
./vk/terrain.exe terrain.ref
./vk/terrain.exe --reinsert terrain.ref
```

每组 129 个粒子、PGS 和 TGS 各 12 帧。逐帧重新上传相同初态，逐分量检查位置、逆质量和速度，每组 24,768 个 FP32 分量。默认三组分别检查高度、洞和三角剖分编辑，4,608 面旋转网格替换，以及双网格用满 12 个单向槽后叠加 SDF。最后一组还轮换四种 SDF。Vulkan 的 `--reinsert` 在每组第 5、9 帧前重新插入粒子系统，帧从零编号。两次 Vulkan 测试分别对照原版连续轨迹，绝对误差上限均为 `1e-6`。当前设备的原版中途重入可能返回 CUDA 错误 700。

## 原版静态高度场与 SDF 混合计数诊断

以下命令在有 MSVC 和 NVCC 的开发终端运行。首个参数为原版 CUDA Ninja 构建目录，末个目录须不存在。`--arch 86` 仅适用于对应设备，也可省略并使用原构建架构。

```powershell
python -B ParticleTerrainDiagnostic.py ./cuda-build ./cuda/terrain.exe ./diagnostic --arch 86
./vk/terrain.exe --mixed-field ./diagnostic/stock-field.ref
./vk/terrain.exe --mixed-quad ./diagnostic/stock-quad.ref
./vk/terrain.exe --mixed-field ./diagnostic/stock-quad.ref
./vk/terrain.exe --mixed-field ./diagnostic/diagnostic-field.ref
```

第一条 Vulkan 比较在固定版本上返回 2，保留该原始失败。原版 `particleSystemHFMidPhaseCG.cu` 先原子累加后又用本次高度场计数覆盖总数，零命中时也会抹去先前的 SDF 接触。第二条运行等效双三角网格，第三条用同一网格参考检查 Vulkan 高度场。最后一条使用只去除覆盖赋值的独立 CUDA 副本，供定位原因。脚本保留两个原版输出、诊断输出、日志和 SHA-256，未改原版源码、库或参考。该诊断最多命中三个接触，不能用于验证高度场超出 12 个槽的行为。

## 第 13 个静态接触及以后的溢出

在 `ParticleTerrainClient.cpp` 中选择 `--mixed-overflow`，或在 CUDA 和 Vulkan 编译时均设置 `TEST_MIXED_OVERFLOW` 并只传入参考路径。使用通用版 CUDA 程序生成下列诊断。脚本会分别重编一个记录计数的模块、一个仅移除覆盖赋值的模块、一个同时按实际写入数转交剩余接触的模块。每次运行选择新的输出目录。

```powershell
python -B ParticleTerrainDiagnostic.py ./cuda-build ./cuda/terrain.exe ./overflow --arch 86 --trace-count --overflow
./vk/terrain.exe --mixed-overflow ./overflow/stock-overflow.ref
./vk/terrain.exe --mixed-overflow ./overflow/stock-overflow-repeat.ref
./vk/terrain.exe --mixed-overflow ./overflow/trace-overflow.ref
./vk/terrain.exe --mixed-overflow ./overflow/count-only-overflow.ref
./vk/terrain.exe --mixed-overflow ./overflow/diagnostic-overflow.ref
```

场景先放置两个静态三角网格，各产生六个近邻接触，然后叠加 SDF 和可编辑高度场。每个求解器各 12 帧，129 粒子，共 24,768 个 FP32 分量。保留两次原版输出和未插桩的默认参考，所有跟踪与修正结果仅用于诊断。在本机的 `1e-6` 门限下得到以下结果。

| CUDA 版本 | 超差分量 | 峰值绝对差 | 退出码 |
| --- | ---: | ---: | ---: |
| 原版两次，各次结果相同 | 18,572 | 0.664623618 | 2 |
| 仅在原版记录计数 | 18,572 | 0.664623618 | 2 |
| 仅移除原版对总数的覆盖 | 12,384 | 0.653853834 | 2 |
| 同时修正写入数和剩余接触的起点 | 0 | 6.85453415e-7 | 0 |

首帧第 0 个粒子起点为 (2.28125, 0.03125, 2.25)。`trace-field.log` 记录普通混合的首帧计数从 1 加到 2 又被写成 1，次帧遇洞则从 1 变成 0。`trace-overflow.log` 的首帧从 13 加到 14 又被写成 1。静态槽上限为 12。原版高度场还会将本次命中数当成已写数量，忽略已有槽占用。完整诊断按实际写入数计算剩余数量，从对应偏移继续写入普通接触行。第一分量的 X 位置在原版、仅修计数、两处均修时分别为 2.31235361、2.31013298、2.30405545，Vulkan 为 2.30405545。

两次同批原版采集逐位相同，另一次使用同一未插桩客户端的采集仅在 TGS 第 2 帧有 168 个分量相差超过 `1e-6`，峰值 0.633894488。保留各次数据与 `manifest.json` 散列，不能依据单次原版文件推断固定的静态槽顺序。直接对照原版的失败仍须报告。
