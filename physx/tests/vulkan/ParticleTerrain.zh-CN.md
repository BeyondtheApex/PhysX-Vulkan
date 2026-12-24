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
