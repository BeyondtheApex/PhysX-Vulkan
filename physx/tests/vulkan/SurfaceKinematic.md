# 布料和运动学刚体

运行 Run-Windows.ps1 的 SurfaceKinematicClient。CUDA 版写入新文件，Vulkan 版读取同一原版文件。Vulkan 版支持 --device 序号。测试覆盖 PGS 和 TGS、转动、质心偏移、轴锁、停动和移除重入。每个形状有 16 种模式、每种 16 帧，每帧对照布料的三个数组、包围盒、睡眠状态和刚体姿态及速度共 57 个分量。门限为绝对误差 1e-5。

每次写文件使用独占新建。原版正常路径采集 116736 个分量。运动学高度场先放刚体，再放布料。Vulkan 额外对调这两者的入场顺序，并再次核对同一份原版数值，共 131328 个分量。任一项失败均返回非零并计入集成失败。

## 复现原版故障

在原版可执行文件目录单独运行下列命令。此顺序可能导致本进程的 CUDA 上下文失效，输出不可作为参考。使用新的输出路径。

```powershell
compute-sanitizer --tool memcheck --show-backtrace no --print-limit 3 ./surface_kinematic.exe fault-only.bin --cloth-first-heightfield
```

3070 Laptop 上原版正常路径两次 SHA256 均为 90fce8f9435c653b39df51c1d0153faad15e3ae229a76183cc9bcf0229a3a086。故障顺序失败于 cloth_heightfieldContactGenLaunch 的 femClothPrimitives.cu:3686。高度场中相通过 LoadShapePair 排列端点，接触生成则固定将第二端当作高度场，读取 heightfieldData[1] 时地址为 0x4。移除测试几何构建过程的临时静态体入场步骤也会复现。

## 诊断与验收

独立诊断只重编原版之外副本的两个翻译单元。第一步仿照同文件 cloth_meshContactGenLaunch，用 particleOrSoftbodyId 识别布料，由此同时确定 shapeRef 与 transformCacheRef。修正后故障顺序可运行，输出与原版刚体先入场的高度场段逐位相同。第二步仅在 femClothHFMidPhase.cu 的私有 heightfieldUtil.cuh 将 miny 和 maxy 的四处 PxU32 改为 PxReal，保留负高度。加不加精确顶点的重心保护都得到同样结果。

原版高度场每种入场顺序有 2003/14592 项超差，峰值 0.0667483658。最早差异在模式 4 第 0 帧的第一个顶点 z，CUDA 为 0.00791819207，Vulkan 为 0.00780726457。该模式首次包含负高度。两处修正后诊断对照 0/14592 超差，峰值 5.36441803e-7。其他七类形状对原版全部通过，最大误差 9.53674316e-7。上述诊断不进入原版参考或成功判定。建议保留对负高度的正确几何处理，兼容性仍待验收。

## 接入边界

使用普通 PxRigidDynamic 并开启 eKINEMATIC，以 setKinematicTarget 驱动。Vulkan 对抵达本步求解阶段的质心速度和角速度建立只读输入，每次 TGS 位置迭代后更新累计位移。每个运动学体额外占用 80 字节，存在运动学接触形状时每条预留接触行增加 16 字节。静态场景没有上述存储或额外派发。触发器、未支持的配对标志、双向动态反馈、与粒子或体积混合仍拒绝。体积的运动学接口与此处不同。
