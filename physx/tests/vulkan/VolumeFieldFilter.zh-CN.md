# FEM 体积与运动高度场的元素过滤

在固定提交 4f5f47733d72bc0966af6b1e469eb76acbae7d69 上，`gpunarrowphase/src/PxgNarrowphaseCore.cpp` 的三角网格路径传入刚体与软体过滤表。高度场路径没有传表。`CUDA/softbodyPrimitives.cu` 的三角网格接触会查询刚体节点和编码后的四面体索引。相邻的 `sbHeightfieldCollision` 未执行这一步。

## 复现

在 x64 MSVC 开发终端提供 CUDA 和 Vulkan SDK。使用同一份官方 Release Ninja 构建与当前 Vulkan 构建，保留编译数据库、库和对象。给出一个不存在的输出目录。省略 `--arch 86` 会沿用原构建架构。参考目录须有 `volume-driver-filter-v1.ref` 与 `volume-driver-field-mask-v1.ref`。

~~~powershell
python -B engine/physx/tests/vulkan/VolumeFieldFilter.py out/cuda out/current/vk out/m148/refs out/new-field-probe --arch 86
~~~

脚本为两套 CUDA 运行库分别建立目录。只在独立控制中重新编译上述两个文件，让高度场接触通过相同的刚体节点和四面体编码调用既有查找函数。未更改几何、求解顺序、步长或参数。Vulkan 加载正式 DLL，运行完整的 DriverFilter 公开场景，在执行原始比较之前转储逐帧状态。返回码 7 表示该 Vulkan 轨迹未通过原版对照。脚本返回 0 只表示两轮独立修正控制满足 1e-5 限制。原始比较保留在 controls.json 的 raw_exit、vs_raw 以及 vulkan 下的日志中。

## RTX 3070 Laptop 实测

64 个模式各 32 帧，读回每帧 72 个分量。原始客户端仅创建一个过滤器。重插客户端同时以相反的端点顺序创建重复过滤器，在帧 1 释放重复项并将作为过滤目标的运动驱动体移除再插入。两套客户端均在帧 4 释放主过滤器。Vulkan 保留对重复项、重插和释放端点的检查。两轮结果相同。

| CUDA 运行方式 | 对原始参考超差 | 对 Vulkan 超差 | 对模式 48 至 51 形状屏蔽控制超差 |
|---|---:|---:|---:|
| 原版，普通和重插 | 0 | 5332 | 5332 |
| 独立查表，普通和重插 | 5332 | 0 | 0 |

原版两种调用顺序的结果与冻结参考逐位相同。首差在模式 48 帧 0 字 0，只有模式 48 至 51 超差，峰值 0.44611223。独立查表与 Vulkan 全部 147456 项逐位一致，SHA-256 为 `ddeaf725bc9e8b86432885a82391f011e88a573b5d2c0393ebdcaab0ccd26397`。

在这四个模式中，目标只有一个碰撞四面体，目标驱动体只有一个碰撞形状。过滤四面体 0 后它们之间的有效接触数应为零，其他物体和重力仍然作用。因此仅在前四步关闭目标形状可以作为独立控制。该控制的 9216 项与独立查表和 Vulkan 逐位一致。多四面体中只屏蔽一部分不能由关闭形状验证。建议保留 Vulkan 逐元素过滤并公开兼容性差异，原版失败仍须单独裁决。
