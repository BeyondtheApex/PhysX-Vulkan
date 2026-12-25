# Vulkan Direct 设备模式

格式 207。适用于 Vulkan 动力学场景。此功能仍在开发，尚未达到全量 CUDA 对照和跨厂验收条件。

## 接入

场景使用 `eGPU` 粗筛、`eENABLE_GPU_DYNAMICS`、PCM 和 PGS 或 TGS。显式设置 `eENABLE_DIRECT_GPU_API` 后 SDK 会自动设置 `eDISABLE_SLEEPING`。需要加速度时加上 `eENABLE_BODY_ACCELERATIONS`。显式使用 `PxCreateVulkanScene` 可以选择共享设备。隐式设备请用 `PxGetVulkanSceneContext` 取得实际上下文。先完成一次成功的 simulate 和 fetchResults，之后在两帧之间持有独占场景访问权。更换对象或重插后重新获取设备索引。

| 操作 | Vulkan 入口 |
|---|---|
| 刚体读写 | PxGetVulkanRigidDynamicData、PxSetVulkanRigidDynamicData |
| 关节树的尺寸、读写和计算 | PxGetVulkanArticulationGPUAPIMaxCounts、PxGetVulkanArticulationData、PxSetVulkanArticulationData、PxComputeVulkanArticulationData、PxSubmitVulkanArticulationData |
| 约束和接触 | PxGetVulkanD6JointData、PxCopyVulkanContactData |
| SDF 查询 | 见 [请求布局](../../include/PxVulkanDirectGPUAPI.h) 的 PxVulkanSDFQuery |

原来的 `scene.getDirectGPUAPI().getArticulationGPUAPIMaxCounts()` 仍可使用。接受 CUDA 设备指针或 CUevent 的旧函数在 Vulkan 场景返回错误。使用同一设备的 VkBuffer、字节偏移、容量和可选二进制 VkSemaphore。带信号的异步读取完成后检查状态字。保留相关缓冲和信号量直至请求完成。不要把设备地址强制转换为 Vulkan 句柄。

## 状态与兼容性

普通 Vulkan 场景继续更新 SDK 刚体，允许主机设置速度和位姿。Direct 场景下，初始化后由设备持有运动数据。使用上面的读写接口。SDK 加速度 getter 返回零，每个场景警告一次。不要从刚体或连杆的主机 getter 读取仿真输出。运动学目标可作为求解输入，Direct 速度记录保留显式设备写入。原版 ScFiltering.cpp 会去掉 CPU 接触通知标记，使用 GPU 接触快照。普通场景的 CPU 回调测试仍独立运行。

在允许恢复的混合求解中，保留上一帧刚体缓冲。接触容量失败后不消耗本次载荷。关节树按稳定索引从上次发布的缓冲读取，验证成功后才交换结果。场景仍需上传主机描述和路由表，读取事务状态及形状变换、包围盒等内部缓存。已有形状缓存路径仍会把每个活动形状的 64 字节结果传给主机。新对象在首次成功求解前可能使用 SDK 初始值。同步写入仍需等待事务验证，尚不能宣称消除全部主机传输或同步。CCD、复杂形状编辑、异步生命周期和跨厂性能仍需继续检验。

## 异步命令

Direct 预热后，使用 PxSubmitVulkanArticulationWrite 提交关节位置和速度、根位姿和线角速度、关节力、驱动速度与位置、连杆力与力矩及四类肌腱数据。新树需要先完成一次仿真。必须提供独立状态字、二进制完成信号，completionStatus 置空。返回 false 表示未提交。返回 true 时等信号后读取状态，非零整批拒绝。提交之间同队列有序，模拟及销毁回收在途资源。姿态和速度需要显式 eUPDATE_KINEMATIC 或下一步模拟传播到子连杆。PxSubmitVulkanArticulationData 可排队提交 eUPDATE_KINEMATIC。用同一入口提交其他计算时，应先完成运动编辑。需要紧接写入提交计算时用 PxSubmitVulkanArticulationUpdateAndCompute，在同一事务中更新选中树并计算。设备读取按队列顺序可见，内部形状与边界最迟在下次仿真前发布。参见 [事件链](ArticulationEventClient.cpp)。

刚体用 PxSubmitVulkanRigidDynamicWrite，支持已驻留动态和运动学刚体的位姿、线速度、角速度、力、力矩，信号、状态字及调用时机同上。刚插入且未完成一次模拟的对象会令整批以位 24 拒绝。新对象在首次成功求解前请用 PxSetVulkanRigidDynamicData。异步位姿以提交时的形状计算包围盒。信号完成后设备状态可读，主机内部形状缓存最迟在下一次模拟的宽相之前发布。每个在途位姿请求有独立形状缓冲，期间移除和修改的形状会使相应旧结果失效。切换至运动学后，只保留切换后成功写入的相应通道。每个在途请求占用独立描述符、命令缓冲、节点表和临时设备存储。提交方应按帧限制在途数量，避免显存峰值随队列深度增长。

## 回归

`Run-Windows.ps1` 对同一份原版参考分别执行普通模式及十个 `_device` 客户端。运动学、载荷、质心、重绑、主机目标共 119808 项逐位相同。普通模式重绑及主机目标的 8 和 28 项差异仍保留。关节重排和碰撞两组共 9344 项逐位相同，连续驱动 9408 项逐位相同，矩阵 18816 项峰 1.36e−7，状态 14240 项峰 5.96e−8。多腱重写的独立诊断当前失败。

`SurfaceParticleMany.cpp` 在原有场景外增加四轮 Direct 恢复测试。使用预先写入的 0.03125 速度增量，核对失败时的刚体速度、加速度、质量矩阵、关节速度、D6、接触及摩擦。重试后竖直速度 0.0390625，角速度 0.015625。四轮共 131776 个布料及粒子分量与原版控制逐位一致。原有插入前禁用场景的 197 项超差仍报失败。

调用 PxSubmitVulkanArticulationData 提交 eCORIOLIS_AND_CENTRIFUGAL_COMPENSATION 前，必须启用 Direct、所有在场树均完成驻留且没有待传播的运动学写入。每次插入新树后先完成一次模拟。设备数据指定的树集合在 GPU 上整批验证，成功后才向后续读取公开重算的连杆速度，失败时保持原速度。需要主机回执或尚未驻留时使用 PxComputeVulkanArticulationData。异步请求不能用来替代 eUPDATE_KINEMATIC。
