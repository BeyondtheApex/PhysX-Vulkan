# 本次合并的接口与构建变化

## 外部 Vulkan 设备

原主分支 `5e8eeb24` 的 `PxVulkanExternalDeviceDesc` 到 `enabledFeatures` 为止。`601a0469` 把三个指针大小的回调表加在尾部。旧入口仍按引用接收描述符，无法判断旧客户端是否提供了这些字节。直接载入该版 DLL 有越界读取风险。

审查修正 `d1bc4f75` 恢复旧结构和旧入口。**使用已发布预览版头文件的调用方继续使用** `PxCreateVulkanContextFromDevice(foundation, desc)`。原有所有者引用、队列锁和特性声明不变。

**若曾尝试集成分支的 `desc.buffers`，请改用新头文件重新编译。** 将 `user`、`bind` 和 `release` 移到独立配置中，使用显式入口。经旧入口传入的描述符不再配置分配器。新功能可按 `PX_VULKAN_BUFFER_ALLOCATOR` 判断头文件支持度，运行时也要装载匹配的动态库。

```cpp
physx::PxVulkanBufferAllocator allocator{};
allocator.user = user;
allocator.bind = bindBuffer;
allocator.release = releaseBuffer;
auto* context = physx::PxCreateVulkanContextFromDeviceWithAllocator(
    foundation, desc, allocator);
```

回调签名和约束见 [PxVulkanDevice.h](../../physx/include/PxVulkanDevice.h)。上下文复制回调表，应用必须保证回调状态、设备、队列及 owner 存活。提交给 SDK 的子分配必须满足设备、类型、大小、对齐及范围不重叠条件。要求映射的内存需主机一致，指针至少 16 字节对齐。包含失败路径在内，SDK 在销毁对应缓冲区后归还每个非空 token。回调不得抛出异常或重入 SDK。外部子分配绕过内部场景复用池，统计中的逻辑需求量无法表示整块外部分配的峰值。

## 已构建 DLL 的接口

通过 MSVC 14.44 的 `dumpbin /exports /dependents` 核对[按名称导出和加载依赖](evidence/libraries.json)。预览、旧主干、独立候选与最终重建四组均检查 PhysX、Common、Cooking 和 Foundation 库。最终的四库没有新增 CUDA 库加载依赖。旧主干和预览的四库导出名称均保留。主库 233 个名称增长到 241 个，其余三库仍为 558、55、164 个。

新增项为 `PxBeginVulkanSceneReuse`、`PxEndVulkanSceneReuse`、`PxReadVulkanScene`、`PxReadVulkanSceneBatch`、`PxReadVulkanSceneInputs`、`PxCopyVulkanComputeIntervals`、`PxResetVulkanComputeStatistics` 和上述带分配器的工厂。旧主库有 96 个原有导出的序号发生变化。使用导入库或按名称查找函数，不要在自定义加载器中固定序号。仅核对导出名称不能证明所有 C++ 布局和跨编译器 ABI 兼容。

独立候选和完整重建的 `physx/` 源树相同，四库名称及序号一致，DLL 和 .text 段散列不同。两套构建的字节不可互换作同一份数据。归档按实际 DLL 记录不同版本和运行窗口，原预览的对照客户端也另作检查。

## 渲染器和异步消费

* [读取批次接口](../../physx/include/PxVulkanDirectGPUAPI.h) 的同步提交可以包含刚体、接触以及 D6。异步仅支持刚体，必须使用同一设备上已启用的时间线信号量。外部消费者检查设备状态字后再使用数据。保留索引、输出、前后命令、信号量等对象到信号完成。由调用者串行分配合法且递增的值。
* 仅明确的参数拒绝可以确认没有提交。提交后的主机等待失败会返回 false，即使后续确认围栏退休，二进制等待也可能已经消费，时间线也可能已经到达指定值。检查实际状态后再恢复。若设备丢失，按设备丢失路径处理。长时间无法查询已提交围栏且设备也未报告丢失时，退休逻辑可能持续等待。不可在飞行中强行回收。
* 复用窗口仅供同一上下文同一信任域使用。窗口开始、结束、重置统计时需独占访问，先排空使用旧数据的外部命令。内存上限与命令池数量分开约束。复用内容未定义。实现未代管渲染器的跨队列所有权转移、缓存失效和帧间同步。
* 时间戳环保存最近 128 对已登记的计算时间戳。不同线程的登记顺序可能不同于提交顺序。区间和、主机等待和外部提交会互相重叠，不能相加推算整帧忙时或空泡。[消费端复测](../../physx/tests/vulkan/perf/consumer/Consumer.zh-CN.md) 单独区分真实帧和固定快照。

## 构建及验证

本次未提高 Vulkan 最低版本，仍用 Vulkan 1.2 目标校验后端 SPIR-V。分块着色器的 32、128 等本地大小是工作组配置。它们不等于设备的 subgroup 宽度。目标 RX 9070 XT 与 Intel 仍需分别验证边界选择、共享内存、局部路径、同步和性能。

Windows 中文控制台曾在 MSVC 依赖扫描中产生编译器消息前缀编码不匹配，导致 Ninja 无法可靠跟踪生成的着色器头。[Run-Windows.ps1](../../physx/tests/vulkan/Run-Windows.ps1) 在 936 代码页下临时切换到 65001，离开构建段时恢复原值。在另一个旧分支上复现时可在单独的开发者 PowerShell 中先执行 `chcp.com 65001`。更换编译器、代码页或工作树请使用新构建目录。

离开构建段以后的应用着色器编译也可能影响终端。本机独立调用 `slangc -version` 就会把共享控制台的输入、输出代码页都改为 65001。用 [Rebuild.ps1](../../amd/Rebuild.zh-CN.md) 测当前源码时，外层脚本会在子进程结束后分别还原。底层脚本单独运行时没有这层保护。

旧发行包、M210 和 CUDA 参考不随源码改动。用 [PrepareOffline.py](../../amd/Transport.zh-CN.md) 离线转移时，脚本分别核验两棵源码树和数据附件。已发布预览程序的结果只代表预览版。
