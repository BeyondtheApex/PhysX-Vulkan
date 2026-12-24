# 布料与体积交叉验证

使用固定版 SDK 5.9.1 和同一份 SurfaceVolumeClient.cpp。Run-Windows.ps1 分别编译原版和无 CUDA Vulkan 客户端，逐帧检查全部顶点、包围盒、唤醒和休眠状态，三方场景另查位姿及刚体速度。每组 16 帧，绝对误差上限 1e-6。运行故障返回 1，数值不符返回 2。

| 定义 | 场景 | 本机结果 |
|---|---|---|
| 无 | 过滤直接接触，对照四面体与三角形附件及释放 | 18560 项逐位一致 |
| TEST_DYNAMIC | 增加同时接触两类 FEM 的动态球，PGS、TGS，共享刚体反馈 | 21120 项逐位一致 |
| TEST_CONTACTS | 直接接触，分开改变穿透、平移、摩擦、接触数和附件 | 12291/25984 超差，峰值 5.83403015 |
| TEST_MIXED_FILTER | 双向元素索引、通配计数和空数组 | 3826/37120 超差，峰值 0.639805734 |

## 首差和独立控制

三方测试的七次 TGS 位置迭代曾有 308 项超差。原版四次采集一致。分别改变位置迭代数、锚点数和球距离，4 至 6 次迭代无差异，7 次首帧有差异。PxgSoftBodyCore.cpp 的外部修正用主机计算的子步倒数。VolumeMotion 让外部修正和弹性求解共用这一值后，扩展的 33792 项也逐位一致。

在 softbodyPrimitives.cu 中，sbClothVertCollision 把接触点的重心权重写入第二组坐标。PxgNarrowphaseCore.cpp 随后提交的 sb_fem_contact_remap_to_simLaunch 把前三个分量作为世界空间点投影。原版六次直接接触参考相同。把两个网格和状态整体沿 x 平移 4 后，原版首帧体积顶点 0 的 z 速度变化约 0.294 和 0.0378。Vulkan 使用真实世界点，变化约 1.49e-7 和 4.77e-7。单次无摩擦投影的权重为 (0.5, 0.25, 0.25, 0)，预期法向乘子分别为 (0.015625 − 0.125/64)/1.375 和 (0.015625 − 0.125/256)/1.375，实测 0.009943181649 和 0.0110085234。只在隔离编译 SurfaceVolumeFind.slang 时定义 PX_DIAG_SURFACE_VOLUME_REPROJECT 可复现重投影问题，仍有 952 项超差。该诊断不作为验收参考。

PxDeformableElementFilter.h 允许空 groupElementCounts 和逐组显式 0 表示通配。NpDeformableElementFilter.cpp 按体积端数组长度枚举组，长度为 0 时不生成过滤项。Vulkan 两种写法都屏蔽，16 组逐位相同。仅模式 1024、1025、1280、1281 中的空体积端计数与原版不同。跨后端应用可用每组显式 0。两项差异均保留原版失败，待兼容性决策。

直接接触使用 BV32 遍历和共享行缓冲区，最多取两种 FEM 配置上限的较小值，超限报告错误。场景接触回调、超大规模分片和稠密接触性能仍待验证。

## 同场粒子系统

粒子先预测并参加粗筛。每轮共享求解先计算粒子自接触和刚体接触，再处理布料和体积，最后统一应用粒子增量。粒子缓冲、布料和体积都在设备报告验证后发布。应用设置 eDISABLE_RIGID_COLLISION 会关闭该系统与 FEM 的接触，仍执行粒子自求解和回调。固定版 CUDA 在插入前已设置该位时仍向 AABB 管理器登记，插入后从开改为关才会移除相交对。需要一致行为的应用可在插入后关闭碰撞。

SurfaceParticleClient 用 64 个场景检查接触和过滤，TEST_DYNAMIC 再加入动态球。后者的 Vulkan 分配器用 0xcd 填充新内存，可检出粒子形状误读反序列化标志的问题。SurfaceParticleMany 另测两个系统、每系统 512 个粒子，以及容量不足后在同一场景重试。首次发现动态球偶尔没有收到反馈时，粗筛表里保留了相交对，但粒子形状标志有时是 109 或 255，导致窄相直接跳过。新建形状时初始化基类，且只对三角网格读取布料标志。

VolumeParticleClient 逐帧采集 16 帧。原版常规 PGS 对照仍失败。仅在隔离诊断中设置 CUDA_LAUNCH_BLOCKING=1，PGS 和 TGS 共 15360 个分量均与 Vulkan 逐位一致。PxgSoftBodyCore.cpp 中 PGS 的体积流等粒子输出，但粒子流可能在体积流读取结束前就更新排序位移，TGS 路径另有反向等待。该时序是可疑原因。同步诊断不能替代常规参考。TEST_PARTICLE_DISABLE 保留禁用时机对照。另可执行 volume_particle.exe --capacity，容量 1 时预期两次错误报告、双方公开数组不变，容量 3 时运行 3072 分量。容量 1 的两次试验还在溢出后保持原场景、原求解参数和全部活动粒子，只把两个粒子移出接触范围，连续 16 帧与相同位置开始的全新场景逐位比较。两种求解器共 3072 个分量以及全部相位相同。此为独立状态回滚检查，不计入原版精度通过数。

## 持久过滤回调与体积重映射诊断

FemFilterCallbackClient.cpp 以同一客户端构建 CUDA 和 Vulkan 两份程序。默认 24 组跟踪 pairFound、statusChange、pairLost、移除标志和双方运动，完整 6880 项。添加 TEST_FEM_FILTER_UPDATES 后单独覆盖两块布料的 PGS 与 TGS、自适应更新与每步一次强制更新。16 组共 4928 个分量，19712 字节，CUDA 参考 SHA256 为 93F89158FF4D99B163D99DCE3BE32CBCD6CA3BF7778F0C461A4C120745CA6A38。RTX 3070 Laptop 的全部结果逐位一致。配对状态改变时保留自适应更新的时间表，强制刷新历史会令先抑制后启用模式提前产生碰撞。

在 MSVC x64 开发者终端使用独立空目录。参数依次为原版 CUDA Ninja 构建目录、TEST_CONTACTS 原版程序、全新输出目录。可选参数分别指向默认过滤回调程序和 TEST_MIXED_FILTER 程序。所有输入均采用官方 SDK 构建。下例中的程序名可按实际构建路径替换。

```powershell
python SurfaceVolumeDiagnostic.py D:/physx/out/cuda C:/stock/surface_volume_contacts.exe C:/diagnostics/mixed-01 --callbacks C:/stock/fem_filter_callback.exe --filters C:/stock/surface_volume_filter.exe
C:/vk/surface_volume_contacts.exe C:/diagnostics/mixed-01/remap/contacts.ref
C:/vk/surface_volume_contacts.exe C:/diagnostics/mixed-01/both/contacts.ref
C:/vk/fem_filter_callback.exe C:/diagnostics/mixed-01/remap/callbacks.ref
C:/vk/surface_volume_filter.exe C:/diagnostics/mixed-01/remap/filters.ref
```

remap 仅把 sbClothVertCollision 的第二组坐标换成最近点世界位置。both 另在首次 TGS 预积分后允许布料边界更新，复用 SurfaceLinkBoundsDiagnostic.py 的独立编译。上游 ScDeformableSurfaceSim 使用网格局部边界，FEMCloth.cu 的 cloth_preIntegrateLaunch 对 TGS 清掉 updateContactPairs，cloth_refitBoundLaunch 因此提前退出。模式 17 同时移动双方实际位置，原版直到第二步才触发过滤器。独立控制仅移动体积网格仍延迟，仅移动布料网格即可在首步触发。

保留实际上传边界，布料外部法向按 sm86 先舍入 x 平方再融合 y 和 z。普通原版直接接触仍有 12291/25984 超差，过滤回调 406/6880 超差，元素过滤 3826/37120 超差。remap 下分别为 742、0、3826，直接接触超差集中在模式 17，元素过滤集中在空体积计数。both 的直接接触 25984 项 0 超差，峰值 2.98e-8。独立诊断不替代原版记录。
