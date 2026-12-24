# Vulkan 后端开发记录

目标基线为 PhysX SDK 5.9.1 的 `4f5f47733d72bc0966af6b1e469eb76acbae7d69`。上游参考副本位于 `D:\physx\upstream\PhysX`，改动在 `D:\physx\engine` 的 `vulkan` 分支。范围覆盖原 CUDA 功能和既有接入语义。下面的验证记录只代表对应代码路径。

## 其他 Windows 显卡离线验证

先在干净提交上运行下方完整 CUDA 对照和独立 Vulkan 构建，再在工作区根目录执行以下命令。打包脚本读取当前工作树版本与已有构建产物，不能仅凭 Git 提交号证明二进制来源。切换分支或修改测试后务必重建并更新参考文件。

```powershell
& ./engine/physx/tests/vulkan/Run-Windows.ps1 -OutputRoot D:/physx/out/standalone -OfflineReference D:/physx/out/cuda
python -B ./engine/physx/tests/vulkan/MakeValidationKit.py ./out/physx-validation.zip
```

[目标机说明](tests/vulkan/ValidationKit.md)包含运行环境、选卡方法及结果字段。包内使用现有场景比较程序和求解器测试二进制。默认模式保留隐式设备选择，带 `--device N` 时显式创建独立上下文。两种模式都拒绝软件 CPU 设备。包内没有 CUDA DLL 或工具链。

在一次完整重建与已有 CUDA 快照的对比中，粗筛、粒子预测（当时的格式 1）和求解器文件的哈希一致。场景轨迹有 248 行原始文本不同，其中 244 行为高度场多点接触的第二个面编号字段，另四行是 `t` 和 `T` 中两个报告交换顺序。`compare_scenes` 对候选侧要求非填充的面编号，直接将 CUDA 轨迹当作候选时会在第 3,360 条场景记录失败。同一份 Vulkan 输出分别对新旧 CUDA 参考运行该比较器，两次均通过。保留每次生成的原始顺序，按现有字段与事件规则比较。

## Vulkan 创建失败与重试

[上下文和缓冲区](source/vulkan/Context.cpp)在 Vulkan 调用失败时不保留驱动写入的无效句柄。分配、绑定或映射失败均释放此前取得的资源，只有整次创建成功才设置容量与间接调度标志。已有缓冲区须先完成使用再显式释放或通过临时对象替换。

[计算管线](source/vulkan/ComputePass.cpp)在临时对象中构建命令池、同步对象、描述符和管线。只有全部成功后才一起替换旧资源及备用描述符，便于多管线初始化在中途失败后重试。调用方仍须确保替换前旧管线没有未完成的提交。

[独立故障注入](tests/vulkan/ResourceRegression.cpp)覆盖实例与设备创建、四个缓冲区创建步骤和十一个计算管线步骤。测试在指定调用返回内存不足并改写输出，核对错误回调和失败后状态。每次重试后通过主描述符执行真实 TGS 速度归约，有旧管线时还分别通过两个旧备用描述符执行，共 31 次，检查速度和活跃位清零。另对只做传输的命令资源注入 3 次失败，对体积仿真与碰撞数组的成对分配注入 12 次失败，再进行 6 次逐字节 GPU 往返。钩子只在独立测试中编译。尚需验证真实内存压力、运行中设备丢失与跨线程资源竞争。

## GPU 粒子预积分、空间哈希与排序

[粒子计算](source/vulkan/ParticlePredict.slang)和[调度](source/vulkan/ParticlePredict.cpp)使用 128 线程工作组，按容量二维展开。状态、参数与工作区共三个存储缓冲区。实际活跃数、相位组和材料由 GPU 读取。验证调度检查设备计数、材料索引、非有限数和网格坐标转换范围，错误按位累积。后续调度只在状态有效时写入位置、速度、原位置、位移累积、接触计数、12 个单向接触力槽、哈希和源索引。每个粒子独立生成投影与哈希，弥散粒子无需分配普通粒子的接触力槽。未激活的弥散槽使用空单元标记并保留其源索引。

[参考驱动](tests/vulkan/ParticleReference.cu)直接链接未改动的 `particlesystem.cu.obj`，调用两种预积分和两种哈希内核。[设备本地回归](tests/vulkan/ParticleRegression.cpp)含 42 组，容量为 1、31、128、129、1,025、65,539。覆盖 PGS 与 TGS 投影、每轮外力开关、固定粒子、五种材料、相位标志、负坐标、边界、弥散粒子部分活跃与全空、有无单向接触计数。普通粒子先对速度乘时间步的位移舍入，再乘投影系数加到位置。直接用融合乘加时有 8,542 个位置分量差异，最大绝对差 `1.90734863e-6`。保留中间舍入后本机 7,487,704 个分量与全部工作区逐位一致。七个无效批次确认除状态字外不写入。该集合要求逐位相等。

[网格排序与重排](source/vulkan/ParticleOrder.slang)接在同一个命令缓冲区内。每轮按四位数字分桶，用共享内存的四个 32 位字记录一个桶内 128 个位置。按桶和工作组顺序扫描计数，再对较小位置做位计数得到稳定排名，不要求 32 线程子组。同一轮读写的键值区互不重叠，临时区复用尚未发布的属性空间。按网格有效位数选择偶数轮，未激活的弥散粒子排在末尾。最后生成起止位置、正反索引、排序后位置、速度、原位置、相位和位移。当前全局桶前缀在单个工作组上计算，大规模性能仍需验证。

扩充回归到 56 组。新增 8,193 个粒子共用一个单元及 4,095 个粒子分布到 512 个单元的用例。对照链接上游 `radixSortImpl.cu.obj`，执行完整八轮排序并调用 `ps_reorderDataAndFindCellStartLaunch`。本机 8,864,016 个浮点分量和 33,107,242 个排序输出字逐位一致，同时验证同键顺序、反向索引与单元范围。该阶段使用文件格式 3。

[自碰撞邻域](source/vulkan/ParticleNeighbors.slang)复用排序键还原单元坐标。线程按照 z、y、x 的邻域顺序遍历 27 个单元，再按排序后的位置枚举候选，按相位组、自碰撞标志、静止姿态距离和当前距离过滤。各粒子的槽按活跃粒子数跨步写入，不需要跨线程争抢输出位置。设备端会检查静止姿态缺失和非有限坐标。预积分、哈希、排序、重排和邻域查找可记录在同一命令缓冲区内，应用应在使用结果前检查状态。

格式 `PhysX-4f5f4773/Particles/4`，调整了密集样本的初始状态，并加入 `ps_selfCollisionLaunch` 对照。普通粒子覆盖 8、33、48、96 四种邻域上限。3,793,100 个邻居条目中，49,152 个粒子的邻域超过 32 条，逐项比较计数、顺序、冲量清零和未用槽位均一致。整个批次同时复查上述位置、速度与排序输出，九种失败输入均验证除状态字外原值不变。原版会在达到指定邻域上限时停止搜索。设备缓冲区不够容纳指定上限时 Vulkan 拒绝录制，不会缩小上限。

[CUDA 弥散势单邻居实验](tests/vulkan/ParticlePotentialProbe.cuh)在同一粒子仅有一个有效邻居时，将第二个未使用的槽设成 1 和 2。两个索引始终指向有效粒子。原版 [calculateDensityAndPotential](source/gpusimulationcontroller/src/CUDA/particlesystem.cu) 在读入首邻居位置后先增加偏移量，再使用新偏移读入首个速度。实验中密度均为 0.25，第二个势分量均为 0.5，速度散度从 2 变为 4。该实验仅记录原始行为，不将未使用槽位的内容设为 Vulkan 合约，不改变邻域对照文件。Vulkan 读取同一个有效邻居的位置和速度。[独立测试](tests/vulkan/ParticleDensityRegression.h)把未使用槽分别置为 1、2 和无效索引，三个结果均为 2。另测重合位置、九种错误及恢复。

[密度调度](source/vulkan/ParticleDensity.cpp)和[材料、密度与弥散势着色器](source/vulkan/ParticleDensity.slang)直接使用设备上的排序结果、邻接表和相位映射。一个工作线程负责一组派生材料参数或一个粒子，按邻域顺序在寄存器中累积。保留边界密度、非流体粒子跳过、静止粒子散度规则、关闭自碰撞和只在指定轮次计算弥散势的行为。三次调度依次计算材料、求密度与势、发布结果。错误保留输出，临时计算区域可被覆盖。发布的法线第四分量为邻居权重。

格式 `PhysX-4f5f4773/Particles/5` 增加[密度对照](tests/vulkan/ParticleFluidReference.cuh)。主参考直接调用固定提交的 `ps_updateMaterials` 和 `ps_calculateDensityAndPotentialLaunch`。为避免原版通过无效索引读取速度，仅在单邻居的原始密度测试中把未用的第二槽设为当前粒子。独立的邻域对照保留全部原始哨兵。补充对照在构建目录从同一提交生成，仅把首次速度查询的下标从 `offset` 换成 `p`。两次结果中除速度散度外的任何变化都导致参考生成失败。

本机 2,176 个材料派生分量、317,000 个法线和权重分量、158,200 个密度约束值、78,940 个势的第二分量与原版逐位一致。78,940 个散度值中 30,174 个与原版不同，最大绝对差 1,126,106.12。全部散度值与索引修正对照逐位一致。此差异会影响弥散粒子的生成，不能计入原版逐位一致项。

[粒子约束求解](source/vulkan/ParticleSolve.slang)按邻域原顺序计算同相流体、异相流体和颗粒接触。保留黏度、内聚、表面张力、CFL 限制、质量比例、摩擦和黏附。先暂存 Jacobi 修正量和冲量，再按权重和松弛系数计算新累积位移，最后提交。固定粒子保留已有冲量。更新速度、排序位置和排序位移时先检查整个批次，通过后才写回并清零累积量。保护范围以阶段为单位，更新失败不会撤销已完成的约束求解。8 种异常输入的写回边界及恢复有独立测试。

[调度接口](source/vulkan/ParticleDensity.h)的 `updates=0` 在单次求解后保留累积位移，供耦合约束使用。正值指定连续求解和更新的轮数，复用同一套描述符，第二轮起不再生成弥散势。每轮仍重新计算密度。调用方指定步长、约束系数、松弛系数和是否跳过位置修正。普通粒子工作区需要 `max(4+8*groups+15*n,4+4*groups+16*n+2*n*limit)` 个 32 位字，n 为容量，limit 为指定邻域上限。超出单个存储缓冲区范围会拒绝录制，大容量分片尚待实现。

格式 `PhysX-4f5f4773/Particles/7` 使用原版 `ps_solveDensityLaunch`、`ps_applyDeltaLaunch`、`ps_updateParticleLaunch`。恢复原始邻居索引和密度结果后再求解，修正散度的对照不参与求解。单次 Jacobi 输出和累积位移各 1,266,256 个分量，冲量区 12,072,376 个字（含未用槽位），本机逐位一致。12 组连续测试分别执行 4、5 或 6 轮，合计 60 轮。轮间不经过主机读回，最终排序粒子状态、清零区和接触冲量共 8,415,736 个字与 CUDA 逐位一致。另检查弥散势保留、跳过位置修正、逆质量和映射未被改写。该循环单独验证粒子间约束，没有穿插刚体或 FEM 求解与 TGS 子步推进。

[子步、速度混合和回写](source/vulkan/ParticleFrame.slang)对照原版 `ps_stepParticlesLaunch`、`ps_finalizeParticlesLaunch` 和 `ps_integrateLaunch`。TGS 第一次从排序后的原始位置推进，此后从当前位置推进。只有位置迭代调用 step，速度迭代结束后才按位移推断的速度做混合，开启逐轮外力时跳过混合。限速时先得到舍入后的单位向量，再乘速度上限。位置和累计位移分别用融合乘加。回写时按位移阈值、锁轴和逆质量选择输出，检查两张索引表互为逆映射，避免两个线程写到同一槽。独立回写允许传入非零速度修正，按权重平均后清零动态粒子的修正。

格式 `PhysX-4f5f4773/Particles/8`。32 组[独立测试](tests/vulkan/ParticleFrameRegression.h)逐步比较 10,130,048 个子步状态字、5,065,024 个帧末混合状态字和 6,331,536 个积分结果及工作区字，本机均与[原版 CUDA](tests/vulkan/ParticleFrameReference.cuh)逐位一致。另有 9 种异常及恢复测试。为分离运算误差，独立测试也直接调用混合内核验证非 TGS 输入，并为积分传入专门构造的非零速度修正。

[组合测试](tests/vulkan/ParticleRegression.cpp)在同一命令缓冲区串联预积分、排序、邻域、子步、密度求解、更新、速度混合和无外部速度修正的回写。12 组输入的排序状态、原始顺序状态和冲量共 9,011,704 个字逐位一致。比较对象仅为粒子间接触。TGS 样本取 4 个位置子步，其余迭代仅求解和更新。普通样本直接在预积分结果上求解。固定测试系数由调用方传入。此路径未执行粒子与刚体、可变形体或单向接触的约束，也没有引入涡量修正。组合测试不比较原始速度散度，该差异仍由独立测试跟踪。

格式 `PhysX-4f5f4773/Particles/9` 增加涡量对照。[涡量约束](source/vulkan/ParticleVorticity.slang)在帧末速度混合后、原始顺序回写前执行。第一轮按相邻流体的位置和速度计算旋度及大小。第二轮只累加相同相位的旋度大小梯度，归一化后与当前旋度做叉积，乘以帧步长、静止密度倒数及材料涡量系数。旋度和速度修正复用 Jacobi 临时区。积分读取修正和权重，完成后清零可动粒子的修正。独立调用时检查工作区状态字 0，失败时暂存结果不可用。

5.9.1 的 `ps_vorticityConfinementLaunch` 在预取下一个位置时仍通过旧索引读取速度。邻居序列 A、B、C 对应速度序列 A、A、B。这里全部索引有效，Vulkan 保留原版配对。两邻居诊断用例的旋度 z 分量为 0.5，若同索引配对则为零。另测 4 种无效输入和恢复。速度修正从正零开始累加，保留 CUDA 结果的零符号。

原版 `ps_vorticityConfinementLaunch` 和 `ps_solveVelocityLaunch` 对照中，旋度与大小、速度修正与权重各 1,266,256 个分量逐位一致，含 130,041 个非零旋度坐标分量和 28,887 个非零速度修正坐标分量。组合测试增加帧末旋度和涡量约束，9,210,360 个字逐位一致。此测试不覆盖弥散粒子的生成、耦合约束或公开粒子系统调度。

[PBD 材料公开接口](source/physx/src/NpPhysics.cpp)在 Vulkan 无 CUDA 构建中复用 SDK 的 `NpPBDMaterial`、材料池、主表和事件队列。保持 `PxPhysics::createPBDMaterial`、分页枚举、引用计数及属性访问方式不变。每个场景在 `syncMaterialEvents` 时将事件应用到自己的低层材料表。未启用 CUDA 或 Vulkan 时仍保留原有行为。[公开接口测试](tests/vulkan/ParticleMaterialRegression.h)在原版 CUDA 和 Vulkan 各运行一次，创建 257 个材料，中途和全部创建后分别建一个 GPU 场景，核对 12 个属性的修改，交替推进两个场景，在事件尚未全部处理时释放并重建 129 个材料，最后释放全部材料并检查主表为空。此测试检查公开行为及两场景的事件处理能否完成，未对低层副本做逐字段读回。

[Vulkan 粒子缓冲区](include/PxVulkanParticleBuffer.h)使用显式上下文。用 `PxCreateVulkanParticleBuffer(physics, capacity, context)` 和 `PxCreateVulkanParticleAndDiffuseBuffer(physics, capacity, diffuseCapacity, context)` 替换需要 CUDA 管理器的两个工厂调用。返回类型继承原有粒子缓冲区接口，可继续设置活跃粒子数、更新标记、名称及弥散参数。新建时，扁平数组起始位置和活跃弥散粒子数均为零。解绑会重置起始位置，弥散计数和对应的设备数组保留在缓冲区内。常规容量必须为正，弥散容量允许为零。设备范围或分配失败会拒绝创建。

应用应保留带类型的 Vulkan 缓冲区指针，通过 `getVulkanViews()` 借用独立的 `VkBuffer`。位置和逆质量、速度、弥散位置和寿命、弥散速度沿用 `PxVec4`，相位沿用 `PxU32`。弥散容量为零时两个弥散句柄为空。原 CUDA 设备指针访问器报告 `eINVALID_OPERATION` 并返回空值。用 [PxSubmitVulkan](include/PxVulkanDirectGPUAPI.h) 提交命令，调用方负责录制访问屏障，并在释放缓冲区或关闭 SDK 前等候应用提交完成。SDK 拥有内存和句柄，缓冲区持有上下文引用。

[应用侧测试](tests/vulkan/ParticleBufferRegression.h)对 513 个常规粒子和 257 个弥散粒子的设备数组逐字写入和读回，同时检查零弥散容量、越界拒绝、引用保活及内存释放通知。SDK 关闭时自动回收未显式释放的 Vulkan 缓冲区。此测试没有向粒子系统添加缓冲区。

[PBD 参数](source/vulkan/ParticleParameters.cpp)使用上游形状默认值、有效迭代数及 GPU 偏置系数。静止密度沿用上游主机端几何采样，不接触模拟粒子。仅在接触距离或流体静止距离改变时重算。按原始 z、y、x 顺序取最多 2,048 个样本，再计算密度、约束和表面张力比例。半径比很大时二分定位第一个可能入球的行和列。无效距离、非有限系数及越界迭代数会拒绝配置，保留上次有效设置。

[参数对照](tests/vulkan/ParticleParameterRegression.h)用 MSVC 14.44 的 `/O2 /fp:fast` 独立编译原版 `PxgParticleSystemCore.cpp` 中的 `CalculateRestDensity`，固定 7 组 FP32 结果和 6 组 TGS 偏置。默认半径对应 22 个样本。使用单循环边采样边累加会改变末位，保留两段式计算。默认参数还在三组 SDK 缓冲区上各跑一次 4 次位置迭代和 1 次速度迭代的 TGS。此项校验执行和状态，尚无相同场景的 CUDA 帧末对照。

[场景材料快照](source/vulkan/ParticleMaterials.cpp)从对应场景同步后的 `PxsPBDMaterialManager` 读取，沿用 20 位相位组、标记位和原始材料句柄。只上传被引用材料的 15 个数据字，稀疏表空位补零，避免复制主机指针。加入 Vulkan 构建下材料保留标志的零初始化。缺失句柄、不同设备或非 Vulkan 动力学场景会拒绝生成快照。

[双场景验证](tests/vulkan/ParticleSceneMaterialRegression.h)创建两个公开场景，再创建 257 个材料，其中两个相位组使用同一材料。检查稀疏表的全部字。在无重力的单位时间步内，初速为 4 的粒子以阻尼 0.25 得到速度 3，以 0.75 得到速度 1。只推进一个场景时两个场景的结果保持不同。移除材料后，尚未同步的场景仍可读取旧值，同步后拒绝引用已移除的句柄。此测试隔离材料同步。公开场景调度另由粒子系统回归覆盖。

[粒子缓冲区绑定](source/vulkan/ParticleBindings.cpp)接收 SDK 创建的常规和弥散缓冲区，按类别分别维护，上游同类列表的末项填补移除位置。成员增删触发全部主粒子属性刷新。提交期间拒绝解绑、释放和改活跃数，允许再次标记属性。失败恢复被消费的更新位，成功后更新 `getFlatListStartIndex()`。解绑时偏移归零。弥散参数有独立更新位，失败时与主粒子更新位一起恢复。

[汇入与回写](source/vulkan/ParticleTransfer.cpp)以活跃数计算扁平偏移，以容量作为内部数组步长。主机按 ID 整理范围。GPU 从用户数组读取已标记属性和新粒子，从上次提交的设备数据搬移未更新属性。[回写着色器](source/vulkan/ParticleTransfer.slang)检查整个系统的最终状态，只写活跃区的位置、逆质量和速度。格式 `PhysX-4f5f4773/Particles/10` 追加[固定提交的两个原始搬运内核](tests/vulkan/ParticleTransferReference.cuh)输出。11 个缓冲区、855 个活跃粒子及尾部保护区逐字一致。另测重排、缩减、扩展、缓冲区别名和失败不回写。

[常驻执行器](source/vulkan/ParticleSimulation.cpp)将自碰撞链录入调用方的命令缓冲区。每系统允许一个未完成帧，双份扁平状态和元数据，共用临时空间与计算管线。TGS 首个子步前合并预测错误。提交完成后只读回四字节状态，成功才切换数据。失败后复用上一帧，设备丢失仍需重建。带静止姿态的内部用例要求所有活跃段都提供该数组，公开的主粒子缓冲区没有这个字段。

[跨帧测试](tests/vulkan/ParticleSimulationRegression.h)的 12 个系统覆盖取消、错误相位、丢弃未标记的修改、恢复和清空布局。首帧参与原版 CUDA 逐字对照，下一帧与独立重建的 Vulkan 执行比较。[绑定测试](tests/vulkan/ParticleBindingRegression.h)对 128、4,095 和 8,193 个粒子使用真实 SDK 对象，检查反序绑定、回写、重试、偏移和释放。这两组测试直接调用内部调度。公开场景、生命周期和回调另见下文。

[粒子包围盒](source/vulkan/ParticleBounds.slang)使用 128 线程组，每线程最多处理 8 个粒子。主粒子和弥散粒子各使用自己的活跃数，在设备上合并。普通模式包含预测位置。推测式 CCD 按上游全程运动的中点和半程长度构造球体，主粒子 TGS 的预测为半步，PGS 和弥散预测为整步。系统包围盒按形状接触距离扩展，中心使用扩展后的端点。随后粗筛投影按注册的接触距离再次扩展，与上游两个独立阶段一致。主粒子为空时跳过边界发布。

当前参考格式 `PhysX-4f5f4773/Particles/11` 增加[原版两阶段包围盒内核](tests/vulkan/ParticleBoundsReference.cuh)。半径计算在本机 sm_86 上先求 y 分量平方，再融合 x 和 z 分量。按此顺序在[36 组测试](tests/vulkan/ParticleBoundsRegression.h)中逐字一致，合计 26,748 个字，包含所有 1,024 粒子的分块结果、最终边界和中心。最大一组含 1,050,625 个主粒子。验证活跃数越界、非有限值、半径溢出、上游错误和恢复。

[多系统调度](source/vulkan/ParticleBindings.cpp)通过 `ParticleBatch` 接收同一 Vulkan 设备上的系统、预注册粗筛索引、共享状态和形状缓存。预测、GPU 包围盒、粗筛查询、求解、历史更新和回写录入同一个命令缓冲区。各系统合并错误到共享状态，直到最后一次求解后才提交粗筛历史和用户数据。取消录制或未提交时调用 `complete(false,...)`。调用方仍需持有资源直至完成。[场景批次测试](tests/vulkan/ParticleBroadPhaseRegression.h)覆盖两个系统、两个刚体叶、运动中穿越、成对新增与移除、重复索引、录制失败、取消、无效相位、第二个系统求解期间出错、容量溢出及恢复。当前只发现粒子与刚体的候选对，尚未计算这些对的接触约束或反作用力。

[双系统恢复测试](tests/vulkan/ParticleStressRegression.h)在同一个命令缓冲区内推进两个独立系统，每个系统 128 个粒子，连续 512 帧交替使用 PGS 和 TGS，轮换每个子步是否应用外力。其中一侧额外提交 31 次无效相位，要求拒绝并在修正后继续。每帧检查用户缓冲区，累计 524,288 个 32 位字一致，并确认位置变化。这个测试比较两个 Vulkan 系统，验证失败不会额外推进一帧。它不测量 CUDA 的多帧数值误差。

[开发包生成脚本](tests/vulkan/MakeSdkKit.py)与离线回归包用途不同。在干净提交上完成回归后，从工作区根目录的 MSVC x64 开发环境执行 `python -B engine/physx/tests/vulkan/MakeSdkKit.py out/PhysX-Vulkan-SDK.zip`，输出名必须尚不存在。默认使用 `out/vk`。脚本检查源码和构建选项，构建及安装 SDK，检查运行库依赖，附带示例和许可证，解压核对文件后重新构建并运行外部客户端。通过后才发布目标文件。客户端验证不替代完整回归。包内的 SHA-256 清单用于检查文件完整性，不能认证发布者。

[安装后客户端](tests/vulkan/InstalledClient)不依赖 PhysX 源码路径。Windows 的 MSVC 开发环境中，在工作区根目录运行以下命令。使用 Release 动态库，CMake 通过导入目标传递 Vulkan 后端和无 CUDA 编译选项，应用另外查找 Vulkan 开发包。默认错误回调需链接 PhysXExtensions。

```powershell
cmake --install out/vk --config release --prefix D:/physx/out/install-vk-pbd
cmake -S engine/physx/tests/vulkan/InstalledClient -B out/installed-pbd-client -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=D:/physx/out/install-vk-pbd
cmake --build out/installed-pbd-client
$env:Path = "D:\physx\out\install-vk-pbd\bin;$env:Path"
& .\out\installed-pbd-client\ParticleClient.exe
```

### 公开 PBD 粒子系统

[创建入口](include/PxVulkanParticleBuffer.h)为 `PxCreateVulkanPBDParticleSystem(physics, context, maxNeighborhood, neighborhoodScale)`，后两项默认值为 96 和 1.01。返回标准 `PxPBDParticleSystem*`。场景、系统和缓冲区必须共享同一个 Vulkan 上下文。先用 `PxScene::addActor` 加入系统，再用 `createPhase`、`addParticleBuffer` 及原有更新标记配置粒子。使用 `getVulkanViews()` 和 `PxSubmitVulkan` 上传。只在用户提交已完成、场景允许写入时修改或释放缓冲区。

[对象适配](source/vulkan/ParticleActor.cpp)复用上游 Np 对象、Sc 参数和形状核心。SDK 跟踪对象，系统借用用户缓冲区。释放场景解除场景关联，释放系统解除缓冲区关联，主动释放缓冲区会自动解绑。[场景调度](source/vulkan/SceneParticles.cpp)在材料事件同步后捕获参数和相位，在场景动力学任务中复用 Vulkan 求解命令池。位置和速度迭代数分别取最大值，与活动刚体、多关节体共享。独立粒子批次在刚体提交完成后运行。系统共用设备错误字，全部求解完成后才允许写回。主机只读取状态和公开查询所需的包围盒，不读取求解粒子。发生设备数据错误时 `fetchResults` 报告内部错误并将场景标为损坏，应用须重建场景。

[生命周期回归](tests/vulkan/ParticleActorRegression.h)验证 PGS、拆分的 `collide/fetchCollision/advance`、TGS、材料更新、重复绑定、运行中写保护、系统和场景释放顺序及迁移。两个系统分别指定 2/3 和 8/0 次位置与速度迭代。每子步施加重力 -8 时，单位时间内两者的纵向位移均为 -4.5。第二个系统的相位越界时，两侧的用户数据都保留上一帧结果。

[同源外部客户端](tests/vulkan/InstalledClient/main.cpp)在原版 CUDA 和 Vulkan 上分别运行自由运动、成对固体自碰撞、稀疏流体及高密度流体，每种场景各跑 PGS、TGS，启用两个 CPU 任务调度线程。每帧使用 `simulate/fetchResults`，随后调用 `fetchResultsParticleSystem` 并读取用户缓冲区。Vulkan 已在动力学任务结束前完成设备写回。每场 1,024 个粒子，固体运行 8 帧，流体运行 32 帧，比较全部位置与逆质量、速度四个分量和相位。RTX 3070 Laptop 上 160 帧、1,474,560 个字逐位一致。格式 6 的离线包使用 `particle-scene-v4.trace`，前 7,009,440 字节与格式 5 的 `particle-scene-v3.trace` 相同。前 5,898,240 字节保留格式 4 的全部场景，前 1,179,648 字节保留格式 3 的固体轨迹。其后依次追加 1,111,200 字节回调轨迹和 314,960 字节弥散轨迹，全文件逐字节对照。

流体时间步为 1/60 秒，同时启用阻尼、黏度、涡量、表面张力和内聚力。高密度 TGS 第 26 帧曾出现 65 个速度分量差异，位置仍一致，最大绝对差为 0.000267267。定位到粒子 323 与 353 的预测距离正好位于邻域半径边缘。半径平方为 `0x3d2a7e19`。先计算 x 平方，再融合 y 和 z，结果与半径平方相等。原版 sm_86 的 `ps_selfCollisionLaunch` 先计算 y 平方，再融合 x 和 z，得到 `0x3d2a7e1a`，超出邻域。调整[邻域判断](source/vulkan/ParticleNeighbors.slang)后八组公开轨迹一致，保留原有包含等号的边界条件。若其他设备有差异，[离线校验](tests/vulkan/Validate.py)会报告首个不同的字段及其原始位模式。

### 粒子回调与 CUDA 迁移

[公开接口](include/PxVulkanParticleBuffer.h)用 `PxSetVulkanParticleSystemCallback` 和 `PxGetVulkanParticleSystemCallback` 配置 Vulkan 系统。保留三个阶段，借用当前命令缓冲区和按字节描述的 `VkBuffer` 子区间。CPU 在模拟工作线程录制命令，GPU 按阶段执行。SDK 在回调前后插入内存屏障，不在阶段间提交、等待或读取粒子。应用自己同步一次回调内部的命令。在 `fetchResults` 完成前保持资源和描述符内容有效，不能保留命令缓冲区供以后使用。禁止重入场景或单独提交。录制失败应返回 false，整批粒子命令取消，场景报告损坏。GPU 数据错误仍可能执行应用命令，间接访问前应在设备端检查状态字，场景失败时丢弃结果。

- `onBegin` 位于所有系统收集输入之前。首次无历史时仅有输入参数，此后可访问上一帧状态，包含当时的活动数。允许更新原序位置和速度，脏属性上传和缓冲区增删优先。容量增长时，旧排序及邻域存储保持到本次提交结束。
- `onAdvance` 在所有系统完成约束和 TGS 速度修正之后、涡量与最终积分之前调用。活动数为零时跳过。允许改写排序后的位置和速度，保留第四分量。只读映射和邻域。粒子 i 的第 k 个邻居为 `neighborIndices[i+k*neighborStride]`，其中 `k<neighborCount[i]`。矩阵列步长等于活动数。实测 1,024 个活动粒子、容量 1,025 时，按上游主机迭代器的容量寻址会产生 254 个错误自引用，按设备写入步长读取的 10,828 项均无自引用。
- `onPostSolve` 在所有系统录制用户缓冲区写回后调用。空系统也运行开始与结束阶段。通过 `PxScene::fetchResults` 等待整个提交完成。

[同源回调测试](tests/vulkan/InstalledClient/ParticleCallbacks.h)在 PGS 和 TGS 下各运行五帧，活动数为 1,024、1,024、0、64、64。第 2 和 5 帧只标记位置更新。对照 28 次调用的顺序、计数、原序和排序后属性、双向映射、邻居数与有效索引。RTX 3070 Laptop 上 277,800 个字与固定提交 CUDA 一致。结合公开场景共 1,752,360 个字，SHA-256 为 `883e5989da7fa35419aab8fb2adc5e2845a6a556c95d38b0c1b47fbbbe355c3f`。另用双系统测试迟注册、运行中注册保护、扩容、空系统、命令改写与取消。回调没有模拟 CUDA 指针和流。组合回调使用 `PxVulkanMultiCallback`。按加入顺序录制命令，相邻子回调间插入屏障，任一失败则不再调用后继成员。列表不拥有子回调，所有使用它的场景完成前禁止修改或释放。测试覆盖嵌套、环路拒绝、重复注册、顺序读写和失败短路。

两端另查网格尺寸、单元宽度、接触距离及其倒数和平方、弥散容量和 GPU 材料。Vulkan 用相位组到材料索引表寻址 `PxVulkanPBDMaterialData`。材料步长为 15 个 32 位字。固定提交的 `NpFactory::createPBDMaterial` 对其中 14 个浮点数赋值，保留字 `flags` 未初始化。本机 CUDA 读得 9，不能当作 API 规定的值。测试记录 CUDA 的原始保留字，双端严格核验 14 个已定义字段，另查 Vulkan 保留字为零。此检查独立于上述轨迹。

### 场景粒子系统索引

CUDA 应用通过启用 `eENABLE_DIRECT_GPU_API` 后的 `getGpuParticleSystemIndex()` 取得编号。Vulkan 应用在插入场景后调用 `PxGetVulkanParticleSystemIndex(system)`，回调直接使用 `views.gpuIndex`。没有场景时返回 `PX_MAX_U32`。保留原方法在未启用 CUDA Direct GPU 标志时的无效值。Vulkan 场景继续拒绝 CUDA 直连接口，避免误用 CUDA 指针或事件。此编号用于应用按系统寻址，与当前场景的遍历顺序和 GPU 求解内部的紧排数组无关。

沿用上游 `Cm::DeferredIDPool`。编号在单个场景内唯一，移除时立即失效，在该场景下一次 `endSimulation` 之后可以复用。重新插入必须重新查询编号。同源用例分别创建两个场景、五个系统。场景 A 最初交付 0、1、2。将编号 1 的系统移到 B 后，它在 B 的编号为 0。A 在步进前后分别发出 3、1，再移除并重新加入两项后，仍按上游顺序分配。双系统回调测试同时验证应用记录命令时拿到的编号。

### 弥散粒子的生成、平流和写回

`PxCreateVulkanParticleAndDiffuseBuffer` 创建的缓冲区沿用上游 `PxParticleAndDiffuseBuffer` 的参数、活跃上限和计数接口。通过 `getVulkanViews()` 访问位置与剩余寿命及速度，使用 `fetchResults` 和 `fetchResultsParticleSystem` 后的数量。场景只回读每个缓冲区的完成计数和原有状态、包围盒。应用不需要将粒子传回主机。应用改上限不改变分配容量，零上限在下一次成功发布时清空计数，未发布区域没有新内容。

[调度](source/vulkan/ParticleDiffuse.cpp)先按各缓冲区上一帧的活跃数收集设备数组，复用弥散预积分并合入系统包围盒。上限缩小不改变旧输入的读取范围。独立粒子路径不需要额外排序弥散粒子，每个线程直接读取同一粒子的预测和原始位置。普通粒子约束和 `onAdvance` 之后、涡量与最终积分之前，[计算着色器](source/vulkan/ParticleDiffuse.slang)按上游顺序访问主粒子网格。默认只查所在单元，`eFULL_DIFFUSE_ADVECTION` 额外遍历相邻单元。保留 5.9.1 对平流的 16 项访问上限，与自碰撞邻域配置独立。少于 4 项时计算喷雾的空气阻力，4 至 7 项时使用泡沫插值速度，至少 8 项时处理气泡浮力和阻力。

生成强度组合动能、散度与压力。随机表使用种子 42，在 GPU 并行计算 1,024 个 32 位递推结果。官方 Windows Release 对表值的两次 0.5 偏移相消，显式保留两次舍入曾导致首帧 7 个位置分量不同。归一化分别求平方根和倒平方根，匹配 sm_86 的独立运算。压缩先处理存活项，再按主粒子顺序加入新生项。128 线程工作组使用共享位图和块前缀和，不依赖固定子组宽度或原子追加顺序。只在写入暂存区时应用用户上限。整批系统均完成并合并错误状态后才允许更新用户数组，提交成功才发布数量。当前单个系统的五组弥散 float4 暂存区仍受单个 Vulkan 存储缓冲区范围限制，超过时显式报错。

[公开客户端](tests/vulkan/InstalledClient/ParticleDiffuse.h)在 CUDA 和 Vulkan 上各运行 PGS、TGS 的喷雾、局部平流和完整平流。每种配置 14 帧。前三帧生成，随后提高阈值以观察存活和消亡。喷雾用动能驱动，另外两组用压力驱动。CUDA 多次运行的原子追加顺序变化，检查器按完整 32 字节记录排序，保留重复项并逐位比较。主粒子仍按原顺序比较。RTX 3070 Laptop 上 84 帧、7,144 条弥散记录和 2,688 条主粒子记录逐位相同。公开轨迹总计 1,831,100 个 32 位字，SHA-256 为 `b4895738ee508c86a399194b1d2030f62324bddfc4da72f876b6641507454c84`。这组轨迹关闭散度权重，原始 CUDA 的邻居索引差异见弥散势测试，仍会影响开启该权重的场景。

[多缓冲区测试](tests/vulkan/ParticleDiffuseRegression.h)和[场景测试](tests/vulkan/ParticleActorRegression.h)另测常规缓冲区与两个弥散缓冲区共存、2,307 项上限、16,643 个源粒子中 11,096 项按序生成、尾部保护、跨系统错误和后期生成溢出。固定提交 CUDA 独立实测在已有 96 项时把上限从 128 改到 45，出现错误 700。未确定故障指令，未将失败输出作为参考。Vulkan 单独核验 96 到 45、清零和重启，覆盖用户上限约束。饱和时 CUDA 原子竞争决定保留的子集，Vulkan 保留稳定前缀，两端不能承诺相同的粒子身份。

[公开场景](source/vulkan/SceneParticles.cpp)为每个 PBD 系统持有一个形状元素和岛节点。存在刚体并启用碰撞时，先在 GPU 聚合用户缓冲区和预测粒子，提交后仅取回每个系统的预测边界、有效位和状态。场景用这些边界更新 AABB，Vulkan 粗筛产生候选，沿用 PhysX 的过滤器和接触管理器。求解阶段复用 GPU 上的预测结果，避免重复聚合、预测或调用 `onBegin`。此路径在粗筛前有一次主机等待，尚需优化。CUDA 流回调仍需迁移。

### 粒子与基本形状、凸包、凸核、三角网格及高度场接触

[内部调度](source/vulkan/ParticlePrimitives.cpp)在预测和粗筛后、流体密度计算前，接收每个系统已过滤的设备形状列表。主粒子使用排序后的预测与原始位置，弥散粒子按其缓冲区次序直接工作。平面使用局部正 X 半空间的法线，胶囊以局部 X 为轴。盒体内部到多个面等距时依次优先 X、Y、Z。推测式 CCD 先用检测球判断是否命中，再从原位置取法线与距离。检测球的偏移为预测位移的一半，普通 TGS 例外，它使用半步预测，偏移为该预测位移的全长。

[Slang 实现](source/vulkan/ParticlePrimitives.slang)按粒子并行计算接触数。128 线程共享内存扫描加上跨块前缀，生成按粒子和候选形状顺序排列的接触区间。输出包含每行的边界、法线、距离减去静止距离、粒子索引、形状和完整的 `PxNodeIndex`。节点索引和连杆信息分为两个 32 位字，保留多关节体的连杆编号，避免要求 shaderInt64。空行跳过第二遍检测。非空行重算命中时，禁止写出本行或留下未填槽位。主粒子无单粒子 12 项限制。弥散粒子逐项叠加单向修正，保留寿命，之后重新检查平流网格坐标。超过上游弥散粒子的 12 项容量或总接触容量时报错，整帧禁止发布。主粒子还将各接触的核函数值加到已有边界密度并封顶，当前没有形状接触的粒子保留输入。所有调度共用命令缓冲区，中途不读取设备数据。

[CUDA 参考驱动](tests/vulkan/ParticlePrimitiveReference.cu)包含固定提交的形状检测代码，直接链接原版 `diffuseParticles.cu.obj`、`particlesystem.cu.obj`，分别调用单向修正和刚体密度累加内核。`particle-primitives.ref` 的格式为 `PhysX-4f5f4773/Primitives/2`，本机 SHA-256 为 `328ac85f04abe2d8155f6fbadeea935b0bfc91683c42269bdd3b3aa9de6c4441`。各模式复用同样的输入以隔离投影系数。合并不同形状的接触时，CUDA 参考按固定顺序输入求解内核，不模拟原版并发追加的调度顺序。

[回归](tests/vulkan/ParticlePrimitiveRegression.h)在 RTX 3070 Laptop 上对照 65,568 次检测、21,378 条接触、8,196 个弥散位置与 8,196 个边界密度值，要求逐位一致。密度中 2,429 项不变，2,301 项达到上限，3,161 项在非零输入上继续累加且未封顶。另测 131 个工作组、容量不足、非法形状、非有限密度、主粒子单行 13 项、弥散单行 12 项和失败重试。内部绑定测试从用户缓冲区开始运行连续帧，核验主粒子和弥散流分别溢出时的回滚，以及成功重试后的单向位置修正和平流。

[场景收集](source/vulkan/SceneParticles.cpp)按每个系统每帧的过滤结果复用[刚体烘焙拓扑](source/vulkan/ConvexHull.h)，同一网格的实例共用顶点、面和边索引。只接受 `isGpuCompatible()` 的凸包，最多 64 个顶点、64 个面、每面 32 个顶点。主机只上传候选形状、实例和网格。每实例一个 128 线程工作组，在设备上按 `PxMeshScale` 变换顶点，按逆转置变换面法线并同步归一化面偏移。变换结果相对于形状原点，保留大坐标下的局部精度。主粒子与弥散粒子共用同一设备包时只做一次变换。每实例额外设备空间为 32 字节描述及 2,048 字节变换结果。

凸包内点用最大有符号面距，等距时保留烘焙顺序。外点先用各面的分离下界剔除，再检查正交投影是否属于该面。投影在面外时遍历所有唯一棱，夹紧线段参数以包含顶点。推测式接触在原位置重算时禁用提前剔除。内部回归另以两个不同缩放的四面体实例和球体混合验证命中、空行、棱角、节点标签、单向修正、异常数据、状态传播和容量溢出后的恢复。该算法与 CUDA 的 GJK/EPA 路径在退化特征或等距情形可能给出不同法线，仍需更广泛对照。

[凸核检测](source/vulkan/ParticleCores.slangh)支持 `PxConvexCoreGeometry` 的点、线段、盒、椭球、圆柱和圆锥。场景仍通过标准几何和形状接口创建。粗筛包围盒保留外扩半径。5.9.1 的 `particleConvexCore` 将外扩半径用于 GJK 搜索范围，最后用核心距离判定接触，不从结果再减外扩半径。此行为与普通刚体接触的外扩处理不同。

点、线段和盒使用局部几何投影。曲面与粒子的 GJK 检测只需保存形状一侧的 32 个支撑点，保留按最大尺寸 1% 合并支撑点的规则和最多 100 次搜索。近零间隙时先求解析投影，椭球用移位后的约束方程处理最小半径处的奇异情况，柱体和锥体投影到轴向截面。对曲面内部接触，[独立 EPA 计算](source/vulkan/ParticleCoreDepth.slang)按已有接触区间扩展多面体，沿用 32 顶点、60 面、90 边容量。每个面用三个 5 位顶点编号，保留等距选择、反向边抵消和交换移除次序。没有初始面时保留解析结果。接触散射和穿入计算之间暂用粒子编号高位标记，并暂存形状槽，完成后恢复用户接触标识，再执行单向修正、密度与约束。无凸核的批次走独立编译的普通形状管线，不分配凸核求解管线。各管线均无新增设备到主机回读。

[网格与高度场](source/vulkan/ParticleTriangles.slangh)使用场景的常驻几何缓存。三角网格需要烘焙 GPU 数据。每个粒子在设备上独立遍历 BV32，节点空闲字段记录父节点及返回位置。按 CUDA 栈的顺序从最后一个子项开始，叶内按三角形编号递增，等距时保留先到者。顶点经过定向缩放，镜像时调换绕序。先用推测式接触球筛选，再按原始位置剔除背面并重算约束距离。每粒子每网格保留距离最小的六项。高度场用行列范围查样本、解码有符号高度、材料孔洞和对角线标志，按原版行列顺序保留最先命中的六项。

静态网格和高度场的前 12 条单向接触独立求平均，TGS 使用完整粒子偏置系数。其余主粒子接触走常规约束。弥散粒子沿用单向位置修正及超容量报错。计算计数与写入时利用接触头中的状态快照，将原状态绑定位置用于只读场景缓存，保留每阶段四个存储缓冲区。其他形状的着色器不执行网格遍历。

[粒子与 SDF 网格](source/vulkan/ParticleSDFContacts.slang)共享场景的 [SDF 缓存](source/vulkan/SceneSDF.cpp)。只有粒子接触带 SDF 的网格时，也会准备缓存。实例按形状槽寻址，支持稠密 FP32 及稀疏 8、16、32 位数据。先用预测位置的距离筛选，再对原位置与预测位置求梯度、边界外推及定向缩放校正。推测式 CCD 在需要时额外采样。遵循原版静态单向接触的局部法线与动态接触的世界法线约定。静态单向槽用完后的主粒子接触进入常规约束。

SDF 计数和写入复用第 3 个存储绑定。每粒子增加两个 32 位暂存字，低 28 位记录命中数和写入起点，高 4 位记录单向接触数。存储缓冲区范围至多为 32 位字节数，每项接触 32 字节，每形状至少 64 字节。实际索引均可装入低 28 位。普通网格、SDF、高度场依次使用同一行，设备端检查写入边界和计数。失败时保留原状态。静态高度场与 SDF 同时接触有一项已知差异。原版 `particleSystemHFMidPhaseCG.cu` 第 210 至 220 行在原子累加后将累计数覆盖为本次高度场命中数。Vulkan 保留有效接触。129 粒子动态换网格与地形编辑探针在原版 CUDA 高度场路径有 11,816 / 24,768 个分量超出 `1e-5`。用相同三角形的 CUDA 普通网格对照 Vulkan 高度场，最大绝对误差 `4.77e-7`。该差异单独跟踪。

[公开对照](tests/vulkan/ParticleBoxReference.cpp)含 248 个场景，每场 8 帧，另有 16 个场景每场 72 帧，共 53,312 个分量。其中 8 个场景为无场网格的方向对照，240 个使用 SDF。覆盖 PGS、TGS、静态、动态、运动学、旋转、斜面、定向非均匀缩放、高速穿入和初始穿透。最大绝对误差 `9.02e-7`。长轨迹要求首次法线归一化先求长度再取倒数，后续方向归一化和尺度校正使用倒平方根。对 32,768 个粒子在同一缩放网格上运行 72 帧，关闭自碰撞，抽取第 1、12、72 帧的完整位置和速度。PGS 与 TGS 共 6,291,456 个分量，稠密场逐位相同，三种稀疏场最大绝对误差 1.49e-8。内部另测 257 个粒子的 BV32、SDF 和高度场混合接触、静态槽溢出、弥散修正、失败与重试。

当前检测对每个粒子遍历传入的形状列表。大量候选形状的进一步裁剪仍待接入。原版 `diffuseParticles.cu` 只按时间步扣减寿命，未发现 CUDA 计算路径读取 `collisionDecay`。此处尚未在碰撞场景中对照完整生命周期。

## 粒子与刚体接触约束

[约束调度](source/vulkan/ParticleConstraints.cpp)在预测接触生成后、第一次 TGS 子步之前读取排序位置。输入为 GPU 上的逐粒子接触区间、节点映射、求解器刚体数据和连杆空间响应矩阵。静态体占第零槽。普通刚体使用逆惯量平方根，运动学刚体沿用单位矩阵计算力臂，响应质量为零。连杆按六列空间矩阵求出响应。[Slang 内核](source/vulkan/ParticleConstraints.slang)保留 5.9.1 的一项特殊行为，`ps_contactPrepareLaunch` 的两个摩擦投影都读取 `deltaV0`。本机单独改为读取 `deltaV1` 和 `deltaV2` 的诊断版本改变了 22,680 个切向系数中的 21,344 个。提交的对照和实现均遵循原版。

每行保存独立的粒子侧和刚体侧累计力。粒子固定时仍计算动态刚体响应，运动学体也可以推动粒子。每轮在自碰撞修正之后、位置和速度更新之前按原接触顺序汇总粒子修正量。即使关闭自碰撞也执行。TGS 的位置轮使用子步时间，速度轮投影时间为零。刚体端用四位稳定基数排序生成一次索引排列，按槽缓存区间，每轮汇总并用有效权重归一化。连杆输出负号的空间冲量。分组使用 128 线程工作组和共享整数掩码，无浮点原子加、固定子组宽度或中途主机读回。

[CUDA 驱动](tests/vulkan/ParticleConstraintReference.cu)链接固定提交的原始 `particlesystem.cu.obj` 和 `rigidDeltaAccum.cu.obj`，调用准备内核、两种求解器各自的粒子与刚体内核以及两段归约内核。`particle-constraints.ref` 格式为 `PhysX-4f5f4773/Constraints/2`，本机两次生成的 SHA-256 均为 `b9b6d1506450d7eae802da7a56e26d6198cc5d55945438f250c974320a50ae18`。[回归](tests/vulkan/ParticleConstraintRegression.h)对普通刚体和连杆各 11,340 行分别执行两轮 PGS 与两轮 TGS，保持给定的速度和位移输入以隔离累计力。比较 90,720 次求解，归一化误差为 `abs(Vulkan - CUDA) / (1 + abs(CUDA))`，上限 2×10⁻⁶。接触计数与权重须相等。RTX 3070 Laptop 上准备系数及两侧累计力均无数值差异。修正摩擦归一化的舍入顺序后，普通体和连杆的 90,720 次单行求解均无数值差异。另按设备输出检查稳定排列、分组加权及连杆符号。CUDA 参考按同一槽的输入次序排列后进行两段归约。检查连杆传播和关节读回的两份冲量一致，并逐项对照 816 个刚体及连杆汇总分量。最大归一化误差为 2.88×10⁻⁷ 以内。

[批次求解](source/vulkan/ParticleBindings.cpp)按 `ParticleStep::constraints` 的刚体表分组，组内保留系统提交顺序。相同表要求匹配的槽布局、时间步和位置轮、速度轮数量。各系统的接触流和约束行独立。每组首个系统暂存一份刚体数据。每轮所有成员使用同一份刚体速度，各自按接触行生成修正。先累计原始增量与权重，再由最后一个系统归一化并更新暂存速度。最后一个系统没有接触时也会处理前面的贡献。粒子修正仍然按粒子自身接触区间归约。所有系统完成积分后，只在共享状态成功时发布线速度、角速度和运动增量，原有位置、惯量及填充字保持不变。暂存和求和缓冲区跟随持有者系统复用和释放。

[共享刚体回归](tests/vulkan/ParticleSharedBodyRegression.h)用三个独立粒子系统分别产生 1、2、0 个接触，按解析值检查两侧第二轮速度。28 组测试覆盖 PGS、TGS、正序与反序、迭代不一致、缓冲区别名、取消、接触流溢出、回调阶段注入错误和恢复。静态体与独占动态体的整帧测试还覆盖开启和关闭自碰撞。TGS 测试由一次位置轮和一次速度轮组成。还测了同一表中没有接触的刚体，检查位移、线性锁、求解空间角位移和填充字。全组在每个 TGS 位置轮末推进一次运动增量。速度轮保留之前的增量，令投影时间为零。PGS 在最后一个位置轮末单独保存用于位姿积分的位移，之后的速度轮只更新速度。

[盒体参考程序](tests/vulkan/ParticleBoxReference.cpp)使用固定版本的 CUDA 公开场景接口生成 `particle-box-v2.ref`，格式为 `PhysX-4f5f4773/Box/2`，长度 4,693 字节。本机 SHA-256 为 `11ba994d02aca3e85b1164186522024514d3dd4ce9f11ae810de817feab0ec91`。首段为静态或单位质量动态盒与单粒子的轴向接触，组合 PGS/TGS 与推测式 CCD 开关，每种配置运行 8 帧、每帧 4 个位置轮和 1 个速度轮。第二段为 6 组偏心碰撞，包含非零重力、初始线速度和角速度、非均匀主惯量、推测式 CCD 开关及 TGS 每帧或每轮施加外力。每帧记录粒子位置和速度、刚体位置和四元数、刚体线速度和角速度共 19 个单精度分量。

### 粒子和刚体联合求解

[联合调度](source/vulkan/ParticleIsland.cpp)在 [TgsBodies](source/vulkan/TgsBodies.cpp) 的每轮动态约束归约后、静态约束求解前执行。场景稀疏节点经 GPU 验证后映射到紧凑求解槽位。每轮从同一组刚体读取速度和运动增量，合并各粒子系统的原始响应与权重，一次写回速度。静态体和运动学体不接收速度更新。刚体积分只由原刚体求解器执行。所有粒子系统与刚体共用第一个错误字，提交前合并最终状态。

[数据交换内核](source/vulkan/ParticleIsland.slang)直接读写设备缓冲区。PGS 初始角速度取自世界空间，按官方 `preIntegration.cuh` 先左乘世界空间惯量平方根矩阵，再叠加当前求解增量。初始值保存在临时表的填充字中，跨过速度轮前的运动快照。TGS 直接读取求解器速度面和累计运动量。写回只作用于求解增量，避免减去初始值时丢失小冲量。

[内部回归](tests/vulkan/ParticleIslandRegression.h)使用稀疏节点 11，连续 8 帧的刚体位姿、速度和粒子状态都留在设备，盒体世界变换由 GPU 复制到形状缓冲区。RTX 3070 Laptop 上，轴向 64 帧的 256 个分量与 CUDA 一致，偏心 48 帧的 912 个分量也与 CUDA 一致，检查上限均为 `1e-5`。另外重放轴向用例的独立粒子求解路径。24 次故障注入分为接触容量不足、引用未映射的稀疏节点及刚体槽位节点越界。每次核对刚体状态和粒子位置速度保持原值，再从同一帧重试。

### 公开场景的粒子与刚体接触

`PxCreateVulkanScene`、`PxCreateVulkanPBDParticleSystem` 和 `PxCreateVulkanParticleBuffer` 使用同一上下文。应用仍调用 `addActor`、`simulate`、`fetchResults` 和 `fetchResultsParticleSystem`。球、胶囊、平面、盒体、六类凸核、兼容 GPU 的凸包、普通三角网格、SDF 网格及高度场使用场景形状位姿、接触和静止偏移生成输入。静态场景保留零号槽。只有运动学刚体时，按岛内活跃编号上传给定的质心、速度和锁定标记，约束迭代在设备上执行。动态刚体与粒子共用联合求解器。多关节体连杆也参与双向求解，见下文的原版差异。

[公开 API 测试](tests/vulkan/ParticleBoxReference.cpp)独立于内部注入形状列表的测试。112 帧盒体回归的最大分量误差为零。另用 `particle-pair-modes-v4.ref`，格式为 `PhysX-4f5f4773/PairFlags/4`，17,051 字节，本机 SHA-256 为 `024d89bf089500b5f7fe3f57f24771c80b9dd274b9537d6983818f75e3086b22`。其前 384 帧含 12 种过滤或开关配置。随后 64 帧覆盖静态、初始休眠和第 3 帧开始移动的运动学盒体。最后 256 帧为球、胶囊各 112 帧及局部平移的静态平面 32 帧。三种形状记录的最大分量误差均为零。

`particle-hulls-v1.ref` 的标记为 `PhysX-4f5f4773/Hulls/1`，68,119 字节，本机 SHA-256 为 `f10f5f87fa585136ade9f88950edfec2921a9d14a852eba56cf473ce5a31715e`。八组共 896 帧覆盖面、棱、顶点、初始穿入、旋转缩放轴与局部位姿、斜切、64 顶点棱柱和 64 面反棱柱，比较 PGS/TGS、静态和动态、推测式 CCD 开关、转动及 TGS 两种外力时序。逐帧检查粒子位置和速度，刚体位姿、线速度和角速度，共 17,024 个有限分量，绝对误差上限 `1e-5`。本机两套构建的最大绝对误差均为 `4.41074371e-6`。另用旋转并放大的四面体构造相同的平面边界，核对主粒子与弥散粒子共用设备数据时两条路径分别溢出的回滚和下一帧恢复。

`particle-cores-v1.ref` 标记为 `PhysX-4f5f4773/Cores/1`，255,383 字节，本机 SHA-256 为 `e7114d046d7e5799c2917b81311fcece6c65dad71771b3f735632e81f8338eb7`。五组各 672 帧，依次为外缘、靠近点和线段核心、将第二组外扩半径增大 50%、侧向和穿入。共 3,360 帧，核对 63,840 个有限分量，绝对误差上限 `1e-5`，本机峰值 `5.57303429e-6`。另有[内部样本](tests/vulkan/ParticleCoreCases.h)覆盖退化尺寸、形状混合、单向修正、错误标识和恢复。生成 CUDA 参考时复核六个曲面内部样本的法线与深度，包含原版中心等距时返回零深度的情形。近阈值 GJK、对称面及退化几何仍需在其他厂商设备上对照，尚未验证全部刚体间凸核配对。

`particle-meshes-v1.ref` 标记为 `PhysX-4f5f4773/Mesh/1`，121,622 字节，SHA-256 为 `e1bf030db58cbbcc28d74a2860205e15c98fb4828b4017fd31b4c52b4330eb3e`。12 组三角网格与 8 组高度场覆盖 1,600 帧、30,400 个 FP32 分量，包含正反面、边、顶点、镜像、旋转、非均匀缩放、4,608 个三角形的 32 位索引、九层重叠、不同高度和孔洞、推测式 CCD、运动学目标及 PGS/TGS，误差上限 `1e-5`，本机峰值 `1.37090683e-6`。当前设备在中途重插时原版 CUDA 返回 700，故另将 Vulkan 的 320 帧重插轨迹与原版连续运动比较。内部测试对 257 个粒子核对跨工作组的偏移、六接触选择、背面剔除、混合几何、弥散修正、无效拓扑、容量溢出和恢复。

- 过滤器收到实际的刚体形状，粒子一侧的形状为空。核对过滤数据、回调次数、配对编号及移除事件。与固定版 CUDA 一致，只有离散检测标志或设置 `eTRIGGER_DEFAULT` 这组配对标志时也会求解。只有 `eSOLVE_CONTACT`、无标志、抑制和终止配对时没有响应。此处未测试真正的触发器形状。
- 352 帧直接与对应的 CUDA 配置对照。剩余 32 帧在入场前设置 `eDISABLE_RIGID_COLLISION`。固定版 CUDA 的轨迹仍与开启碰撞相同，回归单独验证这一参考数据特征。Vulkan 在入场前后都执行禁用请求，这 32 帧与入场后禁用的 CUDA 轨迹比较。
- 另在 Vulkan 增加一个远处的动态体，并在第 4、6 帧移除及重新加入粒子系统。用上述 64 帧不间断轨迹检查连续性。本机原版 CUDA 在重入探针中出现错误 700，故没有同条件 CUDA 重入对照。

### 粒子与多关节体双向接触

[场景层](source/vulkan/SceneParticles.cpp)将岛节点和局部连杆编号分别写入接触，凸包、三角网格、高度场及 SDF 使用描述符中的同一编号。每棵活动树使用连续槽，放在普通刚体之后。[GPU 调度](source/vulkan/ParticleIsland.cpp)复用多关节体已算出的 6×6 空间响应。只有连杆和给定运动时，主机只准备原有运动学前缀。矩阵、速度、TGS 位移、各系统按权重累积的冲量都在设备端传递。每棵树的逆序遍历由一个线程完成，子树先于父节点。每个输入冲量只归一化一次，分别进入传入关节力和广义速度状态。新着色器 [ParticleLinks.slang](source/vulkan/ParticleLinks.slang) 不要求固定硬件子组宽度、浮点原子加或 64 位寻址。

每轮先解动态接触与关节内部约束，再读取连杆速度求粒子接触。PGS 的混合场景中，下一轮首个刚体分区读取上轮求解速度，待处理的粒子冲量随后参与内部约束。最后的位置轮、速度轮和 TGS 子步在推进前处理。关节体终态出错会置位粒子共用错误字，禁止发布用户缓冲区。自然休眠时对外清零速度。若相邻对象保持岛活跃，下一帧从上次通过检查的求解结果恢复运动，应用写入位姿或速度时该缓存失效。

[公开场景](tests/vulkan/ParticleLinkSeries.h)覆盖固定、滑动、转动和球关节，固定根和浮动根，粒子命中根或末端，PGS 与 TGS 各一轮场景矩阵。每种模式取 8 帧，每帧 46 个 FP32 分量，包含粒子位置与速度、两个连杆的位姿和速度、关节力和力矩。先分别跑单独关节体及动态球同时撞击末端，再用远处无接触的动态球重放前一组。两份参考各 94,208 字节，最后一组复用前 32 个场景。验收上限为逐分量绝对误差 `1e-5`。

* `particle-links-stock-v1.ref` 来自固定提交的原始 CUDA 库。单独关节体有 14/32 个场景、同步撞击有 16/32 个场景与 Vulkan 存在差异，集中在粒子撞击子连杆。原版 `rigidDeltaAccum.cu` 同时写暂存冲量与传入关节力，但没有更新 `mLinkWithDeferredImpulse`。在 `articulationImpulseResponse.cuh` 中，实际遍历范围还受刚体接触分区影响。可能跳过子连杆，或在传播时再次计入关节力。原版结果和差异计数保留，不视为完全等价。
* `particle-links-propagated-v1.ref` 来自[独立诊断构建](tests/vulkan/ParticleLinkDiagnostic.py)。它在临时目录重编一份 CUDA 归约单元，更新最大待传播连杆编号，子连杆的关节力留给传播阶段记账。原始源码、库和目标文件不变。全部分量必须通过这份诊断对照，同时逐帧统计原版差异，原版差异的场景集合变化也会使测试失败。此检查只验证该传播假设，不能替代独立物理验证或原版兼容性判断。

仍需覆盖多分区、多级分支、复杂多系统接触、弥散粒子碰撞全过程、睡眠期间的显式写入及非 NVIDIA 设备。

### 接触摩擦与多系统数值差异

固定版 sm_86 的 `ps_solvePCOutputParticleDeltaVTGSLaunch` 在计算摩擦方向时先对切向冲量长度平方开方，舍入后再取倒数。直接使用 `rsqrt` 会改变方向归一化的末位，随后产生速度差异。[粒子接触着色器](source/vulkan/ParticleConstraints.slang)让限幅和方向共用同一 FP32 长度，保留极小长度的保护。Windows 构建检查生成的 SPIR-V。合并多条接触对同一刚体的响应时，对线速度和角速度分量分别补偿本线程加法的舍入误差。权重仍按原顺序相加，独立回归继续逐项检查。

额外的公开场景探针位于工作区 `probes/particle-shared`，未随格式 23 的离线包分发。192 组静态 TGS 单帧对照分别切换摩擦、固体与流体、材料系数、重力、刚体碰撞，位置轮从 1 到 6。两系统各有 129 和 65 个粒子，第二个系统远离刚体。本机全部 300,480 个浮点分量一致。另用两侧接触、单侧接触及带偏移的复合形状各运行 192 帧。关闭自碰撞的固体探针 313,152 个分量全部通过，最大绝对差 `5.10e-6` 以内。

**仍未通过的密集流体探针**启用自碰撞、阻尼、黏度、涡量、表面张力和内聚力。将相同 Vulkan 输出与四次原版 CUDA 运行对比，每次 313,152 个分量，分别有 23、27、27、51 项绝对差超过 `1e-5`，均为粒子速度或刚体状态。最大差 `6.93e-5` 以内。四次 CUDA 运行之间也存在最多 `6.89e-5` 的差异。旧着色器对应的超差数量为 57、70、52、72。此处仍按原上限判定失败，需继续分析不同接触排列下的动态刚体冲量累加与多帧误差传播。

### 接触集中时的归约

小于 128 行的区间由单线程处理。每个长区间的前 128 行包含唯一一个 128 行块的起点。对应工作组从区间首行开始跨步取数，通过共享内存树形归约得到未归一化结果。此分配不依赖子组宽度，也省去了为每个空槽启动整个工作组的开销。边界测试包含 127、128、129 和 10,061 行区间、非对齐起点、别名节点拒绝和重试。

`particles.exe` 在支持 GPU 时间戳的队列上输出 `Dense particle contacts`。固定 11,340 行，其中 10,061 行集中在同一槽，位置与刚体速度不变，使用设备本地内存并预热一次。每次进程运行统计 9 组、每组 8 次完整约束求解的每轮耗时中位数。RTX 3070 Laptop 上交替运行三轮，原串行归约分别为 3,780、3,723、3,797 微秒，工作组归约分别为 155、128、128 微秒。计时包含粒子端与刚体端求解、归约和相应屏障，不含接触生成、准备、传输、提交或完整场景调度。该测量只代表这组密集输入，未与 CUDA 计时对比。

补偿求和改动前后交替测量上述场景，原版 Vulkan 两次中位数为 778.860、940.156 微秒，改动后为 883.224、735.732 微秒。测量期间观察到笔记本 GPU 处于 P5、420 MHz 状态，波动明显，尚不能确认改动带来的耗时变化。

## FEM 体积运动与休眠

[VolumeMotion](source/vulkan/VolumeMotion.h) 记录一个活动批次。四个存储缓冲区分别存放输入、已提交状态、候选状态和工作区。调用方在 GPU 提交完成前保持描述符与资源有效。主机参数检查失败时丢弃命令缓冲区。设备端错误按位累积，后续阶段和整批提交均受状态字控制，调用方在完成后检查状态字，再决定是否使用工作区中的事件。状态字的 1、2、4、8、16、32、64 位值分别表示描述、四面体索引、Jacobi 列表、初始状态、运算结果、外部或形变修正、碰撞网格嵌入错误。

[着色器](source/vulkan/VolumeMotion.slang)按各体的顶点数构造一维逻辑区间，体间留出 127 个虚拟槽位，避免 128 个线程的工作组跨体。每组查一次归属，使用共享内存归约非负速度平方和活动标记，再跨组原子合并。逻辑区间过长时用二维调度，无需为间隔分配显存，也不要求 32 线程子组。预测与子步区分 PGS、TGS 帧初施力和 TGS 逐子步施力。支持全运动学和部分运动学、速度限制、禁用重力、阻尼、推测式 CCD 偏移、四面体重心映射、外部修正、稀疏 Jacobi 修正、速度混合、稳定阻尼和睡眠转换位图。

[CUDA 采集器](tests/vulkan/VolumeMotionReference.cu) 直接链接固定版本的 `softBodyGM.cu.obj`。三组各 160 个体，每组 11,380 个模拟顶点、10,900 个四面体、5,810 个碰撞顶点、3,316 个 Jacobi 索引。活动体顺序与底层对象相反。对 22 份快照和帧末报告共 4,518,000 个浮点分量做有限性和绝对误差检查，限值 `1e-5`。本机最大绝对误差分别为 `1.1920929e-7`、`1.49011612e-7`、`1.1920929e-7`。活动标记、转换位图逐位一致。[回归](tests/vulkan/VolumeMotionRegression.h)另测短缓冲、别名、调用顺序、11 次设备故障、65,537 个体的二维调度、末尾无穷速度注入、回滚及重试。

外部和形变修正由测试输入提供。这里只核对修正的消费及运动阶段，未验证真实弹性求解、接触与附件耦合、塑性、应力、公开场景与 Direct GPU 接口。65,537 个体测试直接调用内部调度，不代表公开场景容量。

### 可变形材料和场景同步

Vulkan 构建启用 SDK 原有的 `PxPhysics::createDeformableVolumeMaterial` 和 `createDeformableSurfaceMaterial`、材料池、主表、引用计数、属性与场景事件。体积材料创建和释放共用材料池互斥锁。未修改公开头文件。[公开接口回归](tests/vulkan/DeformableMaterialRegression.h)创建两类材料各 257 个，检查分页、属性修改、引用保活、两个 GPU 场景异步处理变更、句柄复用及清空。原版 CUDA 和 Vulkan 使用相同用例。

[场景快照](source/vulkan/DeformableMaterials.cpp)检查 Vulkan 设备、材料索引和对象归属，仅复制已同步的数值字段。调用方在取值时保持材料引用有效。[双场景回归](tests/vulkan/VolumeSceneMaterials.h)验证先推进的场景看到新模型和系数，另一场景保持旧值，直到自己同步。随后烘焙网格用旧材料建立计划，在释放源网格后从新快照更新，再尝试无效更新并核对 24 组轨迹。弹性约束只消费杨氏模量、泊松比、阻尼和材料模型。表面材料、塑性阈值与摩擦系数可从快照读取，相应 GPU 物理仍待接入。

### 形状与材料绑定

[形状回归](tests/vulkan/DeformableShapeRegression.h)通过 `PxPhysics::createShape` 建立独占的体积四面体形状和表面三角形形状。释放原网格引用，交替更换材料 17 次，比较专用和通用读取结果。最后释放应用侧材料和形状，检查对象数量回到初始值。两类形状均保留 SDK 的几何与材料引用计数。体积计划在父网格释放后通过已挂接形状解析场景材料。

这里保留一处有意的行为差异。原版 `NpShape::getMaterialFromInternalFaceIndex` 对这两种形状都查刚体材料表。用全新 SDK 实例让三张表从同一索引开始，原版两次通用查询均取到了同索引的刚体材料。Vulkan 构建按形状标记选择材料表，返回的指针必须与专用接口一致。CUDA 对照保留原始查询结果。该差异不修改上游源码，未对无效三角形编号作行为保证。

解压开发包后，示例工程同时生成 [DeformableClient](tests/vulkan/InstalledClient/Deformable.cpp) 与 `ParticleClient`。前者仅使用公开头文件和导入库，测试形状、材料及两个 GPU 场景。另有[体积对象测试](tests/vulkan/VolumeActorRegression.h)，覆盖形状与网格独立拆装、属性、四个设备视图和全部 16 种脏标记组合。公开场景中插入和模拟可变形体仍待实现。

### Vulkan 体积对象与互操作

[公开入口](include/PxVulkanDeformableVolume.h)用 `PxCreateVulkanDeformableVolume(physics, context)` 替换需要 CUDA 管理器的工厂调用。保留 `PxDeformableVolume`、原形状和网格挂接、求解参数与 `markDirty`。原 CUDA 指针访问在 Vulkan 构建中报告错误并返回空，应用使用 `PxGetVulkanVolumeBuffer` 按字段获取借用的存储缓冲区、字节偏移及长度。外部写入须在同一设备上完成，同步后标记修改字段。分离对应网格或销毁对象后视图失效。

主机初始化沿用 `PxDeformableVolumeExt::allocateAndInitializeHostMirror`，CUDA 管理器传空，四个数组交给 `PxFreeVulkanVolumeHostMirror` 释放。保留变换、质量更新与 `copyToDevice` 的原始嵌入计算。无 CUDA 时只接受空流，上传同步完成。直接使用 `PxUploadVulkanVolumeData` 与 `PxDownloadVulkanVolumeData` 可选择字段进行原始传输，不会重建嵌入。初始化使用 SDK 原有的主机操作，弹性投影和运动仍由 GPU 执行。原版变换会修改辅助数据中的静止矩阵，多个体共享辅助数据时须避免重复变换。

[上游网格析构](source/geomutils/src/mesh/GuTetrahedronMesh.cpp)直接删除子网格和辅助数据。旧的独立形状测试仅验证了材料操作，无法证明子网格存活。Vulkan 构建改为父网格持有子对象的初始引用，子网格不独立注册到工厂。体积对象持有上下文、独占形状、仿真网格及辅助数据的引用。测试释放父网格和调用方形状引用后，检查子对象的引用计数并读取顶点、逆质量和材料。独占形状绑定以内部挂接数判定，公开 `PxShape::getActor` 只返回刚体。更换碰撞网格前须先分离形状，防止设备数组大小和嵌入映射失效。

### 分区四面体弹性

[VolumeElastic](source/vulkan/VolumeElastic.slang) 使用独立计算管线，与运动阶段共享四个缓冲区。传入 `VolumeSchedule` 时，输入追加初始旋转、分区指令、逆静止矩阵、材料和副本前缀。每个四面体有一个持久旋转，随候选状态整体提交。按分区顺序调度，每个线程独立处理一个四面体，接收先前分区写出的顶点或读取当前状态。每轮末尾按原顺序对同一顶点的副本位移求平均，在 GPU 上同时更新速度、位置和帧位移。相邻分区用 Vulkan 内存屏障同步。没有子组宽度假设，也不需要浮点原子加法。

分区指令由调用方提供，最多八个有序分区。开始求解前，GPU 检查四面体排列、源和目标顶点、唯一写入、严格的分区先后关系、副本分组、旋转和材料。检查表占用临时转发槽位，验证结束后由求解器复用。状态字的 128、256、512 位值分别标记调度、材料或旋转输入、弹性计算失败。PGS 在帧内累计乘子。TGS 每次位置子步调用一次 `solveElastic()`，本轮乘子从零开始。位置子步结束后，`solveElastic(true)` 保留子步时长，继续做速度轮求解，不再推进位置预测。

[材料实现](source/vulkan/VolumeConstitutive.slangh)包括共旋转和 Neo-Hookean 两条路径、体积项、弹性阻尼、泊松比为 0 和 0.5 的分支、零刚度以及零静止矩阵。旋转提取首轮上限 100 次，后续上限 4 次，停止阈值 `1e-6`。角度先以 FP32 开方，轴归一化再取倒数。直接缩并为倒平方根会改变暖启动旋转与后续迭代的停止位置。矩阵积、质量加权边修正和缩放也需保留指定乘积的舍入点。代码使用显式 `fma` 与 `precise`，不依赖厂商指令。

[原版对照](tests/vulkan/VolumeElasticReference.cu)直接运行 `sb_gm_cp_solveTetrahedronsPartitionLaunch` 和 `sb_gm_cp_averageVertsLaunch`。每种求解器使用 129 对共面相邻四面体，645 个顶点、258 个四面体、774 个末端副本，含固定点、共享面转发、并行副本、冷热启动和不同材料。PGS 与 TGS 各 6 轮。[测试](tests/vulkan/VolumeElasticRegression.h)比较位置、速度、帧位移、旋转和乘子共 111,456 个有限分量，绝对误差上限 `1e-5`。RTX 3070 Laptop 本次实测所有分量最大绝对差为零。另测主机参数拒绝及 15 次设备故障，包括非法计划、重复写、同分区依赖、末轮旋转污染、回滚和重试。

### 体积设备数组

[VolumeStreams](source/vulkan/VolumeStreams.cpp) 单独持有碰撞位置、碰撞静止位置、仿真位置和速度的四个设备局部缓冲。碰撞和仿真网格独立拆装，成对分配失败时撤销该对分配。传输前检查字节范围、别名、标志与网格规模。首次载入仿真数据时复制到设备局部的已提交状态，保留求解器自己的旋转和唤醒记录。求解后从已提交状态向三个动态数组回写，静止数组不参与求解。当前单体路径每帧额外复制 `16*(2*n+m)` 字节设备数据，n、m 分别为仿真、碰撞顶点数。RTX 3070 Laptop 上用 Vulkan 时间戳独立测三次，每次预热 4 批再采 21 批。三个动态数组共 240 字节时，全量汇入的单次中位耗时为 3.11–3.25 μs，回写为 3.19–3.26 μs。10 MiB 时分别为 58.72–59.66 μs 与 59.24–59.49 μs，回写的批均值 P95 最高为 126.09 μs。包含设备屏障，复用热缓冲，排除主机传输和物理解算。小网格应优先合并多体的同步，大网格需要评估直接提交到独立数组来减少复制。此测量不能用于推断整个场景对 CUDA 的性能比。

烘焙网格回放逐帧从四个设备数组下载到测试暂存区。每组先在第九次投影前污染最后一个四面体的旋转，要求 512 错误码、四个数组逐字不变，再正常推进。静止数组 15,360 个原始字只计保存完整性。下载和数值比较属于测试，未用于推进仿真。

### 体素分区与烘焙网格

[体素求解](source/vulkan/VolumeVoxel.slangh)每个线程装入八个顶点，按局部拓扑依次更新五或六个四面体，再写回整格。五四面体单元支持两种剖分方向。GPU 检查局部顶点、拓扑、材料、旋转、四面体归属、同一有序分区内的写冲突、Jacobi 顶点集合和最大共享数。前八个有序分区之后的单元使用 Jacobi 方式，通过 32 位整数原子比较交换累加 FP32 位移，再单独调度按体缩放和回写。没有浮点原子扩展依赖。首次有序求解的旋转上限为 100 轮，后续和 Jacobi 为 4 轮。有序体素和 Jacobi 在旋转矩阵与体积投影中的乘加舍入次序不同。

[CUDA 体素采集器](tests/vulkan/VolumeVoxelReference.cu)在每组输入中使用 129 条各含三个相邻单元的网格条，每条后两个单元在 Jacobi 分区共享四个顶点。涵盖固定顶点、两种材料、两种剖分数量和两种求解器。[回归](tests/vulkan/VolumeVoxelRegression.h)逐轮比较位置、速度、帧位移、旋转和乘子，合计 24 轮、900,936 个分量，绝对误差上限 `1e-5`，本机实测最大值为零。另测 30 次设备故障、回滚和重试。两个贡献相加不涉及多项和的顺序差异，更多冲突的数值稳定性仍待实测。

[真实烘焙回放](tests/vulkan/VolumeCookedRegression.h)用 SDK 的 `createDeformableVolumeMeshNoVoxels` 生成 5 顶点、4 四面体的网格，另用 `createDeformableVolumeMesh` 生成 84 顶点、160 四面体、32 个体素的网格。[六四面体测试](tests/vulkan/VolumeCook.h)通过 `PxTetMaker` 生成 84 顶点 192 四面体与 316 顶点 972 四面体两种网格，另复制末尾单元两次让 SDK 烘焙器生成第九分区，在 8 个顶点上累加修正。

[VolumePlan](source/vulkan/VolumePlan.cpp)在绑定时读取 SDK 烘焙数据。转换本地索引、分区指令、碰撞嵌入、材料与初始旋转，保留 Jacobi 顶点首次出现顺序，按最大关联单元数确定形变缩放。体素与 CUDA 一样使用首个子四面体的材料。构造失败保留已有计划，写入前检查目标流和容量。当前一次构造一个体。测试通过公开 Vulkan 对象独立生成初始状态，与[原版 CUDA 公开场景](tests/vulkan/VolumeSceneReference.cpp)的 29,408 个初始分量逐项对照，实测数值一致。回归程序从这些 Vulkan 设备数组读取初值并传给内部求解器，随后独立推进 32 帧，逐帧完成 8 轮位置求解和 1 轮速度求解。PGS、TGS 分别测试重力和剪切，合计 24 组、768 帧、925,696 个位置、速度和碰撞网格分量。TGS 速度混合先将瞬时速度乘以权重并舍入，再与帧平均速度做融合乘加。反过来计算时，剪切场景第 32 帧曾有一个速度分量绝对差为 `1.04364e-5`。调整后本机对应分量全部数值一致。只比较前述三个输出，静止位置缓冲区另作保真检查。候选端使用内部调度，仍需接入场景和资源生命周期。

不同网格的多体批处理、非均匀材料绑定、塑性、应力、表面与体积接触、附件、双向耦合、公开 FEM 场景与 Direct GPU 尚未通过端到端验证。

## 复现

在工作区根目录使用 PowerShell 7。默认使用 VS 中的 v143 14.44、Ninja、CMake、CUDA 12.8、Vulkan SDK 1.4.341.1 和 Python。`out/cuda` 与 `out/vk` 为两个独立 Release 构建目录。测试在独立进程加载各自的 DLL。

```powershell
& ./engine/physx/tests/vulkan/Run-Windows.ps1
```

单独运行 Vulkan 粗筛和场景测试时可加 `-VulkanOnly`。重放 TGS 需要同时加 `-TgsReference D:\path\tgs.ref`，参考文件来自相同源码和测试版本的 `out/cuda/tgs.ref`。格式标记为 `PhysX-4f5f4773/TGS/68`，旧文件需重新生成。`bp.trace`、`scene.trace`、`particles.ref`、`particle-primitives.ref`、`particle-constraints.ref`、`particle-box-v2.ref`、`particle-pair-modes-v4.ref`、`particle-hulls-v1.ref`、`particle-cores-v1.ref`、`particle-meshes-v1.ref`、`particle-sdf-v2.ref`、`particle-links-stock-v1.ref`、`particle-links-propagated-v1.ref`、`volume-motion-v1.ref`、`volume-elastic-v1.ref`、`volume-voxel-v1.ref`、`volume-v2.ref` 和 `tgs.ref` 都先写入独立临时文件，程序正常退出后逐个替换，避免离线重放读到正在写入的单个文件。这些文件不构成一次原子更新，跨版本重放应取同一次完整运行的文件。Windows 下离线重放读取 `tgs.ref` 时可能阻止替换同一路径。使用同一参考目录时应等生成结束后再重放，或从独立快照并行读取。`-SkipBuild` 仅在已确认库是最新构建时使用。CUDA 参考机的目标架构可通过 `-CudaArch` 指定，本机为 86。脚本要求验证层，启用同步校验。验证层报错、任何 Vulkan 重复对、逐帧集合不同、TGS 或 PGS 数值检查不通过或构建丢失着色器依赖均应导致失败。

在第二台机器上使用相同测试版本生成的 `bp.trace`、`scene.trace`、`particles.ref`、`particle-primitives.ref`、`particle-constraints.ref`、`particle-box-v2.ref`、`particle-pair-modes-v4.ref`、`particle-hulls-v1.ref`、`particle-cores-v1.ref`、`particle-meshes-v1.ref`、`particle-sdf-v2.ref`、`particle-links-stock-v1.ref`、`particle-links-propagated-v1.ref`、`volume-motion-v1.ref`、`volume-elastic-v1.ref`、`volume-voxel-v1.ref`、`volume-v2.ref` 和 `tgs.ref`，可以离线复核刚体、关节、粒子预测、事件和内核。旧版参考目录缺少 `particles.ref` 时会警告并跳过粒子回归，不能作为完整验证。粒子回归要求 `particle-primitives.ref`、`particle-constraints.ref`、`particle-box-v2.ref`、`particle-pair-modes-v4.ref`、`particle-hulls-v1.ref`、`particle-cores-v1.ref`、`particle-meshes-v1.ref`、`particle-sdf-v2.ref`、`particle-links-stock-v1.ref`、`particle-links-propagated-v1.ref`、`volume-motion-v1.ref`、`volume-elastic-v1.ref`、`volume-voxel-v1.ref`、`volume-v2.ref` 与 `particles.ref` 同目录。完整复核还需 `particle-scene-v4.trace`。把这十九个文件放入独立目录，场景轨迹需包含两个求解器的报告（含运动学切换模式 5）、关节记录、240 条形状查询记录、4,104 条 Direct GPU 刚体读取记录、6,939 条写入后记录、6,156 条 D6 力与力矩读取记录（含断裂场景）、3,072 条直接接触报告、8,462 条 SDF 查询记录、72 帧 SDF 碰撞记录、32 对 SDF 镜像记录、1,944 条多关节体记录、72 条独立支撑体记录、20 条零自由度睡眠记录、2,304 条多关节体设备读写及运动学记录、120 条质心记录、60 个雅可比矩阵、60 组重力补偿向量和 240 条逆动力学及质心动量记录及末尾 672 条连杆接触记录、108 条六向碰撞记录、60 条同一连杆多关节记录和 960 条连杆外部关节记录，以下示例沿用本机 `out/cuda`。`-OfflineReference` 会跳过 CUDA 构建及执行，仍然运行逐字段对照。`-OutputRoot` 可单独指定构建目录，避免复用其他配置的 CMake 缓存。

```powershell
& ./engine/physx/tests/vulkan/Run-Windows.ps1 -OutputRoot ./out/standalone -OfflineReference ./out/cuda
```

本机在单独的 PowerShell 进程内移除 CUDA 路径和环境变量，确认找不到 `nvcc` 后从空目录构建 Vulkan。四个 PhysX DLL、`bp.exe`、`resources.exe`、`particles.exe` 和 `tgs.exe` 的直接依赖中均未检测到 CUDA、NVRTC 或 PhysXGpu。机器上仍有 NVIDIA 驱动及 CUDA 安装，需另在没有 CUDA 的 AMD 或 Intel 主机上验证。

SDK 自身从 `engine/physx` 顶层 CMake 开启 `PX_GENERATE_VULKAN_PROJECTS=ON` 并关闭 `PX_GENERATE_GPU_PROJECTS` 即可选择 Vulkan。构建时将 SPIR-V 嵌入库，运行时使用 Vulkan 加载器。当前 Vulkan 构建仍保留上游的 `DISABLE_CUDA_PHYSX`，许多 CUDA 专有场景接口仍待改造。原 CUDA 配置保留，尚未验证两种后端同库共存。测试脚本的双构建方式是当前验证基准。

## 已接入和已验证的部分

- [公开上下文](include/PxVulkanContext.h)支持设备序号、硬件选择、验证层和引用计数。调用方先创建 Foundation，再创建上下文。静态描述符布局保持原样。独立粗筛调用 `PxCreateBroadPhase(desc, *context)`，指定 `eGPU` 并留空 CUDA 管理器。旧签名的 `desc.isValid()` 仍沿用上游 CUDA 校验，重载有自己的入口校验。
- 对只开启 GPU 粗筛的场景，既可调用 `PxCreateVulkanScene(physics, desc, *context)`，也可用原来的 `physics.createScene(desc)` 和默认 GPU。调用 `simulate/fetchResults` 的方法不变。这个设置按 PhysX 原有组合使用主机侧形状更新、任务调度、窄相和动力学。下文单独说明开启 GPU 动力学的路径。
- [粗筛着色器](source/vulkan/BroadPhase.slang)维护 GPU 常驻前后帧数据。每帧上传变化项，按新旧包围盒并集排序，构建平衡层次树，只由变化项发起查询。GPU 做分组与环境 ID 过滤、事件判断、规范化和去重。独立接口的输出按配对集合比较。场景入口按 [PxgAABBManager](source/gpubroadphase/src/PxgAABBManager.cpp) 原有分工，在主机上用 `PxSort` 按两个形状编号依次降序整理新增和删除的配对，与 [ReportMore](source/gpubroadphase/src/PxgCudaBroadPhaseSap.cpp) 一致。保留全部报告供重复检查。上游独立接口没有执行 `PxgAABBManager` 的去重步骤，原始轨迹保留在 `out/{cuda,vk}/bp.trace`。测试还会用独立枚举结果交叉验证。
- 独立接口在输出溢出后回滚 GPU 状态。场景无法重放整个仿真步骤，失败后标记损坏并通过 `fetchResults` 的错误状态报告，必须重建。已测试正常帧、扩容、密集重叠、删除、复用、空更新、距离变化、两种环境 ID 编码及容量溢出。尚需测试分拆的 fetchResultsStart/Finish 流程、设备丢失、长期并发及故障注入。
- [TGS 速度归约](source/vulkan/TgsAverage.slang)独立运行，通过共享内存实现分段归约，保留 6 分量更新、打包布局、多字位掩码与无引用时不写回的行为。CUDA 参考驱动直接链接上游 `solverMultiBlockTGS.cu.obj`。当前 Slang 版本直接发射 SPIR-V 时测试有乘加舍入差异，针对该内核采用 `-emit-spirv-via-glsl` 生成带 `NoContraction` 的模块。已进入 Vulkan 刚体场景求解循环。
- [TGS 刚体计算](source/vulkan/TgsBodies.cpp)在同一命令缓冲区录制初始化、重力和外加速度、归约、位置或速度传播及运动速度回写。每个刚体独立计算位姿，另一次调度并行写入各分区。输入位置和归约区域相互独立。提交前绑定一次描述符，完成前禁止重绑。调用方必须在提交结果前检查状态字。GPU 首先用位图检查目标范围与重复写入，失败时所有后续刚体和归约阶段都跳过写入。
- [独立刚体对照](tests/vulkan/TgsReference.cu)直接调用上游五个 CUDA 内核。测试输入含静态占位、运动学刚体、六轴锁、禁用重力、外力、奇异和非对角惯量、稀疏逆序映射和多字掩码。每例包含四个位置子步，分别测试首次位置迭代归约或最终速度迭代归约。这组回归保留双方共享的固定约束输出，便于隔离刚体阶段的差异。
- [刚体接触求解](source/vulkan/TgsContacts.slang)接收已准备好的动态刚体接触行。GPU 从当前速度和位移判断活跃分区，统计各刚体的活跃位，逐分区计算质量分摊、法向冲量、柔性接触、摩擦锥投影和扭转摩擦。每个线程处理一个接触片，物理数据按 32 个槽位分批，执行不依赖硬件子组宽度。压缩的变长行池与接触头共用一个缓冲区。每轮求解后直接在设备上归约和传播速度。`TgsBodies::solveContactIsland` 按调用方指定的迭代次数和施力模式录制连续计算，位置循环后保存运动速度，速度循环保持位姿不变。
- [接触数据布局](source/vulkan/TgsContactData.h)按每批 32 个头、每头 128 字节、每行 64 字节组织。预制约束行的调用方提交各分区累计批次数、初始速度引用和清零的活跃掩码。紧凑接触片路径在设备上生成速度引用。GPU 检查输入及最终输出与刚体和分区号的对应关系，约束只可向后续分区或专属归约区写入。索引越界、重复写入、输入缺失、跨分区错接和约束行重叠会设置错误位并阻止求解。动态刚体之间的接触使用分区批次，紧凑路径还支持动态刚体与静态、运动学对象的接触。预制的一维刚体关节行已接入同一迭代循环。公开场景可提交使用主机回调生成原始行的刚体关节。D6 使用设备端行生成，普通刚体与连杆端点均可参与外部关节。

## 当前实测基线

Windows，RTX 3070 Laptop 8 GiB，驱动 616.56。粗筛 120 帧逐帧匹配，新增 57,549 对，分离 53,462 对。CUDA 原始轨迹另有 1,303 条重复记录，Vulkan 无重复。普通环境与打包环境两组各 150 帧，双方球体最终高度均为 0.5。TGS 速度归约对照 135 组，测试数据逐位一致。设备和样本之外的行为仍待验证，未测得可发布的性能指标。

TGS 刚体对照覆盖 16 Hz 和 60 Hz，合计 224 组。子步速度池快照、最终速度池、掩码、位移、运动速度和只读字段逐位匹配。60 Hz 下角位移累加需要融合乘加，线位移需要先乘后加。CUDA 的 `__sincosf` 与 SPIR-V 三角函数实现存在差异，旋转四元数分量的最大绝对误差为 `3.57627869e-7`，分量误差及模长平方相对 1 的绝对偏差均要求不超过 8 个 FP32 epsilon。四组异常映射检查状态码及输出不变。以上误差界限仅针对这些固定样本，长时间积分漂移、近奇异矩阵、极端速度和其他硬件均需继续测试。

### 真实接触求解内核对照

[接触测试](tests/vulkan/TgsContactCases.h)提供已分区的接触头与约束行，CUDA 驱动将其转为上游数组布局，直接调用 `markActiveSlabTGS` 和 `solveBlockUnified`。双方独立计算冲量及每一轮的速度。130 组覆盖最多 129 对刚体、33 个 slab、3 个顺序分区、跨批次更换接触对象、1/2/4/8 次位置迭代、0/1/2/4 次速度迭代，包含逐子步施力开关。每组先记录每轮活跃掩码和首个接触片的四个冲量，再复用原显存执行无中间复制或等待的后端循环。两次 Vulkan 运行的六个缓冲区逐位相同。另有 6 组故障注入通过，求解数据保持原样。

CUDA 对照中，活跃掩码、摩擦失效标志、只读数据和未使用槽位逐位匹配。最终有 28,114 个承受法向冲量的接触片，其中 12,084 个出现滑动，8,899 个保持静摩擦，其余未配置摩擦。两端均检查法向冲量上下界。速度池、位移、运动速度和冲量等 3,185,138 个浮点采样中有 379,726 个非零差值，最大绝对误差 `5.96046448e-7`。旋转四元数分量最大绝对误差 `2.98023224e-8`。接触测试要求有限且绝对误差不超过 8 个 FP32 epsilon。旧的速度归约与独立刚体用例保留原有逐位检查。

摩擦锥投影对平方根舍入敏感。相同输入移除平方根残差修正时，差异采样增至 564,223 个，最大绝对误差 `8.34465027e-7`。这里记录的是指定编译器和设备上的短序列结果。

### 刚体关节的一维行求解

[关节布局](source/vulkan/TgsJointData.h) 与接触共享路由和变长存储。128 字节的头保留双方刚体、分区和速度写入地址，最高标志位区分关节。每个关节先存三对正交基向量，再紧排 0 至 20 行，每行 96 字节，整段按 64 字节对齐。GPU 检查行数、基数、存储范围和写入冲突，保留原有接触路径。关节专用的混合管线在首次使用时创建。

[Slang 求解](source/vulkan/TgsJoint.slangh) 按关节逐线程执行，一维行在同一线程内按依赖顺序迭代。每个关节直接激活双方的并行分组，引用数每轮重算。刚体初始化内核按列写入旋转四元数和平方根逆惯量，积分时只更新旋转。混合管线仍只使用四个存储缓冲区，额外开销为每个动态刚体 52 字节，每个运动学和静态槽位 16 字节。每轮旋转力臂，计算投影和几何误差，区分弹簧、等式及单边约束，限幅累积冲量。进入速度循环前执行 KEEP_BIAS 和弹簧系数处理。结束后仅汇总要求报告的行，按力臂修正角冲量，检查线性和角断裂阈值。

[数值回归](tests/vulkan/TgsContactCases.h) 使用已准备的行，含非对角惯量、零响应、不同驱动上下界、三轴正交化、单轮和多轮迭代、跨 32 位掩码的 33 个分组及关节和接触混排。[CUDA 驱动](tests/vulkan/TgsJointReference.cuh) 将相同输入转为上游布局，调用原版 `markActiveSlabTGS`、`solveBlockUnified`、`concludeBlocksTGS` 和 `writebackBlocksTGS`。49 组共 41,632 个关节、416,595 行，19,811 个断裂，断裂标记和每轮活跃掩码一致。检查每个关节的全部最终行冲量和报告、首个关节前四行每轮冲量、速度池和积分结果。四种损坏的输入在修改求解状态前被拒绝。带调试复制和无中间等待的重放逐位相同。

本机原版 CUDA 对照中，2,806,055 个数值采样有 73,793 个非零差值，最大绝对差 `2.02655792e-6`。其中 40 个归约前的临时速度分量超过 8 个 FP32 epsilon。其余类别含归约后速度、位移和冲量，最大绝对差 `4.76837158e-7`。原版快速平方根与按残差修正的平方根在摩擦锥投影时产生舍入差，后续迭代会放大该差值。该偏差仍单独跟踪。

[构建脚本](tests/vulkan/Run-Windows.ps1) 额外编译固定版本同一份 CUDA 求解源码，开启 `-prec-sqrt=true`，只从这份对象调用 `solveBlockUnified`，积分等其他阶段仍用原对象。19 组混合对照的 1,678,197 个数值采样全部相等。对原版超出 8 个 epsilon 的情况，仅在全部分组都由关节激活的混合图中检查归约前临时速度，要求按分组数折算后不超过 1 个 epsilon，且该组精确平方根对照所有数值零差异，两次 Vulkan 速度池逐位相同。最终刚体、位移、冲量和原有回归保留原门限。跨厂商轨迹和误差传播仍需验证。

### 从原始一维约束生成关节行

[Slang 预处理](source/vulkan/TgsJointPrep.slang) 直接读取 SDK 的 80 字节 `Px1DConstraint` 数组。每个关节另有一个 64 字节描述符，提供锚点、断裂阈值、质量比例、行范围和关节标志。每个工作组内的 32 个线程分别处理独立关节，使用 16,128 字节共享存储保存最多六个等式的消元数据，无子组宽度假设。单独的校验调度检查描述符、刚体速度及惯量、原始行和正交基上限，失败时向 `status[0]` 按位或入错误掩码 `0x40000`。通过校验后，GPU 将角约束的求解提示归类、稳定排序、分组正交化。禁用预处理仍保留排序。按上游公式计算弹簧、恢复速度、运动学速度修正、驱动力限幅、偏置和断裂冲量。

可直接给出路由，也可在 [TgsManifold](source/vulkan/TgsPrepData.h) 中设置关节标志、`count` 和 `jointIndex`，与分区号和分区内序号一起提交。后者复用 GPU 分区散射、环形速度写入和行空间前缀和。接触点、摩擦缓存报告和关节行按类型分别处理。两种方式都沿用四个存储缓冲区绑定，求解期间无需 CPU 排序或读回。

[原始行回归](tests/vulkan/TgsJointPrepCases.h) 在 CUDA 端调用官方 `jointConstraintBlockPrepareParallelLaunchTGS`，先保存迭代前的头、基向量和行系数，随后执行原版求解与回写。35 组共 2,712 个关节、27,667 行，1,656 个断裂。覆盖 0 至 20 行、跨批次依赖、三组并行速度、非对角惯量、零响应、力与加速度弹簧、恢复阈值，世界在 A 端和运动学对象在任意一端。分别用预排路由和由 SDK 岛图生成的逆序紧凑记录重放同一份参考，两次准备结果均逐字相同，每条路径各 216,891 个求解数值采样均相等。九种非法输入被拒绝，求解状态保持不变。

### 公开场景的刚体关节

[场景接入](source/vulkan/SceneJoints.h) 遵循 [PxgCpuJointPrePrepTask](source/gpusolver/src/PxgContext.cpp) 的职责分工。对于原来就在主机上生成原始行的约束，SDK 继续调用 `solverPrep`，传入双方质心姿态、常量块、扩展限制标志及 20 个初始化行。禁用时产生零行。按实际行数扩展映射缓冲，保留已完成的回调结果。Vulkan 执行行预处理、求解、力与断裂计算，每个关节仅回传 32 字节。校验映射及报告后，按低层约束索引更新原有写回池，沿用 SDK 的 `getForce`、断裂检测和事件派发。固定版本中 D6 使用 `eGPU_COMPATIBLE`，这类关节由下述 GPU 路径处理。

[上游调度](source/gpusolver/src/PxgTGSCudaSolverCore.cpp) 在无多关节体且总槽位数乘并行分组数不超过 944 时，对位置迭代使用 `solveWholeIslandTGS`。该路径从累计状态读取运动学端的速度和位移。速度迭代及更大场景的独立分区路径从零速度槽出发。Vulkan 保留分区调度，根据相同条件选择数据源，动态分区内同时使用运动学端旋转增量。944 是复现固定版本数值行为的分支条件，超出后仍在 GPU 求解。

[公开场景回归](tests/vulkan/JointSceneRegression.h) 对照 9 组各 12 帧的固定关节及自定义约束，包含两种世界端顺序、动态与运动学连接、接触承载、禁用与常量更新、变步长、休眠唤醒、释放重建和断裂。另用 942 和 943 个动态体各加运动学端与静态槽位，逆序创建关节、分批移除重建、断裂后再次建约束。TGS 首帧被牵引物体的 x 坐标在两组分别为 0.015625 和 0.0078125，PGS 两组均为 0.0078125。RTX 3070 Laptop 上，每个求解器分别比较 22,728 对记录，事件及状态字段一致，输出数值最大绝对差为 0。尚需逐类验证其他扩展关节、多关节体耦合及跨厂商数值。

### D6 设备端行生成

[Slang 实现](source/vulkan/TgsD6.slang) 从刚体预积分生成的质心姿态和原有的 448 字节 D6 常量块构造约束。C++ 检查关键字段的大小与偏移，将常量块和描述符编号写入原始行缓冲末尾。普通回调行紧排在前，D6 每个关节保留与 CUDA 相同的 20 行输入容量。一个 64 线程工作组处理最多 64 个关节，无子组宽度假设。设备端写入实际行数、双方力臂、逆质量缩放和约束行，屏障后由现有分区与前缀和分配求解空间。整段过程不调用主机 D6 求解回调，也不等待行数读回。当前逐帧上传活跃关节常量，设备缓冲和求解区仍需容纳最坏情况，同一存储缓冲区受 `maxStorageBufferRange` 限制。大规模场景的常量增量更新及内存占用仍需优化。

实现了线性驱动、独立扭转与摆动驱动、SLERP、加速度和力驱动、扩展角度、硬软限位、恢复、距离与非对称线性限位、单轴摆动、椭圆锥和金字塔限位及两者并用、单摆动轴锁定及一般锁定。保留 SDK 椭圆投影最多 20 次迭代。扭转角对归一化的舍入敏感，第二次归一化在求倒数前用平方根残差修正幅值，反三角函数在缩小的角度区间内计算。

[CUDA 参考](tests/vulkan/TgsD6Reference.cuh) 链接固定版本原始 `constraintBlockPrePrep.cu.obj`，直接调用 `constraint1DPrePrepLaunch`。六个自由度各取锁定、有限、自由三种状态，全部 729 种组合各测四套数据。另加四组交换端点、同时启用六个驱动与多类限位的满行输入，包括从 CUDA 场景保存的非轴向姿态。[Vulkan 重放](tests/vulkan/TgsD6Regression.h) 逆序安排 2,920 个描述符，核对 25,760 行、力臂、缩放、禁用、求解提示与标志，并检查未用行未被写入。含 27 个零行关节及 6 个满 20 行关节。另测错误编号、越界刚体、关节编号错接及行和姿态缓冲不足。RTX 3070 Laptop 实测，行数、标志和提示均一致。498,720 个数值采样中有 44,343 个非零差值，最大绝对差 `4.76837158e-7`。

[公开 D6 场景](tests/vulkan/D6SceneRegression.h) 混排 150 个 D6 及固定关节，覆盖 25 类配置、世界端互换、变更驱动目标、禁用和断裂。另在[关节场景](tests/vulkan/JointSceneRegression.h) 对照动态连接、运动学牵引、接触承载以及休眠和重建时的 D6 与固定关节切换。每个求解器各 1,848 条记录。事件与标志精确对照，姿态和速度分量使用绝对差。力和力矩按 SDK 逆时间步还原为冲量，使用 `abs(ΔJ)/max(1,abs(J_CUDA))`。这三类数值的测试上限均为 8 个 FP32 epsilon。RTX 3070 Laptop 上的最大差值如下，按显示精度向上取整。

| 求解器 | 姿态 | 速度 | 力 | 力矩 | 归一化冲量 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TGS | `7.38e-7` | `1.2e-7` | `4.05e-6` | `6.89e-6` | `5.94e-8` |
| PGS | `0` | `1.5e-8` | `4.77e-7` | `4.77e-7` | `3.73e-9` |

需继续跟踪远离原点时力臂对差值的放大效应。

### 从接触点生成约束并回写

[准备着色器](source/vulkan/TgsPrep.slang)读取世界空间刚体位姿和初速度、平方根逆惯量、已分组的接触点、材料参数、目标速度、冲量上限、质量缩放和历史锚点。它按局部法向、锚点间距和滑动状态匹配缓存，选择最多两个摩擦锚点。先生成接触头，检查行范围、写入冲突和分区连接，再生成法向、双切向与扭转约束行。求解完成后写回法向冲量、世界空间摩擦锚点与摩擦冲量、滑动状态。所有阶段与刚体求解共用一条命令缓冲区。

[输入布局](source/vulkan/TgsPrepData.h)和 [PrepStream](source/vulkan/TgsPrep.h) 为内部接口。可接收已排好批次和速度映射的接触片，也可接收带真实分区号和分区内序号的乱序紧凑数组。源缓冲区按刚体、接触片、接触点、历史索引排列。缓存按上一帧与当前帧两个不重叠的区间使用，回写数据紧随两个区间之后。只在状态字为零时提交当前缓存并交换区间。失败时生成的速度引用、接触头和当前缓存是临时数据，调用方必须丢弃。上次有效缓存、约束行、求解状态与回写区在 9 组预排输入错误和 8 组紧凑输入错误注入中均保持不变。

[准备用例](tests/vulkan/TgsPrepCases.h)与 [CUDA 参考驱动](tests/vulkan/TgsPrepReference.cuh) 直接链接 `constraintBlockPrepTGS.cu.obj` 和 `solverMultiBlockTGS.cu.obj`，调用原版准备、求解及 `writebackBlocksTGS` 内核。70 组包含 48 组不同接触条件、6 组跨分区环、1 组 16,385 个接触片的多级扫描、3 组大接触片和 12 帧显存缓存交替读写。最大接触片达到上游 8 位计数上限 255 点，检查最后一个点被选为锚点。连续帧改变接触几何并引入法向分离，实际复用 27 个摩擦片、重建 270 个。测试只跨帧保留摩擦缓存，刚体状态仍由每帧样例给定。

在本机，生成的接触头、非冲量行字段、摩擦缓存和每轮活跃掩码与 CUDA 逐位一致。速度、位移、冲量及回写等 2,385,088 个浮点采样中有 171,423 个非零差值，最大绝对误差 `4.76837158e-7`，四元数分量最大绝对误差 `3.7252903e-9`。测试保留 8 个 FP32 epsilon 上限。带调试快照及无中间复制的 Vulkan 重放逐位一致。样例以轴向法线为主，尚需更多任意方向、极端尺度、长期堆叠及跨厂商验证。

### 按上游分区生成速度引用和约束行偏移

上游 [PxgIncrementalPartition](source/gpusolver/src/PxgConstraintPartition.cpp) 在 CPU 上增量维护真实分区，按 `gpuMaxNumPartitions` 合并调度。[TgsPartitionPlan](source/vulkan/TgsRouting.cpp) 按同一顺序从真实分区的接触片数量生成起始批次和累计批次数。紧凑路径保留原始分区号和分区内序号，不重新着色。表项按 8 字节上传，超过 64 KiB 时分段录制。此表描述动态刚体间的接触片，静态和运动学接触按下文的独立顺序求解。

[Slang 内核](source/vulkan/TgsRouting.slang) 将乱序输入映射到每批 32 个位置，通过原子操作检查条目占用，逆序遍历合并分区，生成每个刚体在各 slab 的首个速度引用和每个接触片的输出位置。上游在每 32 个真实分区内维护环形链。跨 slab 时，[CUDA 设备函数](source/gpusolver/src/CUDA/constraintPrepShared.cuh) 使用后继节点所属 slab 的归约位置。GPU 先链接 slab 内的约束，再沿有效引用寻找环内后继，保留浮点归约顺序。校验阶段独立地反向检查每个归约位置的写入者。专门的故障测试交换同一刚体的两个归约目标，即使写入地址仍然互斥也必须拒绝。

接触头生成后，GPU 以 128 个线程为一组，按实际法向和摩擦行数分级扫描。完整组最后一个头的偏移字段暂存组总数。上层扫描和下传结束后生成独占偏移，整个过程无需 CPU 读回、子组宽度假设或跨工作组自旋。70 组测试在预留的 136,705 行里实际使用 101,603 行。该数字反映行池内的紧凑程度，测试仍预分配了完整容量。容量不足会设置状态位 4096，`TgsBodies::rowCountOffset` 给出需求量在状态缓冲区的字节偏移。用例先给出 1 行，读取需求量 150，重试 149 行仍被拒绝，开放全部 150 行后无需重新上传输入即可求解。此处复用既有显存，尚未接入场景级扩容。

[CUDA 映射对照](tests/vulkan/TgsRoutingReference.cuh) 根据测试图的环形后继调用上游 `computeRemapIndexRigidBody`，逐项验证输出位置并使用生成的速度引用运行 CUDA 求解器。Vulkan 端分别重放预排输入和乱序紧凑输入。后者不上传速度引用，故意将行偏移写为无效值。覆盖 1、2、4、8、16、32 六种分区上限，包含跨 32 分区边界、刚体在约束两端换位和缺席部分分区。70 组速度引用均逐位一致。将 CUDA 结果按实际行数紧排后，接触头和行字段通过相同检查。

### 静态和运动学接触

上游把第二个对象具有无限质量的刚体接触交给单独的求解器。[紧凑输入](source/vulkan/TgsPrep.h)中，A 是动态刚体，B 的求解索引为 0 时表示静态对象，1 至 `start-1` 表示运动学对象。此类接触片的 `partition` 为 `UINT32_MAX`，`entry` 为该动态刚体的静态接触序号。没有动态接触批次时使用 `TgsPartitionPlan::staticOnly()`。调用方提供 `staticCount` 和 `staticWidth`，后者对应 `gpuMaxNumStaticPartitions`，独立于动态分区上限。

[分组着色器](source/vulkan/TgsRouting.slang)按刚体统计数量、扫描前缀和、检查序号并按原顺序紧排接触片。准备阶段把运动学线速度和角速度计入法向、摩擦及扭转目标。[求解着色器](source/vulkan/TgsContacts.slang)在每次动态约束速度归约后执行。每组从同一动态刚体速度出发，按序执行组内约束，不对静态接触应用动态质量分摊。随后按组号升序求和并平均绝对速度，保留上游向量中一起参与运算的两个位移分量。位置传播和速度传播均使用这个结果。

长接触序列使用独立的分组索引。一组的槽号等于刚体局部编号加上首个接触片偏移除以组宽的整数商，再加上组号。若映射表和临时速度所需总空间超过直接索引方案，仍在 GPU 上按接触片编号索引各组。两种布局都按实际数量处理所有接触。测试中 11,192 个静态及运动学接触片共使用 5,864 个候选调度槽，包含空槽，未计工作组尾部填充。该数字不能推断实际 GPU 加速比。

[静态接触测试](tests/vulkan/TgsStaticCases.h)覆盖 2、34、64、130 个动态刚体，含独立和混合求解、速度目标、旋转表面、不均匀接触数量，以及组宽 1、2、3、16。[参考驱动](tests/vulkan/TgsStaticReference.cuh)转换上游掩码和批次布局，调用官方 `solveStaticBlockTGS`、`propagateStaticSolverBodyVelocitiesTGS` 以及原有准备和回写内核。Vulkan 接收打乱的紧凑输入。56 组共生成 66,464 行约束，其中混合场景计入动态约束。1,381 个运动学接触片的首个法向冲量大于零。8 帧缓存测试中复用 132 个摩擦片、重建 92 个。平移平台上的锚点累计保留 55 次，第 4 帧平台分离时 11 个旧锚点全部失效。每帧刚体输入仍由样例指定，只有摩擦缓存保留在设备上。

接触头、速度映射、缓存、活跃位和非冲量行字段按布局转换后逐位一致。540,208 个浮点采样中有 31,115 个非零差值，最大绝对误差 `9.53674316e-7`，恰好达到既有 8 个 FP32 epsilon 的上限。四元数分量最大绝对误差 `1.86264515e-9`。8 组静态输入故障验证了重复及非法序号、错误对象索引、逆质量、逆惯量和运动学标志。状态位 8192 阻止提交错误结果，刚体状态、约束行、报告区保持不变。

上述 56 组测试使用预设接触点和真实分区编号。场景级对照另见下文。完整 GPU 动力学调度仍待接通。

### 静态关节与接触联合求解

混合输入的 `staticCount` 包括关节与接触，两类约束各自从零编排序号。GPU 复用总计数前缀和，每个动态刚体额外用一个 32 位计数保存关节数量。每个刚体的关节排在接触前。第 i 组从同一份速度快照出发，先解第 i 组关节，再解第 i 组接触，每类最多 `staticWidth` 条。归约的组数由两类数量中的较大值决定。输入不满一组时不会挤占另一类的容量。关节和接触共用准备帧与时间参数，避免子步倒数的舍入差。

[混合回归](tests/vulkan/TgsStaticCases.h) 在 2、34、130 个刚体及宽度 1、3、16 下运行，含动态接触分区同时参与的场景。18 组世界 B 使用 SDK 岛图分配静态序号，另 18 组直接提供含运动学端点的静态数据，后者专门验证静态内核接受的输入。在真实分区器中，运动学关节走动态批次。CUDA 参考驱动将两种约束转换为独立的掩码与批次，调用上游关节和接触准备、求解、速度归约、回写内核。

36 组共 8,444 个关节、84,972 行关节约束、5,155 次断裂和 4,902 个承载冲量的接触片。642,644 个数值采样中有 26,381 个非零差值，最大绝对误差 `9.53674316e-7`，旋转四元数分量最大误差 `1.39698386e-9`。断裂标志及摩擦缓存逐字匹配。5 组非法输入检查重复序号、两类序号的独立上限、关节描述符越界以及行数超限。

## PGS 刚体求解

`PxSceneDesc::solverType` 默认为 `ePGS`。[场景](source/vulkan/SceneDynamics.cpp)原样保留求解器选择和迭代数。两条路径共用窄相、接触缓存、D6 行生成、动态分区及静态约束列表、速度归约、休眠和回写。沿用内部 `Tgs` 文件名，运行时由每个场景的求解器类型选择公式。公开调用方式见下方的场景示例。

- [帧循环](source/vulkan/TgsBodies.cpp)对 PGS 使用完整时间步。初始速度包含外力、阻尼、陀螺效应和轴锁。迭代槽保存速度增量，位置迭代完成后另存积分用的增量，速度迭代只修改最终速度。[积分](source/vulkan/TgsPost.slang)在世界坐标中恢复两套速度、判断休眠和冻结，每帧更新一次位姿。零次速度迭代仍保留位置迭代的输出。
- [接触准备](source/vulkan/TgsPrep.slang)把初始速度投影到法向和摩擦轴。保留恢复阈值、最大去穿透速度、冲量上限、柔顺接触的力和加速度弹簧。[接触求解](source/vulkan/PgsContacts.slangh)逐点更新线速度和角速度，两个切线轴按顺序独立限幅。默认最后三轮位置迭代和全部速度迭代求解摩擦，`eENABLE_FRICTION_EVERY_ITERATION` 使其覆盖所有位置迭代。球盒间距保留倒数平方根的中间值，避免合并运算后误差通过穿透偏置传给接触冲量。
- [关节行](source/vulkan/TgsJointPrep.slang)按 PGS 原始提示排序，消元后保存变换过的雅可比轴、端点响应和初始投影速度。[求解和回写](source/vulkan/TgsJoint.slangh)在速度迭代切换偏置，弹簧保留隐式响应。回写使用原始角轴并扣除世界力臂力矩。D6 下限的负轴、距离方向归一化和锥形限位的椭圆投影分别固定了浮点计算顺序。
- [PGS 场景对照](tests/vulkan/PgsSceneRegression.h)覆盖轴锁和陀螺效应、回弹、两种摩擦调度、五球堆叠和强制单分区、力与加速度柔顺弹簧、零次速度迭代、方盒滑动。十个场景各跑 24 帧，432 条刚体采样的接触事件、点数、锚点数和睡眠状态一致，姿态、速度、冲量最大绝对差分别小于 `1.72e-7`、`3.59e-7`、`4.81e-7`。公开关节对照见上表。
- 这些测试的 PGS 基准来自官方 SDK 公开场景。内部逐内核回放仍以 TGS 为主。仍需扩大 PGS 的网格、长时接触、多线程回调、复杂岛、容量与跨厂商回归。

## TGS 刚体帧状态

[FrameStream](source/vulkan/TgsFrame.h) 是内部求解器接口。场景缓冲依次存储按稀疏节点编号索引的 224 字节刚体记录、节点信息和按求解器序号排列的槽。槽 0 是静态哨兵，运动学对象排在动态刚体之前。调用方提供当前活跃列表、交互数和所属岛的静态接触数。准备接触时必须把同一个帧缓冲传给 `PrepStream::source`。动态对象的接触准备数据与求解器初值全部由 GPU 生成。

独立帧由[帧前内核](source/vulkan/TgsPre.slang)清理反向映射，公开场景由驻留存储提前清理。两条路径均校验节点归属、逆惯量和帧输入，随后计算阻尼、限速、轴锁、世界空间惯量、陀螺力和求解器缩放角速度。整帧和子步施力互斥。[帧后内核](source/vulkan/TgsPost.slang) 使用速度迭代后的结果和位置迭代保存的运动速度，更新世界位姿、速度快照或加速度报告、休眠累积量、冻结计时和事件标志。保留外力的标志决定是否清除加速度。设备调度之间使用计算屏障，帧内无需主机读取中间结果。

求解器槽、反向映射和生成的准备帧是临时数据。状态字非零时禁止消费输出或推进缓存。16384 表示节点冲突、越界或静态哨兵错误，32768 表示无效动态刚体输入。接触准备读取独立的帧校验结果，避免与写入错误位的其他工作组竞争。帧校验失败时保留刚体记录、接触准备源、摩擦缓存和报告。

[帧对照](tests/vulkan/TgsFrameReference.cuh) 链接上游 `preIntegrationLaunchTGS`、`initStaticKinematics` 和 `integrateCoreParallelLaunchTGS`。72 组独立样例组合了自由运动、静态与运动学接触、混合接触、两种施力模式、稳定化开关、16 和 60 Hz，以及 2、34 和 130 个动态刚体。另有 12 帧连续自由运动、1 帧胶囊与平面的双点接触、120 帧球体与移动箱体的接触和 120 帧固定地面接触。平台用例有 32 个承载刚体和 32 个自由落体。Vulkan 保留设备上的刚体记录和双缓冲锚点，每帧仅为对照读取结果。CUDA 测试驱动逐帧传递上游内核生成的记录。双点接触和移动平台的接触点由各自的 GPU 窄相内核生成。单次提交路径的运动学输入、活动对象及接触分区列表由测试提供，另有岛图驱动的分段提交对照。

本机 329 帧共对照 1,472,422 个浮点量，9,779 个存在非零差值，最大绝对误差 `9.53674316e-7`，沿用 8 个 FP32 epsilon 的上限。节点映射、事件标志、平台缓存与只读字段逐位匹配。冻结、解冻、激活和停用事件均有覆盖。移动平台和固定地面各记录 3,840 次正法向冲量，两组共复用 7,616 次锚点。9 组帧输入故障均按预期拒绝。以上为固定样本的数值回归，尚无跨厂商实测或吞吐量结论。

## 基础形状窄相与接触求解

[PrimitiveNphase](source/vulkan/PrimitiveNphase.cpp) 对应 [cudaSphere.cu](source/gpunarrowphase/src/CUDA/cudaSphere.cu) 的六种组合，包括球与球、平面、胶囊、箱体，以及平面与胶囊、胶囊与胶囊。[Slang 内核](source/vulkan/PrimitiveNphase.slang) 保留输入顺序决定的法线方向、各组合的严格或含等号接触条件、退化轴线处理和胶囊端点投影顺序。材质按上游规则组合动静摩擦、恢复系数、阻尼和柔性弹簧模式。

[PrimitiveStream](source/vulkan/PrimitiveNphase.h) 分别索引共享形状和世界变换。提供刚体容量时，设备将形状相对质心的局部位姿与稀疏节点处的刚体位姿相乘。节点编号为 `UINT32_MAX` 时直接使用给定世界位姿。每个管理器保留 96 字节，容纳此组最多两个点、一个接触片、材质和状态变化。迁移或重排管理器时，调用方需一起迁移状态。输入验证失败会保留整批原有记录。场景中包含方盒与方盒、胶囊与方盒、方盒与平面或已接入的凸网格配对时，在整批基础记录之后为每个管理器追加 4 个 16 字节的点位。管理器的状态偏移保持不变，方便切换容量和重排。混合批次的显存开销和额外调度还需优化。

[方盒内核](source/vulkan/BoxContacts.slangh) 以一个调用处理一对方盒，执行 15 个分离轴测试、参考面和入射面选择、顶点与边裁剪以及边对边接触。按 [cudaBox.cu](source/gpunarrowphase/src/CUDA/cudaBox.cu) 的顺序处理最多 12 个候选，1 到 6 个全部保留，超过 6 个时选取最深点、最远点和两个方向极值点。实现不依赖特定子组宽度。旋转矩阵共享乘积和融合乘加的舍入位置会影响平行面选择。

[方盒数据集](tests/vulkan/PrimitiveCases.h) 与上游 `boxBoxNphase_Kernel` 对照 4,099 对，0 到 6 点分别出现 1,773、41、177、814、1,059、188、47 次。检查顺序、位置、法线、分离量、材质、变化事件与 SDK 报告，最大绝对差 `4.17232513e-7`。这些样例不能证明已覆盖所有退化情况。

[平面与方盒内核](source/vulkan/BoxPlaneContacts.slangh) 对应上游 `convexPlaneNphase_Kernel` 的方盒路径。按标准箱体凸包的顶点和边序号选面并裁剪，生成最多四点的持久接触片。固定提交中，命中相邻面判定后两次遍历都使用同一最优面的顶点，设备端保留候选点的重复次数以及筛选顺序。刷新时检查相对位移、转角与切向投影变化，使用场景长度比例。接触位置由缓存的局部点重新变换，分离量由两侧缓存点投影得到。逆旋转叉积的舍入会影响后续帧的法向冲量。

持久数据按平面与方盒、胶囊与方盒，以及平面、球、胶囊、方盒、凸网格分别与凸网格的七类配对的总数分配，每对 192 字节。仅内部槽位由原子计数器分配，报告仍按管理器顺序输出。校验阶段先将旧槽内容收集至临时区，随后才允许在原缓冲区更新接触和缓存。缓存容量不足或历史索引越界置位 32，保留旧数据。当前场景将临时区放在主机可见的状态缓冲区中，只有 GPU 访问缓存内容。

[对照程序](tests/vulkan/PrimitiveReference.cuh) 使用固定源码中的 `computeBoxHullByteSize` 和 `layOutBoxHull` 打包标准凸包。259 个管理器连续 6 次检测，每帧反转顺序，覆盖小位移复用、越过重新生成距离后保持接触、分离、恢复和旋转。1,554 次检测共输出 3,298 个点，本机样本位置、法线和分离量的最大绝对差为 0。另验证少一个缓存槽位时拒绝整个批次。该组的形状为动态方盒与静态平面。

[混排回归](tests/vulkan/PrimitiveRegression.h) 重放同一组 CUDA 参考，把每帧 259 对中的 130 个方盒替换为等价的共享立方凸网格实例。混排后仍得到 3,298 个点，最大绝对差为 0。额外注入面大小、边邻接、顶点索引、缩放旋转、边数、几何偏移、零缩放和任务容量八组错误，逐字节检查拒绝时保留原接触缓冲区。

[凸网格打包](source/vulkan/ConvexHull.h) 直接读取 SDK 烘焙后的凸包，保留局部坐标、内部尺寸、面平面、顶点绕序和边邻接。要求 `isGpuCompatible()`，与上游 `cndCasePlaneConvex` 选择 GPU 路径的条件一致。相同网格在一批内只打包一次，缩放与缩放旋转按实例传递。跨帧仍重新打包，拓扑校验也会随实例重复执行。还需测量并优化设备端几何驻留、更新和释放。

[凸网格与平面内核](source/vulkan/HullPlaneContacts.slangh) 每对使用 64 线程工作组，通过共享内存同时归约面与边的投影，平分时保留原算法的特征优先级。无需特定硬件子组宽度。候选点超过 16 时先缩减，再按上游顺序合并到四点持久接触片。槽位分配和任务列表压缩在 GPU 完成，错误位 64 表示凸包或任务容量异常。当前仍由组内单线程完成最后的点集缩减与写回。

[公开网格回归](tests/vulkan/HullRegression.h) 通过 `PxCreateConvexMesh` 和 `PxConvexMeshGeometry` 运行 3、5、8、16、17、32 棱柱，每个网格各有原始、非均匀缩放并旋转缩放轴、倾斜接触三种实例。QuickHull 在本机把最后一组简化为 62 个顶点，边界组改用显式面和索引，烘焙后验证 64 顶点、34 面和每个端面 32 顶点。同一批中，每个网格还分别作为水平和倾斜支座，与球、短胶囊和两端均伸出面的长胶囊接触。支座使用旋转缩放轴的非均匀缩放。每种水平支座又分别接触方盒和独立缩放的同拓扑凸网格。66 个实例在两后端均报告 173 个点，保持单片内顺序，位置、法线、分离量和冲量各分量的最大绝对差为 `1.49e-7`。尚未覆盖任意凸包的长期运动和全部运动学顺序。

[方盒与凸网格、双凸网格](source/vulkan/PolyContacts.slangh) 使用独立的 64 线程工作组和压缩任务列表。共享拓扑时，每一侧仍分配各自的缩放旋转。顶点变换到第二个形状的局部空间后，检查面轴以及同时位于两侧法线锥内的边叉积轴。分离量为正且落在接触范围内时，再检查点到面和边到边的欧氏距离。按入射面顶点、参考面顶点、边交点的顺序生成候选，按最深、最远、两侧极值筛选至四点。两侧分离且在接触范围内时，用[支撑点单纯形](source/vulkan/PolyWitness.slangh)确定参考面的投影方向。严格裁剪未生成点时，使用单纯形求得的接触位置并检查支撑距离下界。

[内核对照](tests/vulkan/PrimitiveCases.h) 每组 582 对，连续六帧反转管理器顺序。方盒与凸网格报告 7,587 个接触点，最大绝对差 `5.96046448e-8`。双凸网格报告 7,609 个接触点，最大绝对差 `1.23865902e-7`。测试包括等深轴、严格裁剪边界、分离后重入、旋转和双向输入。每组另含在上述总数内的 64 对斜棱样本。公共垂线方向与两侧面的夹角相近，投影舍入会影响参考面选择。单纯形通过两个有向侧面测试判断三角形区域。最近点差接近 FP32 舍入误差时用分离轴保持方向，仍检查实际距离。任一类任务数超出预留容量在校验阶段置位 64。裁剪阶段若异常绕序造成交点总数超过工作组暂存容量，则置位 128 并拒绝该帧，不能消费不完整的输出。

与 CUDA 的 GJK/EPA 搜索过程不同，等深轴按公共边方向和相对位移取舍。旋转缩放、近共面边和退化接触仍需扩大差分测试。当前每对最多需要检查 126 × 126 组边，最近点细化和最终缩减有串行步骤，尚需跨设备测量最坏耗时。

[球、胶囊与凸网格](source/vulkan/RoundedHullContacts.slangh) 共用 [HullPcmNphase](source/vulkan/HullPcmNphase.slang) 的 64 线程工作组和任务列表。先在形状空间应用缩放，再并行检查凸包面与边。分离时比较点或线段到各特征的最近距离，线段平行于面时保留投影落在面内的参数区间。穿透时检查面法线和由边与线段生成的轴，仅保留位于相邻面法线之间的支撑方向。球输出单点，胶囊将两个端点的射线与所有面半空间相交，必要时按所选面的边序补点，最多四点。与胶囊和方盒共用[持久接触刷新、边裁剪与写回](source/vulkan/RoundedContacts.slangh)。

球落在面上时，按支撑顶点构造三角扇，用重心坐标计算两侧对应点，保留 FP32 权重累加的舍入。直接将球心投影到平面，曾让边界用例的缓存点从 `-0.49999994` 变为 `-0.5`，下一帧多报告四个接触。当前方法没有逐步复刻 GJK 的单纯形选取，不能由这组数据推断所有凸包的结果相同。

[内核对照](tests/vulkan/PrimitiveCases.h) 在原始立方凸包上按 `eCONVEXMESH` 类型调用固定 CUDA 的两阶段凸体检测及写回内核。球和胶囊各 518 对，连续 6 帧反转管理器顺序，检查缓存、状态变化、材料、接触顺序和报告。球组 1,746 个点，最大绝对差 `8.94069672e-8`。胶囊组 2,888 个点，最大绝对差 `1.1920929e-7`。这两组内核测试的凸包使用 SDK 的立方体顶点和面顺序，另由上述棱柱场景覆盖实际烘焙数据。

[胶囊与方盒](source/vulkan/CapsuleBoxContacts.slangh) 在方盒局部空间用六个面将线段按参数划分为至多七段，在每段上最小化线段到方盒的平方距离。当线段进入盒内时，沿方盒面法线和线段与各盒轴的叉积比较穿透深度。随后按正端点、负端点和所选多边形的边序生成至多四个接触点。缓存存储两侧局部点、共同法线、相对位置和旋转，刷新时根据切向投影及位姿变化决定是否重建，输出时再按半径和接触距离筛选。与方盒和平面的持久接触共用 [BoxPcmNphase](source/vulkan/BoxPcmNphase.slang) 调度。

[参考驱动](tests/vulkan/PrimitiveReference.cuh) 直接调用固定版本的 `convexConvexNphase_stage1Kernel`、`convexConvexNphase_stage2Kernel` 与 `finishContactsKernel`。518 对每帧反转管理器顺序，运行 6 帧，覆盖两种输入顺序、平移和旋转坐标系、端点、边、角点、穿透、持续接触、分离与重建。3,108 次检测输出 2,888 个点，出现 0 至 3 点接触片，保留相邻特征近似重合的点。各点位置、分离量及接触法线的本机最大绝对差为 `1.1920929e-7`。另验证少一个 PCM 槽时整批拒绝。

归一化时保留开方、倒数和乘法的舍入，变换后的线段端点也各自先舍入再相减。否则部分边界样本的分离量会从 `0.0312500596` 变为 `0.03125`，导致额外报告接触。Vulkan 使用专用几何求解，未复现上游通用 GJK 的单纯形热启动历史。深穿透时的多解、近退化边、四点片、连续高速旋转及跨厂商数值差异仍需扩充对照。

[PrimitiveRange](source/vulkan/TgsPrep.h) 把未经接触修改的活动管理器接入紧凑 TGS 分区。[接触收集内核](source/vulkan/TgsPrimitive.slang) 按管理器编号读取已生成的接触点和材质，为每项按批次上限分配 2 或 6 个独占点位置，保留工作单元的静止距离、支配关系、扭转摩擦和历史索引，支持既有报告地址或从设备端紧凑流获取冲量位置。窄相失败、索引越界、重复映射、已分离对象、需要目标速度的修改接触或其他分组占用保留位置均设置状态位 65536。调用方需更新活动分区或修复输入再求解。场景层按活动分区更新基础形状路由。经回调修改的接触走独立的扩展点流，与基础形状共享同一求解计划。

[CUDA 参考驱动](tests/vulkan/PrimitiveReference.cuh) 链接上游 `cudaSphere.cu.obj`，按管理器还原分配顺序无关的点和接触片。独立回归对照 138,788 次检测，含 82,956 次单点、12,123 次双点、86,700 次触碰变化及 84,384 次接触片变化。材质和状态逐位匹配，位置、分离量及法线最大绝对误差 `9.53674316e-7`。另验证空批次、缓冲区别名及容量不足、6 组错误输入。连续移动平台和 32 个胶囊双点接触片在同一个 Vulkan 命令缓冲区运行窄相、接触准备、求解和帧回写，中间没有主机读回。其他形状分组仍待扩展。

## 三角网格候选筛选

[网格打包与调度](source/vulkan/MeshMidphase.cpp) 读取 SDK 烹制的 GPU BV32 树、16 位或 32 位三角形索引、邻接、面重排与材质。多个实例可共用同一份几何数据。打包时验证每个节点和三角形只有一个归属，从子节点关系计算深度。固定版本的 [BV32 构建代码](source/geomutils/src/mesh/GuBV32Build.cpp) 在不超过 32 个三角形的快速路径中没有写入 `mDepth`。直接使用该字段会随机拒绝小网格。

[Slang 遍历](source/vulkan/MeshMidphase.slang) 对应上游 [midphaseGeneratePairs](source/gpunarrowphase/src/CUDA/convexMeshMidphase.cu) 的重新搜索分支。每组 32 个线程检查节点或叶片，通过共享内存生成掩码，每层保存未访问子节点的掩码。按高位到低位遍历节点，按低位到高位输出叶片内的三角形。先在顶点空间剔除背面，再在世界空间进行三角形与膨胀包围盒的分离轴测试。每对内部顺序与 CUDA 一致，跨对结果按输入顺序组织。

GPU 先统计候选数量，再用分层前缀和计算区间，最后重走树并行写出。计数用两个 32 位字表示，不要求 64 位原子操作。状态位 1、2、4 分别表示查询无效、几何无效和输出容量不足。失败时不写候选数组，容量不足时报告所需总数，允许复用设备上的输入重试。范围、面索引和材质槽的布局见 [MeshData.h](source/vulkan/MeshData.h)。

[CUDA 参考驱动](tests/vulkan/MeshReference.cuh) 在固定的官方 SDK 中独立烹制几何并链接 `convexMeshMidphase.cu.obj`。按碰撞对和内核给出的局部序号还原结果。[Vulkan 回放](tests/vulkan/MeshRegression.h) 使用另一次烹制的 18、2,888 和 10,082 个三角形的网格，检查正反输入、非均匀与镜像缩放、旋转、背面和七种材质槽。1,057 个查询中 265 个为空，14,998 个候选的序号、GPU 三角形编号、烹制后的面编号、材质槽和源面编号逐项匹配。请求关闭原始面重排表时，上游 GPU 烹制仍生成了该表，缺表路径尚未实测。

## 球体与三角网格接触

球体批次由前缀和的末级生成间接调度参数。容量溢出或查询失败时，工作组数为零，保留原输出。成功时，[球体接触生成](source/vulkan/SphereMesh.slang) 和 [邻接检查](source/vulkan/MeshPost.slang) 使用同一份参数，两次调度之间通过计算屏障同步，无需 CPU 读取候选数。生成阶段在网格局部空间计算最近点，区分面、三条棱和三个顶点，按镜像缩放调整绕序与邻接。球心在球体局部坐标中的位置恒为零，结果隐含该位置。距离字段保留球心到三角形的未扣半径距离，未接触时为浮点最大值。

CUDA 先按碰撞对排序再二分查找。Vulkan 按碰撞对建哈希表，每个候选分配一个 16 字节的临时槽，使用 32 位原子交换串接冲突项，没有固定链长上限。后处理读取生成阶段的不可变查找键。一个棱接触即使被相邻面剔除，仍可在同一轮抑制共享顶点的接触。保留原始索引、延后处理的特征位和处理后的索引，便于独立核对每个阶段。

对照端运行固定版本的 [sphereTrimeshNarrowphase](source/gpunarrowphase/src/CUDA/convexMesh.cu)、[sortTriangleIndices 与 convexTrimeshPostProcess](source/gpunarrowphase/src/CUDA/convexMeshPostProcess.cu)。在 RTX 3070 Laptop 上，1,065 个球体查询产生 13,813 个候选，9,836 个初步接触中 8,803 个需要邻接检查，检查后保留 7,554 个。逐候选的接触判定、索引、查找键、特征位和处理结果全部匹配，法线分量最大绝对误差为 0，距离最大绝对误差为 5.96×10⁻⁸。覆盖球心在面上、恰好达到膨胀半径、两侧相邻浮点数、无效半径、缺失间接缓冲用途、零容量、容量少一及重试。

[球体接触片归并](source/vulkan/SphereMerge.slang) 使用每个查询一个工作组，复用查找表空间，稳定压紧仍有接触的三角形。按最小距离选择接触片的法线，沿用上游对同深度候选的选择规则和法线夹角阈值。按 [convexTrimeshCorrelate](source/gpunarrowphase/src/CUDA/convexMeshCorrelate.cu) 保留至多四个接触片，每片至多六点。球体局部的所有 A 点都重合，因此 [接触归约](source/gpucommon/src/CUDA/contactReduction.cuh) 的四个初始点只有一个非空簇。超过六点时按带偏置的距离选择簇内一点和两个补充点，继续接收后续候选。此简化只适用于球体。

增加 129 层平行三角形，层间距为 2⁻²⁰，低于默认聚类偏置 10⁻⁵。分别选取 6、7、31、32、33、64、65、129 层，验证归约阈值、跨批补位和有序回写。整个球体批次输出 1,142 个接触片、1,218 个接触点，其中 10 对有四个接触片。计数、点顺序、面索引均与 CUDA 匹配，局部位置、法线、距离和缓存相对变换的最大绝对误差为 1.19×10⁻⁷。只有计数范围内的接触点有效。缓存清空时，相对位置使用浮点最大值。重新搜索没有接触时，保留原来的相对变换。

[跨帧刷新](source/vulkan/SphereRefresh.slang) 复用上一次成功输出中的设备缓冲区。调用方用 `MeshStream::history()` 取出只读区间，每个查询的 `cacheSlot` 为上一帧槽号加一。新建、回收或几何及缩放变化后必须置零。缓冲区不允许与本次写入别名。错误位 8 表示缓存归属、布局或数值校验失败，越界槽号属于查询错误位 1。失败不会更新历史或写入新输出。每帧只需交换输入和输出设备缓冲区，无需读回或重新上传接触片。

与 [CUDA 的失效及刷新逻辑](source/gpunarrowphase/src/CUDA/manifold.cuh) 一致，任意轴的相对位移超过半径的 2% 或相对四元数有符号点积小于 0.9998 时重建。对剩余接触使用前一帧的深度进行投影，任一点偏差超过半径的 5% 也会整对重建。命中时跳过 BV32 搜索与逐三角形计算，归并阶段更新深度但保留重建时的变换。

原始 CUDA 缓存和 Vulkan 缓存各自在 GPU 上连续传递九帧。Vulkan 每帧重排查询次序。共 9,585 次决策，4,197 次复用和 5,388 次重建逐项匹配，缓存数值最大绝对误差为 1.79×10⁻⁷。覆盖平移和旋转阈值及相邻浮点数、四元数变号、投影失效、移除重建、只用缓存且候选容量为零的批次、错误槽位和每帧容量少一的重试。

### 网格接触输出

[球体网格接触输出](source/vulkan/SphereFinish.slang) 使用与其他刚体窄相共享的[材质合并函数](source/vulkan/Material.slangh)。提供 `MeshStream::materials` 后，先校验材质索引、系数、合并模式与输入次序标记，错误位 16 会阻止整批写出。每个查询的 `SphereReport` 预留四个 `PxContactPatch`、二十四个 `PxContact` 及力和面索引区域。力在求解前清零，有效面索引紧接按公开点数分配的力数组。只有对应 `SphereManifold` 计数以内的字段有效。当前状态字、触碰变化和接触片数变化随管理器历史迁移。新建或重置时使用 `initialState`。

参考端运行 [convexTrimeshFinishContacts](source/gpunarrowphase/src/CUDA/convexMeshOutput.cu)。交换输入次序时，接触片法线取反，球面点仍由未翻转法线求得，材质索引保持球体在前、网格在后。基线帧及九个历史帧共 10,918 个接触片、11,653 个接触点。用 SDK 的 `PxContactStreamIterator` 读取 Vulkan 输出，对照 CUDA 的点顺序、世界坐标、分离距离、法线、摩擦、恢复系数、阻尼、材质标志、面索引及状态变化。覆盖五种材质的 25 种有序组合。连续十帧的浮点最大绝对误差为 4.77×10⁻⁷。

另在独立 PowerShell 进程移除 CUDA 环境变量及工具链路径，确认无法解析 `nvcc`，以 `-VulkanOnly -TgsReference` 复用现有 Vulkan 构建目录并重放保存的对照数据。四个 PhysX 动态库和两个测试程序的 `dumpbin /dependents` 结果均未列出 CUDA、PhysXGpu 或 NVRTC。此项验证使用安装了 NVIDIA 驱动与 CUDA 工具包的 RTX 3070 Laptop 机器，仍需在未安装 CUDA 的其他厂商设备上从空目录构建和运行。

固定版本 CUDA 内核按形状材质合并，另行写出烹制面编号。逐面材质解析、跨管理器的报告压紧，以及二次遍历、哈希冲突和大接触片归并的性能验证仍待完成。

### 平均接触点与 SDK 计数

`PxSceneFlag::eENABLE_AVERAGE_POINT` 沿用场景创建标志。固定版本的 CUDA 实现对不同碰撞类型有三种行为。

- [凸体输出](source/gpunarrowphase/src/CUDA/cudaGJKEPA.cu) 对胶囊与方盒，以及球、胶囊、方盒、凸网格分别与凸网格的配对使用 `finishContactsKernel`。[Slang 实现](source/vulkan/PrimitiveNphase.slang) 在距离筛选后至少有两个点时，按 CUDA 四线程组的运算次序对原始前 N 个位置及分离距离归约，先输出平均点，再写有效点。求解和回调均看到新增首点，PCM 仅缓存原始点，最多四个。
- 其余已接入的基础形状、双方盒、平面与凸体沿用各自的专用内核，不额外插点。
- 三角网格和高度场的[输出内核](source/gpunarrowphase/src/CUDA/convexMeshOutput.cu) 每片额外预留一项。[求解器](source/gpusolver/src/CUDA/constraintBlockPrePrep.cu) 和 `PxContactPair::extractContacts` 仍按接触片内的有效点数遍历。设有效点数为 N、片数为 P，公开 `contactCount` 为 N+P，实际提取和求解 N 点。Vulkan 保留此计数差异，最多预留 28 项，填充点和冲量清零，未用面编号为 `PX_MAX_U32`。历史缓冲区按报告步长校验剩余空间。普通布局和扩展布局均测试截短缓冲区、报告边界、原始点、SDK 迭代和面编号。

**参考端限制。** 本机给单个胶囊与方盒启用平均点的 CUDA 公开场景测试停滞，已终止探针。`finishContactsKernel` 的条件分支中使用整束掩码的异或交换。为保证整束参与，[参考驱动](tests/vulkan/PrimitiveReference.cuh) 将每对复制八份，核对副本点和状态，按原有顺序取每组的第一份。未改动上游内核。Vulkan 仍运行原有的混合输入和非整批尾部。五组共 16,308 次启用平均点的配对检查，输出 28,920 点，比关闭时多 6,202 点，最大绝对差 `1.23865902e-7`。四组公开场景各用八个相互隔离的环境验证首点、求解、冲量与休眠。两个胶囊组各输出 576 点，方盒与凸网格组、双凸网格组各输出 960 点。另在 Vulkan 单独运行四组单对场景，每组 160 帧。两个胶囊组各输出 72 点，另两组各输出 120 点，均有 48 个摩擦锚点并正常休眠。

**面编号差异。** 网格 CUDA 输出只有线程 0 使用增加后的计数计算面编号偏移，其他线程可能覆盖已写面编号或留下空位。本机在两面及四面接触回调中复现。Vulkan 所有线程按同一公开计数写入面编号，保留正确面序。[轨迹比较](tests/vulkan/CompareTraces.py) 在墙角、四面和高度场多点样本上用未开启平均点的 CUDA 运行核对这一列，仍以开启平均点的 CUDA 运行逐项核对事件、点数、冲量与轨迹。高度场两种模式共 3,998 点和 2,078 片，最大绝对差 `9.24e-7`。

## 球体与高度场

[高度场数据访问](source/vulkan/HeightField.slangh) 使用 SDK 的 `eS16_TM` 格式，每个样本占 4 字节，保留有符号高度、两组材质编号和划分对角线的标记。[候选筛选](source/vulkan/MeshMidphase.slang) 将世界包围盒变换到高度场局部空间，加上两形状的接触距离后再除以各轴缩放。设备直接遍历覆盖的单元，按四角高度范围和每个三角形的孔洞标记筛选，以行、列和半单元顺序压紧输出。面编号使用样本的行跨度，保留每行末尾两个空号。共用原有扫描、容量重试和间接调度。

[球体接触](source/vulkan/SphereMesh.slang) 在设备上恢复顶点和邻接。边接触还要比较相邻面的法线和对顶点，遇到边界不读取不存在的邻居。[延迟接触过滤](source/vulkan/MeshPost.slang) 对顶点仅查找至多四个相邻单元。与三角网格不同，高度场只查询已生成面接触的三角形。当前与上游 GPU 代码一样使用形状级材质合并，孔洞和面编号按三角形处理。每个高度场的样本数上限受两位查询标志和设备单缓冲区大小限制，超界会显式失败。尚需评估单个大物体覆盖大量单元时的调度耗时和内存预算。

更新地形沿用 `PxHeightField::modifySamples` 和每个引用形状的 `PxShape::setGeometry`。[驻留表](source/vulkan/SceneMeshes.h) 检查时间戳，使旧接触失效。即使同一步增删了几何对象，也只从主机上传新增几何和已修改高度场的样本。SDK 时间戳没有提供修改区域，当前仍需复制整张已变高度场的样本。

[CUDA 参考驱动](tests/vulkan/MeshReference.cuh) 链接固定版本的 `convexHFMidphase.cu.obj`、`convexHeightfield.cu.obj` 及网格后处理、归并和报告内核。输入为 73 行、65 列高度场，含 1,065 次内部查询、8 次边界查询和 128 次额外倾斜姿态查询。1,201 次查询中 178 次为空，45,686 个有序候选的面编号、材质、源索引、形状及管理器编号一致。12,981 个接触中 11,777 个延迟判定，含 3,349 个边接触，过滤后保留 10,191 个。原始法线最大绝对差为 0，深度为 `5.96e-8`。归并后得到 3,064 个接触片和 4,269 个点，633 个管理器有四片，缓存和报告最大绝对差为 `9.54e-7`。另验证计数后按需重试、容量少一项、样本块截断、非法缩放、重复执行、共享引用计数、修改后只上传已变高度场的样本及重排释放。边界查询检查网格覆盖范围和严格距离条件，尚需补充外缘实际受力和长时滚动测试。

[公开场景回归](tests/vulkan/HeightFieldRegression.h) 在旋转后的非等距网格上连续六帧跟踪 143 个球、13 个胶囊、7 个方盒和 6 个五棱柱，覆盖负高度、两种对角线、孔洞、平面和起伏地形。1,014 条刚体状态、1,999 个接触点和 1,039 个接触片对照通过。事件和有序面编号一致，位置、速度、法线、分离距离及各点冲量分量最大绝对差为 `9.24e-7`。此前一处冲量差为 `4.35e-6`，按 SDK 四元数乘法的标量顺序计算相对旋转后，通过原有 `2e-6` 门限。另有两张列宽不同的高度场与一张 BV32 网格混合运行十帧，保持球和地形位姿不变，修改高度、划分和孔洞，核对 30 条事件及几何记录。采样编辑组尚未覆盖胶囊、方盒和一般凸体。

## 胶囊与三角网格、高度场

[场景调度](source/vulkan/SceneDynamics.cpp) 按胶囊轴和半高计算世界包围盒，沿用球体的候选遍历、材质、求解、冲量写回和回调路径。在仅含球和胶囊的混合批次中，[设备流](source/vulkan/MeshMidphase.h) 为每个候选保留两个独立的局部点和分离距离，每个管理器另有 24 个局部锚点。纯球体批次保留紧凑布局。缓存记录半高和原始布局，避免扩容或更换形状后读取无效位置。

[接触生成](source/vulkan/CapsuleTriangle.slangh) 计算线段到三角形的最近点，在面内投影端点，再检查三条边。[归并](source/vulkan/SphereMerge.slang) 按候选顺序压紧零到两个点，以工作组共享内存完成投影、聚类和归约，不依赖设备子组宽度。重心坐标必须分别舍入后求和，才能在容差边缘保留相同的点序。网格胶囊采用固定版 CUDA 实际输出的 GPU 三角形编号，和球体路径的面重映射有区别。高度场沿用固定版本在局部中心上加减世界空间轴偏移的行为，旋转地形使用独立对照。边界标志从 SDK 的高度场对象取得，仍需专门验证关闭边界边的场景。

[逐项对照](tests/vulkan/MeshRegression.h) 包括胶囊局部锚点、分离距离、法线、面索引、点序、接触片、材质、状态变化和 SDK 数据流。无接触点的候选仍比较索引、搜索键和筛选结果。CUDA 仅在同一 warp 有接触点时才会写出这类空候选的延迟特征标记，因此该字段只在候选有接触点时比较。

| 胶囊配对 | 查询 | 候选三角形 | 原始点 | 筛选后 | 接触片 | 归并后点数 | 缓存与报告最大绝对差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BV32 网格 | 1,065 | 8,934 | 12,471 | 5,882 | 1,837 | 4,598 | 2.39×10⁻⁷ |
| 高度场 | 1,201 | 72,282 | 8,774 | 8,774 | 2,648 | 6,207 | 4.77×10⁻⁷ |

其中 129 层平行三角形向同一接触片输入 258 个点，检查多次压紧和工作组内分批归约的结果。以上结果来自本机 RTX 3070 Laptop。仍需在其他厂商设备上核对浮点运算和接触边界。

## 方盒、凸网格与三角网格、高度场

[场景后端](source/vulkan/SceneDynamics.cpp) 用 SDK 的世界包围盒构造候选查询。方盒复用[固定拓扑](source/vulkan/BoxTopology.slangh)，烘制凸网格与基础形状窄相共用[凸包记录格式](source/vulkan/ConvexHull.h)。打包前检查面顶点范围、最小支撑点、边端点和邻接面。208 字节的查询携带缩放、缩放旋转及凸包记录偏移加一，零表示球或胶囊，最大无符号值表示方盒。持久接触边距使用缩放后的内部半尺寸最小分量的四分之一，受容差长度的 5% 限制。平移失效和投影断开阈值分别为边距的 20% 和 80%。

[凸体接触生成](source/vulkan/PolyMesh.slang) 在候选写出后间接调度，每个三角形用一个 32 线程工作组，在凸体局部空间做分离轴测试、选面、投影和裁剪。组内共享数据和显式同步不要求硬件子组宽度为 32。按上游 `NUM_TMP_CONTACTS_PER_PAIR` 暂存 32 个点，超过五点时去重和归约。非均匀缩放下按逆转置变换面法线，单独控制乘加次序。延迟特征用原始首点判别，后续复用邻接筛选。包含凸体的批次按每候选五点分配，纯胶囊与球的混合批次仍为两点。[归并](source/vulkan/SphereMerge.slang) 按候选的有效点数计算包含当前项的前缀和，按点序查找所属三角形并成批归约，每对保留至多四个接触片，每片至多六点。

[参考驱动](tests/vulkan/MeshReference.cuh) 使用固定提交的凸包布局代码，并执行原版 CUDA 的网格和高度场窄相、筛选、归并和报告内核。凸体样本使用偏心的 17 棱柱，含 34 个顶点、非均匀缩放和旋转缩放轴。下表是本机 RTX 3070 Laptop 上的一次完整查询结果，重复提交不重复计数。

| 几何配对 | 查询 | 候选三角形 | 原始点 | 筛选后 | 接触片 | 归并后点数 | 缓存与报告最大绝对差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 方盒与 BV32 网格 | 1,065 | 4,605 | 12,607 | 11,557 | 1,677 | 6,852 | 0 |
| 方盒与高度场 | 1,201 | 34,748 | 71,838 | 53,562 | 4,026 | 19,573 | 0 |
| 凸网格与 BV32 网格 | 1,065 | 4,323 | 13,054 | 11,960 | 1,659 | 7,435 | 0 |
| 凸网格与高度场 | 1,201 | 32,478 | 78,369 | 62,874 | 4,002 | 20,196 | 0 |

四组的原始局部点、法线、深度和有序索引均与 CUDA 相符。另检查无效缩放、零旋转四元数、越界凸包、截短记录、缺少锚点区和容量不足，拒绝时不得改写候选或报告。仍需覆盖更多最大规格凸包、不同硬件的浮点边界、布局切换和几何替换的连续历史。

## 窄相变化和接触报告

[ContactChanges](source/vulkan/ContactChanges.slang) 每组 128 线程，对触碰变化、接触片变化、有接触的管理器数和点数做四路分层前缀和，逐层回写偏移。先输出触碰变化，再输出接触片变化，两段内各自保持分组内原顺序。无需跨工作组自旋或等主机取回长度。缓冲区布局见 [ContactChangeData.h](source/vulkan/ContactChangeData.h)，按 `ContactChanges::bytes` 预留最坏情况和扫描空间。有接触的管理器仍需经过响应过滤、岛和分区处理才能进入求解器。

[ContactEvents](source/vulkan/ContactEvents.cpp) 在提交完成后接收实际变化段和本次提交固定的管理器表。先检查所有分组，再按 `getIndex()` 写入触碰位图并输出接触片变化。SDK 报告可选，当前仅适用于未经修改的基本形状接触。GPU 生成 `PxContactPatch`、`PxContact` 和每个管理器的反向索引。TGS 按此索引直接写回冲量。主机绑定指针前检查容量、状态和索引一致性，调用方须保持映射和存储有效直至消费者结束。

CUDA 对照通过上游 `cudaGJKEPA.cu.obj` 的两阶段变化收集内核产生。测试覆盖 127、128、129 和 16,384、16,385 的扫描边界，171,084 项变化逐字节匹配，SDK 迭代器读取 107,202 个接触点。使用真实 `PxsContactManager`、稀疏索引和禁用响应的对象验证触碰位图，测试维护的响应边集合在加入方盒、平面、胶囊、凸网格和平均点样本后共增加 54,043 次、移除 31,888 次。另验证 6 组错误批次、报告末项损坏以及冲量容量少一项。移动平台和胶囊场景验证 SDK 报告冲量。以上为模块联测，公开场景测试另列。

## 管理器删除、刷新和复用

[PrimitiveManagers](source/vulkan/PrimitiveManagers.cpp) 使用 SDK 的 `mNpIndex`、分组号和新建标记，管理一个基本形状分组内的非拥有指针。首次注册前将 `mNpIndex` 置为无效值。已驻留表按上游 `removeLostPairsInternal` 的顺序用尾部幸存项填补空槽。待添加表删除时用尾项替换，刷新时将原状态来源带到新位置。调用方在 `prepare` 到完成之间冻结对象和分区边，按 `slots()` 顺序提交形状对并附上补齐至 16 字节的 `PrimitiveRemap` 表。已存在的接触存储扩容时须在设备上保留旧槽。没有换位或新增时可直接走原来的常驻槽路径。

[窄相着色器](source/vulkan/PrimitiveNphase.slang) 在校验阶段从旧槽收集状态字，使用位图检测重复来源。新对象使用独立初始状态，所有组校验通过才覆盖原接触。状态区大小由 `PrimitiveStream::statusBytes()` 给出，映射错误置位 16。提交完成后以窄相状态调用 `finish`。成功才发布新编号，并通过 SDK 的 `processPartitionEdges` 更新关联的每个接触片引用。管理器更新完成后，才可按下文的岛图流程更新当前分区。

[管理器回归](tests/vulkan/PrimitiveManagerRegression.h) 用独立按对象身份维护的 CUDA 窄相状态验证 518 次检测，包含跨工作组移位、刷新、同槽复用、清空和重建。三组非法映射保持整块接触存储及分区索引不变，随后使用原设备数据重试。另以 `IG::GPUExternalData` 检查链上多个分区引用、禁用响应、索引区不足和环形错误链。分区引用测试使用构造的边，尚未从完整场景产生。

## 刚体岛和接触分区

[RigidPartition](source/vulkan/RigidPartition.cpp) 使用 SDK 的 `IG::SimpleIslandManager`。主机侧接触分区沿用 [PxgIncrementalPartition](source/gpusolver/src/PxgConstraintPartition.cpp) 的分工，GPU 保留窄相、速度引用生成、接触准备、求解、积分和回写。每个准确岛图只能有一个分区链表的所有者，岛管理器生命周期必须覆盖该所有者。当前在第二遍岛生成结束后串行更新，尚未复现 CUDA 的任务重叠。

1. `ContactEvents::publish` 可选地更新分组内的接触片数量缓存。注册、刷新及换位时，调用方须同步维护该缓存。休眠接触再次激活时可能没有任何窄相变化。启用响应后是否进入求解取决于准确岛图的连接和活动状态。
2. `update` 合并接触片变化、岛激活、停用、销毁和显式刷新。先释放不再使用的分区，再按每 32 个分区的一组位掩码找两个端点都空闲的最低位。保留未变化的分区，移除时用尾项补位。静态和运动学 B 的接触按动态 A 独立编号。每对刚体只计一次交互。更新期间暂存候选表，校验完成后才发布分区边和编号表。无变化时直接返回，有变化时仍有整表复制和重建链表的开销。
3. `gather` 按 SDK 顺序生成静态哨兵、活动运动学和活动刚体的双向索引，并收集交互数和所属岛的静态接触数。启用 `FrameStream::islandCounts` 时，[帧后内核](source/vulkan/TgsPost.slang) 在求解成功后按节点写入计数，供稳定化和睡眠判定使用。`route` 读取工作单元和可选的最终 SDK 接触片。目标速度依据实际修改标记，支配关系作用于接触片的线性和角质量缩放。

[岛图回归](tests/vulkan/IslandRegression.h) 用真实 SDK 岛管理器消费上述 138,788 次基本形状检测的结果，验证活动边、交互计数和同一分区内的刚体互斥。另用 SDK 第三遍任务验证休眠、唤醒、分离、编号复用、三片缩减到一片、禁用响应和无效表。64 组动态接触图使用岛图重新生成求解路由，2,227,654 个浮点量中有 158,735 个差值非零，最大绝对误差 `4.76837158e-7`。其余六组特设稀疏分区仍走原始两种输入测试。

[连续帧联测](tests/vulkan/TgsFrameRegression.h) 额外重放 241 帧，覆盖移动平台、固定地面和胶囊接触。测试在窄相之后等待一次提交，只传回可容纳变化段的前缀，依据触碰事件驱动岛图，再把图生成的接触路由送入 Vulkan TGS。求解后为测试读回结果。固定地面组还覆写初始节点计数以验证活动槽散写。此组联测的 1,000,150 个浮点量与 CUDA 数值相等。CUDA 驱动使用官方内核和预设输入，没有直接执行 CUDA 工程的主机分区器。

关节和刚体接触共用动态分区位掩码。激活时先分配关节，再分配接触。世界 B 关节使用单独的静态序号表。世界 A 和运动学端点保留原始关节方向，固定端不占用动态分区位、不激活并行速度组、不写速度。测试覆盖同一对刚体上的关节和接触冲突、无效更新回滚、休眠、唤醒、静态移除后尾项补位和接触句柄复用为关节。公开场景复用相同的关节索引表，移除时同步修正尾项反向索引。含连杆端点的外部关节由扩展分区收集。

## 公开场景的 Vulkan 刚体动力学

PGS 已实测原有的 `physics.createScene(desc)` 和显式 Vulkan 上下文入口。两种方式均让双球落地并休眠。显式入口还覆盖环境 ID 打包和 `collide / fetchCollision / advance` 分步执行，每组 150 帧。

在 Vulkan 构建中，应用沿用原有的 CPU dispatcher、过滤器和场景创建调用。显式选择设备时使用 `PxCreateVulkanScene(physics, desc, *context)`。默认设备示例如下。

```cpp
desc.cudaContextManager = nullptr;
desc.broadPhaseType = PxBroadPhaseType::eGPU;
desc.solverType = PxSolverType::eTGS; // 也可选择 ePGS 或沿用默认值
desc.flags |= PxSceneFlag::eENABLE_PCM | PxSceneFlag::eENABLE_GPU_DYNAMICS;
PxScene* scene = physics.createScene(desc);
```

[场景后端](source/vulkan/SceneDynamics.cpp) 在原有的两个阶段收集接触管理器，合并后批量提交 GPU 窄相。登记表保留原始 SDK 索引和报告指针，跳过 CPU 碰撞任务及 CPU PCM 缓存分配。管理器输出原有的 8 字节填充保存上帧接触和摩擦缓存索引，随交换删除和刷新迁移。窄相输出驱动触碰事件、准确岛图和增量分区。场景使用所有活动刚体的位置与速度迭代次数各自的最大值，以及 SDK 的 GPU TGS 偏置规则。设备执行约束准备、求解、积分和睡眠检查，交还位姿、速度、睡眠状态、接触冲量和摩擦锚点。写回前保存上一帧位姿，避免岛休眠时恢复到初始位置。

球、胶囊、方盒或凸网格与三角网格配对使用 `PxCookingParams::buildGPUData=true` 烹制的 BV32 数据。[驻留表](source/vulkan/SceneMeshes.h) 对每个在用网格持有一个引用。[几何缓冲区](source/vulkan/SceneMeshes.cpp) 按原顺序保留仍在使用的几何，末尾追加新几何。单纯的管理器换序不触发几何上传。扩容或压缩时合并连续区间，在同一条遍历命令缓冲区内用 `vkCmdCopyBuffer` 迁移到独立分配，再用传输屏障隔开可能重叠的地形编辑。遍历成功且 fence 完成后才释放旧分配和移除对象的引用。重排时用网格对象身份查找上帧的几何偏移，再校验管理器、半径或凸体边距、胶囊半高、凸体身份、两侧缩放和缩放旋转。刷新后的缓存会写入当前几何偏移。几何、遍历工作区和双缓冲接触历史使用设备本地内存。每次候选遍历读回 32 字节状态，容量不足时按返回的需求扩容重试，不提交不完整历史。超过设备单缓冲区上限仍会失败，尚未分段调度。

[查询准备](source/vulkan/SceneMeshQueries.cpp) 按场景形状索引去重。每个形状的描述为 160 字节，缓冲区可复用时跳过未变描述，按 16 字节行裁去首尾未变部分，每个描述最多复制一段，中间可能包含未变行。每对另有 32 字节任务。[Slang 内核](source/vulkan/SceneMeshQueries.slang) 读取积分输出的世界姿态和包围盒，静态形状、外部修改等没有相符积分结果时读取 SDK 缓存值。设备计算凸体局部质心、边距和历史槽资格，组装原有的 208 字节查询。候选扩容重试复用已组装的查询，成功后才轮换查询历史。

[设备查询回归](tests/vulkan/SceneMeshQueryRegression.h) 对 9 批共 2,313 条查询逐字比较，覆盖交换顺序、姿态和包围盒修改、几何重排、历史引用越界后的恢复和空批次。第二批两个形状描述都没变，257 对的主机查询输入从 53,456 字节降到 8,224 字节。这只计查询输入，不能据此推断整帧传输量或耗时。[几何驻留回归](tests/vulkan/MeshRegression.h) 将 8 次设备快照与独立重打包结果逐字节比较，覆盖 BV32 迁移、同帧增删与高度场修改、引用释放。

场景将基础形状与网格的管理器分组，沿用 SDK 登记表中的原始槽。每个网格管理器可有四个接触片，每片最多六个点。设备分别扫描两组触碰和接触片变化，岛图为每个活动接触片分配边。[TGS 接触收集](source/vulkan/TgsPrimitive.slang) 从报告中读取接触片和点，按片起始位置分派冲量地址，并为摩擦相关性测试保留每个管理器的历史槽。[冲量回写](source/vulkan/MeshImpulses.slang) 一次调度处理整个网格组，仅写有效接触点的力，保留紧随其后的面索引。当前每个网格管理器仍预留四个求解槽和 832 字节 SDK 报告（开启平均点时为 928 字节），需要测量稀疏场景开销。

公开 PGS 和 TGS 场景共用[刚体状态存储](source/vulkan/SceneBodies.cpp)。稀疏节点上的 224 字节刚体状态与接触记录、摩擦历史均保存在设备本地。常规 API 仍在主机逐个打包活动动态刚体，与上帧结果按 16 字节逐行比较。每帧发送 32 字节的槽描述和变化行。[Slang 内核](source/vulkan/SceneBodies.slang)在求解前应用修改，求解后每个活动动态刚体传回 112 字节的速度、位姿和休眠等结果。读写复用同一传输缓冲区，沿用求解提交与 fence。上述字节数描述有效载荷，未测量总线流量和耗时。

移除刚体时，`ScBodySim` 在释放节点前撤销主机记录。下一次求解先在设备清除旧行，再为复用节点写入全部 14 行。扩容时 GPU 复制保留的刚体前缀，旧分配保留至本次求解完成。主机和设备沿用上次求解的活动节点列表，只清除上次建立的反向映射。首次分配、节点容量变化或设备缓冲区重建时，设备完整初始化索引。求解时仍校验本帧每个槽的范围和唯一性。活动集缩小时，公开场景只计算刚停用节点的速度清零报告。SDK 发布任务仍遍历场景中的动态刚体。

[驻留回归](tests/vulkan/SceneBodiesRegression.h)用 257 个刚体运行 10 帧，交换活动顺序，将稀疏节点容量从 521 增至 2,053，另在同一设备分配内缩小再扩容。检查设备全量内容、求解前所有反向索引、内部 Direct 写入、重用相同数据的节点及停用报告，包括正零、负零输入。无编辑、单行编辑和被复用节点分别上传 0、1 和 14 行刚体数据。此项测试独立于下述物理轨迹比较。

### 动态刚体形状与下一帧碰撞

[场景形状](source/vulkan/SceneShapes.cpp) 按元素 ID 缓存局部变换和几何描述。创建或编辑时按上游做法计算一次局部包围盒。GPU 兼容凸包按网格对象共享顶点块，最后一个引用移除后回收。修改几何、修改局部位姿、注销或重新分配元素会使旧记录失效。设备扩容保留既有描述和顶点，旧分配保留至本次求解的 fence 完成。

[积分后的形状内核](source/vulkan/SceneShapes.slang) 从常驻刚体状态读取世界位姿和质心偏移，沿用内部 Direct GPU 的[变换和包围盒算法](source/vulkan/RigidBounds.slangh)。每个活动动态刚体上的模拟、触发或查询形状有一条紧凑的 64 字节结果，纯可视形状跳过。结果保存在设备上，另按活动列表读回 SDK 需要的副本，沿用求解提交和等待。设备校验失败时阻止发布。积分后的并行任务对非冻结刚体写入 SDK 变换和包围盒缓存，仅为粗筛内的形状设置变化位。

- [粗筛](source/vulkan/BroadPhase.cpp) 在同一次提交中混合主机修改和 GPU 结果。当前 SDK 包围盒与上次发布的值逐位一致时，上传含缓存下标、句柄、过滤组、接触距离和环境的 20 字节记录，其余沿用 40 字节记录。载入叶节点时复用树缓冲区的绑定，随后切回树描述符，仍只需四个存储缓冲区绑定。重设场景原点走原有全量重定位路径。
- [基础形状和凸包窄相](source/vulkan/ScenePoses.cpp) 每个元素只分配一个位姿槽。位置和旋转均匹配时，用 8 字节记录指定 GPU 结果下标和当前接触距离，[设备收集内核](source/vulkan/ScenePoses.slang) 写入求碰撞所需的位姿。外部编辑、静态和运动学输入使用 SDK 的 32 字节变换。单独比较旋转可识别包围盒未变的原地旋转。
- [设备数据来源测试](tests/vulkan/RigidShapeRegression.h) 使设备结果与主机快照刻意不同，检查两种来源混合时的增删对、环境隔离、接触距离与失效。另用 3,072 次引用检查三个独立位姿，核对设备结果、朝向修改及实际打包字节数。
- [公开查询回归](tests/vulkan/IntegratedShapeRegression.h) 每种求解器连续 20 帧查询六个形状。期间修改质心和局部位姿、替换缩放凸包、插入再释放 131 个共享形状的刚体、拆卸重挂、切换查询标志、休眠唤醒和平移场景原点。用独立几何射线和上游 CUDA 两次核验。240 次查询中 236 次命中，4 次按标志不可见，命中距离与 CUDA 最大绝对差约 `9.5e-7`。

主机仍负责登记形状、构建活动列表、处理外部编辑、更新运动学形状、过滤、岛管理和通知。网格和高度场窄相仍在主机按形状比较几何描述、准备材质并按对填写任务。常规场景的 SDK 查询、报告与路由仍使用主机缓存。窄相和求解分别等待 fence。上述字节数为打包数据量，跨队列依赖、大型场景内存预算、实际总线流量和跨厂商性能仍需验证。

[公开 API 回归](tests/vulkan/BroadPhaseRegression.cpp) 通过两个独立进程运行官方 CUDA 和 Vulkan 构建。普通环境 ID 用 `simulate/fetchResults`，打包 ID 的 GPU 动力学组用 `collide/fetchCollision/advance/fetchResults`，两组均运行 150 帧，两个球最终均在 0.5 米处休眠。另有 137 个球的创建、扩容、交换删除、复用、清空和重建。期间增删一个与旋转支座形成六点接触的方盒，另用无限平面支撑球与方盒重复这一测试，在持久接触有效期间扩容并迁移历史。另有方盒支撑胶囊的扩容与复用测试。网格混合组在支撑三角形外增加 12 个包围盒重叠的远处三角形，超过初始每对 8 个候选的预留。两张网格和六点方盒配对同时存在，移除第一批球后检查另一张网格上的球仍然静止，核对面索引归属和支撑冲量。该扩容组方盒位于网格包围盒外，方盒与网格直接接触由轨迹组验证。逐帧检查两点、四点或六点报告、存续球的高度、速度、接触开始和持续事件。

[轨迹比较](tests/vulkan/CompareTraces.py) 对 `out/{cuda,vk}/scene.trace` 中 4,960 帧逐帧核对。落地、休眠、重新发射和再次落地组有 2 次开始、39 次持续、1 次分离、41 个接触点和 42 个摩擦锚点。双球弹性碰撞组有 1 次开始、1 次持续、1 次分离。滑动转滚动组开启逐子步外力，前 8 帧持续施力，160 帧中有 160 个接触点和 231 个摩擦锚点。方盒落地组有 116 个点和 58 个锚点，双方盒弹性碰撞组有 8 个点和 4 个锚点。平面支撑方盒和烘焙立方凸网格两组各有 96 个点和 48 个锚点。胶囊静置组有 48 个点和 48 个锚点，胶囊与动态方盒撞击组有 4 个点和 4 个锚点。凸网格支撑球和胶囊两组分别有 24 和 48 个点，摩擦锚点也分别为 24 和 48 个。凸网格支撑方盒和凸网格两组各有 96 个点和 48 个锚点。球体与三角网格的单面、墙角、唤醒再落地、四面接触分别有 24、48、41、96 个点，锚点数各与点数相同。胶囊与单面网格产生 48 个点、48 个锚点，分别检查同一面上两个点的冲量。方盒和烘制凸网格与单面网格接触时各产生 96 个点、48 个锚点。另开启平均点运行七组网格场景和四组凸体场景。三十一组的事件、休眠、点数和锚点数一致。网格组还逐帧对照各面的冲量、面编号顺序和所属形状。位置、速度、唤醒计时、旋转分量和回调冲量等采样列的最大绝对差为 `7.2e-7`，上限为 `2e-6`。数字仅代表当前设备和用例。

双锚点的摩擦冲量可相互抵消。滑动组同时检查切向冲量的有符号 X 分量之和与各锚点的冲量模长之和。修正前，后者最大绝对差达到 `1.1043e-3`，合冲量的检查未能单独发现。单轴旋转直接取角速度非零分量的绝对值，避免平方再开方的舍入，在刚体姿态合成和摩擦锚点旋转中显式指定融合乘加顺序后，滑动组两个冲量指标的最大绝对差降到 `3.576e-8` 以内。仍需更广泛测试多轴转动、非零 Z 方向摩擦和多接触片。

这次调整使独立刚体测试的四元数分量峰值误差由 `2.23517418e-7` 增加到 `3.57627869e-7`。动态接触求解测试的对应峰值由 `1.1920929e-7` 降到 `2.98023224e-8`。两项均保留原有的 8 个 FP32 epsilon 门限。通用平方根残差修正曾将这两项推高到 `5.36441803e-7` 和 `6.2584877e-7`，因此保留多轴旋转的原始开方路径。

方盒落地时，初次撞击后的下一帧出现了切线的末位差异，随后双锚点冲量模长之和的误差达到 `1.41e-3`。接触准备现显式分隔开方和取倒数，在两者之间以最小正规浮点数为下界，避免编译器折叠为逆平方根。该下界低于所有正 FP32 数的平方根。重新对照后，方盒落地的 160 帧轨迹采样与本机 CUDA 相同。其他 GPU 的算术实现和编译优化仍需验证。

场景目前接入二十二种形状组合。PGS 和 TGS 均可用于刚体动力学。场景级 CCD 和 CUDA 专用的 `eENABLE_DIRECT_GPU_API` 等不兼容配置在场景创建时拒绝。常规 Vulkan 动力学场景支持下述原生刚体读取。未实现的碰撞组合和不支持的活动约束会报错，不能继续使用失败的场景。回归验证未烘焙 GPU 数据的凸网格与方盒、未烘焙 GPU 数据的三角网格与球两种情况在窄相返回错误并传至 `fetchResults`。应用需检查创建结果、错误回调和 `fetchResults` 的错误码。该保护应随对应功能实现及对照验证一同更新。

## 接触力阈值与回调

通过原有的 `PxRigidDynamic::setContactReportThreshold` 和过滤器中的 `eNOTIFY_THRESHOLD_FORCE_FOUND / PERSISTS / LOST` 启用。5.9.1 的 `PxFiltering.h` 注释仅承诺 CPU PGS，但官方 GPU TGS 也实现了写回和阈值流。这里验证的是刚体离散 TGS 路径。

`ForceThreshold.slang` 在求解器写回后读取设备上的各接触点法向冲量，先合并同一形状对的接触片，再按有序岛节点对归组。静态环境使用统一哨兵。同一节点对按本帧任务编号顺序求和，避免浮点原子加法和相邻大前缀相减。每组 128 个线程在共享内存中排序，跨工作组以二分排名归并，无固定子组宽度要求。只有自身有正冲量、启用报告且组冲量严格超过较小阈值乘时间步的交互才算超限。GPU 按形状交互生成结果，宿主核对状态和索引后交由原有 `ScPipeline` 派发。设备不保留交互指针。未申请阈值报告时跳过该计算。

- 共享用例覆盖静态、动态、运动学、257 对批量、复合形状与双接触片网格。TGS 和 PGS 分别对照 2,630 条记录，冲量最大差均为 0。两端还验证入睡时单独结束阈值、唤醒、零阈值及连续 8 轮分离重接触。Vulkan 另跑不加辅助刚体的静态与运动学用例。每条 Vulkan 记录独立检查预设运动对应的冲量、接触点数、接触片数及事件位，包括恰好等于阈值和零冲量。
- 原版 CUDA 在只有动态对静态接触时出现过漏报，257 对的独立回归进程曾发生访问冲突。`PxgTGSCudaSolverCore.cpp` 的变更掩码按所有接触批次分配，初始化长度只计入动态批次和前帧记录。该差异与现象吻合，尚未单独证明崩溃根因。共享场景中双方都加入隔离的动态对接触，不申请其报告，不更改官方 SDK。
- 本机 TGS 和 PGS 各有 9 条重复键事件标志差异。CUDA 对复合形状或双片网格可能同时给出开始和结束（`0x148`），或开始和持续（`0xc8`）。Vulkan 对每个形状交互仅提交一次，相应为持续（`0x88`）或开始（`0x48`）。`CompareTraces.py` 保留原始结果并逐条打印，只识别指定场景、帧号与位模式的这两类差异。复合形状的重复标志可能落在任一形状上，同一帧出现第二次仍判失败。它们仍属于与该版本 CUDA 的可观察差异。
- 独立内核验证 1,027 个交错任务、17 组键和 33,762 个冲量，覆盖每对 128、255、256 和 896 片，拒绝超过 896 片的任务，检查跨工作组归并、前帧超限、禁用阈值、无效范围、非法节点、非有限冲量及错误恢复。当前每个节点对由一个线程按序归约，结果回读按任务上限预留空间。极端复合体的吞吐量、不同架构上的浮点边界、重过滤和大规模长时间稳定性仍待验证。

## 刚体线加速度和角加速度

在 Vulkan 刚体 TGS 和 PGS 场景上设置 `PxSceneFlag::eENABLE_BODY_ACCELERATIONS` 后，仍通过 `PxRigidDynamic::getLinearAcceleration()` 和 `getAngularAcceleration()` 读取。未启用时返回零。常规场景还可通过下述 Vulkan 缓冲区读取两种加速度。

- 跟随原版 `ScBodySim` 的 GPU 施力路径，将外力送给求解器。帧后 Slang 内核对世界空间最终速度和本步施力前的速度做差，乘以时间步倒数。启用报告时使用原有稀疏节点的两个向量写入结果。未启用时这两处仍保存速度快照。报告开启时，传输缓冲区按每个活动和本帧刚停用的动态刚体各 32 字节收集结果。报告索引只更新相关节点，不增加设备提交或等待。
- 复用原有的 `NpScene` 加速度任务，在求解完成后将动态刚体的设备结果映射到 SDK 数组。运动学刚体沿用 SDK 原有计算。上游 CUDA 在首次查询时延迟复制，当前 Vulkan 在本步完成前填好数组。该调度差异的成本仍需测量。
- 岛休眠发生在积分后。入睡当帧可以同时观察到非零加速度和已清零的公开速度。若下一帧还有活动刚体，公开场景在收集报告时按新时间步计算速度清零带来的变化。独立帧在帧前计算。两者均使用[同一函数](source/vulkan/RigidMath.slangh)，对两种符号的零输入保留 FP32 减法的正零结果。若全场没有动态刚体求解，保留上次报告。SDK 内部给每个启用报告的刚体记录上次求解节点，避免稀疏索引或数组槽位复用串入旧结果。场景缓冲区扩容时保留速度数据。
- [公开接口回归](tests/vulkan/AccelerationRegression.h) 覆盖关闭报告、整帧与子步施力、四种力模式、保留及清除外力、接触冲量、阻尼、速度上限、轴锁、运动学目标、休眠唤醒、不同时间步、删除重建和重复查询。使用 PhysXExtensions 的三线程调度器在刚体入睡后由 8 个刚体扩至 513 个，验证扩容、稀疏映射和多轴转动。模式 5 在同一节点反复切换动力学和运动学，12 帧内切入三次并切回三次。运动学首帧使用 SDK 在创建和显式设置速度时保存的历史值。两端在二进制可精确表示的时间步下逐条核验速度变化及休眠转换。
- 本机 TGS 共比较 17,157 条记录。线速度、线加速度、角速度和角加速度最大绝对差均为 0。惯量开方与倒数分开舍入，四元数生成旋转矩阵时显式指定乘加顺序。多轴用例按速度误差与速度变化误差各一个 FP32 epsilon 检查，角加速度门限乘以时间步倒数，其余分量要求一致。PGS 对照 11,001 条记录，报告和速度差值均为 0。`eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS` 仅在 TGS 测试启用。跨设备、长时轨迹、大批量同时切换运动学状态和非二进制时间步仍待扩展。

## 公开场景的 Vulkan 刚体读取

[原生接口](include/PxVulkanDirectGPUAPI.h) 适用于 `PxPhysics::createScene` 或 `PxCreateVulkanScene` 创建的 Vulkan 动力学场景。继续使用 `PxRigidDynamic::getGPUIndex()` 和 `PxRigidDynamicGPUAPIReadType`。常规场景可以直接读，不设置 CUDA 的 `eENABLE_DIRECT_GPU_API`。如需与 CUDA Direct 场景保持相同的禁用睡眠设置，显式设置 `eDISABLE_SLEEPING`。加速度仍需 `eENABLE_BODY_ACCELERATIONS`。

```cpp
#include "PxVulkanDirectGPUAPI.h"

// scene 在两次模拟之间，调用者持有场景独占访问权。
// indexBuffer 和 poseBuffer 是在 PxGetVulkanDevice(*ctx).device 上创建的独立存储缓冲区。
bool readPoses(physx::PxScene& scene, VkBuffer indexBuffer, VkBuffer poseBuffer, physx::PxU32 count)
{
    using namespace physx;
    PxVulkanContext* ctx = PxGetVulkanSceneContext(scene);
    if (!ctx) return false;
    PxVulkanRigidRead r;
    r.indices = indexBuffer;
    r.indexBytes = VkDeviceSize(count) * sizeof(PxRigidDynamicGPUIndex);
    r.data = poseBuffer;
    r.dataBytes = VkDeviceSize(count) * sizeof(PxTransform);
    r.count = count;
    r.offsets[PxRigidDynamicGPUAPIReadType::eGLOBAL_POSE] = 0;
    return PxGetVulkanRigidDynamicData(scene, *ctx, r);
}
```

- 上下文和设备句柄为借用。跨场景生命周期持有资源时，先 `acquireReference()`，完成提交并销毁资源后再 `release()`。用 `PxSubmitVulkan` 向 SDK 的计算队列提交应用命令，共用提交锁。缓冲区由调用方创建和管理，句柄所属设备、用途、实际容量、内存不重叠及存活期由调用方保证。
- 数组按索引顺序紧密排列，允许重复索引。姿态为 28 字节 `PxTransform`，其他字段各为 12 字节 `PxVec3`。各偏移按字节指定并对齐到 4，设为 `VK_WHOLE_SIZE` 的字段跳过。对象移除后必须重新取得索引，不能靠已回收的数值区分新旧对象。
- 可在一次调用中读取全部五个数组。无 `signal` 时调用等待设备完成。异步调用使用二进制信号量，`wait` 对应的生产者必须已提交，`signal` 有效时必须提供单独的 `statusOffset`。返回真只保证提交成功，消费方等待 `signal` 后再检查状态。主机拒绝参数时不消耗信号量。设备在独立调度中校验整批，任一无效索引或非有限结果阻止写入全部选定数组，状态字的第 24 或 26 位报告错误。
- [场景读取](source/vulkan/SceneRead.cpp) 每次扫描场景的动态演员，按岛节点建立有效表。求解器数据仍有效时，[Slang 内核](source/vulkan/SceneRead.slang) 直接读取驻留状态。新增、运动学、休眠、外部编辑等情况只为需要的差异字段提供 SDK 原始值。姿态转换和按应用索引收集均在 GPU 上完成，主机不读取应用索引或结果数组。每个场景目前允许一批读取在途，复用描述符、重分配求解缓冲区和销毁资源前等待其 fence。仍需优化稀疏读取时遍历全部演员的代价，验证跨队列和外部设备互操作。
- [公开回归](tests/vulkan/SceneReadRegression.h) 在原版 CUDA 中调用 `PxDirectGPUAPI::getRigidDynamicData`，先用锁页内存上传索引并完成生产流。Vulkan 使用应用创建的设备本地缓冲区，交替测试阻塞调用和信号量链。TGS、PGS 分别在 257 个刚体中每帧重排读取 513 个索引，共 4,104 条，五类结果分别对照。另对常规 SDK 读取检查 11 批，覆盖首次求解前、休眠、运动学、外部修改、按字段选择、移除与恢复。无效批次检查保护区及全部输出数组。 本机与 CUDA 的位置及旋转分量最大绝对差约 `6e-8`，线速度、角速度和两类加速度差值均为零。

## 公开场景的 Vulkan 刚体写入

[写入入口](include/PxVulkanDirectGPUAPI.h) 为 `PxSetVulkanRigidDynamicData`。使用上节相同的场景、设备和索引，在模拟步之间取得场景独占访问权。按 `PxRigidDynamicGPUAPIWriteType` 选择一个或多个输入数组，姿态为演员坐标系下的世界位姿。力和力矩使用世界坐标，各自覆盖对应的外部加速度分量。组合写入先更新位姿，再按新位姿换算力矩。

```cpp
bool writeVelocities(physx::PxScene& scene, VkBuffer indices, VkBuffer velocities, physx::PxU32 count)
{
    using namespace physx;
    PxVulkanContext* ctx = PxGetVulkanSceneContext(scene);
    if (!ctx) return false;
    PxVulkanRigidWrite w;
    w.indices = indices;
    w.indexBytes = VkDeviceSize(count) * sizeof(PxRigidDynamicGPUIndex);
    w.data = velocities;
    w.dataBytes = VkDeviceSize(count) * sizeof(PxVec3);
    w.count = count;
    w.offsets[PxRigidDynamicGPUAPIWriteType::eLINEAR_VELOCITY] = 0;
    return PxSetVulkanRigidDynamicData(scene, *ctx, w);
}
```

- 原生写入支持等待和发出二进制信号量。发出信号量时须指定不与输入重叠的 `statusOffset`。调用会等待 fence 后再发布 SDK 状态。可指定主机 `completionStatus`，值为 `PX_MAX_U32` 表示未确认设备完成，不能直接等待消费信号量。其他值表示设备完成，即使批次被设备拒绝也要消费信号量。成功状态为零。位 24 到 28 分别对应无效节点、重复节点、数值无效、形状计算失败、演员类型不兼容。
- [写入内核](source/vulkan/SceneWrite.slang) 在稀疏节点表中原子登记目标，检查所有输入、质心变换及力和力矩换算结果。[形状更新](source/vulkan/SceneShapes.slang) 读取暂存位姿，用与积分相同的算法得到子形状世界变换和包围盒。保留未修改的已驻留结果，失败批次恢复上一次发布的形状表。整批通过后在同一次提交内修改已有刚体的设备状态。
- [场景发布](source/vulkan/SceneWrite.cpp) 同步主机镜像、速度历史、脏位、场景查询和粗筛变化位，并唤醒动态刚体。尚未进入求解器的刚体沿用场景原有的首次上传路径。单独写入的力和力矩以加速度单位传给 GPU 积分，保留 `eRETAIN_ACCELERATIONS` 行为。运动学刚体允许写当前位姿，已有运动学目标继续在后续模拟生效。运动学的速度和外力写入显式拒绝。
- [公开写入对照](tests/vulkan/SceneWriteRegression.h) 使用上游 CUDA 的 `setRigidDynamicData` 和 `getRigidDynamicData`。TGS、PGS 和逐子步施力的 TGS 分别对 257 个刚体检查 9 批结果，含组合写入、单字段稀疏更新、定向质心、各向异性惯量、加速度保留与清除。共 6,939 条，位置和旋转分量最大绝对差约 `6e-8`，线速度、角速度和两类加速度差值为零。独立 Vulkan 回归覆盖首次求解前和关闭加速度报告时写入、错误回滚、形状溢出、休眠唤醒、运动学位姿、即时射线查询、接触建立与解除及节点回收。
- 目前写入仍需主机扫描动态演员并读取每个目标的 128 字节暂存结果。写位姿还需枚举场景动态形状、维护备用缓存并读回形状结果。尚未实现不等待主机同步的连续写入，也未验证跨队列、超大批次和跨厂商性能。

## Vulkan D6 关节的力和力矩

[原生接口](include/PxVulkanDirectGPUAPI.h) 接收按 `PxD6Joint::getGPUIndex()` 填充的设备索引数组。调用方应在模拟步骤之间独占访问 Vulkan 动力学场景。以下示例同步读取两个字段，假定输入已就绪、输出区大小足够，两个缓冲区使用同一上下文并具有 storage 用途。

```cpp
PxVulkanD6Read r;
r.indices = jointIndices;
r.indexBytes = VkDeviceSize(n) * sizeof(PxD6JointGPUIndex);
r.data = forcesAndTorques;
r.count = n;
const VkDeviceSize bytes = VkDeviceSize(n) * sizeof(PxVec3);
r.dataBytes = 2 * bytes;
r.offsets[PxD6JointGPUAPIReadType::eJOINT_FORCE] = 0;
r.offsets[PxD6JointGPUAPIReadType::eJOINT_TORQUE] = bytes;
auto* ctx = PxGetVulkanSceneContext(scene);
bool ok = ctx && PxGetVulkanD6JointData(scene, *ctx, r);
```

- 两个数组均按请求顺序紧密排列，每项为 12 字节世界空间向量。支持乱序、重复索引及只读一项。字节偏移、队列、缓冲区寿命与二进制信号量规则同刚体读取。指定 `signal` 时必须留出独立的 4 字节 `statusOffset`，返回成功仅表示已提交。等待信号量后检查状态，位 24 表示索引无效，26 表示非有限值，27 表示报告映射错误。设备拒绝时保持所有选中数组原值。
- [场景代码](source/vulkan/SceneD6Read.cpp) 在原 464 字节 D6 输入的预留空间写入约束 ID 和两字的归属标记。[Slang 内核](source/vulkan/SceneD6Read.slang) 按需将 ID 映射到本帧求解任务，先校验整批，再从 GPU 写回区提取线冲量和角冲量，乘整帧时长的倒数。未参与最近一步求解的有效关节返回零。换绑和槽位复用会使旧报告失效。整数 ID 不含代次，应用替换关节后仍须重新取索引。
- [对照测试](tests/vulkan/SceneD6ReadRegression.h) 覆盖 TGS 和 PGS，各 257 个关节，6 帧交替使用 1/64 秒和 1/128 秒，每帧读取 513 个索引。在 RTX 3070 Laptop 上对照官方 CUDA `getD6JointData`，6,156 条记录的力和力矩最大绝对差均为零。断裂当帧返回断裂冲量对应的力和力矩，后续帧归零，常规 `getForce()` 仍可保留断裂报告。Vulkan 另测首次求解前、混合约束、休眠切换、唤醒、末项无效、换绑、ID 回收和场景释放后消费异步结果。CUDA Direct GPU 强制禁用休眠，休眠扩展没有 CUDA 直接对照。
- 当前支持普通刚体 D6。每场景可保留一批未完成的 D6 读取，后续读取、复用求解缓冲区和销毁前等待完成。映射区按历史最高 D6 索引加一计算，每槽 12 字节，另有 8 字节状态。归属变更后下次读取上传每槽 8 字节的标记。首次读取新帧或变更后的关节集合时重建映射，同帧可复用。映射区与求解报告仍在主机可见内存中，尚需测量稀疏大场景和其他厂商上的带宽成本。

## Vulkan 多关节体设备读取

[公开头文件](include/PxVulkanDirectGPUAPI.h)中的 `PxGetVulkanArticulationData` 沿用 5.9.1 全部 19 种 `PxArticulationGPUAPIReadType` 和公开记录布局。场景空闲时独占访问。应用从 `PxArticulationReducedCoordinate::getGPUIndex()` 取得场景内编号，移除后失效，重新加入须重新取值。示例假定两个独立的 storage buffer 在场景设备上分配，索引已就绪。

```cpp
PxArticulationGPUAPIMaxCounts m;
if (!PxGetVulkanArticulationGPUAPIMaxCounts(scene, m)) return false;
PxVulkanArticulationRead r;
r.indices = ids;
r.indexBytes = sizeof(PxArticulationGPUIndex) * VkDeviceSize(count);
r.count = count;
r.type = PxArticulationGPUAPIReadType::eLINK_GLOBAL_POSE;
r.data = output;
r.dataBytes = sizeof(PxTransform) * VkDeviceSize(count) * m.maxLinks;
return PxGetVulkanArticulationData(scene, context, r);
```

- 每个编号占一个块，按索引数组原序输出，允许重复。根记录每块一项，关节、连杆和肌腱按场景历史最大值定步长，插入新树后重新查询。肌腱子项使用 `(请求序号 × 最大肌腱数 + 肌腱序号) × 每条最大子项数 + 子项序号`。未使用位置保留原值。上游 [CUDA 读取内核](source/gpuarticulation/src/CUDA/articulationDirectGpuApi.cu) 对多条肌腱子项的目标地址缺少外层偏移，Vulkan 按公开二维布局分别存放。
- 同步与缓冲区生存期沿用刚体读取约定。异步调用必须指定独立的状态字。位 24 表示无效编号，位 26 表示非有限值，失败时保留整批输出。缓冲区字节范围、偏移和状态字重叠在提交前检查。
- [场景映射](source/vulkan/SceneArticulationRead.cpp)将稳定编号映射到当前活动树。常驻数据引用求解器缓冲区，休眠、新增或步间编辑字段由 SDK 快照提供。主机按查询字段遍历存活对象并与已有发布副本比较，尚有与场景规模相关的 CPU 开销。[Slang 内核](source/vulkan/SceneArticulationRead.slang)在 GPU 上读取设备索引、转换质心坐标、验证整批数据并输出。首次求解前的加速度和传入关节力为零。
- [回归](tests/vulkan/SceneArticulationReadRegression.h)在 RTX 3070 Laptop 上对照官方 CUDA，两个求解器各 3 帧，每字段读取 131 个交错重复编号。基础 360 条记录逐项最大绝对差为 0。包含写入及运动学的全部 12 种配置合计 2,304 条记录，最大绝对差为 3×10⁻⁸。另测同步与异步失败、保护字、零自由度、双固定和双空间肌腱、休眠、编辑、移除及编号重用。其他厂商和长时负载仍需验证。

## Vulkan 多关节体设备写入与运动学

`PxSetVulkanArticulationData` 支持 5.9.1 的 14 个 `PxArticulationGPUAPIWriteType`。从与读取相同的场景设备提供独立的索引和数据缓冲区。以下示例更新关节位置并立即刷新连杆，假定输入已就绪。只需下一步求解时可省略显式的运动学调用。

```cpp
PxArticulationGPUAPIMaxCounts m;
if (!PxGetVulkanArticulationGPUAPIMaxCounts(scene, m)) return false;
PxVulkanArticulationWrite w;
w.indices = ids;
w.indexBytes = VkDeviceSize(count) * sizeof(PxArticulationGPUIndex);
w.count = count;
w.type = PxArticulationGPUAPIWriteType::eJOINT_POSITION;
w.data = positions;
w.dataBytes = VkDeviceSize(count) * m.maxDofs * sizeof(PxReal);
if (!PxSetVulkanArticulationData(scene, context, w)) return false;
PxVulkanArticulationCompute op;
op.indices = w.indices;
op.indexBytes = w.indexBytes;
op.count = count;
op.type = PxArticulationGPUAPIComputeType::eUPDATE_KINEMATIC;
return PxComputeVulkanArticulationData(scene, context, op);
```

- [写入内核](source/vulkan/SceneArticulationWrite.slang)先在 GPU 验证编号、唯一性和有效记录，再按场景拓扑写入。保留原有浮点精度。根世界位姿转换到质心，连杆力按逆质量换算，力矩先转到质心局部系、乘局部逆惯量后转回世界系。每条肌腱读写独立的子项区。忽略块内未占用的记录和结构填充字。上游多肌腱写入也存在外层步长缺失。
- [运动学内核](source/vulkan/SceneArticulationUpdate.slang)按树并行，在树内从根向子节点传播。显式更新只消费选中且有待更新状态的树，并清空相应的关节加速度、连杆加速度和传入关节力。未消费的位置变更在下一次 `simulate` 或 `collide` 前传播，纯速度变更由求解器处理。形状和包围盒经现有 GPU 形状路径计算，成功后同步场景查询。
- 两个入口均需在模拟步之间独占调用，等待设备完成后同步 SDK 状态。宿主参数被拒时不提交，`completionStatus` 为 `PX_MAX_U32`。成功提交后若使用二进制 `signal`，即使设备报告错误也要消费信号。状态字位 24、25、26、27 分别表示无效编号、重复编号、无效数值和形状错误。写入和显式更新各自为一个事务，后者失败时仍保留先前成功写入的待更新状态。
- [回归](tests/vulkan/SceneArticulationReadRegression.h)覆盖两个求解器、两种更新时机、重复及失效编号、选择性刷新、无效四元数、零自由度树、多肌腱子项、球形与滑动关节，以及移动形状后的射线查询。设备计算入口已实现 5.9.1 的 8 种操作。设备跨帧驻留、吞吐量及跨厂商测试仍未完成。

## 多关节体质心

`PxComputeVulkanArticulationData` 的 `eARTICULATION_COMS_WORLD_FRAME` 和 `eARTICULATION_COMS_ROOT_FRAME` 为每个输入编号输出一个 `PxVec3`。指定 `data`、`dataBytes` 和 `dataOffset`，其余字段与上例相同。根坐标系取根连杆质心的世界变换，包含质心局部旋转。允许重复查询，每棵树只更新一次待传播的运动学状态。编号或结果无效时整批结果不写入。

- [计算内核](source/vulkan/SceneArticulationUpdate.slang)以根质心为原点累计一阶质量矩。每个工作组以 64 个线程跨步遍历连杆，经共享内存平衡归约质量与质量矩，不依赖浮点原子加法或特定子组宽度。
- 官方 5.9.1 的 [computeArtiCOM](source/gpuarticulation/src/CUDA/inverseDynamic.cu) 在输出缓冲区上直接累加。复用含旧值的缓冲区会污染结果。对照程序每次清零 CUDA 目标并同步上传流。Vulkan 直接覆盖结果，测试用非零保护字初始化。
- 两个求解器、两种坐标系共 120 条对照记录，RTX 3070 Laptop 上最大绝对差 1.07×10⁻⁶。独立测试使用 137 根连杆、4 种质量、非零局部质心位移与旋转、正负 1,048,576 世界坐标，131 次重复设备查询均与双精度解析值舍入到 FP32 后的结果一致。

## 稠密雅可比和重力补偿

`PxComputeVulkanArticulationData` 先传播待更新的运动学状态。两种操作都允许重复的设备编号，写入前验证整批结果，未使用的块尾保持原值。

- `eDENSE_JACOBIANS` 每个编号预留 `6 * maxLinks * (maxDofs + 6)` 个浮点数。实际矩阵按行紧密排列。令浮动基座的 b 为 6、固定基座的 b 为 0，则行数为 `6 * (links - 1) + b`，列数为 `dofs + b`。每个工作项独立计算一列，按拓扑顺序遍历连杆，父节点的列值由同一工作项写入并消费。
- `eGRAVITY_COMPENSATION` 每个编号预留 `maxDofs + 6` 个浮点数，实际输出 `dofs + b` 个。浮动基座前六项为根连杆的力与力矩。GPU 按逆拓扑顺序累加子树力和力矩，随后并行投影到各关节轴。
- [对照测试](tests/vulkan/SceneArticulationReadRegression.h)包含固定与浮动基座、球形和滑动关节、设备写入后的显式及自动传播。RTX 3070 Laptop 上 60 个矩阵及 60 组重力补偿向量与官方 CUDA 对照的最大绝对差均为 0。另测 70 自由度的分叉树，逐项验证 29,400 个矩阵元素、各关节下方的总重力和保护字。

## 多关节体质量矩阵、速度补偿与质心动量

[设备计算入口](include/PxVulkanDirectGPUAPI.h)沿用 `PxArticulationGPUAPIComputeType`。用 M 表示 `maxDofs + 6`，用 N 表示请求编号数。每棵树实际维数 d 等于自身自由度数加上浮动基座的 6 个自由度。以下容量均以 FP32 元素计，接口偏移与大小使用字节。

| 操作 | 每个编号的预留空间 | 每个编号的有效结果 |
| --- | --- | --- |
| `eMASS_MATRICES` | M² | d × d 紧密行主序矩阵 |
| `eCORIOLIS_AND_CENTRIFUGAL_COMPENSATION` | M | d 个分量，浮动基座前六项为力和力矩 |
| `eCENTROIDAL_MOMENTUM_MATRICES` | 四组独立数组，见下文 | 仅浮动基座输出 6 × d 的矩阵和 6 个偏置分量 |

质心动量的缓冲区从 `dataOffset` 起依次存放 N 个质量矩阵块、N 个速度补偿块、N 个质心动量矩阵块和 N 个偏置块，每块容量依次为 M²、M、6M 和 6。前两组为输入。按相同设备编号顺序计算前两项即可原地串接，第二项的起始字节为 `dataOffset + 4 * N * M * M`。无效总质量或非有限结果会拒绝整批输出，保留输入。

[Slang 实现](source/vulkan/SceneArticulationDynamics.slangh)在位姿传播后复用临时行，按逆拓扑顺序合并子树惯量。每个关节将单位加速度对应的力和力矩向祖先传播，独立分支之间的耦合为零。速度补偿采用前向偏置加速度和反向力归约，沿用上游可观察的连杆速度刷新行为，不清除未发生运动学更新的树的求解报告。质心动量使用输入矩阵的根块得到坐标偏移。

[回归](tests/vulkan/SceneArticulationReadRegression.h)对照 60 个质量矩阵和 60 组速度补偿，另有 30 个浮动基座的质心动量矩阵与偏置，以及 30 个固定基座的保留区。RTX 3070 Laptop 的四项最大绝对差依次为 2.4×10⁻⁷、5.8×10⁻¹¹、2.4×10⁻⁷、3.7×10⁻⁹。另以单位质量、平行滑动轴的 70 自由度树检查全部 4,900 个质量矩阵元素，逐项核验共同后代数。当前计算仍需主机整理拓扑与状态并等待发布，未验证跨厂商数值、吞吐量、极端质量比和长时稳定性。

## 多关节体设备访问耗时

[基准](tests/vulkan/ArticulationAccessBenchmark.h)使用 1,024 棵树，每棵 8 根连杆，固定和浮动基座各半。TGS 运行三步，禁用休眠，关节绕 Z 轴转动。设备编号在计时前备好。每项预热 16 次，记录 101 次阻塞调用的端到端耗时，包含 SDK 在主机上的准备、提交和等待。计时模式关闭 Vulkan 验证，常规回归仍启用验证。完成构建后对两个版本的 `bp.exe` 分别执行以下命令，避免同时运行其他 GPU 测试。

```powershell
.\bp.exe .\access.trace --bench-articulation
```

每行记录请求树数、操作编号、中位数与 P95，单位为微秒。表内每格按中位数 / P95 排列。本机 RTX 3070 Laptop 的 CUDA 和优化后 Vulkan 数据各取三次独立进程的对应分位数中位数，优化前 Vulkan 为本地 `292dc03` 的一次基线。测试未固定设备频率。

| 操作 | 树数 | CUDA 5.9.1 | Vulkan 优化前 | Vulkan 优化后 |
| --- | ---: | ---: | ---: | ---: |
| 0 连杆位姿 | 1 | 34.8 / 54.2 | 7304.9 / 7863.2 | 151.7 / 259.8 |
| 0 连杆位姿 | 64 | 37.6 / 47.6 | 7268.0 / 8030.8 | 152.3 / 204.7 |
| 0 连杆位姿 | 1024 | 37.9 / 51.3 | 8002.5 / 8722.1 | 165.1 / 206.5 |
| 1 雅可比 | 1024 | 49.5 / 66.3 | 1559.2 / 2983.3 | 487.8 / 666.7 |
| 2 质量矩阵 | 1024 | 97.9 / 116.5 | 1677.9 / 3297.0 | 736.2 / 926.5 |
| 3 速度补偿 | 1024 | 95.6 / 132.6 | 7662.9 / 9399.3 | 890.0 / 1163.4 |
| 4 重力补偿 | 1024 | 47.2 / 70.6 | 778.5 / 1033.3 | 581.0 / 760.4 |

[内存选择](source/vulkan/Context.cpp)对主机需要反复读取的多关节体上传、下载及直接访问缓冲区优先使用 `HOST_CACHED`。仍要求 `HOST_VISIBLE | HOST_COHERENT`，缺少兼容的可缓存类型时沿用原选择。设备本地求解器存储不变。当前性能差距仍大，单树调用也会在主机准备全场景元数据。接下来需要缩小重复准备和传输范围，同时保留步间 SDK 编辑的可见性及整批失败语义。上述结果仅适用于这台设备的此项微基准。

## Vulkan 接触快照

在 `fetchResults` 后、下次模拟前独占访问场景，使用 [PxCopyVulkanContactData](include/PxVulkanDirectGPUAPI.h) 接收离散刚体接触。输出缓冲区由应用在同一设备分配，须带 `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT`。下例假定已创建两个二进制信号量，生产者已提交。

```cpp
PxVulkanContactRead r;
r.data = buffer;
r.dataBytes = bufferBytes;
r.byteOffset = 32;
r.wait = producer;
r.signal = ready;
auto* ctx = PxGetVulkanSceneContext(scene);
bool submitted = ctx && PxCopyVulkanContactData(scene, *ctx, r);
```

- 异步返回成功只表示已提交。消费命令在计算阶段等待 `ready`，通过 `PxSubmitVulkan` 提交到同一队列。主机拒绝参数时不会等待或发信号。省略 `signal` 时调用等待完成，设备容量不足也返回失败。主机可见的非一致内存须按 Vulkan 规则管理缓存。
- `byteOffset` 是 16 的倍数，`dataBytes` 包含前缀。头部 16 字节，紧跟 `pairCount` 个 64 字节的 `PxVulkanContactPair`。相对头部的四个字节偏移取代 CUDA 的内部设备指针。保存变换缓存引用、节点和演员身份、接触片、普通点或压缩修改点、法向冲量、网格面索引与摩擦锚点。演员地址只供匹配，不能在 GPU 解引用。快照完成后数据由应用持有，删除演员后其地址会失效，节点也可能复用。
- 容量不足仅写头部，`status` 的位 0、1、2 分别表示超过 `maxPairs`、缓冲区空间不足、超出 32 位字节寻址范围。前两种情况可按 `pairCount` 和 `byteOffset + requiredBytes` 扩容后在同一步重试。发生寻址溢出时 `requiredBytes` 饱和，当前单缓冲区接口还受 `maxStorageBufferRange` 限制。
- [设备端读取库](include/PxVulkanContacts.slangh) 使用 `ByteAddressBuffer`。先检查 `PxVk::header(buffer, 32)` 的 x 分量为零，再按 y 分量遍历 `pairAt`。用 `patchAt`、`pointAt`、`anchorCount` 和 `anchorAt` 解码。节点和演员分别存成两个 32 位字。参见[应用侧计算着色器](tests/vulkan/ReadContacts.slang)和[信号量及设备本地缓冲区示例](tests/vulkan/SceneContactReadRegression.h)。
- 5.9.1 的 [CUDA 窄相分派](source/gpunarrowphase/src/PxgNphaseImplementationContext.cpp) 将启用 `eMODIFY_CONTACTS` 的对交给回退路径，`copyContactData` 没有返回这些对。本实现默认也提供修改后的 GPU 接触。设置 `includeModified=false` 可匹配这一排除规则，不改变模拟或回调。不同后端的接触对顺序可能不同，通过演员和形状身份关联。
- [场景接入](source/vulkan/SceneContactRead.cpp) 在绑定窄相报告时为每个管理器记录 64 字节主机元数据，首次读取该帧时上传。[计算着色器](source/vulkan/SceneContactRead.slang) 用 128 线程的工作组扫描紧凑索引与可变长载荷，保留管理器顺序，按原始字复制数据。仅在改变筛选或新帧时需要重建前缀。每场景一个未完成的快照请求，复用窄相源缓冲区或释放场景前等待完成。主机记录开销、主机可见报告的带宽以及超大缓冲区分段仍需改进。
- RTX 3070 Laptop 上 TGS、PGS 共核对 3,072 对、4,480 个点、4,096 个锚点。跨后端逐字段对照的点位置及分离距离差为零，法向冲量和锚点数据最大绝对差分别约 `2.61e-8` 和 `1.024e-8`。混合场景每帧 CUDA 返回 192 对，Vulkan 完整输出 320 对。额外 128 对单独检查回调写入、冲量上限、压缩点布局和筛选投影，缺少 CUDA 直接报告可比。另测 16,386 对跨组扫描、四片网格、容量拒绝、异步读取后移除演员及下一步清空。应用侧 Slang 解码结果与原始快照逐字核对。
- 对照曾暴露近共面方盒裁剪将端点舍入放大的问题。[方盒变换](source/vulkan/BoxContacts.slangh) 固定分量乘加和端点差的运算顺序，[球体法向](source/vulkan/PrimitiveNphase.slang) 保留开方后再取倒数的舍入。修正后 4,960 帧场景对照最大绝对差约 `1.42e-7`。未改变求解迭代、接触数量或对照容差。

## Vulkan 网格 SDF 批量查询

[公开接口](include/PxVulkanDirectGPUAPI.h) `PxEvaluateVulkanSDFDistances` 对应 CUDA 的 `evaluateSDFDistances`。仅在 Vulkan 动力学场景完成模拟后或空闲时调用。用场景中独占形状的 `PxShape::getGPUIndex()` 填索引，移除、重新加入或替换几何后重新取值。槽位可复用，旧数字不能作为身份凭证。输入与输出是同设备、不同且不别名的 storage buffer。偏移和绑定范围单位为字节，偏移需 4 字节对齐。下面的输入依次存放形状索引、有效点数和点阵，输出前 16 字节留给状态和填充。

```cpp
PxVulkanSDFQuery q;
q.count = numShapes;
q.maxPointCount = stride;
q.input = queries;
q.counts = VkDeviceSize(numShapes) * 4;
q.points = VkDeviceSize(numShapes) * 8;
const VkDeviceSize matrix = VkDeviceSize(numShapes) * stride * sizeof(PxVec4);
q.inputBytes = q.points + matrix;
q.output = samples;
q.statusOffset = 0;
q.results = 16;
q.outputBytes = q.results + matrix;
bool ok = PxEvaluateVulkanSDFDistances(scene, context, q);
```

输入第 `i` 行的有效点为 `points[i*stride + j]`，其中 `j < counts[i]`。使用原始网格局部坐标，调用方自行逆变换姿态与网格缩放。忽略输入 w，输出 xyz 为归一化梯度（零梯度保持零），w 为有符号距离。允许重复索引和零长度行，仍校验每一行的索引。未使用位置不写入。默认阻塞并检查状态。异步时按上文的二进制信号量约定设置 `wait` 和 `signal`，提供独立状态字，返回成功仅表示已提交。等信号后检查状态。位 24 表示索引无效或形状没有 SDF，位 25 表示行过长，位 26 表示坐标或结果非有限。任一错误均保留整批原结果。结构错误在提交前返回失败，不会发出信号。

[场景层](source/vulkan/SceneSDF.cpp) 跟踪形状注册并按烹制网格去重，首次使用和 SDF 引用改变后打包上传。[查询内核](source/vulkan/SceneSDF.slang) 每组 128 线程，先在 GPU 暂存，再根据全批状态提交。采样、校验和输出均在 GPU 上完成。对照 [CUDA 查询](source/gpunarrowphase/src/CUDA/convexMeshMidphase.cu) 和 [距离与梯度](source/gpunarrowphase/src/CUDA/sdfCollision.cuh)，[Slang 采样](source/vulkan/SDF.slangh) 区分稠密网格的半格偏移和稀疏网格的分块坐标，边界外加到边界的距离。普通浮点三线性插值在本机曾产生约 0.026 的梯度分量误差。用 CUDA 的 2×2×2 单点纹理测量权重后，在 Slang 中显式分配总和为 256 的八个权重，8 位和 16 位细分数据统一在 16 位归一化域计算舍入。该行为来自 RTX 3070 Laptop 实测，跨硬件还需验证。

[公开场景测试](tests/vulkan/SceneSDFRegression.h) 覆盖轴对齐和剪切网格、两种间距、稠密 FP32、稀疏 8/16/32 位、分块尺寸 4 和 5、半步舍入、不同网格缩放和 1,024 点附近的行长。8,462 条 CUDA 对照记录中，梯度分量和距离最大绝对差分别为 `2.682e-6` 和 `3e-8`。另测同步与异步一致性、输入错误、保护区、索引复用及几何替换。

当前每个场景只有一批 SDF 查询可以在途。单个缓冲区和合并后的网格数据分别受 `maxStorageBufferRange` 限制，超限返回失败。网格更换仍会重传整张表，保留上传缓冲区和整批暂存。这里仅覆盖点查询。网格间 SDF 碰撞和接触归并见下文公开场景测试。

## 三角形与 SDF 的接触候选（内部）

[计算通道](source/vulkan/SDFTriangles.cpp) 和 [Slang 内核](source/vulkan/SDFTriangles.slang) 使用四个存储缓冲区。第一个沿用[点查询的网格布局](source/vulkan/SDFPacking.h)，后面三个依次存放[三角形、碰撞对和候选结果](source/vulkan/SDFData.h)。同一批中可以同时索引多种格式的网格。三角形顶点已变换到目标形状坐标系。每个线程保留自己的输出位置，筛掉的项清零。状态字位 0 表示三角形或索引错误，位 1 表示形状或碰撞对错误，位 2 表示结果非有限。调用方须在运行前清零状态，并在消费前设置屏障，状态非零时丢弃整批。

每组 128 个线程，按上游的重心包围球筛选，再比较三顶点与重心处的距离。沿重心坐标做投影梯度下降，最多 16 次，步长按 0.8 衰减，位移平方小于 `1e-6` 时结束。支持投影到边或顶点、零梯度时的参考方向、网格外法线修正、旋转缩放轴和反向接触。单侧 SDF 模式保留逆转置法线长度来缩放间距，并用有向三角面法线给出方向。最长边平方乘 256 大于 SDF 支撑盒对角线平方时请求四分，最多 8 层。父三角形命中和继续细分可以同时成立。

迭代起点会受到等距点舍入的影响。FP32 纹理采样用 FMA 和补偿求和保留乘积与加法的余量，最后处理半步舍入。小数权重进位到 256 时先进入下一格再分配对角权重。对 65,536 个归一化编码逐一测量，直接乘以舍入后的倒数有 512 个编码相差一个浮点单位，对这 65,536 个 CUDA 输出用 FP32 运算模型复核，加入余数修正后逐个一致。实际 Slang 路径另由点查询和三角形测试验证。梯度迭代保留先求长度再求倒数的运算顺序。没有使用 FP16、FP64、64 位地址或固定宽度子组。

[CUDA 参考程序](tests/vulkan/SDFReference.cu) 用固定提交的 `sdfCollision.cuh` 直接编译 `doTriangleSDFCollision`，使用真实 CUDA 三维纹理，外围筛选和法线变换由测试驱动按 `convexMeshMidphase.cu` 的逻辑构造。[Vulkan 回放](tests/vulkan/SDFRegression.h) 独立烹制两种几何与四种 SDF 格式。16,424 个输入中有 9,221 个通过筛选，6,689 个接触候选和 447 个细分请求。0 到 8 层均有命中，逐项标志一致。位置、法线、分离距离最大绝对差分别为 `5.96e-8`、`1.1921e-7`、`4.657e-10`。还覆盖越界索引、非法细分编码、零缩放、输出保护区和错误后重试。

## SDF 自适应细分队列（内部）

[队列](source/vulkan/SDFQueue.cpp) 在同一命令缓冲区内调度根三角形和最多八层子三角形。输入是不可变的三角形、碰撞对和已清空状态字的 SDF 数据，反向网格任务在剔除和投影时分别转换到目标坐标系。每层由 [Slang 调度内核](source/vulkan/SDFQueue.slang) 对命中、需细分和通过重心筛选的数量做分级扫描。每组 128 个任务，每 128 组形成一块，顶层处理块间进位。GPU 写入后续的间接调度参数，空层的间接工作组数为零。层间没有主机读回、跨组自旋或依赖子组宽度的指令。

[状态头](source/vulkan/SDFData.h) 为 448 字节，包含每层任务数、接触范围和子任务数。每项命中保留根编号、细分路径、面、碰撞对和父级自身的接触结果。子任务按父级顺序和四个子编号展开，沿用 `Gu::elevateSubdivisionId` 的编码。先输出浅层，同层按输入顺序压紧。CUDA 碰撞代码的共享队列每批最多保留 256 个待细分父项，还会把新根与上一批的子项交织。此处保留全部请求，后续需单独验证接触片归并顺序对最终接触报告的影响。

`reserve` 分别预留同时在队列中的任务数和累计接触数。出错时 `published` 为零，暂存区即使写过也不可消费。位 3 表示任务区不足，位 4 表示接触区不足，位 5 表示细分深度不合法。仅接触区不足时继续遍历以得到完整需求。任务区不足时报告下一层所需空间，扩容后可能发现更深一层的需求。调用方等待提交完成后可用 `grow` 处理容量错误并以同一输入重录。超过单缓冲区范围或分配失败时明确返回失败。当前仍固定录制九层控制命令，执行开销和临时显存占用需继续测量。

[回放测试](tests/vulkan/SDFQueueRegression.h) 对八组烹制网格逐层检查 57,290 个任务、52,166 个有序候选。CUDA 测试驱动逐层运行官方设备搜索函数，在测试主机端枚举所有子路径作为独立对照。Vulkan 的细分、筛选、计数和压紧均在 GPU 上完成。位置最大绝对差为零，法线和分离距离最大绝对差分别为 `2.3842e-7` 和 `3.7253e-9`。每组重复提交的状态与接触数据逐字节相同。压力组从 1,031 个任务和零接触容量开始，经 4 次扩容重试得到 48,603 个命中，单层峰值 35,736 个任务。另有 2,097,283 个任务跨过 128 块的进位边界，8 个指定命中位置均正确。测试还覆盖空批次、两种容量分别少一项、同时不足、非法输入、超限申请和输出保护区。

### 从驻留网格生成 SDF 碰撞任务（内部）

[SDFMeshes](source/vulkan/SDFMeshes.cpp) 对每个接触管理器上传一条 144 字节记录。主机根据拓扑计算方向数和根数量上界，GPU 计算筛选后的根数量和起始偏移。每个形状的姿态由 `ScenePoses` 选择，优先读取上一帧的 GPU 积分结果，SDK 修改的姿态单独更新。网格必须在同一次 `SceneMeshes::prepare` 后登记，录制时检查所属缓存、规划版本和上传顺序。调用方提供已打包的 SDF 表，开始批次时清零状态字，在整个遍历和重试期间保留同一份数据。

[方向选择](source/vulkan/SDFMeshPairs.slang) 按固定版本 `convexMeshMidphase.cu` 的 SDF 可用性、投影偏好、顶点数决定顺序。只有一侧带场时对另一侧三角形启用细分。双侧都有场时双向投影。保留主坐标系到世界空间的姿态、交换标记、原顺序材质、管理器、种子和方向范围。[根三角形生成](source/vulkan/SDFMeshRoots.slang) 用有序范围定位方向，直接读取 BV32 网格缓冲中的顶点和 GPU 顺序索引。记录烘焙面号，方向内的 GPU 面号可由根编号减起始编号恢复。反向任务保留缩放后的源顶点。质心剔除用 `getInverse().transform(v)`，最近点搜索用 `transformInv(v)`，保留两种运算顺序的舍入差异。

[回归](tests/vulkan/SDFMeshRegression.h) 与 [CUDA 对照驱动](tests/vulkan/SDFMeshReference.cuh) 分别烘焙稠密和三种稀疏精度的 SDF 网格、无场地面，覆盖 16 位与 32 位索引。每帧 9 个管理器、15 个方向、516 个根三角形。第二帧移除额外网格，触发驻留网格的设备内搬迁，几何上传为零。SDK 修改一个姿态后从 GPU 读取的姿态由 4 个降为 3 个。空场槽使整批停止并返回错误位 64，非法网格记录使用错误位 128。少一个接触槽时禁止发布，按实际需求扩大容量后复用根缓冲重试。

两帧各执行 5,240 个候选任务，命中 3,440 和 3,428 个。按顺序核对根编号、面号、方向、细分路径和标志。RTX 3070 Laptop 上最大组装误差为 `4.7684e-7`，候选位置和法线的最大分量误差分别为 `7.1526e-7` 和 `6.3237e-7`，间距误差为零。CUDA 对照复用了上游顶点变换、SDF 采样与碰撞函数，测试驱动单独枚举子节点，未执行整套场景接触归并。

### BV32 根包围盒预筛与压紧（内部）

[预筛](source/vulkan/SDFOverlap.slang) 读取两侧 BV32 根节点的全部子包围盒，按原始形状顺序对八个角点应用缩放及相对变换，然后执行[冷启动 GJK](source/vulkan/SDFGjk.slangh)。每个线程保存自己的单纯形，不依赖 32 线程子组。和上游 `triangleTriangleOverlaps` 一样，仅在分离下界严格大于接触距离时丢弃该对。使用相同的收敛比和角点平局顺序。退化时保留候选，64 次仍未收敛时显式标为 `eUNRESOLVED` 并继续 GPU 碰撞，不把未确定结果当成分离。非法几何或非有限运算返回错误，不发布接触。

每 128 个管理器先在组内对保留的根数做排他扫描。[第二遍](source/vulkan/SDFMeshScan.slang) 扫描组和，写出间接调度命令与总数。管理器和方向编号不变，已剔除的方向映射到零长度区间。根三角形展开和细分队列都从设备读取活动数量，不需要在两者间等待 CPU。所有网格对都分离时，间接工作组数、实际任务和命中数均为零。

`rootCount()` 返回筛选前上界。新缓冲区按至多 65,536 个根的预估值加增长余量分配，在后续帧保留已分配空间。若实际根数超出容量，GPU 禁止展开及发布，状态位 `eROOT_OVERFLOW`（256）表示 `requiredWork` 为实际根数。提交完成后，在发布网格缓存前调用 `retryRoots`，复用 GJK 结果、组和与方向记录，只重新扫描并展开，再调用 `traverse`。普通队列的 `grow` 不处理此错误。单个缓冲区仍受设备存储范围限制，未实现超大批次的自动拆分。

[对照测试](tests/vulkan/SDFMeshReference.cuh) 调用固定提交的 CUDA `squawk::gjk`。混合组覆盖 16,531 个管理器、130 个工作组、重合中心、非均匀缩放、旋转和逐个 FP32 间隔穿越接触边界。10,397 对分离、264 对接近、5,870 对重叠，Vulkan 的全部分类与 CUDA 相同。根数由 459,228 降为 127,224，Vulkan 生成 45,306 个有序命中。另有 131 对全部分离，跳过 16,768 个根。扩容重试和复用缓冲区重新提交所得的方向记录、筛选记录、队列状态及全部命中逐字节一致。该压力组核验 GJK 分类、紧凑区间、容量重试和命中归属。候选坐标与 CUDA 的逐项数值对照仍由上面的双帧和细分用例承担。

### SDF 网格接触片归并（内部）

[归并通路](source/vulkan/SDFPatches.cpp) 在细分队列后直接消费状态、命中和方向记录。每个命中仍为 48 字节，标志字低三位保存候选标志，高 29 位保存通过质心筛选时的序号。每个细分层和投影方向分别从零计数。即使某个近距离三角形未生成接触，后续点也保留原来的逻辑槽位。当前每个活动任务至少占 56 字节工作区，单个存储绑定范围内的序号都能表示。

[Slang 内核](source/vulkan/SDFPatches.slang) 每个接触管理器使用一个 32 线程工作组，用共享内存处理 1,024 个逻辑槽，不要求硬件子组宽度。先尝试已有接触片，然后选择未处理点中穿透最深的法线建立新片。法线点积严格大于 `0.9995` 才参与选点，已有片至少有一个严格匹配时才消费大于 `0.85` 的宽松匹配。[片内选点](source/vulkan/SDFReduction.slangh) 按 32 个逻辑槽分别投影和聚类，再将各组代表与原片保留点合并，最多归约 198 个点。使用 `1e-5 * toleranceLength` 的深度偏置和原顺序平局规则，最多每片六点。新片种子即使法线退化也只消费一次。上游零法线重复成片的实测情况见公开场景对照。

输出由全局状态头、按原顺序排列的管理器和接触片组成。每片保存局部法线、最深分离值及至多六个命中索引，命中缓冲区须保留到最后一个消费者完成。容量按命中容量与管理器数乘 128 的较小值分配。稀疏模式使用各层先前管理器的累计命中数定位，密集模式每个管理器预留 128 个片。最终调度汇总各管理器的状态和计数。队列出错、需要第 129 片、命中序号异常或方向区间非法时整批禁止发布，错误位分别沿用队列错误或为 512、1,024、2,048。

[CUDA 对照](tests/vulkan/SDFPatchReference.cuh) 直接调用固定提交的 `tryToAssignContactToExistingPatch`、`createNewPatches` 和片内归约。为了独立验证归并，测试驱动按 Vulkan 逐层遍历规则还原 CUDA 逻辑批次。该对照不能证明与上游整场景在超过共享细分队列容量或根与子项交织时完全一致。两帧真实烘焙网格共 6,868 个候选命中，分别得到 55 片 82 点和 55 片 84 点。[逐项比较](tests/vulkan/SDFPatchRegression.h) 的位置、法线和深度最大分量误差分别为 `7.1526e-7`、`2.3842e-7` 和零。两组压力测试各有 35 个管理器，分别从 749 和 5,418 个候选中保留 379 和 440 个点，每组均为 182 片，位置、法线和深度误差均为零。用例覆盖连续满批、空管理器、重复投影、两侧阈值、平局、128 片、稀疏和密集输出。另测超限、重复序号、非法方向、队列错误以及恢复提交。

### SDF 网格世界空间接触输出（内部）

[写出通路](source/vulkan/SDFContacts.cpp) 在同一命令缓冲区消费归并结果、驻留变换、命中以及材质表。输出头为 `SdfContactStatus`，后接各管理器的 `SdfLocation`、临时空间、连续的 `PxContactPatch`、`PxContact` 和按点索引的零初始化力数组。位置记录包含外部管理器 ID、接触片和点的独立偏移与数量、原生接触状态字及两种变化标志。片内 `startContactIndex` 为相对管理器的 16 位索引。网格对网格不附加面索引。

[Slang 着色器](source/vulkan/SDFContacts.slang) 用 128 个线程执行两级前缀和，工作组内共享存储和屏障保证顺序，无须固定子组宽度。每个管理器最多输出 128 片，每片最多 6 点。按投影方向转换法线，材质和管理器保持原始形状顺序。只有最终屏障之后错误码为零且发布数等于管理器数才允许读取。容量不足时分别标明片、点所需数量，保留上游设备数据即可扩容重试。非法材质、非有限输出和错误命中归属禁止发布。以同一对象重录前须等待上次提交结束。

[CUDA 对照](tests/vulkan/SDFContactReference.cuh) 将上游归并结果交给固定提交的 `writePatchesAndContacts<32>`。该版本 `getContactMaterialProperties` 未初始化输出的两个材质索引，参考文件在这两个字段填入原始形状 ID 对应的材质索引，单独核验，忽略结构体填充。其余有效字段取自 CUDA 写出结果。此处检查力数组的零初始化，求解后写回另测。

[实机重放](tests/vulkan/SDFContactRegression.h) 中，两帧烘焙网格的世界位置、法线、分离距离最大分量误差依次为 `7.1526e-7`、`2.3842e-7` 和零。两组 35 个管理器以及一组 259 个管理器的合成输入误差均为零，最后一组含 488 片、1,281 点，末个管理器占 128 片、768 点。覆盖四种合并模式、禁用摩擦、柔性接触、接触出现与消失、片数变化。片和点分别少一个、同时零容量、无效材质模式、错误归属恢复后有效输出逐字节一致。另以 65,537 个管理器验证二维调度和跨批次前缀和，先写出 513 个稀疏接触，再复用为全空输出。

### SDF 接触的刚体求解与力写回（内部）

[求解准备](source/vulkan/TgsPrep.cpp) 的 `SdfSolverRange` 和已存在的普通接触范围可以共用分区表。每个参与求解的接触片占一个条目和六个独立点槽，实际求解行数由 GPU 计算。每对分配的条目数取决于有效片数。创建分区时用 `route` 记录管理器索引、外部 ID、片索引、点偏移和数量，保留分区序号、摩擦历史、质量缩放、阈值、扭转参数和报告位置。每帧应在归并结束后按当前的位置表重建路由。写出缓冲区须保持有效直至求解和力回传完成。

[Slang 内核](source/vulkan/TgsSDF.slang) 校验发布头、区间、形状对归属、片内点的连续性和独占权。与普通接触的条目、点槽重叠由主机拒绝，跨来源的实际力和摩擦槽冲突由通用求解准备检测。允许整个管理器改由其他入口提供或不参与求解。当只选取部分接触时，额外检查所选每对的全部接触片，缺片或重复报错，防止部分响应。PGS 和 TGS 共用这条路径。求解后按管理器的紧凑点偏移将法向冲量写回原 SDF 力数组，未选取区域保持原值。摩擦报告保留在求解器缓存中。

[求解回归](tests/vulkan/SDFSolverRegression.h) 将前述两组烘焙网格和 259 个管理器的压力组接入静态、运动学及动态刚体分区。每组以同一接触流重放两帧，刚体状态和摩擦缓存保留在 GPU 上。覆盖普通接触混合、独立预填输入、逆序路由、128 个动态分区、部分管理器交给其他入口及管理器错配、重复、片数变化和缺片。逐字节比对源记录、求解行、缓存、场景状态与逐点冲量。部分接触由外部提供时，使用哨兵检测求解器是否越界覆写未选取的冲量。这里的基准是用已经过 CUDA 对照的接触数据独立填充 Vulkan 通用求解器。该测试隔离读取和回写差异。完整场景对照见下节。

在 488 片的压力组中，TGS 静态和动态分区两帧分别有 802 和 792 个正冲量，PGS 分别有 854 和 888 个。高速运动的 TGS 样本第二帧没有保留锚点。另加入一组静止接触，把其中一对的目标距离设置为当前分离距离，关闭这对刚体的重力并清零速度。两种求解器在静态和动态分区中都验证了该对从首帧建立单锚点到第二帧复用同一锚点，且摩擦未破坏。

### 公开场景中的 SDF 网格碰撞

使用 `PxCreateVulkanScene` 和正常的 `PxTriangleMeshGeometry`，至少一侧带 SDF。[场景碰撞](source/vulkan/SceneSDFPairs.cpp) 与查询复用场数据，与普通网格复用几何及姿态缓存。GPU 负责生成、细分、归并、事件标记和接触流写出。主机等候队列状态、实际片数与点数，按需扩容重录，并向 PhysX 发布回调所需的报告。接触片、点与力复用同一块缓冲区，重试时以当前扫描的两项实际需求重新分配区间，避免叠加两帧的各项最大值。未修改的接触由求解器直接读取设备数据，修改接触走原有用户回调和 GPU 重打包。求解后可用 `PxCopyVulkanContactData` 读回接触和冲量。仍有主机同步和传输开销。

[PxContactPair](include/PxSimulationEventCallback.h) 保持结构布局。Vulkan 超过 255 点的接触对设置 `eINTERNAL_EXTENDED_CONTACT_COUNT`，原字段 `contactCount` 饱和为 255。应用应按 `pair.getContactCount()` 分配空间，再调用 `extractContacts`。已用合成的 128 片、768 点验证缓存复制、提取和逐点冲量。旧代码仅按 8 位字段分配会漏读后续点。修改回调重新分片超过 255 片时，GPU 在首片保留字中写入完整片数，报告设置 `eINTERNAL_EXTENDED_PATCH_COUNT`。原字段 `patchCount`、`contactStreamSize` 分别饱和到 255 和 65,535。应用应使用 `pair.getPatchCount()`、`pair.getContactStreamSize()`，复制前按 `pair.requiredBufferSize` 分配空间。旧应用需用新头文件重新编译才能通过内联提取函数看到完整结果。合成测试覆盖 255、256、682、683、896 片，最大接触流 86,016 字节，含冲量的副本为 89,600 字节。分别检查摩擦锚点、提取顺序、冲量及复制边界。

修改前每对最多 128 片，每片最多 6 点加一个平均点。逐点改法线后最多产生 896 片。分区、历史摩擦索引、阈值计算和直接读取使用完整片数。PGS 和 TGS 实机测试在同一对 281 个接触点上改变法线，五帧分别产生 281、281、280、47、281 片。检查两个饱和计数间的切换、合并、恢复、阈值事件，以及释放场景后读取最后一份接触副本。

[场景回归](tests/vulkan/SceneSDFCollision.h) 使用原版 CUDA SDK 和 Vulkan，分别跑 PGS、TGS、单侧 SDF、双侧 SDF、斜切几何和接触修改。每组六帧含分离和重新接触。检查事件顺序、逐点有效性、冲量上限和 Vulkan 直接读取。RTX 3070 Laptop 实测 72 帧事件一致。[逐字段对照](tests/vulkan/CompareTraces.py) 对常规 GPU 帧、所有未修改 PGS 帧、修改后初触及重放首帧、修改后的双侧 SDF 和斜切几何全部帧执行 `2e-6` 误差检查。36 帧修改场景还要求接触片数及点数相同。其余差异单列，未达到数值等价。72 帧中有 16 帧至少一个浮点量超过上述误差，其中 10 帧受 CUDA 零法线影响，6 帧开启单侧 SDF 接触修改。分别在两个后端检查分离后重置位姿与速度的两帧重放，事件、接触计数和轨迹记录均与各自前两帧完全一致。

| 帧类别 | 帧数 | 接触片或点数不同 | 最大冲量差 | 最大位置分量差 | 最大速度分量差 |
|---|---:|---:|---:|---:|---:|
| 未修改且未受零法线影响 | 22 | 0 | 1.2e-7 | 2.3e-10 | 9e-8 |
| CUDA 出现零法线至重置前 | 14 | 9 | 0.607112 | 0.000879 | 0.094960 |
| 接触修改 | 36 | 0 | 1.66893e-5 | 8.08869e-8 | 1.035352e-5 |

当距离与投影位移同时为零，固定版 CUDA 在对齐网格上可将同一零法线候选反复选为新片，达到 128 片。[Vulkan 三角形内核](source/vulkan/SDFTriangles.slang) 此时使用归一化场梯度。[内核参考生成器](tests/vulkan/SDFReference.cu) 对该退化情形另取 CUDA 梯度作对照。上表的 CUDA 公开场景保留原版行为。仍需分析轨迹差异，并验证长时运行、整帧性能和跨厂商行为。

### 可修改 SDF 网格接触

官方 SDK 在启用修改回调时使用主机上的 [GuContactMeshMesh](source/geomutils/src/contact/GuContactMeshMesh.cpp)。Vulkan 在 GPU 上执行[解析梯度投影](source/vulkan/SDFEdit.slangh)，每个三角形最多搜索 32 次，使用中心差分计算接触法线，并用 FP32 余差修正平方根和倒数。修改与普通接触共用细分队列、前缀扫描及间接派发参数，按形状对选择计算内核。CPU 仍执行应用注册的回调。

[网格打包](source/vulkan/MeshMidphase.cpp) 将 BV4 静态遍历序号放入已有三角形记录，不参与逐帧筛选。[归并内核](source/vulkan/SDFEditReduction.slangh) 对每对不超过 1,024 个命中按方向、遍历序号和子三角路径排序。按深度和法线保留代表片，按 Gu 规则用 32 点窗口选取 5 个锚点。超过 1,024 个命中或超过 128 个初始法线组时，全部候选走已有的 BV32 流式 GPU 归并，保留 128 片、每片 6 点的输出容量。该路径与 Gu 归并规则有差异。紧凑归并也未复现 Gu 分批填充 512 个三角形时的所有批次边界。可修改批次为逐点法线额外预留每点 16 字节，传给回调的普通点使用自己的法线，平均点使用首点法线。

[变换计算](source/vulkan/SDFEditBasis.slangh) 区分网格缩放旋转使用的 `PxMat33` 和位姿使用的 `PxMat33Padded`。在反向投影中先减去相对平移，再应用逆旋转矩阵。两个方向各用目标形状的世界变换输出点位、法线和分离距离，归并时不再转换。正向旋转使用已有四元数计算。

[三角形对照](tests/vulkan/SDFRegression.h) 先以单位旋转和二的整数次幂缩放验证稠密和稀疏场、斜切几何，再加入旋转轴与非均匀缩放。测试直接提供场空间三角形，把变换后的候选结果与 Gu 进行比较。32,848 个输入中有 11,312 次命中和 802 次细分。标志、点位及深度一致，法线最大误差为 1.79e-7。公开场景另测网格组装、归并与求解。初触和重置后的 176 个回调点按索引比较，位置、法线和深度最大差均为零。后续运动的 271 个回调点有 20 个超过 `2e-6`，最大位置分量差 1.00000018、法线分量差 1.3173e-5、分离距离差 2.7419e-6。近平面上不同代表点的选择会改变按索引修改的结果。上表是整对接触和刚体轨迹的比较，不能代替逐点检查。

### SDF 的非均匀缩放与镜像

[网格输入](source/vulkan/SDFMeshes.cpp) 使用 `PxMeshScale::isValidForTriangleMesh()` 校验缩放。[三角形内核](source/vulkan/SDFTriangles.slang) 对查询半径和接触距离使用三轴绝对值的最小值。位置、逆变换与法线的逆转置仍使用带符号缩放。[反射试验](tests/vulkan/SDFRegression.h) 同时变换三角形和目标几何，覆盖七种负号组合、旋转缩放轴下的中心反演、单向与双向投影、稠密与稀疏场。131,392 个候选的标志和距离完全相同，位置与法线按轴反射后也精确相同。零缩放仍会报错。

[公开场景](tests/vulkan/SceneSDFCollision.h) 用相同原点和过滤数据隔离八组几何，非均匀缩放幅值为 (1.25, 0.875, 1.125)。分别测试单侧与双侧 SDF、PGS 和 TGS，共四个正缩放对照和 28 对含负缩放的输入。Vulkan 每组八对均产生接触，单侧每对 3 片 18 点，双侧每对 4 片 9 点。坐标、线速度和法线按轴反射，角速度和四元数虚部还乘以反射矩阵的行列式。

[固定版 CUDA](source/gpunarrowphase/src/CUDA/convexMeshMidphase.cu) 使用有符号最小缩放量换算筛选距离。本机实测 28 对含负缩放的输入均未生成接触。对照脚本对每个未命中的 CUDA 样本检查自由运动状态，Vulkan 的全部 32 对均与同一几何的 CUDA 正缩放对照比较。冲量、位置、姿态和速度最大分量差为零。该场景使用无摩擦材质和轴对齐缩放，任意旋转缩放轴与摩擦耦合仍需场景验证。

### 公开场景的接触容量与生命周期

Vulkan 独立压力测试使用同一场景中的 131 对 SDF 网格、一对球体与网格及一对球体与方盒，跨越扫描工作组边界。包含共享形状、双动态刚体、重新过滤、移除再插入及帧间场查询。五帧接触对数为 133、68、133、2、133。完整帧有 1,181 片和 2,099 个有效点。开启平均点并对其中 44 对设置逐点冲量上限后，完整帧有 1,137 片和 2,011 个有效点。普通球体网格的平均点预留槽另计。逐对检查演员指针、报告偏移、冲量上限及刚体响应。

另一组用 64 块细分平面组成的环与带 SDF 的圆柱，在单个真实形状对上产生 52 片、311 点，启用修改后有 47 片、281 点。PGS 和 TGS 各测原始及修改流，四次重置位姿后阈值事件依次为空、出现、持续和消失。中间两帧按上一帧总冲量的 75% 除以步长设置阈值。每帧核验 `getContactCount()`、`bufferContacts` 写入边界和直接读取的逐字节结果。场景释放后再次从最后一份副本提取全部点和冲量。以上混合及大接触对测试独立验证 Vulkan 的接口与内部一致性，尚无同场景 CUDA 数值对照。

## Direct GPU 刚体数据通路（内部）

[DirectRigid](source/vulkan/DirectRigid.h) 接受原有的刚体读写枚举和 GPU 节点索引。五类读取为演员全局位姿、线速度、角速度、线加速度和角加速度。五类写入为演员全局位姿、线速度、角速度、力和力矩。位姿在演员坐标系和质心坐标系间转换，速度写入保留第 4 分量并更新可选历史。力按逆质量换算，力矩按当前世界逆惯量换算，覆盖对应的外部加速度。读取加速度要求已打开加速度报告。

- 同一队列依次录制 `prepare` 绑定后的 `resetStatus`、写入、带 `directState` 的刚体帧、读取。帧状态、索引、数据和跟踪区使用独立缓冲区。索引和载荷偏移按字节计，要求 4 字节对齐。数据依照 SDK 每元素 28 字节的 `PxTransform` 与 12 字节的 `PxVec3` 紧密排布。保留绑定和内存至提交完成。调用方管理节点有效位、写入脏标记及节点复用。
- [Slang 内核](source/vulkan/DirectRigid.slang) 先验证整批索引和结果，再以独立调度提交。写入通过位图拒绝重复目标，读取允许重复索引。状态字的第 24、25、26 位分别报告节点无效、重复写入和数值无效。失败操作不改动目标数据，之前成功的操作保留。后续命令在同一序列内继续传递错误，直至显式清除。求解前后各复制一个设备状态字，不要求主机同步。录制时拒绝的范围、别名等参数错误由调用方立即处理。
- [对照程序](tests/vulkan/DirectRigidReference.cuh) 直接链接固定版本的 `updateBodiesAndShapes.cu.obj`。[回归](tests/vulkan/DirectRigidRegression.h) 从 1,021 个节点中选 513 个，单次提交完成 15 次读写。比较所有刚体、速度历史和两组读取结果。本机旋转、平移及力矩换算的最大绝对差为 0，其他字段逐字节一致。另覆盖越界、无效节点、跨工作组重复、溢出、NaN、非法四元数、关闭加速度、错误恢复及保护区。
- [整帧回归](tests/vulkan/TgsFrameRegression.h) 每帧向 130 个动态刚体写入五种数据，运行无接触 TGS 求解并读回五类结果。在一次提交中经同一设备场景完成，覆盖子步施力与稳定化的四个开关组合。CUDA 侧运行原始写入、求解、积分和 `computeRigidBodyAccelerations`。对照中发现旋转后的奇异惯量对行列式乘加顺序敏感，陀螺力换算也依赖动量长度先舍入再取倒数。修正后四帧最大绝对差为 `9.53674316e-7`，使用原帧验收界限。另以跨工作组重复写入和无效求解输入验证双向错误传播。前者阻止帧提交，后者保留读出缓冲区原值。

### 附属形状与粗筛

[形状流](source/vulkan/RigidShapeData.h) 按变换缓存句柄寻址，空槽的节点号为 `UINT32_MAX`。开启形状流后，跟踪区在速度历史之后为每个节点额外保留 32 字节候选质心位姿。直接写入先用原子位图确定唯一写入者，再由[形状着色器](source/vulkan/RigidShapes.slang) 遍历槽位，以本次认领的节点筛选受影响的形状。每个形状独占一项输出，无需在一个线程中串行更新整个复合体。着色器先写独立暂存区，整批验证成功后才发布变换、边界、更新标记和刚体位姿。积分后可用 `refreshIntegrated` 依据稀疏节点到求解槽的映射刷新活动动态刚体。

- 球、胶囊和方盒使用各自的边界公式。带凸包数据的形状对顶点应用旋转、定向非均匀缩放和位移，计算紧包围盒。无顶点数据的凸包及三角网格、高度场等按上游的局部边界变换。此处只验证边界计算，几何窄相支持范围另计。
- [CUDA 对照](tests/vulkan/RigidShapeReference.cuh) 给原始位姿内核传入非空的形状映射，检验 2,221 个槽位，其中 1,122 个更新、282 个计算紧凸包边界。位姿最大绝对差为 0，包围盒最大绝对差为 `2.38418579e-7`。未更新槽和标记逐字节一致。非法顶点范围使整批失败，修复后可重新提交。
- [粗筛录制](source/vulkan/RigidShapeBroadPhase.h) 复用已经注册的叶节点、过滤组、环境和接触距离。设备直接消费待更新标记和包围盒，成功后清除粗筛待处理位，保留独立的形状更新标记。调用方必须等队列栅栏完成后取回结果，再复用同一粗筛对象。第 27 位表示形状错误，第 28 位表示粗筛对容量不足。溢出时不发布部分事件，回滚粗筛历史并保留待处理位，已经成功提交的刚体和缓存不回滚。
- [链路回归](tests/vulkan/RigidShapeRegression.h) 注册 270 个叶节点，另加一个只有形状缓存的槽位。核对接触距离、同组过滤、环境隔离、增加和删除的对集合、溢出后重试及恢复常规主机更新。另注入一个非数值边界，验证整个粗筛批次保持上次成功的叶节点和待处理位。四组真实 TGS 整帧回归在同一提交中串联直接写入、求解、形状刷新、粗筛和直接读取。对 130 个活动刚体逐项比较帧末位姿、球形边界，并用帧末位置独立计算全部预期重叠对，检查缺失、冗余和重复事件。当前按容量扫描形状槽，紧凸包由每个槽内循环归约。大规模稀疏更新的时间和内存成本还需测量。

**接入边界**　常规公开场景已接入积分后的形状更新、粗筛、基础形状及网格窄相，原生 Vulkan 缓冲区和二进制信号量已用于刚体读取与写入。常规场景的动态刚体已跨帧驻留，仍依赖主机侧打包、增量更新和结果发布，公开的 `eENABLE_DIRECT_GPU_API` 继续拒绝。CUDA 指针和事件不能直接转换为 Vulkan 句柄。已接入普通刚体与连杆 D6 的力与力矩读取和离散刚体接触快照。已接入网格局部 SDF 查询，驻留网格 GJK 预筛、任务生成、三角形与 SDF 候选计算、动态细分队列、接触片归并及世界空间接触流已通过内核对照。SDF 网格碰撞已接入公开 PGS 和 TGS 场景，仍有接触流和轨迹差异。公开场景已接入多关节体和连杆接触响应。含连杆端点的外部一维关节已经接入，覆盖范围见下文。

## 离散接触修改

- 应用继续通过过滤器设置 `PxPairFlag::eMODIFY_CONTACTS`，用 `PxSceneDesc::contactModifyCallback` 或场景 setter 注册 `PxContactModifyCallback`。5.9.1 的 [GPU 分流](source/gpunarrowphase/src/PxgNphaseImplementationContext.cpp) 将可修改接触送入 [CPU 窄相](source/lowlevel/software/src/PxsNphaseImplementationContext.cpp)。Vulkan 对已有支持的形状继续使用设备端窄相。两种窄相的原始点集和排序可能不同。这里验证了回调语义和受控输入下的求解结果，未证明任意形状的原始输入逐点一致。
- [C++ 调度](source/vulkan/ContactModify.cpp) 提供 SDK 的形状、刚体、变换和双方冲量上限。[Slang 内核](source/vulkan/ContactModify.slang) 每个线程负责一个形状对，先生成可写的 `PxContactSet`、可选平均点和面索引。宿主应用回调返回后，GPU 检查数值，按原始接触片边界、法线点积和冲量上限再分片，压缩为 `PxExtendedContact`。忽略整对只移除求解响应，保留几何触碰并结束先前超过阈值的事件。非法法线经错误回调和 `fetchResults` 上报。
- [场景](source/vulkan/SceneDynamics.cpp) 为有修改的接触预留独立的点、摩擦片和冲量位置。分区更新检查当帧生成的片数，摩擦缓存保存上一帧的可变长索引，完整传递目标速度、质量和惯量缩放、材质与逐点冲量上限。求解前后在命令缓冲中复制扩展点和逐点冲量。当前设备窄相每对最多输出四片，每片六点，回调加平均点后每对最多可拆成 28 片。这是现有窄相布局的边界，新增接触源时需同步扩展。实际有可修改接触时每步多两次队列提交和等待，尚需测量并合并同步，验证大规模、非 NVIDIA 和多线程回调负载。
- [公开接口测试](tests/vulkan/ModifyRegression.h) 在 TGS 和 PGS 上分别比较 8 组共 3,192 条记录。含 259 对混合场景、单对逐项修改、四片与五片的拆分合并、双三角面索引与限幅、动态双方缩放及运行时移除和恢复回调。拆分组在回调里显式设置相同点位和法线。点数、片数、事件、面索引集合与回调次数逐条一致，冲量、线速度和角速度最大绝对差均为 0。另检查接触报告返回的点位、法线、分离距离及按面限幅结果。
- 额外的 Vulkan 交错忽略及恢复用例逐一对照单对结果，共 3,108 个刚体帧，同时核对阈值事件。还覆盖五片合并后整场无求解项的阈值退出和非法输入。此前在 CUDA 交错恢复实验中观察到质量 1、初速度 -2、报告冲量 0.5 的球最终速度为 -1，单对和 Vulkan 为 -1.5。该现象的根因尚未确认。共享混合组统一在末帧忽略，交错恢复组保留为独立校验，未计入双方一致的样本数。

## 多关节体的无约束动力学、冲量响应、关节求解与帧末更新

[计算通路](source/vulkan/ArticulationInertia.cpp)使用[紧凑数组](source/vulkan/ArticulationData.h)保存关节树、连杆和自由度。每棵树的父连杆排在子连杆前面，数组使用全局下标，无需按同批最长树补齐。每个阶段使用四个存储缓冲区。可选连杆对阶段将树区间绑定换成请求数组。着色器只要求 FP32 和 32 位整数原子操作，无硬件子组宽度假设。

- 局部运动轴输入先校验各树覆盖的连杆和自由度区间，再按树并行。每棵树从所有非零关节速度计算统一的限速比例，按父子顺序传播空间速度，写出世界运动轴、限速后的关节速度和父子位置差。已在世界空间准备好这些量时可直接进入惯量阶段。
- [Slang 内核](source/vulkan/ArticulationInertia.slang)并行计算每个连杆的质量、旋转后的独立惯量、科里奥利项、陀螺项、阻尼、限速、外力和偏置力。按 TGS 子步施力时单独保存隔离外力。保留或清零后的加速度写入结果区，调用方确认状态有效后才能提交。最后按每棵树的连杆顺序累加质心与总质量。
- [反向传播](source/vulkan/ArticulationPropagation.slang)按连杆索引逆序把子树投影到父节点，依次更新组合空间惯量、外力与内部偏置。每棵树由一个线程处理，树间并行，不用浮点原子累加。固定关节无投影，移动和两种旋转关节使用标量分母，球关节使用带转子惯量的矩阵。保留球关节奇异时返回单位阵、单轴分母非正时取零、固定基座根逆惯量为零的不同规则。浮动基座使用分块逆矩阵。独立惯量、关节投影和累积后的组合惯量各自保留。
- [冲量响应](source/vulkan/ArticulationResponse.slang)为每棵树分配一个六线程工作组，同时计算三条线性轴和三条角轴。每 32 个连杆为一块，在工作组共享内存中缓存六列结果。跨块父节点从已写完的全局数组加载，块间使用带内存屏障的工作组同步。保留完整 6×6 响应矩阵的舍入结果，用三个线性对角元的最大值乘预先包含长度倒数的缩放系数得到约束力混合系数（CFM）。
- [正向求解](source/vulkan/ArticulationAcceleration.slang)分两次由根向叶计算外力和内力对应的关节及连杆加速度。外力结果进入速度后再应用内力，科里奥利项仅进入内力计算。根节点第一个加速度字段按上游约定存两者之和，其余节点分开存储。浮动基座按质心计算施加内力前后的动量，以平行轴定理得到组合惯量，修正角动量大小和总线动量。最后逆序累计关节传递力，根节点清零。修正后的速度是后续约束可直接消费的连续数组中的字段。对照程序另行核对 CUDA 分块速度和约束用扁平速度一致。
- [同树连杆对](source/vulkan/ArticulationSelfResponse.slang)接受两端的世界空间线性与角冲量。每对一个线程。先按拓扑下标较大者向上查找最近共同祖先，并预检全部路径区间。屏障后各自向祖先传递冲量，在祖先处合成并应用六轴响应矩阵，再沿两条路径反向传播速度变化。关节贡献单独累加后才加到平移后的父速度上。该路径与六个基向量的计算在平移速度时保留各自的叉积舍入顺序。
- 请求每对 80 字节，路径区间按请求顺序排列且互不重叠。每条边暂存三个关节投影值与一个连杆下标（合计 16 字节）。并行访问同一关节的请求无需争用关节上的临时变量。调用方可按拓扑缓存区间或多预留空间。测试十六批累计占 105,016 项，按各批最长路径补齐会占 6,286,936 项。无固定栈深，仍受缓冲区容量限制。路径不足、区间重叠、跨树、下标越界或冲量非有限时整批失败，测试还检查路径区未被改写。
- [关节约束准备](source/vulkan/ArticulationJoints.slang)按连杆并行。每关节共享父子帧和传递力，每个自由度沿自身运动轴投影，返回时用完整的逆关节矩阵计算两端速度增量。移动关节使用两个关节锚点的力臂。球关节按运动轴编号组装目标旋转向量，以四元数点积选短弧。方向归一化后再乘半角正弦，两步均保留 FP32 舍入。锁定轴不占自由度。
- 关节准备将绑定 0 换成关节输入缓冲区，输入按每连杆 96 字节帧与累积位移、每自由度 80 字节控制量排列。区分力驱动和加速度驱动、力上限和冲量上限、整步与 TGS 子步，生成隐式驱动系数、限位误差、旧摩擦模型的冲量上限，并重置累计冲量。允许单独准备关节约束，回归检查有无连杆对时的约束行逐字节相同。另测错误步长、截短缓冲区、轴编号重复与越界、负刚度、非法限位及非有限帧旋转。
- [内部约束迭代](source/vulkan/ArticulationSolve.slang)由 `recordIteration` 每次录制一轮，允许位置迭代与速度迭代之间插入其他计算。每棵树一个线程，按父下标在设备端生成首子节点与前一兄弟下标。以子下标从大到小的顺序深度优先遍历，进入时从父节点和暂存的关节冲量计算速度增量，离开时把子树的冲量投影到父节点。进入下一兄弟前用父节点原始速度增量和累积冲量重算速度。迭代之间保留根冲量、关节投影、连杆总冲量与内部约束冲量，以及每自由度的四个累计冲量。
- 保留旧摩擦模型和静摩擦、动摩擦、黏性摩擦组合。驱动支持力与加速度模式、执行器速度与力矩边界、速度相关阻力和外部作用力。关节位置限位区分已越界、预测越界与撤回先前冲量。支持常规次序或将限速单独放在第二遍。当前两遍间尚无外部接触输入。TGS 可传入累积位移与角位移。启用子步积分后，后续迭代直接从设备读取更新后的量。驱动设为 `eNONE` 且仍配置有效增益与上限时，按上游规则清零隐式驱动系数并保留冲量上限。
- [速度回写](source/vulkan/ArticulationVelocity.slang)由 `recordOutputVelocity` 录制。每棵树的根节点保存待更新标记。有新冲量时先算浮动基座的速度变化，再按父节点在前的顺序更新关节与连杆速度，并累加求解器速度变化和约束力。计算子节点线速度时先算父角速度叉乘偏移，保留乘积的舍入顺序。关节速度更新逐轴累加到父节点传下的空间速度变化上。固定基座保留根部暂存冲量以累计反力，本次对外输出零速度。更新后清除标记。没有新冲量时直接发布已存速度。TGS 另发布线位移和角位移。
- 启用分步施力时，在每个 TGS 位置子步的第一次约束遍历前录制一次 `recordSubstepForces`。反向遍历将各连杆的独立外力、重力和关节力投影到暂存关节冲量及浮动基座，固定基座不接收子树传来的外力冲量。每个父节点下标最高的子节点先覆盖遍历缓存，其余子节点按下标递减累加。叶节点忽略临时值，复用前一轮的遍历空间。关节力乘以子步时长后先保留 FP32 舍入再减掉运动轴投影。位置求解拆两遍时不重复施力，速度迭代不施力。
- PGS 在位置与速度迭代交界处用 `recordSaveVelocity` 应用暂存冲量，并保存积分所需的每个连杆和自由度的速度。其后发布当前速度或继续速度求解时保留这份快照。利用关节状态第四分量和 PGS 闲置的两列输出，不新增工作缓冲区。
- [子步积分](source/vulkan/ArticulationStep.slang)在局部运动轴输入且启用 TGS 求解时可选。指定 `JointSetup::integrate` 并预留 `bytes` 的积分空间，按位置迭代调用 `recordStep`。先将暂存冲量应用到速度，再由父到子更新浮动根、固定关节、移动关节、普通旋转和连续旋转关节、球关节，固定基座保持原位。球关节先积分世界角速度，再将相对旋转向量投影到各自由度。保留两种四元数乘积的舍入顺序以及倒平方根乘积，从初始姿态生成最短弧相对旋转。线位移与角位移直接对速度积分，避免世界坐标相减的误差。关节状态第四分量保存当前关节坐标。固定关节也验证局部坐标系。回归拒绝错误的输入模式、未启用求解、截短的缓冲区、无效帧旋转和非有限锚点。PGS 可启用积分空间，调用 `recordStep` 会被拒绝。
- 位置和速度迭代结束后，`recordFinalize` 依次录制姿态更新、暂存冲量应用和[帧末动量修正](source/vulkan/ArticulationFrame.slang)。PGS 以位置迭代结束时保存的速度积分整个步长。TGS 保持子步结果，处理普通旋转关节的角度范围，并从父子姿态重算球关节坐标。提前结束、重复结束、帧末后再求解会置错误位 512。完成后仍可调用 `recordOutputVelocity` 读取最终速度。
- 浮动基座按更新后的位姿、局部运动轴和关节速度重建各连杆速度，重算世界惯量与组合惯量，再修正角动量大小、线动量和质心位置。PGS 以保存的速度预测质心，TGS 使用已按时间积分的位移。固定基座跳过整树动量修正。两者均将关节状态第一分量更新为包含约束贡献的加速度，第四分量更新为最终关节坐标。逐子步施力时沿树反向传递独立外力，覆盖原隔离外力区。
- [连杆状态写回](source/vulkan/ArticulationPublish.slang)在 `recordFinalize` 后通过 `recordPublish` 录制。第一遍每连杆一个线程，用已累计的速度变化求世界空间加速度。非根连杆由组合空间惯量、偏置力、外力链及求解冲量得到质心处的力和力矩，再平移到关节原点并转入子关节坐标系。根连杆的关节受力清零。写回位姿和速度时保留角速度旁的穿透偏置限值和线速度旁的逆质量。
- PGS 用保存的位置迭代速度，TGS 用累计位置运动除以整步时长。临近休眠时累加世界线速度与局部角速度，按单位质量动能和睡眠阈值决定是否重设唤醒计时器。禁用睡眠时保持连杆计时器与累计值。第二遍按树取最大唤醒时间，比较上一帧的时间，只更新激活和停用两位。
- `JointSetup::state` 为可选存储缓冲区，由 `stateBytes` 计算容量。两份等大的状态各含每树 16 字节 `TreeSleep` 与每连杆 160 字节 `PublishedLink`。写回阶段复用运动轴的描述符位置，仍为四个存储缓冲区。`secondBank` 指定读取哪一份，结果只写到另一份。对外发布前需完成同步并确认状态为零。连续录制时，设备端按状态字检查是否允许切换。计时器或阈值非法时置 1024，提前或重复写回置 512。失败时保留原始输入，目标区可能只写了一部分，不能使用。
- [跨帧更新](source/vulkan/ArticulationAdvance.slang)使用 `recordNextFrame` 启动下一帧，适用于拓扑、参数与时间步不变且继续求解的批次。首帧用 `record`，在每帧迭代后调用 `recordFinalize`、`recordPublish`，下一帧写回时翻转 `secondBank`。根节点没有兄弟节点，遍历记录中对应的空槽用于保存预期的读取区。计算着色器先逐树检查发布状态，再逐连杆原地更新位姿、速度、保留或清零后的外部加速度和所属关节的坐标及速度。帧初位移与暂存冲量清零，局部轴、限位、驱动和施加的关节力保持不变。
- 连续录制时设备状态字保持到显式重启。若上一帧失败，后续帧拒绝更新输入和发布。切换方向错误也会拒绝写回。失败后只能消费最近一次有效的发布区，重新准备输入并以 `record` 启动。中间工作缓冲区不提供整段回滚。连续录制无需帧间主机等待或读回，调用方需独占可写的连杆、自由度和关节输入缓冲区。
- 结果区从 16 字节状态开始，随后每棵树 16 字节质心与总质量倒数，每个连杆 240 字节惯量及力。局部输入另需每连杆 48 字节速度与偏移、每自由度 32 字节世界运动轴和速度。反向传播另需每连杆 208 字节、每自由度 96 字节和每棵树 144 字节。正向求解另需每连杆 128 字节和每自由度 16 字节。随后响应矩阵与 CFM 占每连杆 160 字节。若有连杆对请求，再追加每对 64 字节的两端角速度和线速度增量。若启用关节准备，再追加每自由度 192 字节的约束行。启用迭代后每连杆再增加 80 字节状态、每自由度 16 字节累计冲量、每连杆 64 字节速度变化与约束力、每连杆 64 字节输出（前两列为线速度和角速度，后两列为 TGS 线位移和角位移或 PGS 保存后的线速度和角速度）、可选的每连杆 112 字节积分状态、每棵树 16 字节索引、每连杆 80 字节遍历空间。末尾为临时路径区。第一个状态字非零时整批不可消费。预检拒绝缓冲区别名和容量不足。设备端检查拓扑、数值和质量，阶段间使用计算屏障。仅显式调用 `recordNextFrame` 会改写上述输入。
- [参考驱动](tests/vulkan/ArticulationReference.cu)链接固定提交的 `forwardDynamic2.cu.obj`。十六批都调用 `computeUnconstrainedSpatialInertiaLaunchPartial1T`、`computeUnconstrainedSpatialInertiaLaunch1T`、`computeMassMatrix1T`、`computeUnconstrainedAccelerationsLaunch1T`，检查分块和扁平数组中响应矩阵及 CFM 逐项相等。其中十二批先执行 `computeUnconstrainedVelocities1TLaunch` 的已缓存配置路径。覆盖 1 到 255 个连杆的链、星形和分叉树、零到三个自由度、零逆质量分量、随机姿态与两种施力模式。[回归](tests/vulkan/ArticulationRegression.h)要求 Vulkan 输出有限，所有有限参考值逐项相等，允许正负零相等。异常测试包含区间重叠、非法父索引、自由度越界、非有限速度、负限速、非法关节类型和自由度组合、负转子惯量、负 CFM 缩放系数和总质量为零，修复后复用并重新比对。
- 连杆对对照驱动直接包含固定提交的 `internalConstraints2.cu`，让同一棵树的请求在同一 CUDA 线程内顺序调用 `getImpulseSelfResponse`。覆盖正反向父子、同一非根连杆、不同分支和长链。上游肌腱函数仅有 64 项局部栈，测试中超过 64 条边的链使用官方 `propagateImpulseW` 和 `propagateAccelerationW_child2ParentPreLoaded` 在两侧分段衔接，核心调用仍限 64 条边。此项验证传播结果，不代表上游能直接处理更长的肌腱。
- 每批另调用固定版本的 `setupInternalConstraints`，每个 CUDA 线程块只运行一个 warp，避免不同 warp 共享角度误差缓存。奇异惯量批次 8、9 的首行均为固定基座的移动关节，两端速度响应与 CFM 为零，CUDA 的倒数为正无穷。Vulkan 将该倒数置零，避免后续冲量出现非有限值。回归只允许这两个位置出现此差异，并验证两端增量均为零。分母为零但增量非零时报告整批失败。在原始 CUDA 求解中，两例从首轮起出现非有限冲量，十二轮合计 250 个非有限槽位。参考文件保留原始轨迹和仅将这两个倒数置零后的 CUDA 重放。校验要求非有限值只出现在对应的树内，并要求 Vulkan 与原始轨迹中的每个有限值以及修正对照的全部数值相等。
- 使用原始 `artiSolveInternalConstraints1T` 与 `artiSolveInternalConstraintsTGS1T` 内核，对照四轮位置、两轮速度迭代，部分批次拆成两遍。十六批共 120 次遍历，逐次比较 7,491,864 个状态值（含填充）。部分输入使用任意运动列和位置来放大舍入误差，原始 CUDA 与 Vulkan 均出现超过 10²⁶ 的有限值，不适合作稳定性依据。另六批使用世界坐标下锚点重合的关节构型，含一批带初始基座运动的旋转构型，覆盖常规与拆分次序、TGS 逐子步和整步施力。其求解状态绝对值峰值约为 25.27。
- 迭代结束后调用上游 `artiOutputVelocity`，对照速度、根部和关节暂存冲量、自由度状态、累计速度变化、约束力与有效输出列。奇异批次从上述修正对照继续。每批连续输出两次，每次预填非有限值，验证没有新冲量时会重新写出且不会重复施加冲量。六批锚点重合构型再执行最后一次速度求解遍历并第三次输出，复核累加。共 38 次输出、8,712,416 个 FP32 槽位（含填充及重复校验的原状态），数值差异为零。
- 保留上述独立测试，另从未加约束的初始速度重新运行 15 批。8 批 PGS 对照 `artiSaveVelocity1TPGS`，分别在保存后与速度求解结束后检查当前速度、保存速度和累计状态。7 批 TGS 对照 `artiApplyTgsSubstepForces`，每批四次施力，逐次比较施力后、求解后的暂存冲量及每个位置子步和最终的速度输出。此处仍给定累积位移，以隔离姿态积分。奇异批次沿用修正倒数。两类合计 187 个阶段、18,640,768 个 FP32 槽位差异为零。另将每批从准备到最后输出录入单一命令缓冲区，设备本地执行的最终有效结果与逐阶段检查路径逐字节一致。
- 另有 3 批将积分接入位置迭代，直接对照 `stepArticulation1TTGS`。包含逐子步施力与整步施力、常规与两遍次序、带初速度的浮动基座与固定基座、相邻关节帧旋转半圈。最后一批在正负 2π 处设置旋转坐标，最终有 187 个普通旋转关节回绕，185 个连续旋转关节越过同方向的 2π。逐步检查位姿、相对旋转、关节坐标、速度、累计位移、冲量与反力状态。共 47 个阶段，2,088,920 个 FP32 槽位差异为零。三批同时验证整段命令录制与逐阶段运行的最终有效结果相同。该组止于四轮位置迭代和两轮速度迭代。
- 另外从初始状态重跑 3 批 PGS、3 批 TGS，每批连续八帧。速度迭代结束后保持待应用的冲量，直接对照 `updateBodiesLaunch1T`。每帧合计 20,282 个连杆逐项检查位姿、速度、累计求解速度变化、约束力和外力链，28,251 个自由度检查坐标、速度和总加速度。按下文的完整索引对照，八帧共 7,168,264 个 FP32 槽位（含填充）均一致。保留 CUDA 原始坐标与独立重放坐标。逐帧检查输入缓冲区是否只更新应变动的字段。另将每批的八帧全部放在一次设备本地提交中，只在开头上传和末尾下载，逐字节对照末帧有效计算结果与两份发布区。
- 同一批次继续调用原始 `updateBodiesLaunch_Part2` 和 `updateBodiesLaunch_Part3`。八帧共检查 6,523,984 个浮点值，每帧还检查 2,109 棵树的标志与保留位。包含关节坐标系轴轮换、零阈值、临近到期、禁用睡眠、累计速度保留与清零、正反两个缓冲区方向。观察到 563 棵树激活、279 棵树停用、3,724 次按能量比例重设连杆唤醒时间。另从各连杆计时器独立重算树的最大时间和跃迁标志。覆盖容量不足、输入别名、缺少积分空间、错误阶段与非法睡眠状态，并检查失败后原始区未被覆盖。测试还覆盖上一帧失败后的连续提交、恢复、提前启动下一帧和 2,049 棵树重复选择同一读取区。
- TGS 初始构型下未显现的偏差出现在第二帧。分阶段核对准备、外力、约束和积分后定位到帧末速度更新。固定版本 CUDA 在该处对空间向量的两个点积先舍入 X 乘积，子步和其他求解路径先舍入 Y 乘积。[速度着色器](source/vulkan/ArticulationVelocity.slang)按阶段区分，保持原有 FP32 比较标准。
- RTX 3070 Laptop 的常规回归及移除 CUDA 工具链环境后的离线重放各累计 2,413 棵树、38,538 个连杆、84,388 个连杆对（最长 127 条边）、55,321 条关节约束行。准备阶段 13,447,818 个有限 FP32 槽位（含填充）数值差异为零，两个无穷大倒数单独验证。保留归一化时平方根再取倒数、限速时的融合乘加，以及父角速度叉乘位置差的乘积舍入顺序。两套构建的 `ArticulationInertia.spv`、`ArticulationPropagation.spv`、`ArticulationAcceleration.spv`、`ArticulationResponse.spv`、`ArticulationSelfResponse.spv`、`ArticulationJoints.spv`、`ArticulationSolve.spv`、`ArticulationMimic.spv`、`ArticulationVelocity.spv`、`ArticulationStep.spv`、`ArticulationFrame.spv`、`ArticulationPublish.spv`、`ArticulationAdvance.spv` 和 `scene.trace` 分别逐字节一致。离线构建的四个 SDK DLL 及两个测试程序的导入表均未发现 CUDA、PhysXGpu 或 NVRTC 依赖。跨驱动或跨厂商仍需验证。
- 工作组有 64 个线程。每组实际分配的树数为总树数除以 256 后向下取整并限制在 1 到 64 之间。这个经验值用于分散小批量的长树，并让大批量短树共享工作组。RTX 3070 Laptop 上世界运动轴混合树和短树的单次对比中，每组固定 64 棵分别为 26.449 和 1.963 毫秒，固定 8 棵为 23.640 和 1.735 毫秒，固定 1 棵为 15.077 和 2.080 毫秒，按树数分配为 15.528 和 1.741 毫秒。将速度回写放进迭代着色器分支时，短树用例一次测试的均值为 2.103 毫秒。独立编译为单独管线后，一次测试为 1.805 毫秒。该比较仅包含准备与求解，不含实际回写耗时。仍需评估其他设备及树内并行。
- 五组测试另外使用设备本地缓冲区，一次上传，预热后在同一命令缓冲区连续执行八遍，拷回的有效结果与映射内存路径逐字节一致，不比较遍历与临时路径区。计时使用队列时间戳，排除首轮预热、上传、速度回写和读回。该计时不含子步施力、位置迭代速度保存、积分、帧末更新和连杆状态写回。计时结束后保留设备状态，连续录制全部速度输出及附加遍历，再对照最后的有效结果。重复使用同一输入，不代表跨帧仿真或公开场景耗时。各树按连杆顺序遍历，耗时可能受最大树规模影响。以下是 RTX 3070 Laptop 上从惯量或局部运动传播到六轮关节求解（含连杆对及约束准备）的单次均值，单位为毫秒。完整测试和离线重放的运行窗口有重叠，另将多关节体测试单独串行运行三次。尚未与 CUDA 在相同负载下比速。

| 输入 | 树 / 连杆 / 自由度 | 完整回归 | 离线重放 | 单独运行三次的均值范围 |
| --- | --- | ---: | ---: | ---: |
| 世界运动轴，PGS | 67 / 4169 / 6195 | 19.218 | 18.255 | 16.220–18.340 |
| 局部运动轴，PGS 每轮两遍 | 67 / 4169 / 6195 | 28.646 | 27.818 | 24.689–28.006 |
| 局部运动轴与奇异惯量，PGS | 12 / 778 / 1145 | 16.888 | 14.962 | 11.651–16.127 |
| 静止构型，TGS 每轮两遍 | 12 / 778 / 1145 | 22.660 | 23.840 | 17.410–19.824 |
| 静止构型短树，PGS | 2049 / 16392 / 22526 | 2.535 | 2.072 | 1.830–2.010 |

下表以队列时间戳单独测量设备本地的八帧连续求解，每项为八帧平均毫秒数。区间从上传命令之后到下载之前，包含首帧准备、后七帧的输入更新、每帧的冲量响应、约束准备与迭代、积分、动量修正、连杆状态和睡眠计算。除短树组外均为 12 棵树、778 个连杆和 1,145 个自由度，最长一棵含 255 个连杆。短树组含 16,392 个连杆和 22,526 个自由度。各组的树形和迭代调度不同，不能以此推断跨厂商性能或 CUDA 加速比。

| 连续求解 | 完整回归 | 离线重放 | 单独运行三次的均值范围 |
| --- | ---: | ---: | ---: |
| PGS 常规 | 20.169 | 19.901 | 17.453–19.660 |
| TGS 逐子步施力 | 27.898 | 26.924 | 20.299–24.646 |
| PGS 每轮两遍，禁用睡眠 | 26.236 | 26.982 | 19.891–23.898 |
| TGS 每轮两遍，禁用睡眠 | 35.668 | 33.045 | 25.704–30.328 |
| PGS 2,049 棵短树 | 3.154 | 2.920 | 2.624–3.123 |
| TGS 初始根速度与半圈旋转 | 29.740 | 27.019 | 20.044–20.820 |

### 公开场景中的独立多关节体

[场景适配层](source/vulkan/SceneArticulations.cpp)从精确岛管理器取得活跃树，读取实际连杆、自由度、关节帧、驱动、限位、摩擦、惯量、外力及唤醒计数。应用仍使用 `PxScene::addArticulation`、`simulate`、`fetchResults` 和 `PxArticulationCache`。位置与速度迭代数分别取所有活跃刚体及多关节体的最大值。存在活跃多关节体时，普通关节关闭仅供刚体使用的小岛合并求解路径。

- [运动轴准备](source/vulkan/ArticulationAdvance.slang)直接从质心坐标系中的子关节姿态和轴编号生成运动列。每帧在设备本地缓冲区执行求解和积分，回传状态码、逐自由度状态与连杆结果。多关节体和刚体都通过检查后再发布。睡眠能量、过滤累积量与计数器在 GPU 更新，仿真控制器据此通知岛管理器，避免重复扣减。
- [形状更新](source/vulkan/SceneShapes.slang)用两个描述符集分别读取连杆与普通刚体。连杆读取发布缓冲区中的积分后质心姿态和输入区中的质心局部变换。两次调度共用一份形状结果、索引和错误状态，每次仍只需四个存储缓冲区。场景查询、窄相和下帧粗筛沿用现有缓存。
- [公开 API 测试](tests/vulkan/SceneArticulationRegression.h)覆盖浮动与固定基座、分支结构、固定、旋转、滑动和球关节、驱动目标变更、施力、缓存修改关节力、偏心球体射线查询及同场独立刚体。六种配置各 12 帧，包含 PGS、TGS、先后分开求解和 TGS 子步施力。另有 PGS 和 TGS 各 10 帧零自由度休眠、唤醒与冲量测试。每帧交叉检查公开接口和缓存中的加速度与速度。RTX 3070 Laptop 实测 23,880 个字段，8 个差异均发生在普通 TGS 的球关节树，原始 FP32 最大绝对差约 7.45×10⁻⁹，九位有效数字文本轨迹为 7.5×10⁻⁹。[逐字段比较](tests/vulkan/CompareTraces.py)要求所有唤醒字段和非球关节树精确相等，球关节树其他字段的绝对误差上限为 10⁻⁸，拒绝非有限数。连杆与动态刚体的响应接触另有公开场景对照。
- 本节以独立树为基准。连杆接触、自碰撞和连杆外部关节见下文。多关节体 Direct GPU 读取见上文。内部连杆对测试使用显式请求。公开场景目前每帧经主机重新打包，混合场景复用刚体求解提交和等待，尚未接入内部批次的连续帧驻留路径。需继续验证长链、关节帧运行时编辑、拓扑变化、性能和跨厂商表现。

### 公开场景中的连杆接触

[场景求解入口](source/vulkan/SceneDynamics.cpp)由同一张岛图生成普通接触和连杆接触。没有活动动态刚体时仍处理连杆与静态物体、运动学物体、同树连杆及其他树的接触。树间接触保留分区和整树冲量传播，跳过无刚体可写的速度分发与归约。存在动态刚体和连杆间的接触时，[共享调度](source/vulkan/TgsBodies.cpp)在设备端复制本帧预积分生成的刚体速度、惯量、位姿与限值，合并两类分区写入，逐轮传递冲量。普通动态接触为空时仍分配共享路由所需的状态空间。

- 摩擦缓存依次保存上帧、本帧连杆、本帧普通接触。两类接触按原管理器共用法向冲量和摩擦报告区。修改回调的接触点在 GPU 上按最终求解次序复制，其他接触由设备从原始窄相结果收集。
- 同一管理器的多个连杆接触片可能跨分区。请求力阈值通知时，在设备上把求解头按管理器归并为连续区间，[阈值内核](source/vulkan/ForceThreshold.slang)以单独的连杆编号分组。发布事件时还原完整的 `PxNodeIndex`。设备验证失败阻止场景提交结果。
- [公开回归](tests/vulkan/SceneArticulationRegression.h)覆盖 PGS、TGS、两种接触求解顺序以及 TGS 每子步施加外力。六种组合各测七个场景，每个 16 帧。场景包含根连杆滑动、连杆与刚体碰撞、刚体承载连杆、两棵树相撞、非根移动关节触地、回调修改目标速度和运动学支撑。RTX 3070 Laptop 上与未修改的 CUDA 5.9.1 对照，672 帧九位有效数字的文本轨迹逐字节相同。[检查器](tests/vulkan/CompareTraces.py)要求事件、点与锚点计数严格相同，位置、速度和冲量均为有限值，绝对误差不超过 2×10⁻⁶。
- 六向碰撞测试在同一帧向中心刚体引入六个接触。测试六棵独立树，以及五棵树和一个普通刚体。每种配置分别用 1、2 和 8 个最大分区，检查回调顺序、总动量、法向冲量、中心速度和六个末端的位姿与速度。6 种求解配置合计 108 帧，4,320 个浮点字段在本机逐项相同。连同上组 672 帧，三个进程的 780 帧记录按行统一换行符后计算 SHA-256 均为 `9c79825bfef4ce4d1ef8ba72873686de92aa06394e9529ae6236afdb2cbd9afb`。
- 排查时，同帧建立六个接触、最大分区数为 2 的 TGS 首帧，Vulkan 总法向冲量曾为 6.63916111，CUDA 为 4.63773441。每帧先建立一条静止接触再同时赋速，两边的差异消失。按上游顺序整理粗筛报告后回调顺序一致，中心速度仍反向。[分区器](source/vulkan/RigidPartition.cpp)现在复用已标记边的位图，先处理原有活动边的接触片变化，再按岛图激活顺序加入新触碰边。修正后原用例两侧总冲量均为 4.63773441，中心速度三个分量均为 0.0556223392。
- 三棵树中移除任意一侧，剩余接触可保留原来的分区编号。仅含树的场景允许空分区，继续检查累计边界、最终片数与外部冲量容量。PGS 和 TGS 两种移除顺序共 8 帧，核对移除通知、持续接触、冲量和两端速度。
- 另测两条同树移动关节的自碰撞，包含禁用自碰撞的对照组。两种约束柔度、两种过滤状态共 192 帧。无柔度时核对等质量碰撞的解析解，默认柔度时核对 SDK 首帧冲量。逐帧检查两端动量、位移和触碰事件。
- 连杆与动态刚体发生碰撞，刚体将报告阈值设为 1，同时请求阈值事件时，本机官方 CUDA PGS 返回错误 700。该组不产生可比较轨迹。Vulkan 单独运行六种配置共 96 帧，检查首帧超过阈值、次帧解除、之后没有重复通知。
- 上述公开轨迹未覆盖大型跨分区耦合、带肌腱的接触、多片网格或 SDF 连杆接触的数值一致性，也未验证跨厂商性能。多关节体 Direct GPU 的连续帧驻留仍需开发。

### 公开场景的连杆外部一维关节

- [场景关节准备](source/vulkan/SceneJoints.h)保留应用原有的 `PxConstraint` 回调以及 `PxFixedJointCreate`、`PxD6JointCreate` 入口。[LinkD6](source/vulkan/LinkD6.slang)和刚体版共用 D6 设备生成器，依照两端编号选取本帧的连杆或刚体姿态。普通回调在主机产生原始行，与 SDK 分工一致。两种来源均在 GPU 上完成响应计算、排序、求解和力回写。
- [岛图](source/vulkan/RigidPartition.cpp)给同树关节、静态关节和对应接触分开计数。静态约束按连杆编号合并，同一连杆先关节再接触。同树遍历先处理接触再处理外部关节。动态关节沿用物理分区的共享速度表，零行也保留活跃引用。每轮更新动态刚体端的 TGS 增量四元数，连杆端直接读取树内增量。
- [准备](source/vulkan/LinkJointPrep.slangh)按原始求解提示稳定排序。每个输入行预留 176 字节，放在接触行和树内索引表之后，不改变普通接触行跨度。按 [CUDA 5.9.1](source/gpusolver/src/CUDA/artiConstraintPrep2.cu)分别求两端响应，响应和不超过 `1e-12` 时跳过退化行。连杆保留世界空间雅可比和六列响应，刚体使用平方根逆惯量空间。同树冲量经共同祖先传播。
- [迭代](source/vulkan/LinkJointSolve.slangh)按实际引用数和两端最大柔度重算响应。PGS 使用刚体端初速度修正。TGS 使用运动学速度修正，按增量旋转重建锚点位移，线性偏差速度上限为每帧 1.5 个长度单位。断裂冲量阈值按上游 PGS 帧长或 TGS 步长换算。求解完成后用该关节独占的输入缓存槽返回 32 字节写回记录，校验槽号和有限值后发布。
- [D6 直接读取](source/vulkan/SceneD6Read.cpp)支持同一请求混排普通和连杆 D6。保留池编号和生命周期标记，在设备上建立双来源映射。两个来源均通过整批校验后才写用户数据。断裂当帧可读，下一帧返回零。
- [公开场景回归](tests/vulkan/SceneLinkJointRegression.h)覆盖两种求解器、两端交换、世界锚点、跨树、动态刚体、运动学目标、同树滑动连杆、力与加速度驱动、断裂、禁用与重新启用用户行、混合接触和普通刚体关节。RTX 3070 Laptop 上 80 组共 960 帧，事件和回调计数与官方 CUDA 相同。两端位置、旋转、速度最大绝对差 `2.4e-7`，冲量最大绝对差 `2.50029859e-7`，按每秒 64 帧换算的力和力矩分量最大绝对差 `1.6001911e-5`。检查器要求状态和冲量的绝对差均不超过 `2e-6`。Vulkan 另用 513 项重复、交错编号对照公开 `getForce`，涵盖同步、异步及断裂后读取。
- [多关节共用端点](tests/vulkan/SceneLinkJointRegression.h)让同一根连杆挂接 3、16、17、19 或 24 个固定关节和 D6。超过 16 个的部分进入通用分区，使用宽度 2 折叠。两种求解器各运行六帧，删除两条约束并交换类型重建，逐个对照力和力矩，额外检查活跃 D6 的重复索引批量读取。RTX 3070 Laptop 上 60 帧与官方 CUDA 对照，PGS 的九位有效数字记录完全一致，TGS 最大绝对差 `5.8e-11`。
- 原始 D6 输入排在普通回调池之后，输出独立按求解顺序紧排。准备阶段检查每个作业的反向索引、连续范围和总容量。[设备端回归](tests/vulkan/ArticulationRegression.h)使用完整 20 行输入、重复排序提示、退化行和逆序输入，在 PGS 和 TGS 下各测试两种缓冲区不足及六种设备端错误。设备端拒绝时检查整个扩展求解区哨兵，保证未产生部分行。
- 仍需验证多树高负载耦合、复杂闭环、不同尺度和质量比、各类限制与反弹、长时漂移及跨厂商行为。多关节体设备读写与计算操作见上文。

### 多关节体接触约束准备（内部）

[ArticulationContactPrep.slang](source/vulkan/ArticulationContactPrep.slang) 在设备上按接触片生成 PGS 和 TGS 扩展约束。通过 `ArticulationInertia::JointSetup::contacts` 接收刚体准备数据、连杆属性、接触片、接触点及已经关联的摩擦锚点。编号 0 为静态端，低于 `bodies` 的其余编号代表刚体或运动学端，再往后为本帧紧排的连杆。每行在原有刚体行后保存两端的空间速度增量。刚体使用平方根逆惯量空间，连杆直接读取本帧的完整六列空间响应、柔度和速度。法向、摩擦、扭转行共用这些输入。

- 先检查所有接触片的端点、点区间连续性、摩擦锚点及数值，再并行写入互不重叠的行区间。每片预留四个附加行，空片不消费求解行。错误输入设置 `BadContact`，测试逐字节检查整个接触输出区未写入。绑定前另检查缓冲区尺寸与别名。
- [CUDA 对照](tests/vulkan/ArticulationContactReference.cuh) 调用上游 `artiConstraintPrep2.cu` 的两种 `setupFinalizeExtSolverConstraintsBlock`，使用官方求出的矩阵和速度。16 批分别使用带零分量的法线和三个分量均非零的斜法线，合计覆盖 77,076 片（含空片）、300,584 个法向点、154,108 个摩擦行（含 3,732 个扭转行），包括两端交换、连杆间接触、回复与柔性接触、质量缩放、目标速度及冲量上限。本机 RTX 3070 Laptop 上 16,399,968 个有限浮点值逐项相等。切线按先求长度再求倒数的顺序归一化，B 端的线速度点积先舍入 x 乘积。其他编译器和设备需重新验证。
- 本项以已给定的接触及锚点为输入。连杆碰撞、跨帧摩擦与力回写另见公开场景测试。跨帧使用时必须为新姿态重新提供相应输入。

### 多关节体扩展接触的分区求解与连杆冲量写回（内部）

[ArticulationContactSolve.slang](source/vulkan/ArticulationContactSolve.slang) 每线程处理一片，片内按行序更新两端速度和累计冲量。PGS 逐切线求解，支持跳过摩擦和位置到速度迭代的偏置切换。TGS 使用已发布的累计运动、经过时间、二维摩擦锥和单独的扭转行。两种路径都使用完整空间响应、柔度、质量分摊、法向冲量上限和最小法向力。PGS 对 A 端输出冲量采用上游 `solveExtContactsBlock` 的缩放顺序，和 TGS 对 A 端的顺序不同。准备和求解分别编译为独立模块，都使用 Slang 经 GLSL 生成 SPIR-V。本机直接生成的求解模块缺少 `NoContraction` 标记，构建回归同时检查该标记与显式 `Fma`。摩擦锥投影保留开方和取倒数两个步骤，防止合并为逆平方根。

- 在 `ContactSetup::work` 中提供求解器空间刚体状态和每片的目标槽号。质量分摊引用数可以预置，也可由下述 GPU 阶段生成。容量通过 `contactWorkBytes` 计算。输入、逐片结果和用于查重的临时数组共用一个缓冲区。连杆端直接读 `recordOutputVelocity` 发布的速度和 TGS 位移。调用方按执行顺序录制命令，分区间若有部分速度更新，只能读取已请求的连杆。
- `recordContactIteration` 接受连续片区间。先在设备上检查端点运动与引用数。开启写回时，另检查槽所在树、是否占用和同树双端的一致性，使用 32 位原子操作检测同批冲突。检查完成后再开始写求解结果。每片输出两端速度、线冲量和角冲量，行内保留累计力，片头保留摩擦突破标志。开启写回的分区直接填充 `ImpulseSlab`，后续可由 `recordPartitionVelocities` 或 `recordExternalImpulses` 消费。异步数值错误仍需通过整批状态检查。
- [测试](tests/vulkan/ArticulationRegression.h)的前六轮固定输入运动以隔离行间和迭代间的累计冲量。前四次保留预置系数的对照，第三次开始使用速度迭代。第五次和第六次在同一次 GPU 提交内计算分摊系数并求解，第六次还合并已有刚体标记。在本机 RTX 3070 Laptop 上，462,456 片次中有 197,498 次摩擦突破，17,526,744 个有限浮点值与 CUDA 逐项相等。最后一轮使用下述刚体速度池求解后，逐槽比对 91,176 个连杆冲量槽，其中 14,076 个是同树双端。额外对照同一 Vulkan 归约器使用 CUDA 冲量时的连杆输出，并核对单次提交、分开提交、非法区间、缓冲区别名、零引用、越界槽及重复占用。

### 扩展接触的 GPU 质量分摊（内部）

在 [ContactSetup](source/vulkan/ArticulationInertia.h) 配置物理分组数 `groups` 和活动位图 `active`，按 `contactActiveBytes` 分配。此时 `contactWorkBytes` 的第四个参数传树数。分组编号来自接触片的 `slab` 字段，与保存冲量的全局槽号独立。位图以 32 位字为平面，步长为含静态和运动学槽的刚体数加树数，和 `TgsContacts` 共用布局。每个刚体和树另占 16 字节计数空间。

1. 发布速度后，每轮在各分区求解前调用 `recordContactReferences`。用单位引用数独立试算法向行，任意一行的冲量变化量绝对值大于 `1e-8` 即活跃。判定期间保持两端速度和各行累计力不变，遵循上游的偏置切换和冲量上限。
2. 检查所有片的分组编号、端点运动和输入位图尾部。清空模式从空位图开始，合并模式保留其他约束设置的位。连续分区的同一刚体或同一棵树在同一分组只计一次，静态及运动学端不计。失败时不修改共享位图、任务引用数或整树分母。
3. 设备按对象统计置位数，最小为一。把结果写入每片的两个引用数，同时更新绑定的非空树区间的冲量除数。整树归约和分区速度预览读同一数值。下轮在发布新运动后重新计算，不能沿用旧标记。

[CUDA 对照](tests/vulkan/ArticulationContactReference.cuh)直接调用 `checkExtActiveContactBlock`、`checkExtActiveContactBlockTGS` 和 `countActiveSlabs`。前六轮的 1、32、37、65 组测试覆盖 73,056 个位图字和 243,249 次活跃标记，其中 76,625 次位于编号 32 及以上的组。逐片标记、位图、端点引用数和树分母均与参考一致。

### 扩展接触的刚体速度池（内部）

[ArticulationRigid](source/vulkan/ArticulationRigid.slang) 在设备上建立刚体速度传递路径。为 `ContactSetup::pool` 传入 `RigidPool`，给 `contactWorkBytes` 的第五个参数传 `true`，每个接触片额外预留 16 字节路由空间。此模式独占传入的速度池、刚体引用表和活跃位图。工作区、路由和接触片在同一批次内必须保持有效。对外部接口和 CUDA 后端没有改动。

1. 输入为按分区排列的连续接触片和各分区的累计片数。刚体编号依次为世界、运动学刚体和动态刚体。速度池沿用 `TgsAverage` 的三个 `float4` 平面，前缀每 32 片占 192 个向量，之后是按刚体和物理组排列的归并槽与全局输出。PGS 存速度增量，TGS 存绝对速度和位移。存储的 32 列与硬件子组宽度无关。
2. 准备阶段倒序遍历分区，用原子交换连接同一刚体同一物理组的读写位置。检查重复写入、组号、运动学属性与编号范围。末端按 `ring` 选择下一个有记录的归并槽，保留增量分区器规定的浮点加法顺序。每次重新准备时重建路由。
3. 发布连杆运动后调用 `recordRigidContacts`。标记活跃组时使用全局刚体速度，每个分区求解时使用上一分区传来的速度，TGS 位移原样传递。求解器复用每片结果区暂存输入，在同一个命令缓冲区中按序传递速度并执行 [刚体平均](source/vulkan/TgsAverage.slang)。启用冲量写回时，每个连杆冲量槽在整轮内只能写一次，调用方随后消费树上的待处理冲量。使用输出前检查整批状态。

第七、八轮接续前六轮的累计力，后一轮直接使用前一轮在 GPU 上归并的刚体速度。参考端以独立的每组速度数组串联上游扩展接触函数，并调用原版 `computeAverageSolverBodyVelocity` 和 `computeAverageSolverBodyVelocityTGS`。RTX 3070 Laptop 上 64 次归并覆盖 1,632 个分区、28,930 次刚体速度传递、1,146 个末端槽，核对了中间与末端的全部速度和位移分量、归并结果与清位。八轮合计 616,608 片次，267,505 次摩擦突破，23,369,376 个浮点采样与 CUDA 相等。另检查了 97,408 个位图字和 315,219 次活跃标记，其中 98,991 次位于编号 32 及以上的组。异常测试覆盖分区内重复写入、错误运动学标志、无穷角速度、非法区间、容量与别名。

新增对照使用一个动态刚体和固定的连杆输入，验证的是速度迭代中刚体一侧的跨分区反馈。下节另测连杆双向反馈。普通刚体接触与扩展接触的共同调度见下文。连杆静态接触在内部关节遍历求解。场景测试另查跨帧摩擦、力和回调。

另做了分区顺序诊断。固定刚体端，用模式 8 至 11 的两组法向，在 5 或 12 个分区之间调用 `recordPartitionVelocities`，最后统一消费。连续重复两次得到相同结果。若每个分区后都改为整树消费并发布，最终连杆速度最大绝对差为 `1.52588e-5`，接触结果最大绝对差为 `4.88281e-4`。这是两条 Vulkan 路径的对比。下节对照上游逐分区传播时的输入和输出。

### 刚体与连杆跨分区双向反馈（内部）

给 [ArticulationInertia](source/vulkan/ArticulationInertia.h) 绑定 `RigidPool`、`ContactTask` 和整批独占的空冲量槽，准备后先发布连杆运动，再调用 `recordCoupledContacts`。同一命令缓冲区内完成以下工作。

1. 检查冲量槽为空，按全局刚体与连杆运动标记活跃组，生成引用数。整个求解轮次共用这组分母。
2. 第一分区直接读已发布的运动。后续分区将读取的本地连杆编号由 [接触着色器](source/vulkan/ArticulationContactSolve.slang) 从任务与树范围写入 `next0/next1`。一个槽可同时保存上个分区的冲量和下个分区的读取请求。读者和写者分别做所有权校验。同树双端共享一个槽，跨树双端分别占用本树的槽。
3. [连杆传播](source/vulkan/ArticulationImpulses.slang)在求解下一分区前处理有读者的树，保留跳过分区的待处理冲量。向子连杆传播速度时使用角速度叉乘位移的计算次序，保持乘法取整与融合减法顺序。刚体端继承前一分区传入的分组速度。消费旧冲量后才允许复用该槽。
4. 末分区完成后清除读取请求，将剩余冲量传播至根并归并刚体速度。此时可继续内部约束求解，或调用 `recordOutputVelocity` 更新全部连杆速度。发生错误后丢弃本批临时结果，重新准备后再运行。

[实机回归](tests/vulkan/ArticulationRegression.h)覆盖 14 批各 12 棵树、两组法向、32 或 65 个物理组、PGS 和 TGS。每批连续一次位置迭代和一次速度迭代。28 轮共 518 个分区、21,784 片次、3,626 次刚体速度传递、630 个末端槽。检查了 14,625 次活跃标记、10,953 次摩擦突破、所有刚体中间速度、末端速度、位移和连杆输出。异常测试含进入时仍有冲量、下一个分区的读取槽越界、未重新发布速度、错误恢复。此处由测试提供分区边界和任务槽。公开场景从岛图生成这些数据。

#### 跳过分区的 CUDA 对照边界

固定版本的 [artiComputeDependencies](source/gpuarticulation/src/CUDA/forwardDynamic2.cu) 把分区 r 的上行路径写到 r+1 的表内。若某棵树在 r+1 缺席，`artiPropagateImpulses2` 保留冲量。该树在后续分区重新参与时，读取的表来自紧邻的空分区。在本组输入中该表的相关字为零，遗漏了仍有冲量的连杆。这里每批只有一个 CUDA warp，排除了下文的多 warp 地址重叠。

[参考程序](tests/vulkan/ArticulationContactPropagation.cuh)对相同输入分别运行两次原版 CUDA 内核。保留第一条原始轨迹。第二次先独立核对上一有效分区所有端点至根的路径并集，仅将恢复时缺少的路径字取自上一有效分区生成的表。每批有 10 次树跨空分区恢复，涉及 16 个路径字。物理输入、质量分摊、公共祖先、冲量、求解与传播内核均保持不变。两条轨迹均写入 `TGS/65`，未覆盖原始输出。

附加校验将每棵树参与的分区按原顺序紧排，跳过对该树为空的分区，再调用一次原版 `artiComputeDependencies`。在全部 14 批中，每个有效分区的上行路径字、公共祖先和权重均与第二条轨迹使用的表一致。该校验仅用于测试，未将紧排结果送入 Vulkan。

- 在本机 RTX 3070 Laptop 上，与原始轨迹比较，首次跨空分区恢复前的 136,945 个接触采样全部相等。整段 1,100,488 个浮点采样中有 328,128 个差异，最大绝对差 `88.9352417`，另有 4 次摩擦突破判定不同。该差异尚属上游行为兼容风险，数值来自合成压力测试。
- 与补全路径的对照比较，826,632 个求解采样及 273,856 个连杆输出采样逐项相等。Vulkan 直接从尚未消费的槽构造上行路径，无需 CPU 修补或复制 CUDA 路径表。

### 普通刚体与扩展接触的统一求解（内部）

[刚体求解器](source/vulkan/TgsBodies.cpp) 与 [多关节体求解器](source/vulkan/ArticulationInertia.cpp) 现在可以共享全局速度、活跃位图和归并槽。给 `RigidPool` 设置 `mixed=true`，先准备多关节体并记录 `record`，再向 `TgsBodies::initialize` 传入同一个多关节体求解器。两套输入须有相同的刚体顺序、时间步、物理组和输出布局。接触头、原始刚体索引表与合并表各自独立。重新准备会使旧映射失效。

1. [合并着色器](source/vulkan/TgsMixed.slang) 在普通流校验后逐分区检查两类约束。每个动态刚体在同一物理组和分区只能有一个写者。随后在两类约束占用的组的并集内计算环形后继，复用普通流的所有权校验空间。每个有效组使用一个已排好归并顺序的三平面速度槽。普通流保留原批次头与行布局，扩展流无需另存每片的速度链。
2. 每轮先用全局运动初始化共享槽。普通接触和扩展接触都在分摊前标记活跃组。各分区按顺序更新刚体速度，按树处理尚未消费的连杆冲量。最终仅做一次刚体平均，再处理普通刚体的静态约束。两侧错误在初始化、迭代与最终写回前互相传递。外部使用结果前仍须检查状态。
3. [CUDA 对照](tests/vulkan/ArticulationContactReference.cuh) 在上节的 14 批输入中各加入第二个动态刚体。普通接触调用 SDK 原版激活、求解与平均函数，连杆端沿用已核对的紧排依赖表。逐组独立记录速度和每条普通行的冲量，另检查位图、位移、活跃引用数、摩擦突破与连杆输出。保留上节原始稀疏表对照及其差异。

RTX 3070 Laptop 上，28 轮共 518 个分区、237 个非零普通冲量、798 个末端槽、21,784 个扩展接触片次、10,963 次摩擦突破。832,106 个求解与速度采样、273,856 个连杆输出采样均与紧排依赖表对照相等。另有 8 组 Vulkan 调度对照，四次位置迭代和两次速度迭代的一次提交与逐轮提交结果一致，覆盖 PGS、TGS、分开或合并的内部关节遍历及子步力。负例覆盖共享表别名、跨流写冲突、过期路由与缺少配对调度。

混合测试启用 `RigidPool::generateSlots`。每棵树的每个物理组预留一个冲量槽，调用方按树数乘组数分配容量。每批新记录在准备接触头后，由 [Slang 内核](source/vulkan/ArticulationContactSolve.slang) 生成所有树区间、空槽和任务表，刚体端写无效编号，同树双端共享一个槽，跨树端各写本树的槽。首轮分摊前引用数初值为 1。该模式下的任务表和冲量槽是整帧独占的工作内存。显式 `record` 开始新批次，`recordNextFrame` 则先检查全部冲量已消费。仍可选择原有调用方指定的稀疏布局。

测试用非零字节覆盖整块任务与冲量内存，不上传预填表。14 批共核对 168 个树区间、8,148 个空槽与 10,892 条任务。容量短一个槽、组号越界或下一帧仍留有冲量都会报错。连续帧测试检查了拒绝时保存未消费的冲量和输入、显式重启后恢复正常求解。

这些测试仍使用预制普通接触行和分区边界，尚未验证普通关节与扩展接触的同轮数值。公开场景另测真实的分区、接触及力回写。两种提交方式的对比仅检验 Vulkan 调度一致性。

接入岛图时需保留 [SDK 的分流顺序](source/gpusolver/src/PxgConstraintPartition.cpp)。[上游管理器](source/gpusimulationcontroller/src/PxgBodySimManager.cpp)按连杆编号递增插入静态接触，同一连杆的新记录排在旧记录之前。同树接触按加入次序追加。[每树独立列表](source/gpusimulationcontroller/include/PxgBodySimManager.h)中，静态接触与静态关节各有 16 个专用位置，同树接触与同树关节各有 32 个。专用位置用尽后仍要进入通用分区求解，不能按专用列表长度截断。通用分区在选择空位时将同一树视作一个写者，普通和扩展流各自统计批数，按同一个分区号折叠。

[上游关节遍历](source/gpuarticulation/src/CUDA/internalConstraints2.cu)先处理可动根的静态约束，再遍历子树。对每个子连杆，静态关节先于静态接触，内部关节冲量需和外部静态冲量分别记账。选择在静态约束之后限速时，先将子连杆的静态冲量传给父连杆，利用父连杆响应重算相对速度，再求限速冲量。后续应分别核对固定根、浮动根、兄弟连杆共享父节点与分开遍历的顺序。

### 岛图到连杆接触流（内部）

[增量分区器](source/vulkan/RigidPartition.cpp)可通过构造参数 `linkContacts` 显式接收连杆接触和外部关节。保留 SDK 由主机维护岛图的分工。每个节点的占用位同时用于普通流和连杆流，整棵树视作一个写者。两种流分别记录每个原始分区内的序号，按同一宽度折叠。普通流仍按 32 条对齐，连杆流紧排。折叠后的组号写入扩展接触的 `slab`，不改变两端的顺序。专用静态表和自接触表按 SDK 的容量分流，删除时移动后续条目以保持顺序。已有的溢出条目保留通用分区，新条目可复用腾出的位置。

[接口](source/vulkan/RigidPartition.h)中，`plan` 同时输出普通计划与 `LinkPlan`。后者的 `ids` 先列通用分区，再按活跃树顺序列出同树和静态约束。`ends` 只覆盖通用分区。`jointLanes` 记录各外部关节在 `ids` 中的位置，`routeJoint` 保留原端点顺序。通过 `linkEdge` 和 `patchIndex` 找回原管理器及接触片，`route` 按节点查找连杆范围并检查局部编号。计划只在下次更新前有效。若存在连杆约束而调用方只请求普通计划，分区器会拒绝请求。

[岛图测试](tests/vulkan/IslandRegression.h)用 SDK 的真实岛图和七个管理器生成 57 个接触片，包含刚体间、刚体与树、跨树、同树、静态与运动学端点。折叠为 4 个物理组和 2 个求解轮次。检查专用位置满载和溢出、同编号逆序插入、稀疏删除、复用、非法管理器更新不发布、仅剩专用接触和全部移除。原始几何与一条普通求解行由测试构造，连杆端点和排布来自图。四种 PGS/TGS 合并及分开遍历在本机均得到 5 个通用、32 个自接触、9 个静态非零冲量，普通行冲量为 0.625。这里验证路由、求解和非零响应，未进行同一组合的独立 CUDA 数值对照。

公开场景使用该接口收集连杆接触和外部一维关节。

### 连杆接触点的固定槽位（内部）

`ContactSetup::pointStride` 为零时，接触点紧排，每片末尾必须和下一片开头相接。非零时，每片占用等长的点区间，`points` 表示所有槽位的总容量。主机在 64 位下检查容量乘积，GPU 检查每片的起点及实际点数。无效的起点、越界点数或容量乘积不匹配会被拒绝。求解只读取实际接触点，未使用的槽位可保留未初始化内容。每片仍预留四条摩擦行。槽位布局只改变行起点，不改输入中的力回写索引。

[静态与自接触测试](tests/vulkan/ArticulationRegression.h)以每片 7 个点槽重放同一组 CUDA 参考数据，先用 NaN 覆盖所有空位。对照时只换算约束行在缓冲区中的起点，保留每个有效数据项的检查。[岛图混合测试](tests/vulkan/IslandRegression.h)比较紧排数据和每片 6 个点槽，核对四种调度中的每条法向冲量、普通刚体行冲量和连杆速度输出。固定槽数由调用者选择，6 和 7 只用于上述测试。可直接提供接触片和锚点，也可选择下述设备端收集方式。

### 连杆接触的设备端收集（内部）

[ContactGather](source/vulkan/TgsPrep.cpp) 复用[刚体与网格](source/vulkan/TgsPrimitive.slang)和 [SDF](source/vulkan/TgsSDF.slang) 的收集着色器。为 `ContactSetup` 指定固定点槽和 `LinkContactReports`，在锚点区之后为每片附加 16 字节的 `LinkContactOrigin`。保留原始来源、点数与写回定位信息，接触片在不同求解阶段之间无需按来源重排。原始几何、普通网格多片记录、SDF 和调用者提供的数据可以交错。每次记录重新读取设备端报告，求解准备直接消费写入的点和材质。调用者应在拓扑或报告布局改变后更新定位信息。

为每帧在求解暂存区末尾保留 `claimBytes()`。GPU 先检查所有来源的有效位、位置、计数、唯一归属和多片完整性，随后才写入接触片和有效点。重复、缺失、来源不明、位置失效和超出缓冲区边界都会报错。两次求解间无需恢复被覆盖的点数和偏移。

[回归](tests/vulkan/LinkGatherRegression.h)把球体窄相、收集与连杆求解记录到同一命令缓冲。对照上游已验证的 55 片与 488 片 SDF 设备记录，插入三个球体接触、两片手工构造的网格报告和一片调用者提供的数据。连续两次逐字节核对所有输入头、点、空槽和力偏移。注入错误时检查输入保持不变。这里的调用者数据模拟修改后的接触，公开场景通过 `PxContactModifyCallback` 另测。

### 连杆摩擦历史与力报告（内部）

[ContactHistory](source/vulkan/ArticulationInertia.h) 接收前一帧和当前帧的缓存区间、索引数量、法向冲量与摩擦报告容量、摩擦偏移和相关距离。两段 `TgsFrictionCache` 不能重叠。输入中的历史索引数组位于锚点和可选来源表之后，按 16 字节补齐，索引相对前一帧起点。求解暂存区在接触片、行和内部范围表之后依次追加 `history->claimBytes()` 和可选的 `reports->claimBytes()`。前后帧的缓存区间由调用方在准备时指定。

[连杆摩擦着色器](source/vulkan/LinkFriction.slang) 与刚体共用[相关性匹配](source/vulkan/ContactFriction.slangh)和[力报告](source/vulkan/ContactReports.slangh)。求解前先检查几何、历史索引和写入归属，然后用本帧的刚体或连杆姿态匹配上一帧的法线与局部锚点。已断裂的锚点不再复用。处理完迭代后，`solveContactIsland` 自动发布报告，单独调度时调用 `recordContactReports`。缓存后依次存放每个接触点的法向冲量，以及每片 13 个 32 位字的摩擦报告。报告包含至多两个世界空间锚点、各自的合成摩擦向量及锚点数。SDF 还会将相应的法向冲量写回设备端原始记录。普通流和连杆流目前分别拥有各自的输出缓存。

[三帧测试](tests/vulkan/LinkGatherRegression.h) 在球体、网格、SDF 和调用者数据混排下，对照求解行核对力、摩擦方向合成、世界锚点、断裂标记及 SDF 回写。494 片用例得到 1,491 个非零法向冲量、1,140 个非零摩擦向量、19 次锚点复用。另检查缓存重叠、非法历史索引、重复法向与摩擦目标、错误旧锚点数、缓冲区不足以及拒绝时保留旧缓存。三帧使用显式切换的前后帧区间和同一几何，并人为设置一个接触的断裂状态，以验证复用与重建分支。

[混合岛图测试](tests/vulkan/IslandRegression.h) 对比按轮提交并显式回写与一次提交自动回写。对每个求解片反序指定独立的法向和摩擦输出，检查紧排和固定槽位两种布局。开启摩擦后，PGS 合并与分开遍历分别有 3 片和 2 片自接触的最终法向冲量为零。逐轮记录验证了它们之前均有非零冲量，末轮的两条切向冲量清零且断裂标记置位。两种 TGS 遍历的 32 片自接触最终都产生了非零冲量。这些测试验证内部一致性，仍需对这张混合岛图做独立的 CUDA 逐轮数值对照。

### 连杆静态接触与关节遍历（内部）

在 [多关节体求解器](source/vulkan/ArticulationInertia.h) 的 `ContactSetup` 中设置 `staticCount`。输入的末尾按全局连杆编号递增排列静态接触，同一连杆保留原顺序。每条记录的一端为连杆，另一端为世界或运动学刚体。准备阶段先并行校验整个输入，再在 GPU 上按连杆查找范围，额外占用每个连杆 16 字节。静态接触不占用动态冲量槽，不参与活跃组计数。单独的静态流无需动态工作表和速度池。

[静态遍历](source/vulkan/ArticulationStatic.slang)与[分区求解](source/vulkan/ArticulationContactSolve.slang)复用同一份[接触行方程](source/vulkan/ArticulationContactRows.slangh)。普通遍历不绑定静态表，首次出现静态接触时才创建对应管线。关节与静态接触使用同一份树内速度和冲量状态，按上节顺序处理。固定根跳过根接触，浮动根先更新速度再进入子树。PGS 使用传入的摩擦开关，TGS 保持摩擦启用。

对齐 5.9.1 的两个细节。分开遍历时，静态接触后限速使用上游 `internalConstraints2.cu` 的预览索引，从当前树自由度表的起点读投影列。正式向上传播仍从子关节偏移读。两者都按子关节偏移读时，本机压力测试最大差约 1.17。接触速度投影还按上游内核的乘加顺序显式保留乘积舍入，避免小误差跨迭代放大。

[参考程序](tests/vulkan/ArticulationReference.cu)直接调用未修改的 SDK 内部求解内核，逐轮记录每条接触行、关节行、连杆冲量和延迟项。RTX 3070 Laptop 上，10 批 84 次遍历累计 6,720 片次、26,124 条法向、13,560 条摩擦、21,154 个非零力、3,004 次摩擦突破。170,496 个准备采样和 1,731,444 个求解采样与 CUDA 一致。另在原有 8 组动态调度上加入静态接触，确认输出产生变化、静态力非零且两种提交方式结果一致。覆盖动态端误入静态表、双连杆端点、乱序、越界计数及容量不足。上述对照未覆盖静态一维关节与场景岛图接入。

### 同一多关节体的连杆自接触（内部）

接触输入依次存放通用分区、专用自接触、专用静态接触。`selfCount` 指定中段长度，中段按树编号递增，每棵树保留加入顺序。GPU 先检查端点有效、属于同一棵树且为不同连杆，再为每棵树生成 16 字节的起止范围。自接触与静态接触共用准备和接触行代码，均不占用动态分区的质量分摊和冲量槽。专用列表的容量与溢出分流由岛图层负责，当前测试直接提供已分流的数据。

[自接触着色器](source/vulkan/ArticulationSelfContacts.slang)按树并行，每棵树按序处理。利用父节点编号小于子节点的拓扑约束上行查找最近共同祖先。在闲置的遍历栈中反向标记下降路径，从根传播到共同祖先，再分别到两端。接触求解后，两条分支的冲量分别上行并更新关节延迟项，在共同祖先合并后只向根传递一次。后面的接触立即可见更新。合并遍历在内部关节求解前执行自接触，分开遍历仅在外部接触之后执行。无需固定长度的路径位图或厂商特定子组宽度。

[CUDA 对照](tests/vulkan/ArticulationReference.cu)使用 SDK 的祖先位图、批次掩码与原始自接触内核，覆盖固定根、浮动根、祖先与子孙、不同分支、重复接触和双向端点。RTX 3070 Laptop 上 10 批 84 次遍历，累计 8,064 片次、28,812 条法向、16,560 条摩擦、26,979 个非零力和 3,519 次摩擦突破。196,032 个准备采样和 1,737,132 个求解采样与 CUDA 一致。跨树、普通刚体端点、乱序、错误计数和短缓冲区会被拒绝。

[混合调度回归](tests/vulkan/ArticulationRegression.h)现有 24 组。8 组动态基准，8 组追加静态接触，8 组再加入专用自接触。逐组检查两类内部接触的非零力及连杆输出变化，一次提交与拆分提交结果一致。该组合尚无逐轮联合 CUDA 对照。公开场景另测各类接触。

### 多关节体外部冲量的整树归约

[求解器入口](source/vulkan/ArticulationInertia.cpp)的 `recordExternalImpulses` 读取同设备上的[分区冲量](source/vulkan/ArticulationData.h)。每棵树占一个连续区间，槽内最多有两个树内连杆编号，支持仅第二端点有效。槽按求解器顺序排列，不依赖硬件子组宽度。每个有效端点提供世界坐标系的负冲量，线量在前、角量在后。同树两个端点共享一份质量分摊权重。显式引用数非零时按引用数缩放，否则沿用 CUDA 最终归约的非空槽计数。

[Slang 内核](source/vulkan/ArticulationImpulses.slang)先检查连续区间、端点、数值和帧状态。整批通过后，按槽顺序累加，逆序从最大受力连杆传播到根，保留未结算的内部冲量。关节投影更新延迟项，根节点保存整树反作用。使用已有遍历栈，不增加每连杆常驻状态。消费时清空有效端点和编号，再次调用不会重复施加。上游按最大连杆数为各槽分配冲量平面，这里每个槽固定 80 字节，每棵树的区间头 16 字节。

- [CUDA 参考程序](tests/vulkan/ArticulationReference.cu)将输入展开为上游的稠密布局，直接调用固定提交的 `averageLinkImpulsesAndPropagate`，随后运行原有内部求解和速度输出内核。[Vulkan 回归](tests/vulkan/ArticulationRegression.h)将同一输入传入设备本地缓冲区，检查多批连续累加、重复消费、速度结算前后的连杆冲量、关节状态、反馈和速度平面。
- RTX 3070 Laptop 的 16 批 PGS/TGS 输入共含 38,433 个槽，其中 31,405 个非空，9,546 个含两个有效端点。覆盖 37 槽、同一连杆多次受力、固定根和自由根、仅根受力及无自由度树。16,828,740 个有限浮点值与 CUDA 逐项相等。另检查长度不足、别名、区间不连续、无效引用数、越界或重复端点和非有限输入。无效输入保留全部待消费槽。
- 这里验证的是已给定外部冲量时的整树传播。连杆外部关节的完整场景对照见上文。

### 分区间的公共祖先与速度更新

[分区接口](source/vulkan/ArticulationInertia.h)沿用上节的设备缓冲区。每个槽内的 `link0/link1` 标记已有冲量，`next0/next1` 指定下一分区要读取的连杆，空端点用 `UINT32_MAX`。主机检查缓冲区长度，GPU 检查区间、端点编号和数值。典型顺序如下。

1. 在第一个分区前调用 `recordOutputVelocity`，结清之前的延迟冲量，初始化线速度、角速度及 TGS 位移平面。
2. 分区之间调用 `recordPartitionVelocities`。把已有冲量、之前的暂存节点和下一批读取端点同时加入反向遍历。按父索引小于子索引的拓扑顺序，沿父边合并路径并统计剩余不同节点。只剩一个活动节点时就找到最低公共祖先。此时保存该节点的未结算冲量，由六列空间响应矩阵计算速度增量，再沿标记过的路径向下传播。只写请求的线速度和角速度。关节速度、积分状态和 TGS 位移保持原值。
3. 若该树在下一分区无人读取，保留待处理槽及之前的暂存冲量。根遍历状态的高位指示有跳过的槽，同时保存非空槽数。再次参与时检查数量，生产者仍须保证这些槽内的数据不被替换。末次调用 `recordExternalImpulses` 将暂存冲量与末批冲量一起传到根。提前结算速度、推进子步或执行内部约束会返回状态错误。

[Slang 实现](source/vulkan/ArticulationImpulses.slang)每棵树由一个调用负责，复用已有的五个遍历向量，无需每连杆的祖先位图、浮点原子或固定子组宽度。当前仍会扫描到最大的相关连杆编号。跨树并行度、稀疏长链负载和端到端性能仍需实测。

[实机回归](tests/vulkan/ArticulationRegression.h)在一次提交中顺序记录五个分区和两次速度导出，每步在命令缓冲区内留存快照。16 批 PGS/TGS 共检查 30,846 个端点读取，3,965 次冲量暂存在非根节点，3,954 次暂存节点变化，480 次跳过分区。另逐字节检查未请求的速度平面、TGS 位移和原始运动状态，校验非法端点、越序求解、跳过后丢失槽和错误恢复。本机 RTX 3070 Laptop 上新增 12,234,348 个有限浮点值与下述隔离对照逐项相等。公开场景已从连杆接触及外部关节产生这些冲量。

#### CUDA 分区路径表的对照边界

固定提交的 [forwardDynamic2.cu](source/gpuarticulation/src/CUDA/forwardDynamic2.cu) 中，`artiComputeDependencies` 和 `artiPropagateImpulses2` 使用 `warp + partition * blocks * words` 作为起点，每个 warp 再访问连续 `words` 个 64 位字。如果有多个 warp 且每条路径需要多个字，相邻组的地址会重叠。原始输出可随并发写入顺序变化。

- [参考程序](tests/vulkan/ArticulationReference.cu)先运行上游依赖内核，按输入端点至根的路径并集独立检查每个字。一次实测中，四批各含 3 组、每条路径 4 个字的输入各有 190 个字不符。本机的原始多组轨迹 `out/cuda/part.ref` 和隔离运行轨迹 `out/cuda/partsplit.ref` 各 374,592,832 字节，22,606 个浮点值不同，最大绝对差约 0.08584。这些差异未计入 Vulkan 与隔离结果相等的统计。
- 仅对存在地址重叠的批次拆开这两个内核的启动。每次用一个 warp 和独立的路径表位置，保留总树数、全局步长、原始求解输入及官方 CUDA 内核。重新核对全部路径字，任一错误即失败。其他批次保留多组启动。全批次的速度发布仍使用原版 `artiPropagateVelocity` 或 `artiPropagateVelocityTGS`。

### 刚体与多关节体的共享迭代

[场景入口](source/vulkan/SceneDynamics.cpp)汇总活动体的最大位置和速度迭代次数。混合场景中，[多关节体准备、帧末状态和读回](source/vulkan/SceneArticulations.cpp)与刚体使用同一命令缓冲区。两套状态都通过校验后才发布。纯多关节体场景保留独立命令缓冲区，沿用相同的迭代顺序。

[迭代循环](source/vulkan/TgsBodies.cpp)在每轮刚体接触前后调用[多关节体迭代](source/vulkan/ArticulationInertia.h)。默认顺序先处理刚体接触，随后处理肌腱、模仿关节与内部自由度约束。开启 `eSOLVE_ARTICULATION_CONTACT_LAST` 时，内部约束分成接触前和接触后两步。TGS 位置迭代在接触前按需应用外力，迭代末推进子步。PGS 在最后一次位置迭代后保存速度。两种求解器均保留配置的速度迭代次数。

- [场景回归](tests/vulkan/SceneArticulationRegression.h)的模式 120、121、122、123、125、127 加入落在静态支撑面上的动态球。球与多关节体位于互不接触的岛。对照每个后端自身对应的模式 56、57、58、59、61、63，12 帧共 24,408 个多关节体字段逐项相等。球的 936 个位姿与速度字段中有 142 个与 CUDA 不同，最大绝对差约 1.86×10⁻⁹。
- RTX 3070 Laptop 上用 LunarG API dump 分别跟踪单个模式的完整进程，和本地提交 `4ce4a4b` 的 DLL 对照。模式 59、121、127 的 `vkQueueSubmit` 和 `vkWaitForFences` 都从各 49 次降到 37 次，每帧各减少一次。纯多关节体模式 57 保持 37 次。四种模式的 `vkCmdDispatch` 数量和轨迹逐字节比较结果均未改变。计数包括初始化和求解以外的提交。
- 本组专测无接触耦合时的共享时间步和命令提交。连杆与刚体间的外部冲量交换另见公开连杆接触回归。

本机计时使用相同的公开测试客户端，关闭验证层和 API 跟踪。A 为 `4ce4a4b`，B 为共享迭代版本。按 ABBA、BAAB、BAAB、ABBA 顺序启动 16 个进程，各跑六轮模式 57、59、121、127。用 `steady_clock` 记录从 `simulate` 到 `fetchResults` 返回的墙钟时间，每进程去掉首轮，每场去掉前两帧，每版本每模式保留 400 帧。16 份输出轨迹的哈希完全一致。

| 模式 | A 中位数 µs | B 中位数 µs | A P95 µs | B P95 µs |
|---|---:|---:|---:|---:|
| 57 仅多关节体 | 901.4 | 915.4 | 1333.1 | 1366.7 |
| 59 混合，无刚体接触 | 1422.1 | 1362.7 | 1886.1 | 1959.4 |
| 121 混合，刚体接触 | 1160.8 | 1123.3 | 1565.2 | 1679.8 |
| 127 混合，分步约束与子步外力 | 1635.4 | 1566.1 | 2134.8 | 2069.2 |

三组混合场景的中位耗时降低约 3.2% 至 4.2%，模式 59 和 121 的 P95 上升。纯多关节体对照的中位耗时也波动了约 1.6%。这是小场景本机测量，包含主机工作和调度等待。尾延迟、大批量吞吐和其他设备仍需验证。

### 模仿关节

[场景适配层](source/vulkan/SceneArticulations.cpp)在现有关节数组之后追加每棵树的起点和数量，以及每个模仿关节的两个连杆、两个轴、传动比、偏移、固有频率和阻尼比。没有模仿关节时不分配这些表，也不调度额外的计算。设备端先检查全部区间，再开始写每行的响应值。缓冲区长度、根节点、跨树引用、重复自由度、锁定轴、非有限参数和非正响应均有显式错误处理。

[Slang 实现](source/vulkan/ArticulationMimic.slang)分别计算 A 与 B 的自身响应和双向交叉响应，按 [SDK 公式](source/lowleveldynamics/shared/DyCpuGpuArticulation.h#L594) 合成有效惯量倒数。每个线程负责一棵树，临时下行路径复用现有遍历区。上行时先处理下标更大的连杆，直到两个端点汇合，保留作用于共同祖先入站关节的冲量。每个阶段仍只绑定四个存储缓冲区，不使用固定宽度的子组运算。每轮按 SDK 次序读取已累积的速度增量，在摩擦、驱动和限位前施加模仿约束。分两段求解时只在前半段执行一次。位置迭代支持刚性和弹性约束，速度迭代移除位置偏置和柔顺项。

- [公开测试](tests/vulkan/SceneArticulationRegression.h)在六种求解配置中增加浮动基座的兄弟关节、固定基座的祖先和后代、同一球关节的两个轴、共享路径上的后续行、正负传动比、刚性到弹性的运行时切换。每种配置 12 帧，每帧三棵树。RTX 3070 Laptop 的 24,408 个新增字段与官方 CUDA 精确相等，包括连杆受力和加速度。未加空间肌腱的用例合计 48,288 个字段，原有的 8 个差异保持可见。弹性计算保留时间步乘刚度的中间舍入，阻尼项与该乘积的求和使用融合乘加。自身响应使用角速度叉乘位移来匹配上游的乘积舍入顺序。
- [内部测试](tests/vulkan/ArticulationRegression.h)同时启用连杆对路径区和模仿关节，在 128 连杆链上检查远距离耦合、短缓冲区拒绝、区间冲突、非法端点、锁定轴、非有限参数和出错后重新调度。
- 独立解析检查对每种求解器使用 67 棵固定基座树，每棵有质量 2 和 4 的两个滑块，传动比为 ±2，并穿插未耦合的对照树。两端的速度变化应分别为 λ/2 和 gλ/4，其中 λ = −(vA + g vB)/(1/2 + g²/4)。五帧间交替停用和唤醒每三棵树中的一棵，Vulkan 最大速度误差为 5.96×10⁻⁸。

**上游休眠差异**　[公开接口说明](include/PxArticulationReducedCoordinate.h#L563)和[仿真控制器实现](source/simulationcontroller/src/ScArticulationSim.cpp#L338)要求主动休眠清零速度。上述测试的 23 棵休眠树在唤醒后的两帧中，官方 CUDA 每种求解器均有 46 个树帧恢复了先前速度，包含未耦合的对照树。[上游控制器](source/simulationcontroller/src/ScArticulationCore.cpp#L73)此处显式标记了唤醒计数变更。测试单独报告 CUDA 恢复旧值的次数并核对其原投影，拒绝其他异常。Vulkan 严格检查零速度，两种求解器均未恢复旧值。

独立对照在唤醒后用 `applyCache(eVELOCITY)` 显式写入两个零关节速度。CUDA 两种求解器恢复旧速度的次数均降为零，Vulkan 两种路径均为零。[CUDA 更新路径](source/gpuarticulation/src/CUDA/forwardDynamic2.cu#L741)依据 `eDIRTY_VELOCITIES` 刷新关节速度。此对照只用于验证更新行为，不要求应用增加调用。

### 空间肌腱

应用仍使用 [PxArticulationSpatialTendon](include/PxArticulationTendon.h#L414) 和 `createAttachment`。场景适配层按活动树上传肌腱范围、弹簧参数、相对坐标、系数、长度、限位和拓扑。每根肌腱按实际附着点数分配空间。上游的 64 位子节点掩码拆成两个 32 位字，支持第 63 位。空间肌腱和固定肌腱共用表和调度。两类均为空时跳过输入表、暂存区和调度。

[设备端实现](source/vulkan/ArticulationTendon.slang)先检查树间分区和树内引用，再沿最高有效位优先的顺序遍历。中间附着点参与路径长度计算，每个叶子生成一对雅可比行。两个端点沿各自分支向最近公共祖先传播，在公共祖先处计算响应，随后沿两个分支返回。临时栈借用每棵树已有的遍历区，路径深度与附着点数相互独立。每个附着点另占八个 16 字节向量。不同树可并行处理，树内逆序求解叶子，将静长和限位冲量分别累积，再把增量传播给公共路径。TGS 每轮使用更新后的姿态重算长度。空间肌腱先于模仿关节求解，分离的接触后阶段不重复施加冲量。

在 RTX 3070 Laptop 上验证了下列行为。

- [公开场景](tests/vulkan/SceneArticulationRegression.h)覆盖 PGS、TGS、接触顺序切换、每子步外力、分支、固定与浮动基座、模仿关节叠加，以及运行中修改偏移、弹簧、阻尼、系数、附着点、静长和上下限。12 种配置各跑 12 帧，每帧三棵树。新增 48,168 个字段中有 1,681 个与固定提交的 CUDA 结果不同。按 FP32 还原后，最大绝对差约 3.815×10⁻⁶，出现在关节力。关节坐标最大差约 3.73×10⁻⁹，连杆姿态最大分量差约 1.20×10⁻⁷。[比较脚本](tests/vulkan/CompareTraces.py)保留既有测试的判据，对空间肌腱分别检查休眠、关节量、姿态、速度、加速度和受力。固定在父连杆上的直接连接用例全部字段相等。浮动基座叠加模仿关节及部分球关节用例仍需定位余差。
- 独立标量测试在一个固定基座上连接三个质量为 2 的滑块，分别检查上限、下限和零长度段。按一轮位置和一轮速度迭代计算弹簧响应。两种求解器在两个后端的位置、速度最大绝对误差均小于 3.90×10⁻⁸。
- [内部测试](tests/vulkan/ArticulationRegression.h)在保留连杆对请求的情况下，让 64 个附着点跨越 128 连杆链。覆盖短缓冲区、分区重叠、环、断链、非法父节点、跨树引用、非有限参数以及恢复后的非零弹簧和限位冲量。
- 计算方向时需保留距离开方的 FP32 舍入，再对距离求倒数。直接折叠成倒平方根可能使固定关节两端几乎相消的响应改变符号，进而改变弹簧启用条件。测试同时检查传入关节力，避免只看位姿时漏掉此问题。

上述验证范围为无外部求解边的多关节体。仍需跨厂商实机、长时间漂移、吞吐量和带接触的联合求解验证。

### 固定肌腱

[场景适配](source/vulkan/SceneArticulations.cpp)沿用 `createFixedTendon`、`createTendonJoint` 和公开参数更新接口。输入按树内空间肌腱、固定肌腱顺序排列，共用 32 字节肌腱记录和 48 字节节点记录。根节点保存全局静长和上下限，子节点保存作用轴、长度系数和独立的响应系数。有效拓扑遵循 [SDK 对父子连杆的要求](source/physx/src/NpArticulationTendon.cpp#L723)。根节点的名义系数不参与求和，与[官方示例](snippets/snippetfixedtendon/SnippetFixedTendon.cpp#L97)一致。

[Slang 求解器](source/vulkan/ArticulationFixedTendon.slangh)在设备端为每个非根节点构造约束行。每轮从肌腱根的实时速度开始，按最高有效位优先遍历，累计各自由度的加权位置和相对速度。PGS 在速度阶段使用帧初关节坐标，TGS 使用子步更新值。整条肌腱的静长误差、越限量和速度除以非根节点数，每行再使用自己的响应、弹簧和响应系数。按编号逆序传播时，子树冲量计入传入关节力，本关节所施的内部冲量仅进入延迟速度更新。肌腱根以下的临时速度和冲量借用已有遍历区。肌腱根不必等于多关节体根，冲量继续沿祖先传播。固定肌腱在模仿关节之前求解。

RTX 3070 Laptop 上的验证覆盖以下范围。

- [公开场景](tests/vulkan/SceneArticulationRegression.h)增加 24 种配置，包括分支、浮动和固定基座、多个重叠肌腱、非根起点、球关节轴、负系数、非倒数响应比例、运行时改参，以及空间肌腱和模仿关节共同作用。新增 96,336 个数值中 10,257 个与 CUDA 有差异，按 FP32 还原后最大绝对差约 7.63×10⁻⁶，关节坐标最大差约 7.46×10⁻⁹。休眠状态和未叠加模仿关节的固定基座用例逐字段一致。既有空间肌腱和模仿关节的判据不变。所有公开多关节体用例合计 192,792 个字段。
- 独立标量递推检查 67 棵固定基座树，质量为 2 和 4 的两个滑块按 2 和 −1 累计坐标，响应分别乘 0.5 和 −1.5。交替设置正负偏移，穿插无肌腱对照树。每棵树每帧对照两轮迭代后的位置和速度，持续 256 帧。两后端相对双精度计算的最大绝对误差均为 PGS 6.46×10⁻⁷、TGS 7.40×10⁻⁷。
- [内部回归](tests/vulkan/ArticulationRegression.h)将 64 节点固定肌腱放在 128 连杆链的后半段。检查非法类型、非直接子节点、越界或非整数轴、锁定轴、非有限响应系数，以及出错后重新调度和非零冲量。两类肌腱均不依赖设备端 64 位整数或固定子组宽度。
- 上述肌腱测试尚未叠加连杆接触。混合耦合场景的数值余差、跨厂商实测与性能仍需跟进。

### 帧末关节索引的 CUDA 对照边界

固定提交中的 [`computeAndEnforceJointPositions`](source/gpuarticulation/src/CUDA/forwardDynamic2.cu#L2427) 将 [32 位 `mJointOffset`](source/gpusimulationcontroller/include/PxgArticulationBlockData.h) 读入 `PxU8`。该分支在 TGS 帧末的 `updateBodiesLaunch1T(..., false)` 中执行。子步的 `propagateLink` 使用 32 位偏移。

在 RTX 3070 Laptop 上单独链接原始 `forwardDynamic2.cu.obj`，以一个 `dim3(32,4)` 线程块调用帧末内核。每次仅一棵固定基座的星形树，所有子节点为三自由度球关节，局部轴依次为 X、Y、Z。全部关节坐标、速度和加速度从零开始，清空待更新标记，关闭逐子步施力。相对帧与累计姿态均设为单位旋转，只有最后一根连杆的累计旋转为 `(0.5,0.5,0.5,0.5)`。读取扁平关节坐标数组，以下非零分量均为 1.2091995 弧度。

| 连杆数 | 自由度数 | 末关节应占槽位（从零起） | CUDA 实际非零槽位 |
| ---: | ---: | --- | --- |
| 86 | 255 | 252–254 | 252–254 |
| 87 | 258 | 255–257 | 255–257 |
| 88 | 261 | 258–260 | 2–4 |
| 89 | 264 | 261–263 | 5–7 |

以上观测针对独立内核，尚未验证上层场景对相同配置的处理。Vulkan 全程使用 32 位索引。TGS 帧末回归对超过 256 个自由度的树额外执行一次独立对照。保留每对父子连杆的最终旋转、相对旋转、局部轴和关节坐标，逐关节用零偏移运行未修改的 CUDA 帧末内核，按原始完整索引收集结果。每帧只有关节坐标采用这条独立对照，其他字段使用整树内核输出。原始坐标另存后，参考驱动在进入下一帧前将完整索引的坐标写回 CUDA 分块和扁平关节数组，因此这部分跨帧参考轨迹含显式修正。

六批八帧中，原始 CUDA 与独立重放累计有 2,538 个坐标不同，均位于截断前的关节区间或截断后的写入区间。测试要求两侧各槽均与完整索引的对照相符，并拒绝区间外任何差异。这里验证的是原始 CUDA 的索引问题和所选修复，仍需真实场景和独立物理量验证。

## 仍需持续解决

1. 粗筛当前按容量重排并重建树，提交后等待专用 fence。需要测量不同活跃率和密度，推进增量更新、异步执行、设备内结果消费、容量分页、聚合体和设备端有序报告，处理上游高层管理器的重试语义。
2. 继续沿 TGS 和 PGS 实际数据流接通刚体准备、接触生成与缓存、碰撞分桶、约束分区和求解、积分、睡眠、回调和设备驻留读写。保留标量精度、迭代数、摩擦与恢复规则及容量设置。
3. 扩展连杆外部一维关节的闭环、高负载分区、驱动与限制回归。跟踪动态、静态和同树约束在设备端的各行响应和长时间数值误差。
4. 分别追踪关节与多关节体、网格、高度场、SDF、CCD、PBD、FEM、附件、互相耦合、等值面及 Direct GPU API 的实现与测试。每项区分原有 CPU 责任和新增回退。没有通过对照的模块持续列为未完成。
5. 加入非 NVIDIA 硬件、无 CUDA 环境、Linux 和多构建配置验证。记录运行时 GPU 计时、内存、读回、错误及既有示例接入差异。仅在上述目标及生产使用要求均满足后才能完成持续目标。
