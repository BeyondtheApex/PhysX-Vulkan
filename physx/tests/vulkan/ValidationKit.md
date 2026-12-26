# PhysX 5.9.1 Vulkan 离线 GPU 回归

目标机需要 Windows x64、Microsoft Visual C++ x64 运行库、Python 3.10 或更新版本、Vulkan 1.2 硬件驱动和 Khronos 验证层。可通过 Vulkan SDK 安装验证层。解压到可写目录。无需 CUDA、MSVC 编译器、Slang 或 Python 第三方包。

请先通过可信渠道核对整个 zip 的 SHA-256。包内清单用于发现损坏，无法认证发布者。只运行可信来源的程序。

```powershell
python -I Validate.py --verify-only
python -I Validate.py
```

默认优先选择独显，并测试应用直接调用 `PxPhysics::createScene` 的隐式上下文路径。多显卡机器可通过 `vulkaninfo --summary` 查看枚举顺序，然后额外运行 `python -I Validate.py --device 1` 等命令。显式索引从 0 开始。指定设备时，独立场景上下文也在该卡上创建。找不到硬件时测试失败。

每次运行创建独立的 `results-*` 目录。查看 `result.json` 中各个 GPU 进程的 GPU 名称、UUID、厂商、设备和驱动版本，及各步骤的退出码、校验标记和耗时。UUID 是硬件标识，分享日志时请考虑隐私。程序不上传数据。每项测试在退出后写出日志并核对内容，检查末尾换行和必要的完成记录。`missing_output` 非空即失败，即使程序返回零。保留 `array_converter.log`、`bp.log`、`compare.log`、`resources.log`、`particles.log`、`particle_client.log` 和 `tgs.log` 以定位差异。单个进程超过 30 分钟计为失败。

`bp.exe` 要求 `Public FEM shapes` 检查网格持有、17 次材料替换、面材质读取及引用释放。Vulkan 通用查询必须与专用接口返回同一对象。`Public FEM materials` 检查 257 个体积材料、257 个表面材料、两个 GPU 场景的更新和释放。另由 `particles.exe` 的 `FEM scene materials` 检查两场景的独立取值，使用更新后的体积材料驱动后续烘焙网格对照。另要求 `Public Vulkan volume` 检查设备数组、16 种掩码、独占挂接、错误 API 及父网格先释放后的子对象存活。`Public Vulkan volume scene` 覆盖 8 帧 TGS、自碰撞开关切换、材料替换与单独上传速度。

`bp.exe` 通过标准 SDK 接口测试 257 个 PBD 材料的创建、枚举、属性修改、引用计数、释放和重建，并让两个 GPU 场景在不同时间处理变更。另测 Vulkan 普通及弥散粒子缓冲区的设备传输、上下文寿命、主动释放和 SDK 关闭时的内存释放通知。该测试未创建公开粒子系统。

`particle_client.exe` 用公开的粒子系统、场景和缓冲区接口，在 PGS 和 TGS 下分别运行自由运动、成对自碰撞、稀疏及高密度流体。每场 1,024 个粒子，固体运行 8 帧，流体运行 32 帧。每帧读回位置、逆质量、速度和相位。另有 PGS 和 TGS 的五帧回调测试，活跃数依次为 1,024、1,024、0、64、64。回调检查上一帧、求解后和回写后的粒子状态、双向映射与实际邻居。弥散测试各用 14 帧验证喷雾、局部和完整平流，包含生成和存活压缩。弥散记录整体排序以排除 CUDA 并行追加顺序的影响，位置、寿命、速度和重复数全部保留。主粒子保持原序。`particle-scene-v4.trace` 必须与原版 CUDA 参考文件逐字节一致。若出现差异，`result.json` 中的 `first_particle_difference` 会标出求解器、场景、帧号、粒子索引、字段和两边的原始字。帧号从 1 开始，粒子索引从 0 开始。

格式 29 包含 `volume-voxel-v1.ref`。要求 `Volume voxel` 检查五、六四面体单元的有序分区与共享顶点的 Jacobi 分区。PGS、TGS 各六轮，合计 900,936 个有限分量，绝对误差上限 `1e-5`。另测 30 次设备故障和恢复。

格式 29 的 `volume-v2.ref` 要求 `Volume cooked` 跑完 24 组共 768 帧。模式 0 至 7 使用直接四面体网格和五四面体体素，8 至 15 使用两种分辨率的六四面体体素，16 至 23 再复制最后一个体素两次，触发第九分区的 Jacobi 共享顶点更新。`Volume initialization` 通过 Vulkan 公开对象、烘焙网格与扩展库生成初值，释放父网格后对照原版 29,408 个初始分量。后续分别走内部调度和公开 `PxScene::simulate/fetchResults`。比较 925,696 个位置、速度和碰撞网格分量，绝对误差上限 `1e-5`。另检查 `Volume streams` 的 24 次设备端故障回滚、网格独立拆装和 15,360 个静止状态原始字。静止状态仅要求字节保真，不计入求解对照。公开场景另要求 `Volume public scenes` 通过 `volume-reports-v1.ref` 记录的 6,144 项边界、唤醒计时和睡眠标志，还要检查移除重加及两种释放顺序。

格式 209 加入`volume_sdk_broad_phase.exe` 和 `volume-sdk-broad-phase-v1.ref`。独立核对混合宽相场景的体积碰撞顶点、报告边界与膨胀量。保留 SDK 宽相原始差异。

格式 208 加入`particle_broad_phase.exe` 和 `particle-broad-phase-v1.ref`。四种 SDK 宽相拒绝粒子入场及 eGPU 复用重插。保留原版 TGS 活动索引差异。

格式 207 加入`articulation_events.exe` 和 `articulation-events-v1.ref`。覆盖异步位置及速度写入、八种关节计算和依赖读。另核对四轮延迟发布和事务失败。

格式 206 加入Vulkan 求解后回调。PGS 和 TGS 各在混合场景验证两种回调的设备数据、独立注销、仿真中变更拒绝和旧 CUDA 注册拒绝。

格式 205 加入驻留树的异步运动学传播。articulation_submit 的四轮提交覆盖非法选择、依赖读、在途修改、解绑重用与销毁。

格式 204 加入 `fem_driver_every.exe` 和 `fem-every-v1.ref`。同一动态附件在 TGS 中启用每轮施力，核对网格与刚体动量变化。

格式 203 加入 `fem_driver_stretch.exe` 和 `fem-driver-stretch-v1.ref`。动态附件拉伸与压缩，核对两种刚度、位移和速度。

格式 202 加入 `fem_driver_shape.exe` 和 `fem-driver-shape-v1.ref`。刚体增加远离布料的球形状，核对休眠时间与反力。

格式 201 加入 `fem_driver_sleep.exe` 和 `fem-driver-sleep-v1.ref`。无形状刚体附件休眠与八类运行时修改。原版差异及逐体标志控制见 FemDriverDiagnostic.zh-CN.md。

格式 200 加入粒子回调注册保护。Vulkan 专项检查两种预测路径中对回调和缓冲区的非法修改、CUDA 回调拒绝和现有原生回调保留。无需原版参考。

格式 199 加入 `broad_phase_selection.exe` 和 `broad-phase-selection-v1.ref`。显式 Vulkan 动力学搭配 SAP、MBP、ABP、PABP、GPU 宽相，覆盖球盒、两种求解器、移除重插和接触通知，逐帧核对设备读取的线速度与角速度。

格式 198 加入驻留关节树的异步科氏力和离心力补偿，要求 articulation_submit.exe 完成三轮校验及速度发布。参考不变。

格式 197 加入 `fem_filter_lifetime.exe` 和 `fem-filter-lifetime-v1.ref`。布料与动态和静态刚体的过滤生命周期。核对 eKILL、eSUPPRESS、唤醒、分离、重置及重用。

格式 196 加入 `particle_buffer_peer.exe` 和 `particle-buffer-peer-v1.ref`。验证跨系统回调查询本轮偏移的时点、其他线程看到的已提交值和预测拒绝后重试。particle_buffer_peer_reject.exe 复用参考并要求四次拒绝均保留提交前的偏移。

格式 195 加入 `particle_buffer_callback.exe` 和 `particle-buffer-callback-v1.ref`。在粒子缓冲增减、重排和弥散缓冲混排后验证回调的展平偏移及读写位置。particle_buffer_callback_reject.exe 复用参考并要求四次拒绝均保留提交前的偏移。

格式 194 加入 `direct_ccd_lifetime.exe` 和 `direct-ccd-lifetime-v1.ref`。推测 CCD 关闭、同树连杆开关、运动学切回、休眠和变步长。异步 direct_ccd_lifetime_queued.exe 共用此参考。

格式 193 加入 `direct_ccd.exe` 和 `direct-ccd-v1.ref`。推测 CCD 线速度、角速度、连杆、混合标记。异步 direct_ccd_queued.exe 复用同一官方参考。

格式 192 加入 `fem_transition_self.exe` 和 `fem-transition-self-v1.ref`。自碰撞布料在邻居注册切换时的自适应边界。

格式 191 加入 `fem_transition_sleep.exe` 和 `fem-transition-sleep-v1.ref`。布料和体积分组成员改变时的睡眠和包围盒状态。

格式 190 加入 `volume_particle_ring.exe` 和 `volume-particle-ring-v1.ref`。环形多四面体接触，28 种模式，另测 12 行恰满与 4 行溢出恢复。

格式 189 加入 direct_shape.exe 和 direct_shape_queued.exe，复用原版 direct-shape-v1.ref。局部姿态与 Direct 命令使用不同顺序，另测重新挂接、重置过滤及 8 组预置控制。原版运动差异仍计失败。

格式 188 加入 volume_particle_multitet.exe 与 volume-particle-multitet-v1.ref，共面双四面体与多粒子碰撞，24 个模式。--capacity 检查 6 行容量与 2 行溢出后的逐位恢复。

格式 187 将五个刚体 _queued 客户端扩到位姿。articulation_submit 另测三轮交错位姿写读、形状和节点编号复用、下一步真实碰撞与场景释放。FemActivity.py 可按 FEM 明细表和参考目录汇总原版唤醒计时与睡眠状态。

格式 186 加入 scene.trace.direct。bp.exe 在普通场景之外再跑设备持有运动的刚体读写、D6、接触及 SDF。CompareTraces.py --resident 指定这份文件，使用原始 scene.trace 中相同记录和门限。

格式 185 加入五个刚体 _queued 客户端，非位姿命令走异步，复用相同 CUDA 轨迹。补三轮各八个读写交错作业，含在途切换为运动学、非法选择与场景释放。

格式 184 加入其余五种关节写及三组 _queued 驻留、接触和质量坐标系测试。沿用同名原版参考，验证独立传播、批量拒绝与重绑。

格式 183 同时加入三个关节 _queued 客户端，复用原版状态、矩阵及属性参考，9 种设备写覆盖 36896 分量。articulation_submit 必须完成三轮各八个命令，覆盖延迟生产者、整批拒绝与场景销毁。

格式 183 加入 `fem_late_sleep.exe` 和 `fem-late-sleep-v1.ref`。孤立休眠表面和体积遇到新刚体。

格式 182 加入 `particle_boundary.exe` 和 `particle-boundary-v1.ref`。混合静态地形和盒边界密度。

格式 181 加入 `fem_detached_sleep.exe` 和 `fem-detached-sleep-v1.ref`。脱离场景的休眠附件释放。

格式 180 加入 particle_diffuse_order，混合凸包、BV32 与盒的弥散接触顺序。

格式 179 加入 surface_particle_sleep，粒子撞醒布料与过滤。

格式 178 加入 fem_anchor_sleep，休眠时更新和移除附件。

格式 177 增加 10 个以 `_device.exe` 结尾的 Vulkan 客户端，全部复用相同名称去掉后缀后所对应的原版 Direct GPU 参考。场景使用 `eENABLE_DIRECT_GPU_API`，保留之前未开启此标志的 Vulkan 对照。覆盖重绑、主机目标、速度和载荷、质心、矩阵、驱动、关节树增删和碰撞。另在 `surface_particle_many` 加入四轮设备状态失败恢复和 Direct 接触报告校验。两种接入方式见 [Direct 模式](DirectMode.zh-CN.md)。

格式 176 加入 `articulation_tendon_array.exe` 和 `articulation-tendon-array-v1.ref`。双腱子数据重写。用关节运动独立验证写入端，保留 CUDA 第 8 至 11 模式真实差异。

格式 175 加入 `fem_sleep.exe` 和 `fem-sleep-v1.ref`。40 场景各 16 帧。包含布料和体积休眠、受撞唤醒、邻居和包围盒过滤回调。生产轨迹之外可用 FemSleep.py 检查冻结、重力和过滤时序。

格式 174 加入 `articulation_drive_motion.exe` 和 `articulation-drive-motion-v1.ref`。检查 PGS、TGS 关节驱动的连续自由运动和逐帧传递。

格式 173 加入 `articulation_residence_contact.exe` 和 `articulation-residence-contact-v1.ref`。关节更新后验证子球和静态球接触。PGS、TGS、基座固定或浮动各有显式、隐式更新。

格式 172 加入 `particle_diffuse_terrain.exe` 和 `particle-diffuse-terrain-v1.ref`。验证静态三角、静态及运动学高度场和盒。运动学高度场不产生弥散粒子投影，主粒子和用户传入的底层列表维持原有语义。

格式 171 加入 `particle_diffuse_prior.exe` 和 `particle-diffuse-prior-v1.ref`。扩展弥散粒子跨帧接触。区分已有配对与新增配对，保留 18 种原有轨迹和 4 种延迟插入凸包的轨迹。

格式 170 加入 `articulation_residence.exe` 和 `articulation-residence-v1.ref`。关节树移除、重排和索引复用。PGS 和 TGS 分别覆盖固定或浮动基座，有腱或无腱。错索引与重复写入不能改变已提交状态。

格式 169 加入 `particle_diffuse_contacts.exe` 和 `particle-diffuse-contacts-v1.ref`。PGS 和 TGS 对照弥散粒子 0 至 16 个接触及异种几何的求解次序。保留完整列表，校验原版投影上限和超额报告。

格式 168 加入 `fem_batch_attachments.exe` 和 `fem-batch-attachments-v1.ref`。包含 FEM 刚体附件先创建再批量插入的原始 CUDA 对照和独立控制，原版差异退出 2，控制异常退出 1。

格式 167 加入 `particle_joint_modify.exe` 和 `particle-joint-modify-v1.ref`。PGS 和 TGS 分别验证粒子与动态球及关节根连杆的接触修改过滤。包括仅过滤一侧、全抑制、未安装回调和普通响应。

格式 166 加入 `articulation_matrices.exe` 和 `articulation-matrices-v1.ref`。覆盖关节矩阵和驱动的 32 种组合。另加入 `particle_callback_fem_retry.exe`，只在 Vulkan 连续注入两次混合求解接触容量不足，恢复后复用 `particle-callback-chain-v1.ref` 核对完整回调历史。

格式 165 加入 `surface_particle_routing_grid.exe` 和 `surface-particle-routing-grid-v1.ref`。两个 512 粒子系统和布料覆盖跨重复哈希桶的查询范围。

格式 164 加入 `surface_particle_link_grid.exe` 和 `surface-particle-link-grid-v1.ref`。异序非二次幂网格的主粒子、布料和关节连杆。

格式 163 加入 `particle_callback_grid.exe` 和 `particle-callback-grid-v1.ref`。24×40×56 粒子网格，跨掩码边界检查回调、排序、邻居和各向异性。

格式 162 加入 `articulation_state.exe` 和 `articulation-state-v1.ref`。固定基座切换前后的矩阵列数，定长和空间腱的属性、子项及多步运动。

格式 161 加入 `articulation_gravity.exe` 和 `articulation-gravity-v1.ref`。关节树在步间改变重力或禁用重力，Direct 补偿沿用上次已上传重力。

格式 160 加入 `articulation_joint_limits.exe` 和 `articulation-joint-limits-v1.ref`。32 组关节速度上限、轴与 Direct 科氏力和离心力补偿，检查下一次上传前后的读数。

格式 159 加入 `articulation_joint_frames.exe` 和 `articulation-joint-frames-v1.ref`。32 组独立编辑关节的父端和子端姿态，含 Direct 运动学更新及下一次上传。

格式 158 加入 `articulation_mass_frames.exe` 和 `articulation-mass-frames-v1.ref`。64 组关节树质心局部姿态、属性延迟上传、Direct 写入与重新入场。

格式 157 加入 `volume_sdf_mirror.exe` 和 `volume-sdf-mirror-v1.ref`。40 个模式覆盖四面体、镜像、逐元素过滤、运动学和动态 SDF，用原始 CUDA 对照并检查未屏蔽顶点的运动方向。

格式 156 加入 `scene_lifecycle.exe` 和 `scene-lifecycle-v1.ref`。18 组刚体和 D6 生命周期、场景迁移和失效索引。

格式 155 加入 `particle_callback_change.exe` 和 `particle-callback-change-v1.ref`。粒子回调切换自碰撞和重入的原版比较，独立修正对照见 ParticleCallbackDiagnostic.zh-CN.md。

格式 154 加入 `particle_callback_chain.exe` 和 `particle-callback-chain-v1.ref`。两种求解器逐帧比较 14 组回调、写速度、相位、重排、平滑和各向异性。`particle_callback_retry.exe` 复用同一原版参考，额外检查回调解绑和迟注册、预测被拒绝两次、扩容后重新提交。另有 `particle_callback_failure.exe` 复用此参考，在正常七帧后注入非法相位，要求求解派发后报告状态 4，随后场景拒绝继续且不调用回调。

格式 153 加入 `contact_mask.exe` 和 `contact-mask-v1.ref`。两种求解器切换离散与 CCD 检测标志，分别改变过滤数据、重插和重建管理器，检查 Direct 接触流。

格式 152 加入 `particle_phase_switch.exe` 和 `particle-phase-switch-v1.ref`。八组多缓冲活动数和运行中禁用自碰撞。保留 CUDA 原版 1457 项超差。详见 [独立诊断](ParticlePhaseDiagnostic.zh-CN.md)。

格式 151 加入 `particle_phases.exe` 和 `particle-phases-v1.ref`。四十组多系统、相位、材料编辑、质量、粒子黏附、禁用与恢复。

格式 150 加入 `particle_joint_child.exe` 和 `particle-joint-child-v1.ref`。10 组子连杆直接接触。原版存在传播差异，独立控制见 [传播诊断](ParticleJointDiagnostic.zh-CN.md)。

格式 149 加入 `particle_joint_feedback.exe` 和 `particle-joint-feedback-v1.ref`。27 组粒子、刚体与关节树耦合，覆盖 TGS 速度迭代与跨分区冲量传播。

格式 148 加入 `direct_mass_frame.exe` 和 `direct-mass-frame-v1.ref`。24 个模式核对连续编辑质心局部旋转、Direct 位姿、单独力矩、回滚与原点迁移。

格式 147 加入 `particle_mixed_overflow.exe` 和 `particle-mixed-overflow-v1.ref`。12 个静态槽已占满时同时接入 SDF 与高度场，保留原版失败及独立计数和溢出对照。详见 [粒子地形诊断](ParticleTerrain.zh-CN.md)。

格式 146 加入 `surface_particle_routing.exe` 和 `surface-particle-routing-v1.ref`。两个独立粒子系统包含相同编号的粒子，每系统 512 个。8 组逐帧核对过滤、禁用及恢复后的接触响应，并检测跨系统误写。

格式 145 加入 `particle_terrain_stress.exe` 和 `particle-terrain-stress-v1.ref`。30 组动态 SDF 场景，每组 8 帧，129 至 4097 粒子。逐帧核对粒子及刚体状态。另对地形移除重入和连续运行做逐位比较。

格式 144 加入 `link_contact_host.exe` 和 `link-contact-host-v1.ref`。相同关节连杆修改回调的普通 GPU 主机回写控制，单列结果，不能替代 Direct 参考。

格式 143 加入 `link_contact_access.exe` 和 `link-contact-access-v1.ref`。关节连杆接触的岛节点、连杆编号、对象身份、最大冲量、分离和连杆位姿。保留原版 Direct 未回写导致的回调差异。

格式 142 加入 `particle_terrain_motion.exe` 和 `particle-terrain-motion-v1.ref`。80 个模式的动态 SDF 线角反馈、运动学网格及高度场、过滤切换、多粒子短区间和扫描分组。

格式 141 加入 `articulation_properties.exe` 和 `articulation-properties-v1.ref`。关节体根和子链的质量、惯量编辑，覆盖设备读写、同步和异步计算、移除重入。

格式 140 加入 `direct_kinematic_loads.exe` 和 `direct-kinematic-loads-v1.ref`。逐通道施力与施加力矩，含运动学切换、延迟上传的质量和转动惯量、睡眠、重用和回滚。

格式 139 加入 `sparse_capacity.exe` 和 `sparse-capacity-v1.ref`。在默认 512 个 32³ 子网格上按 512、8、504、512 块缩放并翻转输入顺序，另含 PGS、TGS 回调。

格式 138 加入 `particle_mixed_quad.exe` 和 `particle-mixed-quad-v1.ref`。混合双三角网格与 SDF 的原版对照。

格式 137 加入 `particle_mixed_field.exe` 和 `particle-mixed-field-v1.ref`。混合高度场与 SDF。原版单向计数覆盖导致的差异仍判失败，见[独立诊断](ParticleTerrain.zh-CN.md)。

格式 136 加入 `particle_terrain.exe` 和 `particle-terrain-v1.ref`。129 粒子的可变高度场、旋转网格、饱和后 SDF 接触及重入。`particle_terrain_rebind.exe` 复用原始连续轨迹。

格式 135 加入 `direct_kinematic_target.exe` 和 `direct-kinematic-target-v1.ref`。混用主机运动学目标和 Direct 速度编辑，保留原版 Direct 模式忽略目标造成的差异。

格式 134 加入 `direct_kinematic_rebind_case.exe` 和 `direct-kinematic-rebind-case-v1.ref`。同一运动学刚体移除再加入，跟踪 CUDA Direct 未回写主机位姿与 Vulkan 常规位姿的差异。

格式 133 加入 `direct_kinematic.exe` 和 `direct-kinematic-v1.ref`。对运动学体单独写入线角速度，含切换、接触、回收、部分覆盖和错误事务回滚。

格式 132 加入 `convex_core_heightfield_relief.exe` 和 `convex-core-heightfield-relief-v1.ref`。凸核对负高度斜面背面、起伏交替网格与独立三角孔洞的双求解器接触。

格式 131 加入 `rigid_pair_flags.exe` 和 `rigid-pair-flags-v1.ref`。运行中切换检测、求解和通知标志，逐帧比对刚体速度、接触点、进入、持续和离开。

格式 130 加入 `fem_trigger.exe` 和 `fem-trigger-v1.ref`。24 模式，静态与动态触发器移入、移出、重入，验证布料、刚体和过滤。SDK 对四面体没有触发器重叠测试。

格式 129 加入 `fem_coupled_flags.exe` 和 `fem-coupled-flags-v1.ref`。五类 FEM 与粒子组合的 12 种标志，双求解器首帧响应和三帧状态，保留体积与布料、体积与粒子原始差异。

格式 128 加入 `fem_pair_flags.exe` 和 `fem-pair-flags-v1.ref`。体积和布料对静态、动态刚体的 12 种配对标志，检查双求解器的接触响应和回调。

格式 127 加入 `convex_core_heightfield_mixed.exe` 和 `convex-core-heightfield-mixed-v1.ref`。混合网格、高度场和 SDF 任务，同时校验接触计数和动力学。

格式 126 加入 `convex_core_heightfield.exe` 和 `convex-core-heightfield-v1.ref`。高度场和六类凸核的静态几何、回调和刚体动力学，原 SDK 由 Gu 标量路径计算。

格式 125 加入 `surface_core_filter.exe` 和 `surface-core-filter-v1.ref`。过滤单三角，检查移出与再入之间掩码有效，动态刚体无反力。

格式 124 加入 `volume_core_filter.exe` 和 `volume-core-filter-v1.ref`。过滤四面体 0，验证无力矩及局部形变消失，同时与官方原始结果比对，差异仍失败。

格式 123 加入 `volume_core_deep.exe` 和 `volume-core-deep-v1.ref`。六种凸核深入四面体原始几何，独立检查首帧反力和角速度。

格式 122 加入 `volume_core.exe` 和 `volume-core-v1.ref`。凸核对四面体网格，六种形状、静态及动态刚体、两种求解器，包含每帧形变和刚体反馈。

格式 121 加入 `surface_core_grid.exe` 和 `surface-core-grid-v1.ref`。32 个布料三角形与球、盒和凸核的复合形状，双求解器、移出及重入。

格式 120 加入 `surface_core.exe` 和 `surface-core-v1.ref`。六类凸核对布料，支持静态及双向动态响应，覆盖固定粒子和碰撞刷新。

格式 119 加入 `convex_core_mesh_mixed.exe` 和 `convex-core-mesh-mixed-v1.ref`。同场景混合凸核、普通网格与距离场，核对回调及刚体状态。

格式 118 加入 `convex_core_mesh_contacts.exe` 和 `convex-core-mesh-contacts-v1.ref`。关闭碰撞响应，单独验证凸核和网格的接触几何与事件。

格式 117 加入 `convex_core_mesh.exe` 和 `convex-core-mesh-v1.ref`。六类凸核与三角网格接触，含细网格、非等比缩放及双求解器。

格式 116 加入 `convex_core_batch.exe` 和 `convex-core-batch-v1.ref`。每组 160 个刚体接触对，混合凸核、普通图元和凸包，并逐帧切换部分或全部接触。

格式 115 加入上下文管线缓存的两项分配故障检查，资源恢复测试要求全部 34 次注入通过。

格式 114 加入 `convex_core_driven.exe` 和 `convex-core-driven-v1.ref`。关闭碰撞响应，指定轨迹穿入内核、离开并重新接触，区分窄相与求解误差。

格式 113 加入 `convex_core_hull.exe` 和 `convex-core-hull-v1.ref`。覆盖立方体、八边柱及旋转非均匀缩放凸包与凸核的双向接触。

格式 112 加入 `convex_core_contact.exe` 和 `convex-core-contact-v1.ref`。两套求解器分别覆盖 24 种凸核组合并逐帧核对位姿、速度和接触回调。

格式 111 加入 `convex_core_plane.exe` 和 `convex-core-plane-v1.ref`。六种凸核与平面，32 组 PGS/TGS，检查接触点、报告和双向刚体状态。

格式 110 加入 `articulation_submit.exe`。只在 Vulkan 端运行。两个回合各提交 8 个多关节只读任务，验证 GPU 状态和算术输出。时间线信号量可用时首轮阻塞生产者，第二轮始终检查二进制串联。

格式 109 加入 `mesh_field.exe` 和 `mesh-field-v1.ref`。官方刚体三角网格与高度场返回无接触，布料仍走独立路径。场景验证过滤命中、穿过地形和球体碰撞正控。

格式 108 加入 `mesh_plane_average.exe` 和 `mesh-plane-average-v1.ref`。开启平均接触点，验证平面报告实际计数。

格式 107 加入 `mesh_plane_contacts.exe` 和 `mesh-plane-contacts-v1.ref`。对相同棱柱外设轨迹，分离接触生成及求解反馈。

格式 106 加入 `mesh_plane_batch.exe` 和 `mesh-plane-batch-v1.ref`。98/1154 顶点棱柱，跨 32 和 1024 顶点归并。

格式 105 加入 `mesh_plane.exe` 和 `mesh-plane-v1.ref`。三角网格与平面双求解器 20 组，含稀疏 SDF、倾斜、缩放、穿透、分离及再接触。

格式 104 加入 `fem_filter_updates.exe` 和 `fem-filter-updates-v1.ref`。16 组双布料 PGS/TGS 过滤、启用和禁用，分别验证自适应和强制刷新。

格式 103 加入 `fem_filter_callback.exe` 和 `fem-filter-callback-v1.ref`。24 组 FEM 回调，核对首次过滤、抑制、状态改变、移除和接触轨迹。布料体积仍有原版数值差异。

格式 102 加入 `ccd_resident.exe` 和 `ccd-resident-v1.ref`。12 组保留未修改 CUDA 的提前停止差异，采集回调终点。另在 Vulkan 碰撞后立即释放刚体、重建并验证下一次扫掠。

格式 101 加入 `ccd.exe` 和 `ccd-v1.ref`。26 组高速扫掠，计入修改回调、触碰事件及离散开关。

格式 100 加入 `ccd_extended.exe` 和 `ccd-extended-v1.ref`。扩展 24 组，含零恢复、多次反弹、旋转目标、聚合体和禁用二次扫掠。

格式 99 要求独立记录 stock_differences。重复事件、阈值标志、SDF 回调与镜像、连杆子树传播和粒子入场前禁用对照出现偏差时，保留诊断模式的结果并将整体验收判为失败。coupled_unequal 是原检查的逐值不等计数，不等同于超出某一绝对误差的项数。分量、事件、帧三种计数不可相加。Run-Windows.ps1 会在各项结束后打印相同统计，数值失败在最后汇总。

格式 98 加入 `surface_link_multi_hit.exe` 和 `surface-link-multi-hit-v1.ref`。同一连杆双形状与布料接触。

格式 97 加入 `volume_link_multi_hit.exe` 和 `volume-link-multi-hit-v1.ref`。同一连杆双形状与体积接触。

格式 96 加入 volume_link_filter 对照，并复用原版参考单独测试 volume_link_filter_rebind、surface_link_contact_rebind。过滤器覆盖动态刚体、根和子连杆、重复屏蔽、释放与重新加入。

格式 95 加入 surface_link_upload 的 20 个模式。按原版分别记录预平移网格与同一位置通过数组上传的结果。另用 surface_link_rebind 检查移除两端、交换重插顺序与释放。

格式 94 加入 surface_link_multi，包含共享布料顶点、多表面及运动学刚体。

格式 93 加入 surface_particle_link，测试关节树、布料与粒子系统双向反馈。

格式 92 加入 volume_particle_link，测试体积、粒子与连杆。原版普通模式用于正式判定，另见 VolumeParticleEventDiagnostic.md。

格式 91 加入 aggregate，比较事件、角色状态、组内碰撞和环境编号。

格式 90 要求体积与粒子溢出后同场重试，两种求解器的后续 16 帧与全新场景逐位比较。

格式 89 加入 `surface_link_contact.exe` 和 `surface-link-contact-v1.ref`。布料与关节树连杆接触、元素过滤。

格式 88 加入 `surface_link.exe` 和 `surface-link-v1.ref`。布料与关节树连杆附件。

格式 87 加入 `volume_link_contact.exe` 和 `volume-link-contact-v1.ref`。连杆与体积双向接触，含同时碰撞的普通刚体。

格式 86 加入 `volume_link.exe` 和 `volume-link-v1.ref`。体积和关节树连杆附件，同一份原版另核对移除、重插与释放顺序。

格式 85 加入 `surface_rigid_filter.exe` 和 `surface-rigid-filter-v1.ref`。布料对动态及运动学刚体的元素过滤，分列原版高度场差异与无重叠控制。

格式 84 加入 `volume_particle_disable.exe` 和 `volume-particle-disable-v1.ref`。粒子在入场前后关闭刚体碰撞对体积接触的影响。

格式 83 加入 `volume_particle.exe` 和 `volume-particle-v1.ref`。体积与粒子，原版 PGS 多次采样有波动。

格式 82 加入 `surface_particle_many.exe` 和 `surface-particle-many-v1.ref`。双系统压力和容量溢出回滚。

格式 81 加入 `surface_particle_dynamic.exe` 和 `surface-particle-dynamic-v1.ref`。动态刚体与布料、粒子双向反馈。

格式 80 加入 `surface_particle.exe` 和 `surface-particle-v1.ref`。布料与粒子接触、摩擦及过滤。

格式 79 加入 `surface_volume_filter.exe` 和 `surface-volume-filter-v1.ref`。两种方向和两种通配表示。原版空四面体计数数组未屏蔽接触，原始对照仍失败。

格式 78 加入 `surface_volume_contacts.exe` 和 `surface-volume-contacts-v1.ref`。直接交叉接触原版仍超差。全部 14 组须执行完成且程序返回 0 才能通过。

格式 77 加入 `surface_flags.exe` 和 `surface-flags-v1.ref`。单、双布料的标志及运行中材质编辑见 SurfaceFlags.md。

格式 76 加入 `surface_volume_dynamic.exe` 和 `surface-volume-dynamic-v1.ref`。同场三方接触和附件，包含七次位置迭代的 TGS 子步。

格式 75 加入 `surface_dynamic_attachment.exe` 和 `surface-dynamic-attachment-v1.ref`。动态刚体与布料顶点、三角形附件共享冲量和转动惯量，覆盖同时接触与重插。

格式 74 加入 `surface_volume.exe` 和 `surface-volume-v2.ref`。四面体与布料三角形附件双向反馈，位置迭代预算按两者最大值、速度预算按体积取值。

格式 73 加入 `surface_dynamic.exe` 和 `surface-dynamic-v1.ref`。布料与动态刚体共享 PGS/TGS 求解，新增休眠、轴锁、重插和双布料胶囊。场景总容量失败不得发布位姿。

格式 72 加入 `sparse_isosurface.exe` 和 `sparse-isosurface-v2.ref`。稀疏网格同时保留活动索引和等价压紧输入。原版拓扑失败和法线误差均计入退出状态。

格式 71 加入 `isosurface.exe` 和 `isosurface-v1.ref`。稠密等值面覆盖 14 帧，逐项检查拓扑和顶点法线。

格式 70 加入 `surface_kinematic_attachment.exe` 和 `surface-kinematic-attachment-v1.ref`。运动学附件和接触共用驱动数据，覆盖解绑、重新入场、姿态变更和质心偏置。

格式 69 加入 `surface_kinematic.exe` 和 `surface-kinematic-v1.ref`。运动学接触检查八类形状。高度场使用原版可运行的刚体先入场数据，对 Vulkan 的两种入场顺序分别核对。原版另一顺序的设备故障见 SurfaceKinematic.md。

格式 68 加入 `sdf_builder.exe` 和 `sdf-builder-v1.ref`。GPU 构建覆盖致密、稀疏、烹制和压缩格式，使用未经修改的原版参考和值域检查。

格式 67 加入 `skinning.exe` 和 `deformable-skinning-v1.ref`。覆盖表面与体积嵌入、法线、交错布局、非法输入、故障恢复和跨块输出。

格式 66 加入 `anisotropy.exe` 和 `anisotropy-v1.ref`。重放独立点云和两个求解器的三轴及半径，额外验证轴正交、共线及退化输入。

格式 65 加入 18 组静态布料轨迹。含原版网格、高度场、SDF、过滤和镜像，FEM 合计必须解析 65 项。额外执行镜像等价、两刚体混合几何以及多布料共同容量、错误回滚和重试检查。独立等价检查通过仍须报告原版轨迹超差。

格式 64 加入 `smoothing.exe` 和 `smoothing-v1.ref`。检查独立点云及 PGS、TGS 回调共 55,584 个分量。细网格诊断另行打印，仅有几何期望值验证，CUDA 漏邻居的差异仍待验收。

格式 63 加入 `array_converter.exe` 和 `array-converter-v1.ref`。用原版 CUDA 公开工厂生成 1,606,776 字节，在应用创建的 Vulkan 设备上对照六组顶点及法线，逐位验证非正规数、NaN 载荷、边界和复用。旧包缺少该参考，不能完成本版验收。

格式 61 新增共享设备检查。粒子客户端须报告应用设备的粒子缓冲区与队列生命周期通过。资源测试须报告七项拒绝检查、双上下文 129 次提交，以及实际 API、支持位、启用位和时间戳精度。设备支持位及启用位分别记录时间线信号量、同步 2、maintenance5、pushDescriptor（低四位）。

格式 60 增加静态凸包。`surface_hull_stock` 依次包含 hull、prism、cap、hullnet、maskprism、maskhullnet、hullnetrepeat、maskhullnetrepeat、caprepeat。`surface-*-v1.ref` 中网格文件各 2,523,136 字节，其余五个各 360,448 字节。凸包与端盖各检查 16 次恰好容纳和 16 次越界重试。端盖的掩码诊断实验不替换原版文件。

格式 59 增加静态盒体。`surface-box-v1.ref`、`surface-tilt-v1.ref` 和 `surface-maskbox-v1.ref` 各 360,448 字节，`surface-boxnet-v1.ref`、`surface-maskboxnet-v1.ref` 和各自的 `-repeat-v1.ref` 各 2,523,136 字节。`surface_box_stock` 记录七组与原版的逐帧比较，两份网格采集独立计入结果。还需确认容量恰好足够和超出后重试各 16 次。

格式 58 增加 `surface-maskduo-v1.ref`（720,896 字节）、`surface-masktrio-v1.ref`（540,672 字节）、`surface-maskself-v1.ref`、`surface-maskcontrol-v1.ref` 及 `surface-maskreset-v1.ref`（各 327,680 字节）。`surface_pair_filter_stock` 记录原版同接口的双表面和自碰撞结果，二者仍计入失败。另要求整对过滤、三表面过滤范围与刷新历史后的自碰撞控制组全部通过。仅切换自碰撞标志的原版结果单独报告。

格式 57 增加 `surface-maskplane-v1.ref`、`surface-maskball-v1.ref`、`surface-maskcapsule-v1.ref`（各 360,448 字节）及 `surface-masknet-v1.ref`（2,523,136 字节）。`surface_mask_stock` 汇总四组原版对照。覆盖静态刚体与表面之间的分组、重叠过滤、释放和重入。

格式 56 增加 `surface-ball-v1.ref`、`surface-capsule-v1.ref`（各 360,448 字节）和 `surface-net-v1.ref`、`surface-net-repeat-v1.ref`、`surface-far-v1.ref`（各 2,523,136 字节）。`surface_round_stock` 汇总 ball、net、netrepeat、far 和 capsule。两次原版网格采集独立比较。第二份采集在模式 110 分叉，仍计入汇总失败。

格式 55 新增 `surface-floor-v1.ref`、`surface-corner-v1.ref`、`surface-corner-repeat-v1.ref`，各 360,448 字节。要求 `Surface floor full`、`Surface corner full`、`Surface cornerrepeat full` 各比较 90,112 个值，报告字段为 `surface_plane_stock`。同一双平面输入独立采集两次。另要求 16 次容量溢出后保留公开数据、错误回调和重试检查通过。

格式 54 增加 `surface-world-v1.ref`、`surface-static-v1.ref`、`surface-offset-v1.ref`，各 360,448 字节。`Surface worldpin full`、`Surface staticpin full`、`Surface offsetpin full` 各要求比较 90,112 个值，报告字段为 `surface_pin_stock`。世界端点还要与单位变换静态刚体逐帧比较。世界三角形的原版更新与释放差异独立保留，汇总返回失败。精确字段同格式 52。

格式 53 新增 `surface-stitch-v1.ref`（1,441,792 字节）和 `surface-patch-v1.ref`（10,092,544 字节）。`Surface stitch full` 与 `Surface patch full` 分别要求 360,448 和 2,523,136 个值。包含表面三角形附件与接触共同求解、固定顶点和运行时释放。精确字段与格式 52 相同，轨迹超差保留到汇总判定。

格式 52 新增 `surface-pair-v1.ref` 和 `surface-pair-near-v1.ref`，各 720,896 字节。要求 `Surface duo 0` 与 `Surface duo 1` 各完成 180,224 个值的检查。覆盖两表面形状过滤、反向添加、两种初始宽相边界和公开对象生命周期。第四分量、静止数据和休眠标志精确比较，其他值绝对差不超过 `1e-5`。

格式 51 新增 `surface-self-v1.ref` 以及 `surface-grid` 和 `surface-layers` 两组各自的 `-v1.ref` 和 `-repeat-v1.ref`。每份 1,024 帧，分别要求 81,920、229,376 和 1,581,056 个值全部有限。第四分量、静止数据和休眠标志精确比较，其他分量绝对差不得超过 `1e-5`。报告的 `surface_self_stock` 依次列出双三角形、小网格两次和大网格两次结果。每项都参与验收，任一超差时继续执行独立回归并在最后报告失败。

格式 50 新增 `surface-contact-v1.ref`，12,193,192 字节，SHA-256 为 `63dc51a3c1ad136bb8762088d1fd68f1d89066792ec5e1d09933cb8d674dc155`。要求 `Surface contacts` 逐阶段检查 64 组、每组两轮点面和边边求解的 2,081,218 个结果字，同时检查容量超限、非法索引和故障状态。计数和标志位必须相同，浮点值须有限且绝对差不超过 `1e-5`。

格式 49 新增 `surface-scene-v1.ref`，4,036,608 字节。通过原版公开 CUDA API 采集 104 组场景，分别覆盖单个与成对三角形、平面和折叠网格、自然休眠、显式唤醒与禁用休眠。2,304 帧共 1,009,152 个值，第四分量、静止位置和睡眠标志要求精确，其他值绝对误差不得超过 `1e-5`。另要求六个压力网格的分区与转发检查通过，以及场景内材料替换和速度更新成功。

格式 48 要求公开表面对象通过八种掩码、三个设备视图、形状独占和材料生命周期测试。保留格式 47 的全部 CUDA 数据与判定条件。

格式 47 增加 `surface-membrane-v1.ref` 和 `surface-shell-v1.ref`，分别为 10,703,328 和 10,213,328 字节。前者核对 32 组非共享三角形每轮两个分区的状态和乘子，共 2,280,928 个值。后者核对 64 组相邻三角形的副本转发、归约和四次求解后的状态与乘子，共 1,812,528 个值。要求逆质量精确、TGS 乘子保持清零、其他有限浮点值误差不超过 `1e-5`，并检查重复写入与错误转发在提交前被拒绝。

格式 46 增加 `surface-motion-v1.ref` 和 `surface-damping-v1.ref`，分别为 49,446,480 和 6,087,904 字节。布料运动核对 1,040 个阶段中的 10,710,880 个字，包括接触历史、刷新请求、接触计数与睡眠标记。阻尼逐项核对面内修正、附加弯曲后的修正、最终速度及清零后的 811,584 个值。整数、逆质量及清零结果须精确相等，其余有限浮点值按 `1e-5` 绝对误差验收。两组均要求非法数据触发设备错误。测试直接调度表面内核，尚未覆盖公开表面场景。

格式 45 增加 `volume-tet-pair-v1.ref` 和 `volume-tet-pair-repeat-v1.ref`，各 2,359,296 字节。同一 CUDA 程序独立运行两次，按采集顺序写入。每次 128 组双体积场景覆盖 PGS、TGS、单点和双点、反转端点、不同迭代数、接触和过滤，在零起始帧 20 释放附件。每份独立比较 589,824 个分量，`volume_tet_pair_stock` 保留两个结果。任一份出现超过 `1e-5` 的误差均使回归失败。另要求 `Volume tetrahedron attachments` 验证三个体积共享端点的生命周期。

格式 44 增加 `volume-moving-v1.ref`，2,162,688 字节。前 64 组是规定运动，随后 64 组是动态刚体，最后 64 组检查休眠唤醒与离场重入。每组 32 帧，逐帧比较 72 个体积和 16 个刚体分量。离场的两帧用 −1 表示刚体休眠状态不可查询。要求 540,672 个分量均有限且绝对误差不超过 `1e-5`。额外核对附件与双形状接触叠加时的速度、模式切换、先释放刚体以及容量不足时禁止发布。内部错误后的场景需重建。

格式 43 增加四个附件参考文件，每个 589,824 字节。每帧每个体积记录 72 个分量，包括四组设备数组、包围盒、唤醒计时和休眠状态。覆盖 PGS、TGS、顶点和四面体重心坐标、一个和两个约束点、交换端点、姿态修改、球接触及释放。所有分量须有限，绝对误差上限为 `1e-5`。

- `volume-anchor-v1.ref` 是原版 CUDA 的 64 组单体积轨迹，共 2,048 帧。零起始帧 24 执行释放。`volume_anchor_stock` 保留完整计数，超差使整套回归失败。
- `volume-anchor-retain-v1.ref` 仅将世界四面体附件的释放延迟到模拟结束。固定提交的两个文件散列相同。若变化，需重新核实原版释放行为。
- `volume-anchor-identity-v1.ref` 将世界四面体端点替换为无形状、单位姿态的静态刚体。要求所有帧通过，单独报告原版释放差异。
- `volume-anchor-pair-v1.ref` 另采集 32 组双体积场景，共 1,024 帧。两体积互相过滤、共用球形障碍物。核对静态端点移出重入、世界四面体姿态更新对照和刚体先释放。要求两体积 147,456 个分量都通过。

格式 42 还直接调度生产用动态接触着色器，用可精确表示的单位增量核对 44 组线速度和角速度增量及每个槽的引用数，覆盖空槽、交错刚体、非整工作组与二维调度。

格式 42 增加 `volume-dynamic-v1.ref`，1,441,792 字节。128 组覆盖 PGS 与 TGS、球、胶囊、盒、凸包和 SDF，另测接触唤醒及远离接触的活动和睡眠刚体。每帧采集 72 个体积分量和 16 个刚体分量，后者包含姿态、线速度、角速度、唤醒计时、睡眠标志和质量。共 4,096 帧、360,448 个分量，要求有限且绝对误差不超过 `1e-5`。

同一格式的 `volume-compound-v1.ref` 为 1,802,240 字节。复合动态刚体在五种几何旁各增加一个球形状，前 80 组同时接触，后 80 组在第 5 帧前解除逐元素过滤。比对 5,120 帧共 450,560 个分量。Vulkan 额外检查重复过滤器、重新加入场景和释放次序。动态容量测试将上限分别设为两个和一个接触，要求容量不足时报错，刚体和体积都保留原值。

格式 41 新增 `volume-driver-filter-v1.ref` 和 `volume-driver-field-mask-v1.ref`，分别为 589,824 和 36,864 字节。前者为两个刚体接触同一可变形体积的 64 组过滤测试，后者在原版 CUDA 中用形状开关单独检查高度场过滤语义。两份参考分开比较，原版超差计入 `volume_driver_filter_stock` 并使整套回归失败。

格式 40 新增 `volume-kinematic-v1.ref`，1,474,560 字节。运动学刚体与可变形体积的 160 组测试覆盖八种几何、平移、旋转、偏移质心、暂停和恢复目标、轴锁与去穿透速度限制。PGS 和 TGS 合计检查 5,120 帧、368,640 个分量。另用两个相互过滤的体积接触同一运动学刚体。

格式 39 加入 `sdf-texture-v1.ref`，4,456,448 字节。独立探针使用与引擎相同的 Slang 采样函数，检查 1,114,112 次 FP32 距离场纹理插值，要求数值完全相等。

格式 38 增加 `volume-sdf-v1.ref`，589,824 字节。64 组、2,048 帧对照 PGS 与 TGS 在稠密、8/16/32 位稀疏距离场上的体积接触，另测双实例。`volume-sdf-pair-v1.ref` 为 147,456 字节，覆盖双距离场共享网格、不同格式、移除和重新插入。`volume-sdf-material-v1.ref` 是同一组场景使用隔离材料诊断构建的结果。两份参考分别检查，原版的超限分量记录在 `volume_sdf_pair_stock`，同样使回归失败。另检查两个接触恰好填满容量及超限时禁止发布。

格式 37 的 `volume-interior-v1.ref` 为 1,867,520 字节，覆盖 3,072 个四面体内埋球、盒、三角网格、高度场和空场景对照，PGS 与 TGS 合计 40 帧。

格式 37 增加 `volume-mesh-v1.ref` 和 `volume-field-v1.ref`，各 442,368 字节。每类 48 组、1,536 帧，核对 110,592 个位置、速度、包围盒等分量。每类前 16 组另外检查双实例。完整轨迹以 `1e-5` 为绝对误差上限，详见 `result.json` 中的 `volume_terrain`。密集接触目前仍有超限，粒子与形变体测试进程会在完成其余检查后返回 7，验证脚本仍执行独立 TGS 检查，最终返回失败。当前包供诊断和复测使用。

格式 36 增加 `volume-hull-v1.ref`（589,824 字节）和 `volume-hull-pair-v1.ref`（147,456 字节）。单凸包覆盖 8、10、64 个顶点的棱柱、旋转缩放轴和穿透。双凸包覆盖不同网格、同一网格的不同变换和实例移出重加。共 2,560 帧，分别对照 147,456 和 36,864 个分量，绝对误差上限为 `1e-5`。

格式 35 增加 `volume-box-v1.ref`（442,368 字节）。`Volume boxes` 比较静态盒的轴对齐、旋转和初始穿透场景，PGS 和 TGS 各 24 组，共 1,536 帧、110,592 个分量，绝对误差上限为 `1e-5`。原容量测试使用盒形触发器检查模拟前拒绝与重试。

格式 34 增加 `volume-capsule-v1.ref`（442,368 字节）。`Volume capsules` 比较静态胶囊的端部接触、倾斜轴和线段穿透初态，PGS 和 TGS 各 24 组，共 1,536 帧、110,592 个分量，绝对误差上限为 `1e-5`。

格式 33 增加 `volume-static-filter-v1.ref`（147,456 字节）。`Volume static filters` 比较两种求解器、静态端点顺序和同场多个静态形状，16 组共 512 帧、36,864 个分量，绝对误差上限为 `1e-5`。同时检查过滤器重复创建、重插和带聚合体连接时的释放顺序。

格式 32 增加 `volume-sphere-v1.ref`（331,776 字节）与 `volume-blend-v1.ref`（442,368 字节）。`Volume spheres` 比较 36 组静态球与体积接触的 1,152 帧，覆盖面、边和球心在四面体内的初态。`Volume mixed contacts` 比较 24 组双体、平面和球的混合场景，共 768 帧。两组分别检查 82,944 和 110,592 个分量，绝对误差上限为 `1e-5`。

格式 31 增加 `volume-floor-v1.ref`（294,912 字节）。`Volume planes` 比较 32 组静态平面和体积接触，覆盖 PGS 与 TGS、初始贴近和自由下落、两种切向速度、形状局部偏移、旋转和四种摩擦合并模式。共 1,024 帧、73,728 个分量，绝对误差上限为 `1e-5`。其中四组另加一个由形状过滤隔离的相同体积，要求两个实例都符合原版单体轨迹。`Volume plane capacity` 检查容量恰满、超限后的错误回调和数据保留、移除不支持的形状后继续模拟。

格式 30 增加 `volume-pair-v2.ref`（442,368 字节）。`Volume partners` 要求 24 组双体场景通过原版 CUDA 逐帧对照，包含不同迭代数、PGS、TGS 和过滤器变化。共 768 帧、110,592 个分量，绝对误差上限为 `1e-5`。`Volume isolation` 另检查第三个体积的形状过滤、移除、重加和过滤器生命周期。

格式 29 新增 `volume-response-v1.ref`、`volume-self-v1.ref` 和 `volume-self-reports-v1.ref`。`Volume response` 核对 2,410 个 CUDA 自碰撞接触、映射、两类求解器各两轮冲量和顶点修正，检查容量不足和重试。`Volume public self` 对照指定静止过滤距离前后的 128 帧、12,288 个动态分量和 1,024 项报告。绝对误差上限为 `1e-5`。

同一格式包含 `volume-filter-v1.ref` 和 `volume-filter-reports-v1.ref`。`Volume filters` 核对另外 128 帧。每组先过滤，再释放重复副本，最后移除剩余过滤器并恢复接触。`Public volume filter lifetime` 另测在挂接形状前创建、步幅为 8 字节的组、场景中编辑及先释放体积。

要求 `Volume tree` 对照 `volume-tree-v1.ref`，16 位和 32 位索引各执行 12 帧，逐项核对 43 个打包节点、685 个子槽、根边界和两项推测式 CCD 距离。另测环、重复子节点、区间重叠、非法顶点及非有限坐标恢复。

要求 `Volume grid` 对照 `volume-grid-v1.ref`、`volume-grid-reports-v1.ref` 和 `volume-grid-stress-v1.ref`。碰撞与仿真网格各 3,072 个四面体，PGS 和 TGS 共 64 帧，位置速度和碰撞顶点 559,872 个分量、512 项报告及 1,769,472 个张量分量，要求有限且绝对误差不超过 `1e-5`。

要求 `Volume stress` 在 16 帧内对照 `volume-stress-v1.ref` 的 114,912 个有限分量，另测四种故障。`Volume stress limit` 使用 `volume-limit-v1.ref`，仅对泊松比为 0.5 的张量按 NaN 和正负无穷分类，其他 41,040 个分量仍需有限且绝对误差不超过 `1e-5`。`Volume scene stress` 读取 `volume-scene-stress-v1.ref`，逐帧核对 768 帧共 27,648 个有限张量分量。该文件来自单独重编的 CUDA 宿主诊断，使用原版内核。生成时对照未插桩的轨迹及报告，要求逐字节一致。

要求 `Volume targets` 对照 `volume-targets-v1.ref`，检查完整及部分运动学共 256 帧、96,256 个动态分量和 2,048 项场景报告。测试在绑定期间改变目标内容，拒绝无效范围，再解绑及重绑。动态值和报告分量的绝对误差上限为 `1e-5`，睡眠标志须相同。

`volume-sleep-v2.ref` 包含 8 个公开场景各 96 帧。零重力静止与低速初态在第 64 帧设置 0.125 秒唤醒计时，第 84 帧设置 0.4 秒并恢复重力。逐帧核对 288,768 个动态分量、6,144 项报告和静止数组。要求 `Volume sleep` 检查通过。两组测试都是独立体积，显式关闭自碰撞，没有其他碰撞对象。

格式 29 包含 `volume-elastic-v1.ref`。要求 `Volume elastic` 核对共旋转和 Neo-Hookean 材料、跨分区转发和顶点副本平均，PGS 与 TGS 各六轮，合计 111,456 个有限分量，绝对误差上限 `1e-5`。另测 15 次设备故障和恢复。该测试直接提供分区计划，未验证体素、额外 Jacobi 分区或公开 FEM 场景。

格式 29 包含 `volume-motion-v1.ref`，来自上游 CUDA 体积形变内核。`particles.exe` 必须输出两条 `Volume motion:` 成功记录。三种施力模式共 480 个体、22 个快照，核对运动、碰撞嵌入、外部及形变修正应用、休眠与 CCD 偏移的 4,518,000 个数值，绝对误差上限 `1e-5`。活动与休眠转换标记精确比较。另测 11 次设备故障、65,537 个体的二维调度及提交前失败和重试。修正向量由输入提供，未覆盖弹性求解和公开 FEM 场景。

格式 29 的离线包包含 `particle-primitives.ref`，记录了 65,568 次平面、球、胶囊及盒体接触检测。`particles.exe` 逐位核对命中记录、8,196 个弥散粒子单向修正位置及 8,196 项边界密度，另测接触区间溢出、回滚和重试。这组内部测试自行提供形状列表。下一组公开场景测试由粗筛和过滤回调产生列表。

以下公开场景回归覆盖单粒子接触。额外的多系统密集流体测试仍有动态刚体和粒子速度超差，未纳入本包。通过此包不能证明完整粒子与刚体耦合已达生产要求。

公开场景还要求 `particle-pair-modes-v4.ref`。核对 `Particle public primitives` 的 256 帧球、胶囊和平面接触、`Particle public scene` 的 112 帧盒体接触、`Particle filters` 的 352 帧同配置对照和 32 帧入场前禁用检查，以及 `Particle lifecycle` 的 64 帧休眠、静态和运动学对照及 64 帧重新入场连续性检查。固定版 CUDA 在入场前禁用刚体碰撞仍有响应，Vulkan 的两种顺序均应禁用。重入检查使用 CUDA 不间断轨迹作参考。

格式 13 新增 `particle-hulls-v1.ref`。要求 `Particle public hulls` 的 896 帧使用原版 CUDA 公开场景轨迹，逐帧对照 19 个位置、旋转和速度分量，绝对误差上限为 `1e-5`。覆盖面、棱、顶点、穿入、非均匀缩放与局部旋转、斜切和烘焙后的 64 顶点及 64 面上限。`Particle hulls` 另测共享拓扑、混合形状、推测式检测、弥散粒子和故障恢复。`Hull integration` 用连续帧检查主粒子和弥散粒子共用变换结果时的回滚和重试。

格式 15 新增 `particle-meshes-v1.ref`。要求 `Particle public meshes` 逐帧核对原版的 960 帧三角网格和 640 帧高度场。每帧核对 19 个有限分量，绝对误差上限为 `1e-5`。原版在本机中途重插时返回 CUDA 错误 700，另用连续轨迹验证 Vulkan 运动学场景的 320 帧重插。内部 `Particle meshes` 要求 BV32 遍历、六接触筛选、混合形状、弥散粒子和失败重试检查全部通过。

格式 29 包含 `particle-links-stock-v1.ref` 和 `particle-links-propagated-v1.ref`。原版 CUDA 和单独修改冲量传播的诊断 CUDA 各保存 512 帧。要求 `Particle links standalone and impact` 检查 512 帧，`Particle links bystander` 再检查 256 帧。每帧 46 个分量均与传播诊断对照，绝对误差上限为 `1e-5`。原版子连杆的运动与关节力有已知差异，测试逐帧统计并核对发生差异的场景集合。通过只说明与诊断匹配且原版差异范围符合记录。详见源码文档的「粒子与多关节体双向接触」。

格式 29 包含 `particle-sdf-v2.ref`。要求 `Particle public SDF` 核对 3,072 帧 SDF（含 16 个各 72 帧的持续接触场景） 和 64 帧普通网格方向对照，共 53,312 个有限分量，绝对误差上限为 `1e-5`。另要求 `Particle SDF` 通过混合接触顺序、静态槽溢出、动态、弥散、无效索引、容量不足和恢复测试。此包不包含 SDF 与静态高度场同时编辑时原版 CUDA 覆盖累计接触数的差异探针。

格式 14 新增 `particle-cores-v1.ref`。要求 `Particle public cores` 的 3,360 帧覆盖点、线段、盒、椭球、圆柱和圆锥核心。五组检查覆盖外缘、接近核心、改变外扩半径、侧面和初始穿入，逐帧对照 19 个分量，绝对误差上限 `1e-5`。`Particle cores` 另测内部接触法线与深度、退化尺寸、混合形状标识、弥散粒子、无效输入和恢复。对称面和近阈值情形可能放大不同设备的舍入差异。

同目录还需 `particle-constraints.ref` 和 `particle-box-v2.ref`，内部标记为 `PhysX-4f5f4773/Constraints/2` 和 `PhysX-4f5f4773/Box/2`。`particles.exe` 对照 90,720 次 PGS/TGS 粒子与刚体或连杆接触求解，检查独立累计力、速度增量、空间冲量和稳定分组。另测共享动态刚体、整帧回写、失败回滚和重试。`Particle box: 64 frames` 检查内部绑定的静态及动态盒接触，对照原版 CUDA 公开场景的轴向位置与速度。联合求解需同时出现 `Particle island: 64 frames`、`Particle island rotation: 48 frames` 和 `Particle island rollback: 24 GPU faults`。这三项覆盖刚体与粒子共同迭代、偏心碰撞的旋转和重力、失败后双方保留原状态并重试。报告包含各 8 行 `Constraint link=` 与 `CUDA grouped link=`，以及 `Constraint stable grouping`、`Constraint tile boundaries`、`Constraint wall`、`Shared particle body`。若队列支持时间戳，`Dense particle contacts` 报告 11,340 条密集接触的求解耗时，单位为微秒。

`particles.exe` 对比原版 CUDA 粒子预积分、网格哈希、稳定排序、双向索引、单元范围、自碰撞邻域、材料、密度、表面法线、弥散势、Jacobi 约束、接触冲量及连续多轮速度与位置更新，要求这组输入下的所有状态和工作区逐位一致。原始 CUDA 首个邻居的速度读取使用了第二个邻居的索引。速度散度单独报告原始差异，并与只修正这一处读取的 CUDA 对照逐位比较。连续测试检查 12 组共 60 轮后的状态，另有求解与更新失败时的写回边界测试。另测 32 组子步推进、速度混合、速度修正和按原始顺序回写。12 组组合测试从预积分开始，覆盖粒子间接触、涡量约束和回写。旋度和速度修正保留 5.9.1 涡量内核的有效邻居速度次序。还检查多缓冲区上限收缩、清零、重启、未发布尾部保护与失败回滚。尚未覆盖粒子与刚体、FEM 的完整耦合。

`resources.exe` 独立编译同一版本的上下文与计算管线，模拟 34 次创建失败，包括自建设备与外部设备的管线缓存分配失败，验证 31 次 GPU 计算、6 次体积设备数组往返与备用命令资源恢复。故障钩子只存在于该测试程序。每次故障使用不同的推送常量范围，确保仍走实际的管线创建路径。另用 5 次 GPU 计算检查并发首次创建、独立描述符、释放所有使用者后复用，以及地址不变而着色器内容变化的情况。

## 输入来源与计分

全部输入来自同一上游基线的固定测试集。版本与哈希见 `manifest.json`。下列辅助数据只用于诊断，不能当作原版采集成功，也不得覆盖对应的原始结果。

- `particle-links-propagated-v1.ref` 为传播修正，原始输入为 `particle-links-stock-v1.ref`。`volume-sdf-material-v1.ref` 为材料及初态修正，原始输入为 `volume-sdf-pair-v1.ref`。
- `volume-scene-stress-v1.ref` 和 `volume-grid-stress-v1.ref` 为插桩读数。采集时独立核对未插桩的轨迹和报告，两次应力记录须相同。
- `particles.ref` 和 `tgs.ref` 内有原版与独立控制段。按测试分别报告原始差异及重放结果。原版库的附加输入控制（如世界附件保留、单位变换和形状掩码）也不能替代待比较的输入。

仅当各目录按 Run-Windows.ps1 的上述分工采集时，才可用 `python -B AssembleReferences.py 新目录 采集目录1 采集目录2` 汇集离线回放输入。脚本核对名称、冲突、大小和复制前后的 SHA256，保留来源表 sources.tsv。它不能鉴定库的来源，禁止把诊断输出放入原版槽位。原版失效、缺失或互相冲突时应保留各自的文件并单独调查。运行时数值不合格仍使验证失败，即使日志齐全并可生成诊断包。此包不包含性能认证、长期压力测试、源码或完整 SDK。目标机无需重编译 SPIR-V。
