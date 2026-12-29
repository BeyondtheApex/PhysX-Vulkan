# M220 粒子、FEM、SDF 与蒙皮实验复核

审查对象为 `5d320257710faff0d0d3ea2a980b6590d0b1afbf` 的 Git 树。以下数值均来自本机 `out/m220` 的旧 RTX 3070 Laptop 试验。它们不能证明新合并版本的实测性能，更不能外推到 AMD。

## 结论

在这四类的归档里，找到一项尚未进入合并树、值得在当前组合做对照的候选。`lab-curl.patch` 复用密度阶段的同相位证明，消去涡量计算的两轮间接相位读。50 万流体 PGS 对旧 control 四轮比为 **0.949 [0.922, 0.976]**。当时检查汇总无报告问题，六组独立原始数据摘要与 M219 逐一相同。小规模、多相及组合后收益尚未建立。合并前应隔离复测，不能把早期 5% 直接计入新版本。

已采纳的主要方向在 Git 祖先和当前源码中都能定位。未发现合并丢失已建立稳定多负载收益的算法。另一项初看有利的 SDF 归约 `reduce64` 在独立几何上暴露退化，维持放弃。

## 证据范围

本地清点脚本 仅读取 Git 对象与归档。脚本扫描 M220 根目录及 16 个专项子目录，共 304 个补丁。214 个触及相关源文件，按文件名与增删行内容去重得到 160 组指纹。这里包含组合快照、诊断和测试代码，指纹数量不代表独立算法数量。归档目录和 19 个关键源码标记见 [History.json](History.json)。

在 68 份配对记录中按原始 `pairs` 重新计算 204 行帧均值之比及其对数配对区间，复现历史记录至 1e−8。按精细 t 临界值复算无方向分类变化。表中比值为候选除以该行对照，越小越快。区间跨 1 一律不视为稳定改进，旧的三至四轮筛选只作为线索。对照组、迭代与预热窗口不同的结果不能串乘。另核对 28 个检查或执行状态文件，原记录的异常数均为零。此项未重读数 GB 原始轨迹文件或重跑 GPU，摘要相符仅表示归档内一致。旧严格验收差异依然有效。

## 历史正向结果和当前实现

|方向与旧基准|归档测量，给出代表性场景|路径与归属|
|---|---|---|
|流体同相分类、提前读取当前邻居、并行 radix 扫描|`m219-early.json`，50 万 PGS 六轮 0.845 [0.791,0.902]。仅 radix 四轮 0.993，不能把整组收益归为排序|`e0a95b40`。ParticleDensity.slang 55–68 检查相邻完整相位字，ParticleSolve.slang 129–135 预读，ParticlePredict.cpp 133–162 并行扫描。`stores.patch` 的连续保存意图由 saveState 及后续向量访问覆盖，独立 `base2-stores` 为 0.992 [0.966,1.018]|
|独立 PGS 私有暂存|`liquid9-vs-transient9.json` 对 posecombo，50 万、10 万流体六轮 0.946 [0.933,0.958]、0.930 [0.892,0.971]|`8ed99c40`。SceneParticles.cpp 858–862 采用容量和可见性门限，私有阶段沿用错误锁存|
|PGS 修正和冲量就地发布|`general/fluid55/original/frame37-fluid55.json`，对 89cc79bd 六轮，50 万流体 0.966 [0.941,0.991]，10 万颗粒 0.789 [0.757,0.823]。`flow` 非标准颗粒 131101 为 0.799 [0.739,0.864]|`043d3408`。ParticleSolve.slang 304–327、380、411–429，ParticleConstraints.slang 270–288。union69 携同一方向，未当作另一种优化|
|求解器向量访问|`general/fluid61/original/fluid55-fluid61.json` 对 fluid55，50 万、10 万流体六轮 0.953 [0.935,0.972]、0.902 [0.851,0.957]。`flow` 的 91757 流体、131101 颗粒、65533 流体区间均跨 1|`09b01780`。ParticleDensity.cpp 148–156 保留短视图标量路径，ParticleSolve.slang 35–49 按 4 字读取。对独立负载不宣称普遍加速|
|静态平面 FEM 按有效票并行映射|`vol-m219-plane.json` 对 M219，八轮八体 PGS 0.803 [0.756,0.854]、TGS 0.795 [0.754,0.839]|`5d7b8497`。VolumeRigid.slang 31–42 生成实际票与间接尺寸|
|壳分区预计算角点转发|`shell13-vs-shell13.json` 对 posecombo，六轮布料 100489 为 0.901 [0.849,0.957]，自碰 101124 为 0.930 [0.898,0.963]。`architecture/fem/verify-20261226-214609-290285/result.json` 零阻尼 14 组通过|`01b26fe1`。SurfacePlan.cpp 49–91、SurfaceShell.slang 91。`897bc1df` 的小模型合组属于后续不同改动。阻尼首差仍按 `architecture/fem/Damped.zh-CN.md` 单列|
|SDF 按层分流、零长度间接指令|`sdfo-relative.json` 对 M219，六轮单 8、双 8 PGS 0.902 [0.853,0.953]、0.838 [0.783,0.897]|`45311305`、`ff7b89a3`。SDFQueue.slang 28–37 与 SDFQueue.cpp 95–114|
|SDF 队列和紧凑输出预留|`fields-vs-fieldgrow.json` 对 integrated 六轮，双 8 PGS 0.939 [0.910,0.968]，其余三组区间跨 1|`60af98d1`。SDFQueue.cpp 61–80 保留精确容量重试，SceneSDFPairs.cpp 51–56、92|
|SDF 协作上限 48 组，共 6144 项|`sdf28-vs-sdf28t48.json` 对 combined19，六轮单 8 PGS、32 TGS 0.805 [0.723,0.896]、0.830 [0.765,0.901]。`general/sdf47/combined19-frame37.json` 独立几何 13 体单、双 PGS 为 0.818、0.862，47 体两项 TGS 区间均跨 1|`e1213396`。SDFQueue.slang 33 保留该阈值。独立几何采用整套 frame37，对单个变更无独立归因|
|蒙皮兼容视图直接求值与三网格合批|`architecture/skin/new/round2/measure/result.json` 对 01b26fe，六轮 native 0.524 [0.493,0.557]、copy 0.715 [0.617,0.829]。`general/skin47/job-20261226-235757-601/measure/result.json` 三端 10 种输入各两种消费方式，异构布局 20 项中 16 项显著更快。crowd-native 0.315 [0.298,0.332]， disjoint-copy 1.008 [0.957,1.062]|`89cc79bd`。DeformableSkinning.cpp 55–62、116–167。`batch.patch` 已包含 `direct.patch`，分离缓冲和超限范围继续走原路径。与 CUDA 的差距须单列|

## 留待复测与不宜重复的方向

|归档|判定和依据|
|---|---|
|`lab-curl.patch`、`liquid/curl.patch`|**优先复测。** 当前 ParticleVorticity.slang 81–82 仍为每邻居读相位，最近一次改动为 `0c2d46a4`。已在合并树对两个补丁执行 `git apply --check`。lab 文件 SHA-256 为 `F2902B43FFA929D8819E326F391DCFC3D7BE5225748428FAE571867E898B3193`。`fluids-curl.json` 另两组为 10 万流体 0.959 [0.907,1.013]、10 万颗粒 0.991 [0.907,1.083]。`raw/raw-curl/summary.json` 包括流体 16255、16256、16384、10 万、50 万及颗粒 10 万。历史检查未证明多相、禁用碰撞与外部独立 velocity 均覆盖|
|`liquid/hash`、`liquid/packed`、`fluid-next/ahead`|私有哈希缩减、法线与 λ 打包、下一邻居预读未纳入。50 万流体 0.956 [0.911,1.003]、0.987 [0.933,1.043]、1.005 [0.988,1.022]。当前预读当前邻居不同于 ahead 的下一邻居|
|`fem/gather`、`fem/quartet`|去除工作区复制对真正的增量对照 plane，八体 PGS 1.042 [1.004,1.081] 退化。对 M219 获益不能当作 gather 收益。四路弹性批次仅设计，未发现足以支持合入的 GPU 记录|
|`architecture/fem/threaded`、`owned`|前者自碰三种规模区间均跨 1。后者是边掩码枚举模型，未发现端到端数据。`mixed-next/surfaceOrder`、`dampingOrder`、`volumeOrder` 是控制累加顺序的首次分歧诊断，不作为提速补丁|
|`sdf/team`、`fused`、`architecture/sdf/team16`|全程协作 8 体快但 128 体三轮 1.537 [1.285,1.840]。在 split 上叠加归约四组均无明确收益。16 组切换已由 48 组替代|
|`field/peak`、`peak2`、`taps`、`sdf-next/wave`|首版 peak 缺编辑分数写入。`fieldgpu-fpeak.json` 与 `fieldgpu-ftaps.json` 的四组均跨 1。修订归约和 wave 分支未找到可独立证明稳定收益且覆盖编辑路径的数据|
|`sdf-next/scan`、`tile`、`lab-smallscan`|三组均跨 1，见 `sdflevel-{sdscan,sdtile,smallscan}.json`。诊断 `check/probe/status/planeaudit` 不进入产品|
|`general/reduce64`、`general/team76`|reduce64 两套检查均无问题，但 `holdout/frame37-reduce64.json` 双 13 PGS 六轮 **1.135 [1.078,1.195]**。标准场景无明确收益。team76 为协作多队同组的静态思路，原文明确尚无实现与 GPU 实测|

## curl 复测边界

仅当最后一次密度已证明所有活动相位字相等时，才允许涡量跳过邻居相位筛选。`ParticleDensity.slang` 55–68、197–202 每次重置并归约完整相位，`ParticleVorticity.slang` 66 仍先验证中心流体与强度。`PxVulkanParticleBuffer.h` 65–72、86–87 允许 onAdvance 更改排序后的位置与速度，禁止重写相位和索引。独立 velocity 接口、禁用碰撞或未完成分类时仍须走逐邻居判定。保留原始速度索引的 k=0 和后续行为。

同一份 5d320257 基础源码单独加减该补丁，优先 50 万和 10 万流体 PGS、91757 独立流场、10 万颗粒、TGS、同材质不同相位、回调和独立涡量。正式计时与验证分开运行。若新组合区间跨 1 或出现未解释差异，保留 5d320257 原路径。以上为试验设计，本报告未执行或声称当前 GPU 结果。
