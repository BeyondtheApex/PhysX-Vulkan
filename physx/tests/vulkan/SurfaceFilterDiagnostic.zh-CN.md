# 双布料及自碰撞的元素过滤控制

只针对现有 maskduo 与 maskself 夹具。前者两个独立三角形属于两个表面，后者两个互不共享顶点的三角形属于同一表面。上游为 4f5f4773。使用未改公开客户端和两套额外的 CUDA 诊断库。独立对照不会覆盖原始参考，也不会改变跨端验证项的门限与通过条件。

## 复验

运行环境为 Windows x64 VS 开发终端、CUDA 12.8 与 Release Ninja 构建。参考目录需要原始 maskduo、maskself 以及 pair-near、maskcontrol、maskreset 五组记录。输出目录必须尚不存在。

    python -B engine/physx/tests/vulkan/SurfaceFilterDiagnostic.py out/cuda out/m121/refs out/cloth-filter-check --arch 86 --all

--all 会使用原客户端完整跑 128 个 maskduo 和 64 个 maskself 模式，每模式 16 帧。省略它时只在输出副本缩小外层遍历到模式 0、3、5、9、15、16、23。每个条件保留独立的原始二进制、日志和编译单元，measurements.json 包含所有比较。按照设备选择 CUDA 架构。

## 两项独立改动

原版 PxgSimulationController::addClothFilter 创建有序的顶点到三角形排除键，PxgSimulationCore 上传，PxgFEMClothCore 将表传给布料中相。femClothClothMidPhase.cu 的 ClothTreeVertexTraverser 和 ClothTreeEdgeTraverser 没有在生成点面和边边候选时查询这张表。原始 maskduo 与未加元素过滤的 pair-near 同索引逐位一致，maskself 与未加元素过滤的 self 也逐位一致。

* lookup 仅给两种遍历补上请求的过滤查询。使用同一张原版 GPU 表和 find，包括全体通配符。边边测试中，三个源顶点都命中时才排除该面。无共享顶点使这个判据对两个夹具无歧义。不能将其当作任意共享网格上的通用边过滤修复。
* refresh 在 lookup 的同一 CUDA 内核对象上重链。只有布料过滤表变脏时，PxgSimulationCore.cpp 的上传分支才清除先前接触位置标记。FEMCloth.cu 随后把旧候选判为失效。原有自适应 TGS 若沿用未过期的空候选列表，解除过滤后会推迟接触。

Vulkan 的 SurfaceSelf.slang 使用定向顶点和面、边所属面和目标面的键。SurfaceSelf.cpp 的 filters 在键集合变化时请求刷新。现有 SurfacePairRegression.h 和 SurfaceSelfRegression.h 逐项强制 Vulkan 分别等于 pair-near(mode | 32) 和 maskreset。这里以相同的独立参考验证原版副本的变化，避免把额外控制冒充原版结果。

## 实机结果

RTX 3070 Laptop，完整运行含编译共 45.843 秒。下表的超差统计使用绝对误差大于 1e-5。所有行对原始同名 CUDA 记录的最大差均为 23.172725677。

|夹具|独立诊断|比较值个数|对未改原版超差|逐位相同的公开控制|
|---|---|---:|---:|---|
|maskduo|lookup|180224|35604|pair-near(mode &#124; 32)|
|maskduo|refresh|180224|35604|pair-near(mode &#124; 32)|
|maskself|lookup|81920|15654|maskcontrol|
|maskself|refresh|81920|15918|maskreset|

maskduo 的公开控制使用形状层排除。maskcontrol 在帧 5 按需重新启用自碰撞，maskreset 另对自适应 TGS 刷新历史。两个自碰撞控制互差 2080 项，峰 12.159918785，首差在模式 5 的帧 5 字段 0。全部差异集中于模式 5、7、21、23、37、39、53、55，均为解除过滤且开启自适应配对的 TGS 场景。
