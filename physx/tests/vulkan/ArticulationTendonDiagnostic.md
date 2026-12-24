# Direct GPU API 的同类多腱索引诊断

公开测试使用 ArticulationTendonArrayClient.cpp，创建一个固定基座的转动关节机构。关节轴是 z 轴，末端连杆的质心位于关节轴上，质心惯量对角元为 1、2、4。每棵树带两条固定腱或两条空间腱，每条腱恰有两个子元素。每个测试记录四帧的关节位置、速度、加速度和传入关节的轴向力矩。客户端只读取运动，避免把 CUDA 读回子数组的竞争误当作求解差异。

## 公开约定与可证伪的预测

固定提交 4f5f47733d72bc0966af6b1e469eb76acbae7d69 的 include/PxDirectGPUAPI.h 定义 eFIXED_TENDON_JOINT 和 eSPATIAL_TENDON_ATTACHMENT 的每个关节树数据块容量为最大腱数乘每条最大子数。getter 约定返回 setter 设定的每个子项。按关节树、腱、子项三维展开，应用数组下标为

    ((groupIndex * maxTendonsPerTree) + tendonIndex) * maxChildren + childIndex

原版 source/gpuarticulation/src/CUDA/articulationDirectGpuApi.cu 的两对 getter 和 setter 计算出了 tendonIndex，在定位物理腱时用到了它，但访问应用数组的基址时省略了中间项。本例四个线程应分别访问 0、1、2、3，实际为 0、1、0、1。写入因此将第一条腱的参数广播给第二条。读取则有不同线程写入同一位置，第二条数组无人填写。运动测试只验证写端对运动的影响。

| 模式 | 条件 | 可检验的预测 |
| --- | --- | --- |
| 0–3 | 两条腱的系数不同，初始化后不写入 | 独立运动基准 |
| 4–7 | 两条系数相同，初始化后不写入 | 相同系数基准 |
| 8–11 | 以不同系数原样重写 | 正确寻址应逐位同 0–3，原版与显式广播 16–19 相同 |
| 12–15 | 以相同系数原样重写 | 两种寻址均应逐位同 4–7 |
| 16–19 | 明确复制第一条的参数 | 两种寻址结果一致，应区别于 0–3 |

独立物理核验对每个模式从零初值开始。步长为 1/64 秒，核对加速度与速度差除以步长的关系。PGS 还核对位置增量等于步末速度乘步长。固定腱组的 z 轴经过质心，无重力力矩和偏置力臂，轴向力矩应为 4 倍关节角加速度。空间腱在非零力臂处施力，不使用这项固定腱校验。上述恒等式检查轨迹的内部一致性，区分寻址错误依靠显式广播和原样重写的交叉对照。

## 重现

在设置好 x64 MSVC、CUDA 12.8、Python 3 的 PowerShell 中，使用已完成的官方 CUDA Ninja 构建、同版公开测试的两个可执行文件和全新输出目录。测试程序所在目录各自包含匹配的运行库。脚本与 ParticleLinkDiagnostic.py 放在一起。以下路径为本次独立工作目录中的示例。

    python ArticulationTendonDiagnostic.py --build D:/physx/out/cuda --cuda D:/physx/out/agent-tendon/stock/stock.exe --vulkan D:/physx/out/agent-tendon/test/runner.exe --output D:/physx/out/agent-tendon/another-run

脚本从 compile_commands.json 取得原版 GPU 编译参数。只在新目录中的 CUDA 源副本补入四处应用缓冲区基址的腱偏移，重新编译一个对象，并将其与原版 build.ninja 中指定的其余对象重链为独立诊断 DLL。不更改官方源、对象、DLL 或参考。默认每种 DLL 各跑三个独立进程，再用 Vulkan 对照。每次记录独立日志、参考和 summary.json。脚本保留官方失败，当前预期退出码为 2。

| CUDA 来源 | 320 个分量相对 Vulkan | 三次均相同的 SHA256 |
| --- | --- | --- |
| 官方固定版 | 超差 42，位差 48，峰 0.830411255 | 3ba258cc6478989ba9c92c4441c61348bd86c3cc632335a4532c0f8bebd519d6 |
| 私有诊断 DLL | 320 项逐位同 | d388a20481b3894afb99e60f0c481a5a2ead3d24687b08a44c4c996b578ee68e |

只有 8–11 的轨迹改变。两组 CUDA 的最大残差分别为加速度 0，PGS 位置 5.820766091346741e-11，固定腱力矩 6.556510925292969e-7。Vulkan 保持各腱独立寻址。官方 42 项超差依然计入验收。
