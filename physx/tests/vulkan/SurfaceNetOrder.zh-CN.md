# 布料密网格的接触次序与流同步

## 复验

用 Windows x64 MSVC 开发终端、Python 3.10 及以上版本、Slang、SPIR-V Tools、Vulkan SDK、CMake 和两端完整 Release Ninja 构建。保留编译数据库和全部对象。架构参数 86 适用于本机，省略时沿用现有 CUDA 编译参数。各输出均需新目录。运行阶段可加 --device N 选择 Vulkan 设备。时间统计包含设备初始化、读回和销毁，不能作为求解性能。

```powershell
$t = 'engine/physx/tests/vulkan'
python -B "$t/SurfaceNetOrder.py" build out/cuda out/current/vk out/net-dll --arch 86 --terrain
python -B "$t/SurfaceNetOrder.py" run out/net-dll out/m176/refs out/net-full
python -B "$t/SurfaceNetOrder.py" run out/net-dll out/m176/refs out/net-66 --modes 66 79 110
python -B "$t/SurfaceNetOrder.py" run out/net-dll out/m176/refs out/net-terrain --cases masktilesnet --variants cuda-geometry-both vk-order
```

每个几何场景用公开客户端建立 128 个模式，或用 --modes 指定子集。每模式 16 帧、每帧 308 个单精度量，共 4,928 项。客户端沿用 SurfacePinCases.h 的 25 顶点和 32 三角形、四次位置迭代、PGS 或 TGS、初始状态和接触参数。未过滤场景按模式选择世界点附件、移除障碍和重新插入。过滤地形按原用例的时序建立和释放两组排除。SurfaceNetProbe.cpp 的原有 raw 和 filter 仍用于 [模式 110 的单三角形对照](SurfaceNetDiagnostic.zh-CN.md)。

每种运行库单独启动进程，互不传输轨迹、接触、顺序或中间数据。参考仅用于运行后比较。runtime.json 保存程序与动态库 SHA-256，summary.json 保存原版参考及完整轨迹 SHA-256、全部两两比较、各模式的首差和首个绝对误差大于 1e-5 的位置。索引从 0 开始，first_over 后两个量依次来自比较名的左、右端。命令退出 0 只表示采集和统计成功。验收仍由未修改的 CUDA 参考和生产库比较，所有原版失败均保留。

## 对照设计

| 名称 | 变更 |
| --- | --- |
| first、repeat | 两份互相独立的原版参考。带过滤的地形只有第一份 |
| vk、cuda | 本次客户端分别加载当前 Vulkan 和未改 CUDA 库 |
| cuda-event | 仅在原版布料预积分与树更新后，让布料流等待宽相流的事件 |
| cuda-order | 保留原有流关系，单独按几何键累加接触位移 |
| cuda-both | 复用同一份事件和同一份接触求解对象，同时启用 |
| vk-order | 仅改变静态刚体接触位移的累加顺序 |

这两种顺序控制仅用于静态障碍和小接触集。几何键从高优先级到低优先级分别为顶点或面编号（最高位区分面）、三项面重心权重、法线三分量和约束误差的绝对值，最后用本端槽编号打破平局。字段以单精度的无符号位模式比较。CUDA 用一个线程束，逐行保留原来访问约束的通道，行之间执行线程束同步。Vulkan 只用首个调用，重复选取下一行并执行原有 solve。两端均继续使用原有几何检测、摩擦、附件、子步和求解公式。选择过程为二次复杂度，仅用于定位误差。

使用 --terrain 额外构建三套几何控制。cuda-geometry 对布料三角形精确命中顶点时直接使用单位权重，高度场保留浮点高度范围并传入元素过滤表。cuda-geometry-order 再固定累加次序，cuda-geometry-both 另增加上述事件。网格地形不执行高度场路径。可用 --cases 选择 tilesnet、heightnet、masktilesnet 或 maskheightnet。对应的预积分与中相时间戳见 [地形时序](SurfaceTerrainTiming.zh-CN.md)。

## 首差与原版计时

RTX 3070 Laptop，固定版 CUDA 5.9.1 源，CUDA 12.8 sm_86，对照 Vulkan 1.2。每项使用原来的绝对阈值 1e-5。采集时同机正在跑另一条数值回归，未作性能比较。

boxnet 模式 66 的首次数值变化出现在帧 6 字段 74，即顶点 18 的 Z 坐标。未修改 CUDA 重录和两份原始参考都为 −0.00188635045，生产 Vulkan 为 −0.00188635068。帧 11 字段 152 为 −3.07542086 和 −3.0754056，误差已高于阈值。独立捕获当帧之前的接触贡献，模式 66 的附件增量 Z 位模式为 bb20a5ee。帧 6 第一次位置迭代，顶点 18 的九项接触贡献多重集相等，按两个探针中记录的面序列 447744722 和 774474422 做逐次单精度加法，得到 3cd8a320 和 3cd8a321，分别吻合其捕获的累计量。进入第二次迭代，单项贡献本身才出现差异。两种次序可解释这次传播，打印顺序无法证明历史原版中每次原子操作的真实先后。

同序两端均复现了帧 6 的 −0.00188635045 和帧 11 的 −3.0754056。这个组合与每一份原版及生产 Vulkan 各有不同。排序不会使原本不确定的结果成为唯一参考。单独增加事件还会改变 CUDA 调度，不能用一次 event 与未改 CUDA 的差值单独归因。模式 110 的候选遗漏由另一个带设备时间戳的试验直接复核。

### 全量比较

每列在对应几何场景内独立比较 630,784 项。两条历史参考均保留，不按帧选择较近值。

| 比较 | boxnet 超差数 | hullnet 超差数 |
| --- | ---: | ---: |
| repeat 与 first | 1,926 | 150 |
| vk 与 first | 1,004 | 264 |
| vk 与 repeat | 2,488 | 368 |
| cuda 与 first | 337 | 75 |
| cuda-event 与 first | 228 | 118 |
| cuda-event 与 cuda | 297 | 43 |
| cuda-both 与 cuda-order | 0 | 0 |
| vk-order 与 first | 1,022 | 3,609 |
| vk-order 与 repeat | 2,569 | 3,562 |
| vk-order 与 cuda-order | 0 | 0 |
| vk-order 与 cuda-both | 0 | 0 |

每个场景中，vk-order、cuda-order、cuda-both 三份文件逐位相同。boxnet 的 SHA-256 为 25647a18f65853701a34d3d90c744614b97b7b1c8ae66da2bdee25bbc543bc8a，hullnet 为 3f513f625b73056f56dedd48ae003127f4ac5fa0aabeb64954cf3ba27f32d0c9。hullnet 的生产库另一次完整集成运行与两份原版分别有 250、439 项超差，本次独立测量为 264、368，生产 GPU 同样会受到线程调度影响。相同几何次序使两端在这些用例中得到相同的结果，与未改 CUDA 参考的误差却可能更大。该诊断不改变生产并行求解器。

masktilesnet 的 128 个模式另外使用 cuda-geometry-both 与 vk-order 控制。630,784 个值逐位一致，SHA-256 均为 ed0b120f462d26c552b149dcab57938f3e0084695f817fc2729728e300975583。该控制与未改 CUDA 参考有 12,870 项超过 1e-5，峰值约 5.77182e9。m176 的未改 Vulkan 对原版有 13,541 项超差。该组控制同时固定累加顺序、增加流事件、处理重合顶点，单靠这个结果不能分配三项修正各自的贡献。

## 顶点独占归并

用无 CUDA 的 Release SDK 在新目录运行以下命令。它为 12 种密网格各启动两次独立进程，每次运行全部 128 个模式。可附加 --device N。每种场景都要检查进程间的逐位重复性和原版留下的全部参考。退出 1 表示进程间有位差或执行错误，退出 2 表示 Vulkan 可重复但超出至少一份原版参考的门限。目录内保存程序哈希、二进制轨迹、校验层日志、时间和各模式首次超差的帧、字段及数值。

    python -B engine/physx/tests/vulkan/SurfaceNetOrder.py replay out/current/vk out/m189/refs out/surface-replay

SurfacePins 对带面接触、无活动刚体双向冲量的批次在生成行后间接派发一次，每个有效角用整数交换挂到对应顶点。每个接触仍独立计算并更新冲量，每个顶点首次参与时用 SurfaceIncidence.slangh 在设备上归并自己的列表。列表不截断，排序后多次迭代可复用，记录头最高位表示已排序。每行至少 48 字节，32 位 storage buffer 范围内三个角的编号不会占用标志位。相邻列表可以同时改链接，三轴位移和链接各自独占存储区域。每顶点新增 4 字节，每个容量槽新增 24 字节，按四项向上取整，未增加主机传输。附件仍在刚体接触前累加，活动刚体和纯平面保持原路径。

固定版 deformableUtils.cuh 的 writeCloth 依次累加三个角。仅按几何值排序时，球体首份参考 453 项超差，凸包 3609 项，虽与双端单线程序列逐位一致，仍放大部分原版差异。改为角优先，保留裁剪轮次和候选编号后，球体首份逐位，凸包首份 284 项。盒体沿用 SurfaceBox 每批四个三角形从高到低输出的规则，并把批之间也固定为降序。法线、权重、摩擦和驱动信息处理同一序号上的并列项。该顺序与原版特定一次运行不保证一致。

双端单线程 vk-order 和 cuda-order 仍按前文的诊断键执行，保留为独立控制。此前关于生产库浮点原子的测量针对修改前版本。新并行实现与这些诊断排序不同，所有验收继续使用未改 CUDA。
