# Vulkan 场景与材质并发回归

`0b62f816` 拆分了场景生命期和材质注册表的临界区。既有 SceneBufferReuse 先创建场景，之后才并发执行上传和读取。这里另测两个场景线程的创建、首次物理步骤和销毁，与第三个线程注册和释放独立材质的组合。每个线程独占其全部场景、演员和材质，只共享 SDK、Vulkan 上下文和 CPU 调度器。

- 第 1、3 等轮次让 PGS 和 TGS 同时进入各个阶段。第 2、4 等轮次先建 TGS 场景，让首次模拟与 PGS 场景创建重叠，再让 TGS 销毁与 PGS 首次模拟重叠。
- 每个场景创建前、后各注册一种材质，分别用于一组球和支撑箱。释放应用侧材质引用，保留形状引用。交替使用 0 和 0.9 恢复系数，检查首步球速能区分弹跳和无弹跳。该检查用来检测材质表错误，不能替代 CUDA 数值比较。
- 每个阶段并发进行 32 次额外材质注册与释放，阶段之间由三个参与者会合。只在会合点核对场景和材质数。所有线程退出后检查 SDK 错误、设备和映射缓冲区计数，销毁后检查分配计数。
- `overlap_create`、`overlap_step`、`overlap_close` 记录一次材质创建和释放前后均观测到对应阶段活动的次数。创建阶段包含场景插入几何，关闭阶段包含释放演员，计数不证明进入了具体锁或实现了 GPU 重叠。为零时需单独复查实际调度。总时限 180 秒，超时退出码 124。

在 Windows x64 MSVC 终端执行。每次使用新输出目录。若仅构建，可加 `-BuildOnly`。轮次范围为 1 到 32，推荐至少 2 轮以覆盖两种顺序。

```powershell
& ./physx/tests/vulkan/SceneMaterialRegression.ps1 -Build $build -Output ./material-run -Cycles 4 -Device 0
& ./physx/tests/vulkan/SceneMaterialRegression.ps1 -Build $build -Output ./material-check -Cycles 4 -Device 0 -Check
```

`-Check` 开启 Vulkan 验证层与同步验证。默认四轮时预期 8 个场景、8 次首次步骤、384 次第三线程材质注册与释放。测试不输出性能分数。
