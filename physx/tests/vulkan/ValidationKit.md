# PhysX 5.9.1 Vulkan 离线 GPU 回归

目标机需要 Windows x64、Microsoft Visual C++ x64 运行库、Python 3.10 或更新版本、Vulkan 1.2 硬件驱动和 Khronos 验证层。可通过 Vulkan SDK 安装验证层。解压到可写目录。无需 CUDA、MSVC 编译器、Slang 或 Python 第三方包。

请先通过可信渠道核对整个 zip 的 SHA-256。包内清单用于发现损坏，无法认证发布者。只运行可信来源的程序。

```powershell
python -I Validate.py --verify-only
python -I Validate.py
```

默认优先选择独显，并测试应用直接调用 `PxPhysics::createScene` 的隐式上下文路径。多显卡机器可通过 `vulkaninfo --summary` 查看枚举顺序，然后额外运行 `python -I Validate.py --device 1` 等命令。显式索引从 0 开始。指定设备时，独立场景上下文也在该卡上创建。找不到硬件时测试失败。

每次运行创建独立的 `results-*` 目录。查看 `result.json` 中四个 GPU 进程的 GPU 名称、UUID、厂商、设备和驱动版本，及各步骤的退出码、校验标记和耗时。UUID 是硬件标识，分享日志时请考虑隐私。程序不上传数据。保留 `bp.log`、`compare.log`、`resources.log`、`particles.log` 和 `tgs.log` 以定位差异。单个进程超过 30 分钟计为失败。

`particles.exe` 对比原版 CUDA 粒子预积分、网格哈希、稳定排序、双向索引、单元范围、自碰撞邻域、材料、密度、表面法线、弥散势、Jacobi 约束、接触冲量及连续多轮速度与位置更新，要求这组输入下的所有状态和工作区逐位一致。原始 CUDA 首个邻居的速度读取使用了第二个邻居的索引。速度散度单独报告原始差异，并与只修正这一处读取的 CUDA 对照逐位比较。连续测试检查 12 组共 60 轮后的状态，另有求解与更新失败时的写回边界测试。另测 32 组子步推进、速度混合、速度修正和按原始顺序回写。12 组组合测试从预积分开始，覆盖粒子间接触和回写。该测试尚未覆盖完整粒子系统。

`resources.exe` 独立编译同一版本的上下文与计算管线，模拟 17 次创建失败，验证恢复后的实际 GPU 计算。故障钩子只存在于该测试程序。

参考文件由原版 CUDA 在固定测试集上产生，版本与文件哈希见 `manifest.json`。检查通过仅代表现有回归门槛通过。请单独核对日志中的 SDF、分区池和多关节体耦合差异。此包不包含性能认证、长期压力测试、源码或完整 SDK。构建时的静态 SPIR-V 检查也不在目标机重复执行。
