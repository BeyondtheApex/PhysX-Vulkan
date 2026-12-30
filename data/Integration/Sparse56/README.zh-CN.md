# 周期唤醒与碰撞的宽相留出测试

本目录保留此次重测所用的 sparse56 客户端源码。它补充公开 19 项留出包，每次使用独立滑道上的球对。每帧以不同于物理布局及创建顺序的排列启动其中一批。初速 3.75 m/s，步长 1/60 秒，恢复系数 0.70。第 17 步观察受击方的位置和速度，满 20 步后放回并显式休眠，每 96 帧反转发射方向。应用编辑和状态检查在计时区域外，计入完整 simulate 与 fetchResults。

在 MSVC x64 开发者终端、仓库根目录中执行。使用同机独立构建的两个 Vulkan SDK。输出均指向新的目录。

```powershell
pwsh -NoProfile -File data/Integration/Sparse56/Build.ps1 -Build D:\new\run\vk -Baseline D:\old\run\vk -Output D:\sparse
$perf='physx/tests/vulkan/perf'
$cases='broad:15000','broad:50000','broad:15000:tgs','broad:50000:tgs'
python -IB "$perf/Run.py" --root D:\sparse --backends control current --device 0 --mode check --warmup 32 --frames 96 --rounds 1 --cases @cases --out D:\check56
python -IB "$perf/Run.py" --root D:\sparse --backends control current --device 0 --mode time --warmup 32 --frames 96 --rounds 6 --cases @cases --out D:\time56
python -IB "$perf/Assess.py" D:\time56 --base control --test current
```

检查时核对两侧 `Regression GPU`、128 个连续的 `FRAME47` 以及 `STATE`。任何进程失败均应先复查原日志。计时不采集逐帧签名。保持场景规格，不能将应用显式休眠当作自然休眠或据此推断所有刚体场景。
