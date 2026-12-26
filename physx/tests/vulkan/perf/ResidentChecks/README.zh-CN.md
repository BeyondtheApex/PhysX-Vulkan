# Vulkan 刚体驻留数据回归

本包串行执行 13 个正确性测试。运行机需要 Windows x64、MSVC 运行库、Vulkan 驱动和 Python 3.9 或更新版本。无需联网、CUDA 或第三方 Python 包。

## 构建与运行

在已配置 Vulkan SDK 的 x64 MSVC 开发者 PowerShell 中，进入本源码目录。用实际路径替换示例中的构建目录和新输出目录。构建目录下应有 `lib/bin/win.x86_64.vc143.md/release`。指定 `-Runtime` 可从单独目录取同一次构建的四个 DLL。

```powershell
.\Build.ps1 -Build D:\build\vk -Output D:\bundle
python -IB D:\bundle\ResidentChecks.py --out D:\results\run1 --device 0
python -IB D:\bundle\ResidentChecks.py --out D:\results\sync1 --device 0 --validation
python -IB D:\bundle\ResidentChecks.py --verify D:\results\run1 --bin D:\bundle
```

离线设备只需复制整个输出包。省略 `--device` 时自动选卡，`--uuid` 可限定 32 位十六进制设备 UUID。`--timeout` 为每项超时秒数，默认 300。仅 `--validation` 需要安装 Khronos 验证层，此模式同时请求同步验证。每次运行使用新结果目录，返回码 0 表示所有检查通过。

## 测试依据

- Accel 用 8209 体运行 96 帧，PGS、TGS 和 TGS 每迭代外力各跑 0、4、8 个工作线程。检查密集、稀疏、空帧、保留和清空后的逐体线速度、角速度及相应加速度。
- Sweep 用 8194 体运行 80 帧，中途删除并逆序重插部分刚体。PGS 和 TGS 各验证每帧位姿、配对端点与事件，预期找到 16388 次、持续 131104 次、丢失 16388 次。
- LeanContacts 用 Direct 模式在稀疏节点中验证 4097 对球盒接触，覆盖容量不足、异步信号量、接触读回布局与两次拷贝一致性。PGS 和 TGS 各保存 4097 行、每行 140 字节的接触数据。离线重解字段，检查形状编号顺序、接触片、法线、球位置集合、穿透、法向冲量和摩擦锚点。几何附加检查允许法线分量偏差小于 1e-5、位置与分离距离偏差小于 1e-4 个场景单位。客户端原始检查照常执行。

保留整个结果目录，包括 `result.json`、每项日志和两份接触数据。可在另一台电脑上使用相同版本的运行器执行 `--verify`，此模式不启动 GPU。`--bin` 另行比对原包。SHA-256 校验同一次运行的文件完整性，不要求不同机器或求解器的接触数据散列相同。失败记录和超时日志也会保留。此包不测性能，也不能独立证明线程间不存在数据竞争。
