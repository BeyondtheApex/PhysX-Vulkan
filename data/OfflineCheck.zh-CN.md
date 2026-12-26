# 89cc79b 离线包的原机复核

平台为 Windows 11 x64、RTX 3070 Laptop、MSVC 14.44。未在 AMD 或 Intel 实测。所有结果仅对应预览 PhysX 树 21fb7e982506874b5d74adcb72576ce5c2282136。开发分支另行测量。详见[重建文件的导入表、哈希和核对记录](OfflineCheck.json)。

## 两条路径

* 重新克隆公开仓库，以 57db9199 的工具、GitHub 提供的参考包、VulkanOnly 和 OfflineReference 重建。校验 264 份 CUDA 参考，完成 179 项。原生回归退出 1，39 条客户端差异警告与已发布集合相同。175 个程序、4 个 DLL 的直接导入表均未发现 CUDA 和 PhysXGpu。抽查粒子运行时模块包含 Vulkan 加载器和验证层，未见 CUDA。这里有 NVIDIA 驱动，不能以此代替纯 AMD 系统实测。
* 从下载的验证包在同一台机器执行 RunAMD.py validation。179 项完成，严格结果仍失败。包装器返回 10。39 项客户端差异及 compare、particles、tgs 三项失败与已记录集合一致。无新增失败、客户端摘要变化、FEM 汇总变化或步骤错误。回传包 196 个清单条目和 179 份日志核验成功，原始失败保留。

## 逐项比较

* 重建产生的 150 个 SPIR-V 模块与预览构建逐字节相同。两条路径的 bp.trace、scene.trace、scene.trace.direct、particle-scene-v4.trace 均与原机记录逐字节一致。粒子轨迹共 7,324,400 字节，与 CUDA 参考也逐字节一致。轨迹仅覆盖相关采集区间。
* 对照[原机完整日志](RTX3070.logs.json)，重建版只出现 35 条计时行变化。粒子 1、SDF 生成 23、多关节体 11。CompareLogs 保留原始差异行。只对计时字段另作归类，仍核对各行计数。
* 下载版另有一处非计时变化。surface_particle_routing 共 263,552 个数值，超过原容差均为 0，最大绝对误差从 2.98023224e−8 变为 0。M210 原机记录为 0，M216 和 M219 为 2.98023224e−8。保留日志对比返回 1。汇总本身无法确定首次差异来源。
* 本地 DLL 相对发布 DLL 另做 quick 冒烟配对。两输入四进程均完成，使用同一显卡。回传包中 202 个条目和 179 份原生日志核验成功。MeasureBuild 仍返回 10。5 万体缓存 Direct 末态摘要相同。solid/8/pgs 的 checksum 为 132703.50176350612 与 132703.49889269262，vmax 为 0.00163909735 与 0.00166526588。历史预览八轮 vmax 分布为 0.00162304472 至 0.00165991508。本地值略超出该历史范围。未取得首差所在的迭代和具体原因，保留复核项，不修改容差。单轮数据不作性能判定。

## 离线复现

按[整套迁移](../amd/Transport.zh-CN.md)准备源码与六个附件。依次运行[发布包](../amd/README.zh-CN.md)、[本地重建](../amd/Rebuild.zh-CN.md)与[配对测量](../amd/MeasureBuild.zh-CN.md)。保留 results-* 和原始退出码。使用 CompareLogs.py 比较两套输出，VerifyResult.py 检查回传 ZIP。可独立复核[布料高度场差异](../amd/SurfaceHeight/README.zh-CN.md)。
