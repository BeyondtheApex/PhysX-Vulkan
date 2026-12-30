# RX 9070 XT 离线验证与性能复测

**要测合并后的 main，请按[本地重建与集成专项](Integration.zh-CN.md)执行。** 包括新场景接口、粒子和布料测试，以及同机运行新 DLL 的 20 个常规场景与 19 个留出场景。下方发布附件的程序仍是预览版。

适用于 Windows x64 的 vulkan-89cc79b-preview 预发布版本。工具也可在其他 Vulkan GPU 上运行。当前参考机为 NVIDIA GeForce RTX 3070 Laptop GPU，尚无 AMD 或 Intel 实测结论。

## 离线准备

推荐先按[整套迁移](Transport.zh-CN.md)一次收齐源码、分支标签和六个附件。只需要预编译验证和计时也可手工获取下列四个附件。

从可信发布页下载同一版本的四个文件，放在同一目录，保留原名和压缩格式。

* PhysX-Vulkan-89cc79b-candidate-sdk.zip
* PhysX-Vulkan-89cc79b-candidate-validation.zip
* PhysX-Vulkan-89cc79b-candidate-performance.zip
* SHA256SUMS.txt

从核实过的当前 `main` 取得 amd/RunAMD.py、amd/RTX3070.json 和 data/SHA256SUMS.txt，保留相对路径。预览版提交 `89cc79bd` 没有这些工具。若要复核返回包或重建集成版，请带上完整主分支源码。下载附件另放在独立目录，不要用附件中的清单替换仓库清单。脚本以仓库 data/SHA256SUMS.txt 为校验依据，逐项核对两份清单及三个实际文件，兼容 CRLF 和 LF。全部匹配后才解压和运行包内程序。

需要 Python 3.10 或更新版本、Microsoft Visual C++ x64 运行库、支持 Vulkan 1.2 及后端所需功能的驱动。validation 和 full 还需要安装 Khronos 验证层，建议断网前装好 Vulkan SDK。verify 不使用 GPU。无需 CUDA、编译器、Python 第三方包或网络。脚本只在本机读写。

建议使用本地 SSD 和较短路径，为每次运行预留至少 10 GB 空间。264 个 CUDA 对照文件解压后约 2 GB。每次复测使用新目录，原始压缩包和参考数据保持不变。脚本会核验三个包的 SHA-256、版本、SDK 内部清单、候选 DLL 一致性、验证包和性能包清单及历史参数。清单用于发现下载或复制损坏，应另行核实发布来源。

## 首次实机运行

下面假设从仓库根目录启动 PowerShell，发布附件位于 D:\packages。脚本以自身所在目录读取 RTX3070.json，命令中的设备索引和路径可按需修改。

    python -IB amd/RunAMD.py --assets D:\packages --mode verify --out D:\verify01
    python -IB amd/RunAMD.py --assets D:\packages --mode inventory --device 0 --out D:\gpu01

inventory 用不带验证层的 1000 刚体单帧确认实际执行设备，输出 actual_gpu，含厂商、设备、驱动、Vulkan API 版本、UUID 和名称。物理设备索引从 0 开始，默认 0。多 GPU 设备可运行 vulkaninfo --summary 查看顺序，再用对应索引重试。核对名称确实为 RX 9070 XT。--require-amd 拒绝厂商编号不是 1002 的设备，不能区分独显和集成显卡。

    python -IB amd/RunAMD.py --assets D:\packages --mode quick --device 0 --require-amd --out D:\quick01
    python -IB amd/RunAMD.py --assets D:\packages --mode full --device 0 --require-amd --out D:\amd01
    $LASTEXITCODE

* quick 只跑 PGS 的 8 个 FEM 体和 5 万体缓存 Direct 读取，各一轮，保留历史预热和帧数，不作统计推断。
* full 先调用原始 Validate.py 完成严格验证，再执行完整 20 组性能对照。即使严格验证非零，仍继续收集性能数据。
* validation 或 performance 可单独执行上述两段。没有验证层时可先运行 performance，须记录尚未完成严格验证。所有涉及 GPU 的模式均先做单帧设备探测。
* 计时期间关闭外部验证层、分析器和其他 GPU 作业。记录驱动、散热、功率模式、显示负载和是否降频。一次只运行一个实例。

## 退出码与严格判定

|退出码|含义|
|---:|---|
|0|所选步骤成功。verify、inventory、quick、performance 不包含严格回归。|
|10|原始严格验证失败，失败项及下述摘要与 M210 既有记录吻合。仍为非零失败。|
|11|出现不同的严格结果、缺失记录、验证标记、设备不一致或严格验证未完整结束。部分旧项转为通过也会记录变化。|
|12|至少一项性能运行、设备核对或配对分析失败。若严格验证同时失败，另查 validation.classification。|
|13|文件、环境、设备探测、前置验证失败或运行中断。命令参数错误由 Python 返回 2。|

RTX3070.json 来源于原始 M210 审计和 89cc79b 实机记录，含两版一致的 179 个检查名称、39 项客户端差异摘要、particles、compare、tgs 三组 stock 计数、65 条 FEM 比较结果及来源文件摘要。代码 10 要求原判定为失败且返回 1、只有这 42 项失败、没有缺项或验证错误、同一 GPU、客户端摘要行和 stock、FEM 结果一致。它只能说明汇总符合既有记录，不能排除更早发生的轨迹偏离。不会改写原始退出码、失败结果或容差。发生变化时先查 new_failed、step_errors、changed_client_summaries、changed_fem 和 first_particle_difference。

## 性能与结果回传

性能包用原始 Run.py 在本地交替执行 M210 和候选，通过 Assess.py 计算候选除以 M210 的配对帧时比和区间。每项 8 轮，Direct 组 12 轮。保留实测原始帧、分位数、末态和变化字段。20 项为预发布专项，不能替代完整 SDK 验收。RTX3070.json 的 timing.reference 和 timing.candidate 为原机 CUDA 和候选的进程帧均中位数，单位微秒。跨机时间比仅用于描述，不能证明 AMD 上的优化收益。新设备上的性能偏慢或状态字段差异需单独复核，性能脚本退出 0 只说明数据采集与分析成功。

输出目录旁生成同名 zip，包含 summary.json、result-sha256.json、调用和退出状态、原始日志、性能记录及严格验证生成的 results-* 目录。严格验证原始判定见 runtime/validation/results-*/result.json。完整 SDK、输入参考文件及重复压缩包不放入回传包。若突然断电或磁盘已满，请保留整个输出目录。回传前注意日志内的本地路径和设备 UUID。遇到失败请保留首次结果，在新目录重试，连同设备状态和复现步骤一起交给分析人员。
修改源码后请使用 main 分支的[离线重建与原始回归](Rebuild.zh-CN.md)，无需在 AMD 设备安装 CUDA。

如发现粒子轨迹差异，请看[定位粒子首差](FirstDifference.zh-CN.md)。即使本地重建在粒子检查处提前退出，也可以离线比较完整轨迹，定位到首个不同的 32 位字。


## 离线逐行比较 179 份日志

[原机日志](../data/RTX3070.logs.json)保留 89cc79b 在 RTX 3070 Laptop 上严格回归产生的 9,104 行，包括警告、严格失败和原始文件 SHA-256。仓库副本按行保存，去掉了构建根路径和设备 UUID。请将这些行作为定位线索。计时数据以独立性能测试为准。

等进程结束后，在仓库根目录选用对应命令。可以指定实际日志目录，或让脚本在结果根目录查找。若有两轮回归，请明确指定其中一个日志目录。

```powershell
python -IB amd/CompareLogs.py --logs results/check --out results/preview-lines.json
python -IB amd/CompareLogs.py --logs D:\rebuild01\run\vk --out D:\rebuild01\local-lines.json
```

工具在结果中另存实际 GPU 行，按测试比较其余输出。源文件绝对路径只保留 physx 子树，标号从第一行非设备信息算起。first 保留首次差异，first_non_timing 仅略过 Vulkan case 的毫秒数、Dense particle contacts 的微秒采样和 Articulation device local / timeline 的 mean 微秒数，保留所有数值误差、计数和失败记录。各程序在本机输出的完整日志及原始退出码仍须保留，结果中含设备信息，公开分享前请检查。

* 退出 0 表示所有预期日志均在且未检出非计时差异。原版已有严格失败，因此日志相同也不能证明验收通过。
* 退出 1 表示非计时文本有变化。请结合原始验证结果和数据定位差异。
* 退出 2 表示文件缺失、设备不一致或其他输入错误。中途读取未写完的日志会产生误报。

## 多 GPU 与回传检查

inventory 确认独显后，记录 actual_gpu 中 uuid= 后的 32 位十六进制值。RunAMD.py 与 MeasureBuild.py 的 GPU 模式均可追加 `--expect-uuid` 和该值。该选项与 `--require-amd` 可同时使用。设备索引由本机 Vulkan 枚举决定，不能把另一台电脑的索引或 UUID 复制过来。更换驱动、重启或改变设备配置后，请再次核对。

回传后执行 `python -IB amd/VerifyResult.py D:\amd01.zip`。该命令只读结果包，不执行其中的程序。它检查清单、文件摘要、设备标识和相应模式的日志覆盖。证据完整时保留原始返回码，包括 10 和 11。缺项、损坏、采集中断或旧版重建缺失原始证据时返回 2，请检查 JSON 中的 original_exit、missing_evidence 和原始 summary.json。校验包内摘要只能发现内容不一致，不能验证数据来源或把失败改判为通过。额外场景的 Offline54.py 使用独立的记录格式。

MeasureBuild.py 回传会包含原生回归的 179 份日志。执行过指定设备重放时，也会保留那一轮的日志。新版本 Rebuild.ps1 会同时记录重放报告和原始日志的 SHA-256。旧版重建缺少重放摘要时只能核查现有内容及设备，不能证明日志自生成以来未变。传送前请检查日志中可能存在的本地路径和设备信息。
