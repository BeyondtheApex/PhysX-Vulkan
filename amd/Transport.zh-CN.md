# 将完整 PhysX 源码和实验数据带到离线机器

在联网 Windows 机器上，从可信 main 源码目录执行。需要 Python 3.10+、Git 和已能下载公开附件的 GitHub CLI。生成目录须为新路径。

```powershell
python -IB amd/PrepareOffline.py --development --out D:\transfer
```

脚本从公开远端取 main、官方 CUDA、两个 Vulkan 历史分支和 M210、M216 至 M219 的历史标签。它逐一校验冻结提交，分别校验 main 和预览版的 PhysX 源码树，并核对集成提交的祖先关系。收据 `physx_trees` 列出两棵树，`binary_source` 标明发布包仍对应 89cc79b。维护者改动 `physx/` 后需先完成回归，再更新 PrepareOffline.py 的 REVIEWED_TREE。用旧脚本遇到源码版本不符时，请核对物理源码和打包工具的版本。

加上 `--development` 会同时带上 dev-residency、exp-sparse-contacts、exp-particle-vector、amd-parity-9070 和 integration-vulkan。仅取这些公开引用，不读取本地改动。它用 GitHub CLI 获取三个预览包和额外场景包及两份校验表，按当前仓库中的 SHA-256 检查文件。若六个附件已经下载，可追加 `--assets D:\downloads`，此时只联网取 Git 数据。源码保存在 PhysX-Vulkan.bundle 中，脚本在临时空目录离线克隆并检查连通性。与上游无关的其他组件所需的 LFS 大文件不在包中。

只有最后打印 Ready 且退出 0 才表示收集成功。把屏幕上的 transport.json SHA-256 **单独记录**。复制整个 transfer 文件夹，包括 transport.json、bundle 和 assets。目标机器需要 Git 解包，运行预编译版本时可先在联网机器上完成下方克隆，再复制源码和 assets。编译工具、驱动、验证层、Python 和运行库需另备，见[重建指南](Rebuild.zh-CN.md)。无需 CUDA。

在目标机 PowerShell 中执行。核对清单摘要后才读取其中的文件名。

```powershell
Set-Location D:\transfer
$ErrorActionPreference = 'Stop'
$trusted = Read-Host 'Enter the SHA-256 recorded on the source machine'
if ((Get-FileHash transport.json -Algorithm SHA256).Hash -ne $trusted.Trim()) { throw 'receipt mismatch' }
$receipt = Get-Content -Raw transport.json | ConvertFrom-Json
foreach ($file in $receipt.sha256.PSObject.Properties) {
    if ((Get-FileHash -LiteralPath $file.Name -Algorithm SHA256).Hash -ne $file.Value) { throw $file.Name }
}
$env:GIT_LFS_SKIP_SMUDGE = '1'
git clone -b main .\PhysX-Vulkan.bundle .\source
if ($LASTEXITCODE -or (git -C source rev-parse HEAD) -ne $receipt.commits.'refs/heads/main') { throw 'source checkout' }
if ((git -C source rev-parse HEAD:physx) -ne $receipt.physx_trees.main) { throw 'source tree mismatch' }
Set-Location source
python -IB amd/RunAMD.py --assets ..\assets --mode verify --out D:\verify01
if ($LASTEXITCODE) { throw 'archive verification' }
python -IB amd/RunAMD.py --assets ..\assets --mode inventory --device 0 --require-amd --out D:\inventory01
if ($LASTEXITCODE) { throw 'GPU inventory failed' }
```

按[验证与性能指南](README.zh-CN.md)确认设备名及 UUID，随后执行严格回归和计时。包内 CUDA 对照和 NVIDIA 计时来自原机，在 AMD 机器上只执行 Vulkan。保留原始返回值及首次异常。若需回退，在 source 内使用 `git worktree add --detach ../m210 physx-5.9.1-vulkan-baseline-m210`。bundle 克隆的 origin 指向本地文件，离线阶段无需改为网络地址。若要提交改动，请另开开发分支并记录基础提交。

在 source 内用 `git switch -c amd-local main` 从经过审查的合并版开始适配。先记录预览版原始结果，再按[重建指南](Rebuild.zh-CN.md)编译 main。用 [MeasureBuild.py](MeasureBuild.zh-CN.md) 同机交替测量新构建与预览版。两个 exp 分支及 dev-residency 已有相应改动进入集成历史，保留用于独立复现，不能叠加其测量收益。每个版本都需要单独的构建目录。
