# SPDX-License-Identifier: Apache-2.0
# x64 MSVC developer shell. No GPU access. Run.py alternates the built backends.
param(
    [Parameter(Mandatory=$true)][string]$Build,
    [Parameter(Mandatory=$true)][string]$Output,
    [string]$Sdk="$PSScriptRoot/../../../..",
    [string]$Side,
    [string]$Baseline
)
$ErrorActionPreference='Stop'
if(Test-Path -LiteralPath $Output){ throw 'Use a fresh output directory' }
$src=(Resolve-Path -LiteralPath $Sdk).Path
$test=Join-Path $src 'tests/vulkan'
if(!(Test-Path -LiteralPath "$test/perf/Animation.slang")){throw 'Sdk must be the physx source directory'}
if(!(Test-Path -LiteralPath "$env:VULKAN_SDK/Lib/vulkan-1.lib")){throw 'Set VULKAN_SDK'}
function Get-ConsumerBin([string]$tree) {
    return (Resolve-Path -LiteralPath "$tree/lib/bin/win.x86_64.vc143.md/release").Path
}
$bin=Get-ConsumerBin $Build
$dest=(New-Item -ItemType Directory -Path $Output).FullName
$stem="$dest/AnimationBench"
# Apply only to a local copy. The SDK, official CUDA client and existing
# Vulkan workloads stay untouched. Normalize CRLF on both patch and input.
$utf8=[Text.UTF8Encoding]::new($false)
$patch="$dest/SceneConsumer.patch"
foreach($inputFile in @("$test/perf/AnimationBench.cpp","$PSScriptRoot/SceneConsumer.patch")){
    $leaf=[IO.Path]::GetFileName($inputFile)
    [IO.File]::WriteAllText("$dest/$leaf",[IO.File]::ReadAllText($inputFile).Replace([string][char]13,''),$utf8)
}
& git -C $dest apply --no-index --whitespace=error --include=AnimationBench.cpp '--include=*/AnimationBench.cpp' $patch
if($LASTEXITCODE -or !(Select-String -LiteralPath "$stem.cpp" -SimpleMatch 'MATRIX_SHA256')){
    throw 'Consumer patch did not match the local AnimationBench client'
}
$flags=@('/nologo','/utf-8','/O2','/MD','/EHsc','/std:c++17','/W4','/WX','/DNDEBUG','/DDISABLE_CUDA_PHYSX','/DPX_SUPPORT_VULKAN_PHYSX=1',
    "/I$src/include","/I$test","/I$test/perf","/I$env:VULKAN_SDK/Include",
    "$stem.cpp","/Fo$stem.obj","/Fe$stem.exe",
    '/link',"/IMPLIB:$stem.lib","/LIBPATH:$bin",'PhysX_64.lib','PhysXFoundation_64.lib','PhysXCommon_64.lib',
    'PhysXCooking_64.lib','PhysXExtensions_static_64.lib','bcrypt.lib',"$env:VULKAN_SDK/Lib/vulkan-1.lib")
& cl.exe @flags *> "$stem.build.log"
if($LASTEXITCODE){Get-Content "$stem.build.log" -Tail 12; throw 'Build failed'}
& "$test/perf/BuildAnimation.ps1" -Output $dest -ShaderOnly
$imports=& dumpbin.exe /nologo /imports "$stem.exe"
if($LASTEXITCODE -or ($imports -match 'PxReadVulkanSceneBatch')){throw 'Unexpected static batch dependency'}
$manifest=[ordered]@{compiler=$env:VCToolsVersion;source=(Get-FileHash -LiteralPath "$stem.cpp").Hash;patch=(Get-FileHash -LiteralPath $patch).Hash;files=@{}}
function Add-ConsumerRuntime([string]$From,[string]$Prefix,[bool]$SupportsBatch) {
    $folder=Get-ConsumerBin $From
    $exports=& dumpbin.exe /nologo /exports "$folder/PhysX_64.dll"
    if($LASTEXITCODE -or ($SupportsBatch -and !($exports -match '\sPxReadVulkanSceneBatch\s*$'))){throw "Missing batch export in $folder"}
    foreach($kind in @('frame','snapshot')){
        foreach($mode in @('separate','batch')){
            if(!$SupportsBatch -and $mode -eq 'batch'){continue}
            $name=$Prefix+$mode
            if($kind -eq 'snapshot'){$name+='_snapshot'}
            $target=(New-Item -ItemType Directory -Path "$dest/$name").FullName
            Copy-Item -LiteralPath "$stem.exe","$dest/Animation.spv" -Destination $target
            foreach($lib in @('PhysX_64','PhysXFoundation_64','PhysXCommon_64','PhysXCooking_64')){
                Copy-Item -LiteralPath "$folder/$lib.dll" -Destination $target
            }
            [IO.File]::WriteAllText("$target/consumer.mode","$mode $kind",[Text.Encoding]::ASCII)
            foreach($file in (Get-ChildItem -LiteralPath $target -File)) {
                $manifest.files["$name/$($file.Name)"]=(Get-FileHash -LiteralPath $file.FullName).Hash.ToLowerInvariant()
            }
        }
    }
}
Add-ConsumerRuntime $Build '' $true
if($Side){Add-ConsumerRuntime $Side 'side_' $true}
if($Baseline){Add-ConsumerRuntime $Baseline 'old_' $false}
[IO.File]::WriteAllText("$dest/consumer.json",($manifest|ConvertTo-Json -Depth 4),[Text.UTF8Encoding]::new($false))
Write-Output "Prepared one executable and shader for all consumer modes under $dest"
