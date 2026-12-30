# SPDX-License-Identifier: Apache-2.0
# Run in an x64 MSVC developer shell. Can also test an earlier integrated build.
param(
    [Parameter(Mandatory=$true)][string]$Build,
    [Parameter(Mandatory=$true)][string]$Output,
    [uint32]$Device=0
)
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath $Build).Path
$src=(Resolve-Path -LiteralPath "$PSScriptRoot/../..").Path
$bin="$root/lib/bin/win.x86_64.vc143.md/release"
$modules=foreach($name in 'ParticleDensity','ParticleDensityLocal','ParticleSolve','ParticleProjectionLocal','ParticleSolveVector'){
    (Resolve-Path -LiteralPath "$root/vulkan/$name.spv").Path
}
if (!(Test-Path -LiteralPath "$env:VULKAN_SDK/Lib/vulkan-1.lib")) { throw 'Set VULKAN_SDK' }
if (Test-Path -LiteralPath $Output) { throw 'Use a fresh output directory' }
$out=(New-Item -ItemType Directory -Path $Output).FullName
$stem="$out/ParticleNormalRegression"
$flags=@('/nologo','/utf-8','/EHsc','/MD','/O2','/fp:precise','/std:c++17','/W4','/WX','/DNDEBUG',
        '/DDISABLE_CUDA_PHYSX','/DPX_SUPPORT_VULKAN_PHYSX=1',
        "/I$src/include","/I$src/source/vulkan","/I$env:VULKAN_SDK/Include",
        "$PSScriptRoot/ParticleNormalRegression.cpp","/Fo$stem.obj","/Fe$stem.exe",
        '/link',"/IMPLIB:$stem.lib","/LIBPATH:$bin",'PhysX_64.lib','PhysXFoundation_64.lib',
        'PhysXCommon_64.lib',"$env:VULKAN_SDK/Lib/vulkan-1.lib")
& cl.exe @flags *> "$stem.build.log"
if ($LASTEXITCODE) { throw "See $stem.build.log" }
$priorPath=$env:PATH
$priorLayers=$env:VK_ADD_LAYER_PATH
$priorSync=$env:VK_LAYER_VALIDATE_SYNC
try {
    $env:PATH="$bin;$priorPath"
    $env:VK_ADD_LAYER_PATH="$env:VULKAN_SDK/Bin"
    $env:VK_LAYER_VALIDATE_SYNC='1'
    & "$stem.exe" @modules "$stem.csv" --device $Device *> "$stem.log"
    $status=$LASTEXITCODE
    $status | Set-Content "$stem.exit.txt"
    Get-Content "$stem.log" -Tail 4
    if ($status -or (Select-String -LiteralPath "$stem.log" -Pattern 'VUID-|SYNC-HAZARD|Validation Error|Validation Warning') -or
        !(Select-String -LiteralPath "$stem.log" -Pattern '^PROBE rows=54 stale=0 status=0 finite_changes=0 unexpected=0')) {
        throw "Density/projection comparison failed. See $stem.log"
    }
} finally {
    $env:PATH=$priorPath
    $env:VK_ADD_LAYER_PATH=$priorLayers
    $env:VK_LAYER_VALIDATE_SYNC=$priorSync
}
