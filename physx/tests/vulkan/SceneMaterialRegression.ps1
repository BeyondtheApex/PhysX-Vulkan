# SPDX-License-Identifier: Apache-2.0
# Windows x64 MSVC developer shell. Use the matching no-CUDA release SDK.
param(
    [Parameter(Mandatory=$true)][string]$Build,
    [Parameter(Mandatory=$true)][string]$Output,
    [string]$Sdk="$PSScriptRoot/../..",
    [uint32]$Device=0,
    [ValidateRange(1,32)][int]$Cycles=4,
    [switch]$Check,
    [switch]$BuildOnly
)
$ErrorActionPreference='Stop'
$src=(Resolve-Path -LiteralPath $Sdk).Path
$bin=(Resolve-Path -LiteralPath "$Build/lib/bin/win.x86_64.vc143.md/release").Path
if (!(Test-Path -LiteralPath "$bin/PhysX_64.dll")) { throw 'Build the Vulkan SDK first' }
if (!(Test-Path -LiteralPath "$env:VULKAN_SDK/Lib/vulkan-1.lib")) { throw 'Set VULKAN_SDK' }
if (Test-Path -LiteralPath $Output) { throw 'Use a fresh output directory' }
$dest=(New-Item -ItemType Directory -Path $Output).FullName
$stem="$dest/SceneMaterialRegression"
$flags=@('/nologo','/utf-8','/EHsc','/MD','/O2','/fp:precise','/std:c++17','/W4','/WX','/DNDEBUG',
    '/DDISABLE_CUDA_PHYSX','/DPX_SUPPORT_VULKAN_PHYSX=1',
    "/I$src/include","/I$src/tests/vulkan","/I$env:VULKAN_SDK/Include",
    "$PSScriptRoot/SceneMaterialRegression.cpp","/Fo$stem.obj","/Fe$stem.exe",
    '/link',"/IMPLIB:$stem.lib","/LIBPATH:$bin",'PhysX_64.lib','PhysXFoundation_64.lib',
    'PhysXExtensions_static_64.lib','PhysXCommon_64.lib','PhysXPvdSDK_static_64.lib',"$env:VULKAN_SDK/Lib/vulkan-1.lib")
& cl.exe @flags *> "$stem.build.log"
if ($LASTEXITCODE) { Get-Content "$stem.build.log" -Tail 15; throw 'Compilation failed' }
foreach($lib in @('PhysX_64','PhysXCommon_64','PhysXFoundation_64','PhysXCooking_64')){
    Copy-Item -LiteralPath "$bin/$lib.dll" -Destination $dest
}
if ($BuildOnly) {return}
$priorLayers=$env:VK_ADD_LAYER_PATH
$priorSync=$env:VK_LAYER_VALIDATE_SYNC
try {
    $mode='run'
    if ($Check) {
        $env:VK_ADD_LAYER_PATH="$env:VULKAN_SDK/Bin"
        $env:VK_LAYER_VALIDATE_SYNC='1'
        $mode='check'
    }
    & "$stem.exe" $mode $Cycles --device $Device *> "$stem.log"
    $status=$LASTEXITCODE
    $status | Set-Content "$stem.exit.txt"
    Get-Content "$stem.log" -Tail 8
    if ($status -or (Select-String -LiteralPath "$stem.log" -Pattern 'VUID-|SYNC-HAZARD|Validation Error|Validation Warning') -or
        !(Select-String -LiteralPath "$stem.log" -Pattern '^PASS independent Vulkan scene and material lifetimes')) {
        throw "Scene and material regression failed. See $stem.log"
    }
} finally {
    $env:VK_ADD_LAYER_PATH=$priorLayers
    $env:VK_LAYER_VALIDATE_SYNC=$priorSync
}
