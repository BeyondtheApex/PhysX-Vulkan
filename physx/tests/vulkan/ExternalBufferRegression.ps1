# SPDX-License-Identifier: Apache-2.0
# Run from an x64 MSVC developer shell. Only this executable gets the fault hooks.
param(
    [Parameter(Mandatory=$true)][string]$Build,
    [Parameter(Mandatory=$true)][string]$Output,
    [string]$Sdk="$PSScriptRoot/../..",
    [uint32]$Device=0
)
$ErrorActionPreference='Stop'
$src=(Resolve-Path -LiteralPath $Sdk).Path
$bin=Join-Path (Resolve-Path -LiteralPath $Build).Path 'lib/bin/win.x86_64.vc143.md/release'
if (!(Test-Path -LiteralPath "$bin/PhysXFoundation_64.lib")) { throw "Missing PhysXFoundation_64.lib" }
if (!(Test-Path -LiteralPath "$env:VULKAN_SDK/Lib/vulkan-1.lib")) { throw "Set VULKAN_SDK" }
$dest=(New-Item -ItemType Directory -Path $Output).FullName
$stem="$dest/ExternalBufferRegression"
$flags=@('/nologo','/O2','/MD','/EHsc','/std:c++17','/W4','/WX','/DNDEBUG','/DDISABLE_CUDA_PHYSX','/DPX_PHYSX_CORE_EXPORTS',
    "/I$src/include","/I$src/source/vulkan","/I$src/tests/vulkan","/I$env:VULKAN_SDK/Include",
    "$PSScriptRoot/ExternalBufferRegression.cpp","/Fo$stem.obj","/Fe$stem.exe",
    '/link',"/IMPLIB:$stem.lib","/LIBPATH:$bin",'PhysXFoundation_64.lib',"$env:VULKAN_SDK/Lib/vulkan-1.lib")
& cl.exe @flags *> "$stem.build.log"
if ($LASTEXITCODE) { throw "Compilation failed. See $stem.build.log" }
$oldPath=$env:PATH
$oldLayers=$env:VK_ADD_LAYER_PATH
$oldSync=$env:VK_LAYER_VALIDATE_SYNC
try {
    $env:PATH="$bin;$oldPath"
    $env:VK_ADD_LAYER_PATH="$env:VULKAN_SDK/Bin"
    $env:VK_LAYER_VALIDATE_SYNC='1'
    & "$stem.exe" --device $Device *> "$stem.log"
    $status=$LASTEXITCODE
    $status | Set-Content "$stem.exit.txt"
    Get-Content "$stem.log" -Tail 5
    if ($status -or (Select-String -Path "$stem.log" -Pattern 'VUID-|SYNC-HAZARD|Validation Error|Validation Warning') -or
        !(Select-String -Path "$stem.log" -Pattern '^PASS external allocator')) {
        throw "External buffer regression failed. See $stem.log"
    }
} finally {
    $env:PATH=$oldPath
    $env:VK_ADD_LAYER_PATH=$oldLayers
    $env:VK_LAYER_VALIDATE_SYNC=$oldSync
}
