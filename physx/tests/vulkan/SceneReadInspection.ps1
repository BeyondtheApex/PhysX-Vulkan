# SPDX-License-Identifier: Apache-2.0
# Run in an x64 MSVC developer shell after a Vulkan SDK Release build.
param(
    [Parameter(Mandatory=$true)][string]$Build,
    [Parameter(Mandatory=$true)][string]$Output,
    [switch]$Reuse,
    [switch]$Batch,
    [switch]$Timing,
    [switch]$Timeline,
    [uint32]$Device
)
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath $Build).Path
$src=(Resolve-Path -LiteralPath "$PSScriptRoot/../..").Path
$bin=Join-Path $root 'lib/bin/win.x86_64.vc143.md/release'
if (!(Test-Path -LiteralPath "$bin/PhysX_64.dll")) { throw 'Build the PhysX Vulkan shared target first.' }
if (!$env:VULKAN_SDK) { throw 'Set VULKAN_SDK to an installed Vulkan SDK.' }
if (!(Test-Path -LiteralPath $Output)) { $null=New-Item -ItemType Directory -Path $Output }
$stem=Join-Path (Resolve-Path -LiteralPath $Output).Path 'SceneReadInspection'
if (Test-Path -LiteralPath "$stem.log") { throw 'Select a fresh output folder.' }
$flags=@('/nologo','/EHsc','/MD','/O2','/fp:precise','/std:c++17','/W4','/WX','/DNDEBUG',
         '/DDISABLE_CUDA_PHYSX','/DPX_SUPPORT_VULKAN_PHYSX=1',
         "/I$src/include","/I$env:VULKAN_SDK/Include",
         "$PSScriptRoot/SceneReadInspection.cpp","/Fo$stem.obj","/Fe$stem.exe")
$libs=@('/link',"/IMPLIB:$stem.lib","/LIBPATH:$bin",'PhysX_64.lib','PhysXFoundation_64.lib',
        'PhysXExtensions_static_64.lib','PhysXCommon_64.lib','PhysXPvdSDK_static_64.lib',"$env:VULKAN_SDK/Lib/vulkan-1.lib")
& cl.exe @flags @libs
if ($LASTEXITCODE) { throw 'Scene inspection regression build failed.' }
$priorPath=$env:PATH
$priorLayers=$env:VK_ADD_LAYER_PATH
try {
    $env:PATH="$bin;$priorPath"
    $env:VK_ADD_LAYER_PATH="$env:VULKAN_SDK/Bin"
    $mode=if($Timeline){'--timeline'}elseif($Reuse){'--reuse'}elseif($Batch){'--batch'}elseif($Timing){'--timing'}else{'--validate'}
    $options=@($mode)
    if ($PSBoundParameters.ContainsKey('Device')) { $options+=@('--device',$Device) }
    & "$stem.exe" @options *> "$stem.log"
    if ($LASTEXITCODE -or (Select-String -Path "$stem.log" -Pattern 'VUID-|SYNC-HAZARD|Validation Error|Validation Warning')) {
        Get-Content "$stem.log" -Tail 20
        throw "Scene inspection regression failed ($LASTEXITCODE)."
    }
    Get-Content "$stem.log" -Tail 4
} finally {
    $env:PATH=$priorPath
    $env:VK_ADD_LAYER_PATH=$priorLayers
}
