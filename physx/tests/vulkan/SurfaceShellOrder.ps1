# SPDX-License-Identifier: Apache-2.0
# Windows x64, Ninja Release, PhysX shared build and the Vulkan SDK.
# Run in an MSVC developer shell after building the PhysX target.
param(
    [Parameter(Mandatory=$true)][string]$Build,
    [Parameter(Mandatory=$true)][string]$Output,
    [uint32]$Device
)
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath $Build).Path
$src=(Resolve-Path -LiteralPath "$PSScriptRoot/../..").Path
$bin=Join-Path $root 'lib/bin/win.x86_64.vc143.md/release'
$obj=Join-Path $root 'sdk_source_bin/CMakeFiles/PhysX.dir/__/__/vulkan'
if (!(Test-Path -LiteralPath "$root/vulkan/SurfaceShellLocal.spv")) { throw 'Build PhysX with the local shell kernel first.' }
if (!$env:VULKAN_SDK) { throw 'VULKAN_SDK must point to an installed Vulkan SDK.' }
if (!(Test-Path -LiteralPath $Output)) { $null=New-Item -ItemType Directory -Path $Output }
$out=(Resolve-Path -LiteralPath $Output).Path
$stem=Join-Path $out 'SurfaceShellOrder'
if (Test-Path -LiteralPath "$stem.csv") { throw 'Choose a new output folder to preserve previous evidence.' }
$flags=@('/nologo','/EHsc','/MD','/O2','/std:c++17','/W4','/WX','/DNDEBUG','/DPX_PHYSX_STATIC_LIB',
         '/DDISABLE_CUDA_PHYSX','/DPX_SUPPORT_VULKAN_PHYSX=1',"/I$src/include","/I$src/source/vulkan",
         "/I$env:VULKAN_SDK/Include","$PSScriptRoot/SurfaceShellOrder.cpp","/Fo$stem.obj","/Fe$stem.exe")
$libs=@('/link',"/IMPLIB:$stem.lib","$obj/Context.cpp.obj","$obj/ComputePass.cpp.obj","$obj/SurfacePlan.cpp.obj",
        "$obj/SurfaceShell.cpp.obj","$bin/PhysXFoundation_64.lib","$env:VULKAN_SDK/Lib/vulkan-1.lib")
& cl.exe @flags @libs
if ($LASTEXITCODE) { throw 'Surface shell regression could not be built.' }
$priorPath=$env:PATH
$priorLayers=$env:VK_ADD_LAYER_PATH
try {
    $env:PATH="$bin;$priorPath"
    $env:VK_ADD_LAYER_PATH="$env:VULKAN_SDK/Bin"
    $options=@()
    if ($PSBoundParameters.ContainsKey('Device')) { $options=@('--device',"$Device") }
    & "$stem.exe" "$stem.csv" @options
    if ($LASTEXITCODE) { throw "Surface shell regression failed ($LASTEXITCODE)." }
} finally {
    $env:PATH=$priorPath
    $env:VK_ADD_LAYER_PATH=$priorLayers
}
