# SPDX-License-Identifier: Apache-2.0
# Run after building the Windows x64 PhysX shared Release target in an MSVC shell.
param(
    [Parameter(Mandatory=$true)][string]$Build,
    [Parameter(Mandatory=$true)][string]$Output,
    [uint32]$Device
)
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath $Build).Path
$src=(Resolve-Path -LiteralPath "$PSScriptRoot/../..").Path
$bin=Join-Path $root 'lib/bin/win.x86_64.vc143.md/release'
if (!(Test-Path -LiteralPath "$bin/PhysX_64.dll")) { throw 'Build PhysX with simulation statistics enabled first.' }
if (!$env:VULKAN_SDK) { throw 'VULKAN_SDK must point to an installed Vulkan SDK.' }
if (!(Test-Path -LiteralPath $Output)) { $null=New-Item -ItemType Directory -Path $Output }
$out=(Resolve-Path -LiteralPath $Output).Path
$stem=Join-Path $out 'SurfaceGroupContact'
if (Test-Path -LiteralPath "$stem.csv") { throw 'Choose a new output folder to preserve previous evidence.' }
$flags=@('/nologo','/EHsc','/MD','/O2','/std:c++17','/W4','/WX','/DNDEBUG',
         '/DDISABLE_CUDA_PHYSX','/DPX_SUPPORT_VULKAN_PHYSX=1','/DPX_TEST_PARTICLE_CLIENT',
         "/I$src/include","/I$env:VULKAN_SDK/Include","$PSScriptRoot/SurfaceGroupContact.cpp",
         "/Fo$stem.obj","/Fe$stem.exe")
$libs=@('/link',"/IMPLIB:$stem.lib","/LIBPATH:$bin",'PhysX_64.lib','PhysXFoundation_64.lib','PhysXCommon_64.lib',
        'PhysXCooking_64.lib','PhysXExtensions_static_64.lib',"$env:VULKAN_SDK/Lib/vulkan-1.lib")
& cl.exe @flags @libs
if ($LASTEXITCODE) { throw 'Surface group regression could not be built.' }
$priorPath=$env:PATH
$priorLayers=$env:VK_ADD_LAYER_PATH
try {
    $env:PATH="$bin;$priorPath"
    $env:VK_ADD_LAYER_PATH="$env:VULKAN_SDK/Bin"
    $options=@()
    if ($PSBoundParameters.ContainsKey('Device')) { $options=@('--device',"$Device") }
    & "$stem.exe" "$stem.csv" @options
    if ($LASTEXITCODE) { throw "Surface group regression failed ($LASTEXITCODE)." }
} finally {
    $env:PATH=$priorPath
    $env:VK_ADD_LAYER_PATH=$priorLayers
}
