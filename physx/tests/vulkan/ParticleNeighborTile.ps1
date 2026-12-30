# SPDX-License-Identifier: Apache-2.0
# Run after the x64 PhysX Vulkan Release build in an MSVC developer shell.
param(
    [Parameter(Mandatory=$true)][string]$Build,
    [Parameter(Mandatory=$true)][string]$Output,
    [uint32]$Device
)
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath $Build).Path
$src=(Resolve-Path -LiteralPath "$PSScriptRoot/../..").Path
$bin=Join-Path $root 'lib/bin/win.x86_64.vc143.md/release'
$shaders=Join-Path $root 'vulkan'
if (!(Test-Path -LiteralPath "$bin/PhysX_64.dll")) { throw 'Build the PhysX Vulkan shared target first.' }
if (!$env:VULKAN_SDK) { throw 'VULKAN_SDK must point to an installed Vulkan SDK.' }
if (!(Test-Path -LiteralPath $Output)) { $null=New-Item -ItemType Directory -Path $Output }
$out=(Resolve-Path -LiteralPath $Output).Path
$stem=Join-Path $out 'ParticleNeighborTile'
if ((Test-Path -LiteralPath "$stem.csv") -or (Test-Path -LiteralPath "$stem.bin")) {
    throw 'Choose a new output folder to preserve previous evidence.'
}
$flags=@('/nologo','/EHsc','/MD','/O2','/fp:precise','/std:c++17','/W4','/WX','/DNDEBUG',
         '/DDISABLE_CUDA_PHYSX','/DPX_SUPPORT_VULKAN_PHYSX=1',
         "/I$src/include","/I$src/source/vulkan","/I$env:VULKAN_SDK/Include",
         "$PSScriptRoot/ParticleNeighborTile.cpp","/Fo$stem.obj","/Fe$stem.exe")
$libs=@('/link',"/IMPLIB:$stem.lib","/LIBPATH:$bin",'PhysX_64.lib','PhysXFoundation_64.lib',
        'PhysXCommon_64.lib',"$env:VULKAN_SDK/Lib/vulkan-1.lib")
& cl.exe @flags @libs
if ($LASTEXITCODE) { throw 'Particle neighbor regression build failed.' }
$priorPath=$env:PATH
$priorLayers=$env:VK_ADD_LAYER_PATH
try {
    $env:PATH="$bin;$priorPath"
    $env:VK_ADD_LAYER_PATH="$env:VULKAN_SDK/Bin"
    $options=@()
    if ($PSBoundParameters.ContainsKey('Device')) { $options=@('--device',"$Device") }
    & "$stem.exe" "$shaders/ParticleNeighbors.spv" "$shaders/ParticleNeighborsTile.spv" "$stem.csv" "$stem.bin" @options
    if ($LASTEXITCODE) { throw "Particle neighbor regression failed ($LASTEXITCODE)." }
} finally {
    $env:PATH=$priorPath
    $env:VK_ADD_LAYER_PATH=$priorLayers
}
