# SPDX-License-Identifier: Apache-2.0
# From an x64 developer shell. Compile once for both Vulkan runtimes.
param([Parameter(Mandatory)][string]$Build,[Parameter(Mandatory)][string]$Baseline,
      [Parameter(Mandatory)][string]$Output)
$ErrorActionPreference='Stop'
$src=(Resolve-Path -LiteralPath "$PSScriptRoot/../../../physx").Path
$tests="$src/tests/vulkan"
$libs=(Resolve-Path -LiteralPath "$Build/lib/bin/win.x86_64.vc143.md/release").Path
$base=(Resolve-Path -LiteralPath "$Baseline/lib/bin/win.x86_64.vc143.md/release").Path
$out=(New-Item -ItemType Directory -Path $Output).FullName
$stem="$out/RigidBench"
$flags=@('/nologo','/utf-8','/EHsc','/MD','/O2','/std:c++17','/W4','/WX','/DNDEBUG',
    '/DDISABLE_CUDA_PHYSX','/DPX_SUPPORT_VULKAN_PHYSX=1',
    "/I$src/include","/I$tests","/I$tests/perf","/I$env:VULKAN_SDK/Include",
    "$PSScriptRoot/RigidBench.cpp","/Fo$stem.obj","/Fe$stem.exe",
    '/link',"/LIBPATH:$libs",'PhysX_64.lib','PhysXFoundation_64.lib','PhysXCommon_64.lib',
    'PhysXCooking_64.lib','PhysXExtensions_static_64.lib',"$env:VULKAN_SDK/Lib/vulkan-1.lib")
& cl.exe @flags
if ($LASTEXITCODE) { throw 'Sparse56 build failed' }
foreach ($name in 'control','current') {
    $folder=(New-Item -ItemType Directory -Path "$out/$name").FullName
    $root=if ($name -eq 'control') { $base } else { $libs }
    Copy-Item -LiteralPath "$stem.exe" -Destination $folder
    foreach ($file in 'PhysX_64','PhysXCommon_64','PhysXCooking_64','PhysXFoundation_64') {
        Copy-Item -LiteralPath "$root/$file.dll" -Destination $folder
    }
}
Get-ChildItem -File -Path "$out/*/*.dll","$out/*/*.exe" | Get-FileHash | Export-Csv "$out/identity.csv"
