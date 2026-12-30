# SPDX-License-Identifier: Apache-2.0
# From an x64 MSVC developer shell. Generates a client in a new folder and never invokes it.
param([Parameter(Mandatory)][string]$Build,[Parameter(Mandatory)][string]$Output,
      [switch]$Cuda,[string]$Sdk,[string]$SourceRoot="$PSScriptRoot/../../../..")
$ErrorActionPreference='Stop'
$src=(Resolve-Path -LiteralPath $SourceRoot).Path
$tests=Join-Path $src 'tests/vulkan'
$perf=Join-Path $tests 'perf'
if(!$Sdk -and $Cuda) { throw 'Pass -Sdk with the physx directory of the stock CUDA checkout.' }
if(!$Sdk) { $Sdk=$src }
$Sdk=(Resolve-Path -LiteralPath $Sdk).Path
$bin=(Resolve-Path -LiteralPath "$Build/lib/bin/win.x86_64.vc143.md/release").Path
if(Test-Path -LiteralPath $Output){throw 'Use a new output folder'}
$out=(New-Item -ItemType Directory -Path $Output).FullName
$client=Join-Path $out 'FluidBench.cpp'
$patch=Join-Path $PSScriptRoot 'FluidBoundary.patch'
Copy-Item -LiteralPath "$perf/FluidBench.cpp" -Destination $client
# Run outside every repository. Remove four path components (physx/tests/vulkan/perf).
Push-Location $out
try {
    git apply --no-index -p5 $patch
    if($LASTEXITCODE){throw 'Apply client-only patch'}
} finally { Pop-Location }
[string[]]$flags=if($Cuda){'/DTEST_CUDA'}else{
    '/DDISABLE_CUDA_PHYSX','/DPX_SUPPORT_VULKAN_PHYSX=1',"/I$env:VULKAN_SDK/Include","$env:VULKAN_SDK/Lib/vulkan-1.lib"
}
$libs='PhysX_64','PhysXFoundation_64','PhysXCommon_64','PhysXCooking_64'
foreach($lib in $libs){Copy-Item -LiteralPath "$bin/$lib.dll" -Destination $out}
if($Cuda){Copy-Item -LiteralPath "$bin/PhysXGpu.dll" -Destination $out}
$dest=Join-Path $out 'FluidBench'
& cl.exe /nologo /utf-8 /EHsc /MD /O2 /std:c++17 /W4 /WX /DNDEBUG "/I$Sdk/include" "/I$tests" "/I$perf" @flags $client "/Fo$dest.obj" "/Fe$dest.exe" /link "/LIBPATH:$bin" PhysX_64.lib PhysXFoundation_64.lib PhysXCommon_64.lib PhysXCooking_64.lib PhysXExtensions_static_64.lib
if($LASTEXITCODE){throw "Failed to build $client"}
Get-FileHash -LiteralPath $client,"$dest.exe",$patch,"$perf/FluidBench.cpp" |Export-Csv "$out/identity.csv"
