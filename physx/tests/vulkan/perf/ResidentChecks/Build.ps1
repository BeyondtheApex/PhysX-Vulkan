# SPDX-License-Identifier: Apache-2.0
# Use an x64 MSVC developer shell with a Vulkan SDK.
param([Parameter(Mandatory)][string]$Build, [Parameter(Mandatory)][string]$Output,
      [string]$Runtime)
$ErrorActionPreference='Stop'
$tests=(Resolve-Path "$PSScriptRoot/../..").Path
$sdk=(Resolve-Path "$tests/../..").Path
$bin=(Resolve-Path "$Build/lib/bin/win.x86_64.vc143.md/release").Path
if(!$Runtime){$Runtime=$bin}
if(Test-Path -LiteralPath $Output){throw 'Use a fresh output directory'}
$outDir=(New-Item -ItemType Directory -Path $Output).FullName
$files=@('ResidentChecks.py','README.zh-CN.md')
foreach($name in $files){Copy-Item -LiteralPath "$PSScriptRoot/$name" -Destination $outDir}
foreach($dll in 'PhysX_64','PhysXFoundation_64','PhysXCommon_64','PhysXCooking_64'){
    Copy-Item -LiteralPath "$Runtime/$dll.dll" -Destination $outDir
    $files+="$dll.dll"
}
foreach($client in 'Accel','LeanContacts','Sweep','CrossFrame'){
    cl /nologo /utf-8 /EHsc /MD /O2 /std:c++17 /W4 /WX /DNDEBUG /DDISABLE_CUDA_PHYSX /DPX_SUPPORT_VULKAN_PHYSX=1 "/I$sdk/include" "/I$tests" "/I$env:VULKAN_SDK/Include" "$env:VULKAN_SDK/Lib/vulkan-1.lib" "$PSScriptRoot/$client.cpp" "/Fo$outDir/$client.obj" "/Fe$outDir/$client.exe" /link "/LIBPATH:$bin" PhysX_64.lib PhysXFoundation_64.lib PhysXCommon_64.lib PhysXCooking_64.lib PhysXExtensions_static_64.lib
    if($LASTEXITCODE){throw "Failed to build $client"}
    Remove-Item -LiteralPath "$outDir/$client.obj"
    $files+="$client.exe"
}
$manifest=[ordered]@{}
foreach($name in $files){
    $manifest[$name]=(Get-FileHash -Algorithm SHA256 -LiteralPath "$outDir/$name").Hash.ToLowerInvariant()
}
$manifest | ConvertTo-Json | Set-Content -LiteralPath "$outDir/ResidentChecks.sha256.json" -Encoding ascii
