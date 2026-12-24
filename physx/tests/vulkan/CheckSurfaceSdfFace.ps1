# SPDX-License-Identifier: Apache-2.0
# Run from x64 VS Developer PowerShell with the matching Release SDK builds.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$VulkanSdk,
    [Parameter(Mandatory)][string]$VulkanBin,
    [Parameter(Mandatory)][string]$CudaSdk,
    [Parameter(Mandatory)][string]$CudaBuild,
    [Parameter(Mandatory)][string]$Output,
    [int]$Arch=0
)
$ErrorActionPreference='Stop'
$Output=[IO.Path]::GetFullPath($Output,$PWD.Path)
$CudaBuild=(Resolve-Path -LiteralPath $CudaBuild).Path
$CudaSdk=(Resolve-Path -LiteralPath $CudaSdk).Path
$VulkanSdk=(Resolve-Path -LiteralPath $VulkanSdk).Path
$VulkanBin=(Resolve-Path -LiteralPath $VulkanBin).Path
$CudaBin=(Get-Item "$CudaBuild/lib/bin/*/release/PhysXCommon_64.dll").DirectoryName
$tests="$VulkanSdk/tests/vulkan"
$probe="$PSScriptRoot/SurfaceSdfFace.cpp"
$diagnostic="$PSScriptRoot/SurfaceSdfDiagnostic.py"
$archFlags=if($Arch) { @('--arch',"$Arch") } else { @() }
New-Item -ItemType Directory -Path $Output | Out-Null
$oldSync=$env:VK_LAYER_VALIDATE_SYNC
Push-Location $Output
try {
    $env:VK_LAYER_VALIDATE_SYNC='1'
    $failed=$false
    foreach($name in 'vk','stock') {
        $bin=if($name -eq 'vk') { $VulkanBin } else { $CudaBin }
        $sdk=if($name -eq 'vk') { $VulkanSdk } else { $CudaSdk }
        $dir=New-Item -ItemType Directory -Path $name
        $link=@('/link',"/LIBPATH:$bin",'PhysX_64.lib','PhysXFoundation_64.lib','PhysXCommon_64.lib',
                'PhysXCooking_64.lib','PhysXExtensions_static_64.lib')
        $dlls=@('PhysX_64.dll','PhysXFoundation_64.dll','PhysXCommon_64.dll','PhysXCooking_64.dll')
        if($name -eq 'vk') {
            $flags=@('/DDISABLE_CUDA_PHYSX','/DPX_SUPPORT_VULKAN_PHYSX=1',"/I$env:VULKAN_SDK/Include")
            $link+="$env:VULKAN_SDK/Lib/vulkan-1.lib"
        } else {
            $flags=@('/DPROBE_CUDA')
            $dlls+='PhysXGpu.dll'
        }
        foreach($dll in $dlls) { Copy-Item -LiteralPath "$bin/$dll" -Destination $dir.FullName }
        cl /nologo /EHsc /MD /O2 /std:c++17 /wd4505 /W4 /WX /DNDEBUG "/I$sdk/include" "/I$tests" @flags $probe "/Fo$name/face.obj" "/Fe$name/face.exe" @link
        if($LASTEXITCODE){ throw "$name probe compile failed" }
        & "./$name/face.exe" *> "$name/output.log"
        if($LASTEXITCODE -eq 2){ $failed=$true }
        elseif($LASTEXITCODE){ throw "$name probe unable to complete" }
        if(Select-String -Path "$name/output.log" -Pattern 'VUID-|SYNC-HAZARD|Validation Error'){ throw "$name validation failed" }
        Write-Output "$name $(Get-Content "$name/output.log" -Tail 1)"
    }
    python -I $diagnostic $CudaBuild stock/face.exe control @archFlags --normal --reflection --face-only
    if($LASTEXITCODE){ throw 'CUDA diagnostic failed' }
    Write-Output "control $(Get-Content control/output.log -Tail 1)"
    if($failed){ throw 'Physical check failed. Keep all three logs separate.' }
} finally {
    Pop-Location
    $env:VK_LAYER_VALIDATE_SYNC=$oldSync
}
