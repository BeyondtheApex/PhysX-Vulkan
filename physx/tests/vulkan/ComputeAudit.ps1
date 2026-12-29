# SPDX-License-Identifier: Apache-2.0
# Run from an x64 MSVC developer shell after building the Vulkan SDK.
param(
    [Parameter(Mandatory=$true)][string]$Build,
    [Parameter(Mandatory=$true)][string]$Output,
    [string]$Baseline,
    [uint32]$Device,
    [switch]$CompileOnly,
    [ValidateSet('All','ComputeIntervals','DirectCcdReuse')][string]$Test='All',
    [string]$PhysXRoot="$PSScriptRoot/../.."
)
$ErrorActionPreference='Stop'
function Get-AuditRuntime([string]$Location) {
    $dir=(Resolve-Path -LiteralPath "$Location/lib/bin/win.x86_64.vc143.md/release").Path
    if (!(Test-Path -LiteralPath "$dir/PhysX_64.dll")) { throw "Missing Vulkan SDK in $dir" }
    return $dir
}
if (!$env:VULKAN_SDK) { throw 'Set VULKAN_SDK to the installed Vulkan SDK.' }
$bin=Get-AuditRuntime $Build
$src=(Resolve-Path -LiteralPath $PhysXRoot).Path
if ($Baseline) { $baseBin=Get-AuditRuntime $Baseline }
if (!(Test-Path -LiteralPath $Output)) { $null=New-Item -ItemType Directory -Path $Output }
$folder=(Resolve-Path -LiteralPath $Output).Path
$priorPath=$env:PATH
$priorLayers=$env:VK_ADD_LAYER_PATH
$priorSync=$env:VK_LAYER_VALIDATE_SYNC
$devices=@()
if ($PSBoundParameters.ContainsKey('Device')) { $devices=@('--device',$Device) }
function Invoke-AuditCheck([string]$Name,[string]$Runtime,[string]$Label) {
    $record="$folder/$Name-$Label"
    $options=@()
    if ($Name -eq 'DirectCcdReuse') { $options+=@("$record.raw") }
    $options+=$devices
    $env:PATH="$Runtime;$priorPath"
    if ((Test-Path -LiteralPath "$record.log") -or (Test-Path -LiteralPath "$record.raw")) {
        throw "Choose a fresh output folder for $record"
    }
    "Runtime $Label PhysX_64.dll SHA256 $((Get-FileHash -LiteralPath "$Runtime/PhysX_64.dll").Hash)"
    & "$folder/$Name.exe" @options *> "$record.log"
    $code=$LASTEXITCODE
    Get-Content -LiteralPath "$record.log" -Tail 4
    if ($code -or (Select-String -LiteralPath "$record.log" -Pattern 'VUID-|SYNC-HAZARD|Validation Error|Validation Warning')) {
        throw "$Name $Label failed with exit $code"
    }
}
try {
    $env:VK_ADD_LAYER_PATH="$env:VULKAN_SDK/Bin"
    $env:VK_LAYER_VALIDATE_SYNC='1'
    foreach ($name in 'ComputeIntervals','DirectCcdReuse') {
        if ($Test -ne 'All' -and $Test -ne $name) { continue }
        $stem="$folder/$name"
        if (Test-Path -LiteralPath "$stem.exe") { throw "Choose a fresh build folder for $name" }
        $flags=@('/nologo','/EHsc','/MD','/O2','/fp:precise','/std:c++17','/utf-8','/W4','/WX','/DNDEBUG',
            '/DDISABLE_CUDA_PHYSX','/DPX_SUPPORT_VULKAN_PHYSX=1',
            "/I$src/include","/I$src/tests/vulkan","/I$env:VULKAN_SDK/Include",
            "$PSScriptRoot/$name.cpp","/Fo$stem.obj","/Fe$stem.exe")
        $libs=@('/link',"/IMPLIB:$stem.lib","/LIBPATH:$bin",'PhysX_64.lib','PhysXFoundation_64.lib',
            'PhysXExtensions_static_64.lib','PhysXCommon_64.lib','PhysXPvdSDK_static_64.lib',"$env:VULKAN_SDK/Lib/vulkan-1.lib")
        & cl.exe @flags @libs
        if ($LASTEXITCODE) { throw "$name build failed" }
        if ($CompileOnly) { continue }
        if ($name -eq 'DirectCcdReuse' -and $Baseline) { Invoke-AuditCheck $name $baseBin baseline }
        Invoke-AuditCheck $name $bin current
        if ($name -eq 'DirectCcdReuse' -and $Baseline) {
            $a=[IO.File]::ReadAllBytes("$stem-baseline.raw")
            $b=[IO.File]::ReadAllBytes("$stem-current.raw")
            if (!$a.Length -or $a.Length -ne $b.Length) { throw 'CCD trace size mismatch' }
            for ($i=0;$i -lt $a.Length;$i+=4) {
                $v=[BitConverter]::ToUInt32($a,$i)
                $w=[BitConverter]::ToUInt32($b,$i)
                if ($v -ne $w) {
                    $sample=[int][Math]::Floor($i/264)
                    $word=($i%264)/4
                    throw "CCD trace differs at sample $sample word $word (baseline $v, current $w)"
                }
            }
            "PASS exact CCD trace $($a.Length) bytes SHA256 $((Get-FileHash -LiteralPath "$stem-current.raw").Hash)"
        }
    }
} finally {
    $env:PATH=$priorPath
    $env:VK_ADD_LAYER_PATH=$priorLayers
    $env:VK_LAYER_VALIDATE_SYNC=$priorSync
}
