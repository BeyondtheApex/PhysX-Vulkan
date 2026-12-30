# SPDX-License-Identifier: Apache-2.0
# From a PowerShell 7 x64 MSVC developer shell, after Rebuild.ps1. No CUDA required.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Build,
    [Parameter(Mandatory)][string]$Output,
    [uint32]$Device=0,
    [string]$Baseline
)
$ErrorActionPreference='Stop'
# Capture failing child exits in the archive even in shells that normally
# turn nonzero native exits into terminating errors.
$PSNativeCommandUseErrorActionPreference=$false
if ($Device -eq [uint32]::MaxValue) { throw 'Select an explicit physical device' }
if (!$env:VULKAN_SDK -or !(Test-Path -LiteralPath "$env:VULKAN_SDK/Bin/VkLayer_khronos_validation.json")) {
    throw 'Install the Vulkan SDK validation layer and set VULKAN_SDK'
}
$null=Get-Command cl.exe
$pwsh=(Get-Command pwsh.exe).Source
$tests=(Resolve-Path -LiteralPath "$PSScriptRoot/../physx/tests/vulkan").Path
function Get-IntegrationRoot([string]$Path) {
    $root=(Resolve-Path -LiteralPath $Path).Path
    if (Test-Path -LiteralPath "$root/rebuild.json") { $root="$root/run/vk" }
    $null=Resolve-Path -LiteralPath "$root/lib/bin/win.x86_64.vc143.md/release/PhysX_64.dll"
    return $root
}
function Get-IntegrationRuntime([string]$Root) {
    $record=[ordered]@{dlls=[ordered]@{};rebuild_sha256=$null;strict_exit=$null}
    foreach ($dll in 'PhysX_64.dll','PhysXCommon_64.dll','PhysXCooking_64.dll','PhysXFoundation_64.dll') {
        $path="$Root/lib/bin/win.x86_64.vc143.md/release/$dll"
        $record.dlls[$dll]=(Get-FileHash -LiteralPath $path).Hash.ToLowerInvariant()
    }
    if ((Split-Path $Root -Leaf) -eq 'vk' -and (Split-Path (Split-Path $Root -Parent) -Leaf) -eq 'run') {
        $manifest=Join-Path $Root '../../rebuild.json'
        if (Test-Path -LiteralPath $manifest) {
            $buildInfo=Get-Content -Raw -LiteralPath $manifest | ConvertFrom-Json -AsHashtable
            if (!$buildInfo.complete -or $buildInfo.native_dll_sha256.Count -ne 4 -or $null -eq $buildInfo.exit) {
                throw 'Incomplete rebuild evidence'
            }
            foreach ($name in $record.dlls.Keys) {
                if ($record.dlls[$name] -cne $buildInfo.native_dll_sha256[$name]) {
                    throw "Rebuilt DLL differs from rebuild.json ($name)"
                }
            }
            $record.rebuild_sha256=(Get-FileHash -LiteralPath $manifest).Hash.ToLowerInvariant()
            $record.strict_exit=$buildInfo.exit
        }
    }
    return $record
}
function Read-IntegrationAudit([string]$Stem,[string]$Label,[string]$Hash,[string]$Gpu,[string[]]$Outer) {
    # ComputeAudit echoes the last few lines of each child. Only the original
    # log can establish a device and a complete run for that particular DLL.
    $runtime=@($Outer -like "Runtime $Label PhysX_64.dll SHA256 *")
    if ($runtime.Count -ne 1 -or $runtime[0] -ine "Runtime $Label PhysX_64.dll SHA256 $Hash") {
        throw "Unexpected $Label DLL hash"
    }
    $lines=@(Get-Content -LiteralPath "$Stem-$Label.log")
    $ids=@($lines -clike 'Regression GPU *')
    if ($ids.Count -ne 1 -or $ids[0] -cne $Gpu) { throw "Missing or inconsistent $Label GPU" }
    return $lines
}
function Get-IntegrationCcd([string]$Dir,[string]$Label,[string]$Hash,[string]$Gpu,[string[]]$Outer) {
    $lines=@(Read-IntegrationAudit "$Dir/DirectCcdReuse" $Label $Hash $Gpu $Outer)
    $rows=@($lines -clike 'solver=*')
    # Seven transitions, two solvers, fourteen frames, 264 bytes per sample.
    if ($rows.Count -ne 196 -or @($lines -ceq 'PASS CCD reuse samples=196 bytes=51744').Count -ne 1) {
        throw "Incomplete $Label CCD results"
    }
    $i=0
    foreach ($solver in 'pgs','tgs') {
        foreach ($scenario in 'steady','dt','velocity','queued','offsets','hybrid','reinsert') {
            for ($frame=0;$frame -lt 14;$frame++) {
                if (!$rows[$i].StartsWith("solver=$solver case=$scenario frame=$frame ")) {
                    throw "Unexpected $Label CCD sample $i"
                }
                $i++
            }
        }
    }
    $raw=Get-Item -LiteralPath "$Dir/DirectCcdReuse-$Label.raw"
    if ($raw.Length -ne 51744) { throw "Incomplete $Label CCD trace" }
    return [ordered]@{runtime=$Hash;gpu=$Gpu;samples=$rows.Count;bytes=$raw.Length
                      raw_sha256=(Get-FileHash -LiteralPath $raw.FullName).Hash.ToLowerInvariant()}
}
$current=Get-IntegrationRoot $Build
$versions=[ordered]@{current=(Get-IntegrationRuntime $current);baseline=$null}
$comparison='single'
$baseHash=$null
if ($Baseline) {
    $Baseline=Get-IntegrationRoot $Baseline
    $versions.baseline=Get-IntegrationRuntime $Baseline
    $baseHash=$versions.baseline.dlls['PhysX_64.dll']
    $comparison=if ($baseHash -ceq $versions.current.dlls['PhysX_64.dll']) { 'same-core' } else { 'different-core' }
    if ($comparison -eq 'same-core') { Write-Warning 'CCD uses the same PhysX_64.dll twice. This checks repeatability only.' }
}
if ((Test-Path -LiteralPath $Output) -or (Test-Path -LiteralPath "$Output.zip")) {
    throw 'Choose a new output directory and ZIP name'
}
$folder=(New-Item -ItemType Directory -Path $Output).FullName
foreach ($label in 'current','baseline') {
    if ($versions[$label] -and $versions[$label].rebuild_sha256) {
        $root=if ($label -eq 'current') { $current } else { $Baseline }
        $copy=Join-Path $folder "$label-rebuild.json"
        Copy-Item -LiteralPath "$root/../../rebuild.json" -Destination $copy
        if ((Get-FileHash -LiteralPath $copy).Hash -ine $versions[$label].rebuild_sha256) {
            throw "Rebuild record changed ($label)"
        }
    }
}
$cases=[ordered]@{
    Neighbor=@('ParticleNeighborTile')
    Density=@('ParticleDensityLocal')
    Projection=@('ParticleProjectionLocal')
    Normal=@('ParticleNormalRegression')
    Shell=@('SurfaceShellOrder')
    GroupContact=@('SurfaceGroupContact')
    External=@('ExternalBufferRegression')
    Inspection=@('SceneReadInspection')
    Batch=@('SceneReadInspection','-Batch')
    Reuse=@('SceneReadInspection','-Reuse')
    Timeline=@('SceneReadInspection','-Timeline')
    Materials=@('SceneMaterialRegression','-Check')
    Intervals=@('ComputeAudit','-Test','ComputeIntervals')
    Ccd=@('ComputeAudit','-Test','DirectCcdReuse')
}
if ($Baseline) { $cases.Ccd+=@('-Baseline',$Baseline) }
$report=[ordered]@{mode='integration';device=$Device;runtime=$versions.current.dlls['PhysX_64.dll'];baseline=$baseHash
                   comparison=$comparison;runtimes=$versions
                   started=(Get-Date -Format o);steps=[ordered]@{};complete=$false;passed=$false}
$oldSync=$env:VK_LAYER_VALIDATE_SYNC
$oldEnables=$env:VK_LAYER_ENABLES
$known=$null
try {
    $env:VK_LAYER_ENABLES=$null
    $env:VK_LAYER_VALIDATE_SYNC='1'
    foreach ($case in $cases.Keys) {
        $name=$cases[$case][0]
        $options=@($cases[$case] | Select-Object -Skip 1)
        $log="$folder/$case.log"
        $dir="$folder/$case"
        "$(Get-Date -Format T) $case"
        & $pwsh -NoProfile -File "$tests/$name.ps1" -Build $current -Output $dir -Device $Device @options *> $log
        $code=$LASTEXITCODE
        $files=@($log)
        if (Test-Path -LiteralPath $dir) {
            $files+=@(Get-ChildItem -LiteralPath $dir -File -Filter '*.log' | ForEach-Object { $_.FullName })
        }
        $lines=Get-Content -LiteralPath $files
        $gpu=@($lines | Where-Object { $_ -match '^Regression GPU vendor=' } | Sort-Object -Unique)
        $markers=@($lines | Where-Object { $_ -match 'VUID-|SYNC-HAZARD|UNASSIGNED-|Validation (Error|Warning)' })
        $identified=($gpu.Count -eq 1 -and $gpu[0] -cmatch '^Regression GPU vendor=[0-9a-f]{4,8} device=[0-9a-f]{4,8} driver=[0-9a-f]{8} api=[0-9a-f]{8} uuid=[0-9a-f]{32} name=.+$')
        if (!$known -and $identified) { $known=$gpu[0] }
        $ok=($code -eq 0 -and !$markers.Count -and $identified -and $gpu[0] -ceq $known)
        $step=[ordered]@{client=$name;exit=$code;gpu=$gpu;markers=$markers;passed=$ok
                         sha256=(Get-FileHash -LiteralPath $log).Hash.ToLowerInvariant()}
        if ($ok -and $case -in 'Intervals','Ccd') {
            try {
                $outer=@(Get-Content -LiteralPath $log)
                if ($case -eq 'Intervals') {
                    $intervals=@(Read-IntegrationAudit "$dir/ComputeIntervals" current $report.runtime $known $outer)
                    $skip=@($intervals -ceq 'SKIP timestamp wrap because this queue has no timestamp bits')
                    $wrap=@($intervals -cmatch '^Timestamp bits=\d+ samples=\d+ gpuNs=\d+$')
                    if ($skip.Count+$wrap.Count -ne 1 -or @($intervals -ceq 'PASS compute interval API').Count -ne 1) {
                        throw 'Missing or inconsistent timestamp outcome'
                    }
                    $step.timestamp_wrap_skipped=($skip.Count -eq 1)
                } else {
                    $step.runtimes=[ordered]@{}
                    $step.runtimes.current=Get-IntegrationCcd $dir current $report.runtime $known $outer
                    if ($Baseline) {
                        $step.runtimes.baseline=Get-IntegrationCcd $dir baseline $baseHash $known $outer
                        if ($step.runtimes.baseline.raw_sha256 -ne $step.runtimes.current.raw_sha256) {
                            throw 'Different baseline and current CCD traces'
                        }
                    }
                }
            } catch {
                $ok=$false
                $step.passed=$false
                $step.evidence_error=$_.Exception.Message
            }
        }
        $report.steps[$case]=$step
        $report | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath "$folder/summary.json" -Encoding utf8NoBOM
        if (!$ok) { Write-Warning "Inspect $log" }
    }
} finally {
    $env:VK_LAYER_VALIDATE_SYNC=$oldSync
    $env:VK_LAYER_ENABLES=$oldEnables
}
$report.complete=($report.steps.Count -eq $cases.Count)
$report.passed=($report.complete -and !@($report.steps.Values | Where-Object { !$_.passed }).Count)
$report.exit_code=if ($report.passed) { 0 } else { 1 }
$report.finished=Get-Date -Format o
$report.sha256=[ordered]@{}
$evidence=Get-ChildItem -LiteralPath $folder -Recurse -File | Where-Object {
    $_.Name -in 'current-rebuild.json','baseline-rebuild.json' -or $_.Extension -in '.log','.txt','.raw','.csv','.bin'
}
$zip=[IO.Compression.ZipFile]::Open("$folder.zip",'Create')
try {
    foreach($item in $evidence) {
        $key=[IO.Path]::GetRelativePath($folder,$item.FullName).Replace('\','/')
        $report.sha256[$key]=(Get-FileHash -LiteralPath $item.FullName).Hash.ToLowerInvariant()
        $null=[IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip,$item.FullName,$key)
    }
    $report | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath "$folder/summary.json" -Encoding utf8NoBOM
    $null=[IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip,"$folder/summary.json",'summary.json')
    $hashes=[ordered]@{}
    foreach ($key in $report.sha256.Keys) { $hashes[$key]=$report.sha256[$key] }
    $hashes['summary.json']=(Get-FileHash -LiteralPath "$folder/summary.json").Hash.ToLowerInvariant()
    $hashes | ConvertTo-Json | Set-Content -LiteralPath "$folder/result-sha256.json" -Encoding utf8NoBOM
    $null=[IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip,"$folder/result-sha256.json",'result-sha256.json')
} finally { $zip.Dispose() }
"Evidence $folder.zip"
if (!$report.passed) { throw 'One or more integration checks failed. See summary.json and the original logs.' }
