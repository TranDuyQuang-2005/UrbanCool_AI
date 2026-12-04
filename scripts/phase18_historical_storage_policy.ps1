function Test-Phase18HistoricalWatchdogOwner {
    param([Parameter(Mandatory=$true)][int]$OwnerPid)
    return $null -ne (Get-Process -Id $OwnerPid -ErrorAction SilentlyContinue)
}

function Get-Phase18HistoricalStorageDecision {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory=$true)][AllowEmptyCollection()][object[]]$History,
        [Parameter(Mandatory=$true)][int64]$CFreeBytes,
        [Parameter(Mandatory=$true)][int64]$EFreeBytes,
        [Parameter(Mandatory=$true)][double]$CheckedUnixS,
        [double]$CWarningGiB=10.0,
        [double]$CSafePauseGiB=5.0,
        [double]$CEmergencyPauseGiB=3.0,
        [double]$EMinimumGiB=20.0,
        [double]$AbnormalDropMiB=500.0,
        [int]$RollingWindowSeconds=300,
        [int]$SustainedMinimumSeconds=180,
        [double]$MeaningfulIntervalMiB=1.0,
        [int]$MinimumDeclineIntervals=3,
        [double]$MinimumDeclineFraction=0.60,
        [int]$RiskHorizonSeconds=3600,
        [double]$DepletionPauseBelowGiB=15.0
    )

    $samples=@($History | Where-Object {
        $null -ne $_ -and ([double]$_.checked_unix_s -ge ($CheckedUnixS-$RollingWindowSeconds))
    })
    $previous=if($samples.Count){$samples[-1]}else{$null}
    $intervalDrop=if($null -ne $previous){[math]::Max([int64]0,([int64]$previous.c_free_bytes-$CFreeBytes))}else{[int64]0}
    $transient=($null -ne $previous -and $intervalDrop -ge [int64]($AbnormalDropMiB*1MB))
    $samples += [pscustomobject]@{checked_unix_s=$CheckedUnixS;c_free_bytes=$CFreeBytes}

    $duration=if($samples.Count -gt 1){[math]::Max(0,$CheckedUnixS-[double]$samples[0].checked_unix_s)}else{0}
    $netDrop=if($samples.Count -gt 1){[math]::Max([int64]0,([int64]$samples[0].c_free_bytes-$CFreeBytes))}else{[int64]0}
    $declineIntervals=0
    $meaningfulIntervals=0
    for($index=1;$index -lt $samples.Count;$index++){
        $delta=[int64]$samples[$index-1].c_free_bytes-[int64]$samples[$index].c_free_bytes
        if([math]::Abs($delta) -ge [int64]($MeaningfulIntervalMiB*1MB)){$meaningfulIntervals++}
        if($delta -ge [int64]($MeaningfulIntervalMiB*1MB)){$declineIntervals++}
    }
    $declineFraction=if($meaningfulIntervals){$declineIntervals/$meaningfulIntervals}else{0.0}
    $rate=if($duration -gt 0){$netDrop/$duration}else{0.0}
    $secondsToSafe=if($rate -gt 0 -and $CFreeBytes -gt [int64]($CSafePauseGiB*1GB)){
        ($CFreeBytes-[int64]($CSafePauseGiB*1GB))/$rate
    }else{$null}
    $sustained=(
        $duration -ge $SustainedMinimumSeconds -and
        $netDrop -ge [int64]($AbnormalDropMiB*1MB) -and
        $declineIntervals -ge $MinimumDeclineIntervals -and
        $declineFraction -ge $MinimumDeclineFraction
    )
    $depletionRisk=($sustained -and $null -ne $secondsToSafe -and $secondsToSafe -le $RiskHorizonSeconds)
    $projectionBlocks=($depletionRisk -and $CFreeBytes -lt [int64]($DepletionPauseBelowGiB*1GB))
    $projectionWarning=($depletionRisk -and -not $projectionBlocks)

    $stopReasons=@()
    if($CFreeBytes -lt [int64]($CEmergencyPauseGiB*1GB)){
        $stopReasons+='C_FREE_BELOW_3_GIB_EMERGENCY_PAUSE'
    }elseif($CFreeBytes -lt [int64]($CSafePauseGiB*1GB)){
        $stopReasons+='C_FREE_BELOW_5_GIB_SAFE_PAUSE'
    }
    if($EFreeBytes -lt [int64]($EMinimumGiB*1GB)){$stopReasons+='E_FREE_BELOW_20_GIB_SAFE_PAUSE'}
    if($projectionBlocks){$stopReasons+='C_DEPLETION_PROJECTED_TO_SAFE_THRESHOLD'}

    $warning=$CFreeBytes -lt [int64]($CWarningGiB*1GB)
    $status=if($stopReasons.Count){'STOP_SUBMISSION'}elseif($warning -or $transient -or $projectionWarning){'WARNING'}else{'PASS'}
    return [pscustomobject]@{
        status=$status; history=$samples; stop_reasons=$stopReasons
        c_warning=$warning; abnormal_interval_drop_observed=$transient
        c_interval_drop_bytes=$intervalDrop
        rolling_window_seconds=$RollingWindowSeconds
        rolling_duration_seconds=[math]::Round($duration,3)
        rolling_net_drop_bytes=$netDrop
        rolling_decline_intervals=$declineIntervals
        rolling_meaningful_intervals=$meaningfulIntervals
        rolling_decline_fraction=[math]::Round($declineFraction,6)
        rolling_drop_rate_bytes_per_second=[math]::Round($rate,3)
        projected_seconds_to_5_gib=if($null -eq $secondsToSafe){$null}else{[math]::Round($secondsToSafe,3)}
        sustained_drop=$sustained
        depletion_risk=$depletionRisk
        depletion_projection_blocks_submission=$projectionBlocks
        depletion_projection_warning=$projectionWarning
        c_depletion_projection_pause_below_gib=$DepletionPauseBelowGiB
    }
}

function Write-Phase18HistoricalAtomicJson {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory=$true)]$Value,
        [Parameter(Mandatory=$true)][string]$LiteralPath,
        [ValidateRange(1,20)][int]$MaximumAttempts=8
    )

    $parent=[System.IO.Path]::GetDirectoryName($LiteralPath)
    if(-not [string]::IsNullOrWhiteSpace($parent)){
        [System.IO.Directory]::CreateDirectory($parent) | Out-Null
    }
    $temporary="$LiteralPath.$PID.$([guid]::NewGuid().ToString('N')).tmp"
    $backup="$LiteralPath.$PID.$([guid]::NewGuid().ToString('N')).bak"
    $Value | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $temporary -Encoding UTF8
    for($attempt=0;$attempt -lt $MaximumAttempts;$attempt++){
        try {
            if([System.IO.File]::Exists($LiteralPath)){
                [System.IO.File]::Replace($temporary,$LiteralPath,$backup)
                if([System.IO.File]::Exists($backup)){
                    [System.IO.File]::Delete($backup)
                }
            }else{
                [System.IO.File]::Move($temporary,$LiteralPath)
            }
            return
        } catch [System.IO.IOException] {
            if($attempt -eq ($MaximumAttempts-1)){ throw }
            Start-Sleep -Milliseconds ([math]::Min(50*[math]::Pow(2,$attempt),1000))
        } catch [System.UnauthorizedAccessException] {
            if($attempt -eq ($MaximumAttempts-1)){ throw }
            Start-Sleep -Milliseconds ([math]::Min(50*[math]::Pow(2,$attempt),1000))
        }
    }
}
