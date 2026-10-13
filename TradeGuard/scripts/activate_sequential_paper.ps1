param([switch]$CheckOnly)
$ErrorActionPreference='Stop'
$taskRoot=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$python=Join-Path $taskRoot '.venv\Scripts\python.exe'
$pythonWindowless=Join-Path $taskRoot '.venv\Scripts\pythonw.exe'
$output=Join-Path $taskRoot 'data\multi_market\paper_exit'
$experiment=Join-Path $taskRoot 'data\multi_market\sequential_exit_v2'
$url='http://127.0.0.1:8780'
$mutex=[Threading.Mutex]::new($false,'Local\TradeGuardSequentialPaperActivation')
$locked=$false
$paused=$false
$resume=$false
function Read-Status { Invoke-RestMethod "$url/api/status" -TimeoutSec 10 }
function Report($state,$detail) {
    $record=@{state=$state;updated=(Get-Date).ToString('o');detail=$detail;experiment=$experiment}
    $tmp=Join-Path $output 'transition.tmp'
    $record | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $tmp -Encoding UTF8
    Move-Item -LiteralPath $tmp -Destination (Join-Path $output 'transition.json') -Force
}
function Set-Paper($enabled) {
    $value=if($enabled){'true'}else{'false'}
    Invoke-RestMethod -Method Post "$url/api/paper/$value" -Headers @{Origin=$url} -TimeoutSec 10 | Out-Null
}
function Save-Intent($record) {
    $tmp=Join-Path $output 'transition-intent.tmp'
    $record | ConvertTo-Json | Set-Content -LiteralPath $tmp -Encoding UTF8
    Move-Item -LiteralPath $tmp -Destination (Join-Path $output 'transition-intent.json') -Force
}
function Safe-Account($s) { -not ($s.real.connected -or $s.real.armed -or $s.real.position -or $s.real.pending) }
function Owners { @(Get-NetTCPConnection -State Listen -LocalPort 8780 -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique) }
try {
    try {$locked=$mutex.WaitOne(0)} catch [Threading.AbandonedMutexException] {$locked=$true}
    if(-not $locked){throw 'Activation is already running'}
    New-Item -ItemType Directory -Path $output -Force | Out-Null
    if($CheckOnly) {
        $s=Read-Status
        @{state=$s.state;real_restart_safe=(Safe-Account $s);paper_positions=@($s.paper.positions).Count;summary_exists=(Test-Path -LiteralPath (Join-Path $experiment 'summary.json'))} | ConvertTo-Json
        exit 0
    }
    $deadline=[DateTime]::UtcNow.AddHours(3)
    while(-not (Test-Path -LiteralPath (Join-Path $experiment 'summary.json'))) {
        $p=Get-Content -LiteralPath (Join-Path $experiment 'progress.json') -Raw | ConvertFrom-Json
        if($p.state -eq 'ERROR'){throw "Training failed: $($p.error)"}
        if([DateTime]::UtcNow -ge $deadline){throw 'Training wait timeout; running bot unchanged'}
        Report 'WAITING_MODEL' @{completed_jobs=$p.completed_jobs}
        Start-Sleep -Seconds 10
    }
    Set-Location -LiteralPath $taskRoot
    & $python -m backend.multi_market.paper_exit_router --prepare
    if($LASTEXITCODE -ne 0){throw 'Candidate structural validation failed; bot unchanged'}
    $s=Read-Status
    $intentPath=Join-Path $output 'transition-intent.json'
    $intent=if(Test-Path -LiteralPath $intentPath){Get-Content -LiteralPath $intentPath -Raw | ConvertFrom-Json}else{$null}
    if($s.dynamic_exit.paper_policy.state -eq 'SEQUENTIAL_PAPER') {
        if($intent -and -not $intent.completed_at){Set-Paper ([bool]$intent.paper_enabled);Save-Intent @{paper_enabled=$intent.paper_enabled;completed_at=(Get-Date).ToString('o')}}
        Report 'ACTIVE' 'Already active';exit 0
    }
    while(-not (Safe-Account $s)) {
        Report 'WAITING_ACCOUNT' 'Disconnect real account before restart; real orders will not be touched'
        if([DateTime]::UtcNow -ge $deadline){throw 'Real account connected; activation deferred'}
        Start-Sleep -Seconds 10
        $s=Read-Status
    }
    $resume=if($intent -and -not $intent.completed_at){[bool]$intent.paper_enabled}else{[bool]$s.paper.enabled}
    Save-Intent @{paper_enabled=$resume;created=(Get-Date).ToString('o');completed_at=$null}
    Set-Paper $false
    $paused=$true
    $deadline=[DateTime]::UtcNow.AddHours([Math]::Max(1,[double]$s.settings.max_hold_hours)+.25)
    # Existing positions keep normal old-policy supervision until they close.
    do {
        $s=Read-Status
        if(-not (Safe-Account $s)){throw 'Real account state changed; restart cancelled'}
        if(@($s.paper.positions).Count -eq 0){break}
        Report 'WAITING_POSITIONS' @{open=@($s.paper.positions).Count;new_entries_paused=$true}
        if([DateTime]::UtcNow -ge $deadline){throw 'Open positions wait timeout; entry setting restored'}
        Start-Sleep -Seconds 5
    } while($true)
    $owners=@(Owners)
    if($owners.Count -ne 1){throw 'Unexpected port ownership; nothing stopped'}
    $target=Get-CimInstance Win32_Process -Filter "ProcessId=$($owners[0])"
    $parent=Get-CimInstance Win32_Process -Filter "ProcessId=$($target.ParentProcessId)"
    if($target.CommandLine -notmatch '\s-m\s+backend\.multi_market\s*$' -or ($target.ExecutablePath -ine $pythonWindowless -and $parent.ExecutablePath -ine $pythonWindowless)) {
        throw 'Unrecognized service process; nothing stopped'
    }
    $fresh=Read-Status
    if(-not (Safe-Account $fresh) -or @($fresh.paper.positions).Count -ne 0 -or $fresh.paper.enabled){throw 'Restart precondition changed'}
    Report 'RESTARTING' 'No real account or open PAPER position'
    Stop-Process -Id $target.ProcessId
    $portDeadline=[DateTime]::UtcNow.AddSeconds(20)
    while(@(Owners).Count -gt 0 -and [DateTime]::UtcNow -lt $portDeadline){Start-Sleep -Milliseconds 300}
    if(@(Owners).Count -gt 0){throw 'Port still occupied; no duplicate service started'}
    Start-Process -FilePath $pythonWindowless -ArgumentList '-m','backend.multi_market' -WorkingDirectory $taskRoot -WindowStyle Hidden
    $readyDeadline=[DateTime]::UtcNow.AddSeconds(90)
    do {
        Start-Sleep -Seconds 1
        try {$s=Read-Status} catch {$s=$null}
        if($s -and $s.dynamic_exit.paper_policy.state -eq 'SEQUENTIAL_PAPER'){break}
    } while([DateTime]::UtcNow -lt $readyDeadline)
    if(-not $s -or $s.dynamic_exit.paper_policy.state -ne 'SEQUENTIAL_PAPER'){throw 'New PAPER model activation not confirmed'}
    Set-Paper $resume
    $paused=$false
    Save-Intent @{paper_enabled=$resume;completed_at=(Get-Date).ToString('o')}
    Report 'ACTIVE' @{version=$s.dynamic_exit.paper_policy.activation.version;paper_enabled=$resume;real_unchanged=$true}
} catch {
    Report 'ERROR' $_.Exception.Message
    throw
} finally {
    if($paused){try{Set-Paper $resume}catch{}}
    if($locked){$mutex.ReleaseMutex()}
    $mutex.Dispose()
}
