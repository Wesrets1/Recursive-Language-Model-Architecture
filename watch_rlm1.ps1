# Live view of RLM-1 training. Close any time; training keeps running.
Set-Location "c:\Users\wesre\Documents\Recursive Language Model Architecture"
$Host.UI.RawUI.WindowTitle = "RLM-1 training monitor"
while ($true) {
    Clear-Host
    $alive = [bool](Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "train\.py" -and $_.Name -match "python" })
    Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')]  training process: $(if ($alive) {'RUNNING'} else {'NOT RUNNING'})" -ForegroundColor $(if ($alive) {'Green'} else {'Red'})
    $line = ((Get-Content results\rlm1.log -Raw -ErrorAction SilentlyContinue) -split "`r" | Where-Object { $_.Trim() } | Select -Last 1)
    Write-Host "Progress:  $($line.Trim())"
    Write-Host "(each step = 8 x 1024 = 8192 tokens; pair-bound core, 1-3 loops, bptt 1)"
    Write-Host ""
    Write-Host "Validation loss (every 250 steps; per-pass = logit lens):"
    if (Test-Path results\train_rlm-1.jsonl) { Get-Content results\train_rlm-1.jsonl -Tail 6 } else { Write-Host "  (first one at step 250)" }
    Write-Host ""
    $ck = Get-Item checkpoints\rlm-1\train_state.pt -ErrorAction SilentlyContinue
    if ($ck) { Write-Host "Last checkpoint: $($ck.LastWriteTime)  ($([math]::Round(((Get-Date) - $ck.LastWriteTime).TotalMinutes,1)) min ago)" }
    Write-Host "Restarts so far: $([math]::Max(0, (Get-Content results\rlm1_attempts.log -ErrorAction SilentlyContinue | Where-Object { $_ -match 'attempt' } | Measure-Object).Count - 1))"
    Write-Host ""
    Write-Host "To stop training: create a file named STOP in the project folder." -ForegroundColor Yellow
    Start-Sleep -Seconds 10
}
