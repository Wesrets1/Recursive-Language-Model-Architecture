# Continuous training of RLM-1 on the Arc GPU. Resumes from checkpoints\rlm-1 after any restart.
# To stop: create a file named STOP in the project folder.
Set-Location "c:\Users\wesre\Documents\Recursive Language Model Architecture"
$env:PYTHONIOENCODING = "utf-8"

$others = Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -match "-File\s+run_rlm1\.ps1\s*$" }
if ($others) { "[$(Get-Date -Format s)] another runner is already running" | Out-File results\rlm1_attempts.log -Append; exit 1 }

Remove-Item STOP -ErrorAction SilentlyContinue
$attempt = 0
while (-not (Test-Path STOP)) {
    $attempt++
    "[$(Get-Date -Format s)] attempt $attempt" | Out-File results\rlm1_attempts.log -Append
    python train.py --preset rlm-1 --corpus mix --steps 1000000 --batch-size 1 --accum 8 --lr 2e-3 --lr-muon 5e-3 --warmup-steps 200 --decay-frac 0.15 `
        --optimizer muon --save-every 50 --eval-every 250 --keep 5 --out-dir checkpoints\rlm-1 --run-name rlm-1 *>> results\rlm1.log
    Start-Sleep -Seconds 30
}
"[$(Get-Date -Format s)] stopped by STOP file" | Out-File results\rlm1_attempts.log -Append
