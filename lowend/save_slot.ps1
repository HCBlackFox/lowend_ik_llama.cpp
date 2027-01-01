param(
    [string]$Filename = "pi_init.bin",
    [int]$Port = 8080,
    [int]$Slot = 0
)

$ErrorActionPreference = "Stop"
$uri = "http://127.0.0.1:$Port/slots/${Slot}?action=save"
$body = [System.Text.Encoding]::UTF8.GetBytes((@{ filename = $Filename } | ConvertTo-Json -Compress))

Write-Host "Saving slot $Slot -> '$Filename' on port $Port ..." -ForegroundColor Cyan
$r = Invoke-RestMethod -Uri $uri -Method Post -ContentType "application/json" -Body $body -TimeoutSec 120
Write-Host ("Saved '{0}': {1} tokens ({2:N1} MiB) in {3:N0} ms" -f $r.filename, $r.n_saved, ($r.n_written / 1MB), $r.timings.save_ms) -ForegroundColor Green
