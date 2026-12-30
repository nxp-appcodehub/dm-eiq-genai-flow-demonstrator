$ErrorActionPreference = 'Stop'
$state = Join-Path $PSScriptRoot 'data/processes.json'
if (Test-Path -LiteralPath $state) {
    $info = Get-Content -LiteralPath $state -Raw | ConvertFrom-Json
    $appPid = [int]$info.app_pid
    $proc = Get-CimInstance Win32_Process -Filter "ProcessId = $appPid" -ErrorAction SilentlyContinue
    if ($proc -and $proc.CommandLine -match 'app\.py') {
        Stop-Process -Id $appPid
    }
    if ($info.container_started) {
        docker stop nxp-moorcheh-pc-demo | Out-Null
    }
    Remove-Item -LiteralPath $state
} else {
    Write-Host 'No background demo process recorded. Stop a foreground app with Ctrl+C.'
}
