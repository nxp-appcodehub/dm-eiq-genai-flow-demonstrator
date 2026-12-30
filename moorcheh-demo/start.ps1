$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$license = Join-Path $HOME '.moorcheh-edge/license.key'
if (!(Test-Path -LiteralPath $license)) {
    throw 'Moorcheh license missing at ~/.moorcheh-edge/license.key. Install your existing Edge license first.'
}
docker version --format '{{.Server.Version}}' | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Start Docker Desktop first.' }
$name = 'nxp-moorcheh-pc-demo'
$existing = docker ps -a --filter "name=^/$name$" --format '{{.Names}}'
if (!$existing) {
    $licensePath = $license.Replace('\','/')
    docker run --rm -d --name $name -p '127.0.0.1:18083:8080' --tmpfs '/app/data:rw,mode=0777' -v "${licensePath}:/app/license.key:ro" moorcheh/moorcheh-edge:0.2.4 | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'Could not start the Edge container.' }
} else {
    $running = docker ps --filter "name=^/$name$" --format '{{.Names}}'
    if (!$running) { throw "A stopped container named $name already exists. Inspect it before starting." }
}
try { Invoke-RestMethod 'http://127.0.0.1:11434/api/tags' -TimeoutSec 3 | Out-Null }
catch {
    $log = Join-Path $root 'data'
    New-Item -ItemType Directory -Force $log | Out-Null
    Start-Process -FilePath 'ollama' -ArgumentList 'serve' -WindowStyle Hidden -RedirectStandardOutput (Join-Path $log 'ollama.out.log') -RedirectStandardError (Join-Path $log 'ollama.err.log')
    $ready = $false
    for ($i=0; $i -lt 60; $i++) {
        Start-Sleep -Milliseconds 500
        try { Invoke-RestMethod 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2 | Out-Null; $ready=$true; break } catch {}
    }
    if (!$ready) { throw 'Ollama did not start. See data/ollama.err.log.' }
}
Write-Host 'Open http://127.0.0.1:8765 after indexing completes.'
Push-Location $root
try {
    $venvPython = Join-Path $root '.venv/Scripts/python.exe'
    if (Test-Path -LiteralPath $venvPython) { & $venvPython -B app.py }
    else { python -B app.py }
} finally { Pop-Location }
