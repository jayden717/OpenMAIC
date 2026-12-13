# Start OpenMAIC and its local document, speech, and optional video services.
[CmdletBinding()]
param(
    [string]$CondaExe = 'C:\ProgramData\miniforge3\Scripts\conda.exe',
    [string]$CortexDatabaseScript = 'E:\Stock\Code\cortex\start-database.ps1',
    [string]$DockerDistro = 'Cortex-Ubuntu-24.04',
    [string]$DockerUser = 'cortexops'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Test-ServiceReady {
    param([hashtable]$Service)

    try {
        $response = Invoke-RestMethod -Uri $Service.Probe -TimeoutSec 2 -UseBasicParsing -MaximumRedirection 0
        if ($response.status -ne 'ok' -or $response.($Service.IdentityField) -ne $Service.Identity) {
            return $false
        }
        if ($Service.Name -eq 'OpenMAIC' -and -not $response.accessCodeConfigured) {
            # Liveness alone can pass while course requests fail against PostgreSQL.
            $null = Invoke-RestMethod -Uri 'http://127.0.0.1:3000/api/stages' -TimeoutSec 3 -UseBasicParsing -MaximumRedirection 0
        }
        return $true
    } catch {
        return $false
    }
}

function Test-TcpPort {
    param([string]$Address, [int]$Port)

    $socket = [Net.Sockets.TcpClient]::new()
    try {
        return $socket.ConnectAsync($Address, $Port).Wait(2000)
    } catch {
        return $false
    } finally {
        $socket.Dispose()
    }
}
function Get-LocalSetting {
    param([string]$Root, [string]$Name)

    $value = [Environment]::GetEnvironmentVariable($Name, 'Process')
    if ($value) { return $value }
    $path = Join-Path $Root '.env.local'
    if (Test-Path -LiteralPath $path -PathType Leaf) {
        $match = Select-String -LiteralPath $path -Pattern "^\s*(?:export\s+)?$Name\s*=" |
            Select-Object -Last 1 -ExpandProperty Line
        if ($match) { return ($match -split '=', 2)[1].Trim().Trim('"', "'") }
    }
}

function Ensure-PostgresAvailable {
    param([string]$Root, [string]$DatabaseScript)

    $connection = Get-LocalSetting -Root $Root -Name DATABASE_URL

    $database = $null
    if (-not [Uri]::TryCreate($connection, [UriKind]::Absolute, [ref]$database) -or
        -not $database.Host) {
        throw 'Set DATABASE_URL for the shared PostgreSQL instance in .env.local.'
    }
    $port = if ($database.Port -gt 0) { $database.Port } else { 5432 }
    $address = $database.DnsSafeHost
    $endpoint = "$($address):$port"
    if (Test-TcpPort $address $port) {
        Write-Host "PostgreSQL is already reachable at $endpoint."
        return
    }

    if (-not $database.IsLoopback -or $port -ne 15432) {
        throw "PostgreSQL at $endpoint is unreachable. Automatic startup is available for the shared local Cortex database on port 15432."
    }
    if (-not (Test-Path -LiteralPath $DatabaseScript -PathType Leaf)) {
        throw "Cortex database startup script was not found at $DatabaseScript."
    }

    Write-Host "Starting shared Cortex PostgreSQL at $endpoint..."
    & $DatabaseScript
    if (-not (Test-TcpPort $address $port)) {
        throw "PostgreSQL at $endpoint is still unreachable after the Cortex startup script returned."
    }
}

function Test-VideoRenderReady {
    param([string]$Url)

    try {
        $response = Invoke-WebRequest -Uri "$Url/health" -TimeoutSec 2 -UseBasicParsing -MaximumRedirection 0
        $health = $response.Content | ConvertFrom-Json
        return ($health.ok -eq $true -and $response.Headers['x-openmaic-render-owner-bound'] -contains '1')
    } catch {
        return $false
    }
}

function Ensure-VideoRenderAvailable {
    param([string]$Root, [string]$Distro, [string]$User)

    $url = Get-LocalSetting -Root $Root -Name RENDER_SERVICE_URL
    if (-not $url -or $url.TrimEnd('/') -ne 'http://127.0.0.1:9000') { return }
    $url = $url.TrimEnd('/')
    if (Test-VideoRenderReady $url) {
        Write-Host "Video renderer is already running at $url."
        return
    }

    try {
        Write-Host "Starting the OpenMAIC video renderer at $url..."
        & wsl.exe -d $Distro -u $User --cd $Root -- docker compose -f compose.render.local.yml up -d --no-build
        if ($LASTEXITCODE -ne 0) { throw 'Docker Compose could not start the video renderer.' }
        $timer = [Diagnostics.Stopwatch]::StartNew()
        while (-not (Test-VideoRenderReady $url)) {
            if ($timer.Elapsed.TotalSeconds -ge 45) {
                throw 'The video renderer did not pass its health check within 45 seconds.'
            }
            Start-Sleep -Milliseconds 500
        }
        Write-Host 'Video renderer is ready.'
    } catch {
        Write-Warning "$($_.Exception.Message) OpenMAIC can still export a video project ZIP."
    }
}

$root = $PSScriptRoot
$package = Get-Content -LiteralPath (Join-Path $root 'package.json') -Raw | ConvertFrom-Json
$pnpm = ($package.packageManager -split '\+', 2)[0]
$condaArgs = @('run', '--no-capture-output', '-n', 'py314')
$cosyVoiceRuntime = Get-LocalSetting -Root $root -Name OPENMAIC_COSYVOICE_RUNTIME_DIR
$services = @(
    @{
        Name = 'MinerU'; Port = 8888
        Probe = 'http://127.0.0.1:8888/'
        IdentityField = 'service'; Identity = 'openmaic-mineru-bridge'
        Args = $condaArgs + @('python', '-B', 'scripts\mineru_bridge.py')
    }
    @{
        Name = 'TTS'; Port = 8890
        Probe = 'http://127.0.0.1:8890/'
        IdentityField = 'service'; Identity = 'openmaic-sapi-tts'
        Args = $condaArgs + @('python', '-B', 'scripts\windows_tts_bridge.py')
    }
    if ($cosyVoiceRuntime) {
        @{
            Name = 'CosyVoice'; Port = 8891
            Probe = 'http://127.0.0.1:8891/'
            IdentityField = 'service'; Identity = 'openmaic-cosyvoice-tts'
            # Loading the FP32 model and preparing the voice can exceed 3 min after a build.
            ReadyTimeoutSec = 360
            Args = $condaArgs + @('python', '-B', 'scripts\cosyvoice_tts_bridge.py')
        }
    }
    @{
        Name = 'OpenMAIC'; Port = 3000
        Probe = 'http://127.0.0.1:3000/api/health'
        IdentityField = 'version'; Identity = $package.version
        ReadyTimeoutSec = 120
        Args = $condaArgs + @('npm.cmd', 'exec', '--yes', "--package=$pnpm", '--',
                             'pnpm', 'start', '--hostname', '127.0.0.1', '--port', '3000')
    }
)

$mutex = [System.Threading.Mutex]::new($false, 'Local\OpenMAIC-Startup-3000-8888')
$ownsMutex = $false
$started = @()
$originalEnv = @{}
try {
    try {
        $ownsMutex = $mutex.WaitOne(0)
    } catch [System.Threading.AbandonedMutexException] {
        $ownsMutex = $true
    }
    if (-not $ownsMutex) { throw 'Another OpenMAIC startup is in progress.' }

    Ensure-PostgresAvailable -Root $root -DatabaseScript $CortexDatabaseScript
    Ensure-VideoRenderAvailable -Root $root -Distro $DockerDistro -User $DockerUser

    $pending = @()
    foreach ($service in $services) {
        if (Test-ServiceReady $service) {
            Write-Host "$($service.Name) is already running on 127.0.0.1:$($service.Port)."
            continue
        }
        $listeners = @(Get-NetTCPConnection -LocalPort $service.Port -State Listen -ErrorAction SilentlyContinue)
        if ($listeners.Count -gt 0) {
            $ownerPids = ($listeners.OwningProcess | Sort-Object -Unique) -join ', '
            throw "Port $($service.Port) is occupied by PID $ownerPids and did not pass the $($service.Name) health check."
        }
        $pending += $service
    }

    if ($pending.Count -gt 0) {
        if (-not (Test-Path -LiteralPath $CondaExe -PathType Leaf)) {
            throw "Conda executable was not found at $CondaExe."
        }
        if ($pending.Name -contains 'OpenMAIC' -and
            -not (Test-Path -LiteralPath (Join-Path $root '.next\BUILD_ID') -PathType Leaf)) {
            throw 'OpenMAIC requires a production build. Run the build command in the deployment record first.'
        }

        $defaults = @{
            MINERU_MODEL_SOURCE = 'local'
            NEXT_TELEMETRY_DISABLED = '1'
            PDF_MINERU_CHUNK_CONCURRENCY = '1'
            DEEPSEEK_API_KEY = $null
        }
        if (-not $env:MINERU_MODEL_BASE_DIR) {
            $modelDir = [Environment]::GetEnvironmentVariable('MINERU_MODEL_BASE_DIR', 'User')
            if ($modelDir) { $defaults['MINERU_MODEL_BASE_DIR'] = $modelDir }
        }
        $mineruOnnxDevice = Get-LocalSetting -Root $root -Name MINERU_MODEL_ONNX_DEVICE
        if ($mineruOnnxDevice) {
            $defaults['MINERU_MODEL_ONNX_DEVICE'] = $mineruOnnxDevice
        }
        if ($cosyVoiceRuntime) {
            $defaults['OPENMAIC_COSYVOICE_RUNTIME_DIR'] = $cosyVoiceRuntime
        }
        if ($env:PDF_MINERU_CHUNK_CONCURRENCY) {
            $defaults.Remove('PDF_MINERU_CHUNK_CONCURRENCY')
        }
        foreach ($name in $defaults.Keys) {
            $originalEnv[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
            [Environment]::SetEnvironmentVariable($name, $defaults[$name], 'Process')
        }

        $logDir = Join-Path $root "logs\startup-$(Get-Date -Format 'yyyyMMdd-HHmmss')-$PID"
        New-Item -ItemType Directory -Path $logDir -Force | Out-Null
        foreach ($service in $pending) {
            Write-Host "Starting $($service.Name) on 127.0.0.1:$($service.Port)..."
            $stderr = Join-Path $logDir "$($service.Name).stderr.log"
            $processOptions = @{
                FilePath = $CondaExe
                ArgumentList = $service.Args
                WorkingDirectory = $root
                WindowStyle = 'Hidden'
                RedirectStandardOutput = (Join-Path $logDir "$($service.Name).stdout.log")
                RedirectStandardError = $stderr
                PassThru = $true
            }
            $process = Start-Process @processOptions
            $started += $process

            $timer = [Diagnostics.Stopwatch]::StartNew()
            $readyTimeout = if ($service.ContainsKey('ReadyTimeoutSec')) { $service.ReadyTimeoutSec } else { 60 }
            while (-not (Test-ServiceReady $service)) {
                if ($process.HasExited) {
                    throw "$($service.Name) exited with code $($process.ExitCode). See $stderr"
                }
                if ($timer.Elapsed.TotalSeconds -ge $readyTimeout) {
                    throw "$($service.Name) did not pass its health check within $readyTimeout seconds. See $stderr"
                }
                Start-Sleep -Milliseconds 400
            }
            Write-Host "$($service.Name) is ready."
        }
        Write-Host "Logs in $logDir"
    }

    Write-Host 'OpenMAIC is available at http://127.0.0.1:3000'
} catch {
    $startupError = $_
    for ($i = $started.Count - 1; $i -ge 0; $i--) {
        if (-not $started[$i].HasExited) {
            try {
                & taskkill.exe /PID $started[$i].Id /T /F 2>$null | Out-Null
                if ($LASTEXITCODE -ne 0) { Write-Warning "Could not stop launcher PID $($started[$i].Id)." }
            } catch {
                Write-Warning "Could not stop launcher PID $($started[$i].Id)."
            }
        }
    }
    throw $startupError
} finally {
    foreach ($name in $originalEnv.Keys) {
        [Environment]::SetEnvironmentVariable($name, $originalEnv[$name], 'Process')
    }
    if ($ownsMutex) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
