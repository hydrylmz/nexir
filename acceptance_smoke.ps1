# acceptance_smoke.ps1 — reproducible UI startup / device-initialization smoke run.
#
# Part of the physical-playback acceptance harness documented in
# docs/acceptance/physical-playback-harness.md. Read that document before
# changing what this script asserts.
#
# WHAT THIS SCRIPT PROVES, and what it deliberately does not:
#
#   PROVED (label: measured)
#     - The ui binary builds, launches, and stays alive for the whole window.
#     - A wgpu adapter was selected (name/vendor/backend are captured).
#     - The CPAL output stream opened (`CPAL audio stream status: true`).
#     - InteropCapability probing completed without a panic or crash report.
#
#   NOT PROVED (labels: not reproducible in this environment)
#     - Audible output at any physical device. Stream initialization is not
#       audible evidence; see the harness document for the manual procedure.
#     - Real mouse/keyboard interaction with the desktop window.
#
# Exit codes: 0 = all initialization checks passed
#             1 = one or more initialization checks failed
#             2 = build failure (nothing was launched)

param(
    [int]$Seconds = 15,
    [ValidateSet('debug', 'release')]
    [string]$Profile = 'debug'
)

$ErrorActionPreference = 'Stop'
$repoRoot = $PSScriptRoot
$exe = Join-Path $repoRoot "target\$Profile\ui.exe"
$log = Join-Path $repoRoot "target\$Profile\nexir_log.txt"

function Write-Result([string]$Name, [bool]$Pass, [string]$Detail) {
    $tag = if ($Pass) { 'PASS' } else { 'FAIL' }
    Write-Output ("[{0}] {1}: {2}" -f $tag, $Name, $Detail)
}

Write-Output "=== Nexir acceptance smoke (initialization evidence only) ==="
Write-Output "Profile: $Profile   Window: ${Seconds}s   Exe: $exe"

# --- 1. Build ---------------------------------------------------------------
& cargo build -p ui $(if ($Profile -eq 'release') { '--release' })
if ($LASTEXITCODE -ne 0) {
    Write-Output '[FAIL] cargo build -p ui'
    exit 2
}
if (-not (Test-Path $exe)) {
    Write-Output "[FAIL] expected binary not found: $exe"
    exit 2
}

# --- 2. Launch and observe --------------------------------------------------
if (Test-Path $log) {
    Copy-Item $log "$log.prev" -Force   # keep one generation of prior evidence
}

$proc = Start-Process -FilePath $exe -WorkingDirectory $repoRoot -PassThru
$aliveSamples = 0
for ($i = 0; $i -lt $Seconds; $i++) {
    Start-Sleep -Seconds 1
    if (-not $proc.HasExited) { $aliveSamples++ } else { break }
}
$stayedAlive = ($aliveSamples -eq $Seconds)
$exitBeforeKill = $proc.HasExited

if (-not $proc.HasExited) {
    Stop-Process -Id $proc.Id -Force
    Start-Sleep -Milliseconds 500   # let the OS release the log file handle
}

# --- 3. Parse the application log -------------------------------------------
$logLines = @()
if (Test-Path $log) { $logLines = Get-Content $log }

# Every test below is a substring test, so it uses .Contains() rather than -like.
# -like treats [ and ] as a character class, so the previous '*[audio] Failed*' asked for
# one of a/u/d/i/o followed by " Failed" and never matched the line the application
# actually writes ('[audio] Failed to update preview effects: ...'), which made
# no-audio-failure impossible to fail. It also treats * and ? as wildcards, so a needle
# can never be literal here. Measured before/after: see docs/plans/00-project-status.md.
function Find-LogLine([string]$needle) { $logLines | Where-Object { $_.Contains($needle) } }

$adapterLine = Find-LogLine 'Selected GPU Adapter:' | Select-Object -First 1
$cpalLine = Find-LogLine 'CPAL audio stream status:' | Select-Object -First 1
$interopLine = Find-LogLine 'InteropCapability probed:' | Select-Object -First 1
$completed = @(Find-LogLine 'NexirApp::new: completed successfully!').Count -gt 0
$crashed = @(Find-LogLine 'NEXIR CRASH REPORT').Count -gt 0
$audioFailed = @(Find-LogLine '[audio] Failed').Count -gt 0

Write-Output ''
Write-Output '--- Evidence (verbatim log lines) ---'
Write-Output ("adapter : {0}" -f ($(if ($adapterLine) { $adapterLine.Trim() } else { '<absent>' })))
Write-Output ("cpal    : {0}" -f ($(if ($cpalLine) { $cpalLine.Trim() } else { '<absent>' })))
Write-Output ("interop : {0}" -f ($(if ($interopLine) { $interopLine.Trim() } else { '<absent>' })))

Write-Output ''
Write-Output '--- Initialization checks ---'
$allPass = $true

$ok = $stayedAlive
$allPass = $allPass -and $ok
Write-Result 'process-alive' $ok "alive for $aliveSamples/$Seconds second(s)$(if ($exitBeforeKill) { ' (exited early)' })"

$ok = [bool]$adapterLine
$allPass = $allPass -and $ok
Write-Result 'gpu-adapter-selected' $ok $(if ($adapterLine) { 'adapter line present' } else { 'no "Selected GPU Adapter" line' })

$ok = $(if ($cpalLine) { $cpalLine.Contains('status: true') } else { $false })
$allPass = $allPass -and $ok
Write-Result 'cpal-stream-open' $ok $(if ($cpalLine) { $cpalLine.Trim() } else { 'no CPAL status line' })

$ok = [bool]$interopLine
$allPass = $allPass -and $ok
Write-Result 'interop-probed' $ok $(if ($interopLine) { 'probe line present' } else { 'no InteropCapability line' })

$ok = $completed
$allPass = $allPass -and $ok
Write-Result 'startup-completed' $ok $(if ($completed) { '"NexirApp::new: completed successfully!"' } else { 'completion line missing' })

$ok = -not $crashed
$allPass = $allPass -and $ok
Write-Result 'no-crash-report' $ok $(if ($crashed) { 'crash report present in log' } else { 'none' })

$ok = -not $audioFailed
$allPass = $allPass -and $ok
Write-Result 'no-audio-failure' $ok $(if ($audioFailed) { '"[audio] Failed" present in log' } else { 'none' })

# --- 4. Environment context (informational, not a gate) ----------------------
Write-Output ''
Write-Output '--- Audio hardware present (context only, not a gate) ---'
try {
    Get-CimInstance Win32_SoundDevice -ErrorAction Stop |
        ForEach-Object { Write-Output ("  {0} [{1}]" -f $_.Name, $_.Status) }
} catch {
    Write-Output '  Win32_SoundDevice query unavailable'
}

# --- 5. Verdict ---------------------------------------------------------------
Write-Output ''
Write-Output ('RESULT: {0} — device/stream initialization {1}.' -f `
    $(if ($allPass) { 'measured (initialization)' } else { 'FAILED' }), `
    $(if ($allPass) { 'passed all checks' } else { 'one or more checks failed' }))
Write-Output 'NOT MEASURED: audible output at a physical device, and real desktop'
Write-Output 'interaction. Stream initialization is never audible evidence.'
Write-Output 'See docs/acceptance/physical-playback-harness.md for those procedures.'

if ($allPass) { exit 0 } else { exit 1 }
