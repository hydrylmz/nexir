# package_windows.ps1
# Builds and packages Nexir for easy distribution on Windows devices.

$ErrorActionPreference = "Stop"

Write-Host "==================================================" -ForegroundColor Cyan
Write-Host "           Nexir Packaging System                 " -ForegroundColor Cyan
Write-Host "==================================================" -ForegroundColor Cyan

# Step 1: Build the UI binary in Release mode
Write-Host "[1/5] Building Nexir UI in release mode..." -ForegroundColor Yellow
cargo build -p ui --release --locked

# Step 2: Create distribution directory
$distDir = Join-Path $PSScriptRoot "nexir_dist"
if (Test-Path $distDir) {
    Remove-Item -Recurse -Force $distDir
}
New-Item -ItemType Directory -Path $distDir | Out-Null
Write-Host "[2/5] Created output directory: $distDir" -ForegroundColor Green

# Step 3: Copy the executable
$binSource = Join-Path $PSScriptRoot "target\release\ui.exe"
$binDest = Join-Path $distDir "nexir.exe"
Copy-Item $binSource $binDest
Write-Host "[3/5] Bundled executable: nexir.exe" -ForegroundColor Green

# Step 4: Copy FFmpeg DLLs
Write-Host "[4/5] Copying FFmpeg shared libraries from C:\ffmpeg\bin..." -ForegroundColor Yellow
$ffmpegBin = "C:\ffmpeg\bin"
$ffmpegDlls = @(
    "avcodec-62.dll",
    "avdevice-62.dll",
    "avfilter-11.dll",
    "avformat-62.dll",
    "avutil-60.dll",
    "swresample-6.dll",
    "swscale-9.dll"
)

foreach ($dll in $ffmpegDlls) {
    $dllPath = Join-Path $ffmpegBin $dll
    if (Test-Path $dllPath) {
        Copy-Item $dllPath (Join-Path $distDir $dll)
        Write-Host "  -> Copied $dll" -ForegroundColor DarkGray
    } else {
        Write-Warning "FFmpeg DLL not found: $dllPath"
    }
}

# The release is proprietary, so the FFmpeg it ships beside must be LGPL. A GPL
# avcodec (libx264/libx265) would put a GPL obligation on the whole bundle, and
# FFmpeg compiles its configuration string into that DLL, so check the file that
# is about to be shipped rather than trusting what C:\ffmpeg is supposed to hold.
$avcodec = Join-Path $distDir "avcodec-62.dll"
$avcodecText = [IO.File]::ReadAllText($avcodec, [Text.Encoding]::ASCII)
$gplMarkers = @("--enable-gpl", "--enable-nonfree", "libx264", "libx265") |
    Where-Object { $avcodecText.Contains($_) }
if ($gplMarkers) {
    throw "C:\ffmpeg\bin is not an LGPL FFmpeg build (found: $($gplMarkers -join ', ')). " +
        "Install the LGPL archive (see THIRD_PARTY_NOTICES.md) before packaging."
}
Write-Host "  -> Verified the FFmpeg build reports an LGPL configuration" -ForegroundColor DarkGray

# Step 4b: Licence files travel with the binary, not with the repository.
foreach ($licence in @(
    @{ Source = "LICENSE";                Dest = "LICENSE.txt" },
    @{ Source = "THIRD_PARTY_NOTICES.md"; Dest = "THIRD_PARTY_NOTICES.md" },
    @{ Source = "C:\ffmpeg\LICENSE.txt";  Dest = "FFMPEG_LICENSE.txt" },
    @{ Source = "licenses\OFL-1.1.txt";   Dest = "OFL-1.1.txt" },
    @{ Source = "licenses\UFL-1.0.txt";   Dest = "UFL-1.0.txt" }
)) {
    $sourcePath = if ([IO.Path]::IsPathRooted($licence.Source)) {
        $licence.Source
    } else {
        Join-Path $PSScriptRoot $licence.Source
    }
    if (-not (Test-Path $sourcePath)) {
        throw "Licence file missing: $sourcePath"
    }
    Copy-Item $sourcePath (Join-Path $distDir $licence.Dest)
    Write-Host "  -> Bundled $($licence.Dest)" -ForegroundColor DarkGray
}

# The release README is a tracked file, not generated here: the Windows release
# workflow copies the same dist\README.txt, so a local ZIP and a CI ZIP ship the
# same bytes (see .gitattributes for the line-ending pin).
$readmeSource = Join-Path $PSScriptRoot "dist\README.txt"
if (-not (Test-Path $readmeSource)) {
    throw "README template missing: $readmeSource"
}
Copy-Item $readmeSource (Join-Path $distDir "README.txt")
Write-Host "  -> Bundled README.txt" -ForegroundColor DarkGray

# Step 5: Archive everything into a single zip file
# The asset name changed from nexir-x86_64-pc-windows-msvc.zip in v0.1.3; see
# ui/src/self_update.rs (WINDOWS_ASSET) and .github/workflows/release.yml.
$assetName = "nexir-windows-x86_64.zip"
$zipFile = Join-Path $PSScriptRoot $assetName
if (Test-Path $zipFile) {
    Remove-Item $zipFile
}

Write-Host "[5/5] Creating zip archive: $assetName..." -ForegroundColor Yellow
Compress-Archive -Path (Join-Path $distDir "*") -DestinationPath $zipFile

# Check the archive that was actually written, with the same required list as
# .github/workflows/release.yml's "Check the release asset contents" step.
Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive = [IO.Compression.ZipFile]::OpenRead($zipFile)
try {
    $names = $archive.Entries | ForEach-Object { $_.FullName }
    $required = @(
        "nexir.exe", "README.txt", "LICENSE.txt", "THIRD_PARTY_NOTICES.md",
        "FFMPEG_LICENSE.txt", "OFL-1.1.txt", "UFL-1.0.txt",
        "avcodec-62.dll", "avdevice-62.dll", "avfilter-11.dll", "avformat-62.dll",
        "avutil-60.dll", "swresample-6.dll", "swscale-9.dll"
    )
    $missing = $required | Where-Object { $names -notcontains $_ }
    if ($missing) { throw "the release ZIP is missing: $($missing -join ', ')" }
    if ($assetName -eq "nexir-x86_64-pc-windows-msvc.zip") {
        throw "the legacy asset name would be offered to pre-0.1.3 installs"
    }
} finally {
    $archive.Dispose()
}
Write-Host "  -> Verified the release ZIP contents" -ForegroundColor DarkGray

# Clean up temp dist folder
Remove-Item -Recurse -Force $distDir

Write-Host "`n==================================================" -ForegroundColor Cyan
Write-Host "Success! Nexir packaged into $assetName" -ForegroundColor Green
Write-Host "Send this zip to anyone on Windows to run Nexir!" -ForegroundColor Green
Write-Host "==================================================" -ForegroundColor Cyan
