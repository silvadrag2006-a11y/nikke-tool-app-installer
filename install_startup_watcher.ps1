param(
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"
$StartupDir = [Environment]::GetFolderPath("Startup")
$ShortcutPath = Join-Path $StartupDir "Reverse1999StudioWatcher.lnk"
$StudioRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$WatcherScript = Join-Path $StudioRoot "tools\r1999_auto_launcher.py"

if ($Uninstall) {
    if (Test-Path $ShortcutPath) {
        Remove-Item $ShortcutPath -Force
        Write-Host "Removed Startup shortcut: $ShortcutPath" -ForegroundColor Yellow
    } else {
        Write-Host "Startup shortcut not found." -ForegroundColor Gray
    }
    exit 0
}

$PythonExe = (Get-Command pythonw.exe -ErrorAction SilentlyContinue).Source
if (-not $PythonExe) {
    $PythonExe = (Get-Command python.exe -ErrorAction Stop).Source
}

$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $PythonExe
$Shortcut.Arguments = "`"$WatcherScript`""
$Shortcut.WorkingDirectory = $StudioRoot
$Shortcut.WindowStyle = 7
$Shortcut.Description = "Auto-launch Reverse: 1999 Companion Studio when Reverse: 1999 opens"
$Shortcut.Save()

Write-Host "Installed Startup shortcut: $ShortcutPath" -ForegroundColor Green

# Start watcher immediately if not already running
$existing = Get-CimInstance Win32_Process -Filter "Name='pythonw.exe' OR Name='python.exe'" |
    Where-Object { $_.CommandLine -like "*r1999_auto_launcher.py*" }
if (-not $existing) {
    Start-Process -FilePath $PythonExe -ArgumentList "`"$WatcherScript`"" -WorkingDirectory $StudioRoot -WindowStyle Hidden
    Write-Host "Started Reverse: 1999 auto-launcher watcher in background." -ForegroundColor Cyan
} else {
    Write-Host "Watcher is already running." -ForegroundColor Cyan
}
