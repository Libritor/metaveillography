# Starts the metaveillograph and opens its page on the Quest.
#
#   .\start_metaveil.ps1                      a made-up camera (first try: no light needed)
#   .\start_metaveil.ps1 -Camera 0 -Preview   the laptop's webcam, with its picture in a window
#   .\start_metaveil.ps1 -Camera rtsp://...   any stream OpenCV can open
#   .\start_metaveil.ps1 -NoHeadset           only the page on this computer
#
# Stop with Ctrl-C (the run is saved under runs\), or: New-Item STOP_METAVEIL
param(
    [string]$Camera = "sim",
    [int]$Port = 8097,
    [string]$Serial = "",
    [string]$Offset = "",
    [string]$Hand = "right",
    [switch]$Preview,
    [switch]$NoHeadset
)
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $env:USERPROFILE "anaconda3\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

$pyArgs = @("`"$here\metaveil.py`"", "--camera", $Camera, "--port", $Port)
if ($Preview) { $pyArgs += "--preview" }
if ($Offset) { $pyArgs += "--offset=$Offset" }
$proc = Start-Process -FilePath $py -ArgumentList $pyArgs -NoNewWindow -PassThru

$up = $false
foreach ($i in 1..40) {
    Start-Sleep -Milliseconds 250
    try { Invoke-WebRequest "http://127.0.0.1:$Port/state" -UseBasicParsing -TimeoutSec 2 | Out-Null; $up = $true; break } catch {}
}
if (-not $up) { Write-Host "The metaveillograph did not start."; exit 1 }

$page = "http://localhost:$Port/"
if ($Hand -eq "left") { $page += "?hand=left" }
if (-not $NoHeadset) {
    $adb = @()
    if ($Serial) { $adb = @("-s", $Serial) }
    $found = (& adb devices) | Select-String "\sdevice$"
    if (-not $found) {
        Write-Host "No headset on adb. Connect it (USB, or adb connect <ip>:5555) and run this again,"
        Write-Host "or watch the page here: $page"
    } else {
        & adb @adb reverse "tcp:$Port" "tcp:$Port" | Out-Null
        & adb @adb shell am start -a android.intent.action.VIEW -d $page | Out-Null
        Write-Host "Opened $page on the headset. Put it on and press 'Enter passthrough'."
    }
}
Write-Host "Watch it being made on this computer: $page"
Wait-Process -Id $proc.Id
