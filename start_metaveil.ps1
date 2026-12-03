# Starts the metaveillograph and opens its page on the Quest.
#
#   .\start_metaveil.ps1                      a made-up camera (first try: no light needed)
#   .\start_metaveil.ps1 -Camera 0            the laptop's webcam; a phone showing the lamp page is the light
#   .\start_metaveil.ps1 -Camera 0 -Photo     the same, and keep a long exposure from the webcam with the run
#   .\start_metaveil.ps1 -Camera 0 -Lamp none -Preview   the webcam and a plain steady light
#   .\start_metaveil.ps1 -Camera rtsp://...   any stream OpenCV can open
#   .\start_metaveil.ps1 -NoHeadset           only the pages on this computer
#
# Stop with Ctrl-C (the run is saved under runs\), or: New-Item STOP_METAVEIL
param(
    [string]$Camera = "sim",
    [int]$Port = 8097,
    [string]$Serial = "",
    [string]$Offset = "",
    [string]$Hand = "right",
    [string]$Lamp = "",
    [string]$Gain = "",
    [switch]$Photo,
    [switch]$Preview,
    [switch]$NoHeadset
)
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $env:USERPROFILE "anaconda3\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
if (-not $Lamp) { if ($Camera -eq "sim") { $Lamp = "none" } else { $Lamp = "page" } }

$pyArgs = @("`"$here\metaveil.py`"", "--camera", $Camera, "--port", $Port, "--lamp", $Lamp)
if ($Preview) { $pyArgs += "--preview" }
if ($Photo) { $pyArgs += "--photo" }
if ($Offset) { $pyArgs += "--offset=$Offset" }
if ($Gain) { $pyArgs += "--gain=$Gain" }
$proc = Start-Process -FilePath $py -ArgumentList $pyArgs -NoNewWindow -PassThru

try {
    $up = $false
    foreach ($i in 1..40) {
        Start-Sleep -Milliseconds 250
        try { Invoke-WebRequest "http://127.0.0.1:$Port/state" -UseBasicParsing -TimeoutSec 2 | Out-Null; $up = $true; break } catch {}
    }
    if (-not $up) { Write-Host "The metaveillograph did not start."; exit 1 }

    # a new address each start, so the headset loads the page afresh instead of showing an old tab
    $page = "http://localhost:$Port/?s=" + [DateTimeOffset]::Now.ToUnixTimeSeconds()
    if ($Hand -eq "left") { $page += "&hand=left" }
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
}
finally {
    # A run that was cut short leaves a webcam on the fixed exposure it was given: put it back.
    if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
    if ($Lamp -eq "page" -and $Camera -match '^\d+$' -and (Test-Path (Join-Path $here "camera_before.json"))) {
        & $py "$here\metaveil.py" --restore-camera $Camera
    }
}
