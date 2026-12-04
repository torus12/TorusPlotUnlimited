param([string]$Exe = "$env:LOCALAPPDATA\Programs\TorusPlot Studio\TorusPlot.exe", [int]$Runs = 10, [int]$TimeoutS = 40)
# Repeated cold launches with the real profile: each must reach "interface connected" in the log.
$log = Join-Path $env:LOCALAPPDATA "TorusPlot\logs\torusplot.log"
$ok = 0; $hang = 0; $times = @()
for ($i = 1; $i -le $Runs; $i++) {
    $before = (Get-Content $log -ErrorAction SilentlyContinue | Measure-Object -Line).Lines
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $p = Start-Process $Exe -PassThru
    $connected = $false
    while ($sw.Elapsed.TotalSeconds -lt $TimeoutS) {
        Start-Sleep -Milliseconds 250
        $new = Get-Content $log -ErrorAction SilentlyContinue | Select-Object -Skip $before
        if ($new -match "interface connected") { $connected = $true; break }
    }
    $t = [math]::Round($sw.Elapsed.TotalSeconds, 2)
    if ($connected) {
        $ok++; $times += $t
        Start-Sleep -Milliseconds 500
        $p.Refresh(); [void]$p.CloseMainWindow()
        if (-not $p.WaitForExit(20000)) { "run ${i}: connected in $t s but did not close"; Stop-Process -Id $p.Id -Force }
        else { "run ${i}: connected in $t s, closed" }
    } else {
        $hang++
        "run ${i}: NOT connected after $t s (pid $($p.Id)); last log lines:"
        Get-Content $log | Select-Object -Skip $before | Select-Object -Last 3
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Seconds 1
}
$avg = if ($times) { [math]::Round(($times | Measure-Object -Average).Average, 2) } else { 0 }
"SUMMARY: $ok of $Runs connected, $hang hung; mean time to connected $avg s"
