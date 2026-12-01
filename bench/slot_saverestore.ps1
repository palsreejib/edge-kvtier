# Slot save/restore benchmark for M3 reload cost (M-6). Server must already be running.
$Server = "http://127.0.0.1:8080"
$Out    = "bench\results\raw\2026-12-01_igpu_slot-saverestore_q4.csv"
$Sizes  = 1000, 2000, 4000, 8000, 16000
$Reps   = 3
$rows   = @()

function Post($path, $body) {
    $json = if ($body) { $body | ConvertTo-Json } else { "{}" }
    Invoke-RestMethod -Uri "$Server$path" -Method Post -Body $json `
        -ContentType "application/json" -TimeoutSec 1800
}

foreach ($n in $Sizes) {
    Post "/slots/0?action=erase" $null | Out-Null
    Write-Host "Filling slot with ~$n tokens..."
    Post "/completion" @{ prompt = ("hello " * $n); n_predict = 0; cache_prompt = $true; id_slot = 0 } | Out-Null
    $file = "s$n.bin"

    for ($rep = 1; $rep -le $Reps; $rep++) {
        $sw = [Diagnostics.Stopwatch]::StartNew()
        $s  = Post "/slots/0?action=save" @{ filename = $file }
        $saveWall = $sw.Elapsed.TotalMilliseconds

        Post "/slots/0?action=erase" $null | Out-Null

        $sw.Restart()
        $t  = Post "/slots/0?action=restore" @{ filename = $file }
        $restoreWall = $sw.Elapsed.TotalMilliseconds

        $rows += [PSCustomObject]@{
            target_tokens   = $n
            kv_type         = "q4_0"
            rep             = $rep
            n_saved         = $s.n_saved
            n_written       = $s.n_written
            save_ms         = $s.timings.save_ms
            save_wall_ms    = [math]::Round($saveWall, 2)
            n_restored      = $t.n_restored
            n_read          = $t.n_read
            restore_ms      = $t.timings.restore_ms
            restore_wall_ms = [math]::Round($restoreWall, 2)
        }
        Write-Host "  n=$n rep=$rep tokens=$($s.n_saved) bytes=$($s.n_written) save=$($s.timings.save_ms) ms restore=$($t.timings.restore_ms) ms"
    }
}

$rows | Export-Csv -Path $Out -NoTypeInformation -Encoding ascii
Write-Host "Wrote $Out"