# Attivita' pianificata di Windows per i titoli dal vivo, fase 1
# (python -m fantarepo.titoli.vivo ciclo --voti --log).
#
#   powershell -ExecutionPolicy Bypass -File scripts\pianifica_titoli.ps1            # installa
#   powershell -ExecutionPolicy Bypass -File scripts\pianifica_titoli.ps1 -Rimuovi   # rimuove
#
# Ogni giro: risultati da football-data; i voti della giornata appena finita se sono passate
# 14 ore dall'ultima partita (login su fantacalcio.it con Chrome headless e le credenziali
# del .env); esiti e qualita' delle giornate previste; previsioni della giornata dopo,
# scritte una volta sola. Senza niente di nuovo dura circa mezzo minuto.
# Gira 4 volte al giorno; se il PC e' spento parte appena possibile. Gira con l'utente
# corrente e solo a sessione aperta. Log in data\titoli_vivo\log\.
param([switch]$Rimuovi, [string[]]$Orari = @("09:40", "13:10", "17:10", "21:40"))

$nome = "fantarepo titoli dal vivo"
if ($Rimuovi) {
    Unregister-ScheduledTask -TaskName $nome -Confirm:$false
    Write-Output "Attivita' '$nome' rimossa."
    return
}
$repo = Split-Path -Parent $PSScriptRoot
$py = Join-Path $repo ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $py)) { throw "Python del venv non trovato: $py" }
$azione = New-ScheduledTaskAction -Execute $py -Argument "-m fantarepo.titoli.vivo ciclo --voti --log" -WorkingDirectory $repo
$quando = $Orari | ForEach-Object { New-ScheduledTaskTrigger -Daily -At $_ }
$opzioni = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 30) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName $nome -Action $azione -Trigger $quando -Settings $opzioni -Force `
    -Description "fantarepo: risultati (football-data), voti (fantacalcio.it), previsioni ed esiti dei giocatori come titoli." | Out-Null
Write-Output ("Attivita' '$nome' installata: ogni giorno alle " + ($Orari -join ", ") + ", repo $repo")
