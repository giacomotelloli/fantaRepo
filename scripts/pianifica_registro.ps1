# Attivita' pianificata di Windows per il registro delle previsioni 1/X/2
# (python -m fantarepo.models.registro_1x2).
#
#   powershell -ExecutionPolicy Bypass -File scripts\pianifica_registro.ps1            # installa
#   powershell -ExecutionPolicy Bypass -File scripts\pianifica_registro.ps1 -Rimuovi   # rimuove
#
# Gira 5 volte al giorno, mezz'ora prima degli orari tipici di inizio della Serie A
# (12:30, 15:00, 18:00, 20:45), cosi' l'ultima previsione e l'ultima copia delle
# probabili formazioni arrivano a ridosso del fischio. Se il PC e' spento parte appena
# possibile. Gira con l'utente corrente e solo a sessione aperta.
# Log in data\registro_1x2\log\.
param([switch]$Rimuovi, [string[]]$Orari = @("09:30", "12:00", "14:30", "17:30", "20:15"))

$nome = "fantarepo registro previsioni 1X2"
if ($Rimuovi) {
    Unregister-ScheduledTask -TaskName $nome -Confirm:$false
    Write-Output "Attivita' '$nome' rimossa."
    return
}
$repo = Split-Path -Parent $PSScriptRoot
$py = Join-Path $repo ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $py)) { throw "Python del venv non trovato: $py" }
$azione = New-ScheduledTaskAction -Execute $py -Argument "-m fantarepo.models.registro_1x2 --log" -WorkingDirectory $repo
$quando = $Orari | ForEach-Object { New-ScheduledTaskTrigger -Daily -At $_ }
$opzioni = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 30) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName $nome -Action $azione -Trigger $quando -Settings $opzioni -Force `
    -Description "fantarepo: risultati e quote (football-data), probabili formazioni (fantacalcio.it), previsioni ed esiti nel registro." | Out-Null
Write-Output ("Attivita' '$nome' installata: ogni giorno alle " + ($Orari -join ", ") + ", repo $repo")
