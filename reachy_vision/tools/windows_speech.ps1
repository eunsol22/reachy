param([string]$Wave)

$ErrorActionPreference = 'Stop'
try {
    Add-Type -AssemblyName System.Speech
    $speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $voice = $speaker.GetInstalledVoices() |
        Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -eq 'ko-KR' } |
        Select-Object -First 1
    if (-not $voice) { throw 'No Korean Windows speech voice (ko-KR) found.' }
    $speaker.SelectVoice($voice.VoiceInfo.Name)
    if (-not $Wave) { $speaker.SetOutputToDefaultAudioDevice() }
    [Console]::WriteLine('ready')
    while ($line = [Console]::ReadLine()) {
        $text = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($line))
        if ($Wave) { $speaker.SetOutputToWaveFile($Wave) }
        $speaker.Speak($text)
        if ($Wave) { $speaker.SetOutputToNull() }
        [Console]::WriteLine('spoken')
    }
}
catch {
    [Console]::WriteLine('error ' + $_.Exception.Message)
    exit 1
}
finally {
    if ($speaker) { $speaker.Dispose() }
}
