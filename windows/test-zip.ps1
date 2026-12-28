# Uruchom w PowerShell 7. Każdy test używa nowego profilu i pustego katalogu roboczego.
[CmdletBinding(DefaultParameterSetName='Archive')]
param(
    [Parameter(Mandatory, ParameterSetName='Archive')][string] $Zip,
    [Parameter(Mandatory, ParameterSetName='Directory')][string] $Folder,
    [string] $TestRoot = (Join-Path $env:TEMP ("RS-próba " + [guid]::NewGuid().ToString("N").Substring(0,8)))
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $TestRoot) { throw "Katalog już istnieje: $TestRoot" }
$test = New-Item -ItemType Directory -Path $TestRoot
Write-Output "Katalog testu: $test"
if ($Zip) {
    [System.IO.Compression.ZipFile]::ExtractToDirectory((Resolve-Path -LiteralPath $Zip).Path, $test.FullName)
    $Folder = Join-Path $test.FullName "RecognitionSystem"
}
$exe = Get-Item -LiteralPath (Join-Path $Folder "RecognitionSystem.exe")
$cwd = New-Item -ItemType Directory -Path "$test\inny katalog"
$profilePath = New-Item -ItemType Directory -Path "$test\Nowy użytkownik"
$info = [System.Diagnostics.ProcessStartInfo]::new()
$info.FileName = $exe.FullName
$info.Arguments = "--self-test"
$info.WorkingDirectory = $cwd.FullName
$info.UseShellExecute = $false
$info.WindowStyle = [System.Diagnostics.ProcessWindowStyle]::Hidden
$info.Environment.Clear()
foreach ($key in 'SYSTEMROOT','WINDIR','COMSPEC','SYSTEMDRIVE','PROCESSOR_ARCHITECTURE','NUMBER_OF_PROCESSORS','PROGRAMFILES','PROGRAMDATA','USERNAME','COMPUTERNAME') {
    $info.Environment[$key] = [Environment]::GetEnvironmentVariable($key)
}
$info.Environment['PATH'] = "$env:SystemRoot\System32;$env:SystemRoot"
$info.Environment['USERPROFILE'] = $profilePath.FullName
foreach ($key in 'LOCALAPPDATA','APPDATA','TEMP','TMP') {
    $info.Environment[$key] = (New-Item -ItemType Directory -Path "$profilePath\$key").FullName
}
$report = "$profilePath\LOCALAPPDATA\RecognitionSystem"
$process = [System.Diagnostics.Process]::Start($info)
$modules = @{}
$timer = [System.Diagnostics.Stopwatch]::StartNew()
while (-not $process.WaitForExit(500)) {
    if ($timer.Elapsed.TotalMinutes -gt 6) {
        $process.Kill($true)
        throw 'Przekroczono czas testu EXE.'
    }
    $process.Refresh()
    if (!$process.HasExited) {
        try {
            foreach ($m in $process.Modules) {
                $modules[$m.FileName] = $true
            }
        } catch { if (!$process.HasExited) { throw } }
    }
}
$modules.Keys | Sort-Object | Set-Content "$test\modules.txt"
if ($process.ExitCode -ne 0) {
    if (Test-Path "$report\self-test-error.txt") { Get-Content "$report\self-test-error.txt" }
    throw "Kod zakończenia procesu: $($process.ExitCode)"
}
$external = $modules.Keys | Where-Object {
    !$_.StartsWith($exe.DirectoryName + '\', [StringComparison]::OrdinalIgnoreCase) -and
    !$_.StartsWith($env:SystemRoot + '\', [StringComparison]::OrdinalIgnoreCase)
}
if ($external) { Write-Warning "Dodatkowe moduły do sprawdzenia: $external" }
if (Get-ChildItem -LiteralPath $cwd.FullName -Force) { throw 'Wykryto zapis w katalogu roboczym.' }
$result = Get-Content "$report\self-test.json" -Raw | ConvertFrom-Json
if ($result.version -ne $exe.VersionInfo.ProductVersion -or $result.device -ne 'cpu' -or $result.backup_device -ne 'cpu') {
    throw 'Niezgodność wersji lub urządzenia.'
}
$result | ConvertTo-Json -Depth 8
Write-Output "OK, czas testu EXE w sekundach: $([math]::Round($timer.Elapsed.TotalSeconds,1))"
