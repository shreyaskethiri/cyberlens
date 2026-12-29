# Elevated Windows PowerShell 5.1 end-to-end regression for fresh-process ACL
# argument forwarding and independent ACL readback. Uses only disposable TEMP data.
[CmdletBinding()]
param()
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
if($PSVersionTable.PSVersion.Major -ne 5 -or $PSVersionTable.PSVersion.Minor -ne 1){throw 'Use Windows PowerShell 5.1.'}
$identity=[Security.Principal.WindowsIdentity]::GetCurrent()
$principal=[Security.Principal.WindowsPrincipal]::new($identity)
if(-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)){Write-Output 'ACL_FRESH_PROCESS_REGRESSION=BLOCKED; REASON=Administrator PowerShell required';exit 2}
$fixtureScript=Join-Path $PSScriptRoot 'verify_songdo_acl_elevated_fixture.ps1'
if(-not (Test-Path -LiteralPath $fixtureScript -PathType Leaf)){throw 'Elevated fixture script is missing.'}
function Quote-WindowsArgument([string]$Value){
    if($Value -notmatch '[\s"]'){return $Value}
    $b=[Text.StringBuilder]::new();[void]$b.Append('"');$slashes=0
    foreach($c in $Value.ToCharArray()){
        if($c -eq '\'){$slashes++;continue}
        if($c -eq '"'){[void]$b.Append(('\'*(2*$slashes+1)));[void]$b.Append('"');$slashes=0;continue}
        if($slashes){[void]$b.Append(('\' * $slashes));$slashes=0};[void]$b.Append($c)
    }
    if($slashes){[void]$b.Append(('\'*(2*$slashes)))};[void]$b.Append('"');return $b.ToString()
}
function Invoke-PowerShellChild([string[]]$ChildArgs,[string]$OutPath,[string]$ErrPath){
    $exe=Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $line=(@($ChildArgs|ForEach-Object{Quote-WindowsArgument ([string]$_)}) -join ' ')
    return Start-Process -FilePath $exe -ArgumentList $line -Wait -PassThru -NoNewWindow -RedirectStandardOutput $OutPath -RedirectStandardError $ErrPath
}
$testRoot=Join-Path ([IO.Path]::GetTempPath()) ('PS09 M4 ACL fresh-process regression '+[guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($testRoot)
try{
    $argOut=Join-Path $testRoot 'argument-test stdout.txt';$argErr=Join-Path $testRoot 'argument-test stderr.txt'
    $args=@('-NoProfile','-ExecutionPolicy','Bypass','-File',$fixtureScript,'-FreshProcessArgumentSelfTest')
    $argResult=Invoke-PowerShellChild $args $argOut $argErr
    $argText=Get-Content -LiteralPath $argOut -Raw
    if($argResult.ExitCode -ne 0 -or $argText -notmatch 'FRESH_PROCESS_ARGUMENT_ROUNDTRIP=PASS; SPACES=PASS; MISSING_ARGUMENT_EXIT=20'){throw "Argument regression failed (exit=$($argResult.ExitCode)); evidence=$testRoot"}

    $fullOut=Join-Path $testRoot 'full-fixture stdout.txt';$fullErr=Join-Path $testRoot 'full-fixture stderr.txt'
    $args=@('-NoProfile','-ExecutionPolicy','Bypass','-File',$fixtureScript)
    $fullResult=Invoke-PowerShellChild $args $fullOut $fullErr
    $fullText=Get-Content -LiteralPath $fullOut -Raw
    foreach($marker in @('DIRECTORY_ACL_READBACK=PASS','CHILD_FILE_ACL_READBACK=PASS; COUNT=4','JUNCTION_REPARSE_DETECTION=PASS','FRESH_PROCESS_PERSISTENCE=PASS','ACL_FIXTURE_RESULT=PASS')){
        if($fullText -notmatch [regex]::Escape($marker)){throw "Full independent ACL regression missing marker '$marker' (exit=$($fullResult.ExitCode)); evidence=$testRoot"}
    }
    if($fullResult.ExitCode -ne 0){throw "Full independent ACL regression failed (exit=$($fullResult.ExitCode)); evidence=$testRoot"}
    Write-Output 'ACL_FRESH_PROCESS_REGRESSION=PASS; ARGUMENTS=PASS; SPACE_PATH=PASS; INDEPENDENT_DIRECTORY_AND_FOUR_FILE_ACLS=PASS; JUNCTION=PASS'
    Write-Output ('REGRESSION_LOGS='+$testRoot)
    exit 0
}catch{
    Write-Output ('ACL_FRESH_PROCESS_REGRESSION=FAIL; REASON='+$_.Exception.Message)
    Write-Output ('REGRESSION_LOGS='+$testRoot)
    exit 20
}
