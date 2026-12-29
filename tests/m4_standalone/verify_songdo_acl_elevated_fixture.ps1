# Elevated-only, disposable ACL persistence test for M4 P0.3.
# Windows PowerShell 5.1. Never targets Songdo, C:\ProgramData\PS09, or owner probes.
[CmdletBinding()]
param(
    [switch]$FreshProcessCheck,
    [switch]$ArgumentEchoCheck,
    [switch]$FreshProcessArgumentSelfTest,
    [string]$FixtureRoot,
    [string]$DevelopmentSid
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$script:AdminSid=[Security.Principal.SecurityIdentifier]::new('S-1-5-32-544')
$script:SystemSid=[Security.Principal.SecurityIdentifier]::new('S-1-5-18')
$script:DevRights=[int]([Security.AccessControl.FileSystemRights]::ReadAndExecute -bor [Security.AccessControl.FileSystemRights]::Synchronize)
$script:DirInheritance=[Security.AccessControl.InheritanceFlags]::ContainerInherit -bor [Security.AccessControl.InheritanceFlags]::ObjectInherit
$evidenceRoot=$null

function Assert-WindowsPowerShell51 {
    if($PSVersionTable.PSVersion.Major -ne 5 -or $PSVersionTable.PSVersion.Minor -ne 1){throw 'Use Windows PowerShell 5.1.'}
}
function Assert-ElevatedAdministrator {
    $identity=[Security.Principal.WindowsIdentity]::GetCurrent()
    $principal=[Security.Principal.WindowsPrincipal]::new($identity)
    if(-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)){throw 'Run this fixture in elevated Administrator PowerShell.'}
}
function Assert-ExactAcl([string]$Path,[string]$ExpectedOwner,[bool]$IsDirectory) {
    $acl=Get-Acl -LiteralPath $Path
    $owner=$acl.GetOwner([Security.Principal.SecurityIdentifier]).Value
    if($owner -ne $ExpectedOwner){throw "OWNER_MISMATCH path=$Path expected=$ExpectedOwner actual=$owner"}
    if(-not $acl.AreAccessRulesProtected){throw "DACL_NOT_PROTECTED path=$Path"}
    if(-not $acl.AreAccessRulesCanonical){throw "DACL_NOT_CANONICAL path=$Path"}
    $rules=@($acl.GetAccessRules($true,$true,[Security.Principal.SecurityIdentifier]))
    if($rules.Count -ne 3){throw "ACE_COUNT_MISMATCH path=$Path expected=3 actual=$($rules.Count)"}
    $expected=@{}
    $expected[$script:AdminSid.Value]=[int][Security.AccessControl.FileSystemRights]::FullControl
    $expected[$script:SystemSid.Value]=[int][Security.AccessControl.FileSystemRights]::FullControl
    $expected[$DevelopmentSid]=$script:DevRights
    $seen=@{}
    foreach($rule in $rules){
        $sid=$rule.IdentityReference.Value
        if(-not $expected.ContainsKey($sid)){throw "UNEXPECTED_SID path=$Path sid=$sid"}
        if($rule.AccessControlType -ne [Security.AccessControl.AccessControlType]::Allow -or $rule.IsInherited -or
            [int]$rule.FileSystemRights -ne $expected[$sid] -or
            $rule.PropagationFlags -ne [Security.AccessControl.PropagationFlags]::None){throw "ACE_MISMATCH path=$Path sid=$sid"}
        if($IsDirectory -and $rule.InheritanceFlags -ne $script:DirInheritance){throw "DIRECTORY_ACE_FLAGS_MISMATCH path=$Path sid=$sid"}
        if(-not $IsDirectory -and $rule.InheritanceFlags -ne [Security.AccessControl.InheritanceFlags]::None){throw "FILE_ACE_FLAGS_MISMATCH path=$Path sid=$sid"}
        $seen[$sid]=$true
    }
    if($seen.Count -ne 3){throw "ACE_SET_INCOMPLETE path=$Path"}
    return [pscustomobject]@{path=$Path;owner_sid=$owner;dacl_protected=$acl.AreAccessRulesProtected;canonical=$acl.AreAccessRulesCanonical;ace_count=$rules.Count;aces=@($rules|ForEach-Object{[pscustomobject]@{sid=$_.IdentityReference.Value;type=$_.AccessControlType.ToString();rights=[int]$_.FileSystemRights;inherited=$_.IsInherited;inheritance=$_.InheritanceFlags.ToString();propagation=$_.PropagationFlags.ToString()}})}
}
function Set-ExactAcl([string]$Path,[string]$OwnerSid,[bool]$IsDirectory) {
    if($IsDirectory){$acl=[Security.AccessControl.DirectorySecurity]::new()}else{$acl=[Security.AccessControl.FileSecurity]::new()}
    $acl.SetAccessRuleProtection($true,$false)
    $acl.SetOwner([Security.Principal.SecurityIdentifier]::new($OwnerSid))
    if($IsDirectory){
        foreach($sid in @($script:AdminSid,$script:SystemSid)){$acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new($sid,[Security.AccessControl.FileSystemRights]::FullControl,$script:DirInheritance,[Security.AccessControl.PropagationFlags]::None,[Security.AccessControl.AccessControlType]::Allow))}
        $acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new([Security.Principal.SecurityIdentifier]::new($DevelopmentSid),[Security.AccessControl.FileSystemRights]::ReadAndExecute,$script:DirInheritance,[Security.AccessControl.PropagationFlags]::None,[Security.AccessControl.AccessControlType]::Allow))
    }else{
        foreach($sid in @($script:AdminSid,$script:SystemSid)){$acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new($sid,[Security.AccessControl.FileSystemRights]::FullControl,[Security.AccessControl.AccessControlType]::Allow))}
        $acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new([Security.Principal.SecurityIdentifier]::new($DevelopmentSid),[Security.AccessControl.FileSystemRights]::ReadAndExecute,[Security.AccessControl.AccessControlType]::Allow))
    }
    Set-Acl -LiteralPath $Path -AclObject $acl
}
function New-ExclusiveFixtureDirectory([string]$Path) {
    if(Test-Path -LiteralPath $Path){throw 'Unique fixture path already exists.'}
    $sa=[PS09AclFixtureNative+SECURITY_ATTRIBUTES]::new()
    $sa.nLength=[Runtime.InteropServices.Marshal]::SizeOf($sa)
    $sa.lpSecurityDescriptor=[IntPtr]::Zero
    $sa.bInheritHandle=$false
    if(-not [PS09AclFixtureNative]::CreateDirectoryW($Path,[ref]$sa)){$code=[Runtime.InteropServices.Marshal]::GetLastWin32Error();throw "Exclusive fixture directory creation failed (Win32=$code)."}
}
function Assert-NoReparseTree([string]$Root) {
    foreach($item in @(Get-ChildItem -LiteralPath $Root -Force -Recurse -ErrorAction Stop)){
        if(($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0){throw "REPARSE_POINT_DETECTED path=$($item.FullName)"}
    }
}
function ConvertTo-WindowsCommandLineArgument([string]$Value) {
    # Windows PowerShell 5.1/.NET Framework has no ProcessStartInfo.ArgumentList.
    # Quote according to Windows CRT rules so spaces and trailing slashes survive.
    if($Value -notmatch '[\s"]'){return $Value}
    $builder=[Text.StringBuilder]::new()
    [void]$builder.Append('"')
    $slashes=0
    foreach($character in $Value.ToCharArray()){
        if($character -eq '\'){$slashes++;continue}
        if($character -eq '"'){
            [void]$builder.Append(('\' * (2*$slashes+1)))
            [void]$builder.Append('"')
            $slashes=0
            continue
        }
        if($slashes){[void]$builder.Append(('\' * $slashes));$slashes=0}
        [void]$builder.Append($character)
    }
    if($slashes){[void]$builder.Append(('\' * (2*$slashes)))}
    [void]$builder.Append('"')
    return $builder.ToString()
}
function Start-FixtureChild([string[]]$ChildArguments,[string]$Stdout,[string]$Stderr) {
    $ps51=Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $quoted=@($ChildArguments|ForEach-Object{ConvertTo-WindowsCommandLineArgument ([string]$_)})
    return Start-Process -FilePath $ps51 -ArgumentList ($quoted -join ' ') -Wait -PassThru -NoNewWindow -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr
}

try {
    Assert-WindowsPowerShell51
    if($ArgumentEchoCheck){
        if(-not $FixtureRoot -or $DevelopmentSid -notmatch '^S-1-5-21-'){throw 'Fresh-process verification arguments are incomplete.'}
        Write-Output 'FRESH_PROCESS_ARGUMENTS=PASS'
        Write-Output ('ARG_FIXTURE_ROOT='+$FixtureRoot)
        Write-Output ('ARG_DEVELOPMENT_SID='+$DevelopmentSid)
        exit 0
    }
    if($FreshProcessArgumentSelfTest){
        $testDir=Join-Path ([IO.Path]::GetTempPath()) ('PS09 M4 argument regression '+[guid]::NewGuid().ToString('N'))
        [void][IO.Directory]::CreateDirectory($testDir)
        try {
            $out=Join-Path $testDir 'child stdout.txt';$err=Join-Path $testDir 'child stderr.txt'
            $spacedPath=Join-Path $testDir 'fixture path with spaces\acl fixture'
            $sid='S-1-5-21-2966727441-1787720516-3202596201-1001'
            $roundTripArgs=@('-NoProfile','-ExecutionPolicy','Bypass','-File',$PSCommandPath,'-ArgumentEchoCheck','-FixtureRoot',$spacedPath,'-DevelopmentSid',$sid)
            $roundTrip=Start-FixtureChild $roundTripArgs $out $err
            $childText=Get-Content -LiteralPath $out -Raw
            if($roundTrip.ExitCode -ne 0 -or $childText -notmatch 'FRESH_PROCESS_ARGUMENTS=PASS' -or $childText -notmatch [regex]::Escape('ARG_FIXTURE_ROOT='+$spacedPath) -or $childText -notmatch [regex]::Escape('ARG_DEVELOPMENT_SID='+$sid)){throw 'Fresh child did not receive the complete spaced path and SID arguments.'}

            $out2=Join-Path $testDir 'missing-argument stdout.txt';$err2=Join-Path $testDir 'missing-argument stderr.txt'
            $incompleteArgs=@('-NoProfile','-ExecutionPolicy','Bypass','-File',$PSCommandPath,'-ArgumentEchoCheck','-FixtureRoot',$spacedPath)
            $incomplete=Start-FixtureChild $incompleteArgs $out2 $err2
            $incompleteText=Get-Content -LiteralPath $out2 -Raw
            if($incomplete.ExitCode -ne 20 -or $incompleteText -notmatch 'Fresh-process verification arguments are incomplete'){throw "Missing-argument child did not fail with the expected diagnostic (exit=$($incomplete.ExitCode))."}
            Write-Output 'FRESH_PROCESS_ARGUMENT_ROUNDTRIP=PASS; SPACES=PASS; MISSING_ARGUMENT_EXIT=20'
        } finally {Remove-Item -LiteralPath $testDir -Recurse -Force -ErrorAction SilentlyContinue}
        exit 0
    }
    Assert-ElevatedAdministrator
    if($FreshProcessCheck){
        if(-not $FixtureRoot -or $DevelopmentSid -notmatch '^S-1-5-21-'){throw 'Fresh-process verification arguments are incomplete.'}
        $expectedTemp=[IO.Path]::GetFullPath($env:TEMP).TrimEnd('\')
        $fullRoot=[IO.Path]::GetFullPath($FixtureRoot).TrimEnd('\')
        if(-not $fullRoot.StartsWith($expectedTemp+'\',[StringComparison]::OrdinalIgnoreCase)){throw 'Fixture is outside TEMP.'}
        $null=Assert-ExactAcl $fullRoot $script:AdminSid.Value $true
        $files=@(Get-ChildItem -LiteralPath $fullRoot -File -Force -ErrorAction Stop)
        if($files.Count -ne 4){throw "Expected four disposable test files in fresh process; found $($files.Count)."}
        foreach($item in $files){if(($item.Attributes -band [IO.FileAttributes]::ReparsePoint)-ne 0){throw "Unexpected reparse point: $($item.FullName)"};$null=Assert-ExactAcl $item.FullName $script:AdminSid.Value $false}
        Write-Output 'FRESH_PROCESS_ACL_READBACK=PASS'
        exit 0
    }

    if(-not ('PS09AclFixtureNative' -as [type])){
        Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class PS09AclFixtureNative {
 [StructLayout(LayoutKind.Sequential)] public struct SECURITY_ATTRIBUTES { public int nLength; public IntPtr lpSecurityDescriptor; [MarshalAs(UnmanagedType.Bool)] public bool bInheritHandle; }
 [StructLayout(LayoutKind.Sequential)] public struct LUID { public uint LowPart; public int HighPart; }
 [StructLayout(LayoutKind.Sequential)] public struct LUID_AND_ATTRIBUTES { public LUID Luid; public uint Attributes; }
 [StructLayout(LayoutKind.Sequential)] public struct TOKEN_PRIVILEGES { public uint PrivilegeCount; public LUID_AND_ATTRIBUTES Privileges; }
 [DllImport("kernel32.dll")] public static extern IntPtr GetCurrentProcess();
 [DllImport("kernel32.dll",EntryPoint="CreateDirectoryW",CharSet=CharSet.Unicode,ExactSpelling=true,SetLastError=true)] public static extern bool CreateDirectoryW(string path,ref SECURITY_ATTRIBUTES attributes);
 [DllImport("kernel32.dll",SetLastError=true)] public static extern bool CloseHandle(IntPtr h);
 [DllImport("advapi32.dll",SetLastError=true)] public static extern bool OpenProcessToken(IntPtr p,uint access,out IntPtr token);
 [DllImport("advapi32.dll",EntryPoint="LookupPrivilegeValueW",CharSet=CharSet.Unicode,SetLastError=true)] public static extern bool LookupPrivilegeValue(string system,string name,out LUID luid);
 [DllImport("advapi32.dll",SetLastError=true)] public static extern bool AdjustTokenPrivileges(IntPtr token,bool disable,ref TOKEN_PRIVILEGES state,uint length,IntPtr previous,IntPtr returned);
 public static int EnableRestorePrivilege() {
  IntPtr token; if(!OpenProcessToken(GetCurrentProcess(),0x20|0x8,out token)) return Marshal.GetLastWin32Error();
  try { LUID luid; if(!LookupPrivilegeValue(null,"SeRestorePrivilege",out luid)) return Marshal.GetLastWin32Error();
   TOKEN_PRIVILEGES tp=new TOKEN_PRIVILEGES(); tp.PrivilegeCount=1; tp.Privileges.Luid=luid; tp.Privileges.Attributes=2;
   if(!AdjustTokenPrivileges(token,false,ref tp,0,IntPtr.Zero,IntPtr.Zero)) return Marshal.GetLastWin32Error();
   return Marshal.GetLastWin32Error();
  } finally { CloseHandle(token); }
 }
}
'@
    }
    $privilegeResult=[PS09AclFixtureNative]::EnableRestorePrivilege()
    if($privilegeResult -ne 0){throw "SeRestorePrivilege could not be enabled (Win32=$privilegeResult)."}

    $temp=[IO.Path]::GetFullPath($env:TEMP).TrimEnd('\')
    if([IO.Path]::GetPathRoot($temp) -ne 'C:\'){throw 'TEMP must be on local C: for this fixture.'}
    if($temp.StartsWith('C:\ProgramData\PS09',[StringComparison]::OrdinalIgnoreCase) -or $temp -match '(?i)\\songdo(\\|$)|ACL_PROBE'){throw 'Refusing TEMP location overlapping protected data or the pre-existing probes.'}
    $id=[guid]::NewGuid().ToString('N')
    $evidenceRoot=Join-Path $temp ('PS09-M4-ACL-FIXTURE-'+$id)
    if(Test-Path -LiteralPath $evidenceRoot){throw 'Unique fixture path collision.'}
    New-ExclusiveFixtureDirectory $evidenceRoot
    $transcript=Join-Path $evidenceRoot 'diagnostic-transcript.txt'
    Start-Transcript -LiteralPath $transcript -NoClobber | Out-Null
    # Keep a space in the value passed to the fresh PowerShell process so the
    # end-to-end fixture continuously exercises command-line quoting.
    $fixture=Join-Path $evidenceRoot 'acl fixture'
    [void][IO.Directory]::CreateDirectory($fixture)
    $fixtureFiles=[ordered]@{read='read-probe.txt';write='write-probe.txt';rename='rename-probe.txt';delete='delete-probe.txt'}
    $junctionTarget=Join-Path $fixture 'junction-target'
    $junction=Join-Path $fixture 'junction-link'
    [void][IO.Directory]::CreateDirectory($junctionTarget)
    foreach($name in $fixtureFiles.Keys){[IO.File]::WriteAllText((Join-Path $fixture $fixtureFiles[$name]),('PS-09 disposable '+$name+' ACL probe'))}
    $devSid=([Security.Principal.NTAccount]::new('BR14\BDethan')).Translate([Security.Principal.SecurityIdentifier]).Value
    $DevelopmentSid=$devSid

    Write-Output "FIXTURE_ID=$id"
    Write-Output "FIXTURE_ROOT=$fixture"
    Write-Output "DIAGNOSTICS=$evidenceRoot"
    Write-Output "APPROVED_DEVELOPMENT_SID=$devSid"
    Set-ExactAcl $fixture $script:AdminSid.Value $true
    $dirReadback=Assert-ExactAcl $fixture $script:AdminSid.Value $true
    $dirReadback | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $evidenceRoot 'directory-acl.json') -Encoding UTF8
    Write-Output 'DIRECTORY_ACL_READBACK=PASS'

    $fileReadbacks=@()
    foreach($name in $fixtureFiles.Keys){$path=Join-Path $fixture $fixtureFiles[$name];Set-ExactAcl $path $script:AdminSid.Value $false;$fileReadbacks+=Assert-ExactAcl $path $script:AdminSid.Value $false}
    $fileReadbacks | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $evidenceRoot 'file-acls.json') -Encoding UTF8
    Write-Output 'CHILD_FILE_ACL_READBACK=PASS; COUNT=4'

    $cmd=Join-Path $env:WINDIR 'System32\cmd.exe'
    & $cmd /c mklink /J $junction $junctionTarget | ForEach-Object {Write-Output ([string]$_)}
    $junctionCode=$LASTEXITCODE
    if($junctionCode -ne 0 -or -not (Test-Path -LiteralPath $junction)){
        Write-Output "JUNCTION_FIXTURE=BLOCKED; EXIT=$junctionCode; EVIDENCE_PRESERVED=$evidenceRoot"
        Stop-Transcript | Out-Null
        exit 2
    }
    $junctionItem=Get-Item -LiteralPath $junction -Force
    if(($junctionItem.Attributes -band [IO.FileAttributes]::ReparsePoint) -eq 0){throw 'Created junction did not expose the ReparsePoint attribute.'}
    $detected=$false
    try {Assert-NoReparseTree $fixture} catch {if($_.Exception.Message -like 'REPARSE_POINT_DETECTED*'){$detected=$true}else{throw}}
    if(-not $detected){throw 'Reparse detector did not reject the disposable junction.'}
    Write-Output 'JUNCTION_REPARSE_DETECTION=PASS'

    $freshOut=Join-Path $evidenceRoot 'fresh-process.stdout.txt'
    $freshErr=Join-Path $evidenceRoot 'fresh-process.stderr.txt'
    $args=@('-NoProfile','-ExecutionPolicy','Bypass','-File',$PSCommandPath,'-FreshProcessCheck','-FixtureRoot',$fixture,'-DevelopmentSid',$devSid)
    $process=Start-FixtureChild $args $freshOut $freshErr
    if($process.ExitCode -ne 0){throw "Fresh PowerShell process ACL verification failed (exit=$($process.ExitCode)). See $freshOut and $freshErr."}
    $freshText=Get-Content -LiteralPath $freshOut -Raw
    if($freshText -notmatch 'FRESH_PROCESS_ACL_READBACK=PASS'){throw 'Fresh process did not report its full independent ACL verification pass.'}
    Write-Output 'FRESH_PROCESS_PERSISTENCE=PASS'

    $result=[ordered]@{schema_version=1;status='PASS';fixture_id=$id;fixture_root=$fixture;transcript=$transcript;directory_acl='PASS';file_acl='PASS';fresh_process='PASS';junction='PASS';created_utc=[DateTime]::UtcNow.ToString('o')}
    $result|ConvertTo-Json -Depth 5|Set-Content -LiteralPath (Join-Path $evidenceRoot 'fixture-result.json') -Encoding UTF8
    Write-Output 'ACL_FIXTURE_RESULT=PASS; EVIDENCE_PRESERVED=TRUE'
    Stop-Transcript|Out-Null
    exit 0
} catch {
    Write-Output ('ACL_FIXTURE_RESULT=FAIL; REASON='+$_.Exception.Message)
    if($evidenceRoot -and (Test-Path -LiteralPath $evidenceRoot)){
        try { [ordered]@{schema_version=1;status='FAIL';reason=$_.Exception.Message;fixture_root=$evidenceRoot;created_utc=[DateTime]::UtcNow.ToString('o')}|ConvertTo-Json -Depth 4|Set-Content -LiteralPath (Join-Path $evidenceRoot 'failure.json') -Encoding UTF8 } catch {}
    }
    try { Stop-Transcript|Out-Null } catch {}
    exit 20
}
