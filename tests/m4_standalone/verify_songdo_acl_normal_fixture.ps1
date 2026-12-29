# Normal-user half of the disposable ACL persistence test. Read-only checks;
# attempted writes/rename/delete target only the synthetic fixture under TEMP.
[CmdletBinding()]
param([string]$FixtureRoot,[switch]$PathValidationSelfTest)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$adminSid=[Security.Principal.SecurityIdentifier]::new('S-1-5-32-544')
$systemSid=[Security.Principal.SecurityIdentifier]::new('S-1-5-18')
$devSid=([Security.Principal.NTAccount]::new('BR14\BDethan')).Translate([Security.Principal.SecurityIdentifier]).Value
$devRights=[int]([Security.AccessControl.FileSystemRights]::ReadAndExecute -bor [Security.AccessControl.FileSystemRights]::Synchronize)
$dirFlags=[Security.AccessControl.InheritanceFlags]::ContainerInherit -bor [Security.AccessControl.InheritanceFlags]::ObjectInherit
function Assert-ReadOnlyAcl([string]$Path,[bool]$Directory){
    $a=Get-Acl -LiteralPath $Path
    if($a.GetOwner([Security.Principal.SecurityIdentifier]).Value -ne $adminSid.Value -or -not $a.AreAccessRulesProtected -or -not $a.AreAccessRulesCanonical){throw "ACL header mismatch: $Path"}
    $rules=@($a.GetAccessRules($true,$true,[Security.Principal.SecurityIdentifier]));if($rules.Count -ne 3){throw "ACE count mismatch: $Path"}
    $expected=@{};$expected[$adminSid.Value]=[int][Security.AccessControl.FileSystemRights]::FullControl;$expected[$systemSid.Value]=[int][Security.AccessControl.FileSystemRights]::FullControl;$expected[$devSid]=$devRights
    foreach($r in $rules){$sid=$r.IdentityReference.Value;if(-not $expected.ContainsKey($sid) -or $r.AccessControlType -ne [Security.AccessControl.AccessControlType]::Allow -or $r.IsInherited -or [int]$r.FileSystemRights -ne $expected[$sid] -or $r.PropagationFlags -ne [Security.AccessControl.PropagationFlags]::None){throw "Unexpected ACE: $Path ($sid)"};if($Directory -and $r.InheritanceFlags -ne $dirFlags){throw "Directory ACE flags mismatch: $Path"};if(-not $Directory -and $r.InheritanceFlags -ne [Security.AccessControl.InheritanceFlags]::None){throw "File ACE flags mismatch: $Path"};[void]$expected.Remove($sid)}
    if($expected.Count){throw "Required ACE missing: $Path"}
}
function Get-ValidatedAclFixturePath([string]$Candidate,[string]$TempRoot){
    if([string]::IsNullOrWhiteSpace($Candidate)){throw 'FIXTURE_PATH_EMPTY'}
    $temp=[IO.Path]::GetFullPath($TempRoot).TrimEnd('\')
    $root=[IO.Path]::GetFullPath($Candidate).TrimEnd('\')
    $prefix=$temp+'\'
    if(-not $root.StartsWith($prefix,[StringComparison]::OrdinalIgnoreCase)){throw 'FIXTURE_OUTSIDE_TEMP'}
    $leaf=Split-Path -Leaf $root
    if($leaf -cne 'acl fixture'){throw 'FIXTURE_LEAF_INVALID'}
    $parent=Split-Path -Parent $root
    $parentLeaf=Split-Path -Leaf $parent
    if($parentLeaf -notmatch '^PS09-M4-ACL-FIXTURE-[0-9a-f]{32}$'){throw 'FIXTURE_PARENT_NAME_INVALID'}
    $expectedParent=[IO.Path]::GetFullPath((Join-Path $temp $parentLeaf)).TrimEnd('\')
    if(-not [string]::Equals($parent,$expectedParent,[StringComparison]::OrdinalIgnoreCase)){throw 'FIXTURE_NOT_DIRECT_TEMP_CHILD'}
    return $root
}
try{
    if($PSVersionTable.PSVersion.Major -ne 5 -or $PSVersionTable.PSVersion.Minor -ne 1){throw 'Use Windows PowerShell 5.1.'}
    if($PathValidationSelfTest){
        $temp=Join-Path ([IO.Path]::GetTempPath()) 'PS09 path self test temp'
        $parent='PS09-M4-ACL-FIXTURE-29314230aeaf43129cdcfdd5ed7a5d2e'
        $valid=Join-Path (Join-Path $temp $parent) 'acl fixture'
        $validated=Get-ValidatedAclFixturePath $valid $temp
        if(-not [string]::Equals($validated,[IO.Path]::GetFullPath($valid),[StringComparison]::OrdinalIgnoreCase)){throw 'Positive fixture path was not normalized as expected.'}
        $bad=@(
            [pscustomobject]@{name='wrong-leaf';path=(Join-Path (Join-Path $temp $parent) 'acl-fixture')},
            [pscustomobject]@{name='wrong-parent-name';path=(Join-Path (Join-Path $temp 'unrelated-parent') 'acl fixture')},
            [pscustomobject]@{name='outside-temp';path=(Join-Path (Join-Path ([IO.Path]::GetPathRoot($temp)) 'outside-PS09-fixture') 'acl fixture')},
            [pscustomobject]@{name='nested-parent';path=(Join-Path (Join-Path (Join-Path $temp 'nested') $parent) 'acl fixture')}
        )
        foreach($case in $bad){$rejected=$false;try{$null=Get-ValidatedAclFixturePath $case.path $temp}catch{$rejected=$true};if(-not $rejected){throw "Negative path case accepted: $($case.name)"}}
        Write-Output 'ACL_FIXTURE_PATH_TESTS=PASS; POSITIVE=1; NEGATIVE=4; SPACE_PATH=PASS'
        exit 0
    }
    if(-not $FixtureRoot){throw 'FixtureRoot is required.'}
    $identity=[Security.Principal.WindowsIdentity]::GetCurrent();if($identity.User.Value -ne $devSid){throw 'Run as BR14\BDethan.'}
    $principal=[Security.Principal.WindowsPrincipal]::new($identity);if($principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)){throw 'Run in Normal, non-elevated PowerShell.'}
    $root=Get-ValidatedAclFixturePath $FixtureRoot $env:TEMP
    foreach($p in @($root)){if((Get-Item -LiteralPath $p -Force).Attributes -band [IO.FileAttributes]::ReparsePoint){throw 'Fixture root is a reparse point.'}}
    Assert-ReadOnlyAcl $root $true
    $files=@('read-probe.txt','write-probe.txt','rename-probe.txt','delete-probe.txt')
    $hashes=@{}
    foreach($name in $files){$p=Join-Path $root $name;if(-not (Test-Path -LiteralPath $p -PathType Leaf)){throw "Fixture file missing: $name"};if((Get-Item -LiteralPath $p -Force).Attributes -band [IO.FileAttributes]::ReparsePoint){throw "Fixture file is a reparse point: $name"};Assert-ReadOnlyAcl $p $false;$hashes[$name]=(Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash}
    $readText=Get-Content -LiteralPath (Join-Path $root 'read-probe.txt') -Raw
    if($readText -ne 'PS-09 disposable read ACL probe'){throw 'Read probe content mismatch.'}
    $writeDenied=$false;try{[IO.File]::AppendAllText((Join-Path $root 'write-probe.txt'),'unexpected')}catch [UnauthorizedAccessException]{$writeDenied=$true}catch [IO.IOException]{$writeDenied=$true}
    $renameDenied=$false;try{Move-Item -LiteralPath (Join-Path $root 'rename-probe.txt') -Destination (Join-Path $root 'renamed-probe.txt') -ErrorAction Stop}catch{$renameDenied=$true}
    $deleteDenied=$false;try{Remove-Item -LiteralPath (Join-Path $root 'delete-probe.txt') -Force -ErrorAction Stop}catch{$deleteDenied=$true}
    if(-not $writeDenied -or -not $renameDenied -or -not $deleteDenied){throw "Expected denial missing: write=$writeDenied rename=$renameDenied delete=$deleteDenied"}
    foreach($name in $files){$p=Join-Path $root $name;if(-not (Test-Path -LiteralPath $p -PathType Leaf)){throw "Fixture file unexpectedly missing after access tests: $name"};if((Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash -ne $hashes[$name]){throw "Fixture content changed: $name"}}
    if(Test-Path -LiteralPath (Join-Path $root 'renamed-probe.txt')){throw 'Rename unexpectedly created target.'}
    Write-Output 'NORMAL_ACL_FIXTURE=PASS; READ=ALLOWED; WRITE=DENIED; RENAME=DENIED; DELETE=DENIED; HASHES=UNCHANGED'
    exit 0
}catch{Write-Output ('NORMAL_ACL_FIXTURE=FAIL; REASON='+$_.Exception.Message);exit 20}
