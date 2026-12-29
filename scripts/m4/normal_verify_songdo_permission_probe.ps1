# Normal-user stage: test only the unique disposable probe; never touches Songdo.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateNotNullOrEmpty()]
    [string]$StateFile
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$secureRoot = 'C:\ProgramData\PS09'
$adminSid = [System.Security.Principal.SecurityIdentifier]::new('S-1-5-32-544')
$systemSid = [System.Security.Principal.SecurityIdentifier]::new('S-1-5-18')
$devSid = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$devReadExecuteRights = [int]([System.Security.AccessControl.FileSystemRights]::ReadAndExecute -bor
    [System.Security.AccessControl.FileSystemRights]::Synchronize)
$sddlSections = [System.Security.AccessControl.AccessControlSections]::Owner -bor
    [System.Security.AccessControl.AccessControlSections]::Group -bor
    [System.Security.AccessControl.AccessControlSections]::Access

function Assert-ApprovedRootAcl {
    $rootAcl = Get-Acl -LiteralPath $secureRoot
    if ($rootAcl.GetOwner([System.Security.Principal.SecurityIdentifier]).Value -ne $adminSid.Value -or
        -not $rootAcl.AreAccessRulesProtected) { throw 'STOP: protected root owner/DACL protection mismatch.' }
    $expected = @{}
    $expected[$adminSid.Value] = [int][System.Security.AccessControl.FileSystemRights]::FullControl
    $expected[$systemSid.Value] = [int][System.Security.AccessControl.FileSystemRights]::FullControl
    $expected[$devSid] = $devReadExecuteRights
    $rules = @($rootAcl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]))
    if ($rules.Count -ne 3) { throw 'STOP: protected root must have exactly three ACEs.' }
    foreach ($rule in $rules) {
        $sid = $rule.IdentityReference.Value
        if (-not $expected.ContainsKey($sid) -or $rule.AccessControlType -ne 'Allow' -or
            $rule.IsInherited -or [int]$rule.FileSystemRights -ne $expected[$sid]) {
            throw "STOP: protected root ACE is unexpected for $sid."
        }
        [void]$expected.Remove($sid)
    }
    if ($expected.Count) { throw 'STOP: approved protected-root ACE missing.' }
}

function Get-AclRuleSignature([System.Security.AccessControl.ObjectSecurity]$Acl) {
    $signatures = @($Acl.GetAccessRules($true, $true,
        [System.Security.Principal.SecurityIdentifier]) | ForEach-Object {
        '{0}|{1}|{2}|{3}|{4}|{5}' -f $_.IdentityReference.Value,
            [int]$_.FileSystemRights, $_.AccessControlType, $_.IsInherited,
            [int]$_.InheritanceFlags, [int]$_.PropagationFlags
    } | Sort-Object -CaseSensitive)
    return ($signatures -join "`n")
}

function Get-SddlWithoutDaclAutoInherited([string]$Sddl) {
    $daclStart = $Sddl.IndexOf('D:', [System.StringComparison]::Ordinal)
    if ($daclStart -lt 0) { throw 'STOP: security descriptor SDDL has no DACL section.' }
    $aceStart = $Sddl.IndexOf('(', $daclStart + 2)
    if ($aceStart -lt 0) { throw 'STOP: security descriptor SDDL has no DACL ACE list.' }
    $flags = $Sddl.Substring($daclStart + 2, $aceStart - ($daclStart + 2))
    return $Sddl.Substring(0, $daclStart + 2) + $flags.Replace('AI', '') + $Sddl.Substring($aceStart)
}

function Assert-SecurityDescriptorEquivalent(
    [System.Security.AccessControl.ObjectSecurity]$ExpectedAcl,
    [System.Security.AccessControl.ObjectSecurity]$ActualAcl,
    [string]$ExpectedSddl,
    [string]$ActualSddl,
    [string]$Context
) {
    $expectedRaw = [System.Security.AccessControl.RawSecurityDescriptor]::new(
        $ExpectedAcl.GetSecurityDescriptorBinaryForm(), 0)
    $actualRaw = [System.Security.AccessControl.RawSecurityDescriptor]::new(
        $ActualAcl.GetSecurityDescriptorBinaryForm(), 0)
    $controlDifference = [int]$expectedRaw.ControlFlags -bxor [int]$actualRaw.ControlFlags
    $autoInheritedFlag = [int][System.Security.AccessControl.ControlFlags]::DiscretionaryAclAutoInherited
    $hasAutoInheritedDifference = (($controlDifference -band $autoInheritedFlag) -ne 0)
    $hasOtherControlDifference = (($controlDifference -band (-bnot $autoInheritedFlag)) -ne 0)
    $onlyAutoInheritedDifference = $hasAutoInheritedDifference -and -not $hasOtherControlDifference
    $sddlDiffers = $ExpectedSddl -cne $ActualSddl
    if ($sddlDiffers) {
        $normalizedSddlMatches = (Get-SddlWithoutDaclAutoInherited $ExpectedSddl) -ceq
            (Get-SddlWithoutDaclAutoInherited $ActualSddl)
        Write-Host ("SDDL_METADATA_DIFFERENCE; CONTEXT={0}; AI_ONLY_TEXT_DIFFERENCE={1}; ONLY_AI_CONTROL_DIFFERENCE={2}" -f
            $Context, $normalizedSddlMatches, $onlyAutoInheritedDifference)
        if (-not $normalizedSddlMatches -or -not $onlyAutoInheritedDifference) {
            throw "STOP: SDDL differs beyond an isolated DACL auto-inherited flag: $Context"
        }
    } elseif ($hasOtherControlDifference) {
        throw "STOP: non-AI security descriptor control flags differ: $Context"
    }

    if ($ExpectedAcl.GetOwner([System.Security.Principal.SecurityIdentifier]).Value -ne
        $ActualAcl.GetOwner([System.Security.Principal.SecurityIdentifier]).Value) {
        throw "STOP: owner SID differs from saved baseline: $Context"
    }
    if ($ExpectedAcl.GetGroup([System.Security.Principal.SecurityIdentifier]).Value -ne
        $ActualAcl.GetGroup([System.Security.Principal.SecurityIdentifier]).Value) {
        throw "STOP: group SID differs from saved baseline: $Context"
    }
    if ($ExpectedAcl.AreAccessRulesProtected -ne $ActualAcl.AreAccessRulesProtected) {
        throw "STOP: DACL protection state differs from saved baseline: $Context"
    }
    if ($ExpectedAcl.AreAccessRulesCanonical -ne $ActualAcl.AreAccessRulesCanonical) {
        throw "STOP: canonical ACL ordering state differs from saved baseline: $Context"
    }
    if ((Get-AclRuleSignature $ExpectedAcl) -cne (Get-AclRuleSignature $ActualAcl)) {
        throw "STOP: ACE set differs from saved baseline: $Context"
    }
    if ($sddlDiffers) {
        Write-Host ("SDDL_METADATA_DIFFERENCE=AI_ONLY_ACCEPTED; CONTEXT={0}; OWNER_GROUP_DACL_AND_ACE_CHECKS=PASS" -f $Context)
    }
}

function Test-AccessDenied([System.Exception]$Exception) {
    $current = $Exception
    while ($null -ne $current) {
        if ($current -is [System.UnauthorizedAccessException] -or
            (($current.HResult -band 0xFFFF) -eq 5)) { return $true }
        $current = $current.InnerException
    }
    return $false
}

$identity = [System.Security.Principal.WindowsIdentity]::GetCurrent()
$principal = [System.Security.Principal.WindowsPrincipal]::new($identity)
if ($principal.IsInRole([System.Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'STOP: this verifier must run in a genuinely non-elevated Normal PowerShell session.'
}
if ($identity.Name -ine 'BR14\BDethan') { throw "STOP: verifier identity is $($identity.Name), expected BR14\BDethan." }
Assert-ApprovedRootAcl

$stateFullPath = [System.IO.Path]::GetFullPath($StateFile)
$requiredPrefix = $secureRoot.TrimEnd('\') + '\'
if (-not $stateFullPath.StartsWith($requiredPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'STOP: state file is outside the protected PS09 root.'
}
if (-not (Test-Path -LiteralPath $stateFullPath -PathType Leaf)) { throw 'STOP: probe state file is missing.' }
if ((Get-Item -LiteralPath $stateFullPath -Force).Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
    throw 'STOP: probe state file is a reparse point.'
}
$stateFileAcl = Get-Acl -LiteralPath $stateFullPath
if ($stateFileAcl.GetOwner([System.Security.Principal.SecurityIdentifier]).Value -ne $adminSid.Value) {
    throw 'STOP: state file is not owned by Administrators.'
}
$stateRules = @($stateFileAcl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]))
if ($stateRules.Count -ne 3 -or $stateFileAcl.AreAccessRulesProtected -or
    ($stateRules | Where-Object { $_.AccessControlType -ne 'Allow' -or -not $_.IsInherited })) {
    throw 'STOP: state file ACL does not safely inherit the protected root.'
}
$expectedStateRules = @{}
$expectedStateRules[$adminSid.Value] = [int][System.Security.AccessControl.FileSystemRights]::FullControl
$expectedStateRules[$systemSid.Value] = [int][System.Security.AccessControl.FileSystemRights]::FullControl
$expectedStateRules[$devSid] = $devReadExecuteRights
foreach ($rule in $stateRules) {
    $sid = $rule.IdentityReference.Value
    if (-not $expectedStateRules.ContainsKey($sid) -or [int]$rule.FileSystemRights -ne $expectedStateRules[$sid]) {
        throw "STOP: unexpected state-file ACE for $sid."
    }
    [void]$expectedStateRules.Remove($sid)
}
if ($expectedStateRules.Count) { throw 'STOP: required state-file ACE missing.' }
$state = Get-Content -LiteralPath $stateFullPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($state.schema_version -ne 1 -or $state.protected_root -ne $secureRoot) { throw 'STOP: unsupported probe state.' }
$expectedPaths = @('', 'read_probe.txt', 'write_probe.txt', 'rename_probe.txt', 'delete_probe.txt', 'rename_dir_probe', 'delete_dir_probe')
$actualPaths = @($state.entries | ForEach-Object { [string]$_.relative_path })
if ($actualPaths.Count -ne 7 -or (@(Compare-Object ($expectedPaths | Sort-Object) ($actualPaths | Sort-Object))).Count -ne 0) {
    throw 'STOP: probe state does not contain the exact expected disposable layout.'
}
$probeDir = [System.IO.Path]::GetFullPath([string]$state.probe_directory)
if (-not $probeDir.StartsWith($requiredPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'STOP: probe directory escapes the protected root.'
}
if (-not (Test-Path -LiteralPath $probeDir -PathType Container)) { throw 'STOP: probe directory is missing.' }
if ((Get-Item -LiteralPath $probeDir -Force).Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
    throw 'STOP: probe directory is a reparse point.'
}

# Validate recorded owner/DACL and all initial content before testing permissions.
foreach ($entry in $state.entries) {
    $path = if ([string]::IsNullOrEmpty([string]$entry.relative_path)) {
        $probeDir
    } else {
        [System.IO.Path]::GetFullPath((Join-Path $probeDir ([string]$entry.relative_path)))
    }
    if (-not $path.Equals($probeDir, [System.StringComparison]::OrdinalIgnoreCase) -and
        -not $path.StartsWith($probeDir.TrimEnd('\') + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
        throw 'STOP: probe state entry escapes the disposable directory.'
    }
    if (-not (Test-Path -LiteralPath $path)) { throw "STOP: recorded probe object is missing: $path" }
    if ((Get-Item -LiteralPath $path -Force).Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
        throw "STOP: reparse point in probe: $path"
    }
    $acl = Get-Acl -LiteralPath $path
    $owner = $acl.GetOwner([System.Security.Principal.SecurityIdentifier]).Value
    if ($owner -ne $entry.owner_sid -or $owner -ne $adminSid.Value) {
        throw "STOP: probe owner differs from saved baseline: $path"
    }
    if ($entry.kind -eq 'file') {
        $expectedAcl = [System.Security.AccessControl.FileSecurity]::new()
    } else {
        $expectedAcl = [System.Security.AccessControl.DirectorySecurity]::new()
    }
    $expectedAcl.SetSecurityDescriptorSddlForm([string]$entry.sddl, $sddlSections)
    Assert-SecurityDescriptorEquivalent $expectedAcl $acl ([string]$entry.sddl) `
        $acl.GetSecurityDescriptorSddlForm($sddlSections) $path
    if ($entry.kind -eq 'file') {
        if ((Get-Item -LiteralPath $path -Force).Attributes -band [System.IO.FileAttributes]::ReadOnly) {
            throw "STOP: probe file has a read-only attribute; write permission result would be ambiguous: $path"
        }
        $digest = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($digest -ne $entry.sha256) { throw "STOP: probe file differs from saved baseline: $path" }
    }
}

$readPath = Join-Path $probeDir 'read_probe.txt'
$readContent = [System.IO.File]::ReadAllText($readPath, [System.Text.Encoding]::UTF8)
$readEntry = $state.entries | Where-Object relative_path -eq 'read_probe.txt'
if ($readContent -cne [string]$readEntry.content) { throw 'FAIL: readable probe content does not match.' }
Write-Host 'READ=PASS'

$writePath = Join-Path $probeDir 'write_probe.txt'
$writeStream = $null
$writeDenied = $false
try {
    $writeStream = [System.IO.File]::Open($writePath, [System.IO.FileMode]::Open,
        [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
}
catch {
    if (Test-AccessDenied $_.Exception) { $writeDenied = $true }
    else { throw "BLOCKED: write-open failed for a reason other than access denial: $($_.Exception.Message)" }
}
if ($null -ne $writeStream) { $writeStream.Dispose(); throw 'FAIL: write access unexpectedly opened. No bytes were written; stop and run Admin rollback.' }
if (-not $writeDenied) { throw 'BLOCKED: write denial was not established.' }
Write-Host 'WRITE=PASS (access denied; no bytes written)'

$renamePath = Join-Path $probeDir 'rename_probe.txt'
$renamedPath = Join-Path $probeDir 'rename_probe.txt.renamed'
$renameDenied = $false
try { [System.IO.File]::Move($renamePath, $renamedPath) }
catch {
    if (Test-AccessDenied $_.Exception) { $renameDenied = $true }
    else { throw "BLOCKED: rename failed for a reason other than access denial: $($_.Exception.Message)" }
}
if (-not $renameDenied) { throw 'FAIL: rename unexpectedly succeeded; stop and run Admin RestoreOnly rollback.' }
Write-Host 'RENAME=PASS (access denied)'

$deletePath = Join-Path $probeDir 'delete_probe.txt'
$deleteDenied = $false
try { [System.IO.File]::Delete($deletePath) }
catch {
    if (Test-AccessDenied $_.Exception) { $deleteDenied = $true }
    else { throw "BLOCKED: delete failed for a reason other than access denial: $($_.Exception.Message)" }
}
if (-not $deleteDenied) { throw 'FAIL: disposable delete unexpectedly succeeded; stop and run Admin RestoreOnly rollback.' }
Write-Host 'DELETE=PASS (access denied)'

foreach ($entry in $state.entries | Where-Object kind -eq 'file') {
    $path = Join-Path $probeDir ([string]$entry.relative_path)
    if (-not (Test-Path -LiteralPath $path -PathType Leaf) -or
        (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.sha256) {
        throw "FAIL: probe changed during permission checks: $path"
    }
}
Write-Host 'PROBE_RESULT=PASS; all requested file read/write/rename/delete checks completed; content hashes unchanged.'
Write-Host 'STOP_HERE: run the Administrator rollback rehearsal before any dataset copy.'
