# Administrator stage 3: restore/rehearse recovery for the disposable probe only.
# This never changes or deletes the PS09 root, source Songdo, or copied datasets.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateNotNullOrEmpty()]
    [string]$StateFile,
    [Parameter(Mandatory = $true)]
    [ValidateSet('RestoreOnly', 'RollbackRehearsal')]
    [string]$Mode
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$secureRoot = 'C:\ProgramData\PS09'
$adminSid = [System.Security.Principal.SecurityIdentifier]::new('S-1-5-32-544')
$systemSid = [System.Security.Principal.SecurityIdentifier]::new('S-1-5-18')
$devSid = ([System.Security.Principal.NTAccount]::new('BR14\BDethan')).Translate([System.Security.Principal.SecurityIdentifier])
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
    $expected[$devSid.Value] = $devReadExecuteRights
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
    $normalizedFlags = $flags.Replace('AI', '')
    return $Sddl.Substring(0, $daclStart + 2) + $normalizedFlags + $Sddl.Substring($aceStart)
}

function Get-SddlDaclFlags([string]$Sddl) {
    $daclStart = $Sddl.IndexOf('D:', [System.StringComparison]::Ordinal)
    if ($daclStart -lt 0) { throw 'STOP: security descriptor SDDL has no DACL section.' }
    $aceStart = $Sddl.IndexOf('(', $daclStart + 2)
    if ($aceStart -lt 0) { throw 'STOP: security descriptor SDDL has no DACL ACE list.' }
    return $Sddl.Substring($daclStart + 2, $aceStart - ($daclStart + 2))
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
    $hasAutoInheritedControlDifference = (($controlDifference -band $autoInheritedFlag) -ne 0)
    $hasOtherControlDifference = (($controlDifference -band (-bnot $autoInheritedFlag)) -ne 0)
    $onlyAutoInheritedControlDifference = $hasAutoInheritedControlDifference -and
        -not $hasOtherControlDifference
    $expectedAutoInherited = (($expectedRaw.ControlFlags -band
        [System.Security.AccessControl.ControlFlags]::DiscretionaryAclAutoInherited) -ne 0)
    $actualAutoInherited = (($actualRaw.ControlFlags -band
        [System.Security.AccessControl.ControlFlags]::DiscretionaryAclAutoInherited) -ne 0)
    $sddlDiffers = $ExpectedSddl -cne $ActualSddl
    $normalizedSddlMatches = $false
    if ($sddlDiffers) {
        $normalizedSddlMatches = (Get-SddlWithoutDaclAutoInherited $ExpectedSddl) -ceq
            (Get-SddlWithoutDaclAutoInherited $ActualSddl)
        Write-Host ("SDDL_METADATA_DIFFERENCE; CONTEXT={0}; EXPECTED_DACL_FLAGS={1}; ACTUAL_DACL_FLAGS={2}; EXPECTED_AUTO_INHERITED={3}; ACTUAL_AUTO_INHERITED={4}; ONLY_AI_TEXT_DIFFERENCE={5}; ONLY_AI_CONTROL_DIFFERENCE={6}" -f
            $Context, (Get-SddlDaclFlags $ExpectedSddl), (Get-SddlDaclFlags $ActualSddl),
            $expectedAutoInherited, $actualAutoInherited, $normalizedSddlMatches,
            $onlyAutoInheritedControlDifference)
        if (-not $normalizedSddlMatches) {
            throw "STOP: SDDL differs beyond the DACL auto-inherited flag: $Context"
        }
        if (-not $onlyAutoInheritedControlDifference) {
            throw "STOP: SDDL differs without an isolated DACL auto-inherited flag change: $Context"
        }
    }
    elseif ($hasOtherControlDifference) {
        Write-Host ("SECURITY_CONTROL_DIFFERENCE; CONTEXT={0}; EXPECTED={1}; ACTUAL={2}; DIFFERENCE_MASK=0x{3:X}" -f
            $Context, $expectedRaw.ControlFlags, $actualRaw.ControlFlags, $controlDifference)
        throw "STOP: non-AI security descriptor control flags differ after ACL restoration: $Context"
    }
    elseif ($hasAutoInheritedControlDifference) {
        Write-Host ("SECURITY_CONTROL_DIFFERENCE; CONTEXT={0}; EXPECTED_AUTO_INHERITED={1}; ACTUAL_AUTO_INHERITED={2}" -f
            $Context, $expectedAutoInherited, $actualAutoInherited)
    }

    $expectedOwner = $ExpectedAcl.GetOwner([System.Security.Principal.SecurityIdentifier]).Value
    $actualOwner = $ActualAcl.GetOwner([System.Security.Principal.SecurityIdentifier]).Value
    if ($actualOwner -ne $expectedOwner) {
        throw "STOP: owner SID differs after ACL restoration: $Context"
    }

    $expectedGroup = $ExpectedAcl.GetGroup([System.Security.Principal.SecurityIdentifier]).Value
    $actualGroup = $ActualAcl.GetGroup([System.Security.Principal.SecurityIdentifier]).Value
    if ($actualGroup -ne $expectedGroup) {
        throw "STOP: group SID differs after ACL restoration: $Context"
    }

    if ($ActualAcl.AreAccessRulesProtected -ne $ExpectedAcl.AreAccessRulesProtected) {
        throw "STOP: DACL protection state differs after ACL restoration: $Context"
    }
    if ($ActualAcl.AreAccessRulesCanonical -ne $ExpectedAcl.AreAccessRulesCanonical) {
        throw "STOP: canonical ACL ordering state differs after ACL restoration: $Context"
    }
    if ($ExpectedAcl.AreAccessRulesCanonical -and -not $ActualAcl.AreAccessRulesCanonical) {
        throw "STOP: restored ACL is not canonical: $Context"
    }

    if ((Get-AclRuleSignature $ActualAcl) -cne (Get-AclRuleSignature $ExpectedAcl)) {
        throw "STOP: ACE set differs after ACL restoration: $Context"
    }

    if ($sddlDiffers) {
        Write-Host ("SDDL_METADATA_DIFFERENCE=AI_ONLY_ACCEPTED; CONTEXT={0}; EXPECTED_AUTO_INHERITED={1}; ACTUAL_AUTO_INHERITED={2}; OWNER_GROUP_DACL_AND_ACE_CHECKS=PASS" -f
            $Context, $expectedAutoInherited, $actualAutoInherited)
    }
}

if (-not ([System.Security.Principal.WindowsPrincipal]::new(
    [System.Security.Principal.WindowsIdentity]::GetCurrent()
)).IsInRole([System.Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'STOP: rollback script requires elevated Administrator PowerShell.'
}
Assert-ApprovedRootAcl

$stateFullPath = [System.IO.Path]::GetFullPath($StateFile)
$requiredPrefix = $secureRoot.TrimEnd('\') + '\'
if (-not $stateFullPath.StartsWith($requiredPrefix, [System.StringComparison]::OrdinalIgnoreCase) -or
    -not (Test-Path -LiteralPath $stateFullPath -PathType Leaf)) {
    throw 'STOP: rollback state must be an existing file beneath the protected root.'
}
if ((Get-Item -LiteralPath $stateFullPath -Force).Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
    throw 'STOP: rollback state is a reparse point.'
}
$stateAcl = Get-Acl -LiteralPath $stateFullPath
if ($stateAcl.GetOwner([System.Security.Principal.SecurityIdentifier]).Value -ne $adminSid.Value) {
    throw 'STOP: rollback state is not owned by Administrators.'
}
$state = Get-Content -LiteralPath $stateFullPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($state.schema_version -ne 1 -or $state.protected_root -ne $secureRoot) { throw 'STOP: unsupported rollback state.' }
$expectedPaths = @('', 'read_probe.txt', 'write_probe.txt', 'rename_probe.txt', 'delete_probe.txt', 'rename_dir_probe', 'delete_dir_probe')
$actualPaths = @($state.entries | ForEach-Object { [string]$_.relative_path })
if ($actualPaths.Count -ne 7 -or (@(Compare-Object ($expectedPaths | Sort-Object) ($actualPaths | Sort-Object))).Count -ne 0) {
    throw 'STOP: rollback state does not contain the exact expected disposable layout.'
}
$probeDir = [System.IO.Path]::GetFullPath([string]$state.probe_directory)
if (-not $probeDir.StartsWith($requiredPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'STOP: rollback probe escapes the protected root.'
}
if (-not (Test-Path -LiteralPath $probeDir -PathType Container)) { throw 'STOP: probe directory is missing; no repair attempted.' }
if ((Get-Item -LiteralPath $probeDir -Force).Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
    throw 'STOP: probe path is a reparse point.'
}

function Restore-Entry([object]$Entry) {
    $path = if ([string]::IsNullOrEmpty([string]$Entry.relative_path)) {
        $probeDir
    } else {
        [System.IO.Path]::GetFullPath((Join-Path $probeDir ([string]$Entry.relative_path)))
    }
    if (-not $path.Equals($probeDir, [System.StringComparison]::OrdinalIgnoreCase) -and
        -not $path.StartsWith($probeDir.TrimEnd('\') + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
        throw 'STOP: rollback entry escapes the disposable directory.'
    }
    if (-not (Test-Path -LiteralPath $path)) {
        if ($Entry.kind -eq 'directory') {
            New-Item -ItemType Directory -Path $path -ErrorAction Stop | Out-Null
        } else {
            $parent = Split-Path -Parent $path
            if (-not (Test-Path -LiteralPath $parent -PathType Container)) { throw "STOP: missing parent for disposable object $path" }
            $bytes = [System.Text.UTF8Encoding]::new($false).GetBytes([string]$Entry.content)
            $stream = [System.IO.File]::Open($path, [System.IO.FileMode]::CreateNew,
                [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
            try { $stream.Write($bytes, 0, $bytes.Length); $stream.Flush($true) }
            finally { $stream.Dispose() }
        }
    }
    if ((Get-Item -LiteralPath $path -Force).Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
        throw "STOP: reparse point at rollback target: $path"
    }
    if ($Entry.kind -eq 'file') {
        $expectedAcl = [System.Security.AccessControl.FileSecurity]::new()
    } else {
        $expectedAcl = [System.Security.AccessControl.DirectorySecurity]::new()
    }
    $expectedAcl.SetSecurityDescriptorSddlForm([string]$Entry.sddl, $sddlSections)
    $expectedAcl.SetOwner([System.Security.Principal.SecurityIdentifier]::new([string]$Entry.owner_sid))

    $acl = Get-Acl -LiteralPath $path
    $acl.SetSecurityDescriptorSddlForm([string]$Entry.sddl, $sddlSections)
    $acl.SetOwner([System.Security.Principal.SecurityIdentifier]::new([string]$Entry.owner_sid))
    Set-Acl -LiteralPath $path -AclObject $acl

    $restored = Get-Acl -LiteralPath $path
    $restoredSddl = $restored.GetSecurityDescriptorSddlForm($sddlSections)
    Assert-SecurityDescriptorEquivalent $expectedAcl $restored ([string]$Entry.sddl) $restoredSddl $path
    if ($Entry.kind -eq 'file') {
        $digest = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($digest -ne [string]$Entry.sha256) { throw "STOP: probe content rollback failed: $path" }
    }
}

# Reconcile only the known rename/delete test artifacts. Never remove an object.
$renameEntry = $state.entries | Where-Object relative_path -eq 'rename_probe.txt'
$renamePath = Join-Path $probeDir 'rename_probe.txt'
$renamedPath = Join-Path $probeDir 'rename_probe.txt.renamed'
if ((Test-Path -LiteralPath $renamePath) -and (Test-Path -LiteralPath $renamedPath)) {
    throw 'STOP: both original and renamed probe files exist; preserve both and inspect manually.'
}
if (-not (Test-Path -LiteralPath $renamePath) -and (Test-Path -LiteralPath $renamedPath)) {
    [System.IO.File]::Move($renamedPath, $renamePath)
}

$renameDir = Join-Path $probeDir 'rename_dir_probe'
$renamedDir = Join-Path $probeDir 'rename_dir_probe.renamed'
if ((Test-Path -LiteralPath $renameDir) -and (Test-Path -LiteralPath $renamedDir)) {
    throw 'STOP: both original and renamed probe directories exist; preserve both and inspect manually.'
}
if (-not (Test-Path -LiteralPath $renameDir) -and (Test-Path -LiteralPath $renamedDir)) {
    [System.IO.Directory]::Move($renamedDir, $renameDir)
}

$rootAclBefore = Get-Acl -LiteralPath $secureRoot
$rootSddlBefore = $rootAclBefore.GetSecurityDescriptorSddlForm($sddlSections)
$rootOwnerBefore = $rootAclBefore.GetOwner([System.Security.Principal.SecurityIdentifier]).Value
foreach ($entry in $state.entries) { Restore-Entry $entry }

if ($Mode -eq 'RollbackRehearsal') {
    # Deliberately alter only the disposable write_probe.txt; restore it in finally.
    $writeEntry = $state.entries | Where-Object relative_path -eq 'write_probe.txt'
    $writePath = Join-Path $probeDir 'write_probe.txt'
    $temporaryAcl = [System.Security.AccessControl.FileSecurity]::new()
    $temporaryAcl.SetAccessRuleProtection($true, $false)
    $temporaryAcl.SetOwner($devSid)
    $temporaryAcl.AddAccessRule([System.Security.AccessControl.FileSystemAccessRule]::new(
        $adminSid, [System.Security.AccessControl.FileSystemRights]::FullControl,
        [System.Security.AccessControl.AccessControlType]::Allow))
    $temporaryAcl.AddAccessRule([System.Security.AccessControl.FileSystemAccessRule]::new(
        $systemSid, [System.Security.AccessControl.FileSystemRights]::FullControl,
        [System.Security.AccessControl.AccessControlType]::Allow))
    $temporaryAcl.AddAccessRule([System.Security.AccessControl.FileSystemAccessRule]::new(
        $devSid, [System.Security.AccessControl.FileSystemRights]::Modify,
        [System.Security.AccessControl.AccessControlType]::Allow))
    try {
        Set-Acl -LiteralPath $writePath -AclObject $temporaryAcl
        $temporaryState = Get-Acl -LiteralPath $writePath
        if ($temporaryState.GetOwner([System.Security.Principal.SecurityIdentifier]).Value -ne $devSid.Value) {
            throw 'Rollback rehearsal setup failed: temporary owner change was not observed.'
        }
        $devModifyObserved = @($temporaryState.GetAccessRules($true, $true,
            [System.Security.Principal.SecurityIdentifier]) | Where-Object {
                $_.IdentityReference.Value -eq $devSid.Value -and
                $_.AccessControlType -eq 'Allow' -and
                ([int]$_.FileSystemRights -band [int][System.Security.AccessControl.FileSystemRights]::Modify) -eq
                    [int][System.Security.AccessControl.FileSystemRights]::Modify
            }).Count -gt 0
        if (-not $devModifyObserved) { throw 'Rollback rehearsal setup failed: temporary Modify ACE was not observed.' }
        Write-Host 'ROLLBACK_REHEARSAL_TEMPORARY_CHANGE=PASS (disposable write_probe.txt only)'
    }
    finally {
        Restore-Entry $writeEntry
    }
    Write-Host 'ROLLBACK_REHEARSAL_RESTORE=PASS (saved SDDL, owner SID and file hash match)'
}
else {
    Write-Host 'RESTORE_ONLY=PASS (restored saved probe objects; no deliberate ACL change made)'
}

$rootAclAfter = Get-Acl -LiteralPath $secureRoot
$rootSddlAfter = $rootAclAfter.GetSecurityDescriptorSddlForm($sddlSections)
Assert-SecurityDescriptorEquivalent $rootAclBefore $rootAclAfter $rootSddlBefore $rootSddlAfter $secureRoot
if ($rootAclAfter.GetOwner([System.Security.Principal.SecurityIdentifier]).Value -ne $rootOwnerBefore) {
    throw 'STOP: protected root owner changed unexpectedly; do not copy data.'
}
Write-Host 'PROTECTED_ROOT_UNCHANGED=PASS'
Write-Host "PROBE_STATE_FILE=$stateFullPath"
Write-Host 'STOP_HERE: run the Normal verifier again and review all results before any dataset copy.'
