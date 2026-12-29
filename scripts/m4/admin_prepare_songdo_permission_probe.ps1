# Administrator stage 1: create and record one uniquely named disposable probe.
# This script never reads or writes Songdo and never changes PS09 root permissions.
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$secureRoot = 'C:\ProgramData\PS09'
$adminSid = [System.Security.Principal.SecurityIdentifier]::new('S-1-5-32-544')
$systemSid = [System.Security.Principal.SecurityIdentifier]::new('S-1-5-18')
$devAccount = 'BR14\BDethan'
$devSid = ([System.Security.Principal.NTAccount]::new($devAccount)).Translate([System.Security.Principal.SecurityIdentifier])
$approvedDevSid = [System.Security.Principal.SecurityIdentifier]::new('S-1-5-21-2966727441-1787720516-3202596201-1001')
if ($devSid.Value -ne $approvedDevSid.Value) { throw 'STOP: approved development account resolved to an unexpected SID.' }
$devReadExecuteRights = [int]([System.Security.AccessControl.FileSystemRights]::ReadAndExecute -bor
    [System.Security.AccessControl.FileSystemRights]::Synchronize)
$sddlSections = [System.Security.AccessControl.AccessControlSections]::Owner -bor
    [System.Security.AccessControl.AccessControlSections]::Group -bor
    [System.Security.AccessControl.AccessControlSections]::Access

function Assert-ProtectedRoot {
    $acl = Get-Acl -LiteralPath $secureRoot
    if ($acl.GetOwner([System.Security.Principal.SecurityIdentifier]).Value -ne $adminSid.Value -or
        -not $acl.AreAccessRulesProtected) { throw 'STOP: PS09 root owner or DACL protection is incorrect.' }
    $rules = @($acl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]))
    if ($rules.Count -ne 3) { throw 'STOP: PS09 root must have exactly three ACEs.' }
    $expected = @{}
    $expected[$adminSid.Value] = [int][System.Security.AccessControl.FileSystemRights]::FullControl
    $expected[$systemSid.Value] = [int][System.Security.AccessControl.FileSystemRights]::FullControl
    $expected[$devSid.Value] = $devReadExecuteRights
    foreach ($rule in $rules) {
        $sid = $rule.IdentityReference.Value
        if (-not $expected.ContainsKey($sid) -or $rule.AccessControlType -ne 'Allow' -or
            $rule.IsInherited -or [int]$rule.FileSystemRights -ne $expected[$sid] -or
            $rule.InheritanceFlags -ne ([System.Security.AccessControl.InheritanceFlags]::ContainerInherit -bor [System.Security.AccessControl.InheritanceFlags]::ObjectInherit)) {
            throw "STOP: unexpected PS09 root ACE for $sid."
        }
        [void]$expected.Remove($sid)
    }
    if ($expected.Count) { throw 'STOP: required PS09 root ACE is missing.' }
}

function New-ProtectedDirectory([string]$Path) {
    if (Test-Path -LiteralPath $Path) { throw "STOP: probe path already exists: $Path" }
    $inherit = [System.Security.AccessControl.InheritanceFlags]::ContainerInherit -bor
        [System.Security.AccessControl.InheritanceFlags]::ObjectInherit
    $acl = [System.Security.AccessControl.DirectorySecurity]::new()
    $acl.SetAccessRuleProtection($true, $false)
    $acl.SetOwner($adminSid)
    $acl.AddAccessRule([System.Security.AccessControl.FileSystemAccessRule]::new($adminSid,
        [System.Security.AccessControl.FileSystemRights]::FullControl, $inherit,
        [System.Security.AccessControl.PropagationFlags]::None,
        [System.Security.AccessControl.AccessControlType]::Allow))
    $acl.AddAccessRule([System.Security.AccessControl.FileSystemAccessRule]::new($systemSid,
        [System.Security.AccessControl.FileSystemRights]::FullControl, $inherit,
        [System.Security.AccessControl.PropagationFlags]::None,
        [System.Security.AccessControl.AccessControlType]::Allow))
    $acl.AddAccessRule([System.Security.AccessControl.FileSystemAccessRule]::new($devSid,
        [System.Security.AccessControl.FileSystemRights]::ReadAndExecute, $inherit,
        [System.Security.AccessControl.PropagationFlags]::None,
        [System.Security.AccessControl.AccessControlType]::Allow))

    if (-not ('PS09SongdoProbeDirectoryNative' -as [type])) {
        Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class PS09SongdoProbeDirectoryNative {
    [StructLayout(LayoutKind.Sequential)]
    public struct SECURITY_ATTRIBUTES {
        public int nLength;
        public IntPtr lpSecurityDescriptor;
        [MarshalAs(UnmanagedType.Bool)] public bool bInheritHandle;
    }
    [DllImport("kernel32.dll", EntryPoint="CreateDirectoryW", CharSet=CharSet.Unicode, ExactSpelling=true, SetLastError=true)]
    public static extern bool CreateDirectoryW(string path, ref SECURITY_ATTRIBUTES securityAttributes);
}
'@
    }
    $binary = $acl.GetSecurityDescriptorBinaryForm()
    $pointer = [System.Runtime.InteropServices.Marshal]::AllocHGlobal($binary.Length)
    try {
        [System.Runtime.InteropServices.Marshal]::Copy($binary, 0, $pointer, $binary.Length)
        $attributes = [PS09SongdoProbeDirectoryNative+SECURITY_ATTRIBUTES]::new()
        $attributes.nLength = [System.Runtime.InteropServices.Marshal]::SizeOf($attributes)
        $attributes.lpSecurityDescriptor = $pointer
        $attributes.bInheritHandle = $false
        if (-not [PS09SongdoProbeDirectoryNative]::CreateDirectoryW($Path, [ref]$attributes)) {
            $code = [System.Runtime.InteropServices.Marshal]::GetLastWin32Error()
            throw "STOP: CreateDirectoryW failed for disposable probe (Win32=$code)."
        }
    }
    finally { [System.Runtime.InteropServices.Marshal]::FreeHGlobal($pointer) }
}

if (-not ([System.Security.Principal.WindowsPrincipal]::new(
    [System.Security.Principal.WindowsIdentity]::GetCurrent()
)).IsInRole([System.Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'STOP: run this stage from elevated Administrator PowerShell.'
}
Assert-ProtectedRoot
if ((Get-Item -LiteralPath $secureRoot -Force).Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
    throw 'STOP: PS09 root is a reparse point.'
}

$id = [guid]::NewGuid().ToString('N')
$probeDir = Join-Path $secureRoot "ACL_PROBE_$id"
$statePath = Join-Path $secureRoot "ACL_PROBE_STATE_$id.json"
if (Test-Path -LiteralPath $statePath) { throw 'STOP: unique probe state path collision.' }
Write-Host "PROBE_ID=$id"
Write-Host "PROBE_DIRECTORY=$probeDir"
Write-Host "STATE_FILE=$statePath"
New-ProtectedDirectory $probeDir

$contents = @{
    'read_probe.txt' = "PS09 disposable read probe $id"
    'write_probe.txt' = "PS09 disposable write probe $id"
    'rename_probe.txt' = "PS09 disposable rename probe $id"
    'delete_probe.txt' = "PS09 disposable delete probe $id"
}
$encoding = [System.Text.UTF8Encoding]::new($false)
foreach ($name in $contents.Keys) {
    $path = Join-Path $probeDir $name
    $bytes = $encoding.GetBytes($contents[$name])
    $stream = [System.IO.File]::Open($path, [System.IO.FileMode]::CreateNew,
        [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
    try { $stream.Write($bytes, 0, $bytes.Length); $stream.Flush($true) }
    finally { $stream.Dispose() }
}
New-Item -ItemType Directory -Path (Join-Path $probeDir 'rename_dir_probe') -ErrorAction Stop | Out-Null
New-Item -ItemType Directory -Path (Join-Path $probeDir 'delete_dir_probe') -ErrorAction Stop | Out-Null

$ownerResult = & icacls.exe $probeDir /setowner '*S-1-5-32-544' /T /C 2>&1
if ($LASTEXITCODE -ne 0) { $ownerResult | ForEach-Object { Write-Host $_ }; throw 'STOP: could not set Administrators ownership on the disposable probe.' }

$entries = @()
$allPaths = @((Get-Item -LiteralPath $probeDir)) + @(Get-ChildItem -LiteralPath $probeDir -Force -Recurse)
foreach ($item in $allPaths) {
    if ($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) { throw 'STOP: reparse point found in probe.' }
    $acl = Get-Acl -LiteralPath $item.FullName
    $owner = $acl.GetOwner([System.Security.Principal.SecurityIdentifier]).Value
    if ($owner -ne $adminSid.Value) { throw "STOP: probe object is not owned by Administrators: $($item.FullName)" }
    $expectedRules = @{}
    $expectedRules[$adminSid.Value] = [int][System.Security.AccessControl.FileSystemRights]::FullControl
    $expectedRules[$systemSid.Value] = [int][System.Security.AccessControl.FileSystemRights]::FullControl
    $expectedRules[$devSid.Value] = $devReadExecuteRights
    $actualRules = @($acl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]))
    if ($actualRules.Count -ne 3) { throw "STOP: unexpected probe ACL entry count: $($item.FullName)" }
    foreach ($rule in $actualRules) {
        $sid = $rule.IdentityReference.Value
        if (-not $expectedRules.ContainsKey($sid) -or $rule.AccessControlType -ne 'Allow' -or
            [int]$rule.FileSystemRights -ne $expectedRules[$sid]) {
            throw "STOP: unexpected probe ACL entry for $sid at $($item.FullName)"
        }
        [void]$expectedRules.Remove($sid)
    }
    if ($expectedRules.Count -ne 0) { throw "STOP: probe ACL principal missing: $($item.FullName)" }
    $entries += [pscustomobject]@{
        relative_path = $item.FullName.Substring($probeDir.Length).TrimStart('\')
        kind = if ($item.PSIsContainer) { 'directory' } else { 'file' }
        owner_sid = $owner
        sddl = $acl.GetSecurityDescriptorSddlForm($sddlSections)
        content = if ($item.PSIsContainer) { $null } else { $contents[$item.Name] }
        sha256 = if ($item.PSIsContainer) { $null } else { (Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256).Hash.ToLowerInvariant() }
        recovery_relative_path = if ($item.Name -eq 'rename_probe.txt') { 'rename_probe.txt.renamed' } elseif ($item.Name -eq 'rename_dir_probe') { 'rename_dir_probe.renamed' } else { $null }
    }
}
if ($entries.Count -ne 7) { throw "STOP: probe layout must contain exactly 7 objects; found $($entries.Count)." }
$state = [pscustomobject]@{
    schema_version = 1
    probe_id = $id
    protected_root = $secureRoot
    probe_directory = $probeDir
    created_utc = [DateTime]::UtcNow.ToString('o')
    entries = $entries
}
$stateJson = $state | ConvertTo-Json -Depth 8
$stateBytes = $encoding.GetBytes($stateJson)
$stateStream = [System.IO.File]::Open($statePath, [System.IO.FileMode]::CreateNew,
    [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
try { $stateStream.Write($stateBytes, 0, $stateBytes.Length); $stateStream.Flush($true) }
finally { $stateStream.Dispose() }
$stateOwner = & icacls.exe $statePath /setowner '*S-1-5-32-544' /C 2>&1
if ($LASTEXITCODE -ne 0) { $stateOwner | ForEach-Object { Write-Host $_ }; throw 'STOP: could not set Administrators ownership on probe state.' }
$stateAcl = Get-Acl -LiteralPath $statePath
if ($stateAcl.GetOwner([System.Security.Principal.SecurityIdentifier]).Value -ne $adminSid.Value) {
    throw 'STOP: probe state is not owned by Administrators.'
}
$stateRules = @($stateAcl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]))
if ($stateRules.Count -ne 3 -or $stateAcl.AreAccessRulesProtected) {
    throw 'STOP: probe state DACL does not inherit the protected root ACL as expected.'
}
$expectedStateRules = @{}
$expectedStateRules[$adminSid.Value] = [int][System.Security.AccessControl.FileSystemRights]::FullControl
$expectedStateRules[$systemSid.Value] = [int][System.Security.AccessControl.FileSystemRights]::FullControl
$expectedStateRules[$devSid.Value] = $devReadExecuteRights
foreach ($rule in $stateRules) {
    $sid = $rule.IdentityReference.Value
    if (-not $expectedStateRules.ContainsKey($sid) -or $rule.AccessControlType -ne 'Allow' -or
        -not $rule.IsInherited -or [int]$rule.FileSystemRights -ne $expectedStateRules[$sid]) {
        throw "STOP: unexpected probe-state ACE for $sid."
    }
    [void]$expectedStateRules.Remove($sid)
}
if ($expectedStateRules.Count) { throw 'STOP: required probe-state ACE missing.' }
Write-Host "PROBE_SETUP=PASS; ENTRY_COUNT=$($entries.Count); OWNER=BUILTIN\Administrators"
Write-Host "STOP_HERE: run the Normal PowerShell verifier next. No Songdo files were read or copied."
