# PS-09 M4 P0.3 — ROOT CREATION ONLY
# This script does not create a permission probe, copy Songdo, or modify source ACLs.
# Run from an elevated Windows PowerShell 5.1 session. It uses CreateDirectoryW
# with SECURITY_ATTRIBUTES so the approved DACL is present at creation time.

[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$projectRoot = '.'
$sourceRoot = '.\m4_datasets\tools\stabilo-benchmark\data\songdo'
$inventoryPath = '.\reports\m4_standalone\songdo_sha256_inventory.json'
$pythonExe = '.\.venv\Scripts\python.exe'
$secureRoot = 'C:\ProgramData\PS09'
$destinationRoot = 'C:\ProgramData\PS09\M4\data\songdo'
$developmentAccount = 'BR14\BDethan'
$expectedInventorySha256 = 'f649a21f99dc88607379729ed4b5312630014437cf3dbde316fdd2af82084945'
$expectedFileCount = 21797
$expectedLogicalBytes = [long]14894299548
$minimumFreeBytes = [long][Math]::Ceiling($expectedLogicalBytes * 1.10)

Write-Host 'Stage 0 — read-only preflight'
if (-not (Test-Path -LiteralPath $sourceRoot -PathType Container)) {
    throw "Source dataset is unavailable at the approved absolute path: $sourceRoot"
}
if (-not (Test-Path -LiteralPath $inventoryPath -PathType Leaf)) {
    throw "Approved Songdo inventory is missing: $inventoryPath"
}
if (-not (Test-Path -LiteralPath $pythonExe -PathType Leaf)) {
    throw "Approved project Python executable is missing: $pythonExe"
}
if (Test-Path -LiteralPath $secureRoot) {
    throw "STOP: protected root already exists; inspect it, do not reuse or overwrite it: $secureRoot"
}
if (Test-Path -LiteralPath $destinationRoot) {
    throw "STOP: destination already exists; do not merge or overwrite it: $destinationRoot"
}

$actualInventorySha256 = (Get-FileHash -LiteralPath $inventoryPath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actualInventorySha256 -ne $expectedInventorySha256) {
    throw "Approved inventory file hash differs. Expected $expectedInventorySha256; got $actualInventorySha256"
}
$inventory = Get-Content -LiteralPath $inventoryPath -Raw -Encoding UTF8 | ConvertFrom-Json
$inventoryBytes = [long](($inventory.files | Measure-Object -Property size_bytes -Sum).Sum)
if ([int]$inventory.file_count -ne $expectedFileCount -or $inventoryBytes -ne $expectedLogicalBytes) {
    throw "Inventory metadata mismatch. Expected $expectedFileCount files/$expectedLogicalBytes bytes; got $($inventory.file_count) files/$inventoryBytes bytes"
}
if (@($inventory.excluded_paths).Count -ne 0) {
    throw 'Inventory contains exclusions; this script requires the complete approved inventory.'
}

$drive = Get-PSDrive -Name C -ErrorAction Stop
Write-Host "C_FREE_BYTES_BEFORE=$($drive.Free)"
Write-Host "COPY_MINIMUM_BYTES=$minimumFreeBytes"
if ([long]$drive.Free -lt $minimumFreeBytes) {
    throw 'Insufficient C: free space for the verified Songdo copy plus 10% headroom.'
}

# The parent may permit directory creation, but must not permit a normal user to
# delete or replace a protected child. Check both the drive root and ProgramData.
$deleteMask = [int]([System.Security.AccessControl.FileSystemRights]::Delete -bor
    [System.Security.AccessControl.FileSystemRights]::DeleteSubdirectoriesAndFiles)
$adminSid = [System.Security.Principal.SecurityIdentifier]::new('S-1-5-32-544')
$systemSid = [System.Security.Principal.SecurityIdentifier]::new('S-1-5-18')
foreach ($parentPath in @('C:\', 'C:\ProgramData')) {
    if (-not (Test-Path -LiteralPath $parentPath -PathType Container)) {
        throw "Required destination ancestor is missing: $parentPath"
    }
    if ((Get-Item -LiteralPath $parentPath -Force).Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
        throw "Reparse-point destination ancestor is not accepted: $parentPath"
    }
    $parentAcl = Get-Acl -LiteralPath $parentPath
    foreach ($rule in $parentAcl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier])) {
        if ($rule.AccessControlType -ne [System.Security.AccessControl.AccessControlType]::Allow) { continue }
        if (($rule.PropagationFlags -band [System.Security.AccessControl.PropagationFlags]::InheritOnly) -ne 0) { continue }
        if ($rule.IdentityReference.Value -in @($adminSid.Value, $systemSid.Value)) { continue }
        if (([int]$rule.FileSystemRights -band $deleteMask) -ne 0) {
            throw "Unsafe parent ACL: $parentPath grants delete/replacement rights to $($rule.IdentityReference)."
        }
    }
}

Write-Host 'Stage 1 — full source SHA-256 preflight'
$env:PYTHONPATH = $projectRoot
$preflightCode = "from pathlib import Path; from m4_standalone.dataset_safety import verify_dataset_for_run; print(verify_dataset_for_run(Path(r'$sourceRoot')))"
& $pythonExe -c $preflightCode
$preflightExit = $LASTEXITCODE
Write-Host "SOURCE_PREFLIGHT_EXIT=$preflightExit"
if ($preflightExit -ne 0) {
    throw 'Source inventory verification failed; protected root was not created.'
}

Write-Host 'Stage 2 — atomically create protected root with approved owner/DACL'
$devSid = ([System.Security.Principal.NTAccount]::new($developmentAccount)).Translate(
    [System.Security.Principal.SecurityIdentifier]
)
$inheritFlags = [System.Security.AccessControl.InheritanceFlags]::ContainerInherit -bor
    [System.Security.AccessControl.InheritanceFlags]::ObjectInherit
$directoryAcl = [System.Security.AccessControl.DirectorySecurity]::new()
$directoryAcl.SetAccessRuleProtection($true, $false)
$directoryAcl.SetOwner($adminSid)
$directoryAcl.AddAccessRule([System.Security.AccessControl.FileSystemAccessRule]::new(
    $adminSid, [System.Security.AccessControl.FileSystemRights]::FullControl,
    $inheritFlags, [System.Security.AccessControl.PropagationFlags]::None,
    [System.Security.AccessControl.AccessControlType]::Allow
))
$directoryAcl.AddAccessRule([System.Security.AccessControl.FileSystemAccessRule]::new(
    $systemSid, [System.Security.AccessControl.FileSystemRights]::FullControl,
    $inheritFlags, [System.Security.AccessControl.PropagationFlags]::None,
    [System.Security.AccessControl.AccessControlType]::Allow
))
$directoryAcl.AddAccessRule([System.Security.AccessControl.FileSystemAccessRule]::new(
    $devSid, [System.Security.AccessControl.FileSystemRights]::ReadAndExecute,
    $inheritFlags, [System.Security.AccessControl.PropagationFlags]::None,
    [System.Security.AccessControl.AccessControlType]::Allow
))

if (-not ('PS09SongdoRootCreateNative' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class PS09SongdoRootCreateNative {
    [StructLayout(LayoutKind.Sequential)]
    public struct SECURITY_ATTRIBUTES {
        public int nLength;
        public IntPtr lpSecurityDescriptor;
        [MarshalAs(UnmanagedType.Bool)] public bool bInheritHandle;
    }
    [DllImport("kernel32.dll", EntryPoint = "CreateDirectoryW", CharSet = CharSet.Unicode, ExactSpelling = true, SetLastError = true)]
    public static extern bool CreateDirectoryW(string path, ref SECURITY_ATTRIBUTES securityAttributes);
}
'@
}

$securityDescriptor = $directoryAcl.GetSecurityDescriptorBinaryForm()
$descriptorPointer = [System.Runtime.InteropServices.Marshal]::AllocHGlobal($securityDescriptor.Length)
try {
    [System.Runtime.InteropServices.Marshal]::Copy($securityDescriptor, 0, $descriptorPointer, $securityDescriptor.Length)
    $securityAttributes = [PS09SongdoRootCreateNative+SECURITY_ATTRIBUTES]::new()
    $securityAttributes.nLength = [System.Runtime.InteropServices.Marshal]::SizeOf($securityAttributes)
    $securityAttributes.lpSecurityDescriptor = $descriptorPointer
    $securityAttributes.bInheritHandle = $false

    $created = [PS09SongdoRootCreateNative]::CreateDirectoryW($secureRoot, [ref]$securityAttributes)
    if (-not $created) {
        $win32Error = [System.Runtime.InteropServices.Marshal]::GetLastWin32Error()
        $win32Message = [System.ComponentModel.Win32Exception]::new($win32Error).Message
        throw "CreateDirectoryW failed Win32=${win32Error}: $win32Message"
    }
}
finally {
    [System.Runtime.InteropServices.Marshal]::FreeHGlobal($descriptorPointer)
}

Write-Host 'Stage 3 — verify owner and exact DACL; no repair is attempted'
$actualAcl = Get-Acl -LiteralPath $secureRoot
$actualOwnerSid = $actualAcl.GetOwner([System.Security.Principal.SecurityIdentifier]).Value
$actualRules = @($actualAcl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]))
$expectedRules = @{}
$expectedRules[$adminSid.Value] = [int][System.Security.AccessControl.FileSystemRights]::FullControl
$expectedRules[$systemSid.Value] = [int][System.Security.AccessControl.FileSystemRights]::FullControl
$expectedRules[$devSid.Value] = [int][System.Security.AccessControl.FileSystemRights]::ReadAndExecute

Write-Host "ROOT_PATH=$secureRoot"
Write-Host "ROOT_OWNER_SID=$actualOwnerSid"
Write-Host "ROOT_DACL_PROTECTED=$($actualAcl.AreAccessRulesProtected)"
Write-Host "ROOT_ACE_COUNT=$($actualRules.Count)"
foreach ($rule in $actualRules) {
    Write-Host "ROOT_ACE=$($rule.IdentityReference.Value)|$($rule.AccessControlType)|$($rule.FileSystemRights)|$($rule.InheritanceFlags)|Inherited=$($rule.IsInherited)"
    $sid = $rule.IdentityReference.Value
    if (-not $expectedRules.ContainsKey($sid) -or
        $rule.AccessControlType -ne [System.Security.AccessControl.AccessControlType]::Allow -or
        $rule.IsInherited -or
        [int]$rule.FileSystemRights -ne $expectedRules[$sid] -or
        $rule.InheritanceFlags -ne $inheritFlags) {
        throw "STOP: Protected root DACL differs from the approved design at $sid. Do not repair automatically."
    }
    [void]$expectedRules.Remove($sid)
}
if ($actualOwnerSid -ne $adminSid.Value -or -not $actualAcl.AreAccessRulesProtected -or
    $actualRules.Count -ne 3 -or $expectedRules.Count -ne 0) {
    throw 'STOP: Protected root owner or DACL validation failed. Do not continue.'
}

icacls $secureRoot
Write-Host 'ROOT_OWNER_DACL_VERIFICATION=PASS'
Write-Host 'STOP_HERE: no permission probe, rollback rehearsal, subdirectory creation, dataset copy, or benchmark was performed.'
