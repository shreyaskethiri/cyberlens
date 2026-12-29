# M4 P0.3 protected Songdo copy. Windows PowerShell 5.1 only.
# Production mode is pinned to the approved source and destination. FixtureMode
# is restricted to a disposable directory below %TEMP%.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$SourceRoot,
    [Parameter(Mandatory = $true)][string]$InventoryPath,
    [Parameter(Mandatory = $true)][string]$ProtectedRoot,
    [Parameter(Mandatory = $true)][string]$DestinationPath,
    [Parameter(Mandatory = $true)][string]$FixtureRoot,
    [switch]$FixtureMode,
    [string]$FixtureOperationId,
    [ValidateSet('None','InterruptedCopy','RobocopyFailure','AclEscalation','OwnerMismatch','PublicationFailure','DestinationRace','SourceChangedAfterPreflight')]
    [string]$TestFault = 'None'
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$script:phase = 'argument validation'
$script:exitCode = 10
$script:logWriter = $null
$script:inventoryGuard = $null
$script:approvedInventorySha256 = 'f649a21f99dc88607379729ed4b5312630014437cf3dbde316fdd2af82084945'
$script:operationId = [guid]::NewGuid().ToString('N')
$script:source = [System.IO.Path]::GetFullPath($SourceRoot).TrimEnd('\')
$script:inventory = [System.IO.Path]::GetFullPath($InventoryPath)
$script:protectedRoot = [System.IO.Path]::GetFullPath($ProtectedRoot).TrimEnd('\')
$script:destination = [System.IO.Path]::GetFullPath($DestinationPath).TrimEnd('\')
$script:fixtureRootFull = [System.IO.Path]::GetFullPath($FixtureRoot).TrimEnd('\')
$script:staging = $script:destination + '.staging-' + $script:operationId
$script:quarantine = $script:destination + '.quarantine-' + $script:operationId
$script:logPath = Join-Path $script:protectedRoot "songdo-copy-$($script:operationId).log"
$script:pendingReceipt = Join-Path $script:protectedRoot "songdo-copy-$($script:operationId).pending.json"
$script:receiptPath = Join-Path $script:protectedRoot "songdo-copy-$($script:operationId).receipt.json"
$script:sections = [System.Security.AccessControl.AccessControlSections]::Owner -bor
    [System.Security.AccessControl.AccessControlSections]::Group -bor
    [System.Security.AccessControl.AccessControlSections]::Access
$script:adminSid = [System.Security.Principal.SecurityIdentifier]::new('S-1-5-32-544')
$script:systemSid = [System.Security.Principal.SecurityIdentifier]::new('S-1-5-18')
$script:devSid = if ($FixtureMode) {
    [System.Security.Principal.WindowsIdentity]::GetCurrent().User
} else {
    ([System.Security.Principal.NTAccount]::new('BR14\BDethan')).Translate([System.Security.Principal.SecurityIdentifier])
}
$script:ownerSid = $script:adminSid
$script:devRights = [int]([System.Security.AccessControl.FileSystemRights]::ReadAndExecute -bor
    [System.Security.AccessControl.FileSystemRights]::Synchronize)
$script:directoryInheritance = [System.Security.AccessControl.InheritanceFlags]::ContainerInherit -bor
    [System.Security.AccessControl.InheritanceFlags]::ObjectInherit

function Write-Log([string]$Message) {
    $line = '{0} {1}' -f [DateTime]::UtcNow.ToString('o'), $Message
    Write-Output $line
    if ($null -ne $script:logWriter) { $script:logWriter.WriteLine($line); $script:logWriter.Flush() }
}

function Assert-UnderPath([string]$Path, [string]$Root, [string]$Label) {
    $full = [System.IO.Path]::GetFullPath($Path).TrimEnd('\')
    $base = [System.IO.Path]::GetFullPath($Root).TrimEnd('\')
    if (-not $full.StartsWith($base + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "$Label is outside its approved boundary."
    }
}

function Assert-NoReparsePath([string]$Path, [bool]$AllowMissingLeaf = $false) {
    $full = [System.IO.Path]::GetFullPath($Path)
    $cursor = $full
    while ($null -ne $cursor -and $cursor.Length -gt 3) {
        if (Test-Path -LiteralPath $cursor) {
            $item = Get-Item -LiteralPath $cursor -Force
            if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "Reparse point is not permitted in path: $cursor"
            }
        } elseif (-not ($AllowMissingLeaf -and $cursor -eq $full)) {
            # Missing ancestors are handled by the caller; do not walk through them.
            $parent = [System.IO.Path]::GetDirectoryName($cursor)
            if ($parent -eq $cursor) { break }
            $cursor = $parent
            continue
        }
        $parent = [System.IO.Path]::GetDirectoryName($cursor)
        if ($parent -eq $cursor) { break }
        $cursor = $parent
    }
}

function Assert-NoTreeReparsePoints([string]$Root) {
    Assert-NoReparsePath $Root
    foreach ($item in @(Get-ChildItem -LiteralPath $Root -Force -Recurse -ErrorAction Stop)) {
        if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw "Source/staging tree contains a reparse point: $($item.FullName)"
        }
    }
}

function Test-PathWithinOrEqualRoot([string]$Candidate, [string]$Root) {
    # Windows paths are case-insensitive. Accept the trusted root itself when
    # walking ancestors, or a strict descendant separated by a path boundary.
    # GetFullPath resolves lexical dot segments before the containment check.
    if ([string]::IsNullOrWhiteSpace($Candidate) -or [string]::IsNullOrWhiteSpace($Root)) { return $false }
    $candidateFull = [System.IO.Path]::GetFullPath($Candidate)
    $rootFull = [System.IO.Path]::GetFullPath($Root)
    $candidateVolume = [System.IO.Path]::GetPathRoot($candidateFull)
    $rootVolume = [System.IO.Path]::GetPathRoot($rootFull)
    if ($candidateFull.Length -gt $candidateVolume.Length) { $candidateFull = $candidateFull.TrimEnd('\') }
    if ($rootFull.Length -gt $rootVolume.Length) { $rootFull = $rootFull.TrimEnd('\') }
    if ([string]::Equals($candidateFull, $rootFull, [System.StringComparison]::OrdinalIgnoreCase)) { return $true }
    $prefix = if ($rootFull.EndsWith('\')) { $rootFull } else { $rootFull + '\' }
    return $candidateFull.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)
}

function New-DesiredAcl([bool]$IsDirectory) {
    if ($IsDirectory) { $acl = [System.Security.AccessControl.DirectorySecurity]::new() }
    else { $acl = [System.Security.AccessControl.FileSecurity]::new() }
    $acl.SetAccessRuleProtection($true, $false)
    $acl.SetOwner($script:ownerSid)
    foreach ($existing in @($acl.Access)) { $acl.RemoveAccessRuleAll($existing) }
    if ($IsDirectory) {
        foreach ($sid in @($script:adminSid, $script:systemSid)) {
            $acl.AddAccessRule([System.Security.AccessControl.FileSystemAccessRule]::new(
                $sid, [System.Security.AccessControl.FileSystemRights]::FullControl,
                $script:directoryInheritance, [System.Security.AccessControl.PropagationFlags]::None,
                [System.Security.AccessControl.AccessControlType]::Allow))
        }
        $acl.AddAccessRule([System.Security.AccessControl.FileSystemAccessRule]::new(
            $script:devSid, [System.Security.AccessControl.FileSystemRights]::ReadAndExecute,
            $script:directoryInheritance, [System.Security.AccessControl.PropagationFlags]::None,
            [System.Security.AccessControl.AccessControlType]::Allow))
    } else {
        foreach ($sid in @($script:adminSid, $script:systemSid)) {
            $acl.AddAccessRule([System.Security.AccessControl.FileSystemAccessRule]::new(
                $sid, [System.Security.AccessControl.FileSystemRights]::FullControl,
                [System.Security.AccessControl.AccessControlType]::Allow))
        }
        $acl.AddAccessRule([System.Security.AccessControl.FileSystemAccessRule]::new(
            $script:devSid, [System.Security.AccessControl.FileSystemRights]::ReadAndExecute,
            [System.Security.AccessControl.AccessControlType]::Allow))
    }
    return $acl
}

function Set-DesiredAcl([string]$Path, [bool]$IsDirectory) {
    $desired = New-DesiredAcl $IsDirectory
    # Apply the complete owner+DACL descriptor built by New-DesiredAcl. Copying
    # only the Access-section SDDL onto an existing ACL can lose the protected-
    # DACL control bit on some filesystem/PowerShell combinations.
    $raw = [System.Security.AccessControl.RawSecurityDescriptor]::new($desired.GetSecurityDescriptorBinaryForm(), 0)
    $ownerBytes = [byte[]]::new($raw.Owner.BinaryLength)
    $raw.Owner.GetBinaryForm($ownerBytes, 0)
    $daclBytes = [byte[]]::new($raw.DiscretionaryAcl.BinaryLength)
    $raw.DiscretionaryAcl.GetBinaryForm($daclBytes, 0)
    $securityInfo = [uint32]::Parse('80000005', [System.Globalization.NumberStyles]::HexNumber)
    $result = [PS09CopyNative]::SetNamedSecurityInfoW($Path, 1, $securityInfo, $ownerBytes, $daclBytes)
    $requestedSddl = $desired.GetSecurityDescriptorSddlForm([System.Security.AccessControl.AccessControlSections]::All)
    if ($result -ne 0) {
        throw "ACL_SET_NATIVE_FAILED path=$Path api=SetNamedSecurityInfoW result=$result security_info=$($securityInfo.ToString('X8')) requested_sddl=$requestedSddl"
    }
    # Read the exact target immediately, before any child creation or other ACL
    # operation can obscure whether this call changed the intended directory.
    $readback = Get-Acl -LiteralPath $Path
    $actualOwner = $readback.GetOwner([System.Security.Principal.SecurityIdentifier]).Value
    if ($actualOwner -ne $script:ownerSid.Value -or -not $readback.AreAccessRulesProtected -or -not $readback.AreAccessRulesCanonical) {
        throw "ACL_SET_READBACK_MISMATCH path=$Path api=SetNamedSecurityInfoW result=0 security_info=$($securityInfo.ToString('X8')) requested_sddl=$requestedSddl actual_owner=$actualOwner actual_protected=$($readback.AreAccessRulesProtected) actual_canonical=$($readback.AreAccessRulesCanonical) actual_sddl=$($readback.Sddl)"
    }
}

function New-FixtureStagingDirectory([string]$Path) {
    if (Test-Path -LiteralPath $Path) { throw "Refusing existing staging directory: $Path" }
    if ($FixtureMode) { New-FixtureDirectoryExclusive $Path }
    else { New-DirectoryExclusive $Path }
}

function New-FixtureDirectoryExclusive([string]$Path) {
    # Fixture directories require the same protected DACL at creation as the
    # production path. Creating with a null security descriptor inherits the
    # temp parent's broad DACL and cannot pass the exact policy assertion.
    New-DirectoryExclusive $Path
}

function Assert-DesiredAcl([string]$Path, [bool]$IsDirectory) {
    $acl = Get-Acl -LiteralPath $Path
    $expected = New-DesiredAcl $IsDirectory
    if ($acl.GetOwner([System.Security.Principal.SecurityIdentifier]).Value -ne $script:ownerSid.Value -or
        -not $acl.AreAccessRulesProtected -or -not $acl.AreAccessRulesCanonical) {
        throw "Owner/DACL protection/canonical-order check failed: $Path; OWNER=$($acl.GetOwner([System.Security.Principal.SecurityIdentifier]).Value); EXPECTED_OWNER=$($script:ownerSid.Value); PROTECTED=$($acl.AreAccessRulesProtected); CANONICAL=$($acl.AreAccessRulesCanonical)"
    }
    $expectedRules = @{}
    $expectedRules[$script:adminSid.Value] = [int][System.Security.AccessControl.FileSystemRights]::FullControl
    $expectedRules[$script:systemSid.Value] = [int][System.Security.AccessControl.FileSystemRights]::FullControl
    $expectedRules[$script:devSid.Value] = $script:devRights
    $rules = @($acl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]))
    if ($rules.Count -ne 3) { throw "Unexpected ACE count: $Path" }
    foreach ($rule in $rules) {
        $sid = $rule.IdentityReference.Value
        if (-not $expectedRules.ContainsKey($sid) -or
            $rule.AccessControlType -ne [System.Security.AccessControl.AccessControlType]::Allow -or
            $rule.IsInherited -or [int]$rule.FileSystemRights -ne $expectedRules[$sid]) {
            throw "Unexpected ACE in protected dataset: $Path ($sid)"
        }
        if ($IsDirectory -and $rule.InheritanceFlags -ne $script:directoryInheritance) {
            throw "Unexpected directory inheritance flags: $Path ($sid)"
        }
        if (-not $IsDirectory -and ($rule.InheritanceFlags -ne [System.Security.AccessControl.InheritanceFlags]::None -or
            $rule.PropagationFlags -ne [System.Security.AccessControl.PropagationFlags]::None)) {
            throw "Unexpected file ACE flags: $Path ($sid)"
        }
        if ($rule.PropagationFlags -ne [System.Security.AccessControl.PropagationFlags]::None) {
            throw "Unexpected propagation flags: $Path ($sid)"
        }
        [void]$expectedRules.Remove($sid)
    }
    if ($expectedRules.Count) { throw "Required ACE is missing: $Path" }
}

function Get-TreeEntries([string]$Root) {
    $items = @((Get-Item -LiteralPath $Root -Force)) + @(Get-ChildItem -LiteralPath $Root -Force -Recurse -ErrorAction Stop)
    foreach ($item in $items) {
        if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw "Reparse point found while enumerating: $($item.FullName)"
        }
    }
    return $items
}

function Invoke-InventoryCheck([string]$Root) {
    $python = Join-Path $PSScriptRoot '..\..\.venv\Scripts\python.exe'
    $python = [System.IO.Path]::GetFullPath($python)
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Project Python executable is missing.' }
    $projectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
    $verify = "import sys; sys.path.insert(0, sys.argv[3]); from pathlib import Path; from m4_standalone.dataset_safety import verify_dataset_inventory; print(verify_dataset_inventory(Path(sys.argv[1]), Path(sys.argv[2])))"
    & $python -c $verify $Root $script:inventory $projectRoot
    $code = $LASTEXITCODE
    if ($code -ne 0) { throw "Full SHA-256 inventory verification failed (exit $code): $Root" }
}

function Assert-ProductionRootAndAncestors {
    if ($script:protectedRoot -ne 'C:\ProgramData\PS09') { throw 'Production protected root must be C:\ProgramData\PS09.' }
    $trustedInstaller = ([System.Security.Principal.NTAccount]::new('NT SERVICE\TrustedInstaller')).Translate([System.Security.Principal.SecurityIdentifier]).Value
    $ancestorOwners = @{ 'C:\' = $trustedInstaller; 'C:\ProgramData' = $script:systemSid.Value }
    foreach ($path in @('C:\', 'C:\ProgramData', $script:protectedRoot)) {
        Assert-NoReparsePath $path
        if ($ancestorOwners.ContainsKey($path)) {
            $owner = (Get-Acl -LiteralPath $path).GetOwner([System.Security.Principal.SecurityIdentifier]).Value
            if ($owner -ne $ancestorOwners[$path]) { throw "Unexpected owner on destination ancestor: $path" }
        }
    }
    $deleteMask = [int]([System.Security.AccessControl.FileSystemRights]::Delete -bor
        [System.Security.AccessControl.FileSystemRights]::DeleteSubdirectoriesAndFiles)
    foreach ($path in @('C:\', 'C:\ProgramData')) {
        $acl = Get-Acl -LiteralPath $path
        foreach ($rule in $acl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier])) {
            if ($rule.AccessControlType -eq [System.Security.AccessControl.AccessControlType]::Allow -and
                ($rule.PropagationFlags -band [System.Security.AccessControl.PropagationFlags]::InheritOnly) -eq 0 -and
                $rule.IdentityReference.Value -notin @($script:adminSid.Value, $script:systemSid.Value) -and
                ([int]$rule.FileSystemRights -band $deleteMask) -ne 0) {
                throw "Unsafe ancestor grants delete/replacement rights: $path"
            }
        }
    }
    Assert-DesiredAcl $script:protectedRoot $true
}

function New-DirectoryExclusive([string]$Path) {
    if (Test-Path -LiteralPath $Path) { throw "Refusing existing directory: $Path" }
    if (-not ('PS09CopyNative' -as [type])) {
        Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class PS09CopyNative {
    [StructLayout(LayoutKind.Sequential)] public struct SECURITY_ATTRIBUTES {
        public int nLength; public IntPtr lpSecurityDescriptor;
        [MarshalAs(UnmanagedType.Bool)] public bool bInheritHandle;
    }
    [DllImport("kernel32.dll", EntryPoint="CreateDirectoryW", CharSet=CharSet.Unicode, ExactSpelling=true, SetLastError=true)]
    public static extern bool CreateDirectoryW(string path, ref SECURITY_ATTRIBUTES attributes);
    [DllImport("kernel32.dll", EntryPoint="MoveFileExW", CharSet=CharSet.Unicode, ExactSpelling=true, SetLastError=true)]
    public static extern bool MoveFileExW(string existingName, string newName, int flags);
    [DllImport("advapi32.dll", EntryPoint="SetNamedSecurityInfoW", CharSet=CharSet.Unicode, ExactSpelling=true)]
    private static extern uint SetNamedSecurityInfoNative(string name, int objectType, uint securityInfo, IntPtr owner, IntPtr group, IntPtr dacl, IntPtr sacl);
    public static uint SetNamedSecurityInfoW(string name, int objectType, uint securityInfo, byte[] owner, byte[] dacl) {
        GCHandle ownerHandle = GCHandle.Alloc(owner, GCHandleType.Pinned);
        GCHandle daclHandle = GCHandle.Alloc(dacl, GCHandleType.Pinned);
        try { return SetNamedSecurityInfoNative(name, objectType, securityInfo, ownerHandle.AddrOfPinnedObject(), IntPtr.Zero, daclHandle.AddrOfPinnedObject(), IntPtr.Zero); }
        finally { if (daclHandle.IsAllocated) daclHandle.Free(); if (ownerHandle.IsAllocated) ownerHandle.Free(); }
    }
}
'@
    }
    $descriptor = (New-DesiredAcl $true).GetSecurityDescriptorBinaryForm()
    $pointer = [System.Runtime.InteropServices.Marshal]::AllocHGlobal($descriptor.Length)
    try {
        [System.Runtime.InteropServices.Marshal]::Copy($descriptor, 0, $pointer, $descriptor.Length)
        $attributes = [PS09CopyNative+SECURITY_ATTRIBUTES]::new()
        $attributes.nLength = [System.Runtime.InteropServices.Marshal]::SizeOf($attributes)
        $attributes.lpSecurityDescriptor = $pointer
        $attributes.bInheritHandle = $false
        if (-not [PS09CopyNative]::CreateDirectoryW($Path, [ref]$attributes)) {
            $errorCode = [System.Runtime.InteropServices.Marshal]::GetLastWin32Error()
            throw "CreateDirectoryW failed (Win32=$errorCode)."
        }
    } finally { [System.Runtime.InteropServices.Marshal]::FreeHGlobal($pointer) }
}

function Assert-FixtureBoundaries {
    $temp = [System.IO.Path]::GetFullPath($env:TEMP).TrimEnd('\')
    foreach ($path in @($script:source, $script:inventory, $script:protectedRoot,
            $script:destination, $script:staging, $script:logPath, $script:pendingReceipt,
            $script:receiptPath, $script:fixtureRootFull)) {
        Assert-UnderPath $path $temp 'Fixture path'
    }
    Assert-UnderPath $script:source $script:fixtureRootFull 'Fixture source'
    Assert-UnderPath $script:inventory $script:fixtureRootFull 'Fixture inventory'
    Assert-UnderPath $script:protectedRoot $script:fixtureRootFull 'Fixture protected root'
    if ($script:source -eq $script:destination -or
        $script:source.StartsWith($script:destination + '\', [System.StringComparison]::OrdinalIgnoreCase) -or
        $script:destination.StartsWith($script:source + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
        throw 'Fixture source and destination overlap.'
    }
    if (($script:TestFault -ne 'None' -or $FixtureOperationId) -and -not $FixtureMode) { throw 'Fixture fault/operation options are allowed only in FixtureMode.' }
    if ($FixtureOperationId) {
        if ($FixtureOperationId -notmatch '^[0-9a-fA-F]{32}$') { throw 'FixtureOperationId must be 32 hexadecimal characters.' }
        $script:operationId = $FixtureOperationId.ToLowerInvariant()
        $script:staging = $script:destination + '.staging-' + $script:operationId
        $script:quarantine = $script:destination + '.quarantine-' + $script:operationId
        $script:logPath = Join-Path $script:protectedRoot "songdo-copy-$($script:operationId).log"
        $script:pendingReceipt = Join-Path $script:protectedRoot "songdo-copy-$($script:operationId).pending.json"
        $script:receiptPath = Join-Path $script:protectedRoot "songdo-copy-$($script:operationId).receipt.json"
    }
}

try {
    if ($PSVersionTable.PSVersion.Major -ne 5 -or $PSVersionTable.PSVersion.Minor -ne 1) {
        throw 'Run this copy runner under Windows PowerShell 5.1.'
    }
    if ($FixtureMode) {
        Assert-FixtureBoundaries
    } else {
        $expectedSource = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\m4_datasets\tools\stabilo-benchmark\data\songdo'))
        $expectedInventory = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\reports\m4_standalone\songdo_sha256_inventory.json'))
        if ($script:source -ne $expectedSource -or $script:inventory -ne $expectedInventory -or
            $script:protectedRoot -ne 'C:\ProgramData\PS09' -or
            $script:destination -ne 'C:\ProgramData\PS09\M4\data\songdo') {
            throw 'Production paths are pinned; path overrides are refused.'
        }
        if ($script:TestFault -ne 'None' -or $FixtureOperationId -or $FixtureRoot -ne $script:protectedRoot) {
            throw 'Fixture options cannot be used in production mode.'
        }
        $admin = [System.Security.Principal.WindowsPrincipal]::new([System.Security.Principal.WindowsIdentity]::GetCurrent())
        if (-not $admin.IsInRole([System.Security.Principal.WindowsBuiltInRole]::Administrator)) {
            throw 'Production copy requires elevated Administrator PowerShell.'
        }
        Assert-ProductionRootAndAncestors
    }
    if (-not (Test-Path -LiteralPath $script:source -PathType Container) -or
        -not (Test-Path -LiteralPath $script:inventory -PathType Leaf) -or
        -not (Test-Path -LiteralPath $script:protectedRoot -PathType Container)) {
        throw 'Source, external inventory, or protected root is missing.'
    }
    if ($script:destination -eq $script:protectedRoot -or
        -not $script:destination.StartsWith($script:protectedRoot + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
        throw 'Final destination must be a strict descendant of the protected root.'
    }
    if ([System.IO.Path]::GetPathRoot($script:staging) -ne [System.IO.Path]::GetPathRoot($script:destination)) {
        throw 'Staging and destination must be on the same volume.'
    }
    Assert-NoReparsePath $script:source
    Assert-NoReparsePath $script:inventory
    Assert-NoReparsePath $script:protectedRoot
    Assert-NoTreeReparsePoints $script:source
    if (Test-Path -LiteralPath $script:destination) { throw 'Final destination already exists; no merge or overwrite is allowed.' }
    if (Test-Path -LiteralPath $script:staging) { throw 'Selected staging directory already exists.' }
    if ((Test-Path -LiteralPath $script:receiptPath) -or (Test-Path -LiteralPath $script:pendingReceipt)) {
        throw 'Receipt path collision; select a fresh operation ID by rerunning after review.'
    }

    # Pin the exact inventory bytes for this entire operation. FileShare.Read
    # prevents writers and replacement/deletion while Python performs checks.
    $script:inventoryGuard = [System.IO.File]::Open($script:inventory,[System.IO.FileMode]::Open,
        [System.IO.FileAccess]::Read,[System.IO.FileShare]::Read)
    $inventoryHasher=[System.Security.Cryptography.SHA256]::Create()
    try { $inventoryDigest=[BitConverter]::ToString($inventoryHasher.ComputeHash($script:inventoryGuard)).Replace('-','').ToLowerInvariant() }
    finally { $inventoryHasher.Dispose(); $script:inventoryGuard.Position=0 }
    if (-not $FixtureMode -and $inventoryDigest -ne $script:approvedInventorySha256) {
        throw 'External Songdo inventory digest differs from the approved baseline.'
    }

    $destinationDrive = [System.IO.Path]::GetPathRoot($script:destination)
    $drive = [System.IO.DriveInfo]::new($destinationDrive)
    if (-not $drive.IsReady) { throw 'Destination volume is not ready.' }
    $inventoryReader=[System.IO.StreamReader]::new($script:inventoryGuard,[System.Text.Encoding]::UTF8,$true,4096,$true)
    try { $inventoryData = $inventoryReader.ReadToEnd() | ConvertFrom-Json }
    finally { $inventoryReader.Dispose(); $script:inventoryGuard.Position=0 }
    $logicalBytes = [long](($inventoryData.files | Measure-Object -Property size_bytes -Sum).Sum)
    $minimumBytes = [long][Math]::Ceiling($logicalBytes * 1.10)
    if ([long]$drive.AvailableFreeSpace -lt $minimumBytes) { throw "Insufficient destination-volume capacity for the copy plus 10% headroom (free=$($drive.AvailableFreeSpace), required=$minimumBytes)." }

    $logStream = [System.IO.File]::Open($script:logPath, [System.IO.FileMode]::CreateNew,
        [System.IO.FileAccess]::Write, [System.IO.FileShare]::Read)
    $script:logWriter = [System.IO.StreamWriter]::new($logStream, [System.Text.UTF8Encoding]::new($false))
    $script:phase = 'source preflight'
    Write-Log "OPERATION=$($script:operationId) SOURCE=$($script:source) DESTINATION=$($script:destination) STAGING=$($script:staging)"
    Write-Log "SOURCE_INVENTORY_PREFLIGHT_BEGIN FILES=$($inventoryData.file_count) BYTES=$logicalBytes"
    Invoke-InventoryCheck $script:source
    Write-Log 'SOURCE_INVENTORY_PREFLIGHT=PASS'
    $script:phase = 'destination ancestor preparation'
    $parent = [System.IO.Path]::GetDirectoryName($script:destination)
    $missing = @()
    $cursor = $parent
    while (-not (Test-Path -LiteralPath $cursor)) {
        if (-not $cursor.StartsWith($script:protectedRoot + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
            throw 'Destination parent escapes the protected root.'
        }
        $missing += $cursor
        $cursor = [System.IO.Path]::GetDirectoryName($cursor)
    }
    [array]::Reverse($missing)
    foreach ($dir in $missing) {
        Assert-NoReparsePath ([System.IO.Path]::GetDirectoryName($dir))
        if ($FixtureMode) { New-FixtureDirectoryExclusive $dir }
        else { New-DirectoryExclusive $dir }
        Assert-DesiredAcl $dir $true
    }
    Assert-NoReparsePath $parent
    if (-not $FixtureMode) {
        Assert-DesiredAcl $script:protectedRoot $true
        $cursor = $parent
        while (-not [string]::Equals($cursor, $script:protectedRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
            Assert-DesiredAcl $cursor $true
            $cursor = [System.IO.Path]::GetDirectoryName($cursor)
            if ($null -eq $cursor -or -not (Test-PathWithinOrEqualRoot $cursor $script:protectedRoot)) {
                throw 'Destination ancestor escaped the protected root during ACL validation.'
            }
        }
    }

    $script:phase = 'staging creation'
    New-FixtureStagingDirectory $script:staging
    Assert-DesiredAcl $script:staging $true
    Write-Log 'STAGING_CREATE=PASS; ACL_PROTECTED_AT_CREATION=PASS'

    $script:phase = 'robocopy'
    if ($script:TestFault -eq 'SourceChangedAfterPreflight') {
        $mutated = Get-ChildItem -LiteralPath $script:source -File -Recurse | Select-Object -First 1
        if ($null -eq $mutated) { throw 'Fault injection requires at least one fixture source file.' }
        $bytes = [System.IO.File]::ReadAllBytes($mutated.FullName)
        if ($bytes.Length -eq 0) { $bytes = @(1) } else { $bytes[0] = $bytes[0] -bxor 1 }
        [System.IO.File]::WriteAllBytes($mutated.FullName,$bytes)
        Write-Log 'FIXTURE_FAULT=SOURCE_CHANGED_AFTER_PREFLIGHT (synthetic fixture only)'
    }
    if ($script:TestFault -eq 'RobocopyFailure') {
        $robocopyCode = 8
    } else {
        & robocopy.exe $script:source $script:staging /E /COPY:DAT /DCOPY:DAT /R:0 /W:0 /XJ 2>&1 |
            ForEach-Object {
                $line = [string]$_
                $script:logWriter.WriteLine(('ROBOCOPY ' + $line))
                $script:logWriter.Flush()
                Write-Output $line
            }
        $robocopyCode = $LASTEXITCODE
    }
    Write-Log "ROBOCOPY_EXIT=$robocopyCode"
    if ($robocopyCode -lt 0 -or $robocopyCode -ge 8) {
        $script:exitCode = 20
        throw 'Robocopy reported a failure; staging data is preserved.'
    }
    if ($script:TestFault -eq 'InterruptedCopy') {
        $faultFile = Get-ChildItem -LiteralPath $script:staging -File -Recurse | Select-Object -First 1
        if ($null -eq $faultFile) { throw 'Fault injection requires at least one fixture file.' }
        [System.IO.File]::Delete($faultFile.FullName)
    }
    if ($script:TestFault -eq 'AclEscalation') {
        $faultFile = Get-ChildItem -LiteralPath $script:staging -File -Recurse | Select-Object -First 1
        if ($null -eq $faultFile) { throw 'Fault injection requires at least one fixture file.' }
        $acl = Get-Acl -LiteralPath $faultFile.FullName
        $acl.AddAccessRule([System.Security.AccessControl.FileSystemAccessRule]::new(
            $script:devSid, [System.Security.AccessControl.FileSystemRights]::Modify,
            [System.Security.AccessControl.AccessControlType]::Allow))
        Set-Acl -LiteralPath $faultFile.FullName -AclObject $acl
    }
    $script:phase = 'staging integrity verification'
    Assert-NoTreeReparsePoints $script:staging
    Invoke-InventoryCheck $script:staging
    Write-Log 'STAGING_INVENTORY_VERIFICATION=PASS'
    Invoke-InventoryCheck $script:source
    Write-Log 'SOURCE_POSTCOPY_INVENTORY_VERIFICATION=PASS'

    $script:phase = 'owner and DACL application'
    $entries = Get-TreeEntries $script:staging
    foreach ($entry in $entries) {
        Set-DesiredAcl $entry.FullName $entry.PSIsContainer
    }
    if ($script:FixtureMode -and $script:TestFault -eq 'OwnerMismatch') {
        $faultFile=Get-ChildItem -LiteralPath $script:staging -File -Recurse | Select-Object -First 1
        if($null -eq $faultFile){throw 'Owner mismatch fault injection requires a fixture file.'}
        $acl=Get-Acl -LiteralPath $faultFile.FullName
        $acl.SetOwner($script:systemSid)
        Set-Acl -LiteralPath $faultFile.FullName -AclObject $acl
    }
    if ($script:FixtureMode -and $script:TestFault -eq 'AclEscalation') {
        # Escalation injection occurs after applying the intended ACL and is rejected below.
        $faultFile = Get-ChildItem -LiteralPath $script:staging -File -Recurse | Select-Object -First 1
        $acl = Get-Acl -LiteralPath $faultFile.FullName
        $acl.AddAccessRule([System.Security.AccessControl.FileSystemAccessRule]::new(
            $script:devSid, [System.Security.AccessControl.FileSystemRights]::Modify,
            [System.Security.AccessControl.AccessControlType]::Allow))
        Set-Acl -LiteralPath $faultFile.FullName -AclObject $acl
    }
    foreach ($entry in (Get-TreeEntries $script:staging)) { Assert-DesiredAcl $entry.FullName $entry.PSIsContainer }
    Invoke-InventoryCheck $script:staging
    Write-Log 'STAGING_OWNER_DACL_AND_POSTACL_HASH_VERIFICATION=PASS'

    $script:phase = 'publication'
    if ($script:TestFault -eq 'DestinationRace') {
        New-Item -ItemType Directory -Path $script:destination -ErrorAction Stop | Out-Null
        Set-Content -LiteralPath (Join-Path $script:destination 'collision-sentinel.txt') -Value 'preserve-me' -NoNewline
    }
    if ($script:TestFault -eq 'PublicationFailure') { throw 'Injected publication failure; staging is preserved.' }
    if (Test-Path -LiteralPath $script:destination) { throw 'Destination appeared immediately before publication; no replacement attempted.' }

    # Persist a recovery receipt before publication. A process failure after
    # the rename still leaves a receipt that can identify the published tree.
    $receipt = [ordered]@{
        schema_version = 1; status = 'PENDING_PUBLICATION'; operation_id = $script:operationId
        source = $script:source; destination = $script:destination; inventory_path = $script:inventory
        inventory_sha256 = (Get-FileHash -LiteralPath $script:inventory -Algorithm SHA256).Hash.ToLowerInvariant()
        file_count = [int]$inventoryData.file_count; logical_bytes = $logicalBytes
        owner_sid = $script:ownerSid.Value; developer_sid = $script:devSid.Value
        created_utc = [DateTime]::UtcNow.ToString('o'); rollback_policy = 'QuarantineOnly; no deletion'
    }
    $receiptJson = $receipt | ConvertTo-Json -Depth 5
    $stream = [System.IO.File]::Open($script:pendingReceipt, [System.IO.FileMode]::CreateNew,
        [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
    try { $bytes = [System.Text.UTF8Encoding]::new($false).GetBytes($receiptJson + "`n"); $stream.Write($bytes,0,$bytes.Length); $stream.Flush($true) }
    finally { $stream.Dispose() }
    if (-not [PS09CopyNative]::MoveFileExW($script:staging, $script:destination, 8)) {
        $errorCode = [System.Runtime.InteropServices.Marshal]::GetLastWin32Error()
        throw "Atomic no-replace publication failed (Win32=$errorCode); staging is preserved."
    }
    Write-Log 'ATOMIC_NO_REPLACE_PUBLICATION=PASS'
    $script:phase = 'receipt finalization'
    $receipt.status = 'PUBLISHED'
    $receipt.published_utc = [DateTime]::UtcNow.ToString('o')
    $receiptJson = $receipt | ConvertTo-Json -Depth 5
    $stream = [System.IO.File]::Open($script:pendingReceipt, [System.IO.FileMode]::Open,
        [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
    try {
        $stream.SetLength(0)
        $bytes = [System.Text.UTF8Encoding]::new($false).GetBytes($receiptJson + "`n")
        $stream.Write($bytes,0,$bytes.Length); $stream.Flush($true)
    } finally { $stream.Dispose() }
    if (-not [PS09CopyNative]::MoveFileExW($script:pendingReceipt, $script:receiptPath, 8)) {
        $errorCode = [System.Runtime.InteropServices.Marshal]::GetLastWin32Error()
        throw "Receipt publication failed after dataset publication (Win32=$errorCode); pending receipt is preserved."
    }
    $script:exitCode = 0
    Write-Log "COPY_RESULT=PASS RECEIPT=$($script:receiptPath)"
    exit 0
} catch {
    if ($script:exitCode -eq 10 -and $script:phase -in @('robocopy','staging integrity verification')) { $script:exitCode = 20 }
    if ($script:exitCode -eq 10 -and $script:phase -in @('owner and DACL application')) { $script:exitCode = 30 }
    if ($script:exitCode -eq 10 -and $script:phase -in @('destination ancestor preparation','staging creation')) { $script:exitCode = 30 }
    if ($script:exitCode -eq 10 -and $script:phase -in @('publication','receipt finalization')) { $script:exitCode = 40 }
    Write-Log "COPY_RESULT=FAIL PHASE=$($script:phase) EXIT=$($script:exitCode) REASON=$($_.Exception.Message) STAGING_PRESERVED=$(Test-Path -LiteralPath $script:staging)"
    Write-Output ("COPY_ERROR=" + $_.Exception.Message)
    if ($null -ne $script:logWriter) { $script:logWriter.Dispose(); $script:logWriter = $null }
    exit $script:exitCode
} finally {
    if ($null -ne $script:logWriter) { $script:logWriter.Dispose() }
    if ($null -ne $script:inventoryGuard) { $script:inventoryGuard.Dispose() }
}
