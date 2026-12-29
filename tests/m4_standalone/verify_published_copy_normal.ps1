# Read-only acceptance check for the published synthetic copy-runner fixture.
# Windows PowerShell 5.1 only. This script never writes or deletes file content.
[CmdletBinding()]
param([Parameter(Mandatory=$true)][string]$FixtureRoot)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$adminSid = 'S-1-5-32-544'
$systemSid = 'S-1-5-18'
$developerSid = 'S-1-5-21-2966727441-1787720516-3202596201-1001'
$devRights = [int]([Security.AccessControl.FileSystemRights]::ReadAndExecute -bor [Security.AccessControl.FileSystemRights]::Synchronize)
$fullRights = [int][Security.AccessControl.FileSystemRights]::FullControl
$directoryFlags = [Security.AccessControl.InheritanceFlags]::ContainerInherit -bor [Security.AccessControl.InheritanceFlags]::ObjectInherit

function Assert-NoReparse([string]$Path, [string]$Boundary) {
    $full = [IO.Path]::GetFullPath($Path)
    $base = [IO.Path]::GetFullPath($Boundary).TrimEnd('\')
    if (-not $full.StartsWith($base + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Path escaped the authorized fixture root.' }
    $cursor = $full
    while ($cursor.Length -gt $base.Length) {
        if (Test-Path -LiteralPath $cursor) {
            $item = Get-Item -LiteralPath $cursor -Force
            if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) { throw 'Reparse point found in fixture path.' }
        }
        $cursor = [IO.Path]::GetDirectoryName($cursor)
    }
}

function Assert-ExactAcl([string]$Path, [bool]$IsDirectory) {
    $acl = Get-Acl -LiteralPath $Path
    if ($acl.GetOwner([Security.Principal.SecurityIdentifier]).Value -ne $adminSid -or
        -not $acl.AreAccessRulesProtected -or -not $acl.AreAccessRulesCanonical) { throw "ACL owner/protection/canonical check failed: $Path" }
    $rules = @($acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier]))
    if ($rules.Count -ne 3) { throw "ACL ACE count check failed: $Path" }
    $seen = @{}
    foreach ($rule in $rules) {
        $sid = $rule.IdentityReference.Value
        if ($sid -eq $adminSid -or $sid -eq $systemSid) { $expectedRights = $fullRights }
        elseif ($sid -eq $developerSid) { $expectedRights = $devRights }
        else { throw "Unexpected ACL SID: $Path" }
        if ($rule.AccessControlType -ne [Security.AccessControl.AccessControlType]::Allow -or
            $rule.IsInherited -or [int]$rule.FileSystemRights -ne $expectedRights -or
            $rule.PropagationFlags -ne [Security.AccessControl.PropagationFlags]::None) { throw "ACL ACE mismatch: $Path" }
        if ($IsDirectory -and $rule.InheritanceFlags -ne $directoryFlags) { throw "Directory inheritance mismatch: $Path" }
        if (-not $IsDirectory -and $rule.InheritanceFlags -ne [Security.AccessControl.InheritanceFlags]::None) { throw "File inheritance mismatch: $Path" }
        $seen[$sid] = $true
    }
    if ($seen.Count -ne 3) { throw "Required ACL principal missing: $Path" }
}

function Get-FileInventorySnapshot([string]$DatasetPath, $Inventory) {
    $base = [IO.Path]::GetFullPath($DatasetPath).TrimEnd('\')
    $expectedNames = @($Inventory.files | ForEach-Object { ([string]$_.path).Replace('\', '/') } | Sort-Object)
    $actualNames = @(Get-ChildItem -LiteralPath $DatasetPath -File -Force -Recurse -ErrorAction Stop | ForEach-Object {
        $_.FullName.Substring($base.Length + 1).Replace('\', '/')
    } | Sort-Object)
    if ($actualNames.Count -ne $expectedNames.Count -or [string]::Join("`n", $actualNames) -cne [string]::Join("`n", $expectedNames)) {
        throw 'Published fixture file set differs from its inventory.'
    }
    $map = @{}
    foreach ($entry in $Inventory.files) {
        $relative = ([string]$entry.path).Replace('/', '\')
        $path = [IO.Path]::GetFullPath((Join-Path $DatasetPath $relative))
        if (-not $path.StartsWith([IO.Path]::GetFullPath($DatasetPath).TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Inventory path escaped dataset.' }
        $item = Get-Item -LiteralPath $path -Force
        $hash = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($item.Length -ne [long]$entry.size_bytes -or $hash -ne [string]$entry.sha256) { throw "Dataset file hash/size mismatch: $relative" }
        $map[$relative] = "$($item.Length):$hash"
    }
    return $map
}

try {
    if ($PSVersionTable.PSVersion.Major -ne 5 -or $PSVersionTable.PSVersion.Minor -ne 1) { throw 'Run in Windows PowerShell 5.1.' }
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = [Security.Principal.WindowsPrincipal]::new($identity)
    if ($identity.User.Value -ne $developerSid) { throw 'Run as BR14\BDethan.' }
    if ($principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'Run in Normal, non-administrator PowerShell.' }

    # Pin to the owner-provided normal-user TEMP location rather than the
    # Codex AppContainer's per-process TEMP override.
    $tempRoot = '%USERPROFILE%\AppData\Local\Temp'
    $caseRoot = [IO.Path]::GetFullPath($FixtureRoot).TrimEnd('\')
    if ((Split-Path -Leaf $caseRoot) -cne 'success') { throw 'Fixture root must be the generated success case.' }
    $runRoot = Split-Path -Parent $caseRoot
    if ((Split-Path -Parent $runRoot).TrimEnd('\') -ine $tempRoot -or
        (Split-Path -Leaf $runRoot) -notmatch '^ps09-songdo-copy-fixtures-[0-9a-f]{32}$') { throw 'Fixture must be a generated direct child of TEMP.' }
    Assert-NoReparse $runRoot $tempRoot

    $protectedRoot = Join-Path $caseRoot 'protected'
    $destination = Join-Path $protectedRoot 'M4\data\songdo'
    $inventoryPath = Join-Path $caseRoot 'inventory.json'
    $receiptFiles = @(Get-ChildItem -LiteralPath $protectedRoot -Filter '*.receipt.json' -File)
    if ($receiptFiles.Count -ne 1) { throw 'Expected exactly one published fixture receipt.' }
    $receiptPath = $receiptFiles[0].FullName
    foreach ($path in @($caseRoot, $protectedRoot, $destination, $inventoryPath, $receiptPath)) { Assert-NoReparse $path $runRoot }

    $inventoryBytesHash = (Get-FileHash -LiteralPath $inventoryPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $inventory = Get-Content -LiteralPath $inventoryPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $receipt = Get-Content -LiteralPath $receiptPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($receipt.schema_version -ne 1 -or $receipt.status -ne 'PUBLISHED' -or
        [IO.Path]::GetFullPath($receipt.destination).TrimEnd('\') -ine [IO.Path]::GetFullPath($destination).TrimEnd('\') -or
        [IO.Path]::GetFullPath($receipt.inventory_path) -ine [IO.Path]::GetFullPath($inventoryPath) -or
        $receipt.inventory_sha256 -ne $inventoryBytesHash -or $receipt.owner_sid -ne $adminSid -or
        $receipt.developer_sid -ne $developerSid -or [int]$receipt.file_count -ne [int]$inventory.file_count) { throw 'Receipt and synthetic fixture binding rejected.' }

    Assert-ExactAcl $destination $true
    $items = @(Get-ChildItem -LiteralPath $destination -Force -Recurse -ErrorAction Stop)
    foreach ($item in $items) {
        if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) { throw 'Reparse point found in published dataset.' }
        Assert-ExactAcl $item.FullName $item.PSIsContainer
    }
    $before = Get-FileInventorySnapshot $destination $inventory
    if ($before.Count -ne [int]$inventory.file_count) { throw 'Published fixture file count mismatch.' }
    $sample = Join-Path $destination 'frame-b.txt'
    if ((Get-Content -LiteralPath $sample -Raw -Encoding UTF8) -cne 'synthetic fixture beta') { throw 'Synthetic read check failed.' }

    # Request write access without writing bytes.
    $writeDenied = $false
    try { $stream = [IO.File]::Open($sample, [IO.FileMode]::Open, [IO.FileAccess]::Write, [IO.FileShare]::Read); $stream.Dispose() }
    catch [UnauthorizedAccessException] { $writeDenied = $true }
    catch [IO.IOException] { if (($_.Exception.HResult -band 0xFFFF) -eq 5) { $writeDenied = $true } else { throw } }
    if (-not $writeDenied) { throw 'Write access was granted; no bytes were written.' }

    # Test rename; if unexpectedly permitted, restore the synthetic filename immediately.
    $renamePath = Join-Path $destination ('frame-b.rename-probe-' + [guid]::NewGuid().ToString('N') + '.txt')
    $renameDenied = $false
    try { [IO.File]::Move($sample, $renamePath) }
    catch [UnauthorizedAccessException] { $renameDenied = $true }
    catch [IO.IOException] { if (($_.Exception.HResult -band 0xFFFF) -eq 5) { $renameDenied = $true } else { throw } }
    if (-not $renameDenied) {
        try { [IO.File]::Move($renamePath, $sample) } catch { throw 'Rename unexpectedly succeeded and restoring the synthetic name failed.' }
        throw 'Rename access was granted; the synthetic filename was restored.'
    }

    # Request DELETE access with CreateFileW but never mark the handle for deletion.
    if (-not ('PS09M4DeleteAccessProbe' -as [type])) {
        Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class PS09M4DeleteAccessProbe {
 [DllImport("kernel32.dll", EntryPoint="CreateFileW", CharSet=CharSet.Unicode, SetLastError=true)]
 public static extern IntPtr CreateFile(string name, uint access, uint share, IntPtr security, uint creation, uint flags, IntPtr template);
 [DllImport("kernel32.dll", SetLastError=true)] public static extern bool CloseHandle(IntPtr handle);
}
'@
    }
    $handle = [PS09M4DeleteAccessProbe]::CreateFile($sample, 0x00010000, 7, [IntPtr]::Zero, 3, 0x80, [IntPtr]::Zero)
    $deleteError = [Runtime.InteropServices.Marshal]::GetLastWin32Error()
    $invalid = ($handle -eq [IntPtr]::new(-1))
    if (-not $invalid) { [void][PS09M4DeleteAccessProbe]::CloseHandle($handle); throw 'DELETE access was granted; no delete was issued.' }
    if ($deleteError -ne 5) { throw "DELETE access probe failed for an unexpected reason (Win32=$deleteError)." }

    $after = Get-FileInventorySnapshot $destination $inventory
    if ($before.Count -ne $after.Count) { throw 'File inventory count changed during access checks.' }
    foreach ($key in $before.Keys) { if (-not $after.ContainsKey($key) -or $before[$key] -ne $after[$key]) { throw "File content/hash changed: $key" } }
    Write-Output ('PUBLISHED_COPY_NORMAL_VERIFY=PASS; USER_SID={0}; READ=ALLOWED; WRITE=DENIED; RENAME=DENIED; DELETE_ACCESS=DENIED; HASHES=UNCHANGED; ACL=EXACT; RECEIPT_BINDING=PASS' -f $identity.User.Value)
    exit 0
} catch {
    Write-Output ('PUBLISHED_COPY_NORMAL_VERIFY=FAIL; REASON=' + $_.Exception.Message)
    exit 20
}
