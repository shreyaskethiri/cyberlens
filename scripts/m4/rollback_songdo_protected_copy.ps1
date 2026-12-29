# Quarantine-only rollback for a published M4 Songdo copy. This never deletes data.
# Windows PowerShell 5.1 only. Production paths are pinned; fixture mode is TEMP-only.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$ReceiptPath,
    [Parameter(Mandatory=$true)][string]$ProtectedRoot,
    [Parameter(Mandatory=$true)][string]$DestinationPath,
    [Parameter(Mandatory=$true)][string]$InventoryPath,
    [Parameter(Mandatory=$true)][string]$FixtureRoot,
    [switch]$FixtureMode
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$script:adminSid = [System.Security.Principal.SecurityIdentifier]::new('S-1-5-32-544')
$script:systemSid = [System.Security.Principal.SecurityIdentifier]::new('S-1-5-18')
$script:devSid = if ($FixtureMode) { [System.Security.Principal.WindowsIdentity]::GetCurrent().User } else {
    ([System.Security.Principal.NTAccount]::new('BR14\BDethan')).Translate([System.Security.Principal.SecurityIdentifier])
}
# Published datasets and their receipts use the approved Administrators owner
# policy in both production and fixture mode. Fixture mode changes only the
# permitted paths and developer ACE identity, not the owner policy.
$script:ownerSid = $script:adminSid
$root = [System.IO.Path]::GetFullPath($ProtectedRoot).TrimEnd('\')
$destination = [System.IO.Path]::GetFullPath($DestinationPath).TrimEnd('\')
$receiptFile = [System.IO.Path]::GetFullPath($ReceiptPath)
$inventory = [System.IO.Path]::GetFullPath($InventoryPath)
$fixture = [System.IO.Path]::GetFullPath($FixtureRoot).TrimEnd('\')
$quarantine = $destination + '.quarantine-' + [guid]::NewGuid().ToString('N')

function Assert-Under([string]$Path,[string]$Boundary) {
    if (-not $Path.StartsWith($Boundary.TrimEnd('\') + '\',[StringComparison]::OrdinalIgnoreCase)) {
        throw 'A requested path is outside its permitted root.'
    }
}
function Assert-NoReparse([string]$Path,[bool]$IncludeTree=$false) {
    $full=[IO.Path]::GetFullPath($Path); $cursor=$full
    while ($cursor.Length -gt 3) {
        if (Test-Path -LiteralPath $cursor) {
            $item=Get-Item -LiteralPath $cursor -Force
            if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) { throw "Reparse point rejected: $cursor" }
        }
        $parent=[IO.Path]::GetDirectoryName($cursor); if ($parent -eq $cursor) { break }; $cursor=$parent
    }
    if ($IncludeTree) {
        foreach ($item in @(Get-ChildItem -LiteralPath $full -Force -Recurse -ErrorAction Stop)) {
            if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) { throw "Tree reparse point rejected: $($item.FullName)" }
        }
    }
}
function Assert-TreeAcl([string]$Path) {
    $items=@((Get-Item -LiteralPath $Path -Force))+@(Get-ChildItem -LiteralPath $Path -Force -Recurse -ErrorAction Stop)
    $devRights=[int]([Security.AccessControl.FileSystemRights]::ReadAndExecute -bor [Security.AccessControl.FileSystemRights]::Synchronize)
    $dirFlags=[Security.AccessControl.InheritanceFlags]::ContainerInherit -bor [Security.AccessControl.InheritanceFlags]::ObjectInherit
    foreach ($item in $items) {
        $acl=Get-Acl -LiteralPath $item.FullName
        if ($acl.GetOwner([Security.Principal.SecurityIdentifier]).Value -ne $script:ownerSid.Value -or -not $acl.AreAccessRulesProtected -or -not $acl.AreAccessRulesCanonical) { throw "Owner/DACL state rejected: $($item.FullName)" }
        $rules=@($acl.GetAccessRules($true,$true,[Security.Principal.SecurityIdentifier]))
        if ($rules.Count -ne 3) { throw "Unexpected ACE count: $($item.FullName)" }
        $seen=@{}
        foreach ($r in $rules) {
            $sid=$r.IdentityReference.Value
            $want=if ($sid -eq $script:adminSid.Value -or $sid -eq $script:systemSid.Value) {[int][Security.AccessControl.FileSystemRights]::FullControl} elseif ($sid -eq $script:devSid.Value) {$devRights} else {throw "Unexpected SID in ACL: $sid"}
            if ($r.AccessControlType -ne [Security.AccessControl.AccessControlType]::Allow -or $r.IsInherited -or [int]$r.FileSystemRights -ne $want) { throw "Unexpected ACE: $($item.FullName)" }
            if ($item.PSIsContainer -and $r.InheritanceFlags -ne $dirFlags) { throw "Unexpected directory inheritance: $($item.FullName)" }
            if (-not $item.PSIsContainer -and ($r.InheritanceFlags -ne [Security.AccessControl.InheritanceFlags]::None -or $r.PropagationFlags -ne [Security.AccessControl.PropagationFlags]::None)) { throw "Unexpected file ACE flags: $($item.FullName)" }
            if ($r.PropagationFlags -ne [Security.AccessControl.PropagationFlags]::None) { throw "Unexpected propagation flags: $($item.FullName)" }
            $seen[$sid]=$true
        }
        if ($seen.Count -ne 3) { throw "Required ACE missing: $($item.FullName)" }
    }
}
function Assert-ProtectedRootAcl([string]$Path) {
    $acl=Get-Acl -LiteralPath $Path
    if ($acl.GetOwner([Security.Principal.SecurityIdentifier]).Value -ne $script:adminSid.Value -or -not $acl.AreAccessRulesProtected -or -not $acl.AreAccessRulesCanonical) { throw 'Protected-root owner or DACL state rejected.' }
    $rules=@($acl.GetAccessRules($true,$true,[Security.Principal.SecurityIdentifier]))
    if ($rules.Count -ne 3) { throw 'Protected-root ACE count rejected.' }
    $devRights=[int]([Security.AccessControl.FileSystemRights]::ReadAndExecute -bor [Security.AccessControl.FileSystemRights]::Synchronize)
    $dirFlags=[Security.AccessControl.InheritanceFlags]::ContainerInherit -bor [Security.AccessControl.InheritanceFlags]::ObjectInherit
    foreach($r in $rules) {
        $sid=$r.IdentityReference.Value
        $want=if($sid -eq $script:adminSid.Value -or $sid -eq $script:systemSid.Value){[int][Security.AccessControl.FileSystemRights]::FullControl}elseif($sid -eq $script:devSid.Value){$devRights}else{throw 'Unexpected protected-root SID.'}
        if($r.AccessControlType -ne [Security.AccessControl.AccessControlType]::Allow -or $r.IsInherited -or [int]$r.FileSystemRights -ne $want -or $r.InheritanceFlags -ne $dirFlags -or $r.PropagationFlags -ne [Security.AccessControl.PropagationFlags]::None){throw 'Protected-root ACE mismatch.'}
    }
}
function Verify-Inventory([string]$Path) {
    $python=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\.venv\Scripts\python.exe'))
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Project Python executable missing.' }
    $projectRoot=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
    $code='import sys; sys.path.insert(0,sys.argv[3]); from pathlib import Path; from m4_standalone.dataset_safety import verify_dataset_inventory; print(verify_dataset_inventory(Path(sys.argv[1]),Path(sys.argv[2])))'
    & $python -c $code $Path $inventory $projectRoot
    if ($LASTEXITCODE -ne 0) { throw "Inventory check failed (exit $LASTEXITCODE)." }
}

try {
    if ($PSVersionTable.PSVersion.Major -ne 5 -or $PSVersionTable.PSVersion.Minor -ne 1) { throw 'Run under Windows PowerShell 5.1.' }
    if ($FixtureMode) {
        $temp=[IO.Path]::GetFullPath($env:TEMP).TrimEnd('\')
        foreach ($p in @($root,$destination,$receiptFile,$inventory,$fixture,$quarantine)) { Assert-Under $p $temp }
        Assert-Under $destination $fixture
    } else {
        $expectedRoot='C:\ProgramData\PS09'
        $expectedDestination='C:\ProgramData\PS09\M4\data\songdo'
        $expectedInventory=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\reports\m4_standalone\songdo_sha256_inventory.json'))
        if ($root -ne $expectedRoot -or $destination -ne $expectedDestination -or $inventory -ne $expectedInventory -or $fixture -ne $root) { throw 'Production rollback paths are pinned; overrides refused.' }
        if ([IO.Path]::GetDirectoryName($receiptFile) -ne $root -or (Split-Path -Leaf $receiptFile) -notmatch '^songdo-copy-[0-9a-f]{32}\.(receipt|pending)\.json$') { throw 'Production receipt path must be a runner-generated receipt under the protected root.' }
        $principal=[Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
        if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'Production rollback requires elevated Administrator PowerShell.' }
    }
    if (-not $destination.StartsWith($root+'\',[StringComparison]::OrdinalIgnoreCase)) { throw 'Destination must be under protected root.' }
    foreach ($p in @($root,$destination,$receiptFile,$inventory)) { Assert-NoReparse $p }
    if (-not (Test-Path -LiteralPath $destination -PathType Container) -or -not (Test-Path -LiteralPath $receiptFile -PathType Leaf)) { throw 'Published destination or receipt is missing.' }
    if (-not $FixtureMode) { Assert-ProtectedRootAcl $root }
    Assert-NoReparse $destination $true
    $receipt=Get-Content -LiteralPath $receiptFile -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($receipt.schema_version -ne 1 -or $receipt.status -notin @('PUBLISHED','READY_TO_PUBLISH','PENDING_PUBLICATION') -or
        [IO.Path]::GetFullPath($receipt.destination).TrimEnd('\') -ne $destination -or
        [IO.Path]::GetFullPath($receipt.inventory_path) -ne $inventory -or
        $receipt.inventory_sha256 -ne (Get-FileHash -LiteralPath $inventory -Algorithm SHA256).Hash.ToLowerInvariant() -or
        $receipt.owner_sid -ne $script:ownerSid.Value -or $receipt.developer_sid -ne $script:devSid.Value) { throw 'Receipt identity or inventory binding rejected.' }
    Verify-Inventory $destination
    Assert-TreeAcl $destination
    if (Test-Path -LiteralPath $quarantine) { throw 'Quarantine collision; no move attempted.' }
    if (-not ('PS09CopyNative' -as [type])) {
        Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class PS09CopyNative {
 [DllImport("kernel32.dll",EntryPoint="MoveFileExW",CharSet=CharSet.Unicode,ExactSpelling=true,SetLastError=true)]
 public static extern bool MoveFileExW(string existingName,string newName,int flags);
}
'@
    }
    if (-not [PS09CopyNative]::MoveFileExW($destination,$quarantine,8)) { $code=[Runtime.InteropServices.Marshal]::GetLastWin32Error(); throw "Quarantine rename failed (Win32=$code)." }
    Write-Output "ROLLBACK=PASS; MODE=QUARANTINE_ONLY; PATH=$quarantine; NO_DATA_DELETED=TRUE"
    exit 0
} catch {
    Write-Output ("ROLLBACK=FAIL; REASON=" + $_.Exception.Message)
    exit 20
}
