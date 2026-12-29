# Read-only post-copy verification. Run as the approved non-elevated account.
# This verifies the protected tree and never writes to the dataset.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$ReceiptPath,
    [Parameter(Mandatory=$true)][string]$ProtectedRoot,
    [Parameter(Mandatory=$true)][string]$DestinationPath,
    [Parameter(Mandatory=$true)][string]$InventoryPath
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$adminSid=[Security.Principal.SecurityIdentifier]::new('S-1-5-32-544')
$systemSid=[Security.Principal.SecurityIdentifier]::new('S-1-5-18')
$expectedDevSid='S-1-5-21-2966727441-1787720516-3202596201-1001'
$root=[IO.Path]::GetFullPath($ProtectedRoot).TrimEnd('\')
$destination=[IO.Path]::GetFullPath($DestinationPath).TrimEnd('\')
$receiptFile=[IO.Path]::GetFullPath($ReceiptPath)
$inventory=[IO.Path]::GetFullPath($InventoryPath)
$expectedInventorySha='f649a21f99dc88607379729ed4b5312630014437cf3dbde316fdd2af82084945'

function Assert-NoReparse([string]$Path,[bool]$Tree=$false) {
    $cursor=[IO.Path]::GetFullPath($Path)
    while($cursor.Length -gt 3) {
        if(Test-Path -LiteralPath $cursor){$i=Get-Item -LiteralPath $cursor -Force;if(($i.Attributes -band [IO.FileAttributes]::ReparsePoint)-ne 0){throw "Reparse point rejected: $cursor"}}
        $parent=[IO.Path]::GetDirectoryName($cursor);if($parent -eq $cursor){break};$cursor=$parent
    }
    if($Tree){foreach($i in @(Get-ChildItem -LiteralPath $Path -Force -Recurse -ErrorAction Stop)){if(($i.Attributes -band [IO.FileAttributes]::ReparsePoint)-ne 0){throw "Tree reparse point rejected: $($i.FullName)"}}}
}
function Assert-ExactAcl([string]$Path,[bool]$Directory,[string]$Owner) {
    $a=Get-Acl -LiteralPath $Path
    if($a.GetOwner([Security.Principal.SecurityIdentifier]).Value -ne $Owner -or -not $a.AreAccessRulesProtected -or -not $a.AreAccessRulesCanonical){throw "Owner/protection/canonical ACL check failed: $Path"}
    $dirFlags=[Security.AccessControl.InheritanceFlags]::ContainerInherit -bor [Security.AccessControl.InheritanceFlags]::ObjectInherit
    $devRights=[int]([Security.AccessControl.FileSystemRights]::ReadAndExecute -bor [Security.AccessControl.FileSystemRights]::Synchronize)
    $rules=@($a.GetAccessRules($true,$true,[Security.Principal.SecurityIdentifier]));if($rules.Count -ne 3){throw "Unexpected ACE count: $Path"}
    $seen=@{}
    foreach($r in $rules){
        $sid=$r.IdentityReference.Value
        $want=if($sid -eq $adminSid.Value -or $sid -eq $systemSid.Value){[int][Security.AccessControl.FileSystemRights]::FullControl}elseif($sid -eq $expectedDevSid){$devRights}else{throw "Unexpected ACL SID: $sid"}
        if($r.AccessControlType -ne [Security.AccessControl.AccessControlType]::Allow -or $r.IsInherited -or [int]$r.FileSystemRights -ne $want -or $r.PropagationFlags -ne [Security.AccessControl.PropagationFlags]::None){throw "Unexpected ACE rights or state: $Path"}
        if($Directory -and $r.InheritanceFlags -ne $dirFlags){throw "Unexpected directory inheritance: $Path"}
        if(-not $Directory -and $r.InheritanceFlags -ne [Security.AccessControl.InheritanceFlags]::None){throw "Unexpected file inheritance: $Path"}
        $seen[$sid]=$true
    }
    if($seen.Count -ne 3){throw "Missing required ACE: $Path"}
}
try {
    if($PSVersionTable.PSVersion.Major -ne 5 -or $PSVersionTable.PSVersion.Minor -ne 1){throw 'Run under Windows PowerShell 5.1.'}
    $current=[Security.Principal.WindowsIdentity]::GetCurrent().User.Value
    if($current -ne $expectedDevSid){throw 'Verification must run as the approved development account.'}
    $principal=[Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
    if($principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)){throw 'Run in a non-elevated Normal PowerShell process.'}
    if($root -ne 'C:\ProgramData\PS09' -or $destination -ne 'C:\ProgramData\PS09\M4\data\songdo' -or
        $inventory -ne [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\reports\m4_standalone\songdo_sha256_inventory.json'))){throw 'Verification paths do not match the approved protected dataset.'}
    if(-not $receiptFile.StartsWith($root+'\',[StringComparison]::OrdinalIgnoreCase)){throw 'Receipt must be beneath protected root.'}
    foreach($p in @($root,$destination,$receiptFile,$inventory)){Assert-NoReparse $p}
    Assert-NoReparse $destination $true
    if((Get-FileHash -LiteralPath $inventory -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedInventorySha){throw 'External inventory hash differs from approved baseline.'}
    $receipt=Get-Content -LiteralPath $receiptFile -Raw -Encoding UTF8|ConvertFrom-Json
    if($receipt.status -ne 'PUBLISHED' -or [IO.Path]::GetFullPath($receipt.destination).TrimEnd('\') -ne $destination -or
        [IO.Path]::GetFullPath($receipt.inventory_path) -ne $inventory -or $receipt.inventory_sha256 -ne $expectedInventorySha -or
        $receipt.owner_sid -ne $adminSid.Value -or $receipt.developer_sid -ne $expectedDevSid){throw 'Receipt binding/status check failed.'}
    Assert-ExactAcl $root $true $adminSid.Value
    foreach($item in @((Get-Item -LiteralPath $destination -Force))+@(Get-ChildItem -LiteralPath $destination -Force -Recurse -ErrorAction Stop)){
        Assert-ExactAcl $item.FullName $item.PSIsContainer $adminSid.Value
    }
    $python=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\.venv\Scripts\python.exe'))
    if(-not (Test-Path -LiteralPath $python -PathType Leaf)){throw 'Project Python executable missing.'}
    $projectRoot=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
    $code='import sys; sys.path.insert(0,sys.argv[3]); from pathlib import Path; from m4_standalone.dataset_safety import verify_dataset_inventory; print(verify_dataset_inventory(Path(sys.argv[1]),Path(sys.argv[2])))'
    & $python -c $code $destination $inventory $projectRoot
    if($LASTEXITCODE -ne 0){throw "Complete dataset SHA-256 verification failed (exit $LASTEXITCODE)."}
    Write-Output 'POST_COPY_VERIFICATION=PASS; MODE=READ_ONLY; INVENTORY=FULL_SHA256; ACL=EXACT; REPARSE_POINTS=NONE'
    exit 0
} catch {
    Write-Output ('POST_COPY_VERIFICATION=FAIL; REASON='+$_.Exception.Message)
    exit 20
}
