# Disposable Windows PowerShell 5.1 integration harness for the protected-copy
# and quarantine-only rollback scripts. Every fixture is retained under TEMP.
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$psExe=Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe'
$python=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\.venv\Scripts\python.exe'))
$copyScript=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\scripts\m4\copy_songdo_protected.ps1'))
$rollbackScript=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\scripts\m4\rollback_songdo_protected_copy.ps1'))
$runRoot=Join-Path $env:TEMP ('ps09-songdo-copy-fixtures-' + [guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($runRoot)
$script:passed=0; $script:failed=0; $script:skipped=0; $script:blocked=0
$script:childResults=@()

function Record([string]$Name,[bool]$Ok,[string]$Detail='') {
    if ($Ok) { $script:passed++; Write-Output "PASS $Name $Detail" }
    else { $script:failed++; Write-Output "FAIL $Name $Detail" }
}
function Block([string]$Name,[string]$Reason) { $script:blocked++; Write-Output "BLOCKED $Name $Reason" }
function Test-AclWriteReadbackCapability {
    $path=Join-Path $runRoot 'acl-capability-probe'
    [void][IO.Directory]::CreateDirectory($path)
    $admin=[Security.Principal.SecurityIdentifier]::new('S-1-5-32-544')
    $system=[Security.Principal.SecurityIdentifier]::new('S-1-5-18')
    $dev=[Security.Principal.WindowsIdentity]::GetCurrent().User
    $dirFlags=[Security.AccessControl.InheritanceFlags]::ContainerInherit -bor [Security.AccessControl.InheritanceFlags]::ObjectInherit
    $acl=[Security.AccessControl.DirectorySecurity]::new();$acl.SetAccessRuleProtection($true,$false);$acl.SetOwner($admin)
    foreach($sid in @($admin,$system)){$acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new($sid,[Security.AccessControl.FileSystemRights]::FullControl,$dirFlags,[Security.AccessControl.PropagationFlags]::None,[Security.AccessControl.AccessControlType]::Allow))}
    $devRights=[Security.AccessControl.FileSystemRights]::ReadAndExecute -bor [Security.AccessControl.FileSystemRights]::Synchronize
    $acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new($dev,$devRights,$dirFlags,[Security.AccessControl.PropagationFlags]::None,[Security.AccessControl.AccessControlType]::Allow))
    $raw=[Security.AccessControl.RawSecurityDescriptor]::new($acl.GetSecurityDescriptorBinaryForm(),0)
    $ownerBytes=[byte[]]::new($raw.Owner.BinaryLength);$raw.Owner.GetBinaryForm($ownerBytes,0)
    $daclBytes=[byte[]]::new($raw.DiscretionaryAcl.BinaryLength);$raw.DiscretionaryAcl.GetBinaryForm($daclBytes,0)
    if(-not ('PS09CopyAclCapabilityNative' -as [type])){
        Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class PS09CopyAclCapabilityNative {
 [DllImport("advapi32.dll",EntryPoint="SetNamedSecurityInfoW",CharSet=CharSet.Unicode,ExactSpelling=true)] private static extern uint SetNamedSecurityInfoNative(string name,int type,uint flags,IntPtr owner,IntPtr group,IntPtr dacl,IntPtr sacl);
 public static uint SetAcl(string name,uint flags,byte[] owner,byte[] dacl){
  GCHandle oh=GCHandle.Alloc(owner,GCHandleType.Pinned); GCHandle dh=GCHandle.Alloc(dacl,GCHandleType.Pinned);
  try{return SetNamedSecurityInfoNative(name,1,flags,oh.AddrOfPinnedObject(),IntPtr.Zero,dh.AddrOfPinnedObject(),IntPtr.Zero);}
  finally{if(dh.IsAllocated)dh.Free();if(oh.IsAllocated)oh.Free();}
 }
}
'@
    }
    $flags=[uint32]::Parse('80000005',[Globalization.NumberStyles]::HexNumber)
    try{$nativeResult=[PS09CopyAclCapabilityNative]::SetAcl($path,$flags,$ownerBytes,$daclBytes)}catch{return [pscustomobject]@{Supported=$false;Reason=('Native ACL application raised: '+$_.Exception.Message)}}
    if($nativeResult -ne 0){return [pscustomobject]@{Supported=$false;Reason="SetNamedSecurityInfoW returned $nativeResult"}}
    try{$readback=Get-Acl -LiteralPath $path}catch{return [pscustomobject]@{Supported=$false;Reason=('ACL readback raised: '+$_.Exception.Message)}}
    $rules=@($readback.GetAccessRules($true,$true,[Security.Principal.SecurityIdentifier]))
    $expected=@{};$expected[$admin.Value]=[int][Security.AccessControl.FileSystemRights]::FullControl;$expected[$system.Value]=[int][Security.AccessControl.FileSystemRights]::FullControl;$expected[$dev.Value]=[int]$devRights
    $supported=($readback.GetOwner([Security.Principal.SecurityIdentifier]).Value -eq $admin.Value -and $readback.AreAccessRulesProtected -and $readback.AreAccessRulesCanonical -and $rules.Count -eq 3)
    foreach($rule in $rules){$sid=$rule.IdentityReference.Value;if(-not $expected.ContainsKey($sid) -or $rule.AccessControlType -ne [Security.AccessControl.AccessControlType]::Allow -or $rule.IsInherited -or [int]$rule.FileSystemRights -ne $expected[$sid] -or $rule.InheritanceFlags -ne $dirFlags -or $rule.PropagationFlags -ne [Security.AccessControl.PropagationFlags]::None){$supported=$false;break};[void]$expected.Remove($sid)}
    if($expected.Count -ne 0){$supported=$false}
    if(-not $supported){return [pscustomobject]@{Supported=$false;Reason="Disposable capability readback mismatch; protected=$($readback.AreAccessRulesProtected), owner=$($readback.GetOwner([Security.Principal.SecurityIdentifier]).Value), ACEs=$($rules.Count)"}}
    return [pscustomobject]@{Supported=$true;Reason='Disposable native owner/protected-DACL/ACE readback passed'}
}
function Invoke-ChildPS([string[]]$ChildArgs,[string]$Directory,[string]$Label) {
    $stdout=Join-Path $Directory ($Label+'.stdout.log'); $stderr=Join-Path $Directory ($Label+'.stderr.log')
    $line=($ChildArgs | ForEach-Object { '"'+($_ -replace '"','\"')+'"' }) -join ' '
    $proc=Start-Process -FilePath $psExe -ArgumentList $line -WorkingDirectory $PSScriptRoot -Wait -PassThru -NoNewWindow -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    return [pscustomobject]@{Code=$proc.ExitCode;Output=((Get-Content -LiteralPath $stdout -Raw -ErrorAction SilentlyContinue)+'`n'+(Get-Content -LiteralPath $stderr -Raw -ErrorAction SilentlyContinue))}
}
function New-Case([string]$Name) {
    $case=Join-Path $runRoot $Name
    $src=Join-Path $case 'source'; $root=Join-Path $case 'protected'; $inv=Join-Path $case 'inventory.json'
    [void][IO.Directory]::CreateDirectory($src); [void][IO.Directory]::CreateDirectory($root)
    [void][IO.Directory]::CreateDirectory((Join-Path $src 'nested'))
    [IO.File]::WriteAllText((Join-Path $src 'nested\frame-a.bin'),'synthetic-fixture-alpha')
    [IO.File]::WriteAllText((Join-Path $src 'frame-b.txt'),'synthetic fixture beta')
    $code='import sys; from pathlib import Path; from m4_standalone.dataset_safety import create_dataset_inventory; create_dataset_inventory(Path(sys.argv[1]),Path(sys.argv[2]))'
    & $python -c $code $src $inv
    if ($LASTEXITCODE -ne 0) { throw "Fixture inventory create failed: $Name" }
    return [pscustomobject]@{Name=$Name;Case=$case;Source=$src;Root=$root;Inventory=$inv;Destination=(Join-Path $root 'M4\data\songdo')}
}
function Invoke-Copy($Case,[string]$Fault='None',[string]$OperationId=([guid]::NewGuid().ToString('N')),[bool]$ExpectSuccess=$false) {
    $args=@('-NoProfile','-ExecutionPolicy','Bypass','-File',$copyScript,
        '-SourceRoot',$Case.Source,'-InventoryPath',$Case.Inventory,'-ProtectedRoot',$Case.Root,
        '-DestinationPath',$Case.Destination,'-FixtureRoot',$Case.Case,'-FixtureMode','-FixtureOperationId',$OperationId,'-TestFault',$Fault)
    $child=Invoke-ChildPS $args $Case.Case ('copy-' + $OperationId)
    $code=$child.Code
    $script:childResults += [pscustomobject]@{Name=$Case.Name;Fault=$Fault;ExitCode=$code;LogBase=(Join-Path $Case.Case ('copy-' + $OperationId))}
    return [pscustomobject]@{Code=$code;Output=$child.Output;OperationId=$OperationId}
}
function Verify-NoPublish($Case,[string]$Name,[int]$ExpectedCode,[string]$Fault='None',[string]$ExpectedPattern='') {
    $r=Invoke-Copy $Case $Fault
    $exists=Test-Path -LiteralPath $Case.Destination
    $reasonMatched=(-not $ExpectedPattern -or $r.Output -match $ExpectedPattern)
    Record $Name ($r.Code -eq $ExpectedCode -and -not $exists -and $reasonMatched) "exit=$($r.Code) destination_absent=$(-not $exists) expected_reason=$reasonMatched"
}
function Make-ExpectedBaseline($Case) {
    $code='import sys; from pathlib import Path; from m4_standalone.dataset_safety import verify_dataset_inventory; verify_dataset_inventory(Path(sys.argv[1]),Path(sys.argv[2]))'
    & $python -c $code $Case.Source $Case.Inventory
    if ($LASTEXITCODE -ne 0) { throw 'Fixture baseline failed verification.' }
}

function Test-ProductionPathContainmentRegression {
    $tokens=$null; $parseErrors=$null
    $ast=[System.Management.Automation.Language.Parser]::ParseFile($copyScript,[ref]$tokens,[ref]$parseErrors)
    if($parseErrors.Count){throw 'Copy runner failed to parse for containment regression.'}
    $definition=$ast.Find({param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Test-PathWithinOrEqualRoot'},$true)
    if($null -eq $definition){throw 'Production path containment helper was not found.'}
    . ([scriptblock]::Create($definition.Extent.Text))
    $cases=@(
        [pscustomobject]@{Path='C:\ProgramData\PS09';Expected=$true;Name='exact trusted root'},
        [pscustomobject]@{Path='C:\ProgramData\PS09\M4';Expected=$true;Name='nested ancestor'},
        [pscustomobject]@{Path='c:\programdata\ps09\M4\data\';Expected=$true;Name='case and trailing separator'},
        [pscustomobject]@{Path='C:\ProgramData\PS090\M4';Expected=$false;Name='sibling prefix'},
        [pscustomobject]@{Path='C:\ProgramData\PS09-escape\M4';Expected=$false;Name='similarly named sibling'},
        [pscustomobject]@{Path='C:\ProgramData\Outside\M4';Expected=$false;Name='outside root'},
        [pscustomobject]@{Path='C:\ProgramData\PS09\..\PS090\M4';Expected=$false;Name='dot-segment escape'}
    )
    $all=$true
    foreach($case in $cases){$actual=Test-PathWithinOrEqualRoot $case.Path 'C:\ProgramData\PS09';if($actual -ne $case.Expected){$all=$false;Write-Output "FAIL containment $($case.Name) expected=$($case.Expected) actual=$actual"}}
    Record 'production_destination_ancestor_containment' $all 'root and valid nested ancestors accepted; prefix/sibling/traversal escapes rejected'
}

try {
    Test-ProductionPathContainmentRegression
    $identity=[Security.Principal.WindowsIdentity]::GetCurrent()
    $principal=[Security.Principal.WindowsPrincipal]::new($identity)
    if ($principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        Write-Output 'BLOCKED non_elevated_access_tests=process token is elevated'
        $script:skipped++
    }

    # Prove that this host can set/read back the required OS ACL before
    # classifying a later runner assertion as a code failure or an environment block.
    $aclCapability=Test-AclWriteReadbackCapability
    if($aclCapability.Supported){Record 'acl_write_readback_capability' $true $aclCapability.Reason}
    else{Block 'acl_write_readback_capability' $aclCapability.Reason}

    # Success, exact hashes and non-elevated read/write/rename/delete behavior.
    $ok=New-Case 'success'
    $success=Invoke-Copy $ok
    $successReady=($success.Code -eq 0 -and (Test-Path -LiteralPath $ok.Destination))
    if ($successReady) {
        Record 'successful_copy_publication' $true "exit=$($success.Code)"
        $code='import sys; from pathlib import Path; from m4_standalone.dataset_safety import verify_dataset_inventory; print(verify_dataset_inventory(Path(sys.argv[1]),Path(sys.argv[2])))'
        & $python -c $code $ok.Destination $ok.Inventory
        Record 'published_file_set_size_sha256' ($LASTEXITCODE -eq 0) "exit=$LASTEXITCODE"
    } elseif (-not $aclCapability.Supported) {
        Block 'successful_copy_and_acl_publication' 'The independent disposable OS ACL capability probe did not pass; runner correctly failed closed.'
    } else {
        Record 'successful_copy_publication' $false "exit=$($success.Code)"
        Write-Output ("COPY_DIAGNOSTIC=" + $success.Output)
    }
    if ($successReady -and -not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        $readPath=Join-Path $ok.Destination 'frame-b.txt'; $readOk=(Get-Content -LiteralPath $readPath -Raw) -eq 'synthetic fixture beta'
        $writeDenied=$false; try {[IO.File]::AppendAllText($readPath,'!')} catch {$writeDenied=$true}
        $renameDenied=$false; $rename=Join-Path $ok.Destination 'renamed.txt'; try {Move-Item -LiteralPath $readPath -Destination $rename -ErrorAction Stop} catch {$renameDenied=$true}
        $deleteDenied=$false; try {Remove-Item -LiteralPath $readPath -Force -ErrorAction Stop} catch {$deleteDenied=$true}
        $stillThere=(Test-Path -LiteralPath $readPath) -and -not (Test-Path -LiteralPath $rename)
        Record 'non_elevated_read_allowed' $readOk
        Record 'non_elevated_write_rename_delete_denied' ($writeDenied -and $renameDenied -and $deleteDenied -and $stillThere) "write=$writeDenied rename=$renameDenied delete=$deleteDenied"
    }

    # Existing final target must remain unchanged.
    $c=New-Case 'existing-final'; [void][IO.Directory]::CreateDirectory($c.Destination); [IO.File]::WriteAllText((Join-Path $c.Destination 'sentinel.txt'),'keep')
    $r=Invoke-Copy $c; Record 'existing_destination_preserved' ($r.Code -eq 10 -and (Get-Content (Join-Path $c.Destination 'sentinel.txt') -Raw) -eq 'keep') "exit=$($r.Code)"

    # Existing deterministic staging path is rejected before copy.
    $c=New-Case 'existing-stage'; $id=[guid]::NewGuid().ToString('N'); $stage=$c.Destination+'.staging-'+$id
    [void][IO.Directory]::CreateDirectory($stage); [IO.File]::WriteAllText((Join-Path $stage 'sentinel.txt'),'keep')
    $r=Invoke-Copy $c 'None' $id; Record 'existing_staging_preserved' ($r.Code -eq 10 -and (Get-Content (Join-Path $stage 'sentinel.txt') -Raw) -eq 'keep') "exit=$($r.Code)"

    # Exact inventory negative cases.
    $c=New-Case 'missing-file'; Remove-Item -LiteralPath (Join-Path $c.Source 'frame-b.txt'); Verify-NoPublish $c 'missing_file_fails_closed' 10
    $c=New-Case 'extra-file'; [IO.File]::WriteAllText((Join-Path $c.Source 'unexpected.bin'),'extra'); Verify-NoPublish $c 'extra_file_fails_closed' 10
    $c=New-Case 'wrong-digest'; $data=Get-Content -LiteralPath $c.Inventory -Raw | ConvertFrom-Json; $data.files[0].sha256=('0'*64); [IO.File]::WriteAllText($c.Inventory,($data | ConvertTo-Json -Depth 8),[Text.UTF8Encoding]::new($false)); Verify-NoPublish $c 'incorrect_sha256_fails_closed' 10
    $c=New-Case 'source-changed'; $sourceMutationPath=Join-Path $c.Source 'frame-b.txt'; $originalSourceBytes=[IO.File]::ReadAllBytes($sourceMutationPath); $before=Get-FileHash -LiteralPath $sourceMutationPath -Algorithm SHA256; $r=Invoke-Copy $c 'SourceChangedAfterPreflight'
    # This named injector intentionally mutates only this disposable fixture to model a racing writer.
    [IO.File]::WriteAllBytes($sourceMutationPath,$originalSourceBytes); $after=Get-FileHash -LiteralPath $sourceMutationPath -Algorithm SHA256
    if ($r.Output -match 'FIXTURE_FAULT=SOURCE_CHANGED_AFTER_PREFLIGHT') {
        Record 'source_mutation_race_rejected_without_publication' ($r.Code -eq 20 -and $r.Output -match 'Full SHA-256 inventory verification failed' -and -not (Test-Path $c.Destination) -and $before.Hash -eq $after.Hash) "exit=$($r.Code); expected_reason=$($r.Output -match 'Full SHA-256 inventory verification failed'); injected source restored=$($before.Hash -eq $after.Hash)"
    } else { Block 'source_mutation_race_rejected_without_publication' 'ACL gate prevented execution from reaching the copy phase.' }

    # Reparse point and ACL escalation cases.
    $c=New-Case 'junction'; $outside=Join-Path $c.Case 'outside'; [void][IO.Directory]::CreateDirectory($outside)
    $junction=Join-Path $c.Source 'junction_to_outside'; & $env:WINDIR\System32\cmd.exe /c "mklink /J `"$junction`" `"$outside`"" | Out-Null
    if (Test-Path -LiteralPath $junction) { Verify-NoPublish $c 'junction_rejected' 10 } else { $script:skipped++; Write-Output 'SKIP junction_rejected=fixture junction creation unavailable' }
    if ($successReady) {
        $c=New-Case 'owner-mismatch'; Verify-NoPublish $c 'incorrect_owner_rejected' 30 'OwnerMismatch' 'Owner/DACL protection/canonical-order check failed'
        $c=New-Case 'acl-escalation'; Verify-NoPublish $c 'acl_escalation_rejected' 30 'AclEscalation' 'Unexpected ACE in protected dataset'
        $c=New-Case 'interrupted'; Verify-NoPublish $c 'interrupted_copy_preserved_unpublished' 20 'InterruptedCopy' 'Full SHA-256 inventory verification failed'
        $c=New-Case 'robocopy-failure'; Verify-NoPublish $c 'robocopy_failure_preserved_unpublished' 20 'RobocopyFailure' 'Robocopy reported a failure'
        $c=New-Case 'publish-failure'; Verify-NoPublish $c 'publication_failure_preserved_unpublished' 40 'PublicationFailure' 'Injected publication failure'
        $c=New-Case 'destination-race'; $r=Invoke-Copy $c 'DestinationRace'; $sentinel=Join-Path $c.Destination 'collision-sentinel.txt'
        Record 'destination_collision_does_not_overwrite' ($r.Code -eq 40 -and $r.Output -match 'Destination appeared immediately before publication' -and (Test-Path $sentinel) -and (Get-Content $sentinel -Raw) -eq 'preserve-me') "exit=$($r.Code)"
    } elseif (-not $aclCapability.Supported) {
        foreach($name in @('incorrect_owner_rejected','acl_escalation_rejected','interrupted_copy','robocopy_failure','publication_failure','destination_race','successful_rollback','rollback_refusal','non_elevated_access')) { Block $name 'requires successful copy and ACL enforcement first' }
    } else {
        foreach($name in @('incorrect_owner_rejected','acl_escalation_rejected','interrupted_copy','robocopy_failure','publication_failure','destination_race','successful_rollback','rollback_refusal','non_elevated_access')) { Block $name 'successful-copy implementation failed before these dependent cases could run' }
    }

    # Exercise native atomic no-replace independently: both source and preexisting target survive.
    $nativeSource=Join-Path $runRoot 'native-source'; $nativeTarget=Join-Path $runRoot 'native-target'
    [void][IO.Directory]::CreateDirectory($nativeSource); [void][IO.Directory]::CreateDirectory($nativeTarget)
    [IO.File]::WriteAllText((Join-Path $nativeSource 'x'),'source'); [IO.File]::WriteAllText((Join-Path $nativeTarget 'keep'),'target')
    Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class PS09MoveNoReplaceTest { [DllImport("kernel32.dll",EntryPoint="MoveFileExW",CharSet=CharSet.Unicode,ExactSpelling=true,SetLastError=true)] public static extern bool MoveFileExW(string a,string b,int f); }
'@
    $moved=[PS09MoveNoReplaceTest]::MoveFileExW($nativeSource,$nativeTarget,8)
    Record 'native_atomic_no_replace_collision' (-not $moved -and (Test-Path (Join-Path $nativeSource 'x')) -and (Get-Content (Join-Path $nativeTarget 'keep') -Raw) -eq 'target') "win32=$([Runtime.InteropServices.Marshal]::GetLastWin32Error())"

    $atomicSource=Join-Path $runRoot 'native-atomic-source'; $atomicTarget=Join-Path $runRoot 'native-atomic-target'
    [void][IO.Directory]::CreateDirectory($atomicSource); [IO.File]::WriteAllText((Join-Path $atomicSource 'payload.txt'),'atomic-fixture')
    $atomicOk=[PS09MoveNoReplaceTest]::MoveFileExW($atomicSource,$atomicTarget,8)
    Record 'native_atomic_no_replace_publication' ($atomicOk -and -not (Test-Path $atomicSource) -and (Test-Path (Join-Path $atomicTarget 'payload.txt')))

    $rc=New-Case 'robocopy-mechanics'; $rcTarget=Join-Path $rc.Case 'robocopy-output'; [void][IO.Directory]::CreateDirectory($rcTarget)
    & robocopy.exe $rc.Source $rcTarget /E /COPY:DAT /DCOPY:DAT /R:0 /W:0 /XJ | Out-Null; $rcCode=$LASTEXITCODE
    $verifyCode='import sys; from pathlib import Path; from m4_standalone.dataset_safety import verify_dataset_inventory; verify_dataset_inventory(Path(sys.argv[1]),Path(sys.argv[2]))'
    & $python -c $verifyCode $rcTarget $rc.Inventory; $rcVerify=$LASTEXITCODE
    Record 'robocopy_data_only_fixture_copy' ($rcCode -ge 0 -and $rcCode -lt 8 -and $rcVerify -eq 0) "robocopy_exit=$rcCode hash_verification_exit=$rcVerify"

    # Rollback must quarantine verified data, never delete it; refuse altered content.
    if ($successReady) {
        $c=New-Case 'rollback-success'; $r=Invoke-Copy $c
        $receipt=Get-ChildItem -LiteralPath $c.Root -Filter '*.receipt.json' | Select-Object -First 1
        $receiptData=Get-Content -LiteralPath $receipt.FullName -Raw | ConvertFrom-Json
        $expectedOwnerSid='S-1-5-32-544'
        $expectedDeveloperSid=[System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
        $receiptIdentityOk=($receiptData.owner_sid -eq $expectedOwnerSid -and $receiptData.developer_sid -eq $expectedDeveloperSid)
        $rbArgs=@('-NoProfile','-ExecutionPolicy','Bypass','-File',$rollbackScript,'-ReceiptPath',$receipt.FullName,'-ProtectedRoot',$c.Root,'-DestinationPath',$c.Destination,'-InventoryPath',$c.Inventory,'-FixtureRoot',$c.Case,'-FixtureMode')
        $rbResult=Invoke-ChildPS $rbArgs $c.Case 'rollback'; $rbCode=$rbResult.Code; $rbOut=$rbResult.Output; $qPath=([string]$rbOut -split 'PATH=')[-1] -split ';' | Select-Object -First 1
        Record 'rollback_quarantines_without_deletion' ($receiptIdentityOk -and $rbCode -eq 0 -and -not (Test-Path $c.Destination) -and (Test-Path $qPath)) "receipt_identity=$receiptIdentityOk exit=$rbCode quarantine_exists=$(Test-Path $qPath)"
        $c=New-Case 'rollback-refusal'; $r=Invoke-Copy $c; $receipt=Get-ChildItem -LiteralPath $c.Root -Filter '*.receipt.json' | Select-Object -First 1
        [IO.File]::AppendAllText((Join-Path $c.Destination 'frame-b.txt'),'tamper')
        $rbArgs=@('-NoProfile','-ExecutionPolicy','Bypass','-File',$rollbackScript,'-ReceiptPath',$receipt.FullName,'-ProtectedRoot',$c.Root,'-DestinationPath',$c.Destination,'-InventoryPath',$c.Inventory,'-FixtureRoot',$c.Case,'-FixtureMode')
        $rbResult=Invoke-ChildPS $rbArgs $c.Case 'rollback'; $rbCode=$rbResult.Code
        Record 'rollback_refuses_changed_tree' ($rbCode -eq 20 -and (Test-Path $c.Destination)) "exit=$rbCode destination_preserved=$(Test-Path $c.Destination)"
    }

    Write-Output "FIXTURE_ROOT=$runRoot"
    foreach($child in $script:childResults){
        Write-Output ("CHILD_RESULT name={0} fault={1} exit={2} log={3}" -f $child.Name,$child.Fault,$child.ExitCode,$child.LogBase)
        if ($child.ExitCode -ne 0) {
            foreach($suffix in @('.stdout.log','.stderr.log')) { $log=$child.LogBase+$suffix; if(Test-Path -LiteralPath $log){Write-Output ("CHILD_LOG="+$suffix+"`n"+(Get-Content -LiteralPath $log -Raw))} }
        }
    }
    Write-Output "SUMMARY passed=$script:passed failed=$script:failed blocked=$script:blocked skipped=$script:skipped"
    if ($script:failed -gt 0) { exit 1 }
    if ($script:blocked -gt 0) { exit 2 }
    exit 0
} catch {
    Write-Output ("HARNESS_ERROR=" + $_.ToString())
    Write-Output ("HARNESS_POSITION=" + $_.InvocationInfo.PositionMessage)
    Write-Output "FIXTURE_ROOT=$runRoot"
    Write-Output "SUMMARY passed=$script:passed failed=$($script:failed+1) blocked=$script:blocked skipped=$script:skipped"
    exit 1
}
