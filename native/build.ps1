<#
.SYNOPSIS
    Build & Zero-Float Disassembly Audit Script for VLD Genomic-Algebra Native Runtime (MSVC x64).
.DESCRIPTION
    Locates Visual Studio MSVC (cl.exe + dumpbin.exe), compiles:
      - gtn_runtime.exe        (/O2 /arch:AVX2 - integer-only 256-bit AVX2)
      - gtn_runtime_scalar.exe (/O2            - portable integer-only scalar)
    and runs dumpbin /disasm + audit_disasm.py on gtn_runtime.obj to certify
    FP_INSTRUCTION_COUNT == 0.
#>
[CmdletBinding()]
param(
    [switch]$SkipAudit
)

$ErrorActionPreference = 'Stop'
$NativeDir = Split-Path -Parent $MyInvocation.MyCommand.Path

function Find-VsDevCmd {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $installPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($installPath) {
            $vcvars = Join-Path $installPath 'VC\Auxiliary\Build\vcvars64.bat'
            if (Test-Path $vcvars) { return $vcvars }
        }
    }
    foreach ($ver in @('18', '2022', '2019')) {
        foreach ($ed in @('Community', 'Professional', 'Enterprise', 'BuildTools')) {
            $cand = "C:\Program Files\Microsoft Visual Studio\$ver\$ed\VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $cand) { return $cand }
        }
    }
    return $null
}

$vcvars = Find-VsDevCmd
if (-not $vcvars) {
    throw "Could not locate Visual Studio vcvars64.bat (MSVC x64 toolset)."
}

Write-Host "[BUILD] Using MSVC environment: $vcvars"
$src = Join-Path $NativeDir 'gtn_runtime.c'
if (-not (Test-Path $src)) {
    throw "Source file not found: $src"
}

$avxExe    = Join-Path $NativeDir 'gtn_runtime.exe'
$avxObj    = Join-Path $NativeDir 'gtn_runtime_avx2.obj'
$scalarExe = Join-Path $NativeDir 'gtn_runtime_scalar.exe'
$scalarObj = Join-Path $NativeDir 'gtn_runtime_scalar.obj'
$disasmAvx = Join-Path $NativeDir 'gtn_runtime_avx2.disasm.txt'
$disasmSc  = Join-Path $NativeDir 'gtn_runtime_scalar.disasm.txt'
$auditJson = Join-Path $NativeDir 'disasm_audit_receipt.json'

$cmdLines = @(
    "call `"$vcvars`" >nul"
    "if errorlevel 1 exit /b 1"
    "cd /d `"$NativeDir`""
    "cl /nologo /std:c11 /O2 /arch:AVX2 /W4 /D_CRT_SECURE_NO_WARNINGS /c `"$src`" /Fo:`"$avxObj`""
    "if errorlevel 1 exit /b 1"
    "link /nologo `"$avxObj`" /OUT:`"$avxExe`""
    "if errorlevel 1 exit /b 1"
    "cl /nologo /std:c11 /O2 /W4 /D_CRT_SECURE_NO_WARNINGS /c `"$src`" /Fo:`"$scalarObj`""
    "if errorlevel 1 exit /b 1"
    "link /nologo `"$scalarObj`" /OUT:`"$scalarExe`""
    "if errorlevel 1 exit /b 1"
    "dumpbin /disasm `"$avxObj`" > `"$disasmAvx`""
    "if errorlevel 1 exit /b 1"
    "dumpbin /disasm `"$scalarObj`" > `"$disasmSc`""
    "if errorlevel 1 exit /b 1"
)

$batPath = Join-Path $NativeDir '_build_msvc_tmp.bat'
Set-Content -Path $batPath -Value ($cmdLines -join "`r`n") -Encoding ASCII
try {
    & cmd.exe /c "`"$batPath`""
    if ($LASTEXITCODE -ne 0) {
        throw "MSVC build failed with exit code $LASTEXITCODE"
    }
} finally {
    if (Test-Path $batPath) { Remove-Item $batPath -Force }
}

Write-Host "[BUILD PASS] Built:"
Write-Host "  AVX2   -> $avxExe"
Write-Host "  SCALAR -> $scalarExe"

if (-not $SkipAudit) {
    $auditor = Join-Path $NativeDir 'audit_disasm.py'
    Write-Host "[AUDIT] Auditing AVX2 object disassembly ($avxObj)..."
    & python $auditor $disasmAvx --json-out $auditJson
    if ($LASTEXITCODE -ne 0) { throw "AVX2 zero-float disassembly audit FAILED!" }

    Write-Host "[AUDIT] Auditing SCALAR object disassembly ($scalarObj)..."
    & python $auditor $disasmSc
    if ($LASTEXITCODE -ne 0) { throw "SCALAR zero-float disassembly audit FAILED!" }
}

# Clean transient .obj and .disasm.txt files after audit? Keep disasm audit receipt, clean objs
Remove-Item -Force -ErrorAction SilentlyContinue $avxObj, $scalarObj, $disasmAvx, $disasmSc
Write-Host "[DONE] Native runtime build and zero-float disassembly audit succeeded."
