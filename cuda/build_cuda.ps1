$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$srcFile = Join-Path $scriptDir "stereo_kernels.cu"
$buildDir = Join-Path $scriptDir "build"
$outDll = Join-Path $buildDir "stereo_cuda.dll"

New-Item -ItemType Directory -Force -Path $buildDir | Out-Null

# Locate MSVC vcvars64.bat
$vcvarsCandidates = @(
    "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
)
$vcvars = $vcvarsCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $vcvars) {
    throw "Could not locate Visual Studio vcvars64.bat"
}

# Detect GPU compute capability via nvidia-smi (fallback sm_86)
$arch = "sm_86"
try {
    $cc = (nvidia-smi --query-gpu=compute_cap --format=csv,noheader | Select-Object -First 1).Trim()
    if ($cc -match "^(\d+)\.(\d+)$") {
        $arch = "sm_$($Matches[1])$($Matches[2])"
    }
} catch {}

Write-Host "Building $outDll with nvcc targeting $arch using $vcvars ..."

$cmd = "`"$vcvars`" && nvcc -O3 -arch=$arch --shared -allow-unsupported-compiler -Xcompiler `"/MD /O2`" -o `"$outDll`" `"$srcFile`""
cmd.exe /c $cmd
if ($LASTEXITCODE -ne 0) {
    throw "nvcc compilation failed with exit code $LASTEXITCODE"
}

Write-Host "Successfully built: $outDll"
Get-Item $outDll | Select-Object Name, Length, LastWriteTime
