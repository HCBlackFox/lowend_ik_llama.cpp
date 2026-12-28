param(
    [ValidateSet("skylake", "znver2", "native")]
    [string]$Arch = "skylake",
    [string]$ModelPath = "",
    [string]$BuildDir = "",
    [int]$Threads = 8,
    [switch]$Vulkan,
    [switch]$NoPgo
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

if ($BuildDir -eq "") {
    $BuildDir = switch ($Arch) {
        "skylake" { Join-Path $RepoRoot "build_cfl_pgo" }
        "znver2"  { Join-Path $RepoRoot "build_znver2_pgo" }
        default   { Join-Path $RepoRoot "build_pgo" }
    }
}
$GenDir   = "${BuildDir}_pgogen"
$PgoDir   = "${BuildDir}_profdata"
$PgoRawW  = Join-Path $PgoDir "raw"
$PgoRawF  = $PgoRawW -replace '\\','/'
$PgoProfW = Join-Path $PgoDir "merged.profdata"
$PgoProfF = $PgoProfW -replace '\\','/'

$env:PATH = "C:\Program Files\LLVM\bin;$env:LOCALAPPDATA\Microsoft\WinGet\Links;$env:PATH"
if ($Vulkan -and $env:VULKAN_SDK) { $env:PATH = "$env:VULKAN_SDK\Bin;$env:PATH" }

# Auto-locate MSVC vcvars64.bat
$vcvars = @(
    'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat',
    'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat',
    'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $vcvars) { throw "Could not locate vcvars64.bat (install Visual Studio C++ Build Tools)." }
cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process') }
}

$clangDir = Get-ChildItem "C:\Program Files\LLVM\lib\clang" -Directory | Sort-Object Name -Descending | Select-Object -First 1
$profDir  = Join-Path $clangDir.FullName "lib\windows"
$env:LIB  = "$profDir;$env:LIB"

$vkFlag = if ($Vulkan) { "ON" } else { "OFF" }
$archFlags = "/clang:-march=$Arch /clang:-mtune=$Arch"

Push-Location $RepoRoot
try {
    if (-not $NoPgo) {
        if ($ModelPath -eq "" -or -not (Test-Path $ModelPath)) {
            throw "PGO profiling requires -ModelPath <path-to-gguf> (or pass -NoPgo for a standard ThinLTO build)."
        }
        if (Test-Path $PgoRawW) { Remove-Item -Recurse -Force $PgoRawW }
        New-Item -ItemType Directory -Force -Path $PgoRawW | Out-Null

        Write-Host "=== PGO STAGE 1: Instrumented llama-cli ($Arch) ===" -ForegroundColor Cyan
        if (Test-Path $GenDir) { Remove-Item -Recurse -Force $GenDir }
        & cmake -B $GenDir -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF `
          -DCMAKE_C_COMPILER="C:/Program Files/LLVM/bin/clang-cl.exe" `
          -DCMAKE_CXX_COMPILER="C:/Program Files/LLVM/bin/clang-cl.exe" `
          -DCMAKE_LINKER="C:/Program Files/LLVM/bin/lld-link.exe" `
          -DCMAKE_AR="C:/Program Files/LLVM/bin/llvm-lib.exe" `
          -DCMAKE_EXE_LINKER_FLAGS="clang_rt.profile-x86_64.lib advapi32.lib psapi.lib" `
          -DGGML_VULKAN=OFF -DGGML_CUDA=OFF -DGGML_RPC=OFF -DGGML_BLAS=OFF -DGGML_OPENMP=ON `
          -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_AVX512=OFF `
          -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_EXAMPLES=ON `
          -DCMAKE_C_FLAGS="$archFlags" -DCMAKE_CXX_FLAGS="/EHsc $archFlags" `
          -DCMAKE_C_FLAGS_RELEASE="/MD /DNDEBUG /clang:-O3 /clang:-fprofile-generate=$PgoRawF" `
          -DCMAKE_CXX_FLAGS_RELEASE="/MD /DNDEBUG /clang:-O3 /clang:-fprofile-generate=$PgoRawF"
        if ($LASTEXITCODE -ne 0) { throw "CMake stage 1 failed" }
        & cmake --build $GenDir --target llama-cli -j $Threads
        if ($LASTEXITCODE -ne 0) { throw "Build stage 1 failed" }

        Write-Host "=== PGO STAGE 2: Collecting dual PP+TG profiles ===" -ForegroundColor Cyan
        $env:GGML_WIN_EXP_LP_MIB = if ($Arch -eq "skylake") { "5000" } else { "0" }
        $env:GGML_RTR_DENSE_ONLY = if ($Arch -eq "skylake") { "0" } else { "1" }
        $env:GGML_WIN_MOE_PREFETCH = "0"; $env:GGML_WIN_PLE_PREFETCH = "2"
        $env:GGML_KQUANT_DIRECT_PP = "1"; $env:GGML_QWEN4_FUSE = "1"; $env:GGML_HC_PAD_R8 = "1"
        $env:GGML_LOCAL_Q_ROWS = "4"; $env:GGML_DN_OPT = "1"; $env:GGML_DN_NT_STREAM = "1"
        $env:GGML_DN_DELTALOG = "24"; $env:GGML_DN_WY = "1"; $env:GGML_PP_WY_PAIR = "1"
        $env:GGML_PP_HC_PAIR = "1"; $env:GGML_PP_HC_PAIR_ALLOC = "1"; $env:GGML_PP_HC_NORM_Q = "1"
        $env:GGML_PP_HC_UP_FUSE = "1"; $env:GGML_PP_Q8_R8_OPT = "1"; $env:GGML_PP_SHARE_Q = "1"
        $env:GGML_PP_MOE_SINGLE_PASS = "1"; $env:GGML_MOE_SP_TILE = "128"; $env:GGML_PP_K45 = "7"
        $env:GGML_PP_EH_2D = "1"; $env:GGML_PP_FA_TAIL = "1"; $env:GGML_PP_SIMD_ARGMAX = "1"
        $env:GGML_PP_MOE_DIO = "0"; $env:GGML_MTP_DYN_D2T = "1"; $env:GGML_MTP_D2T_V0 = "32768"; $env:GGML_MTP_D2T_V1 = "16384"
        $env:GGML_MTP_VOCAB_LIMIT = "32768"; $env:GGML_TARGET_VOCAB_LIMIT = "65536"
        $env:KMP_BLOCKTIME = "infinite"

        $cliExe = Join-Path $GenDir "bin\llama-cli.exe"
        $longBlock = "You are reviewing a high-performance C++20 lock-free ring buffer and memory allocator for a low-latency trading engine running on AVX2 CPUs. Requirements: cache-line padded indices, acquire/release atomics, batched push/pop, zero heap allocations on hot path, software prefetching, and linearizability tests. "
        $codePrompt  = "<|im_start|>user`n" + ($longBlock * 6) + "Write a C++20 SPSC ring buffer header.<|im_end|>`n<|im_start|>assistant`n<think></think>"
        $prosePrompt = "<|im_start|>user`nExplain how an R-2R resistor ladder DAC works and derive its output voltage formula.<|im_end|>`n<|im_start|>assistant`n<think></think>"

        $env:LLVM_PROFILE_FILE = "$PgoRawF/code_%p.profraw"
        & $cliExe -m $ModelPath -ngl 0 -t $Threads -tb $Threads -td 6 -rtr -mqkv -dple -c 4096 -fa on -ctk q8_KV -ctv q8_0 -ictk q8_0 -b 256 -ub 128 -wgt 8 -amb 128 --spec-type "mtp:n_max=5,p_min=0.70" --spec-ckpt-mode per-step -mtprot iq3_k_r4 --temp 0.0 --seed 42 -n 200 -p $codePrompt
        if ($LASTEXITCODE -ne 0) { throw "PGO stage 2 (code) failed" }

        $env:LLVM_PROFILE_FILE = "$PgoRawF/prose_%p.profraw"
        & $cliExe -m $ModelPath -ngl 0 -t $Threads -tb $Threads -td 6 -rtr -mqkv -dple -c 4096 -fa on -ctk q8_KV -ctv q8_0 -ictk q8_0 -b 256 -ub 128 -wgt 8 -amb 128 --spec-type "mtp:n_max=5,p_min=0.70" --spec-ckpt-mode per-step -mtprot iq3_k_r4 --temp 0.0 --seed 42 -n 200 -p $prosePrompt
        if ($LASTEXITCODE -ne 0) { throw "PGO stage 2 (prose) failed" }

        Remove-Item Env:LLVM_PROFILE_FILE -ErrorAction SilentlyContinue
        $raws = Get-ChildItem $PgoRawW -Filter "*.profraw"
        & "C:\Program Files\LLVM\bin\llvm-profdata.exe" merge "-o" $PgoProfW ($raws | ForEach-Object { $_.FullName })
        if ($LASTEXITCODE -ne 0) { throw "llvm-profdata merge failed" }
    }

    Write-Host "=== STAGE 3: Building Release ThinLTO$(if(-not $NoPgo){' + PGO'}) ($Arch, Vulkan=$vkFlag) ===" -ForegroundColor Cyan
    if (Test-Path $BuildDir) { Remove-Item -Recurse -Force $BuildDir }
    $pgoUse = if ($NoPgo) { "" } else { " /clang:-fprofile-use=$PgoProfF /clang:-Wno-profile-instr-out-of-date /clang:-Wno-profile-instr-unprofiled" }
    & cmake -B $BuildDir -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF `
      -DCMAKE_C_COMPILER="C:/Program Files/LLVM/bin/clang-cl.exe" `
      -DCMAKE_CXX_COMPILER="C:/Program Files/LLVM/bin/clang-cl.exe" `
      -DCMAKE_LINKER="C:/Program Files/LLVM/bin/lld-link.exe" `
      -DCMAKE_AR="C:/Program Files/LLVM/bin/llvm-lib.exe" `
      -DCMAKE_EXE_LINKER_FLAGS="advapi32.lib psapi.lib" `
      -DGGML_VULKAN=$vkFlag -DGGML_CUDA=OFF -DGGML_RPC=OFF -DGGML_BLAS=OFF -DGGML_OPENMP=ON `
      -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_AVX512=OFF `
      -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_EXAMPLES=ON `
      -DCMAKE_C_FLAGS="$archFlags" -DCMAKE_CXX_FLAGS="/EHsc $archFlags" `
      -DCMAKE_C_FLAGS_RELEASE="/MD /DNDEBUG /clang:-O3 /clang:-flto=thin$pgoUse" `
      -DCMAKE_CXX_FLAGS_RELEASE="/MD /DNDEBUG /clang:-O3 /clang:-flto=thin$pgoUse"
    if ($LASTEXITCODE -ne 0) { throw "CMake stage 3 failed" }
    & cmake --build $BuildDir --target llama-server llama-cli -j $Threads
    if ($LASTEXITCODE -ne 0) { throw "Build stage 3 failed" }

    Copy-Item -Force "C:\Program Files\LLVM\bin\libomp.dll" (Join-Path $BuildDir "bin\libomp.dll")
    if (Test-Path $GenDir) { Remove-Item -Recurse -Force $GenDir -ErrorAction SilentlyContinue }
    Write-Host "=== BUILD SUCCESS: $(Join-Path $BuildDir 'bin\llama-server.exe') ===" -ForegroundColor Green
} finally {
    Pop-Location
}
