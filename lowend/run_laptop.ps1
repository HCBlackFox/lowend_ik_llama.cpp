param(
    [string]$ModelPath = "",
    [string]$ExePath = "",
    [int]$Threads = 8,
    [int]$Ctx = 32768,
    [int]$Port = 8080,
    [string]$ReasoningEffort = "",
    [int]$ReasoningBudget = -1,
    [string]$SlotDir = "",
    [string]$RestoreSlot = "pi_init.bin",
    [string]$LockRAM = "0",
    [switch]$NoTrimRAM,
    [switch]$NoDio,
    [switch]$NoWebUI,
    [switch]$RandomMmap,
    [switch]$OriginalModel,
    [switch]$Lossless,
    [switch]$FullVocab,
    [switch]$FullMtpVocab,
    [switch]$ExFold,
    [switch]$Base,
    [switch]$Fast,
    [switch]$Fast64k,
    [switch]$Fast48k,
    [switch]$DynMtp,
    [switch]$NoPromptCache,
    [Alias("h","?")]
    [switch]$Help
)

if ($Help) {
    Write-Host @"
Usage: .\lowend\run_laptop.ps1 [options]

Laptop launcher for Qwen4-35B-A3B (16 GB RAM, AMD Ryzen 7 5700U / Zen 2 / NVMe, local v3 + HC Package 1 + DIO v3).

Modes:
  (default)                Lossless local v3 + HC Package 1 + DIO v3 + 3-lever MTP + AVX2 SIMD argmax.
  -ExFold                  ExFold unified MoE expert folding (P_PP=4 with PP_PROTECT=16, P_TG=6, D_TG=18
                           via calibrated lowend\calibration\qwen4_exfold.bin).
  -Base                    Adaptive Energy-Floor Full BASE + B1 Head/Tail/Control PP protection
                           (PCA-128 ridge, TG L4..35 E_TG=0.97, PP L2..37 E_PP=0.72, Head32/Tail32/Ctrl).
  -Base -Fast              Aggressive B1 BASE PP (E_PP=0.50, D_PP=80, L1..38, Q7=1) + lenient MTP.
  -Fast                    ExFold (P_PP=3) + lenient MTP accept (p=0.50).
  -Lossless                100% lossless: original GGUF, full 248k target vocab, FP32 DeltaNet ckpt.
  -FullVocab               Full 248k target vocab (now the default; kept for compatibility).
  -FullMtpVocab            Full 248k MTP draft vocab.
  -Fast64k                 Opt-in 64k target vocab shortlist (lossy for tokens >=65536 / PLE n-grams).
  -Fast48k                 Opt-in 48k target vocab shortlist (lossy for tokens >=49152 / PLE n-grams).
  -DynMtp                  Dynamic MTP n_max=5 (base 3, p=0.90).

Options:
  -Help, -h, -?            Show this help message and exit.
  -ModelPath <path>        Path to GGUF shard 1 (prefer Expert-Pack GGUF on 16 GB laptops).
  -ExePath <path>          Override llama-server.exe path.
  -Threads <int>           CPU threads for generation & prompt processing (default: $Threads).
  -Ctx <int>               Context size in tokens (default: $Ctx).
  -Port <int>              HTTP server port on 127.0.0.1 (default: $Port).
  -ReasoningEffort <str>   Pass --reasoning-effort (e.g. low, medium, high).
  -ReasoningBudget <int>   Cap thinking tokens via --reasoning-budget (e.g. 8192; -1 = unlimited).
  -SlotDir <path>          Directory for --slot-save-path (default: <model_dir>\slots).
  -RestoreSlot <file>      Auto-restore this slot file on startup if present (default: pi_init.bin; "" to skip).
  -LockRAM <str>           Tiered Zipfian VirtualLock MiB, e.g. auto, 6000, 8500 (default: 0).
  -NoDio                   Disable Direct I/O v3 streaming (use standard mmap).
  -NoTrimRAM               Skip lowend\trim_ram.ps1 before loading.
  -NoWebUI                 Disable Web UI (--webui none).
  -RandomMmap              Set GGML_WIN_MMAP_RANDOM=1.
  -NoPromptCache           Disable context checkpoints (--ctx-checkpoints 0).
"@
    exit 0
}

$ErrorActionPreference = "Stop"
$LowendDir = $PSScriptRoot
$RepoRoot  = Split-Path -Parent $LowendDir

if ($ExePath -eq "") {
    foreach ($cand in @(
        (Join-Path $RepoRoot "build_znver2_pgo\bin\llama-server.exe"),
        (Join-Path $RepoRoot "build_pgo\bin\llama-server.exe"),
        (Join-Path $RepoRoot "build\bin\llama-server.exe")
    )) {
        if (Test-Path $cand) { $ExePath = $cand; break }
    }
}
if ($ExePath -eq "" -or -not (Test-Path $ExePath)) {
    Write-Error "llama-server.exe not found. Build first with .\lowend\build_pgo.ps1 -Arch znver2 or pass -ExePath."
    exit 1
}
$BinDir = Split-Path -Parent $ExePath

if ($Lossless) {
    $OriginalModel = $true
    $FullVocab     = $true
}

if ($ModelPath -eq "") {
    $EPackPathA = "D:\Downloads\Edge\qwen4_epack\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-REPACKED-00001-of-00002.gguf"
    $OptPathA   = "D:\Downloads\Edge\qwen4_lever2\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-REPACKED-00001-of-00002.gguf"
    $OrigPathA  = "D:\Downloads\Edge\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-REPACKED-00001-of-00002.gguf"
    if (-not $OriginalModel -and (Test-Path $EPackPathA)) {
        $ModelPath = $EPackPathA
    } elseif (-not $OriginalModel -and (Test-Path $OptPathA)) {
        $ModelPath = $OptPathA
    } elseif (Test-Path $OrigPathA) {
        $ModelPath = $OrigPathA
    }
}
if ($ModelPath -eq "" -or -not (Test-Path $ModelPath)) {
    Write-Error "Model file not found: $ModelPath`nPass -ModelPath `"<path-to-gguf>`""
    exit 1
}

if (-not $NoTrimRAM) {
    $trimScript = Join-Path $LowendDir "trim_ram.ps1"
    if (Test-Path $trimScript) { & $trimScript }
}

# Tuned 16 GB Laptop config (AMD Ryzen 7 5700U / Zen 2 / NVMe):
$env:GGML_PP_HC_PAIR = "1"
$env:GGML_PP_HC_PAIR_ALLOC = "1"
$env:GGML_PP_HC_NORM_Q = "1"
$env:GGML_PP_HC_UP_FUSE = "1"
$env:GGML_PP_Q8_R8_OPT = "1"
$env:GGML_PP_MOE_DIO = if ($NoDio) { "0" } else { "1" }
$env:GGML_PP_SIMD_ARGMAX = "1"
$env:GGML_WIN_EXP_LP_MIB = "0"
$env:GGML_RTR_DENSE_ONLY = "1"
$env:GGML_WIN_MOE_PREFETCH = "0"
if (-not $env:GGML_MOE_EARLY_LOAD) { $env:GGML_MOE_EARLY_LOAD = "3" }
$env:GGML_WIN_PLE_PREFETCH = "2"
$env:GGML_KQUANT_DIRECT_PP = "1"
$env:GGML_PP_Q7_ACT = "0"
$env:GGML_PP_SHARE_Q = "1"
$env:GGML_DN_WY = "1"
$env:GGML_PP_WY_PAIR = "1"
$env:GGML_PP_K45 = "7"
$env:GGML_PP_FA_TAIL = "1"
$env:GGML_PP_EH_2D = "1"
$env:GGML_PP_MOE_SINGLE_PASS = "1"
$env:GGML_MOE_SP_TILE = "128"
$env:GGML_QWEN4_FUSE = "1"
$env:GGML_HC_PAD_R8 = "1"
$env:GGML_SSM_CONV_OPT = "0"
$env:GGML_LOCAL_Q_ROWS = "4"
$env:GGML_WIN_SPIN_BARRIER = "8192"
$env:GGML_DN_OPT = "1"
$env:GGML_DN_NT_STREAM = "1"
$env:GGML_DN_SAVED_BF16 = "0"
$env:GGML_DN_DELTALOG = "24"
$env:GGML_MOE_CPE = "2"
$env:GGML_MOE_LOCAL_Q = "1"
$env:GGML_MOE_LPT = "1"
$env:GGML_MOE_TAIL_SPLIT = "0"
$env:GGML_IQK_DYN_CHUNK = "256"
$env:GGML_IQK_PP_DYN_TILE = "1"
$env:GGML_IQK_Y_CHUNK = "32"
$env:GGML_DN_DYN_HEAD = "1"
$env:GGML_DN_WY_SPLIT = "1"
$env:GGML_MOE_SPEC_BUDGET = "0"
$env:GGML_SPEC_EVICT = "0"
$env:GGML_MTP_EXPS_TYPE = ""
$env:GGML_MTP_EXPERT_USED = "0"
$env:GGML_WIN_PREWARM_HOT = "0"
$env:GGML_WIN_MLOCK_EXP_TIERS = "1"

$BaseTable = Join-Path $LowendDir "calibration\qwen4_base_r128.bin"
if (-not (Test-Path $BaseTable)) { $BaseTable = Join-Path $RepoRoot "desktop_opt\base_cal\qwen4_base_r128.bin" }
$UseBase = ($Base -and -not $Lossless -and (Test-Path $BaseTable))

$ExFoldTable = Join-Path $LowendDir "calibration\qwen4_exfold.bin"
if (-not (Test-Path $ExFoldTable)) { $ExFoldTable = Join-Path $RepoRoot "qwen4_exfold.bin" }
$UseExFold = (($ExFold -or $Fast) -and -not $UseBase -and -not $Lossless -and (Test-Path $ExFoldTable))

$UserBaseDecay = $env:GGML_EXFOLD_BASE_DECAY
$UserBaseMissP = $env:GGML_EXFOLD_BASE_MISS_PENALTY
$UserBaseMissF = $env:GGML_EXFOLD_BASE_MISS_FLOOR

Remove-Item Env:GGML_EXFOLD_PATH, Env:GGML_EXFOLD_BASE, Env:GGML_EXFOLD_BASE_PATH, Env:GGML_EXFOLD_BASE_FILL,
    Env:GGML_EXFOLD_BASE_DECAY, Env:GGML_EXFOLD_BASE_FILL_THRESH, Env:GGML_EXFOLD_BASE_ENERGY_TG,
    Env:GGML_EXFOLD_BASE_MIN_M, Env:GGML_EXFOLD_BASE_ENERGY_PP, Env:GGML_EXFOLD_BASE_ENERGY_PP_LAYERS,
    Env:GGML_EXFOLD_BASE_PP_MIN_K, Env:GGML_EXFOLD_BASE_PP_MAX_K, Env:GGML_EXFOLD_BASE_PP_D,
    Env:GGML_EXFOLD_BASE_PP_D_LAYERS, Env:GGML_EXFOLD_BASE_PP_FOLD, Env:GGML_EXFOLD_BASE_MISS_PENALTY,
    Env:GGML_EXFOLD_BASE_MISS_FLOOR, Env:GGML_EXFOLD_P_PP, Env:GGML_EXFOLD_P_TG, Env:GGML_EXFOLD_D_PP,
    Env:GGML_EXFOLD_D_TG, Env:GGML_EXFOLD_PP_PROTECT, Env:GGML_EXFOLD_PP_HEAD, Env:GGML_EXFOLD_PP_TAIL,
    Env:GGML_EXFOLD_PP_CTRL, Env:GGML_EXFOLD_PP_SEAM, Env:GGML_EXFOLD_MIN_LAYER, Env:GGML_EXFOLD_MAX_LAYER,
    Env:GGML_EXFOLD_PP_MIN_LAYER, Env:GGML_EXFOLD_PP_MAX_LAYER -ErrorAction SilentlyContinue

if ($UseBase) {
    $env:GGML_EXFOLD_BASE_PATH      = $BaseTable
    $env:GGML_EXFOLD_BASE           = "1"
    $env:GGML_EXFOLD_BASE_FILL      = "1"
    $env:GGML_EXFOLD_BASE_DECAY     = if ($UserBaseDecay) { $UserBaseDecay } else { "1.0" }
    $env:GGML_EXFOLD_BASE_MISS_PENALTY = if ($UserBaseMissP) { $UserBaseMissP } else { "0.35" }
    $env:GGML_EXFOLD_BASE_MISS_FLOOR   = if ($UserBaseMissF) { $UserBaseMissF } else { "0.05" }
    $env:GGML_EXFOLD_BASE_ENERGY_TG = "0.97"
    $env:GGML_EXFOLD_BASE_MIN_M     = "8"
    $env:GGML_EXFOLD_D_TG           = "28"
    # BASE v2 sensitivity-calibrated per-layer E_PP[40] + D_PP[40] (protects L6..19 core & 3.2x-sensitive QSA layers,
    # compresses 55-95x less sensitive L20..39 back half while keeping Head32/Tail32/Ctrl exact)
    $env:GGML_EXFOLD_BASE_ENERGY_PP = "0"
    if ($Fast) {
        $env:GGML_EXFOLD_BASE_ENERGY_PP_LAYERS = "1.00,0.85,0.52,0.68,0.52,0.52,0.72,0.82,0.72,0.72,0.72,0.82,0.52,0.52,0.52,0.65,0.52,0.52,0.52,0.65,0.30,0.30,0.30,0.42,0.30,0.30,0.30,0.42,0.22,0.22,0.22,0.30,0.22,0.22,0.16,0.22,0.16,0.16,0.16,0.22"
        $env:GGML_EXFOLD_BASE_PP_D_LAYERS      = "0,0,0,0,0,0,0,0,0,0,0,0,96,96,96,128,96,96,96,128,64,64,64,96,64,64,64,96,48,48,48,48,48,48,32,32,32,32,32,32"
        $env:GGML_EXFOLD_BASE_PP_MAX_K         = "6"
        $env:GGML_PP_Q7_ACT                    = "1"
    } else {
        $env:GGML_EXFOLD_BASE_ENERGY_PP_LAYERS = "1.00,1.00,0.68,0.80,0.68,0.68,0.82,0.90,0.82,0.82,0.82,0.90,0.65,0.65,0.65,0.78,0.65,0.65,0.65,0.78,0.42,0.42,0.42,0.55,0.42,0.42,0.42,0.55,0.32,0.32,0.32,0.42,0.32,0.32,0.25,0.32,0.25,0.25,0.22,0.28"
        $env:GGML_EXFOLD_BASE_PP_D_LAYERS      = "0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,96,96,96,128,96,96,96,128,64,64,64,80,64,64,48,64,48,48,48,64"
        $env:GGML_EXFOLD_BASE_PP_MAX_K         = "8"
    }
    $env:GGML_EXFOLD_BASE_PP_MIN_K  = "1"
    $env:GGML_EXFOLD_BASE_PP_D      = "0"
    $env:GGML_EXFOLD_BASE_PP_FOLD   = "0"
    $env:GGML_EXFOLD_PP_PROTECT     = "0"
    $env:GGML_EXFOLD_PP_HEAD        = "32"
    $env:GGML_EXFOLD_PP_TAIL        = "32"
    $env:GGML_EXFOLD_PP_CTRL        = "1"
    $env:GGML_EXFOLD_EXACT_T0       = "1"
    $env:GGML_EXFOLD_MIN_LAYER      = "4"
    $env:GGML_EXFOLD_MAX_LAYER      = "35"
    $env:GGML_EXFOLD_STATS          = "0"
    Write-Host ("BASE v2 enabled ({0}: per-layer E[40]+D[40] k=1..{1} Head32/Tail32/Ctrl Q7={2}, TG E=0.97 decay={3} missP={4} missF={5})" -f `
        $(if ($Fast) { "V2_FAST" } else { "V2_BAL_D" }), $env:GGML_EXFOLD_BASE_PP_MAX_K, $env:GGML_PP_Q7_ACT,
        $env:GGML_EXFOLD_BASE_DECAY, $env:GGML_EXFOLD_BASE_MISS_PENALTY, $env:GGML_EXFOLD_BASE_MISS_FLOOR) -ForegroundColor Cyan
} elseif ($UseExFold) {
    $env:GGML_EXFOLD_PATH       = $ExFoldTable
    $env:GGML_EXFOLD_P_PP       = if ($Fast) { "3" } else { "4" }
    $env:GGML_EXFOLD_P_TG       = "6"
    $env:GGML_EXFOLD_D_PP       = "0"
    $env:GGML_EXFOLD_D_TG       = "18"
    $env:GGML_EXFOLD_PP_PROTECT = "16"
    $env:GGML_EXFOLD_EXACT_T0   = "1"
    $env:GGML_EXFOLD_D_REMAP    = "1"
    $env:GGML_EXFOLD_RENORM     = "0"
    $env:GGML_EXFOLD_MAX_LOSS   = "0.99"
    $env:GGML_EXFOLD_DROP_ONLY  = "0"
    $env:GGML_EXFOLD_STATS      = "0"
    $env:GGML_WIN_SPIN_BARRIER  = "2048"
    $env:GGML_PP_Q7_ACT         = "1"
    Write-Host ("ExFold enabled (P_PP={0}, PP_PROTECT=16, P_TG=6, D_TG=18, Spin=2048, PP_Q7=1, table={1})" -f $env:GGML_EXFOLD_P_PP, $ExFoldTable) -ForegroundColor Cyan
}

if ($Fast) {
    $env:GGML_MTP_DYN_BASE = "0"
    $env:GGML_MTP_DYN_P = "0.92"
    $env:GGML_SPEC_LENIENT_P = "0.50"
    $env:GGML_PP_SER_K = if ($UseExFold) { "0" } else { "4" }
    $env:GGML_MTP_PROB = "0"
    $env:GGML_MTP_SURVIVAL = "0"
    $SpecArg = "mtp:n_max=5,p_min=0.55"
} elseif ($DynMtp) {
    $env:GGML_MTP_DYN_BASE = "3"
    $env:GGML_MTP_DYN_P = "0.90"
    $env:GGML_SPEC_LENIENT_P = "0"
    $env:GGML_PP_SER_K = "0"
    $env:GGML_MTP_PROB = "1"
    $env:GGML_MTP_PROB_PMIN_SCALE = "1.00"
    $env:GGML_MTP_PROB_TEMP_SCALE = "0.85"
    $env:GGML_MTP_SURVIVAL = "1"
    $env:GGML_MTP_SURV_FLOOR = if ($UseExFold) { "0.15" } else { "0.38" }
    $SpecArg = "mtp:n_max=5,p_min=0.70"
} else {
    $env:GGML_MTP_DYN_BASE = "0"
    $env:GGML_MTP_DYN_P = "0.92"
    $env:GGML_SPEC_LENIENT_P = "0"
    $env:GGML_PP_SER_K = "0"
    $env:GGML_MTP_PROB = "1"
    $env:GGML_MTP_PROB_PMIN_SCALE = "1.00"
    $env:GGML_MTP_PROB_TEMP_SCALE = "0.85"
    $env:GGML_MTP_SURVIVAL = "1"
    $env:GGML_MTP_SURV_FLOOR = if ($UseExFold) { "0.15" } else { "0.38" }
    $SpecArg = "mtp:n_max=5,p_min=0.70"
}

if (-not $FullVocab -and ($Fast64k -or $Fast48k)) {
    $env:GGML_TARGET_VOCAB_LIMIT = if ($Fast48k) { "49152" } else { "65536" }
    if ($FullMtpVocab) {
        $env:GGML_MTP_VOCAB_LIMIT = "0"; $env:GGML_MTP_VOCAB_CYR = "0"; $env:GGML_MTP_DYN_D2T = "0"
    } else {
        $env:GGML_MTP_VOCAB_LIMIT = "65536"; $env:GGML_MTP_VOCAB_CYR = "0"
        $env:GGML_MTP_DYN_D2T = "1"; $env:GGML_MTP_D2T_V0 = "65536"; $env:GGML_MTP_D2T_V1 = "16384"
    }
} else {
    $env:GGML_TARGET_VOCAB_LIMIT = "0"
    if ($FullMtpVocab) {
        $env:GGML_MTP_VOCAB_LIMIT = "0"; $env:GGML_MTP_VOCAB_CYR = "0"; $env:GGML_MTP_DYN_D2T = "0"
    } else {
        $env:GGML_MTP_VOCAB_LIMIT = "65536"; $env:GGML_MTP_VOCAB_CYR = "12288"
        $env:GGML_MTP_DYN_D2T = "1"; $env:GGML_MTP_D2T_V0 = "65536"; $env:GGML_MTP_D2T_V1 = "16384"
    }
}

$env:KMP_BLOCKTIME = "20"
$env:OMP_PROC_BIND = "close"
$env:OMP_PLACES = "cores"
Remove-Item Env:OMP_WAIT_POLICY -ErrorAction SilentlyContinue

if ($RandomMmap) { $env:GGML_WIN_MMAP_RANDOM = "1" } else { Remove-Item Env:GGML_WIN_MMAP_RANDOM -ErrorAction SilentlyContinue }
if ($LockRAM -ne "" -and $LockRAM -ne "0") {
    $env:GGML_WIN_MLOCK_MIB = $LockRAM
    Write-Host "Tiered Zipfian RAM lock enabled (GGML_WIN_MLOCK_MIB=$LockRAM)" -ForegroundColor Cyan
} else { Remove-Item Env:GGML_WIN_MLOCK_MIB -ErrorAction SilentlyContinue }

$UseLargeUb = ($UseBase -or (-not $Fast -and -not $UseExFold))
$BatchArg  = if ($UseLargeUb) { "512" } else { "256" }
$UbatchArg = if ($UseLargeUb) { "512" } else { "128" }

$ikArgs = @(
    "-m", "`"$ModelPath`""
    "--host", "127.0.0.1"
    "--port", "$Port"
    "--jinja"
    "-ngl", "0"
    "-t", "$Threads"
    "-tb", "$Threads"
    "-td", "6"
    "-tbd", "$Threads"
    "-rtr"
    "-mqkv"
    "-dple"
    "-c", "$Ctx"
    "-np", "1"
    "--cache-ram", "0"
    "-fa", "on"
    "-ctk", "q8_KV"
    "-ctv", "q8_0"
    "-ictk", "q8_0"
    "-b", "$BatchArg"
    "-ub", "$UbatchArg"
    "-wgt", "8"
    "-amb", "128"
    "--threads-http", "2"
    "--spec-type", $SpecArg
    "--spec-ckpt-mode", "per-step"
    "-mtprot", "iq3_k_r4"
    "--temp", "1.0"
    "--top-p", "0.95"
    "--top-k", "20"
    "--min-p", "0.0"
)
$slotDirResolved = ""
if ($NoPromptCache) {
    $ikArgs += @("--ctx-checkpoints", "0")
} else {
    $ckptDir = Join-Path $env:TEMP "qwen4_ctx_ckpts"
    New-Item -ItemType Directory -Force -Path $ckptDir | Out-Null
    $slotDirResolved = if ($SlotDir -ne "") { $SlotDir } else { Join-Path (Split-Path -Parent $ModelPath) "slots" }
    New-Item -ItemType Directory -Force -Path $slotDirResolved | Out-Null
    $ikArgs += @("--ctx-checkpoints", "16", "--ctx-checkpoints-interval", "256", "--ctx-ckpt-live-n", "1", "--ctx-ckpt-spill-dir", "`"$ckptDir`"")
    $ikArgs += @("--slot-save-path", "`"$slotDirResolved`"")
}
if ($Fast -and -not $UseExFold) { $ikArgs += @("-ser", "5,0.40") }
if ($ReasoningEffort -ne "") { $ikArgs += @("--reasoning-effort", $ReasoningEffort) }
if ($ReasoningBudget -ge 0)  { $ikArgs += @("--reasoning-budget", "$ReasoningBudget") }
if ($NoWebUI) { $ikArgs += @("--webui", "none") }

Write-Host "Starting Laptop server ($ExePath, -t $Threads, -c $Ctx, DIO=$($env:GGML_PP_MOE_DIO)) ..."
$p = Start-Process -FilePath $ExePath -WorkingDirectory $BinDir -ArgumentList $ikArgs -NoNewWindow -PassThru
try { $p.PriorityClass = 'High' } catch {}

if (-not $NoPromptCache -and $RestoreSlot -ne "" -and $slotDirResolved -ne "") {
    $slotFile = Join-Path $slotDirResolved $RestoreSlot
    if (Test-Path $slotFile) {
        Write-Host "Waiting for server to auto-restore slot '$RestoreSlot'..." -ForegroundColor Cyan
        $ready = $false
        for ($i = 0; $i -lt 300; $i++) {
            if ($p.HasExited) { break }
            try {
                $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2
                if ($h.status -eq "ok") { $ready = $true; break }
            } catch {}
            Start-Sleep -Milliseconds 300
        }
        if ($ready) {
            try {
                $body = [System.Text.Encoding]::UTF8.GetBytes((@{ filename = $RestoreSlot } | ConvertTo-Json -Compress))
                $r = Invoke-RestMethod "http://127.0.0.1:$Port/slots/0?action=restore" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 120
                Write-Host ("Auto-restored slot '{0}': {1} tokens ({2:N1} MiB) in {3:N0} ms" -f $RestoreSlot, $r.n_restored, ($r.n_read / 1MB), $r.timings.restore_ms) -ForegroundColor Green
            } catch {
                Write-Warning "Failed to auto-restore slot '$RestoreSlot': $_"
            }
        }
    }
}
$p.WaitForExit()
