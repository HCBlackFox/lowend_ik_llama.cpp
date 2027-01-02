param(
    [Alias("h")]
    [switch]$Help,
    [string]$ModelPath = "",
    [string]$ExePath = "",
    [int]$Threads = 7,
    [int]$BatchThreads = 7,
    [int]$DraftThreads = 6,
    [int]$Ctx = 65536,
    [int]$Port = 8080,
    [string]$ReasoningEffort = "",
    [switch]$NoWebUI,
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
    [switch]$RidgeFill,
    [string]$RidgeFillPath = "",
    [int]$RidgeFillTail = 1024,
    [switch]$NoPromptCache
)

if ($Help) {
    Write-Host @"
Usage: .\lowend\run_desktop.ps1 [options]

Desktop launcher for Qwen4-35B-A3B (32 GB RAM, Intel Coffee Lake / AVX2, Clang ThinLTO + PGO, 2 MiB Large Pages).

Modes:
  (default)             Lossless desktop profile (HC Package 1 + PP stack + MTP Dynamic-d2t/Prob +
                        AVX2 SIMD argmax + DeltaLog24 + async PLE prefetch, DIO=0, MTP_SURVIVAL=0).
  -FullVocab            Full 248k target vocab (now the default; kept for compatibility).
  -Lossless             100% bit-exact original GGUF, full 248k vocab, FP32 DeltaNet checkpoints.
  -ExFold               ExFold unified MoE expert folding (P_PP=4 with PP_PROTECT=16, P_TG=6, D_TG=18
                        via lowend\calibration\qwen4_exfold.bin: +11-18% PP, 0.065 KL).
  -Base                 Adaptive Energy-Floor Full BASE (PCA-128 ridge predictor, L4..35 edge-protected,
                        E_TG=0.97 / E_PP=0.85 / PP_PROTECT=16 via lowend\calibration\qwen4_base_r128.bin:
                        -13% unique TG experts, 0.039 PP KL / 0.064 TG KL, <1.1% dPPL).
  -Fast                 ExFold + lenient MTP accept (p=0.50, replaces destructive -ser).
  -Fast64k              Opt-in 64k target vocab shortlist (lossy for tokens >=65536 / PLE n-grams).
  -Fast48k              Opt-in 48k target vocab shortlist (lossy for tokens >=49152 / PLE n-grams).
  -DynMtp               Dynamic MTP drafting (mtp:n_max=5,p_min=0.70, dyn_base=3, dyn_p=0.90).
  -RidgeFill            Opt-in lossy RidgeFill v2 long-prompt PP (+34-49% PP, ~90% Top-1, +323 MiB RAM;
                        requires a local v2 projector .bin, disables ExFold P_PP automatically).
  -RidgeFillPath <path> Override path to RidgeFill v2 .bin projector.
  -RidgeFillTail <int>  Exact suffix tail length in tokens for -RidgeFill (default: $RidgeFillTail).

Options:
  -Help, -h             Show this help message and exit.
  -ModelPath <path>     Path to GGUF shard 1.
  -ExePath <path>       Override llama-server.exe path.
  -OriginalModel        Use untouched original GGUF instead of optimized repacked GGUF.
  -FullMtpVocab         Disable MTP draft vocab shortlist (use full 248k MTP vocab).
  -Threads <int>        Main TG compute threads (default: $Threads).
  -BatchThreads <int>   PP batch compute threads (default: $BatchThreads).
  -DraftThreads <int>   MTP draft threads (default: $DraftThreads).
  -Ctx <int>            Context window size in tokens (default: $Ctx).
  -Port <int>           HTTP server port on 127.0.0.1 (default: $Port).
  -ReasoningEffort <s>  Pass --reasoning-effort (e.g. low, medium, high).
  -NoPromptCache        Disable multi-turn disk-spilled context checkpoints (--ctx-checkpoints 0).
  -NoWebUI              Disable the built-in web UI (--webui none).
"@
    exit 0
}

$ErrorActionPreference = "Stop"
$LowendDir = $PSScriptRoot
$RepoRoot  = Split-Path -Parent $LowendDir

if ($ExePath -eq "") {
    foreach ($cand in @(
        (Join-Path $RepoRoot "build_cfl_pgo\bin\llama-server.exe"),
        (Join-Path $RepoRoot "build_pgo\bin\llama-server.exe"),
        (Join-Path $RepoRoot "build\bin\llama-server.exe")
    )) {
        if (Test-Path $cand) { $ExePath = $cand; break }
    }
}
if ($ExePath -eq "" -or -not (Test-Path $ExePath)) {
    Write-Error "llama-server.exe not found. Build first with .\lowend\build_pgo.ps1 or pass -ExePath."
    exit 1
}
$BinDir = Split-Path -Parent $ExePath

if ($Lossless) {
    $OriginalModel = $true
    $FullVocab     = $true
}

if ($ModelPath -eq "") {
    $OrigModelPath = "C:\Users\Nikita\colibri-models\qwen4-35b-iq3\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
    $OptModelPath  = "C:\Users\Nikita\colibri-models\qwen4-35b-opt\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-REPACKED-00001-of-00002.gguf"
    if (-not $OriginalModel -and (Test-Path $OptModelPath)) {
        $ModelPath = $OptModelPath
    } elseif (Test-Path $OrigModelPath) {
        $ModelPath = $OrigModelPath
    }
}
if ($ModelPath -eq "" -or -not (Test-Path $ModelPath)) {
    Write-Error "Model file not found: $ModelPath`nPass -ModelPath `"<path-to-gguf>`""
    exit 1
}

# Verified Desktop config (Intel Core i7-9700KF 8C/8T, 32 GB DDR4, SSD, 2 MiB Large Pages):
$env:GGML_WIN_EXP_LP_MIB = "5000"
$env:GGML_RTR_DENSE_ONLY = "0"
$env:GGML_WIN_MOE_PREFETCH = "0"
$env:GGML_WIN_PLE_PREFETCH = "2"
$env:GGML_KQUANT_DIRECT_PP = "1"
$env:GGML_QWEN4_FUSE = "1"
$env:GGML_HC_PAD_R8 = "1"
$env:GGML_SSM_CONV_OPT = "0"
$env:GGML_LOCAL_Q_ROWS = "4"
$env:GGML_WIN_SPIN_BARRIER = "0"
$env:GGML_DN_OPT = "1"
$env:GGML_DN_NT_STREAM = "1"
$env:GGML_DN_SAVED_BF16 = "0"
$env:GGML_DN_DELTALOG = "24"
$env:GGML_DN_WY = "1"
$env:GGML_PP_WY_PAIR = "1"
$env:GGML_PP_HC_PAIR = "1"
$env:GGML_PP_HC_PAIR_ALLOC = "1"
$env:GGML_PP_HC_NORM_Q = "1"
$env:GGML_PP_HC_UP_FUSE = "1"
$env:GGML_PP_Q8_R8_OPT = "1"
$env:GGML_PP_SHARE_Q = "1"
$env:GGML_PP_MOE_SINGLE_PASS = "1"
$env:GGML_MOE_SP_TILE = "128"
$env:GGML_PP_K45 = "7"
$env:GGML_PP_EH_2D = "1"
$env:GGML_PP_FA_TAIL = "1"
$env:GGML_PP_SIMD_ARGMAX = "1"
$env:GGML_PP_MOE_DIO = "0"
$env:GGML_PP_Q7_ACT = "0"
$env:GGML_MOE_CPE = "2"
$env:GGML_MOE_LOCAL_Q = "1"
$env:GGML_MOE_LPT = "1"
$env:GGML_MOE_TAIL_SPLIT = "0"
$env:GGML_IQK_DYN_CHUNK = "256"
$env:GGML_IQK_PP_DYN_TILE = "1"
$env:GGML_IQK_Y_CHUNK = "32"
$env:GGML_DN_DYN_HEAD = "1"
$env:GGML_DN_WY_SPLIT = "1"
$env:GGML_MTP_EXPS_TYPE = ""
$env:GGML_MTP_EXPERT_USED = "0"
$env:GGML_WIN_PREWARM_HOT = "0"

$UseRidgeFill = ($RidgeFill -and -not $Lossless)
if ($UseRidgeFill) {
    if ($RidgeFillPath -eq "") {
        foreach ($cand in @(
            (Join-Path $LowendDir "calibration\qwen4_rf_v2_s20_32k.bin"),
            (Join-Path $RepoRoot "desktop_opt\rf_v2_cal\qwen4_rf_v2_s20_32k.bin")
        )) {
            if (Test-Path $cand) { $RidgeFillPath = $cand; break }
        }
    }
    if ($RidgeFillPath -eq "" -or -not (Test-Path $RidgeFillPath)) {
        Write-Error "RidgeFill v2 projector not found. Calibrate locally (see lowend\RIDGEFILL.md) or pass -RidgeFillPath."
        exit 1
    }
    $env:GGML_RIDGEFILL_PATH   = $RidgeFillPath
    $env:GGML_RIDGEFILL_MIN_UB = "64"
    $env:GGML_RIDGEFILL_TAIL   = "$RidgeFillTail"
    $env:GGML_RIDGEFILL_HEAD   = "0"
    Write-Host "RidgeFill v2 enabled (opt-in lossy PP, tail=$RidgeFillTail, map=$RidgeFillPath)" -ForegroundColor Yellow
} else {
    Remove-Item Env:GGML_RIDGEFILL_PATH, Env:GGML_RIDGEFILL_TAIL, Env:GGML_RIDGEFILL_HEAD, Env:GGML_RIDGEFILL_MIN_UB, Env:GGML_RIDGEFILL_MIN_PROMPT -ErrorAction SilentlyContinue
}

$BaseTable = Join-Path $LowendDir "calibration\qwen4_base_r128.bin"
if (-not (Test-Path $BaseTable)) { $BaseTable = Join-Path $RepoRoot "desktop_opt\base_cal\qwen4_base_r128.bin" }
$UseBase = ($Base -and -not $Lossless -and (Test-Path $BaseTable))

$ExFoldTable = Join-Path $LowendDir "calibration\qwen4_exfold.bin"
if (-not (Test-Path $ExFoldTable)) { $ExFoldTable = Join-Path $RepoRoot "desktop_opt\qwen4_exfold.bin" }
$UseExFold = (($ExFold -or $Fast) -and -not $UseBase -and -not $Lossless -and (Test-Path $ExFoldTable))

Remove-Item Env:GGML_EXFOLD_PATH, Env:GGML_EXFOLD_BASE, Env:GGML_EXFOLD_BASE_PATH, Env:GGML_EXFOLD_BASE_FILL,
    Env:GGML_EXFOLD_BASE_DECAY, Env:GGML_EXFOLD_BASE_FILL_THRESH, Env:GGML_EXFOLD_BASE_ENERGY_TG,
    Env:GGML_EXFOLD_BASE_MIN_M, Env:GGML_EXFOLD_BASE_ENERGY_PP, Env:GGML_EXFOLD_BASE_ENERGY_PP_LAYERS,
    Env:GGML_EXFOLD_BASE_PP_MIN_K, Env:GGML_EXFOLD_BASE_PP_MAX_K, Env:GGML_EXFOLD_BASE_PP_D,
    Env:GGML_EXFOLD_BASE_PP_D_LAYERS, Env:GGML_EXFOLD_BASE_PP_FOLD, Env:GGML_EXFOLD_BASE_MISS_PENALTY,
    Env:GGML_EXFOLD_BASE_MISS_FLOOR, Env:GGML_EXFOLD_P_PP, Env:GGML_EXFOLD_P_TG, Env:GGML_EXFOLD_D_PP,
    Env:GGML_EXFOLD_D_TG, Env:GGML_EXFOLD_PP_PROTECT, Env:GGML_EXFOLD_PP_HEAD, Env:GGML_EXFOLD_PP_TAIL,
    Env:GGML_EXFOLD_PP_CTRL, Env:GGML_EXFOLD_MIN_LAYER, Env:GGML_EXFOLD_MAX_LAYER -ErrorAction SilentlyContinue

if ($UseBase) {
    $env:GGML_EXFOLD_BASE_PATH      = $BaseTable
    $env:GGML_EXFOLD_BASE           = "1"
    $env:GGML_EXFOLD_BASE_FILL      = "1"
    $env:GGML_EXFOLD_BASE_DECAY     = "1.0"
    $env:GGML_EXFOLD_BASE_ENERGY_TG = "0.97"
    $env:GGML_EXFOLD_BASE_MIN_M     = "8"
    $env:GGML_EXFOLD_D_TG           = "28"
    $env:GGML_EXFOLD_BASE_ENERGY_PP = "0"
    if (-not $UseRidgeFill) {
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
    Write-Host ("BASE v2 enabled ({0}: per-layer E[40]+D[40] Head32/Tail32/Ctrl, TG E=0.97, table={1})" -f $(if ($Fast) { "V2_FAST" } else { "V2_BAL_D" }), $BaseTable) -ForegroundColor Cyan
} elseif ($UseExFold) {
    $env:GGML_EXFOLD_PATH       = $ExFoldTable
    $env:GGML_EXFOLD_P_PP       = if ($UseRidgeFill) { "0" } else { "4" }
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
    Write-Host "ExFold enabled (P_PP=$($env:GGML_EXFOLD_P_PP), PP_PROTECT=16, P_TG=6, D_TG=18, table=$ExFoldTable)" -ForegroundColor Cyan
}

if ($Fast) {
    $env:GGML_MTP_DYN_BASE = "0"
    $env:GGML_MTP_DYN_P = "0.92"
    $env:GGML_SPEC_LENIENT_P = "0.50"
    $env:GGML_PP_SER_K = if ($UseExFold) { "0" } else { "4" }
    $SpecArg = "mtp:n_max=5,p_min=0.55"
} elseif ($DynMtp) {
    $env:GGML_MTP_DYN_BASE = "3"
    $env:GGML_MTP_DYN_P = "0.90"
    $env:GGML_SPEC_LENIENT_P = "0"
    $env:GGML_PP_SER_K = "0"
    $SpecArg = "mtp:n_max=5,p_min=0.70"
} else {
    $env:GGML_MTP_DYN_BASE = "0"
    $env:GGML_MTP_DYN_P = "0.92"
    $env:GGML_SPEC_LENIENT_P = "0"
    $env:GGML_PP_SER_K = "0"
    $SpecArg = "mtp:n_max=5,p_min=0.70"
}

if (-not $FullVocab -and ($Fast64k -or $Fast48k)) {
    $env:GGML_TARGET_VOCAB_LIMIT = if ($Fast48k) { "49152" } else { "65536" }
    if ($FullMtpVocab) {
        $env:GGML_MTP_VOCAB_LIMIT = "0"
        $env:GGML_MTP_VOCAB_CYR = "0"
        $env:GGML_MTP_DYN_D2T = "0"
    } else {
        $env:GGML_MTP_VOCAB_LIMIT = "32768"
        $env:GGML_MTP_VOCAB_CYR = "0"
        $env:GGML_MTP_DYN_D2T = "1"
        $env:GGML_MTP_D2T_V0 = "32768"
        $env:GGML_MTP_D2T_V1 = "16384"
    }
} else {
    $env:GGML_TARGET_VOCAB_LIMIT = "0"
    if ($FullMtpVocab) {
        $env:GGML_MTP_VOCAB_LIMIT = "0"
        $env:GGML_MTP_VOCAB_CYR = "0"
        $env:GGML_MTP_DYN_D2T = "0"
    } else {
        $env:GGML_MTP_VOCAB_LIMIT = "65536"
        $env:GGML_MTP_VOCAB_CYR = "12288"
        $env:GGML_MTP_DYN_D2T = "1"
        $env:GGML_MTP_D2T_V0 = "65536"
        $env:GGML_MTP_D2T_V1 = "16384"
    }
}

if ($Fast) {
    # Lenient MTP accept (0.50) works best with greedy drafts (MTP_PROB=0, MTP_SURVIVAL=0) + Dynamic-d2t
    $env:GGML_MTP_PROB = "0"
    $env:GGML_MTP_SURVIVAL = "0"
} else {
    # Desktop 32 GB RAM: MTP_PROB=1 (+4.8% at temp=1.0) + Dynamic-d2t (-28% MTP ms),
    # MTP_SURVIVAL=0 (laptop NVMe surv_cost cuts Code drafts early on 32 GB Desktop RAM)
    $env:GGML_MTP_PROB = "1"
    $env:GGML_MTP_PROB_PMIN_SCALE = "1.00"
    $env:GGML_MTP_PROB_TEMP_SCALE = "0.85"
    $env:GGML_MTP_SURVIVAL = "0"
}

$env:KMP_BLOCKTIME = "infinite"
Remove-Item Env:GGML_WIN_MLOCK_MIB, Env:OMP_WAIT_POLICY, Env:OMP_PROC_BIND, Env:OMP_PLACES -ErrorAction SilentlyContinue

$ikArgs = @(
    "-m", "`"$ModelPath`""
    "--host", "127.0.0.1"
    "--port", "$Port"
    "--jinja"
    "-ngl", "0"
    "-t", "$Threads"
    "-tb", "$BatchThreads"
    "-td", "$DraftThreads"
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
    "-b", "512"
    "-ub", "512"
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
if ($NoPromptCache) {
    $ikArgs += @("--ctx-checkpoints", "0")
} else {
    $ckptDir = Join-Path $env:TEMP "qwen4_ctx_ckpts"
    New-Item -ItemType Directory -Force -Path $ckptDir | Out-Null
    $ikArgs += @("--ctx-checkpoints", "4", "--ctx-ckpt-live-n", "1", "--ctx-ckpt-spill-dir", "`"$ckptDir`"")
}
if ($Fast -and -not $UseExFold) {
    $ikArgs += @("-ser", "5,0.40")
}
if ($ReasoningEffort -ne "") {
    $ikArgs += @("--reasoning-effort", $ReasoningEffort)
}
if ($NoWebUI) {
    $ikArgs += @("--webui", "none")
}

Write-Host "Starting Desktop PGO server ($ExePath, -t $Threads, -tb $BatchThreads, -td $DraftThreads, -c $Ctx) ..."
$p = Start-Process -FilePath $ExePath -WorkingDirectory $BinDir -ArgumentList $ikArgs -NoNewWindow -PassThru
try { $p.PriorityClass = 'AboveNormal' } catch {}
$p.WaitForExit()
