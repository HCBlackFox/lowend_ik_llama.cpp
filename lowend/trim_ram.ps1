param(
    [switch]$Quiet
)

$ErrorActionPreference = "SilentlyContinue"

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;

public static class WinRamTrimmer {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern IntPtr OpenProcess(uint access, bool inherit, int pid);

    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern bool CloseHandle(IntPtr h);

    [DllImport("psapi.dll", SetLastError = true)]
    public static extern bool EmptyWorkingSet(IntPtr hProcess);

    [DllImport("advapi32.dll", SetLastError = true)]
    public static extern bool OpenProcessToken(IntPtr hProcess, uint access, out IntPtr hToken);

    [DllImport("advapi32.dll", SetLastError = true, CharSet = CharSet.Ansi)]
    public static extern bool LookupPrivilegeValueA(string sys, string name, out long luid);

    [StructLayout(LayoutKind.Sequential)]
    public struct TOKEN_PRIVILEGES {
        public uint PrivilegeCount;
        public long Luid;
        public uint Attributes;
    }

    [DllImport("advapi32.dll", SetLastError = true)]
    public static extern bool AdjustTokenPrivileges(IntPtr hToken, bool disableAll, ref TOKEN_PRIVILEGES newState, uint bufLen, IntPtr prev, IntPtr retLen);

    [DllImport("kernel32.dll")]
    public static extern IntPtr GetCurrentProcess();

    [DllImport("ntdll.dll")]
    public static extern int NtSetSystemInformation(int infoClass, ref uint info, int infoLen);

    public static void EnablePrivilege(string privName) {
        IntPtr tok;
        if (!OpenProcessToken(GetCurrentProcess(), 0x0020 | 0x0008, out tok)) return;
        long luid;
        if (LookupPrivilegeValueA(null, privName, out luid)) {
            TOKEN_PRIVILEGES tp = new TOKEN_PRIVILEGES { PrivilegeCount = 1, Luid = luid, Attributes = 2 };
            AdjustTokenPrivileges(tok, false, ref tp, 0, IntPtr.Zero, IntPtr.Zero);
        }
        CloseHandle(tok);
    }

    public static bool TrimPid(int pid) {
        // PROCESS_QUERY_LIMITED_INFORMATION (0x1000) | PROCESS_SET_QUOTA (0x0100)
        IntPtr h = OpenProcess(0x1100, false, pid);
        if (h == IntPtr.Zero) return false;
        bool ok = EmptyWorkingSet(h);
        CloseHandle(h);
        return ok;
    }

    public static void FlushModifiedAndStandby() {
        // SystemMemoryListInformation = 80
        // 3 = MemoryFlushModifiedList, 4 = MemoryPurgeStandbyList
        uint cmd = 3;
        NtSetSystemInformation(80, ref cmd, 4);
    }
}
"@ -Language CSharp

if ($isAdmin) {
    [WinRamTrimmer]::EnablePrivilege("SeDebugPrivilege")
    [WinRamTrimmer]::EnablePrivilege("SeProfileSingleProcessPrivilege")
}

$mBefore = Get-CimInstance Win32_PerfRawData_PerfOS_Memory
$availBefore = [math]::Round($mBefore.AvailableBytes / 1MB, 0)

# Never trim critical Windows kernel/session processes or llama-server itself
$skip = @("Idle", "System", "Registry", "Secure System", "smss", "csrss", "wininit", "services", "lsass", "Memory Compression", "llama-server", "llama-server-opt")
$myPid = $PID
$trimmed = 0
$reclaimedEst = 0

foreach ($proc in (Get-Process)) {
    if ($proc.Id -le 4 -or $proc.Id -eq $myPid) { continue }
    if ($skip -contains $proc.ProcessName) { continue }
    $ws = $proc.WorkingSet64
    if ($ws -lt 4MB) { continue }
    if ([WinRamTrimmer]::TrimPid($proc.Id)) {
        $trimmed++
        $reclaimedEst += $ws
    }
}

if ($isAdmin) {
    [WinRamTrimmer]::FlushModifiedAndStandby()
}

Start-Sleep -Milliseconds 400
$mAfter = Get-CimInstance Win32_PerfRawData_PerfOS_Memory
$availAfter = [math]::Round($mAfter.AvailableBytes / 1MB, 0)
$delta = $availAfter - $availBefore

if (-not $Quiet) {
    $mode = if ($isAdmin) { "Admin" } else { "User (run as Admin to trim all background services)" }
    Write-Host ("RAM Trim [$mode]: trimmed $trimmed processes | Available RAM: $availBefore -> $availAfter MiB ({0:+#;-#;0} MiB)" -f $delta) -ForegroundColor Cyan
}
