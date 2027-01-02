#include "ggml-moe-dio.h"
#if defined(GGML_USE_IQK_MULMAT)
#include "iqk/iqk_mul_mat.h"
#endif

#include <algorithm>
#include <atomic>
#include <bitset>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#endif

namespace {

static constexpr size_t DIO_ALIGN       = 4096;
static constexpr size_t DIO_MAX_SLOT_SZ = 4u * 1024u * 1024u; // 4 MiB safety cap per expert slot
static constexpr int    DIO_MAX_SLOTS   = 64;
static constexpr int    DIO_MAX_TASKS   = 2048;
static constexpr int    DIO_MAX_EXPERTS = 512;

static inline size_t round_up_4k(size_t v) {
    return (v + (DIO_ALIGN - 1)) & ~(DIO_ALIGN - 1);
}

static inline uint64_t round_down_4k_u64(uint64_t v) {
    return v & ~(uint64_t)(DIO_ALIGN - 1);
}

struct dio_config {
    int enabled      = 0;
    int min_nt       = 128;
    int max_tok      = 8;
    int min_free_mib = 400;
    int hyst_mib     = 400;
    int standby_us   = 60;
    int qd           = 6;
    int debug        = 0;

    dio_config() { load(); }

    void load() {
        auto read_int = [](const char * name, int def) -> int {
            const char * e = std::getenv(name);
            return (e != nullptr && e[0] != '\0') ? std::atoi(e) : def;
        };
        enabled      = read_int("GGML_PP_MOE_DIO", 0);
        min_nt       = std::max(0, read_int("GGML_PP_MOE_DIO_MIN_NT", 128));
        max_tok      = read_int("GGML_PP_MOE_DIO_MAX_TOK", 8);
        min_free_mib = read_int("GGML_PP_MOE_DIO_MIN_FREE_MIB", 400);
        hyst_mib     = read_int("GGML_PP_MOE_DIO_HYST_MIB", 400);
        standby_us   = read_int("GGML_PP_MOE_DIO_STANDBY_US", 60);
        qd           = read_int("GGML_PP_MOE_DIO_QD", 6);
        debug        = read_int("GGML_PP_MOE_DIO_DEBUG", 0);
        if (min_free_mib < 0) min_free_mib = 0;
        if (hyst_mib < 0)     hyst_mib = 0;
        if (standby_us < 0)   standby_us = 0;
        if (qd < 1)  qd = 1;
        if (qd > 16) qd = 16;
    }
};

// Platform file handle wrapper
#if defined(_WIN32)
using dio_handle_t = HANDLE;
static const dio_handle_t DIO_INVALID_HANDLE = INVALID_HANDLE_VALUE;

static dio_handle_t open_dio_handle(const std::string & path, bool * used_direct_out) {
    if (used_direct_out) *used_direct_out = false;
    const DWORD flags = FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
    HANDLE h = INVALID_HANDLE_VALUE;
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, NULL, 0);
    if (wlen > 0) {
        std::vector<wchar_t> wpath((size_t)wlen);
        if (MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen) > 0) {
            h = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                            NULL, OPEN_EXISTING, flags, NULL);
        }
    }
    if (h == INVALID_HANDLE_VALUE) {
        h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                        NULL, OPEN_EXISTING, flags, NULL);
    }
    if (h != INVALID_HANDLE_VALUE && used_direct_out) {
        *used_direct_out = true;
    }
    return h;
}

static void close_dio_handle(dio_handle_t h) {
    if (h != INVALID_HANDLE_VALUE && h != NULL) {
        CloseHandle(h);
    }
}

static uint8_t * alloc_aligned_4k(size_t total_bytes) {
    void * p = VirtualAlloc(NULL, total_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    return static_cast<uint8_t *>(p);
}

static void free_aligned_4k(uint8_t * ptr) {
    if (ptr) {
        VirtualFree(ptr, 0, MEM_RELEASE);
    }
}

// Dynamically resolved K32QueryWorkingSetEx (kernel32.dll on Win7+, psapi.dll fallback) — zero extra link libs!
typedef BOOL (WINAPI *PFN_QueryWorkingSetEx)(HANDLE, PVOID, DWORD);

static PFN_QueryWorkingSetEx resolve_query_ws_ex() {
    static std::atomic<int> state{0}; // 0=uninit, 1=init
    static PFN_QueryWorkingSetEx fn = nullptr;
    if (state.load(std::memory_order_acquire) == 0) {
        PFN_QueryWorkingSetEx found = nullptr;
        HMODULE k32 = GetModuleHandleA("kernel32.dll");
        if (k32) {
            found = reinterpret_cast<PFN_QueryWorkingSetEx>(GetProcAddress(k32, "K32QueryWorkingSetEx"));
        }
        if (!found) {
            HMODULE psapi = LoadLibraryA("psapi.dll");
            if (psapi) {
                found = reinterpret_cast<PFN_QueryWorkingSetEx>(GetProcAddress(psapi, "QueryWorkingSetEx"));
            }
        }
        fn = found;
        state.store(1, std::memory_order_release);
    }
    return fn;
}

// Probe 3 pages (first, middle, last) per active expert in ONE batched OS call.
// Note: QueryWorkingSetEx reports Valid == 1 only for pages in this process's Working Set
// (not the OS Standby List on a cold process start — ideal for persistent llama-server).
static void os_probe_residency(
        const void * base_ptr, size_t stride, size_t raw_len,
        const int * active_exps, int n_active,
        uint8_t * is_resident_out) {
    PFN_QueryWorkingSetEx fn = resolve_query_ws_ex();
    if (!fn || n_active <= 0 || raw_len == 0) {
        for (int i = 0; i < n_active; ++i) is_resident_out[i] = 1;
        return;
    }

    PSAPI_WORKING_SET_EX_INFORMATION probes[DIO_MAX_EXPERTS * 3];
    const int n_lim = std::min(n_active, DIO_MAX_EXPERTS);
    const uintptr_t base = reinterpret_cast<uintptr_t>(base_ptr);
    const size_t mid_off  = raw_len / 2;
    const size_t last_off = raw_len - 1;

    for (int i = 0; i < n_lim; ++i) {
        const uintptr_t eb = base + (size_t)active_exps[i] * stride;
        probes[i * 3 + 0].VirtualAddress = reinterpret_cast<PVOID>(eb & ~(uintptr_t)(DIO_ALIGN - 1));
        probes[i * 3 + 0].VirtualAttributes.Flags = 0;
        probes[i * 3 + 1].VirtualAddress = reinterpret_cast<PVOID>((eb + mid_off) & ~(uintptr_t)(DIO_ALIGN - 1));
        probes[i * 3 + 1].VirtualAttributes.Flags = 0;
        probes[i * 3 + 2].VirtualAddress = reinterpret_cast<PVOID>((eb + last_off) & ~(uintptr_t)(DIO_ALIGN - 1));
        probes[i * 3 + 2].VirtualAttributes.Flags = 0;
    }

    const DWORD cb = (DWORD)((size_t)n_lim * 3 * sizeof(PSAPI_WORKING_SET_EX_INFORMATION));
    if (!fn(GetCurrentProcess(), probes, cb)) {
        for (int i = 0; i < n_active; ++i) is_resident_out[i] = 1;
        return;
    }

    for (int i = 0; i < n_lim; ++i) {
        const bool v0 = (probes[i * 3 + 0].VirtualAttributes.Flags & (ULONG_PTR)1u) != 0;
        const bool v1 = (probes[i * 3 + 1].VirtualAttributes.Flags & (ULONG_PTR)1u) != 0;
        const bool v2 = (probes[i * 3 + 2].VirtualAttributes.Flags & (ULONG_PTR)1u) != 0;
        is_resident_out[i] = (v0 && v1 && v2) ? 1 : 0;
    }
    for (int i = n_lim; i < n_active; ++i) is_resident_out[i] = 1;
}

static uint64_t os_avail_phys_mib() {
    MEMORYSTATUSEX ms;
    std::memset(&ms, 0, sizeof(ms));
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) {
        return 4096; // conservative healthy fallback on API failure
    }
    return (uint64_t)(ms.ullAvailPhys / (1024ULL * 1024ULL));
}

static uint64_t os_now_ns() {
    static LARGE_INTEGER freq = []() {
        LARGE_INTEGER f;
        if (!QueryPerformanceFrequency(&f) || f.QuadPart <= 0) {
            f.QuadPart = 10000000LL;
        }
        return f;
    }();
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    const uint64_t q = (uint64_t)now.QuadPart;
    const uint64_t f = (uint64_t)freq.QuadPart;
    return (q / f) * 1000000000ULL + ((q % f) * 1000000000ULL) / f;
}

#elif defined(__linux__)
using dio_handle_t = int;
static constexpr dio_handle_t DIO_INVALID_HANDLE = -1;

static dio_handle_t open_dio_handle(const std::string & path, bool * used_direct_out) {
    if (used_direct_out) *used_direct_out = false;
#ifdef O_DIRECT
    int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        if (used_direct_out) *used_direct_out = true;
        return fd;
    }
#endif
    // Fallback for filesystems that do not support O_DIRECT (e.g. tmpfs / container overlay)
    int fd_buf = ::open(path.c_str(), O_RDONLY);
    return fd_buf;
}

static void close_dio_handle(dio_handle_t fd) {
    if (fd >= 0) {
        ::close(fd);
    }
}

static uint8_t * alloc_aligned_4k(size_t total_bytes) {
    void * p = nullptr;
    if (::posix_memalign(&p, DIO_ALIGN, total_bytes) != 0) {
        return nullptr;
    }
    return static_cast<uint8_t *>(p);
}

static void free_aligned_4k(uint8_t * ptr) {
    std::free(ptr);
}

static void os_probe_residency(
        const void * base_ptr, size_t stride, size_t raw_len,
        const int * active_exps, int n_active,
        uint8_t * is_resident_out) {
    if (n_active <= 0 || raw_len == 0) {
        for (int i = 0; i < n_active; ++i) is_resident_out[i] = 1;
        return;
    }
    const long pg = ::sysconf(_SC_PAGESIZE);
    const size_t page_sz = (pg > 0) ? (size_t)pg : DIO_ALIGN;
    const uintptr_t mask = ~(uintptr_t)(page_sz - 1);
    const uintptr_t base = reinterpret_cast<uintptr_t>(base_ptr);
    const size_t mid_off  = raw_len / 2;
    const size_t last_off = raw_len - 1;

    for (int i = 0; i < n_active; ++i) {
        const uintptr_t eb = base + (size_t)active_exps[i] * stride;
        const uintptr_t addrs[3] = {
            eb & mask,
            (eb + mid_off) & mask,
            (eb + last_off) & mask,
        };
        bool all_in = true;
        for (int p = 0; p < 3; ++p) {
            unsigned char vec = 0;
            if (::mincore(reinterpret_cast<void *>(addrs[p]), page_sz, &vec) != 0 || (vec & 1u) == 0) {
                all_in = false;
                break;
            }
        }
        is_resident_out[i] = all_in ? 1 : 0;
    }
}

static uint64_t os_avail_phys_mib() {
    FILE * f = std::fopen("/proc/meminfo", "r");
    if (!f) return 4096;
    char line[256];
    uint64_t avail_kib = 0;
    bool found = false;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            unsigned long long v = 0;
            if (std::sscanf(line + 13, "%llu", &v) == 1) {
                avail_kib = (uint64_t)v;
                found = true;
            }
            break;
        }
    }
    std::fclose(f);
    return found ? (avail_kib / 1024ULL) : 4096;
}

static uint64_t os_now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

#else
using dio_handle_t = int;
static constexpr dio_handle_t DIO_INVALID_HANDLE = -1;
static dio_handle_t open_dio_handle(const std::string &, bool * u) { if (u) *u = false; return -1; }
static void close_dio_handle(dio_handle_t) {}
static uint8_t * alloc_aligned_4k(size_t) { return nullptr; }
static void free_aligned_4k(uint8_t *) {}
static void os_probe_residency(const void *, size_t, size_t, const int *, int n, uint8_t * out) {
    for (int i = 0; i < n; ++i) out[i] = 1;
}
static uint64_t os_avail_phys_mib() { return 4096; }
static uint64_t os_now_ns() { return 0; }
#endif

static inline void resolve_role_addr(
        const void * role_base, size_t stride, size_t role_bytes, int exp_id,
        uintptr_t * out_ptr, size_t * out_len) {
    const void * src = static_cast<const char *>(role_base) + (size_t)exp_id * stride;
#if defined(GGML_USE_IQK_MULMAT)
    size_t nib_bytes = 0;
    if (const void * nib = iqk_iq3s_nibble_probe_ptr(src, &nib_bytes)) {
        *out_ptr = reinterpret_cast<uintptr_t>(nib);
        *out_len = nib_bytes;
        return;
    }
#endif
    *out_ptr = reinterpret_cast<uintptr_t>(src);
    *out_len = role_bytes;
}

static void os_probe_residency_roles(
        const void * up_data,   size_t up_bytes,
        const void * gate_data, size_t gate_bytes,
        const void * down_data, size_t down_bytes,
        size_t stride,
        const int * active_exps, int n_active,
        uint8_t * is_resident_out) {
#if defined(_WIN32)
    if (n_active <= 0) return;
    static const auto fn = []() -> BOOL (WINAPI *)(HANDLE, PVOID, DWORD) {
        HMODULE hm = GetModuleHandleA("psapi.dll");
        if (!hm) hm = LoadLibraryA("psapi.dll");
        if (hm) {
            auto p = reinterpret_cast<BOOL (WINAPI *)(HANDLE, PVOID, DWORD)>(
                GetProcAddress(hm, "QueryWorkingSetEx"));
            if (p) return p;
        }
        HMODULE hk = GetModuleHandleA("kernel32.dll");
        return hk ? reinterpret_cast<BOOL (WINAPI *)(HANDLE, PVOID, DWORD)>(
            GetProcAddress(hk, "K32QueryWorkingSetEx")) : nullptr;
    }();
    if (!fn) {
        for (int i = 0; i < n_active; ++i) is_resident_out[i] = 1;
        return;
    }
    PSAPI_WORKING_SET_EX_INFORMATION probes[DIO_MAX_EXPERTS * 3];
    const int n_lim = std::min(n_active, DIO_MAX_EXPERTS);
    for (int i = 0; i < n_lim; ++i) {
        const int e = active_exps[i];
        uintptr_t p0, p1, p2;
        size_t l0, l1, l2;
        resolve_role_addr(up_data,   stride, up_bytes,   e, &p0, &l0);
        resolve_role_addr(gate_data, stride, gate_bytes, e, &p1, &l1);
        resolve_role_addr(down_data, stride, down_bytes, e, &p2, &l2);
        probes[i * 3 + 0].VirtualAddress = reinterpret_cast<PVOID>(p0 & ~(uintptr_t)(DIO_ALIGN - 1));
        probes[i * 3 + 0].VirtualAttributes.Flags = 0;
        probes[i * 3 + 1].VirtualAddress = reinterpret_cast<PVOID>((p1 + l1 / 2) & ~(uintptr_t)(DIO_ALIGN - 1));
        probes[i * 3 + 1].VirtualAttributes.Flags = 0;
        probes[i * 3 + 2].VirtualAddress = reinterpret_cast<PVOID>((p2 + (l2 ? l2 - 1 : 0)) & ~(uintptr_t)(DIO_ALIGN - 1));
        probes[i * 3 + 2].VirtualAttributes.Flags = 0;
    }
    const DWORD cb = (DWORD)((size_t)n_lim * 3 * sizeof(PSAPI_WORKING_SET_EX_INFORMATION));
    if (!fn(GetCurrentProcess(), probes, cb)) {
        for (int i = 0; i < n_active; ++i) is_resident_out[i] = 1;
        return;
    }
    for (int i = 0; i < n_lim; ++i) {
        const bool v0 = (probes[i * 3 + 0].VirtualAttributes.Flags & (ULONG_PTR)1u) != 0;
        const bool v1 = (probes[i * 3 + 1].VirtualAttributes.Flags & (ULONG_PTR)1u) != 0;
        const bool v2 = (probes[i * 3 + 2].VirtualAttributes.Flags & (ULONG_PTR)1u) != 0;
        is_resident_out[i] = (v0 && v1 && v2) ? 1 : 0;
    }
    for (int i = n_lim; i < n_active; ++i) is_resident_out[i] = 1;
#elif defined(__linux__)
    const long pg = ::sysconf(_SC_PAGESIZE);
    const size_t page_sz = (pg > 0) ? (size_t)pg : DIO_ALIGN;
    const uintptr_t mask = ~(uintptr_t)(page_sz - 1);
    for (int i = 0; i < n_active; ++i) {
        const int e = active_exps[i];
        uintptr_t p0, p1, p2;
        size_t l0, l1, l2;
        resolve_role_addr(up_data,   stride, up_bytes,   e, &p0, &l0);
        resolve_role_addr(gate_data, stride, gate_bytes, e, &p1, &l1);
        resolve_role_addr(down_data, stride, down_bytes, e, &p2, &l2);
        const uintptr_t addrs[3] = {
            p0 & mask,
            (p1 + l1 / 2) & mask,
            (p2 + (l2 ? l2 - 1 : 0)) & mask,
        };
        bool all_in = true;
        for (int p = 0; p < 3; ++p) {
            unsigned char vec = 0;
            if (::mincore(reinterpret_cast<void *>(addrs[p]), page_sz, &vec) != 0 || (vec & 1u) == 0) {
                all_in = false;
                break;
            }
        }
        is_resident_out[i] = all_in ? 1 : 0;
    }
#else
    (void)up_data; (void)up_bytes; (void)gate_data; (void)gate_bytes;
    (void)down_data; (void)down_bytes; (void)stride; (void)active_exps;
    for (int i = 0; i < n_active; ++i) is_resident_out[i] = 1;
#endif
}

static bool os_probe_standby_warm_roles(
        const void * up_data,   size_t up_bytes,
        const void * gate_data, size_t gate_bytes,
        const void * down_data, size_t down_bytes,
        size_t stride,
        const int * sample_exps, int n_samples,
        uint64_t threshold_us) {
    if (!up_data || !gate_data || !down_data || !sample_exps || n_samples <= 0 || threshold_us == 0) {
        return false;
    }
    const uint64_t threshold_ns = threshold_us * 1000ULL;
    for (int i = 0; i < n_samples; ++i) {
        const int e = sample_exps[i];
        uintptr_t p0, p1, p2;
        size_t l0, l1, l2;
        resolve_role_addr(up_data,   stride, up_bytes,   e, &p0, &l0);
        resolve_role_addr(gate_data, stride, gate_bytes, e, &p1, &l1);
        resolve_role_addr(down_data, stride, down_bytes, e, &p2, &l2);
        if (l0 < 8 * DIO_ALIGN || l1 < 8 * DIO_ALIGN || l2 < 8 * DIO_ALIGN) return false;
        const uint64_t t0 = os_now_ns();
        (void)*reinterpret_cast<const volatile uint8_t *>(p0 + l0 / 4);
        (void)*reinterpret_cast<const volatile uint8_t *>(p1 + (l1 / 8) * 5);
        (void)*reinterpret_cast<const volatile uint8_t *>(p2 + (l2 / 8) * 7);
        const uint64_t dt = os_now_ns() - t0;
        if (dt > threshold_ns) {
            return false;
        }
    }
    return true;
}

// Never touch the first/middle/last pages used for residency. Otherwise this
// timing probe can itself make a streamed expert look resident on the next pass.
static bool os_probe_standby_warm(
        const void * base_ptr, size_t stride, size_t raw_len,
        const int * sample_exps, int n_samples,
        uint64_t threshold_us) {
    if (!base_ptr || raw_len < 16 * DIO_ALIGN || !sample_exps || n_samples <= 0 || threshold_us == 0) {
        return false;
    }
    const uint64_t threshold_ns = threshold_us * 1000ULL;
    const uintptr_t base = reinterpret_cast<uintptr_t>(base_ptr);
    const size_t offsets[] = {raw_len / 4, (raw_len / 8) * 5, (raw_len / 8) * 7};
    for (int i = 0; i < n_samples; ++i) {
        const uintptr_t eb = base + (size_t)sample_exps[i] * stride;
        const uint64_t t0 = os_now_ns();
        for (size_t off : offsets) {
            (void)*reinterpret_cast<const volatile uint8_t *>(eb + off);
            if (os_now_ns() - t0 >= threshold_ns) return false;
        }
    }
    return true;
}

using expert_mask = std::bitset<DIO_MAX_EXPERTS>;
struct layer_history {
    size_t offset;
    expert_mask active;
};

struct mapping_entry {
    uintptr_t    base = 0;
    size_t       size = 0;
    std::string  path;
    dio_handle_t handle = DIO_INVALID_HANDLE;
    bool         open_attempted = false;
    bool         used_direct    = false;
    std::vector<layer_history> history;
};

enum slot_state : uint8_t {
    SLOT_FREE    = 0,
    SLOT_READING = 1,
    SLOT_READY   = 2,
    SLOT_FAILED  = 3,
};

struct dio_slot {
    uint8_t   * buf              = nullptr; // aligned slice of layer scratch or private ring
    slot_state  state            = SLOT_FREE;
    int         dio_idx          = -1;
    int         exp_id           = -1;
    int         remaining_chunks = 0;
    uint64_t    aligned_off      = 0;
    size_t      lead_pad         = 0;
    size_t      min_valid        = 0;
    size_t      aligned_len      = 0;
#if defined(_WIN32)
    OVERLAPPED  ov               = {};
    HANDLE      h_event          = NULL;
#elif defined(__linux__)
    bool        io_done          = false;
    size_t      io_bytes         = 0;
    int         io_err           = 0;
#endif
};

struct dio_expert_meta {
    int exp_id   = -1;
    int n_chunks = 0;
    int slot     = -1; // index into slots[], or -1 if unsubmitted / released
};

} // namespace

struct ggml_moe_dio_session {
    std::mutex mtx;

    // Active layer geometry
    std::atomic<const void *> active_key{nullptr};
    dio_handle_t   h_file        = DIO_INVALID_HANDLE;
    uint64_t       base_file_off = 0;
    size_t         mapping_size  = 0;
    size_t         stride        = 0;
    size_t         raw_len       = 0;
    size_t         up_rel        = 0;
    size_t         gate_rel      = 0;
    size_t         down_rel      = 0;
    bool           has_gate      = false;
    int            qd            = 6;

    // Deterministic per-layer ordered task list built on ith == 0
    struct ggml_moe_dio_task tasks[DIO_MAX_TASKS];
    int            n_tasks = 0;

    // Cold DIO experts in strict submission order
    dio_expert_meta dio_exps[DIO_MAX_EXPERTS];
    int             n_dio_exps = 0;
    int16_t         exp_to_dio_idx[DIO_MAX_EXPERTS];

    // Only overflow storage and event handles persist between layers.
    uint8_t       * ring_mem   = nullptr;
    size_t          private_bytes = 0;
    std::condition_variable slot_available;
    size_t          slot_bytes = 0;
    int             num_slots  = 0;
    dio_slot        slots[DIO_MAX_SLOTS];

    int               next_submit_idx = 0;
    int               in_flight       = 0;
    int               free_slots      = 0;
    std::atomic<bool> has_pending_io{false};

#if defined(__linux__)
    // Linux async pread worker pool simulating overlapped DMA for full concurrency testing
    std::mutex               io_mtx;
    std::condition_variable  io_cv;
    std::condition_variable  cv_done;
    std::deque<int>          io_queue;
    std::vector<std::thread> io_workers;
    bool                     io_stop = false;
#endif

    // Hysteresis latch for AvailPhys low-RAM gate (prevents OS WS-trim oscillation)
    bool low_ram_latched   = false;

    // Per-layer diagnostics
    int layer_res_cnt      = 0;
    int layer_mmap_cnt     = 0;
    int layer_dio_cnt      = 0;
    bool layer_low_ram     = false;
    bool layer_standby_skp = false;
    uint64_t layer_avail   = 0;

    // Cumulative observability stats
    struct ggml_moe_dio_stats stats = {};

    ~ggml_moe_dio_session() {
        shutdown();
    }

    void update_pending_flag_locked() {
        has_pending_io.store(next_submit_idx < n_dio_exps || in_flight > 0, std::memory_order_release);
    }

#if defined(__linux__)
    void ensure_linux_io_workers(int target_n) {
        if ((int)io_workers.size() >= target_n) return;
        std::lock_guard<std::mutex> lk(io_mtx);
        io_stop = false;
        while ((int)io_workers.size() < target_n) {
            io_workers.emplace_back([this]() { linux_io_worker_loop(); });
        }
    }

    void stop_linux_io_workers() {
        {
            std::lock_guard<std::mutex> lk(io_mtx);
            io_stop = true;
            io_queue.clear();
            io_cv.notify_all();
        }
        for (auto & t : io_workers) {
            if (t.joinable()) t.join();
        }
        io_workers.clear();
    }

    void linux_io_worker_loop() {
        while (true) {
            int s = -1;
            {
                std::unique_lock<std::mutex> lk(io_mtx);
                io_cv.wait(lk, [&]() { return io_stop || !io_queue.empty(); });
                if (io_stop && io_queue.empty()) return;
                s = io_queue.front();
                io_queue.pop_front();
            }

            // Read parameters snapshot (slot stays SLOT_READING until we set io_done)
            dio_slot & sl = slots[s];
            const int fd          = h_file;
            uint8_t * dst         = sl.buf;
            const size_t alen     = sl.aligned_len;
            const uint64_t aoff   = sl.aligned_off;

            // Strict 4 KiB Direct-I/O alignment invariant verification
            size_t total = 0;
            int err = 0;
            if (((uintptr_t)dst & (DIO_ALIGN - 1)) != 0 ||
                (aoff & (DIO_ALIGN - 1)) != 0 ||
                (alen & (DIO_ALIGN - 1)) != 0) {
                err = EINVAL;
            } else {
                while (total < alen) {
                    ssize_t n = ::pread(fd, dst + total, alen - total, (off_t)(aoff + total));
                    if (n > 0) {
                        total += (size_t)n;
                    } else if (n == 0) {
                        break; // EOF (valid if total >= sl.min_valid)
                    } else {
                        if (errno == EINTR) continue;
                        err = errno;
                        break;
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lk(mtx);
                sl.io_bytes = total;
                sl.io_err   = err;
                sl.io_done  = true;
            }
            cv_done.notify_all();
        }
    }
#endif

    bool ensure_ring_locked(int req_slots, size_t req_slot_bytes, void * scratch, size_t scratch_bytes) {
        if (req_slots > DIO_MAX_SLOTS || req_slot_bytes == 0 || req_slot_bytes > DIO_MAX_SLOT_SZ) {
            return false;
        }
        const size_t aligned_slot = round_up_4k(req_slot_bytes);
        if (in_flight > 0) return false;
        const size_t pad = (0 - reinterpret_cast<uintptr_t>(scratch)) & (DIO_ALIGN - 1);
        const size_t usable = scratch && scratch_bytes > pad ? scratch_bytes - pad : 0;
        const int borrowed = (int)std::min<size_t>(req_slots, usable / aligned_slot);
        // A short tail batch has less scratch. Reduce concurrency instead of
        // growing a permanent ring to compensate. Leave headroom in the 8 MiB
        // saved by the laptop's 512-token HC layout.
        constexpr size_t private_limit = 6u * 1024u * 1024u;
        const int owned = std::min(req_slots - borrowed, (int)(private_limit / aligned_slot));
        const size_t needed = (size_t)owned * aligned_slot;
        if (needed > private_bytes) {
            free_aligned_4k(ring_mem);
            ring_mem = alloc_aligned_4k(needed);
            private_bytes = ring_mem ? needed : 0;
            if (!ring_mem) return false;
        }
        num_slots = borrowed + owned;
        slot_bytes = aligned_slot;
        for (int i = 0; i < num_slots; ++i) {
#if defined(_WIN32)
            if (!slots[i].h_event) {
                slots[i].h_event = CreateEventA(NULL, TRUE, FALSE, NULL);
                if (!slots[i].h_event) return false;
            }
#endif
            slots[i].buf = i < borrowed ? static_cast<uint8_t *>(scratch) + pad + i * slot_bytes
                                        : ring_mem + (i - borrowed) * slot_bytes;
        }
        stats.ring_slots = std::max(stats.ring_slots, (uint64_t)num_slots);
        stats.ring_bytes = std::max(stats.ring_bytes, (uint64_t)num_slots * slot_bytes);
        stats.ring_private_bytes = private_bytes;
        return true;
    }

    int find_free_slot_locked() const {
        for (int i = 0; i < num_slots; ++i) {
            if (slots[i].state == SLOT_FREE) return i;
        }
        return -1;
    }

    void harvest_slot_locked(int s, bool ok, size_t bytes_read) {
        dio_slot & sl = slots[s];
        if (sl.state != SLOT_READING) return;
        --in_flight;
        if (ok && bytes_read >= sl.min_valid) {
            sl.state = SLOT_READY;
            stats.dio_bytes_read += bytes_read;
        } else {
            sl.state = SLOT_FAILED;
            stats.dio_reads_failed += 1;
        }
    }

    void poll_completions_locked() {
        if (in_flight <= 0) return;
        for (int i = 0; i < num_slots; ++i) {
            dio_slot & sl = slots[i];
            if (sl.state != SLOT_READING) continue;
#if defined(_WIN32)
            // Fast user-mode check before calling GetOverlappedResult: STATUS_PENDING == 0x103
            if ((ULONG_PTR)sl.ov.Internal == (ULONG_PTR)0x00000103ULL) {
                continue;
            }
            DWORD bytes = 0;
            BOOL got = GetOverlappedResult(h_file, &sl.ov, &bytes, FALSE);
            if (!got && GetLastError() == ERROR_IO_INCOMPLETE) {
                continue;
            }
            harvest_slot_locked(i, got != FALSE, (size_t)bytes);
#elif defined(__linux__)
            if (!sl.io_done) continue;
            harvest_slot_locked(i, sl.io_err == 0, sl.io_bytes);
#endif
        }
        update_pending_flag_locked();
    }

    bool submit_one_locked(int dio_idx) {
        int s = find_free_slot_locked();
        if (s < 0) return false;

        dio_slot & sl = slots[s];
        const int exp_id = dio_exps[dio_idx].exp_id;

        const uint64_t raw_off     = base_file_off + (uint64_t)exp_id * (uint64_t)stride;
        const uint64_t aligned_off = round_down_4k_u64(raw_off);
        const size_t   lead_pad    = (size_t)(raw_off - aligned_off);
        const size_t   min_valid   = lead_pad + raw_len;
        const size_t   aligned_len = round_up_4k(min_valid);

        sl.dio_idx          = dio_idx;
        sl.exp_id           = exp_id;
        sl.remaining_chunks = dio_exps[dio_idx].n_chunks;
        sl.aligned_off      = aligned_off;
        sl.lead_pad         = lead_pad;
        sl.min_valid        = min_valid;
        sl.aligned_len      = aligned_len;
        dio_exps[dio_idx].slot = s;
        --free_slots;

        if (aligned_len > slot_bytes || raw_off + raw_len > mapping_size || h_file == DIO_INVALID_HANDLE) {
            sl.state = SLOT_FAILED;
            stats.dio_reads_failed += 1;
            return true;
        }

        stats.dio_reads_issued += 1;

#if defined(_WIN32)
        std::memset(&sl.ov, 0, sizeof(sl.ov));
        sl.ov.Offset     = (DWORD)(aligned_off & 0xFFFFFFFFULL);
        sl.ov.OffsetHigh = (DWORD)(aligned_off >> 32);
        sl.ov.hEvent     = sl.h_event;
        ResetEvent(sl.h_event);

        BOOL ok = ReadFile(h_file, sl.buf, (DWORD)aligned_len, NULL, &sl.ov);
        if (ok) {
            // Synchronous completion on overlapped handle
            DWORD bytes = 0;
            BOOL got = GetOverlappedResult(h_file, &sl.ov, &bytes, FALSE);
            if (got && (size_t)bytes >= min_valid) {
                sl.state = SLOT_READY;
                stats.dio_bytes_read += bytes;
            } else {
                sl.state = SLOT_FAILED;
                stats.dio_reads_failed += 1;
            }
        } else {
            DWORD err = GetLastError();
            if (err == ERROR_IO_PENDING) {
                sl.state = SLOT_READING;
                ++in_flight;
            } else {
                sl.state = SLOT_FAILED;
                stats.dio_reads_failed += 1;
            }
        }
#elif defined(__linux__)
        sl.io_done  = false;
        sl.io_bytes = 0;
        sl.io_err   = 0;
        sl.state    = SLOT_READING;
        ++in_flight;
        {
            std::lock_guard<std::mutex> lk(io_mtx);
            io_queue.push_back(s);
        }
        io_cv.notify_one();
#else
        sl.state = SLOT_FAILED;
        stats.dio_reads_failed += 1;
#endif
        return true;
    }

    void submit_more_locked() {
        while (next_submit_idx < n_dio_exps && in_flight < qd && free_slots > 0) {
            if (!submit_one_locked(next_submit_idx)) break;
            ++next_submit_idx;
        }
        update_pending_flag_locked();
    }

    void drain_all_locked(std::unique_lock<std::mutex> & lock) {
        while (in_flight > 0) {
            poll_completions_locked();
            if (in_flight <= 0) break;
            int wait_s = -1;
            for (int i = 0; i < num_slots; ++i) {
                if (slots[i].state == SLOT_READING) {
                    wait_s = i;
                    break;
                }
            }
            if (wait_s < 0) break;
#if defined(_WIN32)
            HANDLE ev = slots[wait_s].h_event;
            lock.unlock();
            WaitForSingleObject(ev, INFINITE);
            lock.lock();
            if (slots[wait_s].state == SLOT_READING) {
                DWORD bytes = 0;
                BOOL got = GetOverlappedResult(h_file, &slots[wait_s].ov, &bytes, TRUE);
                harvest_slot_locked(wait_s, got != FALSE, (size_t)bytes);
            }
#elif defined(__linux__)
            cv_done.wait(lock, [&]() { return slots[wait_s].io_done || slots[wait_s].state != SLOT_READING; });
            if (slots[wait_s].state == SLOT_READING && slots[wait_s].io_done) {
                harvest_slot_locked(wait_s, slots[wait_s].io_err == 0, slots[wait_s].io_bytes);
            }
#else
            break;
#endif
        }
        for (int i = 0; i < num_slots; ++i) {
            slots[i].buf              = nullptr;
            slots[i].state            = SLOT_FREE;
            slots[i].dio_idx          = -1;
            slots[i].exp_id           = -1;
            slots[i].remaining_chunks = 0;
        }
        free_slots      = num_slots;
        in_flight       = 0;
        next_submit_idx = 0;
        n_dio_exps      = 0;
        active_key      = nullptr;
        update_pending_flag_locked();
    }

    void shutdown() {
        {
            std::unique_lock<std::mutex> lock(mtx);
            drain_all_locked(lock);
        }
#if defined(__linux__)
        stop_linux_io_workers();
#endif
#if defined(_WIN32)
        for (int i = 0; i < DIO_MAX_SLOTS; ++i) {
            if (slots[i].h_event) {
                CloseHandle(slots[i].h_event);
                slots[i].h_event = NULL;
            }
        }
#endif
        if (ring_mem) {
            free_aligned_4k(ring_mem);
            ring_mem = nullptr;
        }
        num_slots  = 0;
        slot_bytes = 0;
    }
};

namespace {

struct dio_global {
    std::mutex                 reg_mtx;
    std::vector<mapping_entry> mappings;
    dio_config                 cfg;
    ggml_moe_dio_session       session;

    // Optional test hooks (NULL in production)
    ggml_moe_dio_residency_probe_fn test_probe_fn    = nullptr;
    ggml_moe_dio_avail_mib_fn       test_avail_fn    = nullptr;
    void                          * test_user_data   = nullptr;
    ggml_moe_dio_standby_probe_fn   test_standby_fn  = nullptr;
    void                          * test_standby_ud  = nullptr;

    ~dio_global() {
        if (cfg.debug > 0 && session.stats.layers_total > 0) {
            const auto & st = session.stats;
            std::fprintf(stderr,
                "[GGML_PP_MOE_DIO] summary: layers=%llu dio_active=%llu standby_skip=%llu unpacked_fallback=%llu low_ram_layers=%llu | "
                "experts: resident=%llu mmap_cold=%llu dio_cold=%llu | "
                "dio_reads=%llu failed=%llu streamed=%.2f MiB waits=%llu | ring=%llu slots (%.2f MiB) "
                "short_skip=%llu promoted=%llu private_ring=%.2f MiB\n",
                (unsigned long long)st.layers_total,
                (unsigned long long)st.layers_dio_active,
                (unsigned long long)st.layers_standby_skip,
                (unsigned long long)st.layers_fallback_unpacked,
                (unsigned long long)st.layers_low_ram,
                (unsigned long long)st.experts_resident,
                (unsigned long long)st.experts_mmap_cold,
                (unsigned long long)st.experts_dio_cold,
                (unsigned long long)st.dio_reads_issued,
                (unsigned long long)st.dio_reads_failed,
                (double)st.dio_bytes_read / (1024.0 * 1024.0),
                (unsigned long long)st.dio_wait_stalls,
                (unsigned long long)st.ring_slots,
                (double)st.ring_bytes / (1024.0 * 1024.0),
                (unsigned long long)st.layers_short_skip,
                (unsigned long long)st.experts_promoted,
                (double)st.ring_private_bytes / (1024.0 * 1024.0));
        }
        session.shutdown();
        std::lock_guard<std::mutex> lk(reg_mtx);
        for (auto & m : mappings) {
            close_dio_handle(m.handle);
            m.handle = DIO_INVALID_HANDLE;
        }
        mappings.clear();
    }
};

static dio_global & get_dio() {
    static dio_global inst;
    return inst;
}

static bool find_and_open_mapping(
        const void * range_base, size_t range_bytes,
        dio_handle_t * handle_out, uint64_t * file_off_out, size_t * mapping_size_out, bool open_handle,
        expert_mask * active = nullptr) {
    auto & g = get_dio();
    std::lock_guard<std::mutex> lk(g.reg_mtx);
    const uintptr_t rb = reinterpret_cast<uintptr_t>(range_base);
    if (range_bytes == 0 || rb + range_bytes < rb) return false;

    for (auto & m : g.mappings) {
        if (rb >= m.base && (rb - m.base) + range_bytes <= m.size) {
            if (open_handle && !m.open_attempted) {
                m.open_attempted = true;
                m.handle = open_dio_handle(m.path, &m.used_direct);
            }
            if (open_handle && m.handle == DIO_INVALID_HANDLE) {
                return false;
            }
            *handle_out       = m.handle;
            *file_off_out     = (uint64_t)(rb - m.base);
            *mapping_size_out = m.size;
            // Exchange once per eligible layer, never on the second (open) lookup.
            // Each file offset has independent history, discarded on unmap.
            if (active) {
                const size_t offset = rb - m.base;
                auto it = std::find_if(m.history.begin(), m.history.end(),
                        [offset](const layer_history & h) { return h.offset == offset; });
                if (it == m.history.end()) {
                    m.history.push_back({offset, *active});
                    active->reset();
                } else {
                    std::swap(*active, it->active);
                }
            }
            return true;
        }
    }
    return false;
}

// Emit LPT-sorted tasks for a list of experts; chunks of the same expert are ALWAYS kept contiguous!
static void emit_tier_tasks(
        const std::vector<int> & exps,
        const int64_t          * matrix_row_counts,
        int                      tile_max,
        uint8_t                  cls,
        bool                     lpt_enabled,
        struct ggml_moe_dio_task * tasks_out,
        int                    & n_tasks,
        int                      max_tasks,
        dio_expert_meta        * dio_exps_out,
        int                    * n_dio_exps_out,
        int16_t                * exp_to_dio_idx_out) {
    std::vector<int> ordered = exps;
    if (lpt_enabled) {
        // Descending by token count; tie-break by ascending expert ID for monotonic NVMe LBA sweeps!
        std::sort(ordered.begin(), ordered.end(), [&](int a, int b) {
            const int64_t ca = matrix_row_counts[a];
            const int64_t cb = matrix_row_counts[b];
            if (ca != cb) return ca > cb;
            return a < b;
        });
    }

    for (int e : ordered) {
        const int cnt  = (int)matrix_row_counts[e];
        if (cnt <= 0) continue;
        const int n_ch = (cnt + tile_max - 1) / tile_max;
        if (n_tasks + n_ch > max_tasks) break;

        if (cls == GGML_MOE_DIO_CLS_DIO_COLD && dio_exps_out && n_dio_exps_out && exp_to_dio_idx_out) {
            const int didx = (*n_dio_exps_out)++;
            dio_exps_out[didx].exp_id   = e;
            dio_exps_out[didx].n_chunks = n_ch;
            dio_exps_out[didx].slot     = -1;
            exp_to_dio_idx_out[e]       = (int16_t)didx;
        }

        int off = 0;
        for (int c = 0; c < n_ch; ++c) {
            const int len = cnt / n_ch + (c < (cnt % n_ch) ? 1 : 0);
            tasks_out[n_tasks].exp      = (int16_t)e;
            tasks_out[n_tasks].off      = (int16_t)off;
            tasks_out[n_tasks].len      = (int16_t)len;
            tasks_out[n_tasks].cls      = cls;
            tasks_out[n_tasks].reserved = 0;
            ++n_tasks;
            off += len;
        }
    }
}

} // namespace

extern "C" {

void ggml_moe_dio_register_mapping(const void * base, size_t size, const char * path) {
    if (!base || size == 0 || !path || path[0] == '\0') return;
    auto & g = get_dio();
    std::lock_guard<std::mutex> lk(g.reg_mtx);
    const uintptr_t b = reinterpret_cast<uintptr_t>(base);
    for (auto & m : g.mappings) {
        if (m.base == b) {
            close_dio_handle(m.handle);
            m.size           = size;
            m.path           = path;
            m.handle         = DIO_INVALID_HANDLE;
            m.open_attempted = false;
            m.used_direct    = false;
            m.history.clear();
            return;
        }
    }
    mapping_entry e;
    e.base = b;
    e.size = size;
    e.path = path;
    g.mappings.push_back(std::move(e));
}

void ggml_moe_dio_unregister_mapping(const void * base) {
    if (!base) return;
    auto & g = get_dio();
    const uintptr_t b = reinterpret_cast<uintptr_t>(base);
    // The owner must keep its mapping alive through end_layer. Unloading
    // another model must never drain the active layer's reads or ring.
    std::lock_guard<std::mutex> slk(g.session.mtx);
    std::lock_guard<std::mutex> lk(g.reg_mtx);
    for (auto it = g.mappings.begin(); it != g.mappings.end(); ++it) {
        if (it->base == b) {
            close_dio_handle(it->handle);
            it->handle = DIO_INVALID_HANDLE;
            g.mappings.erase(it);
            return;
        }
    }
}

// ---------------------------------------------------------------------------------------------------
// Early load (GGML_MOE_EARLY_LOAD), see ggml-moe-dio.h
// ---------------------------------------------------------------------------------------------------
extern "C++" {
namespace {

struct early_loader {
    static constexpr int    MAX_RANGES = 64;        // mode 1/2: up to 3/expert; mode 3: batched ranges for whole layer
    static constexpr size_t MAX_GAP    = 64 * 1024; // packed files: read the padding too, as one range
    struct job {
        int64_t      t0;
        uint64_t     gen;
        int          n;
        const char * ptr[MAX_RANGES];
        size_t       len[MAX_RANGES];

        void add(const void * base, size_t stride, size_t bytes, int e) {
            if (!base || bytes == 0) return;
            const char * p = static_cast<const char *>(base) + (size_t)e * stride;
            if (n > 0) {
                const char * end = ptr[n - 1] + len[n - 1];
                if (p >= end && (size_t)(p - end) <= MAX_GAP) { len[n - 1] = (size_t)(p - ptr[n - 1]) + bytes; return; }
            }
            if (n < MAX_RANGES) {
                ptr[n] = p;
                len[n] = bytes;
                ++n;
            }
        }
    };

    int  mode = 0;
    bool stop = false;
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<job> queue;
    std::vector<std::thread> workers;
    std::atomic<uint32_t> touched{0};
    std::atomic<uint64_t> cur_gen{0};
    int      debug = 0;     // GGML_MOE_EARLY_DEBUG=1: print counters every 4000 layers
    int64_t  n_layers = 0, n_experts = 0, n_missing = 0, n_dropped = 0;
    std::atomic<int64_t> n_jobs{0}, wait_us{0}, call_us{0};

#if defined(_WIN32)
    struct range { PVOID addr; SIZE_T bytes; };  // WIN32_MEMORY_RANGE_ENTRY
    typedef BOOL (WINAPI *prefetch_t)(HANDLE, ULONG_PTR, range *, ULONG);
    prefetch_t fn = nullptr;
#endif

    early_loader() {
        const char * env = std::getenv("GGML_MOE_EARLY_LOAD");
        mode = env ? std::max(0, std::min(4, std::atoi(env))) : 0;
        if (mode == 0) return;
        debug = std::getenv("GGML_MOE_EARLY_DEBUG") ? 1 : 0;
#if defined(_WIN32)
        if (HMODULE k32 = GetModuleHandleA("kernel32.dll")) {
            fn = reinterpret_cast<prefetch_t>(reinterpret_cast<void *>(GetProcAddress(k32, "PrefetchVirtualMemory")));
        }
        if (!fn) { mode = 0; return; }
#elif !defined(__linux__)
        mode = 0;
        return;
#endif
        const char * nenv = std::getenv("GGML_MOE_EARLY_THREADS");
        const int def_n = (mode == 3) ? 2 : 4;
        const int n = mode >= 2 ? std::max(1, std::min(16, nenv ? std::atoi(nenv) : def_n)) : 0;
        for (int i = 0; i < n; ++i) workers.emplace_back([this]() { loop(); });
        std::fprintf(stderr, "moe early load: mode=%d threads=%d\n", mode, n);
    }

    ~early_loader() {
        { std::lock_guard<std::mutex> lk(mtx); stop = true; }
        cv.notify_all();
        for (auto & w : workers) if (w.joinable()) w.join();
    }

    static int64_t now_us() {
        return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    void run(const job & j) {
#if defined(_WIN32)
        range r[MAX_RANGES];
        for (int i = 0; i < j.n; ++i) r[i] = { const_cast<char *>(j.ptr[i]), j.len[i] };
        fn(GetCurrentProcess(), (ULONG_PTR)j.n, r, 0);
#elif defined(__linux__)
        for (int i = 0; i < j.n; ++i) {
            const uintptr_t p = reinterpret_cast<uintptr_t>(j.ptr[i]);
            const uintptr_t a = p & ~(uintptr_t)4095;
            ::madvise(reinterpret_cast<void *>(a), p + j.len[i] - a, MADV_WILLNEED);
        }
#endif
        if (mode == 2 || mode == 4) {
            uint32_t acc = 0;
            for (int i = 0; i < j.n; ++i) {
                for (size_t o = 0; o < j.len[i]; o += 4096) acc += *(const volatile uint8_t *)(j.ptr[i] + o);
            }
            touched.fetch_add(acc, std::memory_order_relaxed);
        }
    }

    void loop() {
#if defined(_WIN32)
        if (mode >= 3) {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
#endif
        for (;;) {
            job j;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [this]() { return stop || !queue.empty(); });
                if (stop) return;
                j = queue.front();
                queue.pop_front();
            }
            if (mode >= 3 && j.gen != cur_gen.load(std::memory_order_acquire)) {
                continue;
            }
            if (!debug) { run(j); continue; }
            const int64_t t1 = now_us();
            run(j);
            wait_us += t1 - j.t0;
            call_us += now_us() - t1;
            ++n_jobs;
        }
    }
};

early_loader & get_early_loader() {
    static early_loader inst;
    return inst;
}

} // namespace
} // extern "C++"

int ggml_moe_early_load_mode(void) {
    return get_early_loader().mode;
}

void ggml_moe_probe_residency(
        const void * base_ptr, size_t stride, size_t raw_len,
        const int  * active_exps, int n_active,
        uint8_t    * is_resident_out) {
    if (!base_ptr || stride == 0 || raw_len == 0 || !active_exps || n_active <= 0 || !is_resident_out) {
        if (is_resident_out && n_active > 0) std::memset(is_resident_out, 1, (size_t)n_active);
        return;
    }
    os_probe_residency(base_ptr, stride, raw_len, active_exps, n_active, is_resident_out);
}

void ggml_moe_early_load(
        const void * up_data,   size_t up_bytes,   size_t up_stride,
        const void * gate_data, size_t gate_bytes, size_t gate_stride,
        const void * down_data, size_t down_bytes, size_t down_stride,
        const int  * exps, int n, uint8_t * late) {
    auto & L = get_early_loader();
    if (L.mode == 0 || n <= 0 || n > DIO_MAX_EXPERTS) return;
    uint8_t in_ram[DIO_MAX_EXPERTS];
    std::memset(in_ram, 1, (size_t)n);
    // The residency probe takes one stride: probe each tensor on its own when the strides differ.
    const bool packed = up_stride == gate_stride && up_stride == down_stride;
    if (packed) {
        os_probe_residency_roles(up_data, up_bytes, gate_data, gate_bytes, down_data, down_bytes,
                                 up_stride, exps, n, in_ram);
    } else {
        uint8_t a[DIO_MAX_EXPERTS], b[DIO_MAX_EXPERTS];
        std::memset(a, 1, (size_t)n);
        std::memset(b, 1, (size_t)n);
        os_probe_residency_roles(up_data, up_bytes, up_data, up_bytes, up_data, up_bytes, up_stride, exps, n, in_ram);
        os_probe_residency_roles(gate_data, gate_bytes, gate_data, gate_bytes, gate_data, gate_bytes, gate_stride, exps, n, a);
        os_probe_residency_roles(down_data, down_bytes, down_data, down_bytes, down_data, down_bytes, down_stride, exps, n, b);
        for (int i = 0; i < n; ++i) in_ram[i] = in_ram[i] && a[i] && b[i];
    }

    const uint64_t gen = (L.mode >= 3) ? (L.cur_gen.fetch_add(1, std::memory_order_acq_rel) + 1) : 0;
    if (L.mode >= 3) {
        // Drop any stale queued jobs from earlier finished layers so background threads
        // work 100% on the current layer (eliminates 14-24 ms queue backlog!).
        std::lock_guard<std::mutex> lk(L.mtx);
        if (!L.queue.empty()) {
            L.n_dropped += (int64_t)L.queue.size();
            L.queue.clear();
        }
    }

    if (L.mode == 3) {
        // Mode 3: pack ALL missing experts of this layer into ONE batched PrefetchVirtualMemory job
        early_loader::job bj;
        bj.n   = 0;
        bj.gen = gen;
        bj.t0  = L.debug ? early_loader::now_us() : 0;
        for (int i = 0; i < n; ++i) {
            if (in_ram[i]) continue;
            late[exps[i]] = 1;
            ++L.n_missing;
            bj.add(up_data,   up_stride,   up_bytes,   exps[i]);
            bj.add(gate_data, gate_stride, gate_bytes, exps[i]);
            bj.add(down_data, down_stride, down_bytes, exps[i]);
        }
        if (bj.n > 0) {
            { std::lock_guard<std::mutex> lk(L.mtx); L.queue.push_back(bj); }
            L.cv.notify_one();
        }
    } else {
        for (int i = 0; i < n; ++i) {
            if (in_ram[i]) continue;
            late[exps[i]] = 1;
            ++L.n_missing;
            if (L.mode < 2) continue;
            early_loader::job j;
            j.n   = 0;
            j.gen = gen;
            j.t0  = L.debug ? early_loader::now_us() : 0;
            j.add(up_data,   up_stride,   up_bytes,   exps[i]);
            j.add(gate_data, gate_stride, gate_bytes, exps[i]);
            j.add(down_data, down_stride, down_bytes, exps[i]);
            { std::lock_guard<std::mutex> lk(L.mtx); L.queue.push_back(j); }
            L.cv.notify_one();
        }
    }
    if (L.debug) {
        L.n_experts += n;
        if (++L.n_layers % 4000 == 0) {
            const double jobs = (double)std::max<int64_t>(1, L.n_jobs.load());
            std::fprintf(stderr, "moe early load: layers=%lld experts=%.2f missing=%.3f per layer, queue %.0f us + call %.0f us per read (dropped=%lld)\n",
                    (long long)L.n_layers, (double)L.n_experts / L.n_layers, (double)L.n_missing / L.n_layers,
                    L.wait_us.load() / jobs, L.call_us.load() / jobs, (long long)L.n_dropped);
        }
    }
}

void ggml_moe_early_read(
        const void * up_data,   size_t up_bytes,   size_t up_stride,
        const void * gate_data, size_t gate_bytes, size_t gate_stride,
        const void * down_data, size_t down_bytes, size_t down_stride, int e) {
    auto & L = get_early_loader();
    early_loader::job j;
    j.n = 0;
    j.add(up_data,   up_stride,   up_bytes,   e);
    j.add(gate_data, gate_stride, gate_bytes, e);
    j.add(down_data, down_stride, down_bytes, e);
    if (!L.debug) { L.run(j); return; }
    const int64_t t0 = early_loader::now_us();
    L.run(j);
    L.call_us += early_loader::now_us() - t0;
    ++L.n_jobs;
}

bool ggml_moe_dio_enabled(void) {
    return get_dio().cfg.enabled > 0;
}

void ggml_moe_dio_reload_env(void) {
    auto & g = get_dio();
    std::lock_guard<std::mutex> lk(g.session.mtx);
    g.cfg.load();
    g.session.low_ram_latched = false;
    std::lock_guard<std::mutex> reg(g.reg_mtx);
    for (auto & m : g.mappings) m.history.clear();
}

void ggml_moe_dio_set_test_hooks(
        ggml_moe_dio_residency_probe_fn probe_fn,
        ggml_moe_dio_avail_mib_fn       avail_fn,
        void                          * user_data) {
    auto & g = get_dio();
    g.test_probe_fn  = probe_fn;
    g.test_avail_fn  = avail_fn;
    g.test_user_data = user_data;
}

void ggml_moe_dio_set_standby_hook(
        ggml_moe_dio_standby_probe_fn standby_fn,
        void                         * user_data) {
    auto & g = get_dio();
    g.test_standby_fn = standby_fn;
    g.test_standby_ud = user_data;
}

bool ggml_moe_dio_begin_layer(
        const void   * sync_key,
        const void   * up_data,   size_t up_bytes,   size_t up_nb2,
        const void   * gate_data, size_t gate_bytes, size_t gate_nb2,
        const void   * down_data, size_t down_bytes, size_t down_nb2,
        int            n_as, int64_t nt,
        const int64_t* matrix_row_counts,
        int            tile_max,
        int            nth,
        bool           lpt_enabled,
        void         * scratch, size_t scratch_bytes) {
    auto & g = get_dio();
    if (g.cfg.enabled <= 0 || !sync_key) {
        return false;
    }

    auto & sess = g.session;
    std::unique_lock<std::mutex> lock(sess.mtx);
    sess.stats.layers_total += 1;

    // Only one graph can own the shared ring. Concurrent graphs use mmap.
    if (sess.active_key != nullptr) return false;
    if (nt <= 0 || nt < g.cfg.min_nt) {
        ++sess.stats.layers_short_skip;
        if (g.cfg.debug >= 2) {
            std::fprintf(stderr, "[GGML_PP_MOE_DIO] nt=%lld short_skip=1\n", (long long)nt);
        }
        return false;
    }

    // Require split 3-tensor Expert-Pack layout: up, gate, down share identical stride nb[2]
    // and all 3 fit contiguously inside [base_ptr + e*stride, base_ptr + e*stride + stride).
    if (!up_data || !gate_data || !down_data || !matrix_row_counts ||
        n_as <= 0 || n_as > DIO_MAX_EXPERTS || tile_max <= 0 || nth <= 0) {
        sess.stats.layers_fallback_unpacked += 1;
        sess.active_key = nullptr;
        return false;
    }

    if (up_nb2 == 0 || up_nb2 != gate_nb2 || up_nb2 != down_nb2) {
        sess.stats.layers_fallback_unpacked += 1;
        sess.active_key = nullptr;
        return false;
    }

    const size_t stride = up_nb2;
    const uintptr_t p_up   = reinterpret_cast<uintptr_t>(up_data);
    const uintptr_t p_gate = reinterpret_cast<uintptr_t>(gate_data);
    const uintptr_t p_down = reinterpret_cast<uintptr_t>(down_data);
    const uintptr_t p_base = std::min(p_up, std::min(p_gate, p_down));

    const size_t up_rel   = (size_t)(p_up   - p_base);
    const size_t gate_rel = (size_t)(p_gate - p_base);
    const size_t down_rel = (size_t)(p_down - p_base);

    // Check overflow and contiguity within one expert stride
    if (up_rel >= stride || gate_rel >= stride || down_rel >= stride) {
        sess.stats.layers_fallback_unpacked += 1;
        sess.active_key = nullptr;
        return false;
    }
    const size_t up_end   = up_rel   + up_bytes;
    const size_t gate_end = gate_rel + gate_bytes;
    const size_t down_end = down_rel + down_bytes;
    const size_t raw_len  = std::max(up_end, std::max(gate_end, down_end));
    if (raw_len == 0 || raw_len > stride) {
        sess.stats.layers_fallback_unpacked += 1;
        sess.active_key = nullptr;
        return false;
    }

    // Total mapped span across all n_as experts
    const size_t total_span = (size_t)(n_as - 1) * stride + raw_len;
    const void * base_ptr   = reinterpret_cast<const void *>(p_base);

    // Verify the tensor lies in a registered file-backed mmap (without opening DIO handle yet)
    dio_handle_t h_file    = DIO_INVALID_HANDLE;
    uint64_t base_file_off = 0;
    size_t   mapping_size  = 0;
    // Collect the current mask, then exchange it for the previous eligible pass.
    expert_mask previous;
    int active_exps[DIO_MAX_EXPERTS];
    int n_active = 0;
    for (int e = 0; e < n_as; ++e) {
        if (matrix_row_counts[e] > 0) {
            active_exps[n_active++] = e;
            previous.set(e);
        }
    }
    if (!find_and_open_mapping(base_ptr, total_span, &h_file, &base_file_off, &mapping_size, false, &previous)) {
        ++sess.stats.layers_fallback_unpacked;
        return false;
    }
    if (n_active == 0) {
        sess.active_key = nullptr;
        return false;
    }

    // 1) Batch 3-page residency probe (first, middle, last page per active expert)
    uint8_t is_resident[DIO_MAX_EXPERTS];
    bool use_nib_probe = false;
#if defined(GGML_USE_IQK_MULMAT)
    use_nib_probe = (iqk_iq3s_nibble_enabled() != 0);
#endif
    if (g.test_probe_fn) {
        g.test_probe_fn(base_ptr, stride, raw_len, active_exps, n_active, is_resident, g.test_user_data);
    } else if (use_nib_probe) {
        os_probe_residency_roles(up_data, up_bytes, gate_data, gate_bytes, down_data, down_bytes,
                                 stride, active_exps, n_active, is_resident);
    } else {
        os_probe_residency(base_ptr, stride, raw_len, active_exps, n_active, is_resident);
    }

    // 2) Once-per-layer free physical RAM gate with Schmitt-trigger hysteresis.
    // Windows MEMORYSTATUSEX.ullAvailPhys includes the Standby List, so an OS Working Set
    // trim transiently raises avail_mib above min_free_mib. Latching low_ram until
    // avail_mib >= min_free_mib + hyst_mib stops mmap_cold trim-oscillation.
    const uint64_t avail_mib = g.test_avail_fn ? g.test_avail_fn(g.test_user_data) : os_avail_phys_mib();
    const uint64_t enter_mib = (uint64_t)g.cfg.min_free_mib;
    const uint64_t exit_mib  = enter_mib + (uint64_t)g.cfg.hyst_mib;
    if (enter_mib == 0) {
        sess.low_ram_latched = false;
    } else if (avail_mib < enter_mib) {
        sess.low_ram_latched = true;
    } else if (avail_mib >= exit_mib) {
        sess.low_ram_latched = false;
    }
    const bool low_ram = sess.low_ram_latched;
    if (low_ram) {
        sess.stats.layers_low_ram += 1;
    }

    // 3) Occupancy-gated classification
    std::vector<int> res_exps;
    std::vector<int> mmap_cold_exps;
    std::vector<int> dio_cold_exps;
    res_exps.reserve((size_t)n_active);
    mmap_cold_exps.reserve((size_t)n_active);
    dio_cold_exps.reserve((size_t)n_active);

    const int64_t max_tok = std::min<int64_t>(g.cfg.max_tok, nt / 64);
    for (int i = 0; i < n_active; ++i) {
        const int e = active_exps[i];
        const int64_t cnt = matrix_row_counts[e];
        if (is_resident[i] != 0) {
            res_exps.push_back(e);
        } else if (!low_ram && g.cfg.max_tok > 0 && cnt > max_tok) {
            mmap_cold_exps.push_back(e);
        } else if (previous.test(e)) {
            ++sess.stats.experts_promoted;
            mmap_cold_exps.push_back(e);
        } else {
            dio_cold_exps.push_back(e);
        }
    }

    // 3b) Standby-cache probe: avoid bypassing Windows Standby RAM on warm/repeated passes.
    // Skipped automatically under synthetic test_probe_fn unless test_standby_fn is also set,
    // so existing unit tests on in-RAM temp files remain 100% deterministic.
    bool standby_skipped = false;
    const bool run_standby_probe = !dio_cold_exps.empty() && g.cfg.standby_us > 0 &&
                                   (g.test_standby_fn != nullptr || g.test_probe_fn == nullptr);
    if (run_standby_probe) {
        const int n_dio = (int)dio_cold_exps.size();
        int sample_exps[4];
        int n_samples = 0;
        if (n_dio <= 4) {
            for (int i = 0; i < n_dio; ++i) sample_exps[n_samples++] = dio_cold_exps[i];
        } else {
            sample_exps[0] = dio_cold_exps[0];
            sample_exps[1] = dio_cold_exps[n_dio / 3];
            sample_exps[2] = dio_cold_exps[(2 * n_dio) / 3];
            sample_exps[3] = dio_cold_exps[n_dio - 1];
            n_samples = 4;
        }
        const uint64_t thresh_us = (uint64_t)g.cfg.standby_us;
        const bool is_standby = g.test_standby_fn
            ? g.test_standby_fn(base_ptr, stride, raw_len, sample_exps, n_samples, thresh_us, g.test_standby_ud)
            : (use_nib_probe
                ? os_probe_standby_warm_roles(up_data, up_bytes, gate_data, gate_bytes, down_data, down_bytes,
                                              stride, sample_exps, n_samples, thresh_us)
                : os_probe_standby_warm(base_ptr, stride, raw_len, sample_exps, n_samples, thresh_us));
        if (is_standby) {
            standby_skipped = true;
            sess.stats.layers_standby_skip += 1;
            for (int e : dio_cold_exps) mmap_cold_exps.push_back(e);
            dio_cold_exps.clear();
        }
    }

    // Ensure previous layer's I/O is completely drained (normally already drained by end_layer)
    if (sess.in_flight > 0) {
        sess.drain_all_locked(lock);
    }

    // Lazily open Direct-I/O file handle & ensure aligned ring buffer ONLY if we actually have DIO cold experts!
    bool can_stream_dio = false;
    const int qd = g.cfg.qd;
    if (!dio_cold_exps.empty()) {
        // Worst-case aligned read size across any 4 KiB phase offset (lead_pad <= 4095)
        const size_t max_aligned_len = round_up_4k((DIO_ALIGN - 1) + raw_len);
        const int req_slots = std::max(nth, qd) + 2;
        if (find_and_open_mapping(base_ptr, total_span, &h_file, &base_file_off, &mapping_size, true) &&
            sess.ensure_ring_locked(req_slots, max_aligned_len, scratch, scratch_bytes)) {
#if defined(__linux__)
            sess.ensure_linux_io_workers(std::min(qd, 8));
#endif
            can_stream_dio = true;
        } else {
            // Graceful fallback: demote dio_cold_exps to mmap_cold_exps
            for (int e : dio_cold_exps) mmap_cold_exps.push_back(e);
            dio_cold_exps.clear();
        }
    }

    // 4) Build deterministic ordered task list:
    //    Phase 1: RESIDENT  (LPT) — zero faults, keeps all cores busy while NVMe DMA prefills the ring
    //    Phase 2: MMAP_COLD (LPT) — heavy cold experts (> max_tok, healthy RAM) promote early without tail stragglers
    //    Phase 3: DIO_COLD  (LPT, ascending expert ID tie-break, multi-chunk experts strictly contiguous)
    sess.n_tasks    = 0;
    sess.n_dio_exps = 0;
    for (int e = 0; e < n_as; ++e) sess.exp_to_dio_idx[e] = -1;

    emit_tier_tasks(res_exps,       matrix_row_counts, tile_max, GGML_MOE_DIO_CLS_RESIDENT,
                    lpt_enabled, sess.tasks, sess.n_tasks, DIO_MAX_TASKS, nullptr, nullptr, nullptr);
    emit_tier_tasks(mmap_cold_exps, matrix_row_counts, tile_max, GGML_MOE_DIO_CLS_MMAP_COLD,
                    lpt_enabled, sess.tasks, sess.n_tasks, DIO_MAX_TASKS, nullptr, nullptr, nullptr);
    emit_tier_tasks(dio_cold_exps,  matrix_row_counts, tile_max, GGML_MOE_DIO_CLS_DIO_COLD,
                    lpt_enabled, sess.tasks, sess.n_tasks, DIO_MAX_TASKS,
                    sess.dio_exps, &sess.n_dio_exps, sess.exp_to_dio_idx);

    sess.h_file        = h_file;
    sess.base_file_off = base_file_off;
    sess.mapping_size  = mapping_size;
    sess.stride        = stride;
    sess.raw_len       = raw_len;
    sess.up_rel        = up_rel;
    sess.gate_rel      = gate_rel;
    sess.down_rel      = down_rel;
    sess.has_gate      = (gate_data != nullptr);
    sess.qd            = qd;

    sess.next_submit_idx = 0;
    sess.in_flight       = 0;
    sess.free_slots      = sess.num_slots;
    for (int i = 0; i < sess.num_slots; ++i) {
        sess.slots[i].state            = SLOT_FREE;
        sess.slots[i].dio_idx          = -1;
        sess.slots[i].exp_id           = -1;
        sess.slots[i].remaining_chunks = 0;
    }

    sess.layer_res_cnt     = (int)res_exps.size();
    sess.layer_mmap_cnt    = (int)mmap_cold_exps.size();
    sess.layer_dio_cnt     = (int)dio_cold_exps.size();
    sess.layer_low_ram     = low_ram;
    sess.layer_standby_skp = standby_skipped;
    sess.layer_avail       = avail_mib;

    sess.stats.experts_resident  += (uint64_t)res_exps.size();
    sess.stats.experts_mmap_cold += (uint64_t)mmap_cold_exps.size();
    sess.stats.experts_dio_cold  += (uint64_t)dio_cold_exps.size();

    if (can_stream_dio && sess.n_dio_exps > 0) {
        sess.stats.layers_dio_active += 1;
        // Kick off initial min(QD, n_dio_exps) async overlapped reads RIGHT NOW so NVMe DMA
        // runs behind Phase 1 (RESIDENT) compute on all worker threads!
        sess.submit_more_locked();
    } else {
        sess.update_pending_flag_locked();
    }

    sess.active_key = sync_key;
    return true;
}

struct ggml_moe_dio_session * ggml_moe_dio_get_layer(
        const void                      * sync_key,
        const struct ggml_moe_dio_task ** tasks_out,
        int                             * n_tasks_out) {
    auto & sess = get_dio().session;
    // Written only by ith == 0 before ggml_barrier; read-only here across all workers.
    if (!sync_key || sess.active_key != sync_key || sess.n_tasks <= 0) {
        return nullptr;
    }
    if (tasks_out)   *tasks_out   = sess.tasks;
    if (n_tasks_out) *n_tasks_out = sess.n_tasks;
    return &sess;
}

void ggml_moe_dio_pump(struct ggml_moe_dio_session * sess) {
    if (!sess) return;
    if (!sess->has_pending_io.load(std::memory_order_acquire)) return;
    std::unique_lock<std::mutex> lock(sess->mtx, std::try_to_lock);
    if (!lock.owns_lock()) return;
    sess->poll_completions_locked();
    sess->submit_more_locked();
}

int ggml_moe_dio_acquire(
        struct ggml_moe_dio_session * sess,
        int                           expert_id,
        const char                 ** out_up,
        const char                 ** out_gate,
        const char                 ** out_down) {
    if (!sess || expert_id < 0 || expert_id >= DIO_MAX_EXPERTS) return -1;
    const int dio_idx = (int)sess->exp_to_dio_idx[expert_id];
    if (dio_idx < 0 || dio_idx >= sess->n_dio_exps) return -1;

    std::unique_lock<std::mutex> lock(sess->mtx);
    while (true) {
        sess->poll_completions_locked();
        sess->submit_more_locked();

        const int s = sess->dio_exps[dio_idx].slot;
        if (s >= 0) {
            dio_slot & sl = sess->slots[s];
            if (sl.state == SLOT_READY) {
                const char * ebase = reinterpret_cast<const char *>(sl.buf + sl.lead_pad);
                if (out_up)   *out_up   = ebase + sess->up_rel;
                if (out_gate) *out_gate = sess->has_gate ? (ebase + sess->gate_rel) : nullptr;
                if (out_down) *out_down = ebase + sess->down_rel;
                return s;
            }
            if (sl.state == SLOT_FAILED) {
                sl.remaining_chunks -= 1;
                if (sl.remaining_chunks <= 0) {
                    sess->dio_exps[dio_idx].slot = -1;
                    sl.state   = SLOT_FREE;
                    sl.dio_idx = -1;
                    sl.exp_id  = -1;
                    sess->free_slots += 1;
                    sess->submit_more_locked();
                    sess->slot_available.notify_all();
                }
                return -1;
            }
            if (sl.state == SLOT_READING) {
                sess->stats.dio_wait_stalls += 1;
                // Safe to wait on our own slot's event: we hold >= 1 remaining_chunk so slot `s`
                // cannot be freed or recycled until after we call release().
#if defined(_WIN32)
                HANDLE ev = sl.h_event;
                lock.unlock();
                WaitForSingleObject(ev, INFINITE);
                lock.lock();
                if (sl.state == SLOT_READING) {
                    DWORD bytes = 0;
                    BOOL got = GetOverlappedResult(sess->h_file, &sl.ov, &bytes, TRUE);
                    sess->harvest_slot_locked(s, got != FALSE, (size_t)bytes);
                    sess->submit_more_locked();
                }
#elif defined(__linux__)
                sess->cv_done.wait(lock, [&]() { return sl.io_done || sl.state != SLOT_READING; });
                if (sl.state == SLOT_READING && sl.io_done) {
                    sess->harvest_slot_locked(s, sl.io_err == 0, sl.io_bytes);
                    sess->submit_more_locked();
                }
#else
                return -1;
#endif
                continue;
            }
            // Unexpected state -> safe fallback to mmap
            return -1;
        }

        // With little scratch there may be fewer slots than workers. Tasks
        // are dispatched in order and each expert's chunks are contiguous, so
        // all users of the oldest slot have already been dispatched.
        if (sess->free_slots == 0) {
            sess->slot_available.wait(lock);
            continue;
        }
        // Wait for ANY in-flight hardware read to complete so a QD slot opens up.
        if (sess->in_flight <= 0) {
            // Safety escape hatch: should never happen, fall back to mmap cleanly.
            return -1;
        }

        sess->stats.dio_wait_stalls += 1;
#if defined(_WIN32)
        HANDLE evs[DIO_MAX_SLOTS];
        DWORD n_ev = 0;
        for (int i = 0; i < sess->num_slots && n_ev < MAXIMUM_WAIT_OBJECTS; ++i) {
            if (sess->slots[i].state == SLOT_READING) {
                evs[n_ev++] = sess->slots[i].h_event;
            }
        }
        if (n_ev == 0) continue;
        lock.unlock();
        // Short 2 ms safety timeout protects against rare event recycling on another worker's slot
        WaitForMultipleObjects(n_ev, evs, FALSE, 2);
        lock.lock();
#elif defined(__linux__)
        sess->cv_done.wait(lock, [&]() {
            if (sess->in_flight < sess->qd || sess->in_flight <= 0) return true;
            for (int i = 0; i < sess->num_slots; ++i) {
                if (sess->slots[i].state == SLOT_READING && sess->slots[i].io_done) return true;
            }
            return false;
        });
#else
        return -1;
#endif
    }
}

void ggml_moe_dio_release(struct ggml_moe_dio_session * sess, int slot_id) {
    if (!sess || slot_id < 0 || slot_id >= sess->num_slots) return;
    std::lock_guard<std::mutex> lock(sess->mtx);
    dio_slot & sl = sess->slots[slot_id];
    if (sl.state == SLOT_FREE) return;
    sl.remaining_chunks -= 1;
    if (sl.remaining_chunks <= 0) {
        if (sl.dio_idx >= 0 && sl.dio_idx < sess->n_dio_exps && sess->dio_exps[sl.dio_idx].slot == slot_id) {
            sess->dio_exps[sl.dio_idx].slot = -1;
        }
        sl.state            = SLOT_FREE;
        sl.dio_idx          = -1;
        sl.exp_id           = -1;
        sl.remaining_chunks = 0;
        sess->free_slots   += 1;
        sess->slot_available.notify_all();
    }
    sess->poll_completions_locked();
    sess->submit_more_locked();
}

void ggml_moe_dio_end_layer(const void * sync_key, struct ggml_moe_dio_session * sess) {
    if (!sess) return;
    auto & g = get_dio();
    std::unique_lock<std::mutex> lock(sess->mtx);
    if (sess->active_key != sync_key) return;
    if (g.cfg.debug >= 2) {
        std::fprintf(stderr,
            "[GGML_PP_MOE_DIO] layer: res=%d mmap_cold=%d dio_cold=%d low_ram=%d standby_skip=%d avail=%llu MiB reads=%llu\n",
            sess->layer_res_cnt, sess->layer_mmap_cnt, sess->layer_dio_cnt,
            sess->layer_low_ram ? 1 : 0, sess->layer_standby_skp ? 1 : 0,
            (unsigned long long)sess->layer_avail,
            (unsigned long long)sess->stats.dio_reads_issued);
    }
    sess->drain_all_locked(lock);
}

void ggml_moe_dio_get_stats(struct ggml_moe_dio_stats * out) {
    if (!out) return;
    auto & sess = get_dio().session;
    std::lock_guard<std::mutex> lock(sess.mtx);
    *out = sess.stats;
}

void ggml_moe_dio_reset_stats(void) {
    auto & sess = get_dio().session;
    std::lock_guard<std::mutex> lock(sess.mtx);
    const uint64_t rs = sess.stats.ring_slots;
    const uint64_t rb = sess.stats.ring_bytes;
    std::memset(&sess.stats, 0, sizeof(sess.stats));
    sess.stats.ring_slots = rs;
    sess.stats.ring_bytes = rb;
    sess.stats.ring_private_bytes = sess.private_bytes;
    sess.low_ram_latched  = false;
}

} // extern "C"
