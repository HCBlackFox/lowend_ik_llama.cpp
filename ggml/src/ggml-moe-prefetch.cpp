#include "ggml-moe-prefetch.h"
#if defined(GGML_USE_IQK_MULMAT)
#include "iqk/iqk_mul_mat.h"
#endif

#if defined(__linux__)

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

// chunk granularity; big enough to amortize syscall cost,
// small enough to spread one expert (~MBs) across several workers.
static constexpr size_t GGML_MOE_PREFETCH_CHUNK = 2u*1024u*1024u;
// lookahead jobs are dropped beyond this queue depth so a stalled consumer
// cannot accumulate unbounded work.
static constexpr size_t GGML_MOE_PREFETCH_MAX_QUEUE = 65536;

// experts are faulted in with MADV_POPULATE_READ, which brings pages into the
// page cache AND this mm's page tables, so consumers take no minor faults.
// Unsupported kernels leave the engine off (the callers fall back to
// madvise(MADV_WILLNEED) hints)
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

namespace {

struct mapping_entry {
    uintptr_t base;
    size_t    size;
};

struct ticket {
    std::atomic<int> pending{0};
    uint64_t         epoch = 0;
    bool             track_reads = false;
    // chunks the workers actually read from storage this epoch (i.e. pages
    // that were cold before the sweep); guarded by prefetch_pool::mtx.
    // Used by ggml_moe_prefetch_cold() to deactivate streaming traffic.
    std::vector<std::pair<uintptr_t, uint32_t>> read_chunks;
};

struct job {
    uintptr_t addr;
    uint32_t  len;
    std::shared_ptr<ticket> tk;
};

struct prefetch_pool {
    std::mutex               mtx;
    std::condition_variable  cv_work;   // workers sleep here
    std::condition_variable  cv_done;   // waiters sleep here
    std::deque<job>          queue;
    std::vector<std::thread> workers;
    bool                     shutdown = false;

    std::unordered_map<const void *, std::shared_ptr<ticket>> tickets;

    // cumulative observability counters (GGML_MOE_PREFETCH_DEBUG)
    std::atomic<uint64_t> n_jobs{0};
    std::atomic<uint64_t> n_skipped{0};
    std::atomic<uint64_t> bytes_populated{0};
    std::atomic<uint64_t> n_colded{0};

    ~prefetch_pool() { stop(); }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            shutdown = true;
            // complete outstanding tickets so no waiter blocks forever
            for (auto & j : queue) {
                if (j.tk) {
                    j.tk->pending.fetch_sub(1, std::memory_order_acq_rel);
                }
            }
            queue.clear();
            cv_work.notify_all();
            cv_done.notify_all();
        }
        for (auto & w : workers) {
            if (w.joinable()) w.join();
        }
        workers.clear();
        if (getenv("GGML_MOE_PREFETCH_DEBUG") && n_jobs.load() > 0) {
            fprintf(stderr, "%s: jobs=%llu skipped_resident=%llu bytes_populated=%.2f GiB colded=%llu\n", __func__,
                    (unsigned long long) n_jobs.load(), (unsigned long long) n_skipped.load(),
                    (double) bytes_populated.load()/(1024.0*1024.0*1024.0),
                    (unsigned long long) n_colded.load());
        }
    }

    void start(int n_threads) {
        stop();
        std::lock_guard<std::mutex> lock(mtx);
        shutdown = false;
        workers.reserve(n_threads);
        for (int i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { run(); });
        }
    }

    static bool chunk_resident(uintptr_t addr, size_t len) {
        const long page = sysconf(_SC_PAGESIZE);
        const uintptr_t astart = addr & ~(uintptr_t)(page - 1);
        const size_t    alen   = (addr + len) - astart;
        const size_t    npages = (alen + page - 1)/page;
        if (npages > GGML_MOE_PREFETCH_CHUNK/4096 + 2) {
            return false;
        }
        unsigned char vec[GGML_MOE_PREFETCH_CHUNK/4096 + 2];
        if (mincore((void *)astart, alen, vec) != 0) {
            return false;
        }
        for (size_t i = 0; i < npages; ++i) {
            if (!(vec[i] & 1)) return false;
        }
        return true;
    }

    void run() {
        const long page = sysconf(_SC_PAGESIZE);
        for (;;) {
            job j;
            {
                std::unique_lock<std::mutex> lock(mtx);
                cv_work.wait(lock, [this] { return shutdown || !queue.empty(); });
                if (shutdown) return;
                j = std::move(queue.front());
                queue.pop_front();
            }
            n_jobs.fetch_add(1, std::memory_order_relaxed);
            bool done_read = false;
            // skip when every page is already resident; keeps the drain rate
            // high when the cache is warm
            if (chunk_resident(j.addr, j.len)) {
                n_skipped.fetch_add(1, std::memory_order_relaxed);
            } else {
                const uintptr_t astart = j.addr & ~(uintptr_t)(page - 1);
                const size_t    alen   = ((j.addr + j.len + page - 1) & ~(uintptr_t)(page - 1)) - astart;
                if (madvise((void *)astart, alen, MADV_POPULATE_READ) == 0) {
                    bytes_populated.fetch_add(alen, std::memory_order_relaxed);
                    done_read = true;
                } // on failure the fault path takes over
            }
            if (j.tk) {
                const int left = j.tk->pending.fetch_sub(1, std::memory_order_acq_rel);
                std::lock_guard<std::mutex> lock(mtx);
                if (done_read && j.tk->track_reads) {
                    j.tk->read_chunks.emplace_back(j.addr, j.len);
                }
                if (left == 1) {
                    cv_done.notify_all();
                }
            }
        }
    }
};

struct prefetch_state {
    std::mutex                 reg_mtx;
    std::vector<mapping_entry> mappings;

    std::atomic<uint64_t> epoch{1};

    std::mutex                     pool_mtx;
    std::shared_ptr<prefetch_pool> pool;
};

static prefetch_state & state() {
    static prefetch_state s;
    return s;
}

// true when [p, p+len) lies inside a registered mmap
static bool is_mapped(const void * p, size_t len) {
    auto & s = state();
    std::lock_guard<std::mutex> lock(s.reg_mtx);
    const uintptr_t a = (uintptr_t)p;
    for (const auto & m : s.mappings) {
        if (a >= m.base && a + len <= m.base + m.size) return true;
    }
    return false;
}

// collect [offset, offset+len) ranges of the selected experts of weight tensor w
static void collect_selected_ranges(const ggml_tensor * w, const ggml_tensor * ids,
        std::vector<std::pair<size_t, size_t>> & ranges) {
    const int64_t n_as   = w->ne[2];
    const size_t  stride = w->nb[2];
    const size_t  wbytes = ggml_nbytes(w);

    if (n_as <= 1 || stride == 0) {
        ranges.emplace_back(0, wbytes);
        return;
    }

    std::vector<uint32_t> seen((n_as + 31)/32, 0);
    for (int64_t i1 = 0; i1 < ids->ne[1]; ++i1) {
        for (int64_t i0 = 0; i0 < ids->ne[0]; ++i0) {
            const int32_t id = *(const int32_t *)((const char *)ids->data + i1*ids->nb[1] + i0*ids->nb[0]);
            if (id < 0 || id >= n_as) continue; // ids may hold -1 sentinels (ggml_top_k_thresh)
            seen[id >> 5] |= 1u << (id & 31);
        }
    }
    // coalesce consecutive experts into single ranges
    int64_t id = 0;
    while (id < n_as) {
        while (id < n_as && !(seen[id >> 5] & (1u << (id & 31)))) ++id;
        if (id >= n_as) break;
        int64_t first = id;
        while (id < n_as && (seen[id >> 5] & (1u << (id & 31)))) ++id;
        const size_t off = (size_t)first*stride;
        const size_t len = std::min<size_t>((size_t)(id - first)*stride, wbytes - off);
        if (off < wbytes && len > 0) {
            ranges.emplace_back(off, len);
        }
    }
}

// enqueue ranges of tensor w; returns false when the engine is off or w is not mmap-registered
static bool enqueue_ranges(const ggml_tensor * w, const std::vector<std::pair<size_t, size_t>> & ranges, bool urgent, bool track_reads) {
    auto & s = state();
    std::shared_ptr<prefetch_pool> pool_sp;
    {
        std::lock_guard<std::mutex> plock(s.pool_mtx);
        pool_sp = s.pool;
    }
    if (!pool_sp) return false;

    if (!is_mapped(w->data, ggml_nbytes(w))) return false;

    const uint64_t cur_epoch = s.epoch.load(std::memory_order_relaxed);

    prefetch_pool & pool = *pool_sp;
    std::lock_guard<std::mutex> lock(pool.mtx);
    if (pool.shutdown) return false;

    auto & tk = pool.tickets[w];
    if (!tk) tk = std::make_shared<ticket>();
    if (tk->epoch == cur_epoch) {
        return true; // already enqueued for this scheduler pass
    }
    if (!urgent && pool.queue.size() > GGML_MOE_PREFETCH_MAX_QUEUE) {
        return true; // drop lookahead under backpressure; do not mark the epoch
    }
    tk->epoch = cur_epoch;
    tk->track_reads = track_reads;
    tk->read_chunks.clear();

    std::vector<job> jobs;
    for (const auto & r : ranges) {
        for (size_t o = r.first; o < r.first + r.second; o += GGML_MOE_PREFETCH_CHUNK) {
            const size_t len = std::min(GGML_MOE_PREFETCH_CHUNK, r.first + r.second - o);
            jobs.push_back({(uintptr_t)w->data + o, (uint32_t)len, tk});
        }
    }
    if (jobs.empty()) return true;

    tk->pending.fetch_add((int)jobs.size(), std::memory_order_acq_rel);
    if (urgent) {
        pool.queue.insert(pool.queue.begin(), std::make_move_iterator(jobs.begin()), std::make_move_iterator(jobs.end()));
    } else {
        pool.queue.insert(pool.queue.end(), std::make_move_iterator(jobs.begin()), std::make_move_iterator(jobs.end()));
    }
    pool.cv_work.notify_all();
    return true;
}

static void node_weights_and_ids(const ggml_tensor * node, const ggml_tensor * & w0, const ggml_tensor * & w1, const ggml_tensor * & ids) {
    w0 = nullptr; w1 = nullptr; ids = nullptr;
    if (node->op == GGML_OP_MUL_MAT_ID) {
        w0  = node->src[0];
        ids = node->src[2];
    } else if (node->op == GGML_OP_MOE_FUSED_UP_GATE) {
        w0  = node->src[0];
        w1  = node->src[1]; // NULL when up/gate are packed into one tensor
        ids = node->src[3];
    }
}

// legacy fallback; hints kernel readahead for the selected experts when the
// read pool is unavailable
static void legacy_madvise(const ggml_tensor * w, const ggml_tensor * ids) {
    if (!w || !w->data || !ids || !ids->data) return;
    std::vector<std::pair<size_t, size_t>> ranges;
    collect_selected_ranges(w, ids, ranges);
    const uintptr_t page_mask = (uintptr_t)sysconf(_SC_PAGESIZE) - 1;
    const char * base = (const char *)w->data;
    for (const auto & r : ranges) {
        const uintptr_t start  = (uintptr_t)(base + r.first);
        const uintptr_t astart = start & ~page_mask;
        (void) madvise((void *)astart, (size_t)(start + r.second - astart), MADV_WILLNEED);
    }
}

} // namespace

void ggml_moe_prefetch_register_mapping(const void * base, size_t size) {
    if (!base || size == 0) return;
    auto & s = state();
    std::lock_guard<std::mutex> lock(s.reg_mtx);
    for (const auto & m : s.mappings) {
        if (m.base == (uintptr_t)base) return; // contexts may re-register the same model
    }
    s.mappings.push_back({(uintptr_t)base, size});
}

void ggml_moe_prefetch_unregister_mapping(const void * base) {
    auto & s = state();
    std::lock_guard<std::mutex> lock(s.reg_mtx);
    // a queued job may still point into this range; its madvise then fails
    // (ENOMEM once unmapped) and the worker skips the chunk
    s.mappings.erase(std::remove_if(s.mappings.begin(), s.mappings.end(),
                [base](const mapping_entry & m) { return m.base == (uintptr_t)base; }),
            s.mappings.end());
}

static bool populate_read_supported() {
    const long page = sysconf(_SC_PAGESIZE);
    void * p = mmap(nullptr, (size_t)page, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return false;
    const bool ok = madvise(p, (size_t)page, MADV_POPULATE_READ) == 0;
    munmap(p, (size_t)page);
    return ok;
}

void ggml_moe_prefetch_set_n_threads(int n_threads) {
    auto & s = state();
    std::lock_guard<std::mutex> lock(s.pool_mtx);
    if (n_threads <= 0) {
        s.pool.reset();
        return;
    }
    if (!populate_read_supported()) {
        fprintf(stderr, "%s: MADV_POPULATE_READ not supported; MoE prefetch disabled\n", __func__);
        s.pool.reset();
        return;
    }
    if (s.pool && s.pool->workers.size() == (size_t)n_threads) {
        return;
    }
    s.pool.reset();
    s.pool = std::make_shared<prefetch_pool>();
    s.pool->start(n_threads);
}

bool ggml_moe_prefetch_enabled(void) {
    auto & s = state();
    std::lock_guard<std::mutex> lock(s.pool_mtx);
    return s.pool != nullptr;
}

void ggml_moe_prefetch_new_epoch(void) {
    state().epoch.fetch_add(1, std::memory_order_relaxed);
}

void ggml_moe_prefetch_node(const struct ggml_tensor * node) {
    const ggml_tensor * w0; const ggml_tensor * w1; const ggml_tensor * ids;
    node_weights_and_ids(node, w0, w1, ids);
    if (!w0 || !ids || !ids->data) return;

    std::vector<std::pair<size_t, size_t>> ranges;
    collect_selected_ranges(w0, ids, ranges);
    enqueue_ranges(w0, ranges, /*urgent =*/ true, /*track_reads =*/ false);
    if (w1) {
        ranges.clear();
        collect_selected_ranges(w1, ids, ranges);
        enqueue_ranges(w1, ranges, /*urgent =*/ true, /*track_reads =*/ false);
    }
}

void ggml_moe_prefetch_tensor(const struct ggml_tensor * w) {
    if (!w || !w->data) return;
    std::vector<std::pair<size_t, size_t>> ranges;
    ranges.emplace_back(0, ggml_nbytes(w));
    enqueue_ranges(w, ranges, /*urgent =*/ false, /*track_reads =*/ true);
}

#ifndef MADV_COLD
#define MADV_COLD 20
#endif
void ggml_moe_prefetch_cold(const struct ggml_tensor * w) {
    auto & s = state();
    std::shared_ptr<prefetch_pool> pool;
    {
        std::lock_guard<std::mutex> plock(s.pool_mtx);
        pool = s.pool;
    }
    if (!pool) return;
    std::vector<std::pair<uintptr_t, uint32_t>> chunks;
    {
        std::lock_guard<std::mutex> lock(pool->mtx);
        auto it = pool->tickets.find(w);
        if (it == pool->tickets.end() || !it->second->track_reads) return;
        chunks.swap(it->second->read_chunks);
    }
    const uintptr_t page_mask = (uintptr_t)sysconf(_SC_PAGESIZE) - 1;
    for (const auto & c : chunks) {
        const uintptr_t astart = c.first & ~page_mask;
        (void) madvise((void *)astart, (size_t)(c.first + c.second - astart), MADV_COLD);
    }
    pool->n_colded.fetch_add(chunks.size(), std::memory_order_relaxed);
}

void ggml_moe_prefetch_wait(const struct ggml_tensor * w) {
    auto & s = state();
    std::shared_ptr<prefetch_pool> pool;
    {
        std::lock_guard<std::mutex> plock(s.pool_mtx);
        pool = s.pool;
    }
    if (!pool) return;
    std::shared_ptr<ticket> tk;
    {
        std::lock_guard<std::mutex> lock(pool->mtx);
        auto it = pool->tickets.find(w);
        if (it == pool->tickets.end()) return;
        tk = it->second;
    }
    if (tk->pending.load(std::memory_order_acquire) <= 0) return;
    // the shared_ptr keeps the pool alive; shutdown wakes cv_done
    std::unique_lock<std::mutex> lock(pool->mtx);
    pool->cv_done.wait(lock, [&] {
        return pool->shutdown || tk->pending.load(std::memory_order_acquire) <= 0;
    });
}

void ggml_moe_prefetch_kernel_hook(const struct ggml_tensor * node, int ith) {
    if (ith != 0) return;
    const ggml_tensor * w0; const ggml_tensor * w1; const ggml_tensor * ids;
    node_weights_and_ids(node, w0, w1, ids);
    if (!w0 || !ids || !ids->data) return;

    if (!ggml_moe_prefetch_enabled()) {
        legacy_madvise(w0, ids);
        if (w1) legacy_madvise(w1, ids);
        return;
    }
    // fire-and-forget enqueue, idempotent within the current epoch; a no-op
    // when the scheduler hook already covered this node (the self-enqueue
    // handles pure-CPU graphs). We deliberately do not wait; the compute
    // threads' demand faults overlap with the workers' populates, which run ahead
    // in the same expert-index order.
    ggml_moe_prefetch_node(node);
}

#elif defined(_WIN32)

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace {

struct win_mem_range {
    PVOID  VirtualAddress;
    SIZE_T NumberOfBytes;
};
typedef BOOL (WINAPI *PrefetchVirtualMemory_t)(HANDLE, ULONG_PTR, win_mem_range *, ULONG);

struct win_prefetch_job {
    const char * up_data;
    const char * gate_data;
    const char * down_data;
    size_t       up_sz;
    size_t       gate_sz;
    size_t       down_sz;
    int          kind; // 0=up+gate+down, 1=down-only, 2=up+gate-only
    int          n_uniq;
    uint16_t     uniq[256];
};

struct win_async_prefetcher {
    static constexpr uint32_t RING_MASK = 63; // 64 slots
    PrefetchVirtualMemory_t fn = nullptr;
    int mode = 0; // 0=off, 1=sync, 2=async(up+gate+down), 3=async(down-only)
    win_prefetch_job ring[64];
    std::atomic<uint32_t> head{0};
    std::atomic<uint32_t> tail{0};
    std::atomic<bool>     sleeping{false};
    std::atomic<bool>     stop_flag{false};
    HANDLE                wake_ev = NULL;
    std::thread           worker;

    win_async_prefetcher() {
        const char * env = std::getenv("GGML_WIN_MOE_PREFETCH");
        if (env != nullptr) {
            mode = std::atoi(env);
        }
        if (mode > 0) {
            HMODULE k32 = GetModuleHandleA("kernel32.dll");
            if (k32) {
                fn = (PrefetchVirtualMemory_t)GetProcAddress(k32, "PrefetchVirtualMemory");
            }
            if (!fn) mode = 0;
        }
        if (mode >= 2 && fn) {
            wake_ev = CreateEventA(NULL, FALSE, FALSE, NULL);
            if (wake_ev) {
                worker = std::thread([this]() { this->loop(); });
            } else {
                mode = 0;
            }
        }
    }

    ~win_async_prefetcher() {
        if (worker.joinable()) {
            stop_flag.store(true, std::memory_order_release);
            if (wake_ev) SetEvent(wake_ev);
            worker.join();
        }
        if (wake_ev) {
            CloseHandle(wake_ev);
            wake_ev = NULL;
        }
    }

    static void append_merged_ranges(const char * base, size_t elem_sz,
                                     const uint16_t * uniq, int n_uniq,
                                     win_mem_range * ranges, ULONG_PTR & nr, ULONG_PTR max_nr) {
        if (!base || elem_sz == 0 || n_uniq <= 0) return;
        int i = 0;
        while (i < n_uniq && nr < max_nr) {
            uint16_t start_e = uniq[i];
            uint16_t end_e   = start_e;
            ++i;
            while (i < n_uniq && uniq[i] == (uint16_t)(end_e + 1)) {
                end_e = uniq[i];
                ++i;
            }
            const size_t span = (size_t)(end_e - start_e + 1) * elem_sz;
            ranges[nr++] = { (PVOID)(base + (size_t)start_e * elem_sz), span };
        }
    }

    static void push_coalesced_range(const void * ptr, size_t len,
                                     win_mem_range * ranges, ULONG_PTR & nr, ULONG_PTR max_nr) {
        if (!ptr || len == 0) return;
        if (nr > 0) {
            auto & prev = ranges[nr - 1];
            if ((const char *)prev.VirtualAddress + prev.NumberOfBytes == (const char *)ptr) {
                prev.NumberOfBytes += len;
                return;
            }
        }
        if (nr < max_nr) {
            ranges[nr++] = { const_cast<PVOID>(ptr), len };
        }
    }

    void exec_job(const win_prefetch_job & j) const {
        win_mem_range ranges[512];
        ULONG_PTR nr = 0;
        // SSD-LLaMA Contiguous Expert-Pack detection: up/gate/down share stride nb[2] and sit
        // back-to-back inside [up_data + e*stride .. up_data + (e+1)*stride). Collapse 3 scattered
        // ranges into ONE sequential 4 KiB-aligned NVMe read per expert!
        const bool is_packed = (j.up_data && j.gate_data && j.down_data &&
                                j.up_sz > 0 && j.up_sz == j.gate_sz && j.up_sz == j.down_sz &&
                                (uintptr_t)j.gate_data > (uintptr_t)j.up_data &&
                                (uintptr_t)j.down_data > (uintptr_t)j.gate_data &&
                                (size_t)((uintptr_t)j.down_data - (uintptr_t)j.up_data) < j.up_sz);
#if defined(GGML_USE_IQK_MULMAT)
        if (iqk_iq3s_nibble_enabled() != 0) {
            const size_t up_span   = is_packed ? (size_t)((uintptr_t)j.gate_data - (uintptr_t)j.up_data) : j.up_sz;
            const size_t gate_span = is_packed ? (size_t)((uintptr_t)j.down_data - (uintptr_t)j.gate_data) : j.gate_sz;
            const size_t down_span = is_packed ? (j.up_sz - (size_t)((uintptr_t)j.down_data - (uintptr_t)j.up_data)) : j.down_sz;
            for (int i = 0; i < j.n_uniq && nr < 512; ++i) {
                const size_t e = (size_t)j.uniq[i];
                auto emit_role = [&](const char * base, size_t stride, size_t raw_span) {
                    if (!base || raw_span == 0) return;
                    const char * src = base + e * stride;
                    size_t nib_sz = 0;
                    if (const void * nib = iqk_iq3s_nibble_probe_ptr(src, &nib_sz)) {
                        push_coalesced_range(nib, nib_sz, ranges, nr, 512);
                    } else {
                        push_coalesced_range(src, raw_span, ranges, nr, 512);
                    }
                };
                if (is_packed) {
                    emit_role(j.up_data,   j.up_sz,   up_span);
                    emit_role(j.gate_data, j.gate_sz, gate_span);
                    emit_role(j.down_data, j.down_sz, down_span);
                } else if (j.kind == 1) {
                    emit_role(j.down_data, j.down_sz, down_span);
                } else if (j.kind == 2) {
                    emit_role(j.up_data,   j.up_sz,   up_span);
                    emit_role(j.gate_data, j.gate_sz, gate_span);
                } else {
                    emit_role(j.up_data,   j.up_sz,   up_span);
                    emit_role(j.gate_data, j.gate_sz, gate_span);
                    emit_role(j.down_data, j.down_sz, down_span);
                }
            }
            if (nr > 0) {
                fn(GetCurrentProcess(), nr, ranges, 0);
            }
            return;
        }
#endif
        if (is_packed) {
            append_merged_ranges(j.up_data, j.up_sz, j.uniq, j.n_uniq, ranges, nr, 512);
        } else if (j.kind == 1) {
            append_merged_ranges(j.down_data, j.down_sz, j.uniq, j.n_uniq, ranges, nr, 512);
        } else if (j.kind == 2) {
            append_merged_ranges(j.up_data,   j.up_sz,   j.uniq, j.n_uniq, ranges, nr, 512);
            append_merged_ranges(j.gate_data, j.gate_sz, j.uniq, j.n_uniq, ranges, nr, 512);
        } else {
            append_merged_ranges(j.up_data,   j.up_sz,   j.uniq, j.n_uniq, ranges, nr, 512);
            append_merged_ranges(j.gate_data, j.gate_sz, j.uniq, j.n_uniq, ranges, nr, 512);
            append_merged_ranges(j.down_data, j.down_sz, j.uniq, j.n_uniq, ranges, nr, 512);
        }
        if (nr > 0) {
            fn(GetCurrentProcess(), nr, ranges, 0);
        }
    }

    void loop() {
        while (!stop_flag.load(std::memory_order_acquire)) {
            uint32_t t = tail.load(std::memory_order_relaxed);
            uint32_t h = head.load(std::memory_order_acquire);
            if (t == h) {
                sleeping.store(true, std::memory_order_release);
                // re-check after marking sleeping to avoid missed wakeup
                if (tail.load(std::memory_order_relaxed) == head.load(std::memory_order_acquire) &&
                    !stop_flag.load(std::memory_order_acquire)) {
                    WaitForSingleObject(wake_ev, 50);
                }
                sleeping.store(false, std::memory_order_relaxed);
                continue;
            }
            // If producer is far ahead, skip stale layers and prefetch the newest layer!
            if ((h - t) > 2) {
                t = h - 1;
            }
            const win_prefetch_job job_copy = ring[t & RING_MASK];
            tail.store(t + 1, std::memory_order_release);
            exec_job(job_copy);
        }
    }
};

static win_async_prefetcher & get_win_prefetcher() {
    static win_async_prefetcher inst;
    return inst;
}

static void win_collect_ids(const struct ggml_tensor * ids, int32_t max_e, uint16_t * uniq, int & n_uniq) {
    if (!ids || !ids->data) return;
    bool seen[512] = {false};
    const int n_ids = (int)ids->ne[0];
    const int n_tok = (int)ids->ne[1];
    const int limit_e = max_e < 512 ? max_e : 512;
    for (int t = 0; t < n_tok; ++t) {
        const char * row = (const char *)ids->data + (size_t)t * ids->nb[1];
        for (int k = 0; k < n_ids; ++k) {
            int32_t e = *(const int32_t *)(row + (size_t)k * ids->nb[0]);
            if (e >= 0 && e < limit_e) {
                seen[e] = true;
            }
        }
    }
    // Emit in ascending order so exec_job merges adjacent active experts into contiguous sequential IO spans
    for (int e = 0; e < limit_e && n_uniq < 256; ++e) {
        if (seen[e]) {
            uniq[n_uniq++] = (uint16_t)e;
        }
    }
}

} // namespace

static void win_async_push(win_async_prefetcher & pf,
                           const struct ggml_tensor * up,
                           const struct ggml_tensor * gate,
                           const struct ggml_tensor * down,
                           const struct ggml_tensor * ids,
                           int kind) {
    const uint32_t h = pf.head.load(std::memory_order_relaxed);
    win_prefetch_job & slot = pf.ring[h & win_async_prefetcher::RING_MASK];
    slot.up_data   = (up && up->data) ? (const char *)up->data : nullptr;
    slot.up_sz     = (up && up->data) ? up->nb[2] : 0;
    slot.gate_data = (gate && gate->data) ? (const char *)gate->data : nullptr;
    slot.gate_sz   = (gate && gate->data) ? gate->nb[2] : 0;
    slot.down_data = (down && down->data) ? (const char *)down->data : nullptr;
    slot.down_sz   = (down && down->data) ? down->nb[2] : 0;
    slot.kind      = kind;
    slot.n_uniq    = 0;
    const int32_t max_e = up ? (int32_t)up->ne[2] : (down ? (int32_t)down->ne[2] : 0);
    win_collect_ids(ids, max_e, slot.uniq, slot.n_uniq);
    if (slot.n_uniq == 0) return;

    pf.head.store(h + 1, std::memory_order_release);
    if (pf.sleeping.load(std::memory_order_acquire)) {
        SetEvent(pf.wake_ev);
    }
}

extern "C" int ggml_win_moe_prefetch_mode(void) {
    return get_win_prefetcher().mode;
}

extern "C" void ggml_win_moe_prefetch_early(const struct ggml_tensor * up,
                                            const struct ggml_tensor * gate,
                                            const struct ggml_tensor * down,
                                            const struct ggml_tensor * ids) {
    auto & pf = get_win_prefetcher();
    if (pf.mode < 4 || !pf.fn || !up || !up->data || !ids || !ids->data) return;
    if (pf.mode == 6 && ids->ne[1] > 16) return; // ST-MoE: never contend with PP (-tb 8/12)
    // mode 4: prefetch up+gate+down early (overlapped with weights + shexp)
    // mode 5 & 6 (ST-MoE): prefetch up+gate early, then down (+ l+1 lookahead in mode 6) at MOE_FUSED_UP_GATE
    const int kind = (pf.mode >= 5) ? 2 : 0;
    win_async_push(pf, up, gate, down, ids, kind);
}

static void win_maybe_record_freq(const struct ggml_tensor * up, const struct ggml_tensor * ids) {
    static const char * freq_path = std::getenv("GGML_DUMP_EXPERT_FREQ");
    if (!freq_path || !freq_path[0] || !up || !ids || !ids->data) return;
    static uint64_t counts[64][256] = {};
    static uint64_t total_calls = 0;
    int layer = -1;
    if (std::strncmp(up->name, "blk.", 4) == 0) {
        layer = std::atoi(up->name + 4);
    }
    if (layer < 0 || layer >= 64) return;
    const int n_ids = (int)ids->ne[0];
    const int n_tok = (int)ids->ne[1];
    for (int t = 0; t < n_tok; ++t) {
        const char * row = (const char *)ids->data + (size_t)t * ids->nb[1];
        for (int k = 0; k < n_ids; ++k) {
            int32_t e = *(const int32_t *)(row + (size_t)k * ids->nb[0]);
            if (e >= 0 && e < 256) counts[layer][e]++;
        }
    }
    ++total_calls;
    if ((total_calls % 4000) == 0) {
        FILE * f = std::fopen(freq_path, "wb");
        if (f) {
            for (int l = 0; l < 64; ++l) {
                uint64_t sum = 0;
                for (int e = 0; e < 256; ++e) sum += counts[l][e];
                if (sum == 0) continue;
                std::fprintf(f, "%d", l);
                for (int e = 0; e < 256; ++e) std::fprintf(f, ",%llu", (unsigned long long)counts[l][e]);
                std::fprintf(f, "\n");
            }
            std::fclose(f);
        }
    }
}

// ST-MoE (arXiv:2606.15453) lightweight 1-layer-ahead cross-layer correlation prefetcher
// (GGML_WIN_MOE_PREFETCH=6): learns empirical (layer l-1 expert -> layer l top-4 experts)
// transitions online (~160 KiB L2-resident table, zero ML overhead) and fires async
// PrefetchVirtualMemory on layer l+1 a full layer ahead (2-3 ms NVMe overlap on 16 GB laptop!).
struct win_stmoe_layer_ptrs {
    const char * up_data   = nullptr;
    const char * gate_data = nullptr;
    const char * down_data = nullptr;
    size_t       up_sz     = 0;
    size_t       gate_sz   = 0;
    size_t       down_sz   = 0;
    int32_t      max_e     = 0;
};

struct win_stmoe_predictor {
    static constexpr int MAX_L = 64;
    static constexpr int MAX_E = 256;
    static constexpr int TOP_M = 4;
    win_stmoe_layer_ptrs ptrs[MAX_L];
    uint16_t top_dst[MAX_L][MAX_E][TOP_M];
    uint8_t  top_cnt[MAX_L][MAX_E][TOP_M];
    int      prev_layer = -1;
    int      prev_n     = 0;
    uint16_t prev_uniq[64];

    win_stmoe_predictor() {
        std::memset(top_dst, 0xFF, sizeof(top_dst));
        std::memset(top_cnt, 0, sizeof(top_cnt));
    }

    static int parse_layer(const char * name) {
        if (!name || std::strncmp(name, "blk.", 4) != 0) return -1;
        int v = std::atoi(name + 4);
        return (v >= 0 && v < MAX_L) ? v : -1;
    }

    void observe_and_prefetch_next(win_async_prefetcher & pf,
                                   const struct ggml_tensor * up,
                                   const struct ggml_tensor * gate,
                                   const struct ggml_tensor * down,
                                   const uint16_t * cur_uniq, int cur_n) {
        const int l = parse_layer(up ? up->name : nullptr);
        if (l < 0) return;

        ptrs[l].up_data   = (up && up->data)     ? (const char *)up->data   : nullptr;
        ptrs[l].up_sz     = (up && up->data)     ? up->nb[2]                : 0;
        ptrs[l].gate_data = (gate && gate->data) ? (const char *)gate->data : nullptr;
        ptrs[l].gate_sz   = (gate && gate->data) ? gate->nb[2]              : 0;
        ptrs[l].down_data = (down && down->data) ? (const char *)down->data : nullptr;
        ptrs[l].down_sz   = (down && down->data) ? down->nb[2]              : 0;
        ptrs[l].max_e     = up ? (int32_t)up->ne[2] : 0;

        // 1. Update online cross-layer correlation table (prev_layer == l - 1 -> l)
        if (prev_layer == l - 1 && prev_n > 0 && cur_n > 0 && cur_n <= 32) {
            const int lim_p = prev_n < 16 ? prev_n : 16;
            const int lim_c = cur_n  < 16 ? cur_n  : 16;
            for (int i = 0; i < lim_p; ++i) {
                const uint16_t src_e = prev_uniq[i];
                if (src_e >= MAX_E) continue;
                uint16_t * dsts = top_dst[prev_layer][src_e];
                uint8_t  * cnts = top_cnt[prev_layer][src_e];
                for (int j = 0; j < lim_c; ++j) {
                    const uint16_t dst_e = cur_uniq[j];
                    if (dst_e >= MAX_E) continue;
                    int found = -1, min_k = 0;
                    for (int k = 0; k < TOP_M; ++k) {
                        if (dsts[k] == dst_e) { found = k; break; }
                        if (cnts[k] < cnts[min_k]) min_k = k;
                    }
                    if (found >= 0) {
                        if (cnts[found] < 250) {
                            cnts[found]++;
                        } else {
                            // Exponential decay (halve) to adapt to topic shifts cleanly
                            for (int k = 0; k < TOP_M; ++k) cnts[k] >>= 1;
                            cnts[found]++;
                        }
                    } else if (cnts[min_k] <= 2) {
                        dsts[min_k] = dst_e;
                        cnts[min_k] = 1;
                    } else {
                        cnts[min_k]--;
                    }
                }
            }
        }

        // 2. Save current layer's active experts for next layer's update
        prev_layer = l;
        prev_n = cur_n < 64 ? cur_n : 64;
        for (int i = 0; i < prev_n; ++i) prev_uniq[i] = cur_uniq[i];

        // 3. Fire async PrefetchVirtualMemory for top predicted layer l+1 experts!
        const int nl = l + 1;
        if (nl < MAX_L && ptrs[nl].up_data && cur_n > 0 && cur_n <= 32) {
            uint16_t votes[MAX_E];
            std::memset(votes, 0, sizeof(votes));
            const int lim_c = cur_n < 24 ? cur_n : 24;
            for (int i = 0; i < lim_c; ++i) {
                const uint16_t se = cur_uniq[i];
                if (se >= MAX_E) continue;
                for (int k = 0; k < TOP_M; ++k) {
                    const uint16_t de = top_dst[l][se][k];
                    const uint8_t  cv = top_cnt[l][se][k];
                    if (de < MAX_E && cv >= 2) votes[de] += cv;
                }
            }
            // Pick top-8 predicted experts for layer l+1
            uint16_t pred[16];
            int n_pred = 0;
            for (int p = 0; p < 8; ++p) {
                int best_e = -1;
                uint16_t best_v = 0;
                for (int e = 0; e < MAX_E; ++e) {
                    if (votes[e] > best_v) { best_v = votes[e]; best_e = e; }
                }
                if (best_e < 0 || best_v < 3) break;
                pred[n_pred++] = (uint16_t)best_e;
                votes[best_e] = 0;
            }
            if (n_pred > 0) {
                std::sort(pred, pred + n_pred);
                const uint32_t h = pf.head.load(std::memory_order_relaxed);
                win_prefetch_job & slot = pf.ring[h & win_async_prefetcher::RING_MASK];
                slot.up_data   = ptrs[nl].up_data;
                slot.up_sz     = ptrs[nl].up_sz;
                slot.gate_data = ptrs[nl].gate_data;
                slot.gate_sz   = ptrs[nl].gate_sz;
                slot.down_data = ptrs[nl].down_data;
                slot.down_sz   = ptrs[nl].down_sz;
                slot.kind      = 0;
                slot.n_uniq    = n_pred;
                for (int i = 0; i < n_pred; ++i) slot.uniq[i] = pred[i];
                pf.head.store(h + 1, std::memory_order_release);
                if (pf.sleeping.load(std::memory_order_acquire)) {
                    SetEvent(pf.wake_ev);
                }
            }
        }
    }
};

static win_stmoe_predictor & get_win_stmoe() {
    static win_stmoe_predictor inst;
    return inst;
}

extern "C" void ggml_win_moe_prefetch_layer(const struct ggml_tensor * up,
                                            const struct ggml_tensor * gate,
                                            const struct ggml_tensor * down,
                                            const struct ggml_tensor * ids) {
    win_maybe_record_freq(up, ids);
    auto & pf = get_win_prefetcher();
    if (pf.mode <= 0 || pf.mode == 4 || !pf.fn || !up || !up->data || !ids || !ids->data) return;

    if (pf.mode == 1) {
        win_prefetch_job j = {};
        j.up_data   = (const char *)up->data;
        j.up_sz     = up->nb[2];
        j.gate_data = (gate && gate->data) ? (const char *)gate->data : nullptr;
        j.gate_sz   = (gate && gate->data) ? gate->nb[2] : 0;
        j.down_data = (down && down->data) ? (const char *)down->data : nullptr;
        j.down_sz   = (down && down->data) ? down->nb[2] : 0;
        j.kind      = 0;
        win_collect_ids(ids, (int32_t)up->ne[2], j.uniq, j.n_uniq);
        if (j.n_uniq > 0) pf.exec_job(j);
        return;
    }

    if (pf.mode == 6) {
        // ST-MoE mode: strictly TG / MTP verify (nt <= 16) so PP (-tb 8/12) has zero core contention!
        if (ids->ne[1] > 16) return;
        uint16_t cur_uniq[256];
        int cur_n = 0;
        win_collect_ids(ids, (int32_t)up->ne[2], cur_uniq, cur_n);
        win_async_push(pf, up, gate, down, ids, 1); // down-only (or full packed triplet) for current layer
        get_win_stmoe().observe_and_prefetch_next(pf, up, gate, down, cur_uniq, cur_n);
        return;
    }

    // mode 2: async up+gate+down; mode 3 or 5: async down-only during MOE_FUSED_UP_GATE
    const int kind = (pf.mode == 3 || pf.mode == 5) ? 1 : 0;
    win_async_push(pf, up, gate, down, ids, kind);
}

void ggml_moe_prefetch_register_mapping(const void *, size_t) {}
void ggml_moe_prefetch_unregister_mapping(const void *) {}
void ggml_moe_prefetch_set_n_threads(int) {}
bool ggml_moe_prefetch_enabled(void) { return false; }
void ggml_moe_prefetch_new_epoch(void) {}
void ggml_moe_prefetch_node(const struct ggml_tensor *) {}
void ggml_moe_prefetch_tensor(const struct ggml_tensor *) {}
void ggml_moe_prefetch_wait(const struct ggml_tensor *) {}
void ggml_moe_prefetch_kernel_hook(const struct ggml_tensor *, int) {}
void ggml_moe_prefetch_cold(const struct ggml_tensor *) {}

#else // !__linux__ && !_WIN32

void ggml_moe_prefetch_register_mapping(const void *, size_t) {}
void ggml_moe_prefetch_unregister_mapping(const void *) {}
void ggml_moe_prefetch_set_n_threads(int) {}
bool ggml_moe_prefetch_enabled(void) { return false; }
void ggml_moe_prefetch_new_epoch(void) {}
void ggml_moe_prefetch_node(const struct ggml_tensor *) {}
void ggml_moe_prefetch_tensor(const struct ggml_tensor *) {}
void ggml_moe_prefetch_wait(const struct ggml_tensor *) {}
void ggml_moe_prefetch_kernel_hook(const struct ggml_tensor *, int) {}
void ggml_moe_prefetch_cold(const struct ggml_tensor *) {}

#endif
