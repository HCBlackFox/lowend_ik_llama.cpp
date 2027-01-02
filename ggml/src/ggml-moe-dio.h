#pragma once

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Occupancy-gated unbuffered async Direct-I/O cold-expert streamer (GGML_PP_MOE_DIO=1).
//
// Short microbatches (< GGML_PP_MOE_DIO_MIN_NT, default 128) use normal mmap.
// For longer batches, consecutive uses of a packed expert favor mmap. Other cold
// experts stream at up to min(GGML_PP_MOE_DIO_MAX_TOK, nt/64) tokens in healthy
// memory, or regardless of occupancy in low memory. I/O failures fall back to mmap.

// File-backed mmap registry (called automatically by llama_mmap on Windows & POSIX)
void ggml_moe_dio_register_mapping  (const void * base, size_t size, const char * path);
void ggml_moe_dio_unregister_mapping(const void * base);

// Returns true iff GGML_PP_MOE_DIO > 0
bool ggml_moe_dio_enabled(void);

enum ggml_moe_dio_task_cls {
    GGML_MOE_DIO_CLS_RESIDENT  = 0, // all 3 probed pages valid -> run via mmap first
    GGML_MOE_DIO_CLS_MMAP_COLD = 1, // cold, cnt > max_tok, free RAM healthy -> promote via mmap
    GGML_MOE_DIO_CLS_DIO_COLD  = 2, // cold, cnt <= max_tok or low RAM -> stream via Direct-I/O ring
};

struct ggml_moe_dio_task {
    int16_t exp;
    int16_t off;
    int16_t len;
    uint8_t cls;      // enum ggml_moe_dio_task_cls
    uint8_t reserved;
};

struct ggml_moe_dio_session;

// Early load (GGML_MOE_EARLY_LOAD): start reading the chosen experts that are not in RAM before the
// layer's matrix work begins. Never changes which experts run, so output is unaffected (0-ULP).
// 0 = off (default)
// 1 = the compute threads ask the OS to read them, right before they start on the layer
// 2 = 4 background threads ask for them per expert and touch pages into this process
// 3 = 2 BELOW_NORMAL background threads, stale-queue drop, single batched PrefetchVirtualMemory per layer
//     (no touch loop), and early fire right after router topk before ffn_shexp (default in run_laptop.ps1)
// 4 = same as 3, with 4-thread per-expert page-touch loop (ablation)
int  ggml_moe_early_load_mode(void);
// Called by one thread. late[e] is set to 1 for each chosen expert that is not in RAM.
// Mode 2 also hands those experts to the background threads.
void ggml_moe_early_load(
        const void * up_data,   size_t up_bytes,   size_t up_stride,
        const void * gate_data, size_t gate_bytes, size_t gate_stride,
        const void * down_data, size_t down_bytes, size_t down_stride,
        const int  * exps, int n, uint8_t * late);
// Mode 1: ask the OS to start reading one expert. Can be called from several threads.
void ggml_moe_early_read(
        const void * up_data,   size_t up_bytes,   size_t up_stride,
        const void * gate_data, size_t gate_bytes, size_t gate_stride,
        const void * down_data, size_t down_bytes, size_t down_stride, int e);

// Batched OS working-set residency probe (1 = resident, 0 = not in working set).
void ggml_moe_probe_residency(
        const void * base_ptr, size_t stride, size_t raw_len,
        const int  * active_exps, int n_active,
        uint8_t    * is_resident_out);

// Called ONCE per layer on ith == 0 BEFORE ggml_barrier inside ggml_compute_forward_moe_single_pass.
// Publishes the session & ordered task list keyed by sync_key (params->shared) so all threads can read
// them after ggml_barrier via ggml_moe_dio_get_layer().
// Returns true iff DIO handled task scheduling for this layer (packed mmap layer with DIO enabled).
// Returns false for unpacked layers, non-mmap weights, or when DIO is disabled (caller runs standard path).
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
        void         * scratch, size_t scratch_bytes); // unused up/gate storage, valid through end_layer

// Called by every worker thread AFTER ggml_barrier to fetch the session & task list prepared by ith == 0.
// Returns NULL if DIO did not activate for this layer.
struct ggml_moe_dio_session * ggml_moe_dio_get_layer(
        const void                      * sync_key,
        const struct ggml_moe_dio_task ** tasks_out,
        int                             * n_tasks_out);

// Non-blocking opportunistic I/O pump called by workers after RESIDENT / MMAP_COLD tasks.
void ggml_moe_dio_pump(struct ggml_moe_dio_session * sess);

// Acquire 4 KiB-aligned Direct-I/O buffer pointers for a CLS_DIO_COLD expert.
// Blocks on the slot's async I/O completion if still in flight.
// Returns slot_id >= 0 on success (caller MUST call ggml_moe_dio_release(sess, slot_id) after compute),
// or -1 on I/O error (caller transparently falls back to normal mmap pointers).
int ggml_moe_dio_acquire(
        struct ggml_moe_dio_session * sess,
        int                           expert_id,
        const char                 ** out_up,
        const char                 ** out_gate,
        const char                 ** out_down);

// Release ring slot after compute finishes (refcounted for multi-chunk experts; triggers next async reads).
void ggml_moe_dio_release(struct ggml_moe_dio_session * sess, int slot_id);

// Called ONCE per layer on ith == 0 AFTER all workers finish and synchronize at ggml_barrier.
void ggml_moe_dio_end_layer(const void * sync_key, struct ggml_moe_dio_session * sess);

// Runtime observability counters (logged on exit when GGML_PP_MOE_DIO_DEBUG=1)
struct ggml_moe_dio_stats {
    uint64_t layers_total;
    uint64_t layers_dio_active;
    uint64_t layers_fallback_unpacked;
    uint64_t layers_low_ram;
    uint64_t experts_resident;
    uint64_t experts_mmap_cold;
    uint64_t experts_dio_cold;
    uint64_t dio_reads_issued;
    uint64_t dio_reads_failed;
    uint64_t dio_bytes_read;
    uint64_t dio_wait_stalls;
    uint64_t ring_slots;
    uint64_t ring_bytes;
    uint64_t layers_standby_skip;
    uint64_t layers_short_skip;
    uint64_t experts_promoted;
    uint64_t ring_private_bytes;
};

void ggml_moe_dio_get_stats(struct ggml_moe_dio_stats * out);
void ggml_moe_dio_reset_stats(void);

// Optional deterministic test hooks (NULL = real OS probes)
typedef void (*ggml_moe_dio_residency_probe_fn)(
        const void * base_ptr, size_t stride, size_t raw_len,
        const int * active_exps, int n_active,
        uint8_t * is_resident_out, void * user_data);

typedef uint64_t (*ggml_moe_dio_avail_mib_fn)(void * user_data);

void ggml_moe_dio_set_test_hooks(
        ggml_moe_dio_residency_probe_fn probe_fn,
        ggml_moe_dio_avail_mib_fn       avail_fn,
        void                          * user_data);

// Optional standby-probe test hook: returns true if sampled cold experts are warm in OS Standby RAM.
typedef bool (*ggml_moe_dio_standby_probe_fn)(
        const void * base_ptr, size_t stride, size_t raw_len,
        const int * sample_exps, int n_samples,
        uint64_t threshold_us, void * user_data);

void ggml_moe_dio_set_standby_hook(
        ggml_moe_dio_standby_probe_fn standby_fn,
        void                         * user_data);

void ggml_moe_dio_reload_env(void);

#ifdef __cplusplus
}
#endif
