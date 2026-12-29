// Standalone AVX2 offline builder for exact 0-ULP IQ3_S_R4 nibble sidecar ("IQ3NIB01")
// Usage: build_iq3s_nib <model-00001-of-NNNNN.gguf> <output.bin> [--max-experts N]
//
// Reads all shards of a GGUF model (supporting both standard 3D IQ3_S_R4 tensors and
// SSD-LLaMA Expert-Pack .ffn_exps_pack.{weight,meta} triplets), unpacks each IQ3_S_R4
// block into 544-byte 32-byte-aligned block_iq3_s_r4_nib, and writes 4 KiB-aligned
// per-(layer, expert) contiguous [up|gate|down] slots for zero-copy read-only mmap.

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define FSEEK64 _fseeki64
#define FTELL64 _ftelli64
#else
#define FSEEK64 fseeko
#define FTELL64 ftello
#endif

#include "ggml.h"
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#ifndef MM256_SET_M128I
#define MM256_SET_M128I(a, b) _mm256_insertf128_si256(_mm256_castsi128_si256(b), (a), 1)
#endif

namespace {

constexpr int32_t kGgmlTypeIq3SR4 = 221;
constexpr int32_t kExpkMagic      = 0x4B505845; // "EXPK"

struct alignas(32) block_iq3_s_r4_nib {
    uint8_t     nib[8][2][32];
    uint8_t     scales[16];
    ggml_fp16_t d[4];
    uint8_t     pad[8];
};
static_assert(sizeof(block_iq3_s_r4_nib) == 544, "block_iq3_s_r4_nib size");
static_assert(sizeof(block_iq3_s_r4) == 440, "block_iq3_s_r4 size");

struct Iq3NibFileHeader {
    char     magic[8];
    uint32_t version;
    uint32_t n_entries;
    uint32_t n_exp_max;
    uint32_t reserved0;
    uint64_t total_bytes;
    uint64_t reserved[4];
};
static_assert(sizeof(Iq3NibFileHeader) == 64, "Iq3NibFileHeader size");

struct Iq3NibFileEntry {
    char     name[56];
    uint64_t nib_offset;
    uint64_t nib_stride_exp;
    uint64_t nib_exp_bytes;
    uint32_t ne0;
    uint32_t ne1;
    uint32_t n_exp;
    uint32_t reserved;
};
static_assert(sizeof(Iq3NibFileEntry) == 96, "Iq3NibFileEntry size");

static inline uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

static void iq3s_r4_convert_blocks_avx2(const block_iq3_s_r4 * src, block_iq3_s_r4_nib * dst, size_t n_blocks) {
    const __m256i smask = _mm256_set1_epi8(1);
    const __m256i v15   = _mm256_set1_epi8(15);
    const __m256i m0f   = _mm256_set1_epi8(0x0f);
    for (size_t b = 0; b < n_blocks; ++b) {
        const block_iq3_s_r4 & sb = src[b];
        block_iq3_s_r4_nib   & db = dst[b];
        std::memset(db.pad, 0, sizeof(db.pad));
        std::memcpy(db.scales, sb.scales, 16);
        std::memcpy(db.d,      sb.d,      sizeof(sb.d));
        const uint8_t * qs = sb.qs;
        const uint8_t * qh = sb.qh;
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t q0 = (uint32_t)qh[0] << 8, q1 = (uint32_t)qh[1] << 8, q2 = (uint32_t)qh[2] << 8, q3 = (uint32_t)qh[3] << 8;
            uint32_t q4 = (uint32_t)qh[0] << 4, q5 = (uint32_t)qh[1] << 4, q6 = (uint32_t)qh[2] << 4, q7 = (uint32_t)qh[3] << 4;
            const auto signs128 = _mm_loadu_si128((const __m128i *)sb.signs + ib);
            const auto signs    = MM256_SET_M128I(_mm_srli_epi16(signs128, 4), signs128);
            const __m256i svec[4] = {
                _mm256_or_si256(_mm256_slli_epi16(signs, 7), smask),
                _mm256_or_si256(_mm256_slli_epi16(signs, 6), smask),
                _mm256_or_si256(_mm256_slli_epi16(signs, 5), smask),
                _mm256_or_si256(_mm256_slli_epi16(signs, 4), smask),
            };
            __m256i u[4];
            for (int i = 0; i < 4; ++i) {
                const uint8_t * p = qs + 8 * i;
                const __m256i raw_q = _mm256_set_epi32(
                    iq3s_grid[p[7] | (q7 & 0x100u)], iq3s_grid[p[6] | (q6 & 0x100u)],
                    iq3s_grid[p[5] | (q5 & 0x100u)], iq3s_grid[p[4] | (q4 & 0x100u)],
                    iq3s_grid[p[3] | (q3 & 0x100u)], iq3s_grid[p[2] | (q2 & 0x100u)],
                    iq3s_grid[p[1] | (q1 & 0x100u)], iq3s_grid[p[0] | (q0 & 0x100u)]);
                const __m256i w15 = _mm256_add_epi8(_mm256_sign_epi8(raw_q, svec[i]), v15);
                u[i] = _mm256_and_si256(_mm256_srli_epi16(w15, 1), m0f);
                q0 >>= 1; q1 >>= 1; q2 >>= 1; q3 >>= 1;
                q4 >>= 1; q5 >>= 1; q6 >>= 1; q7 >>= 1;
            }
            qs += 32; qh += 4;
            _mm256_storeu_si256((__m256i *)db.nib[ib][0], _mm256_or_si256(u[0], _mm256_slli_epi16(u[2], 4)));
            _mm256_storeu_si256((__m256i *)db.nib[ib][1], _mm256_or_si256(u[1], _mm256_slli_epi16(u[3], 4)));
        }
    }
}

// Minimal GGUF v2/v3 reader
template <typename T>
static bool read_val(FILE * f, T & v) {
    return std::fread(&v, sizeof(T), 1, f) == 1;
}

static bool read_str(FILE * f, std::string & s) {
    uint64_t len = 0;
    if (!read_val(f, len) || len > (1ULL << 24)) return false;
    s.resize((size_t)len);
    if (len > 0 && std::fread(&s[0], 1, (size_t)len, f) != (size_t)len) return false;
    return true;
}

static bool skip_gguf_val(FILE * f, uint32_t vtype, uint32_t * out_u32 = nullptr) {
    auto skip_n = [&](size_t n) -> bool {
        return FSEEK64(f, (int64_t)n, SEEK_CUR) == 0;
    };
    switch (vtype) {
        case 0: case 1: case 7: return skip_n(1);
        case 2: case 3:         return skip_n(2);
        case 4: {
            uint32_t u = 0;
            if (!read_val(f, u)) return false;
            if (out_u32) *out_u32 = u;
            return true;
        }
        case 5: case 6:         return skip_n(4);
        case 8: {
            std::string tmp;
            return read_str(f, tmp);
        }
        case 9: {
            uint32_t etype = 0;
            uint64_t count = 0;
            if (!read_val(f, etype) || !read_val(f, count)) return false;
            size_t esz = 0;
            switch (etype) {
                case 0: case 1: case 7: esz = 1; break;
                case 2: case 3:         esz = 2; break;
                case 4: case 5: case 6: esz = 4; break;
                case 10: case 11: case 12: esz = 8; break;
                default: esz = 0; break;
            }
            if (esz > 0) {
                return skip_n((size_t)count * esz);
            }
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_gguf_val(f, etype)) return false;
            }
            return true;
        }
        case 10: case 11: case 12: return skip_n(8);
        default: return false;
    }
}

struct RawTensor {
    int                   shard_idx = 0;
    std::string           name;
    std::vector<uint64_t> dims;
    int32_t               type = 0;
    uint64_t              file_off = 0;
};

struct Iq3SourceTensor {
    int         shard_idx = 0;
    std::string name;
    std::string group_key; // e.g. "blk.020" for deterministic sorting
    int         role_order = 0; // 0=up, 1=gate, 2=down, 3=other
    uint32_t    ne0 = 0;
    uint32_t    ne1 = 0;
    uint32_t    n_exp = 0;
    uint64_t    src_base_off = 0;
    uint64_t    src_stride_exp = 0;
    uint64_t    src_exp_bytes = 0;
    uint64_t    nib_exp_bytes = 0;
    // filled during layout
    uint64_t    nib_in_exp_off = 0;
    uint64_t    nib_file_off = 0;
    uint64_t    nib_stride_exp = 0;
};

static std::vector<std::string> discover_shards(const std::string & path) {
    // Check pattern ...-00001-of-00002.gguf
    const std::string marker = "-of-";
    const size_t pos_of = path.rfind(marker);
    const size_t pos_ext = path.rfind(".gguf");
    if (pos_of != std::string::npos && pos_ext != std::string::npos &&
        pos_of >= 6 && pos_ext > pos_of + 4 && path[pos_of - 6] == '-') {
        const std::string idx_str = path.substr(pos_of - 5, 5);
        const std::string tot_str = path.substr(pos_of + 4, pos_ext - (pos_of + 4));
        int tot = std::atoi(tot_str.c_str());
        if (tot >= 1 && tot <= 999 && idx_str.size() == 5) {
            std::vector<std::string> out;
            const std::string prefix = path.substr(0, pos_of - 5);
            const std::string suffix = path.substr(pos_of);
            for (int i = 1; i <= tot; ++i) {
                char buf[16];
                std::snprintf(buf, sizeof(buf), "%05d", i);
                out.push_back(prefix + buf + suffix);
            }
            return out;
        }
    }
    return { path };
}

static std::string make_group_key(const std::string & name, int & role_order) {
    role_order = 3;
    if (name.find(".ffn_up_exps.weight") != std::string::npos) role_order = 0;
    else if (name.find(".ffn_gate_exps.weight") != std::string::npos) role_order = 1;
    else if (name.find(".ffn_down_exps.weight") != std::string::npos) role_order = 2;

    if (name.compare(0, 4, "blk.") == 0) {
        size_t dot = name.find('.', 4);
        if (dot != std::string::npos) {
            int blk = std::atoi(name.substr(4, dot - 4).c_str());
            char buf[32];
            std::snprintf(buf, sizeof(buf), "blk.%04d", blk);
            return std::string(buf);
        }
    }
    return name;
}

static bool parse_gguf_shard(int shard_idx, const std::string & path, std::vector<RawTensor> & out) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "ERROR: cannot open '%s'\n", path.c_str());
        return false;
    }
    char magic[4] = {};
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "GGUF", 4) != 0 ||
        !read_val(f, version) || (version != 2 && version != 3) ||
        !read_val(f, n_tensors) || !read_val(f, n_kv)) {
        std::fprintf(stderr, "ERROR: invalid GGUF header in '%s'\n", path.c_str());
        std::fclose(f);
        return false;
    }
    uint32_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!read_str(f, key) || !read_val(f, vtype)) {
            std::fprintf(stderr, "ERROR: corrupt KV %llu in '%s'\n", (unsigned long long)i, path.c_str());
            std::fclose(f);
            return false;
        }
        uint32_t u32 = 0;
        if (!skip_gguf_val(f, vtype, (key == "general.alignment") ? &u32 : nullptr)) {
            std::fprintf(stderr, "ERROR: cannot skip KV '%s' (type %u)\n", key.c_str(), vtype);
            std::fclose(f);
            return false;
        }
        if (key == "general.alignment" && u32 > 0) alignment = u32;
    }
    std::vector<RawTensor> local;
    local.reserve((size_t)n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        RawTensor rt;
        rt.shard_idx = shard_idx;
        uint32_t n_dims = 0;
        uint32_t ttype = 0;
        uint64_t rel_off = 0;
        if (!read_str(f, rt.name) || !read_val(f, n_dims) || n_dims > 8) {
            std::fprintf(stderr, "ERROR: corrupt tensor %llu\n", (unsigned long long)i);
            std::fclose(f);
            return false;
        }
        rt.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!read_val(f, rt.dims[d])) {
                std::fclose(f);
                return false;
            }
        }
        if (!read_val(f, ttype) || !read_val(f, rel_off)) {
            std::fclose(f);
            return false;
        }
        rt.type = (int32_t)ttype;
        rt.file_off = rel_off;
        local.push_back(std::move(rt));
    }
    const uint64_t pos = (uint64_t)FTELL64(f);
    const uint64_t data_off = align_up(pos, alignment);
    std::fclose(f);

    for (auto & rt : local) {
        rt.file_off += data_off;
        out.push_back(std::move(rt));
    }
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <model-00001-of-NNNNN.gguf> <output.bin> [--max-experts N]\n", argv[0]);
        return 1;
    }
    const std::string in_path  = argv[1];
    const std::string out_path = argv[2];
    uint32_t max_experts = 256;
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--max-experts") == 0 && i + 1 < argc) {
            max_experts = (uint32_t)std::atoi(argv[++i]);
        }
    }

    auto t_start = std::chrono::steady_clock::now();
    const auto shards = discover_shards(in_path);
    std::printf("build_iq3s_nib: discovered %zu GGUF shard(s), max_experts=%u\n", shards.size(), max_experts);

    std::vector<RawTensor> raw_tensors;
    for (size_t s = 0; s < shards.size(); ++s) {
        std::printf("  parsing shard %zu: %s\n", s + 1, shards[s].c_str());
        if (!parse_gguf_shard((int)s, shards[s], raw_tensors)) return 2;
    }

    // Open all shards for reading
    std::vector<FILE *> shard_files(shards.size(), nullptr);
    for (size_t s = 0; s < shards.size(); ++s) {
        shard_files[s] = std::fopen(shards[s].c_str(), "rb");
        if (!shard_files[s]) {
            std::fprintf(stderr, "ERROR: failed to reopen shard '%s'\n", shards[s].c_str());
            return 3;
        }
    }

    // Map pack meta tensors by prefix
    std::map<std::string, size_t> pack_w_idx, pack_m_idx;
    const std::string suf_w = ".ffn_exps_pack.weight";
    const std::string suf_m = ".ffn_exps_pack.meta";
    for (size_t i = 0; i < raw_tensors.size(); ++i) {
        const std::string & nm = raw_tensors[i].name;
        if (nm.size() > suf_w.size() && nm.compare(nm.size() - suf_w.size(), suf_w.size(), suf_w) == 0) {
            pack_w_idx[nm.substr(0, nm.size() - suf_w.size())] = i;
        } else if (nm.size() > suf_m.size() && nm.compare(nm.size() - suf_m.size(), suf_m.size(), suf_m) == 0) {
            pack_m_idx[nm.substr(0, nm.size() - suf_m.size())] = i;
        }
    }

    std::vector<Iq3SourceTensor> sources;
    auto add_iq3_tensor = [&](int shard_idx, const std::string & name, uint32_t ne0, uint32_t ne1,
                              uint32_t orig_n_exp, uint64_t base_off, uint64_t stride_exp) {
        if ((ne0 % QK_K) != 0 || (ne1 % 4) != 0 || orig_n_exp == 0) {
            std::fprintf(stderr, "WARNING: skipping non-aligned IQ3_S_R4 tensor '%s' (%u x %u x %u)\n",
                         name.c_str(), ne0, ne1, orig_n_exp);
            return;
        }
        const uint64_t nbl_exp = (uint64_t)(ne0 / QK_K) * (uint64_t)(ne1 / 4);
        Iq3SourceTensor st;
        st.shard_idx      = shard_idx;
        st.name           = name;
        st.group_key      = make_group_key(name, st.role_order);
        st.ne0            = ne0;
        st.ne1            = ne1;
        st.n_exp          = std::min(orig_n_exp, max_experts);
        st.src_base_off   = base_off;
        st.src_exp_bytes  = nbl_exp * sizeof(block_iq3_s_r4);
        st.src_stride_exp = (stride_exp > 0) ? stride_exp : st.src_exp_bytes;
        st.nib_exp_bytes  = nbl_exp * sizeof(block_iq3_s_r4_nib);
        sources.push_back(std::move(st));
    };

    // Expand Expert-Pack pairs
    for (const auto & kv : pack_w_idx) {
        auto it_m = pack_m_idx.find(kv.first);
        if (it_m == pack_m_idx.end()) continue;
        const RawTensor & pw = raw_tensors[kv.second];
        const RawTensor & mw = raw_tensors[it_m->second];
        int32_t meta[12] = {};
        FSEEK64(shard_files[mw.shard_idx], (int64_t)mw.file_off, SEEK_SET);
        if (std::fread(meta, sizeof(int32_t), 12, shard_files[mw.shard_idx]) != 12 || meta[0] != kExpkMagic) {
            std::fprintf(stderr, "ERROR: invalid EXPK magic in '%s'\n", mw.name.c_str());
            return 4;
        }
        const int32_t up_type   = meta[1];
        const int32_t gate_type = meta[2];
        const int32_t down_type = meta[3];
        const uint32_t up_ne0   = (uint32_t)meta[4];
        const uint32_t up_ne1   = (uint32_t)meta[5];
        const uint32_t down_ne0 = (uint32_t)meta[6];
        const uint32_t down_ne1 = (uint32_t)meta[7];
        const uint64_t off_up   = (uint32_t)meta[8];
        const uint64_t off_gate = (uint32_t)meta[9];
        const uint64_t off_down = (uint32_t)meta[10];
        const uint64_t stride   = (uint32_t)meta[11];
        const uint32_t n_exp    = (pw.dims.size() >= 2) ? (uint32_t)pw.dims[1] : 0;
        if (up_type == kGgmlTypeIq3SR4) {
            add_iq3_tensor(pw.shard_idx, kv.first + ".ffn_up_exps.weight", up_ne0, up_ne1, n_exp, pw.file_off + off_up, stride);
        }
        if (gate_type == kGgmlTypeIq3SR4) {
            add_iq3_tensor(pw.shard_idx, kv.first + ".ffn_gate_exps.weight", up_ne0, up_ne1, n_exp, pw.file_off + off_gate, stride);
        }
        if (down_type == kGgmlTypeIq3SR4) {
            add_iq3_tensor(pw.shard_idx, kv.first + ".ffn_down_exps.weight", down_ne0, down_ne1, n_exp, pw.file_off + off_down, stride);
        }
    }

    // Standalone 3D IQ3_S_R4 tensors (non-Expert-Pack models or unpacked layers)
    for (const auto & rt : raw_tensors) {
        if (rt.type == kGgmlTypeIq3SR4 && rt.dims.size() == 3) {
            add_iq3_tensor(rt.shard_idx, rt.name, (uint32_t)rt.dims[0], (uint32_t)rt.dims[1],
                           (uint32_t)rt.dims[2], rt.file_off, 0);
        }
    }

    if (sources.empty()) {
        std::fprintf(stderr, "ERROR: no IQ3_S_R4 MoE tensors found!\n");
        return 5;
    }

    // Group by layer so [up_nib | gate_nib | down_nib] sit contiguously per expert (4 KiB aligned!)
    std::map<std::string, std::vector<size_t>> groups;
    for (size_t i = 0; i < sources.size(); ++i) {
        groups[sources[i].group_key].push_back(i);
    }
    for (auto & kv : groups) {
        std::sort(kv.second.begin(), kv.second.end(), [&](size_t a, size_t b) {
            return sources[a].role_order < sources[b].role_order;
        });
    }

    const uint64_t header_table_bytes = sizeof(Iq3NibFileHeader) + sources.size() * sizeof(Iq3NibFileEntry);
    uint64_t cur_off = align_up(header_table_bytes, 4096);

    struct LayerPlan {
        std::string         key;
        std::vector<size_t> idxs;
        uint32_t            n_exp = 0;
        uint64_t            base_off = 0;
        uint64_t            stride_exp = 0;
    };
    std::vector<LayerPlan> plans;
    plans.reserve(groups.size());

    for (const auto & kv : groups) {
        LayerPlan lp;
        lp.key      = kv.first;
        lp.idxs     = kv.second;
        lp.base_off = cur_off;
        lp.n_exp    = sources[lp.idxs[0]].n_exp;
        uint64_t in_exp = 0;
        for (size_t idx : lp.idxs) {
            in_exp = align_up(in_exp, 64);
            sources[idx].nib_in_exp_off = in_exp;
            in_exp += sources[idx].nib_exp_bytes;
        }
        lp.stride_exp = align_up(in_exp, 4096);
        for (size_t idx : lp.idxs) {
            sources[idx].nib_file_off   = lp.base_off + sources[idx].nib_in_exp_off;
            sources[idx].nib_stride_exp = lp.stride_exp;
        }
        cur_off += (uint64_t)lp.n_exp * lp.stride_exp;
        plans.push_back(std::move(lp));
    }

    const uint64_t total_bytes = cur_off;
    std::printf("build_iq3s_nib: %zu IQ3_S_R4 tensors across %zu layers -> %.2f GiB (%llu bytes)\n",
                sources.size(), plans.size(), (double)total_bytes / (1024.0 * 1024.0 * 1024.0),
                (unsigned long long)total_bytes);

    // Prepare header & entry table (sorted by layer/role order)
    Iq3NibFileHeader hdr = {};
    std::memcpy(hdr.magic, "IQ3NIB01", 8);
    hdr.version     = 1;
    hdr.n_entries   = (uint32_t)sources.size();
    hdr.n_exp_max   = max_experts;
    hdr.total_bytes = total_bytes;

    std::vector<Iq3NibFileEntry> entries;
    entries.reserve(sources.size());
    for (const auto & lp : plans) {
        for (size_t idx : lp.idxs) {
            const auto & st = sources[idx];
            Iq3NibFileEntry e = {};
            std::strncpy(e.name, st.name.c_str(), sizeof(e.name) - 1);
            e.nib_offset     = st.nib_file_off;
            e.nib_stride_exp = st.nib_stride_exp;
            e.nib_exp_bytes  = st.nib_exp_bytes;
            e.ne0            = st.ne0;
            e.ne1            = st.ne1;
            e.n_exp          = st.n_exp;
            entries.push_back(e);
        }
    }

    FILE * fout = std::fopen(out_path.c_str(), "wb");
    if (!fout) {
        std::fprintf(stderr, "ERROR: cannot create '%s'\n", out_path.c_str());
        return 6;
    }
    // Use 4 MiB stdio write buffer for peak sequential NVMe throughput
    std::vector<char> io_buf(4u * 1024u * 1024u);
    std::setvbuf(fout, io_buf.data(), _IOFBF, io_buf.size());

    if (std::fwrite(&hdr, sizeof(hdr), 1, fout) != 1 ||
        std::fwrite(entries.data(), sizeof(Iq3NibFileEntry), entries.size(), fout) != entries.size()) {
        std::fprintf(stderr, "ERROR: failed writing header\n");
        std::fclose(fout);
        return 7;
    }
    const uint64_t hdr_pad = align_up(header_table_bytes, 4096) - header_table_bytes;
    if (hdr_pad > 0) {
        std::vector<uint8_t> zeros((size_t)hdr_pad, 0);
        if (std::fwrite(zeros.data(), 1, zeros.size(), fout) != zeros.size()) return 7;
    }

    // Stream layer-by-layer in batches of 16 experts (low RAM, parallel AVX2 conversion)
    constexpr uint32_t kBatchExp = 16;
    uint64_t bytes_written = align_up(header_table_bytes, 4096);
    for (size_t li = 0; li < plans.size(); ++li) {
        const auto & lp = plans[li];
        const size_t n_roles = lp.idxs.size();
        // Per-role raw buffer for up to kBatchExp experts
        std::vector<std::vector<uint8_t>> role_raw(n_roles);
        for (size_t r = 0; r < n_roles; ++r) {
            role_raw[r].resize((size_t)kBatchExp * (size_t)sources[lp.idxs[r]].src_exp_bytes);
        }
        std::vector<uint8_t> batch_out((size_t)kBatchExp * (size_t)lp.stride_exp);

        for (uint32_t e0 = 0; e0 < lp.n_exp; e0 += kBatchExp) {
            const uint32_t cnt = std::min(kBatchExp, lp.n_exp - e0);
            // Read source blocks for this batch
            for (size_t r = 0; r < n_roles; ++r) {
                const auto & st = sources[lp.idxs[r]];
                FILE * fin = shard_files[st.shard_idx];
                for (uint32_t bi = 0; bi < cnt; ++bi) {
                    const uint64_t foff = st.src_base_off + (uint64_t)(e0 + bi) * st.src_stride_exp;
                    FSEEK64(fin, (int64_t)foff, SEEK_SET);
                    uint8_t * dst_raw = role_raw[r].data() + (size_t)bi * (size_t)st.src_exp_bytes;
                    if (std::fread(dst_raw, 1, (size_t)st.src_exp_bytes, fin) != (size_t)st.src_exp_bytes) {
                        std::fprintf(stderr, "ERROR: read failed on '%s' exp %u\n", st.name.c_str(), e0 + bi);
                        return 8;
                    }
                }
            }
            // Zero output batch padding and convert in parallel across CPU threads
            std::memset(batch_out.data(), 0, (size_t)cnt * (size_t)lp.stride_exp);
            #pragma omp parallel for schedule(static)
            for (int bi = 0; bi < (int)cnt; ++bi) {
                uint8_t * exp_out = batch_out.data() + (size_t)bi * (size_t)lp.stride_exp;
                for (size_t r = 0; r < n_roles; ++r) {
                    const auto & st = sources[lp.idxs[r]];
                    const auto * src_blk = (const block_iq3_s_r4 *)(role_raw[r].data() + (size_t)bi * (size_t)st.src_exp_bytes);
                    auto       * dst_blk = (block_iq3_s_r4_nib *)(exp_out + (size_t)st.nib_in_exp_off);
                    const size_t nbl = (size_t)(st.src_exp_bytes / sizeof(block_iq3_s_r4));
                    iq3s_r4_convert_blocks_avx2(src_blk, dst_blk, nbl);
                }
            }
            const size_t wb = (size_t)cnt * (size_t)lp.stride_exp;
            if (std::fwrite(batch_out.data(), 1, wb, fout) != wb) {
                std::fprintf(stderr, "ERROR: write failed on layer %s\n", lp.key.c_str());
                return 9;
            }
            bytes_written += wb;
        }
        if (((li + 1) % 6) == 0 || (li + 1) == plans.size()) {
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            std::printf("  [%2zu/%2zu] %s written (%.2f / %.2f GiB, %.1fs, %.0f MiB/s)\n",
                        li + 1, plans.size(), lp.key.c_str(),
                        (double)bytes_written / (1024.0 * 1024.0 * 1024.0),
                        (double)total_bytes / (1024.0 * 1024.0 * 1024.0),
                        sec, ((double)bytes_written / 1048576.0) / std::max(sec, 0.001));
            std::fflush(stdout);
        }
    }

    std::fclose(fout);
    for (FILE * f : shard_files) if (f) std::fclose(f);

    if (bytes_written != total_bytes) {
        std::fprintf(stderr, "ERROR: size mismatch written=%llu expected=%llu\n",
                     (unsigned long long)bytes_written, (unsigned long long)total_bytes);
        return 10;
    }

    const double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("DONE! Wrote %s (%.2f GiB) in %.2f s\n",
                out_path.c_str(), (double)total_bytes / (1024.0 * 1024.0 * 1024.0), total_sec);
    return 0;
}
