#include "../llama-build-context.h"
#include "../llama-model.h"
#include "../llama-context.h"
#include "../llama-delta-net.h"
#include "../llama-ridgefill.h"
#include "../llama-spec-features-dflash.h"

#include <cmath>
#include <cstdint>
#include <optional>

static ggml_tensor * qwen4exp_grouped_rms(
        ggml_context        * ctx0,
        const llama_hparams & hparams,
        ggml_tensor         * x,
        ggml_tensor         * w,
        int32_t               hc_dim,
        int32_t               nt) {
    ggml_tensor * t = ggml_reshape_2d(ctx0, x, hc_dim, nt);
    return ggml_fused_grouped_rms_norm(ctx0, t, w, hparams.f_norm_rms_eps, hc_dim / x->ne[0]);
}

static bool qwen4exp_has_lora(llama_context & lctx, ggml_tensor * w) {
    for (auto & it : lctx.lora_adapters) {
        if (it.first->get_weight(w)) return true;
    }
    return false;
}

// the low-rank down/up pair is a gate over the normalized streams, not a mixing matrix
static bool qwen4exp_fuse_enabled() {
    static const bool enabled = []() {
        const char * e = std::getenv("GGML_QWEN4_FUSE");
        return (e != nullptr) ? (std::atoi(e) != 0) : true;
    }();
    return enabled;
}

static ggml_tensor * qwen4exp_hc_mix(
        ggml_context      * ctx0,
        llama_context     & lctx,
        ggml_cgraph       * gf,
        const llama_hparams & hparams,
        ggml_tensor       * x,
        ggml_tensor       * w_norm,
        ggml_tensor       * w_down,
        ggml_tensor       * w_up,
        ggml_tensor       * w_inject,
        ggml_tensor      ** inject,
        int32_t             n_embd,
        int                 il,
        const llm_build_cb & cb) {
    const int32_t hc     = hparams.dsv4_hc_mult;
    const int32_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];
    const bool    fuse   = qwen4exp_fuse_enabled();

    ggml_tensor * xn = qwen4exp_grouped_rms(ctx0, hparams, x, w_norm, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo;
    ggml_tensor * w_both = inject && (fuse || nt == 1) ? w_down->view_src : nullptr;
    if (w_both && ggml_is_quantized(w_both->type) &&
            w_both->type == w_down->type && w_both->type == w_inject->type &&
            !qwen4exp_has_lora(lctx, w_down) && !qwen4exp_has_lora(lctx, w_inject)) {
        ggml_tensor * both = ggml_mul_mat(ctx0, w_both, xn);
        cb(both, "mix_down_inject", il);
        const int32_t n_lo  = w_down->ne[1];
        const int32_t n_inj = w_inject->ne[1];
        const size_t  o_lo  = w_down->view_offs/w_both->nb[1]*both->nb[0];
        const size_t  o_inj = w_inject->view_offs/w_both->nb[1]*both->nb[0];
        if (nt == 1) {
            lo      = ggml_reshape_2d(ctx0, ggml_view_1d(ctx0, both, n_lo, o_lo), n_lo, 1);
            *inject = ggml_reshape_2d(ctx0, ggml_view_1d(ctx0, both, n_inj, o_inj), n_inj, 1);
        } else {
            lo      = ggml_view_2d(ctx0, both, n_lo, nt, both->nb[1], o_lo);
            *inject = ggml_view_2d(ctx0, both, n_inj, nt, both->nb[1], o_inj);
        }
    } else {
        lo = llm_build_context::llm_build_lora_mm(lctx, ctx0, w_down, xn);
        if (inject) {
            *inject = llm_build_context::llm_build_lora_mm(lctx, ctx0, w_inject, xn);
        }
    }
    cb(lo, "mix_down", il);
    if (inject) {
        cb(*inject, "hc_inject", il);
        ggml_build_forward_expand(gf, lo);
        ggml_build_forward_expand(gf, *inject);
    }
    lo = ggml_scale(ctx0, lo, 1.0f / (float) hc);
    if (fuse) {
        lo->op_params[2] = 1; // fused scale + silu in L1D
        cb(lo, "mix_down_silu", il);
    } else {
        cb(lo, "mix_down_scaled", il);
        lo = ggml_silu(ctx0, lo);
        cb(lo, "mix_down_silu", il);
    }
    static const bool hc_up_fuse = []() {
        const char * e = std::getenv("GGML_PP_HC_UP_FUSE");
        return (e != nullptr && std::atoi(e) != 0);
    }();
    ggml_tensor * mixed = nullptr;
    if (hc_up_fuse && w_up->type == GGML_TYPE_Q8_0_R8 &&
            (!w_up->buffer || ggml_backend_buffer_is_host(w_up->buffer)) &&
            !qwen4exp_has_lora(lctx, w_up) &&
            hc == 4 && (w_up->ne[0] % 32) == 0 && w_up->ne[1] == hc * n_embd && (n_embd % 64) == 0) {
        mixed = ggml_multi_add_unary_scale_mm(ctx0, w_up, lo, xn, hc, 1.0f / (float) hc, GGML_UNARY_OP_SIGMOID);
    } else {
        auto up = llm_build_context::llm_build_lora_mm(lctx, ctx0, w_up, lo);
        cb(up, "mix_up", il);
        mixed = ggml_multi_add_unary_scale(ctx0, up, xn, hc, 1.0f / (float) hc, GGML_UNARY_OP_SIGMOID);
    }
    cb(mixed, "mixed", il);

    return mixed;
}

// the factor of two centers the weights on one, so an untrained injection is a plain
// residual add
static ggml_tensor * qwen4exp_hc_combine(
        ggml_context        * ctx0,
        const llama_hparams & hparams,
        ggml_tensor         * residual,
        ggml_tensor         * block_out,
        ggml_tensor         * inject,
        int32_t               n_embd,
        int                   il,
        const llm_build_cb  & cb) {
    const int32_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];
    ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);

    if (qwen4exp_fuse_enabled()) {
        // Fuse scale(1/hc) -> sigmoid -> scale(2.0) -> fma into 1 op (-240 barriers/pass)
        ggml_tensor * w = ggml_view_3d(ctx0, inject, 1, hc, nt, inject->nb[0], inject->nb[1], 0);
        ggml_tensor * cur = ggml_fma(ctx0, residual, b, w);
        const float s_in  = 1.0f / (float) hc;
        const float s_out = 2.0f;
        cur->op_params[0] = 1;
        std::memcpy((float *) cur->op_params + 1, &s_in,  sizeof(float));
        std::memcpy((float *) cur->op_params + 2, &s_out, sizeof(float));
        cb(cur, "hc_combine", il);
        return cur;
    }

    auto inject_scaled = ggml_scale(ctx0, inject, 1.0f / (float) hc);
    cb(inject_scaled, "inject_s", il);
    ggml_tensor * w = ggml_sigmoid(ctx0, inject_scaled);
    w = ggml_scale(ctx0, w, 2.0f);
    cb(w, "hc_w", il);
    w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

    ggml_tensor * cur = ggml_fma(ctx0, residual, b, w);
    cb(cur, "hc_combine", il);

    return cur;
}

//   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
//
// the (K-1)*dilation positions reached back live in the tail of this layer's state row.
// Prepending them puts every tap inside the tensor, so none needs a pad or a range test
// Fused zero-transpose, in-place dilated 1D depthwise conv + SiLU + state update for Qwen4Exp PLE.
// Eliminates 21 intermediate ops and 6x [hc_dim, nt] (32 MiB each at nt=1024) simultaneous buffers.
static void qwen4exp_ple_conv_silu_op(
        struct ggml_tensor       * dst,
        const struct ggml_tensor * a,   // normalized [hc_dim, n_tokens] F32 (aliased in-place with dst)
        const struct ggml_tensor * b,   // state_view [hist, hc_dim] F32 inside state_all
        const struct ggml_tensor * c,   // ple_conv1d [kern, hc_dim] F32/F16/BF16
        int                        ith,
        int                        nth,
        void                     * userdata) {
    const uintptr_t packed = (uintptr_t) userdata;
    const int kern  = (int) ((packed >> 16) & 0xFF);
    const int dil   = (int) ((packed >>  8) & 0xFF);
    const bool reset = (packed & 1u) != 0;
    const int hist  = (kern - 1) * dil;

    const int hc_dim = (int) a->ne[0];
    const int nt     = (int) a->ne[1];
    if (hc_dim <= 0 || hist <= 0 || hist > 32 || kern <= 0 || kern > 8) {
        return;
    }

    const int n_blk = (hc_dim + 7) / 8;
    const int blk0  = (n_blk * ith) / nth;
    const int blk1  = (n_blk * (ith + 1)) / nth;
    const int ch0   = blk0 * 8;
    const int ch1   = std::min(hc_dim, blk1 * 8);
    if (ch0 >= ch1) {
        return;
    }

    float * dst_ptr = (float *) dst->data;
    float * st_ptr  = (float *) b->data;
    const char * w_base = (const char *) c->data;
    const size_t w_nb0  = c->nb[0];
    const size_t w_nb1  = c->nb[1];
    const enum ggml_type w_type = c->type;

    int tap_off[8];
    for (int k = 0; k < kern - 1; ++k) {
        tap_off[k] = k * dil;
    }

    for (int ch = ch0; ch < ch1; ch += 8) {
        const int rem = std::min(8, ch1 - ch);
        alignas(32) float ring[32][8];
        alignas(32) float w[8][8];

        if (reset) {
            for (int h = 0; h < hist; ++h) {
                for (int l = 0; l < 8; ++l) ring[h][l] = 0.0f;
            }
        } else {
            for (int l = 0; l < rem; ++l) {
                const float * srow = st_ptr + (size_t) (ch + l) * hist;
                for (int h = 0; h < hist; ++h) {
                    ring[h][l] = srow[h];
                }
            }
        }

        for (int l = 0; l < rem; ++l) {
            const char * wrow = w_base + (size_t) (ch + l) * w_nb1;
            if (w_type == GGML_TYPE_F32) {
                for (int k = 0; k < kern; ++k) {
                    w[k][l] = *(const float *) (wrow + (size_t) k * w_nb0);
                }
            } else if (w_type == GGML_TYPE_F16) {
                for (int k = 0; k < kern; ++k) {
                    w[k][l] = ggml_fp16_to_fp32(*(const ggml_fp16_t *) (wrow + (size_t) k * w_nb0));
                }
            } else {
                for (int k = 0; k < kern; ++k) {
                    w[k][l] = ggml_bf16_to_fp32(*(const ggml_bf16_t *) (wrow + (size_t) k * w_nb0));
                }
            }
        }

        int head = 0;
        if (rem == 8) {
            for (int t = 0; t < nt; ++t) {
                float * row = dst_ptr + (size_t) t * hc_dim + ch;
                alignas(32) float x_cur[8];
                alignas(32) float acc[8];
                for (int l = 0; l < 8; ++l) {
                    x_cur[l] = row[l];
                    acc[l]   = w[kern - 1][l] * x_cur[l];
                }
                for (int k = 0; k < kern - 1; ++k) {
                    int idx = head + tap_off[k];
                    if (idx >= hist) idx -= hist;
                    const float * r = ring[idx];
                    const float * wk = w[k];
                    for (int l = 0; l < 8; ++l) {
                        acc[l] += wk[l] * r[l];
                    }
                }
                for (int l = 0; l < 8; ++l) {
                    const float v = acc[l];
                    row[l] = v / (1.0f + expf(-v));
                    ring[head][l] = x_cur[l];
                }
                if (++head == hist) head = 0;
            }
        } else {
            for (int t = 0; t < nt; ++t) {
                float * row = dst_ptr + (size_t) t * hc_dim + ch;
                for (int l = 0; l < rem; ++l) {
                    const float x_cur = row[l];
                    float acc = w[kern - 1][l] * x_cur;
                    for (int k = 0; k < kern - 1; ++k) {
                        int idx = head + tap_off[k];
                        if (idx >= hist) idx -= hist;
                        acc += w[k][l] * ring[idx][l];
                    }
                    row[l] = acc / (1.0f + expf(-acc));
                    ring[head][l] = x_cur;
                }
                if (++head == hist) head = 0;
            }
        }

        for (int l = 0; l < rem; ++l) {
            float * st_dst = st_ptr + (size_t) (ch + l) * hist;
            for (int h = 0; h < hist; ++h) {
                int idx = head + h;
                if (idx >= hist) idx -= hist;
                st_dst[h] = ring[idx][l];
            }
        }
    }
}

static ggml_tensor * qwen4exp_ple_conv(
        ggml_context        * ctx0,
        ggml_cgraph         * gf,
        const llama_hparams & hparams,
        const llama_model   & model,
        ggml_tensor         * state_all,
        ggml_tensor         * xt,          // [n_tokens, hc_dim]
        int32_t               hc_dim,
        int32_t               n_tokens,
        uint32_t              slot,
        bool                  reset,
        int                   il,
        const llm_build_cb  & cb,
        ggml_tensor         * per_step_ple) {
    const int32_t kern = hparams.ple_conv_kernel;
    const int32_t dil  = hparams.ple_ngram_size;
    const int32_t hist = hparams.ple_conv_state();

    // the delta-net state occupies the front of the row; this history follows it
    const size_t esz     = ggml_element_size(state_all);
    const size_t row_off = esz * (state_all->ne[0] - hist*hc_dim);

    ggml_tensor * state = ggml_cont(ctx0,
            ggml_view_2d(ctx0, state_all, hist, hc_dim, hist*esz, slot*state_all->nb[1] + row_off));
    if (reset) {
        state = ggml_scale(ctx0, state, 0.0f);
    }
    cb(state, "ple_conv_state", il);

    ggml_tensor * conv_in = ggml_concat(ctx0, state, xt, 0); // [hist + n_tokens, hc_dim]

    if (per_step_ple != nullptr && n_tokens > 1) {
        const int64_t ple_dim = hist * hc_dim;
        GGML_ASSERT(per_step_ple->ne[0] >= (n_tokens - 1) * ple_dim);
        for (int32_t i = 0; i < n_tokens - 1; ++i) {
            ggml_tensor * src = ggml_view_2d(ctx0, conv_in, hist, hc_dim, conv_in->nb[1],
                    (size_t) (i + 1) * conv_in->nb[0]);
            ggml_tensor * dst = ggml_view_1d(ctx0, per_step_ple, ple_dim,
                    (size_t) i * ple_dim * ggml_element_size(per_step_ple));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));
        }
    }

    ggml_tensor * conv_out = nullptr;
    for (int32_t k = 0; k < kern; ++k) {
        const int32_t start = hist - (kern - 1 - k)*dil;

        ggml_tensor * shifted = ggml_cont(ctx0,
                ggml_view_2d(ctx0, conv_in, n_tokens, hc_dim, conv_in->nb[1], start*conv_in->nb[0]));

        ggml_tensor * wk = ggml_cont(ctx0,
                ggml_view_2d(ctx0, model.layers[il].ple_conv1d, 1, hc_dim,
                        model.layers[il].ple_conv1d->nb[1],
                        k * model.layers[il].ple_conv1d->nb[0]));
        wk = ggml_reshape_1d(ctx0, wk, hc_dim);
        if (wk->type != GGML_TYPE_F32) {
            wk = ggml_cast(ctx0, wk, GGML_TYPE_F32);
        }

        ggml_tensor * term = ggml_mul(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, shifted)), wk);
        term = ggml_cont(ctx0, ggml_transpose(ctx0, term)); // [n_tokens, hc_dim]

        conv_out = conv_out ? ggml_add(ctx0, conv_out, term) : term;
    }

    // the last `hist` columns are what the next ubatch reaches back into. When the ubatch is
    // shorter than the window they still carry part of the incoming state, which is correct.
    ggml_tensor * tail = ggml_cont(ctx0,
            ggml_view_2d(ctx0, conv_in, hist, hc_dim, conv_in->nb[1],
                    (conv_in->ne[0] - hist) * conv_in->nb[0]));
    ggml_tensor * dst = ggml_view_2d(ctx0, state_all, hist, hc_dim, hist*esz,
            slot*state_all->nb[1] + row_off);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, dst));

    return conv_out;
}

static ggml_tensor * qwen4exp_ple(
        llm_build_context & bctx,
        ggml_context      * ctx0,
        ggml_cgraph       * gf,
        llama_context     & lctx,
        const llama_model & model,
        const llama_hparams & hparams,
        const delta_net   & delta,
        ggml_tensor       * hidden,
        ggml_tensor       * rows,
        ggml_tensor       * state_all,
        bool                reset_state,
        const std::vector<bool> & reset_pos,
        int32_t             n_embd,
        int32_t             n_tokens,
        int                 il,
        const llm_build_cb & cb,
        ggml_tensor       * per_step_ple,
        ggml_tensor       * shared_ple_emb = nullptr) {
    const int32_t hc      = hparams.dsv4_hc_mult;
    const int32_t hc_dim  = hc * n_embd;
    const int32_t n_heads = hparams.ple_n_heads;

    // get_rows lays the head dimension out slowest, which is the flatten order the
    // projections expect; reuse the hoisted graph-wide gather when provided.
    ggml_tensor * emb = shared_ple_emb;
    if (!emb) {
        emb = ggml_get_rows(ctx0, model.tok_embd_per_layer, rows);
        cb(emb, "ple_emb", il);
        emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    }
    cb(emb, "ple_embd", il);

    ggml_tensor * key   = llm_build_context::llm_build_lora_mm(lctx, ctx0, model.layers[il].ple_key,   emb);
    cb(key, "ple_k", il);
    ggml_tensor * value = llm_build_context::llm_build_lora_mm(lctx, ctx0, model.layers[il].ple_value, emb);
    cb(value, "ple_v", il);
    ggml_build_forward_expand(gf, key);
    ggml_build_forward_expand(gf, value);

    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = qwen4exp_grouped_rms(ctx0, hparams,
                ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens), w, hc_dim, n_tokens);
        return ggml_reshape_3d(ctx0, t, n_embd, hc, n_tokens);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    const int32_t ple_kern = hparams.ple_conv_kernel;
    const int32_t ple_dil  = hparams.ple_ngram_size;
    const int32_t ple_hist = hparams.ple_conv_state();
    ggml_tensor * w_conv   = model.layers[il].ple_conv1d;
    const bool can_fuse_ple_conv =
            qwen4exp_fuse_enabled() &&
            delta.batch_shares_one_seq() &&
            (per_step_ple == nullptr || n_tokens == 1) &&
            state_all->type == GGML_TYPE_F32 &&
            w_conv != nullptr &&
            (w_conv->type == GGML_TYPE_F32 || w_conv->type == GGML_TYPE_F16 || w_conv->type == GGML_TYPE_BF16) &&
            ple_kern > 0 && ple_kern <= 8 && ple_hist > 0 && ple_hist <= 32 &&
            (!state_all->buffer || ggml_backend_buffer_is_host(state_all->buffer));

    ggml_tensor * conv_out = nullptr;
    if (can_fuse_ple_conv) {
        const size_t esz     = ggml_element_size(state_all);
        const size_t row_off = esz * (state_all->ne[0] - ple_hist * hc_dim);
        ggml_tensor * st_view = ggml_view_2d(ctx0, state_all, ple_hist, hc_dim, ple_hist * esz,
                delta.state_slot(0) * state_all->nb[1] + row_off);
        void * ud = (void *) (uintptr_t) (((uintptr_t) ple_kern << 16) |
                                          ((uintptr_t) ple_dil  <<  8) |
                                          (reset_state ? 1u : 0u));
        conv_out = ggml_map_custom3_inplace(ctx0, normalized, st_view, w_conv,
                qwen4exp_ple_conv_silu_op, GGML_N_TASKS_MAX, ud);
        conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
        cb(conv_out, "ple_conv_out", il);
    } else {
        ggml_tensor * xt = ggml_cont(ctx0, ggml_transpose(ctx0, normalized)); // [n_tokens, hc_dim]

        if (delta.batch_shares_one_seq()) {
            conv_out = qwen4exp_ple_conv(ctx0, gf, hparams, model, state_all, xt, hc_dim, n_tokens,
                    delta.state_slot(0), reset_state, il, cb, per_step_ple);
        } else {
            // A mixed-sequence ubatch reads a different history per token, exactly as the
            // delta-net path splits it.
            for (int32_t i = 0; i < n_tokens; ++i) {
                ggml_tensor * x_i = ggml_cont(ctx0,
                        ggml_view_2d(ctx0, xt, 1, hc_dim, xt->nb[1], i*xt->nb[0]));
                ggml_tensor * out_i = qwen4exp_ple_conv(ctx0, gf, hparams, model, state_all, x_i, hc_dim, 1,
                        delta.state_slot(i), reset_pos[i], il, cb, nullptr);
                conv_out = conv_out ? ggml_concat(ctx0, conv_out, out_i, 0) : out_i;
            }
        }

        conv_out = ggml_silu(ctx0, conv_out);
        conv_out = ggml_cont(ctx0, ggml_transpose(ctx0, conv_out)); // [hc_dim, n_tokens]
        conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
        cb(conv_out, "ple_conv_out", il);
    }

    GGML_UNUSED(bctx);
    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}

// a query keeps a budget of whole blocks plus the incomplete tail it sits in, where a block is
// compress_ratio consecutive cells scored through the mean of its members' indexer keys
static ggml_tensor * qwen4exp_qsa_mask(
        llm_build_context & bctx,
        ggml_context      * ctx0,
        llama_context     & lctx,
        ggml_cgraph       * gf,
        ggml_tensor       * cur,
        ggml_tensor       * inp_pos,
        ggml_tensor       * KQ_mask,
        int                 il,
        const llm_build_cb & cb,
        ggml_tensor      ** top_k_out,
        bool                cache_only = false) {
    const llama_hparams  & hparams = bctx.hparams;
    const llama_model    & model   = bctx.model;
    const llama_kv_cache & kv_self = bctx.kv_self;

    ggml_tensor * kr_cache = il < (int) kv_self.kr_l.size() ? kv_self.kr_l[il] : nullptr;
    ggml_tensor * kp_cache = il < (int) kv_self.kp_l.size() ? kv_self.kp_l[il] : nullptr;
    if (!kr_cache || !kp_cache || !model.layers[il].indexer_k_proj) {
        return KQ_mask;
    }

    const int32_t idx_dim  = hparams.indexer_head_size;
    const int32_t n_idx_h  = hparams.indexer_n_head;
    const int32_t r        = hparams.dsv4_compress_ratios[il];
    const int32_t n_kv     = bctx.n_kv;
    const int32_t n_tokens = bctx.n_tokens;

    const int32_t top_k_cells = lctx.cparams.dsa_top_k > 0 ? lctx.cparams.dsa_top_k : (int32_t) hparams.indexer_top_k;
    const int32_t width = top_k_cells + r - 1;
    const bool need_q_idx = !cache_only && (width < n_kv);

    // the cached indexer keys are raw: pooling precedes both the norm and the rotation
    // Expand indexer_k_proj and indexer_q_proj consecutively so ggml fuses their shared cur quantization & barrier.
    ggml_tensor * k_raw = llm_build_context::llm_build_lora_mm(lctx, ctx0, model.layers[il].indexer_k_proj, cur);
    cb(k_raw, "qsa_k", il);
    ggml_tensor * q_pre = nullptr;
    if (need_q_idx) {
        q_pre = llm_build_context::llm_build_lora_mm(lctx, ctx0, model.layers[il].indexer_q_proj, cur);
        cb(q_pre, "qsa_q", il);
        ggml_build_forward_expand(gf, k_raw);
        ggml_build_forward_expand(gf, q_pre);
    }
    k_raw = ggml_reshape_2d(ctx0, k_raw, idx_dim, n_tokens);
    cb(k_raw, "qsa_k_raw", il);
    {
        ggml_tensor * kr_view = ggml_view_2d(ctx0, kr_cache, idx_dim, n_tokens,
                ggml_row_size(kr_cache->type, idx_dim),
                ggml_row_size(kr_cache->type, idx_dim) * bctx.kv_head);
        ggml_tensor * kr_cpy = ggml_cpy(ctx0, k_raw, kr_view);
        // the view above bakes kv_head, so register the copy for the offset fixup that
        // update_cache_copies() already applies to the K and V writes of a reused graph
        if (il < (int) lctx.dsa_cache_copies.size()) {
            lctx.dsa_cache_copies[il].cpy  = kr_cpy;
            lctx.dsa_cache_copies[il].step = kr_cache->nb[1];
        }
        ggml_build_forward_expand(gf, kr_cpy);
    }

    const bool multi_seq = lctx.cparams.n_seq_max > 1 && lctx.qsa_multi_active;
    bool cellwise = false;
    int32_t n_blocks = multi_seq ? GGML_PAD((n_kv/r + 1)*lctx.cparams.n_seq_max, 32) : (n_kv + r - 1)/r;
    if (multi_seq) {
        // the plan of this ubatch, when there is one (the reserve graph keeps the bound above)
        for (const auto & p : lctx.qsa_multi) {
            if (p.ratio == r && p.n_blocks <= n_blocks) {
                n_blocks = p.n_blocks;
                cellwise = p.cellwise;
                break;
            }
        }
    }
    GGML_ASSERT(n_blocks <= kp_cache->ne[1]);

    // a raw key never changes once written, so only the blocks this ubatch wrote need pooling
    // again: n_tokens consecutive cells span n_tokens/r, plus one when the run straddles
    const int32_t n_win = multi_seq || lctx.qsa_pooled_stale ? n_blocks : std::min(n_blocks, (n_tokens + r - 1)/r + 1);

    llama_context::qsa_input * inp = nullptr;
    for (auto & q : lctx.inp_qsa) {
        if (q.ratio == (int32_t) r) {
            inp = &q;
            break;
        }
    }
    if (!inp) {
        lctx.inp_qsa.emplace_back();
        inp = &lctx.inp_qsa.back();
        inp->ratio      = (int32_t) r;
        if (!multi_seq) {
            inp->cell_blk = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_kv);
            inp->bias = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_kv, n_tokens);
            inp->cut_mask = inp->bias;
            if (lctx.n_uniq_pos == n_tokens && n_tokens >= r) {
                int nbmask = (n_blocks + 31)/32;
                inp->blk_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, nbmask + r, n_tokens);
            }
        }
        inp->win_blocks = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_win);
        inp->win_cells  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, r*n_win);
        inp->win_pos    = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, GGML_MROPE_SECTIONS*n_win);
        if (lctx.cparams.fused_idx_topk) {
            inp->head_w = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens);
        }
        if (inp->cell_blk) cb(inp->cell_blk, "qsa_cell_blk", -1);
        if (inp->bias) cb(inp->bias, "qsa_bias", -1);
        cb(inp->win_blocks, "qsa_win_blocks", -1);
        cb(inp->win_cells,  "qsa_win_cells",  -1);
        cb(inp->win_pos,    "qsa_win_pos",    -1);
        if (inp->head_w) cb(inp->head_w, "qsa_head_w", -1);
        for (ggml_tensor * t : {inp->cell_blk, inp->bias, inp->win_blocks, inp->win_cells, inp->win_pos, inp->head_w, inp->blk_mask}) {
            if (!t) continue;
            ggml_set_input(t);
            ggml_build_forward_expand(gf, t);
        }
        if (multi_seq) {
            if (cellwise) inp->cell_bias = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, r*n_blocks, n_tokens);
            else inp->pool_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_blocks, n_tokens);
            inp->tail_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, r-1, n_tokens);
            auto bias = cellwise ? inp->cell_bias : inp->pool_mask;
            ggml_set_input(bias);
            ggml_set_input(inp->tail_cells);
            ggml_build_forward_expand(gf, bias);
            ggml_build_forward_expand(gf, inp->tail_cells);
        }
    }

    ggml_tensor * k_all = ggml_view_2d(ctx0, kr_cache, idx_dim, n_kv,
            ggml_row_size(kr_cache->type, idx_dim), 0);

    ggml_tensor * members = ggml_get_rows(ctx0, k_all, inp->win_cells);
    cb(members, "k_all", il);
    members = ggml_reshape_3d(ctx0, members, idx_dim, r, n_win);

    // the gather put each block's members contiguously in one row, which is what multi_add sums
    ggml_tensor * pooled = ggml_multi_add(ctx0,
            ggml_view_2d(ctx0, members, idx_dim, n_win, members->nb[2], 0), r);
    pooled = ggml_scale(ctx0, pooled, 1.0f/(float) r);
    cb(pooled, "qsa_k_pooled", il);

    int sections[GGML_MROPE_SECTIONS];
    std::copy(hparams.rope_sections.begin(), hparams.rope_sections.begin() + GGML_MROPE_SECTIONS, sections);

    // rope reads [n_dims, n_head, n_tokens], and a block stands in for one token here
    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_win);
    pooled = llm_build_context::llm_build_norm(ctx0, pooled, hparams,
            model.layers[il].indexer_k_norm, nullptr, LLM_NORM_RMS, cb, il);
    pooled = ggml_rope_multi(ctx0, pooled, inp->win_pos, nullptr,
            bctx.n_rot, sections, bctx.rope_type, bctx.n_ctx_orig, bctx.freq_base, bctx.freq_scale,
            bctx.ext_factor, bctx.attn_factor, bctx.beta_fast, bctx.beta_slow);
    pooled = ggml_reshape_2d(ctx0, pooled, idx_dim, n_win);
    cb(pooled, "qsa_k_win", il);

    // score against the scatter's result, not the cache, so the read depends on the write
    // rather than merely following it into the graph
    ggml_tensor * kp_all = ggml_set_rows(ctx0, kp_cache, pooled, inp->win_blocks);
    cb(kp_all, "qsa_k_scatter", il);

    pooled = ggml_view_2d(ctx0, kp_all, idx_dim, n_blocks,
            ggml_row_size(kp_cache->type, idx_dim), 0);
    cb(pooled, "qsa_k", il);

    // at n_kv the cut keeps every cell and scoring cannot change the mask. The pooling above
    // still had to run: it is the only chance these blocks get to enter the cache
    if (!need_q_idx) {
        ggml_build_forward_expand(gf, kp_all);
        return KQ_mask;
    }

    ggml_tensor * q = q_pre;
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = llm_build_context::llm_build_norm(ctx0, q, hparams,
            model.layers[il].indexer_q_norm, nullptr, LLM_NORM_RMS, cb, il);
    q = ggml_rope_multi(ctx0, q, inp_pos, nullptr,
            bctx.n_rot, sections, bctx.rope_type, bctx.n_ctx_orig, bctx.freq_base, bctx.freq_scale,
            bctx.ext_factor, bctx.attn_factor, bctx.beta_fast, bctx.beta_slow);
    cb(q, "qsa_q", il);


    if (multi_seq) {
        // Select whole sequence-local blocks. Mapping a shared cell to one pooled
        // key would lose another sequence's block when they fork inside a block.
        const int32_t n_top = cellwise ? std::min(r*n_blocks, top_k_cells) : std::min(n_blocks, top_k_cells/r);
        ggml_tensor * top = nullptr;
        if (lctx.cparams.fused_idx_topk && n_top < n_blocks) {
            // the fused scorer over blocks, with the block mask as its cut and group size 1
            top = ggml_indexer_topk(ctx0, pooled, q, inp->head_w, inp->pool_mask, nullptr,
                    GGML_UNARY_OP_RELU, n_top, 1, false, nullptr);
        } else {
            auto score = ggml_mul_mat(ctx0, pooled, ggml_reshape_2d(ctx0, ggml_cont(ctx0, q), idx_dim, n_idx_h*n_tokens));
            score = ggml_reshape_3d(ctx0, score, n_blocks, n_idx_h, n_tokens);
            score = ggml_relu(ctx0, score);
            score = ggml_reshape_2d(ctx0, ggml_sum_rows_ext(ctx0, score, 1), n_blocks, n_tokens);
            if (cellwise) {
                score = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, score, 1, n_blocks, n_tokens), r, n_blocks, n_tokens, 1);
                score = ggml_reshape_2d(ctx0, score, r*n_blocks, n_tokens);
            }
            score = ggml_add(ctx0, score, cellwise ? inp->cell_bias : inp->pool_mask);
            top = ggml_cont(ctx0, ggml_top_k(ctx0, score, n_top));
        }
        const int32_t stride = cellwise ? 1 : r;
        auto member_ids = ggml_reshape_4d_ext(ctx0, inp->win_cells, GGML_TYPE_F32, stride, r*n_blocks/stride, 1, 1);
        auto selected = ggml_get_rows(ctx0, member_ids, ggml_reshape_1d(ctx0, top, n_top*n_tokens));
        selected = ggml_reshape_2d(ctx0, selected, stride*n_top, n_tokens);
        selected = ggml_concat(ctx0, selected, inp->tail_cells, 0);
        selected = ggml_reshape_4d_ext(ctx0, selected, GGML_TYPE_I32, stride*n_top + r-1, n_tokens, 1, 1);
        ggml_build_forward_expand(gf, selected);
        *top_k_out = selected;
        return ggml_indexer_mask(ctx0, KQ_mask, selected);
    }

    auto cut_mask = inp->cut_mask;
    GGML_ASSERT(cut_mask);

    // top-k selects cells, not blocks: every cell carries its own block's pooled key, so the
    // causal mask can still drop cells inside a selected block. The op scores and sorts
    // internally, so the n_kv by n_tokens score matrix is never materialized.
    if (lctx.cparams.fused_idx_topk) {
        ggml_tensor * fused = ggml_indexer_topk(ctx0, pooled, q, inp->head_w, cut_mask, inp->cell_blk,
                GGML_UNARY_OP_RELU, width, r, false, nullptr);
        fused->src[6] = inp->blk_mask;
        cb(fused, "qsa_top_k", il);
        ggml_build_forward_expand(gf, fused);
        ggml_tensor * mask = ggml_indexer_mask(ctx0, KQ_mask, fused);
        cb(mask, "qsa_mask", il);
        *top_k_out = fused;
        return mask;
    }

    ggml_tensor * score = ggml_mul_mat(ctx0, pooled,
            ggml_reshape_2d(ctx0, ggml_cont(ctx0, q), idx_dim, n_idx_h*n_tokens));
    cb(score, "score", il);
    score = ggml_reshape_3d(ctx0, score, n_blocks, n_idx_h, n_tokens);
    score = ggml_relu(ctx0, score);
    score = ggml_cont(ctx0, ggml_permute(ctx0, score, 1, 0, 2, 3));
    score = ggml_sum_rows(ctx0, score);
    score = ggml_reshape_2d(ctx0, score, n_blocks, n_tokens);
    cb(score, "qsa_score", il);

    // expanding the block indices instead would need an integer multiply-add ggml has no op
    // for. get_rows gathers rows, so the scores are transposed first
    ggml_tensor * expanded = ggml_get_rows(ctx0,
            ggml_cont(ctx0, ggml_transpose(ctx0, score)), inp->cell_blk);
    cb(expanded, "expanded", il);
    expanded = ggml_cont(ctx0, ggml_transpose(ctx0, expanded));

    expanded = ggml_add(ctx0, expanded, cut_mask);
    cb(expanded, "qsa_score_cells", il);

    ggml_tensor * top_k = ggml_cont(ctx0, ggml_top_k(ctx0, expanded, width));
    cb(top_k, "qsa_top_k", il);

    ggml_tensor * mask = ggml_indexer_mask(ctx0, KQ_mask, top_k);
    cb(mask, "qsa_mask", il);
    *top_k_out = top_k;

    return mask;
}

static bool qwen4exp_qsa_gather(
        llm_build_context & bctx,
        ggml_context      * ctx0,
        ggml_tensor       * top_k,
        int32_t             n_pad,
        ggml_tensor       * KQ_mask,
        int                 il,
        const llm_build_cb & cb,
        ggml_tensor      ** k_out,
        ggml_tensor      ** v_out,
        ggml_tensor      ** mask_out) {
    *k_out = *v_out = nullptr;

    const llama_hparams  & hparams = bctx.hparams;
    const llama_kv_cache & kv_self = bctx.kv_self;

    ggml_tensor * k_cache = kv_self.k_l[il];
    ggml_tensor * v_cache = kv_self.v_l[il];

    if (bctx.n_tokens != 1 || !bctx.cparams.flash_attn || k_cache->extra || v_cache->extra) {
        return false;
    }

    const int32_t n_head_kv     = hparams.n_head_kv(il);
    const int32_t n_embd_head_k = hparams.n_embd_head_k(il);
    const int32_t n_embd_head_v = hparams.n_embd_head_v(il);
    // K cache is [n_embd_head_k, n_head_kv*cells]; one cell is n_head_kv rows
    const size_t  k_cell = k_cache->nb[1]*n_head_kv;
    const size_t  v_cell = ggml_row_size(v_cache->type, hparams.n_embd_v_gqa(il));

    const int32_t n_cells = kv_self.rows(il);
    const int32_t width   = top_k->ne[0];

    // not worth the extra copy until the cache is a few times the selection width
    if (3*n_pad > bctx.n_kv) {
        return false;
    }

    // pad the indices to the FA granularity; extra entries hit cell 0 and get masked. No I32 PAD, but it only copies
    ggml_tensor * idx = ggml_reshape_1d(ctx0, top_k, width);
    if (n_pad != width) {
        idx = ggml_reshape_4d_ext(ctx0, idx, GGML_TYPE_F32, width, 1, 1, 1);
        idx = ggml_pad(ctx0, idx, n_pad - width, 0, 0, 0);
        idx = ggml_reshape_1d(ctx0, ggml_reshape_4d_ext(ctx0, idx, GGML_TYPE_I32, n_pad, 1, 1, 1), n_pad);
    }

    ggml_tensor * k = ggml_reshape_4d_ext(ctx0, k_cache, GGML_TYPE_F32, k_cell/sizeof(float), n_cells, 1, 1);
    k = ggml_get_rows(ctx0, k, idx);
    cb(k, "gather_k", il);
    k = ggml_reshape_4d_ext(ctx0, k, k_cache->type, n_embd_head_k, n_head_kv, n_pad, 1);
    *k_out = ggml_view_3d(ctx0, k, n_embd_head_k, n_pad, n_head_kv, k->nb[2], k->nb[1], 0);
    cb(*k_out, "qsa_k_sel", il);

    ggml_tensor * v = ggml_reshape_4d_ext(ctx0, v_cache, GGML_TYPE_F32, v_cell/sizeof(float), n_cells, 1, 1);
    v = ggml_get_rows(ctx0, v, idx);
    cb(v, "gather_v", il);
    v = ggml_reshape_4d_ext(ctx0, v, v_cache->type, n_embd_head_v, n_head_kv, n_pad, 1);
    *v_out = ggml_view_3d(ctx0, v, n_embd_head_v, n_pad, n_head_kv, v->nb[2], v->nb[1], 0);
    cb(*v_out, "qsa_v_sel", il);

    // gather the mask too: a selected cell can belong to another sequence or lie past its end
    ggml_tensor * m = ggml_view_2d(ctx0, KQ_mask, 1, bctx.n_kv, ggml_element_size(KQ_mask), 0);
    m = ggml_get_rows(ctx0, m, ggml_reshape_1d(ctx0, top_k, width));
    cb(m, "gather_m", il);
    ggml_tensor * tail = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_pad*KQ_mask->ne[1] - width);
    tail = ggml_fill_inplace(ctx0, tail, -INFINITY);
    m = ggml_concat(ctx0, ggml_reshape_1d(ctx0, m, width), tail, 0);
    cb(m, "m_concat", il);
    m = ggml_cast(ctx0, m, GGML_TYPE_F16);
    cb(m, "m_cast", il);
    *mask_out = ggml_reshape_2d(ctx0, m, n_pad, KQ_mask->ne[1]);
    cb(*mask_out, "qsa_mask_sel", il);

    return true;
}

static void qwen4exp_ridgefill_kv_store(
        llm_build_context & bctx,
        ggml_context      * ctx0,
        llama_context     & lctx,
        ggml_cgraph       * gf,
        ggml_tensor       * cur,
        ggml_tensor       * inp_pos,
        int                 il,
        const llm_build_cb & cb) {
    const llama_hparams  & hparams = bctx.hparams;
    const llama_cparams  & cparams = bctx.cparams;
    const llama_model    & model   = bctx.model;
    const llama_kv_cache & kv_self = bctx.kv_self;

    // The Qwen4 HC mixer already normalized cur. Match build_std_attention's
    // null norm and rope factors, including per-layer RoPE settings.
    ggml_tensor * Kcur = llm_build_context::llm_build_lora_mm(lctx, ctx0, model.layers[il].wk, cur);
    cb(Kcur, "Kcur", il);
    ggml_tensor * Vcur = llm_build_context::llm_build_lora_mm(lctx, ctx0, model.layers[il].wv, cur);
    cb(Vcur, "Vcur", il);
    ggml_build_forward_expand(gf, Kcur);
    ggml_build_forward_expand(gf, Vcur);

    const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head_k, Kcur->ne[0] / n_embd_head_k, bctx.n_tokens);
    if (model.layers[il].attn_k_norm) {
        Kcur = llm_build_context::llm_build_norm(ctx0, Kcur, hparams,
                model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, cb, il);
        cb(Kcur, "Kcur_normed", il);
    }

    int sections[GGML_MROPE_SECTIONS];
    std::copy(hparams.rope_sections.begin(), hparams.rope_sections.begin() + GGML_MROPE_SECTIONS, sections);
    const float base = hparams.has_rope_freq_base_per_layer ? hparams.rope_freq_base_per_layer[il] : cparams.rope_freq_base;
    Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr,
            hparams.rope_n_rot(il), sections, bctx.rope_type, bctx.n_ctx_orig, base, hparams.rope_freq_scale_train,
            bctx.ext_factor, bctx.attn_factor, bctx.beta_fast, bctx.beta_slow);
    cb(Kcur, "Kcur_roped", il);

    if (cparams.k_cache_hadamard) {
        if (int block_size = model.hadamard_size_k(il); block_size > 0) {
            Kcur = ggml_hadamard(ctx0, Kcur, block_size);
            cb(Kcur, "Kcur_hadamard", il);
        }
    }
    if (cparams.v_cache_hadamard) {
        if (int block_size = model.hadamard_size_v(il); block_size > 0) {
            Vcur = ggml_hadamard(ctx0, Vcur, block_size);
        }
    }

    ggml_build_forward_expand(gf, Kcur);
    ggml_build_forward_expand(gf, Vcur);

    const bool compacted = kv_self.is_compacted(il);
    const int32_t store_head = compacted ? bctx.swa_head : bctx.kv_head;
    llm_build_context::llm_build_kv_store(lctx, ctx0, hparams, cparams, kv_self, gf,
            Kcur, Vcur, bctx.n_tokens, store_head, cb, il);
}

ggml_cgraph * llm_build_context::build_qwen4exp() {

    ggml_cgraph * gf = new_graph_custom();

    const bool is_mtp = lctx.cparams.mtp_op_type != MTP_OP_NONE;
    const bool emit_logits = lctx.cparams.mtp_op_type == MTP_OP_DRAFT_GEN ||
            lctx.cparams.mtp_op_type == MTP_OP_UPDATE_ACCEPTED;

    // the MTP pass walks only the QSA tail: no recurrent state, so the draft
    // context has zero qnext state slots and the delta-net ctor must not run
    std::optional<delta_net> delta_opt;
    if (!is_mtp) {
        delta_opt.emplace(lctx, batch);
    }

    const int32_t n_embd_head = hparams.n_embd_head_v(0);
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k(0));

    const int32_t hc = hparams.dsv4_hc_mult;

    const int n_layer_begin = is_mtp ? n_layer - hparams.nextn_predict_layers : 0;
    const int n_layer_end   = is_mtp ? n_layer : n_layer - hparams.nextn_predict_layers;

    ggml_tensor * inp_pos = build_inp_pos();
    ggml_tensor * inp_out_ids = (n_outputs > 0 && (is_mtp || n_tokens > 1)) ? build_inp_out_ids() : nullptr;
    ggml_tensor * KQ_mask = build_inp_KQ_mask();

    float KQ_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    ggml_tensor * res_hc = nullptr;
    if (is_mtp) {
        // the fill sites assert on these buffers; the MTP graph consumes neither
        lctx.inp_s_seq_qnext = nullptr;
        lctx.inp_ple_rows    = nullptr;

        const int32_t hc_dim = hc * n_embd;
        ggml_tensor * hidden = build_inp_mtp_states(hc_dim);       // target's pre-mixer wide stream
        ggml_tensor * tok    = build_inp_embd_mtp(model.tok_embd); // [n_embd, n_tokens]
        const auto & nextn = model.layers[n_layer_begin].nextn;

        // normalize the embedding (n_embd) and the wide hidden stream (hc*n_embd)
        ggml_tensor * e = ggml_rms_norm(ctx0, tok, hparams.f_norm_rms_eps);
        e = ggml_mul(ctx0, e, nextn.enorm);

        ggml_tensor * h = ggml_rms_norm(ctx0, hidden, hparams.f_norm_rms_eps);
        h = ggml_mul(ctx0, h, nextn.hnorm);

        // eh_proj is [fc_embedding | fc_hidden] along its input dimension.
        // Concatenating e_norm and h_norm per stream therefore preserves the old
        // fc_embedding@e_norm + fc_hidden@h_norm entry result in one matmul.
        e = ggml_repeat_4d(ctx0,
                ggml_reshape_3d(ctx0, e, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
        h = ggml_reshape_3d(ctx0, h, n_embd, hc, n_tokens);
        ggml_tensor * eh = ggml_concat(ctx0, e, h, 0);
        cb(eh, "mtp_eh_concat", n_layer_begin);

        static const int eh_2d_enabled = []() {
            const char * v = std::getenv("GGML_PP_EH_2D");
            return (v != nullptr) ? std::atoi(v) : 0;
        }();
        if (eh_2d_enabled > 0 && n_tokens > 1 &&
                nextn.eh_proj->ne[2] == 1 && nextn.eh_proj->ne[3] == 1 &&
                ggml_is_contiguous(eh)) {
            ggml_tensor * eh_2d = ggml_reshape_2d(ctx0, eh, 2 * n_embd, hc * n_tokens);
            res_hc = llm_build_lora_mm(lctx, ctx0, nextn.eh_proj, eh_2d);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, n_tokens);
        } else {
            res_hc = llm_build_lora_mm(lctx, ctx0, nextn.eh_proj, eh);
        }
        cb(res_hc, "mtp_eh_proj", n_layer_begin);
    } else {
        ggml_tensor * inpL = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);

        lctx.inp_s_seq_qnext = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, n_tokens);
        cb(lctx.inp_s_seq_qnext, "inp_s_seq_qnext", -1);
        ggml_set_input(lctx.inp_s_seq_qnext);

        // the wide residual starts as hc identical copies of the embedding
        res_hc = ggml_repeat_4d(ctx0,
                ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
                n_embd, hc, n_tokens, 1);
        cb(res_hc, "hc_residual", -1);

        if (hparams.ple_n_heads > 0) {
            lctx.inp_ple_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, hparams.ple_n_heads * n_tokens);
            cb(lctx.inp_ple_rows, "inp_ple_rows", -1);
            ggml_set_input(lctx.inp_ple_rows);
        } else {
            lctx.inp_ple_rows = nullptr;
        }
    }

    // the same test the delta-net path uses for its own state
    const bool ple_reset_state = batch.pos != nullptr && batch.pos[0] == 0;
    std::vector<bool> ple_reset_pos(n_tokens, false);
    for (int32_t i = 0; i < n_tokens && batch.pos != nullptr; ++i) {
        ple_reset_pos[i] = batch.pos[i] == 0;
    }

    // Hoist the model-wide PLE embedding gather once across all PLE layers in this graph
    ggml_tensor * shared_ple_emb = nullptr;
    if (!is_mtp && lctx.inp_ple_rows != nullptr && model.tok_embd_per_layer != nullptr) {
        bool any_ple = false;
        for (int il = n_layer_begin; il < n_layer_end; ++il) {
            if (hparams.is_ple(il)) { any_ple = true; break; }
        }
        if (any_ple) {
            ggml_tensor * raw_ple = ggml_get_rows(ctx0, model.tok_embd_per_layer, lctx.inp_ple_rows);
            cb(raw_ple, "ple_emb", -1);
            shared_ple_emb = ggml_reshape_2d(ctx0, raw_ple, hparams.ple_head_dim * hparams.ple_n_heads, n_tokens);
        }
    }

    // RidgeFill v2 (arXiv:2611.09709): opt-in prefix prefill late-layer cache fill, calibration & eval.
    const bool rf_supported = !is_mtp && !lctx.dflash.capture && model.split_mode != LLAMA_SPLIT_MODE_GRAPH;
    const bool cal_ridgefill  = rf_supported && llama_ridgefill_cal_enabled() && n_tokens >= 16;
    const bool eval_ridgefill = rf_supported && !cal_ridgefill && llama_ridgefill_eval_enabled() && n_tokens >= 16;

    int32_t rf_pos_min = 0;
    int32_t rf_pos_max = 0;
    int32_t rf_seq_id  = 0;
    bool    rf_same_seq = true;
    if (batch.pos != nullptr && n_tokens > 0) {
        rf_pos_min = batch.pos[0];
        rf_pos_max = batch.pos[0];
        for (int32_t i = 1; i < n_tokens; ++i) {
            if (batch.pos[i] < rf_pos_min) rf_pos_min = batch.pos[i];
            if (batch.pos[i] > rf_pos_max) rf_pos_max = batch.pos[i];
        }
    }
    if (batch.seq_id != nullptr && n_tokens > 0) {
        rf_seq_id = batch.seq_id[0][0];
        for (int32_t i = 0; i < n_tokens; ++i) {
            if ((batch.n_seq_id && batch.n_seq_id[i] != 1) || batch.seq_id[i][0] != rf_seq_id) {
                rf_same_seq = false;
                break;
            }
        }
    }

    const bool use_ridgefill = rf_supported && !cal_ridgefill && !eval_ridgefill &&
            llama_ridgefill_should_fill_ubatch(
                    is_mtp, n_tokens, n_outputs, n_embd, hc, n_layer_end,
                    rf_pos_min, rf_pos_max, rf_seq_id, rf_same_seq);
    const bool rf_4stream = llama_ridgefill_uses_4stream();
    const int32_t rf_split = (use_ridgefill || cal_ridgefill || eval_ridgefill)
            ? llama_ridgefill_split_layer(n_layer_end)
            : n_layer_end;
    ggml_tensor * rf_shape_ref = nullptr;
    ggml_tensor * rf_h_split   = nullptr;
    ggml_tensor * rf_last_pred = nullptr;

    auto store_ridgefill_state = [&](ggml_tensor * input, int il) {
        if (hparams.is_recurrent(il)) {
            delta_opt->build_layer_attn_linear(ctx0, gf, input, nullptr, il, cb,
                    /* external_residual */ true,
                    hparams.ssm_output_gate_silu ? GGML_UNARY_OP_SILU : GGML_UNARY_OP_SIGMOID,
                    /* cache_only */ true);
        } else {
            if (hparams.is_qsa(il)) {
                ggml_tensor * top_k = nullptr;
                qwen4exp_qsa_mask(*this, ctx0, lctx, gf, input, inp_pos, KQ_mask, il, cb, &top_k,
                        /* cache_only */ true);
            }
            qwen4exp_ridgefill_kv_store(*this, ctx0, lctx, gf, input, inp_pos, il, cb);
        }
        rf_last_pred = input;
    };

    for (int il = n_layer_begin; il < n_layer_end; ++il) {
        ggml_tensor * inject = nullptr;

        ggml_tensor * per_step_ple = nullptr;
        if (!is_mtp && lctx.kv_self.save_per_step_ssm && n_tokens > 1 &&
                n_tokens <= lctx.kv_self.ckpt.per_step_max_allocated &&
                il < (int) lctx.kv_self.ckpt.per_step_ple.size() &&
                !lctx.kv_self.ckpt.per_step_ple[il].empty()) {
            per_step_ple = lctx.kv_self.ckpt.per_step_ple[il][0];
        }

        if (use_ridgefill && il > rf_split) {
            // Predict layer `il` sequence-mixer input from h_S (4-stream res_hc in v2, 1-stream cur in v1),
            // update only caches, and skip attention output, HC combine, and the entire MoE FFN.
            ggml_tensor * cur_pred = llama_ridgefill_build_project(ctx0, rf_shape_ref, rf_h_split, il);
            cb(cur_pred, "rf_pred", il);

            if (hparams.is_ple(il)) {
                ggml_tensor * ple_in = ggml_repeat_4d(ctx0,
                        ggml_reshape_3d(ctx0, cur_pred, n_embd, 1, n_tokens),
                        n_embd, hc, n_tokens, 1);
                ggml_tensor * ple_out = qwen4exp_ple(*this, ctx0, gf, lctx, model, hparams, *delta_opt,
                        ple_in, lctx.inp_ple_rows, kv_self.s_l[il], ple_reset_state, ple_reset_pos,
                        n_embd, n_tokens, il, cb, per_step_ple, shared_ple_emb);
                ggml_build_forward_expand(gf, ple_out);
            }

            store_ridgefill_state(cur_pred, il);
            continue;
        }

        if (hparams.is_ple(il)) {
            res_hc = qwen4exp_ple(*this, ctx0, gf, lctx, model, hparams, *delta_opt, res_hc, lctx.inp_ple_rows,
                    kv_self.s_l[il], ple_reset_state, ple_reset_pos, n_embd, n_tokens, il, cb, per_step_ple, shared_ple_emb);
        }

        if ((cal_ridgefill || (eval_ridgefill && rf_4stream)) && il == rf_split) {
            // Capture all 4 Gated Residual streams entering split layer S: [4 * n_embd, n_tokens] F32.
            ggml_tensor * hc_c = ggml_is_contiguous(res_hc) ? res_hc : ggml_cont(ctx0, res_hc);
            ggml_tensor * hc_flat = ggml_reshape_2d(ctx0, hc_c, hc * n_embd, n_tokens);
            hc_flat = cal_ridgefill
                    ? llama_ridgefill_build_cal_tap(ctx0, hc_flat, il, rf_split, n_layer_end)
                    : llama_ridgefill_build_eval_tap(ctx0, hc_flat, il, rf_split, n_layer_end);
            ggml_build_forward_expand(gf, hc_flat);
        }

        ggml_tensor * cur = qwen4exp_hc_mix(ctx0, lctx, gf, hparams, res_hc,
                model.layers[il].hc_attn_norm, model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,   model.layers[il].hc_attn_inject,
                &inject, n_embd, il, cb);
        if (cal_ridgefill && il > rf_split) {
            cur = llama_ridgefill_build_cal_tap(ctx0, cur, il, rf_split, n_layer_end);
        } else if (eval_ridgefill && (il > rf_split || (!rf_4stream && il == rf_split))) {
            cur = llama_ridgefill_build_eval_tap(ctx0, cur, il, rf_split, n_layer_end);
        }
        if (use_ridgefill && il == rf_split) {
            // Layer `rf_split` already has exact res_hc & cur: update its cache only and skip its FFN.
            rf_shape_ref = cur;
            if (rf_4stream) {
                ggml_tensor * hc_c = ggml_is_contiguous(res_hc) ? res_hc : ggml_cont(ctx0, res_hc);
                ggml_tensor * hc_flat = ggml_reshape_2d(ctx0, hc_c, hc * n_embd, n_tokens);
                rf_h_split = llama_ridgefill_build_quantize(ctx0, hc_flat);
                cb(rf_h_split, "rf_h_split_q", il);
                ggml_build_forward_expand(gf, rf_h_split);
            } else {
                rf_h_split = cur;
            }
            store_ridgefill_state(cur, il);
            continue;
        }
        if (!is_mtp && lctx.dflash.capture && lctx.dflash.capture->attn_input && il > 0 &&
                llama_dflash_capture_layer_requested(lctx.dflash.capture->layer_ids, il - 1)) {
            cb(cur, "l_out", il - 1);
        }

        if (hparams.is_recurrent(il)) {
            cur = delta_opt->build_layer_attn_linear(ctx0, gf, cur, nullptr, il, cb, /* external_residual */ true,
                    hparams.ssm_output_gate_silu ? GGML_UNARY_OP_SILU : GGML_UNARY_OP_SIGMOID);
        } else {
            // the indexer reads the same block input as q/k/v, and returns the causal mask
            // itself when the layer carries no compression ratio
            ggml_tensor * top_k = nullptr;
            ggml_tensor * mask = hparams.is_qsa(il)
                ? qwen4exp_qsa_mask(*this, ctx0, lctx, gf, cur, inp_pos, KQ_mask, il, cb, &top_k)
                : KQ_mask;

            ggml_tensor * k_sel = nullptr;
            ggml_tensor * v_sel = nullptr;
            const int32_t n_pad = top_k
                ? GGML_PAD(top_k->ne[0], llama_kv_cache::get_padding(cparams.flash_attn)) : 0;
            const bool gathered = top_k &&
                qwen4exp_qsa_gather(*this, ctx0, top_k, n_pad, KQ_mask, il, cb, &k_sel, &v_sel, &mask);

            ggml_tensor * selected = nullptr;
            if (top_k && !gathered && flash_attn && !kv_self.k_l[il]->extra && !kv_self.v_l[il]->extra) {
                int n_kv_min = ggml_backend_buffer_is_host(kv_self.k_l[il]->buffer) ? 3*n_pad : 8*n_pad;
                if (n_kv_min <= n_kv) {
                    selected = ggml_indexer_mask_to_index(ctx0, KQ_mask, top_k, n_pad);
                    cb(selected, "qsa_mask_idx", il);
                    ggml_build_forward_expand(gf, selected);
                    mask = nullptr;
                }
            }

            const int n_nodes = gf->n_nodes;
            cur = build_std_attention(gf, nullptr, cur, inp_pos, nullptr, nullptr,
                    mask, nullptr, nullptr, KQ_scale, 0.0f, 0, il, true, false,
                    /* add_input */ false, /* is_norm */ false, /* is_multi */ true,
                    nullptr, -1, 0.0f, nullptr, gathered ? &k_sel : nullptr, gathered ? &v_sel : nullptr);
            if (selected) {
                for (int i = n_nodes; i < gf->n_nodes; ++i) {
                    ggml_tensor * node = gf->nodes[i];
                    if (node->op == GGML_OP_FLASH_ATTN_EXT && node->src[3] == mask) {
                        node->src[5] = selected;
                    }
                }
            }
        }

        res_hc = qwen4exp_hc_combine(ctx0, hparams, res_hc, cur, inject, n_embd, il, cb);

        cur = qwen4exp_hc_mix(ctx0, lctx, gf, hparams, res_hc,
                model.layers[il].hc_ffn_norm, model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,   model.layers[il].hc_ffn_inject,
                &inject, n_embd, il, cb);

        if (model.layers[il].ffn_gate_inp) {
            int64_t layer_n_exp_used = n_expert_used;
            if (is_mtp) {
                static const int mtp_exp_used = []() {
                    const char * e = std::getenv("GGML_MTP_EXPERT_USED");
                    return (e != nullptr) ? std::atoi(e) : 0;
                }();
                if (mtp_exp_used > 0 && mtp_exp_used < layer_n_exp_used) {
                    layer_n_exp_used = mtp_exp_used;
                }
            }
            cur = llm_build_std_moe_ffn(ctx0, lctx, nullptr, cur,
                    model.layers[il].ffn_gate_inp,  nullptr,
                    model.layers[il].ffn_up_exps,   nullptr,
                    model.layers[il].ffn_gate_exps, nullptr,
                    model.layers[il].ffn_down_exps, nullptr,
                    nullptr,
                    model.layers[il].ffn_up_shexp,    nullptr,
                    model.layers[il].ffn_gate_shexp,  nullptr,
                    model.layers[il].ffn_down_shexp,  nullptr,
                    n_expert, layer_n_exp_used,
                    LLM_FFN_SILU, true, false, 0.0f,
                    LLM_EXPERT_GATING_FUNC_SOFTMAX,
                    LLM_FFN_SILU, cb, il, gf, /* add_input */ false, model.layers[il].ffn_up_gate_exps, nullptr,
                    model.layers[il].ffn_gate_inp_shexp);
        } else {
            cur = llm_build_ffn(ctx0, lctx, nullptr, cur,
                    model.layers[il].ffn_up,   nullptr, nullptr,
                    model.layers[il].ffn_gate, nullptr, nullptr,
                    model.layers[il].ffn_down, nullptr, nullptr,
                    nullptr,
                    LLM_FFN_SILU, LLM_FFN_PAR, cb, il, gf);
        }

        res_hc = qwen4exp_hc_combine(ctx0, hparams, res_hc, cur, inject, n_embd, il, cb);
        res_hc = lctx.cvec.apply_to(ctx0, res_hc, il);
        const bool tap = !is_mtp && lctx.dflash.capture &&
                llama_dflash_capture_layer_requested(lctx.dflash.capture->layer_ids, il);
        if (tap && !lctx.dflash.capture->attn_input) {
            ggml_tensor * capture = llama_dflash_hc_mean_for_capture(ctx0, res_hc, hparams.dsv4_hc_mult);
            cb(capture, "l_out", il);
            ggml_build_forward_expand(gf, capture);
        } else {
            cb(res_hc, tap ? "l_hc" : "l_out", il);
        }
    }

    if (is_mtp) {
        // wide stream out: the next draft step's hidden input (scheme A)
        ggml_tensor * flat = ggml_reshape_2d(ctx0, res_hc, hc * n_embd, n_tokens);

        if (!emit_logits) {
            ggml_build_forward_expand(gf, flat);
            return gf;
        }

        ggml_tensor * h_next = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
        cb(h_next, "result_mtp_embd", -1);
        ggml_set_output(h_next);
        ggml_build_forward_expand(gf, h_next);

        // exit mixer is hc_head-shaped: per-stream norm + low-rank gate, no inject
        const auto & nextn = model.layers[n_layer_begin].nextn;
        ggml_tensor * cur = qwen4exp_hc_mix(ctx0, lctx, gf, hparams,
                ggml_reshape_3d(ctx0, h_next, n_embd, hc, h_next->ne[1]),
                nextn.hc_head_norm, nextn.hc_head_down, nextn.hc_head_up,
                nullptr, nullptr, n_embd, -1, cb);

        auto mtp_output = model.output_mtp ? model.output_mtp : model.output;
        // Experimental Dynamic-d2t (GGML_MTP_DYN_D2T): zero-copy BPE-frequency prefix slice
        // on sorted output_mtp (0 extra RAM, cuts continuation MTP LM-head GEMV by 50-87%).
        static int g_mtp_d2t_mode = -1;
        static int64_t g_mtp_d2t_v0 = 65536;
        static int64_t g_mtp_d2t_v1 = 16384;
        static int64_t g_mtp_d2t_v2 = 8192;
        if (g_mtp_d2t_mode < 0) {
            const char * em = std::getenv("GGML_MTP_DYN_D2T");
            g_mtp_d2t_mode = (em != nullptr) ? std::atoi(em) : 0;
            const char * e0 = std::getenv("GGML_MTP_D2T_V0");
            const char * e1 = std::getenv("GGML_MTP_D2T_V1");
            const char * e2 = std::getenv("GGML_MTP_D2T_V2");
            if (e0 && e0[0]) g_mtp_d2t_v0 = std::atoll(e0);
            if (e1 && e1[0]) g_mtp_d2t_v1 = std::atoll(e1);
            if (e2 && e2[0]) g_mtp_d2t_v2 = std::atoll(e2);
        }
        if (g_mtp_d2t_mode > 0 && mtp_output->ne[1] > 4096) {
            int64_t req = mtp_output->ne[1];
            if (cparams.mtp_op_type == MTP_OP_UPDATE_ACCEPTED) {
                req = g_mtp_d2t_v0;
            } else if (cparams.mtp_op_type == MTP_OP_DRAFT_GEN) {
                if (g_mtp_d2t_mode >= 2) {
                    req = (lctx.mtp_step_idx <= 0) ? g_mtp_d2t_v0
                        : (lctx.mtp_step_idx == 1 ? g_mtp_d2t_v1 : g_mtp_d2t_v2);
                } else {
                    req = g_mtp_d2t_v1;
                }
            }
            const int64_t lim = ((req + 31) / 32) * 32;
            if (lim > 0 && lim < mtp_output->ne[1]) {
                mtp_output = ggml_view_2d(ctx0, mtp_output, mtp_output->ne[0], lim,
                        mtp_output->nb[1], 0);
            }
        }
        cur = llm_build_lora_mm(lctx, ctx0, mtp_output, cur);
        cb(cur, "result_output", -1);
        ggml_build_forward_expand(gf, cur);
        return gf;
    }

    if (use_ridgefill) {
        // Prefix ubatch (n_outputs == 0): caches for all layers [0, n_layer_end) are populated.
        // MTP consumes every target row. Approximate prefix hidden states by
        // repeating the prediction across streams. Tail rows use the full model.
        if (lctx.cparams.mtp && hparams.n_embd_out > hparams.n_embd) {
            ggml_tensor * mtp_src = rf_last_pred
                    ? ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, rf_last_pred, n_embd, 1, n_tokens),
                            n_embd, hc, n_tokens, 1)
                    : res_hc;
            ggml_tensor * flat = ggml_reshape_2d(ctx0, mtp_src, hc * n_embd, n_tokens);
            cb(flat, "result_mtp_embd", -1);
            ggml_set_output(flat);
            ggml_build_forward_expand(gf, flat);
        }
        return gf;
    }

    if (lctx.cparams.mtp && hparams.n_embd_out > hparams.n_embd) {
        // hand the draft the pre-mixer wide stream for its first step
        ggml_tensor * flat = ggml_reshape_2d(ctx0, res_hc, hc * n_embd, n_tokens);
        cb(flat, "result_mtp_embd", -1);
        ggml_set_output(flat);
        ggml_build_forward_expand(gf, flat);

        if (n_outputs == 0) {
            return gf;
        }
    }

    ggml_tensor * head_in = res_hc;
    bool sliced_head_in = false;
    if (qwen4exp_fuse_enabled() && inp_out_ids != nullptr && inp_out_ids->ne[0] < res_hc->ne[2]) {
        ggml_tensor * flat_hc = ggml_reshape_2d(ctx0, res_hc, hc * n_embd, n_tokens);
        ggml_tensor * sel_hc  = ggml_get_rows(ctx0, flat_hc, inp_out_ids);
        head_in = ggml_reshape_3d(ctx0, sel_hc, n_embd, hc, inp_out_ids->ne[0]);
        sliced_head_in = true;
    }

    ggml_tensor * cur = qwen4exp_hc_mix(ctx0, lctx, gf, hparams, head_in,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, n_embd, -1, cb);

    if (inp_out_ids && !sliced_head_in) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    // name the mixed stream for append_pooling (the nextn tail needs a named embd)
    cb(cur, "result_embd", -1);

    // Optional zero-copy active English/Code target output shortlist (GGML_TARGET_VOCAB_LIMIT):
    // Evaluates [0..lim) + special/control tail [248040..248320) directly via 4-row-aligned views
    // on model.output (0 extra Private RAM, -240..293 MiB DDR4/verify, 0% loss on English/Code).
    static int64_t g_tgt_vlim = -1;
    if (g_tgt_vlim < 0) {
        const char * e = std::getenv("GGML_TARGET_VOCAB_LIMIT");
        g_tgt_vlim = (e != nullptr) ? std::atoll(e) : 0;
    }
    const int64_t n_vocab_full = model.output->ne[1];
    constexpr int64_t k_tail_start = 248040;
    if (g_tgt_vlim > 0 && n_vocab_full == 248320 && g_tgt_vlim < k_tail_start) {
        const int64_t lim = ((g_tgt_vlim + 3) / 4) * 4;
        const int64_t tail_rows = n_vocab_full - k_tail_start; // 280 (multiple of 4)
        ggml_tensor * w_main = ggml_view_2d(ctx0, model.output, model.output->ne[0], lim,
                model.output->nb[1], 0);
        ggml_tensor * w_tail = ggml_view_2d(ctx0, model.output, model.output->ne[0], tail_rows,
                model.output->nb[1], (size_t) k_tail_start * model.output->nb[1]);
        ggml_tensor * l_main = llm_build_lora_mm(lctx, ctx0, w_main, cur);
        ggml_tensor * l_tail = llm_build_lora_mm(lctx, ctx0, w_tail, cur);
        cur = ggml_concat(ctx0, l_main, l_tail, 0);
    } else {
        cur = llm_build_lora_mm(lctx, ctx0, model.output, cur);
    }
    cb(cur, "result_output", -1);

    ggml_build_forward_expand(gf, cur);

    return gf;
}
