#!/usr/bin/env python3
"""
Portable Offline Optimizer for Qwen4-35B-A3B GGUF (Path A + Lever 2 + Zipfian).

NEVER modifies the original GGUF! Writes optimized Shard 1 into --dst-dir and
symlinks (or copies) Shard 2 if present.

Transformations:
  1. Path A (default ON; disable with --no-patha):
     Converts 117 F32/BF16 2D dense matrices (205.00 -> 87.12 MiB, -117.88 MiB/verify)
     to 8.5-bit Q8_0_R8 (type 208). Verified 12/12 Top-1 match, KL=0.023.
  2. Lossless Zipfian Expert Permutation (when --freq-csv is provided):
     Reorders all 256 experts hot-to-cold per layer (blk.0..39 + blk.40) and
     permutes the corresponding ffn_gate_inp.weight rows identically. 0.00% quality loss.
  3. Lever 2 Draft-Only blk.40 Shrink (when --blk40-dump-dir is provided):
     Replaces blk.40.ffn_{up,gate,down}_exps.weight (Q4_K_R4, 432 MiB) with
     pre-dumped IQ2_K_R4 (~228 MiB, -204 MiB) and applies Zipfian permutation if
     --freq-csv is given. 0.00% target quality loss (blk.40 is draft-only MTP).
"""

import argparse
import csv
import os
import shutil
import struct
import sys
import time
import numpy as np

GGML_TYPE_INFO = {
    0:   (1, 4),      # F32
    1:   (1, 2),      # F16
    8:   (32, 34),    # Q8_0
    10:  (256, 84),   # Q2_K
    11:  (256, 110),  # Q3_K
    12:  (256, 144),  # Q4_K
    13:  (256, 176),  # Q5_K
    14:  (256, 210),  # Q6_K
    19:  (256, 50),   # IQ1_S
    20:  (32, 18),    # IQ4_NL
    23:  (256, 136),  # IQ4_XS
    24:  (1, 1),      # I8
    26:  (1, 4),      # I32
    29:  (256, 56),   # IQ1_M
    30:  (1, 2),      # BF16
    42:  (64, 18),    # Q2_0
    208: (32, 34),    # Q8_0_R8
    210: (256, 84),   # Q2_K_R4
    211: (256, 110),  # Q3_K_R4
    212: (256, 144),  # Q4_K_R4
    213: (256, 176),  # Q5_K_R4
    214: (256, 210),  # Q6_K_R4
    216: (256, 66),   # IQ2_XXS_R4
    217: (256, 74),   # IQ2_XS_R4
    218: (256, 98),   # IQ3_XXS_R4
    219: (32, 6),     # IQ1_S_R4 (blck=32, sizeof(block_iq1_s_r4)/4=6)
    221: (256, 110),  # IQ3_S_R4
    222: (256, 82),   # IQ2_S_R4
    223: (256, 136),  # IQ4_XS_R8
    229: (32, 7),     # IQ1_M_R4 (blck=32, sizeof(block_iq1_m_r4)/4=7)
    337: (256, 76),   # IQ2_K_R4 (overridden dynamically from dump meta.txt)
    354: (64, 18),    # Q2_0_R8
}


def align_up(x, a):
    return (x + a - 1) & ~(a - 1)


def tensor_nbytes(dims, tt):
    blck, tsz = GGML_TYPE_INFO[tt]
    ne0 = dims[0]
    assert ne0 % blck == 0, f"ne0={ne0} not divisible by blck={blck} for type {tt}"
    rows = 1
    for d in dims[1:]:
        rows *= d
    return (ne0 // blck) * tsz * rows


def load_perms(csv_path):
    perms = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if not r:
                continue
            layer = int(r[0])
            cnts = [int(x) for x in r[1:]]
            assert len(cnts) == 256, f"Layer {layer}: expected 256 counts, got {len(cnts)}"
            perms[layer] = sorted(range(256), key=lambda e: (-cnts[e], e))
    return perms


def load_replacements(dump_dir):
    meta_path = os.path.join(dump_dir, "meta.txt")
    repl = {}
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            name, ttype_s, nbytes_s = parts[0], parts[1], parts[2]
            ttype = int(ttype_s)
            nbytes = int(nbytes_s)
            bin_path = os.path.join(dump_dir, f"{name}.bin")
            actual = os.path.getsize(bin_path)
            assert actual == nbytes, f"Size mismatch for {bin_path}: {actual} != {nbytes}"
            repl[name] = (ttype, nbytes, bin_path)
    return repl


def parse_gguf(path):
    with open(path, "rb") as f:
        magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF", f"Not a GGUF file: {path}"
        align = 32

        def rstr():
            n, = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")

        def rval(t):
            if t == 0: return struct.unpack("<B", f.read(1))[0]
            elif t == 1: return struct.unpack("<b", f.read(1))[0]
            elif t == 2: return struct.unpack("<H", f.read(2))[0]
            elif t == 3: return struct.unpack("<h", f.read(2))[0]
            elif t == 4: return struct.unpack("<I", f.read(4))[0]
            elif t == 5: return struct.unpack("<i", f.read(4))[0]
            elif t == 6: return struct.unpack("<f", f.read(4))[0]
            elif t == 7: return struct.unpack("<?", f.read(1))[0]
            elif t == 8: return rstr()
            elif t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                for _ in range(cnt):
                    rval(et)
                return None
            elif t == 10: return struct.unpack("<Q", f.read(8))[0]
            elif t == 11: return struct.unpack("<q", f.read(8))[0]
            elif t == 12: return struct.unpack("<d", f.read(8))[0]
            else:
                raise ValueError(f"Unknown GGUF val type {t}")

        for _ in range(nkv):
            k = rstr()
            vt, = struct.unpack("<I", f.read(4))
            v = rval(vt)
            if k == "general.alignment" and isinstance(v, int):
                align = v
        kv_end = f.tell()
        tensors = []
        for _ in range(nt):
            name_raw_len, = struct.unpack("<Q", f.read(8))
            name_bytes = f.read(name_raw_len)
            name = name_bytes.decode("utf-8")
            nd, = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            tensors.append((name, name_bytes, dims, tt, off))
        data_start = align_up(f.tell(), align)
        f.seek(0)
        kv_header_bytes = f.read(kv_end)
    return kv_header_bytes, align, data_start, tensors


def bf16_bytes_to_f32(raw_bytes):
    u16 = np.frombuffer(raw_bytes, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def quantize_f32_to_q8_0_r8(w_f32, ne0, ne1):
    nb = ne0 // 32
    wb = w_f32.reshape(ne1 // 8, 8, nb, 32)
    amax = np.max(np.abs(wb), axis=3)
    dd = (amax / 127.0).astype(np.float16)
    d32 = dd.astype(np.float32)
    inv = np.where(d32 != 0.0, 1.0 / d32, 0.0)[..., None]
    qq = np.clip(np.rint(wb * inv), -127, 127).astype(np.int8)
    # Exact block_q8_0_r8 layout: d[8] (16B) + qs[256] (256B)
    qq_pack = qq.reshape(ne1 // 8, 8, nb, 2, 4, 4).transpose(0, 2, 3, 4, 1, 5).reshape(ne1 // 8, nb, 256)
    dd_pack = dd.transpose(0, 2, 1)
    blk_dt = np.dtype([("d", "<f2", (8,)), ("qs", "i1", (256,))])
    out = np.empty((ne1 // 8, nb), dtype=blk_dt)
    out["d"] = dd_pack
    out["qs"] = qq_pack
    return out.tobytes()


def permute_expert_bytes(raw, perm_order):
    nb = len(raw)
    stride = nb // 256
    assert stride * 256 == nb
    out_buf = bytearray(nb)
    for new_e, old_e in enumerate(perm_order):
        out_buf[new_e * stride : (new_e + 1) * stride] = raw[old_e * stride : (old_e + 1) * stride]
    return out_buf


def main():
    ap = argparse.ArgumentParser(description="Build Path A + Lever 2 + Zipfian optimized Qwen4-35B-A3B GGUF.")
    ap.add_argument("--src-gguf", required=True, help="Path to original untouched Shard 1 GGUF (read-only)")
    ap.add_argument("--dst-dir", required=True, help="Output directory for optimized GGUF (must differ from src dir)")
    ap.add_argument("--freq-csv", default="", help="Optional expert_freq.csv for lossless Zipfian expert permutation")
    ap.add_argument("--blk40-dump-dir", default="", help="Optional dump dir containing blk.40 IQ2_K_R4 .bin + meta.txt")
    ap.add_argument("--dense-diet-dir", default="", help="Optional dump dir from GGML_DUMP_DENSE_DIET_DIR (.bin + meta.txt)")
    ap.add_argument("--no-patha", action="store_true", help="Disable Path A (117 F32/BF16 -> Q8_0_R8) for 100%% bit-exact target")
    ap.add_argument("--expert-pack", action="store_true", help="SSD-LLaMA Contiguous Expert-Pack: interleave [up|gate|down] per expert into 4 KiB-aligned blk.L.ffn_exps_pack (+0%% disk, 1 sequential read instead of 3!)")
    ap.add_argument("--copy-shard2", action="store_true", help="Copy Shard 2 instead of creating a symlink")
    args = ap.parse_args()

    src_gguf = os.path.abspath(args.src_gguf)
    dst_dir = os.path.abspath(args.dst_dir)
    assert os.path.dirname(src_gguf).lower() != dst_dir.lower(), "Refusing to write into original GGUF directory!"
    os.makedirs(dst_dir, exist_ok=True)
    dst_gguf = os.path.join(dst_dir, os.path.basename(src_gguf))

    t0 = time.time()
    perms = load_perms(args.freq_csv) if args.freq_csv else {}
    repl = load_replacements(args.blk40_dump_dir) if args.blk40_dump_dir else {}
    if args.dense_diet_dir:
        diet_repl = load_replacements(args.dense_diet_dir)
        repl.update(diet_repl)
        print(f"Loaded {len(diet_repl)} dense-diet replacement tensors from {args.dense_diet_dir}")
    if perms:
        print(f"Loaded Zipfian permutations for {len(perms)} layers from {args.freq_csv}")
    if args.blk40_dump_dir:
        print(f"Loaded blk.40 replacement tensors from {args.blk40_dump_dir}")

    kv_header_bytes, align, old_data_start, tensors = parse_gguf(src_gguf)
    old_size = os.path.getsize(src_gguf)
    by_off = sorted(range(len(tensors)), key=lambda i: tensors[i][4])
    old_nbytes = [tensor_nbytes(t[2], t[3]) for t in tensors]

    new_tt = [t[3] for t in tensors]
    new_nb = list(old_nbytes)
    is_patha = [False] * len(tensors)

    n_patha = 0
    patha_old_b = 0
    patha_new_b = 0
    for i in by_off:
        name, _, dims, tt, _ = tensors[i]
        if name in repl:
            rtt, rnb, _ = repl[name]
            new_tt[i] = rtt
            new_nb[i] = rnb
        elif (not args.no_patha) and tt in (0, 30) and len(dims) == 2 and dims[0] % 32 == 0 and dims[1] % 8 == 0 and "embd" not in name:
            is_patha[i] = True
            new_tt[i] = 208  # Q8_0_R8
            new_nb[i] = tensor_nbytes(dims, 208)
            n_patha += 1
            patha_old_b += old_nbytes[i]
            patha_new_b += new_nb[i]

    # Identify layers eligible for SSD-LLaMA Contiguous [up|gate|down] Expert-Pack (blk.0..39, pre-repacked)
    name_to_idx = {tensors[i][0]: i for i in range(len(tensors))}
    pack_layers = {}
    skip_packed_indices = set()
    if args.expert_pack:
        for l in range(40):
            nu = f"blk.{l}.ffn_up_exps.weight"
            ng = f"blk.{l}.ffn_gate_exps.weight"
            nd = f"blk.{l}.ffn_down_exps.weight"
            if nu in name_to_idx and ng in name_to_idx and nd in name_to_idx:
                iu, ig, idn = name_to_idx[nu], name_to_idx[ng], name_to_idx[nd]
                du, dg, ddn = tensors[iu][2], tensors[ig][2], tensors[idn][2]
                tu, tg, tdn = new_tt[iu], new_tt[ig], new_tt[idn]
                if len(du) == 3 and du[2] == 256 and dg == du and len(ddn) == 3 and ddn[2] == 256 and tu >= 200 and tg >= 200 and tdn >= 200:
                    sz_u = new_nb[iu] // 256
                    sz_g = new_nb[ig] // 256
                    sz_d = new_nb[idn] // 256
                    off_u = 0
                    off_g = align_up(sz_u, 64)
                    off_d = align_up(off_g + sz_g, 64)
                    stride = align_up(off_d + sz_d, 4096)
                    pack_layers[l] = (iu, ig, idn, tu, tg, tdn, du, ddn, sz_u, sz_g, sz_d, off_u, off_g, off_d, stride)
                    skip_packed_indices.update((iu, ig, idn))
        print(f"SSD-LLaMA Expert-Pack: packing {len(pack_layers)} layers (blk.0..39) into 4 KiB-aligned [up|gate|down] triplets")

    # Build output tensor descriptors: ("orig", i) | ("pack", l) | ("pack_meta", l)
    out_entries = []
    emitted_pack = set()
    for i in by_off:
        if i in skip_packed_indices:
            name = tensors[i][0]
            l = int(name.split(".")[1])
            if l not in emitted_pack:
                emitted_pack.add(l)
                out_entries.append(("pack_meta", l))
                out_entries.append(("pack", l))
        else:
            out_entries.append(("orig", i))

    # Update GGUF header tensor count (bytes 8..16)
    kv_hdr = bytearray(kv_header_bytes)
    struct.pack_into("<Q", kv_hdr, 8, len(out_entries))

    # Pre-compute tensor info table size so we can 4 KiB-align packed expert tensors on exact file offsets
    ti_size = 0
    for kind, ref in out_entries:
        if kind == "orig":
            nb_name = len(tensors[ref][1])
            nd = len(tensors[ref][2])
        elif kind == "pack":
            nb_name = len(f"blk.{ref}.ffn_exps_pack.weight".encode("utf-8"))
            nd = 2
        else:
            nb_name = len(f"blk.{ref}.ffn_exps_pack.meta".encode("utf-8"))
            nd = 1
        ti_size += 8 + nb_name + 4 + 8 * nd + 12

    new_data_start = align_up(len(kv_hdr) + ti_size, align)
    pad_hdr = bytes(new_data_start - (len(kv_hdr) + ti_size))

    cur_off = 0
    entry_meta = []
    ti_buf = bytearray()
    for kind, ref in out_entries:
        if kind == "orig":
            name, name_bytes, dims, _, _ = tensors[ref]
            tt = new_tt[ref]
            nb = new_nb[ref]
            if name.endswith(".ffn_exps_pack.weight"):
                cur_off = align_up(new_data_start + cur_off, 4096) - new_data_start
            off = cur_off
        elif kind == "pack":
            _, _, _, _, _, _, _, _, _, _, _, _, _, _, stride = pack_layers[ref]
            name = f"blk.{ref}.ffn_exps_pack.weight"
            name_bytes = name.encode("utf-8")
            dims = (stride, 256)
            tt = 24  # GGML_TYPE_I8
            nb = stride * 256
            # Align exact file offset (new_data_start + off) to 4096 bytes!
            cur_off = align_up(new_data_start + cur_off, 4096) - new_data_start
            off = cur_off
        else:
            name = f"blk.{ref}.ffn_exps_pack.meta"
            name_bytes = name.encode("utf-8")
            dims = (12,)
            tt = 26  # GGML_TYPE_I32
            nb = 48
            off = cur_off

        entry_meta.append((kind, ref, off, nb))
        ti_buf += struct.pack("<Q", len(name_bytes))
        ti_buf += name_bytes
        ti_buf += struct.pack("<I", len(dims))
        ti_buf += struct.pack(f"<{len(dims)}Q", *dims)
        ti_buf += struct.pack("<IQ", tt, off)
        cur_off = align_up(off + nb, align)

    assert len(ti_buf) == ti_size
    total_new_size = new_data_start + cur_off

    print(f"Path A: {n_patha} F32/BF16 tensors -> Q8_0_R8 ({patha_old_b/1048576:.2f} -> {patha_new_b/1048576:.2f} MiB, saved {(patha_old_b-patha_new_b)/1048576:.2f} MiB)")
    print(f"Target Shard 1 size: {total_new_size/1073741824:.3f} GiB (delta {(total_new_size - old_size)/1048576:+.2f} MiB vs original)")

    # Link/copy Shard 2 if present
    src_sh2 = src_gguf.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf")
    if src_sh2 != src_gguf and os.path.exists(src_sh2):
        src_sh2_real = os.path.realpath(src_sh2)
        dst_sh2 = os.path.join(dst_dir, os.path.basename(src_sh2))
        if not os.path.exists(dst_sh2):
            if args.copy_shard2:
                shutil.copy2(src_sh2_real, dst_sh2)
            else:
                try:
                    os.symlink(src_sh2_real, dst_sh2)
                except OSError:
                    try:
                        os.link(src_sh2_real, dst_sh2)
                    except OSError:
                        shutil.copy2(src_sh2_real, dst_sh2)

    CHUNK = 16 * 1024 * 1024
    n_perm = 0
    with open(src_gguf, "rb") as fin, open(dst_gguf, "wb") as fout:
        fout.write(kv_hdr)
        fout.write(ti_buf)
        fout.write(pad_hdr)
        assert fout.tell() == new_data_start

        for k, (kind, ref, target_off, nb) in enumerate(entry_meta):
            target_pos = new_data_start + target_off
            cur_pos = fout.tell()
            if target_pos > cur_pos:
                fout.write(bytes(target_pos - cur_pos))
            assert fout.tell() == target_pos

            if kind == "pack_meta":
                iu, ig, idn, tu, tg, tdn, du, ddn, sz_u, sz_g, sz_d, off_u, off_g, off_d, stride = pack_layers[ref]
                meta_bytes = struct.pack("<12I", 0x4B505845, tu, tg, tdn, du[0], du[1], ddn[0], ddn[1], off_u, off_g, off_d, stride)
                fout.write(meta_bytes)
            elif kind == "pack":
                iu, ig, idn, tu, tg, tdn, du, ddn, sz_u, sz_g, sz_d, off_u, off_g, off_d, stride = pack_layers[ref]
                fin.seek(old_data_start + tensors[iu][4]);  raw_u = fin.read(old_nbytes[iu])
                fin.seek(old_data_start + tensors[ig][4]);  raw_g = fin.read(old_nbytes[ig])
                fin.seek(old_data_start + tensors[idn][4]); raw_d = fin.read(old_nbytes[idn])
                perm_order = perms.get(ref, list(range(256)))
                if ref in perms:
                    n_perm += 3
                packed = bytearray(stride * 256)
                for new_e, old_e in enumerate(perm_order):
                    base = new_e * stride
                    packed[base + off_u : base + off_u + sz_u] = raw_u[old_e * sz_u : (old_e + 1) * sz_u]
                    packed[base + off_g : base + off_g + sz_g] = raw_g[old_e * sz_g : (old_e + 1) * sz_g]
                    packed[base + off_d : base + off_d + sz_d] = raw_d[old_e * sz_d : (old_e + 1) * sz_d]
                fout.write(packed)
            else:
                i = ref
                name, _, dims, tt, old_off = tensors[i]
                perm_order = None
                if perms and name.startswith("blk."):
                    parts = name.split(".")
                    layer = int(parts[1])
                    suffix = ".".join(parts[2:])
                    if layer in perms and suffix in ("ffn_gate_inp.weight", "ffn_up_exps.weight", "ffn_gate_exps.weight", "ffn_down_exps.weight"):
                        assert dims[-1] == 256
                        perm_order = perms[layer]

                if name in repl:
                    _, rnb, bin_path = repl[name]
                    with open(bin_path, "rb") as fb:
                        raw = fb.read()
                    assert len(raw) == rnb
                    if perm_order is not None:
                        raw = permute_expert_bytes(raw, perm_order)
                        n_perm += 1
                    fout.write(raw)
                elif is_patha[i]:
                    nb_old = old_nbytes[i]
                    fin.seek(old_data_start + old_off)
                    raw = fin.read(nb_old)
                    assert len(raw) == nb_old
                    ne0, ne1 = dims[0], dims[1]
                    if tt == 0:
                        w = np.frombuffer(raw, dtype="<f4").reshape(ne1, ne0)
                    else:
                        w = bf16_bytes_to_f32(raw).reshape(ne1, ne0)
                    if perm_order is not None:
                        w = w[perm_order, :]
                        n_perm += 1
                    qbytes = quantize_f32_to_q8_0_r8(w, ne0, ne1)
                    assert len(qbytes) == new_nb[i]
                    fout.write(qbytes)
                elif perm_order is not None:
                    nb_src = old_nbytes[i]
                    fin.seek(old_data_start + old_off)
                    raw = fin.read(nb_src)
                    assert len(raw) == nb_src
                    fout.write(permute_expert_bytes(raw, perm_order))
                    n_perm += 1
                else:
                    nb_src = old_nbytes[i]
                    fin.seek(old_data_start + old_off)
                    rem = nb_src
                    while rem > 0:
                        c = min(CHUNK, rem)
                        buf = fin.read(c)
                        assert len(buf) == c
                        fout.write(buf)
                        rem -= c

            pad_len = align_up(nb, align) - nb
            if pad_len > 0:
                fout.write(bytes(pad_len))

            if (k + 1) % 150 == 0:
                print(f"  Progress: {k+1}/{len(entry_meta)} tensors ({fout.tell()/1073741824:.2f} GiB, {time.time()-t0:.1f}s)")

    assert os.path.getsize(dst_gguf) == total_new_size
    print(f"DONE! Wrote {dst_gguf} ({total_new_size/1073741824:.3f} GiB, patha={n_patha}, perm={n_perm}, expert_pack={len(pack_layers)} layers) in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
