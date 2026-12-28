"""Read-only prefill inventory for the Qwen4 ExFold table and optional GGUF shard 1."""

import argparse
from collections import Counter
from pathlib import Path
import re
import struct

import numpy as np

from build_optimized_gguf import parse_gguf


HERE = Path(__file__).resolve().parent


def check_iq3_s_grid():
    """Check the proposed nibble encoding, not the SIMD layout or FP32 reduction."""
    header = (HERE.parent / "ggml/src/ggml-common.h").read_text(encoding="utf-8")
    grid = header.split("GGML_TABLE_BEGIN(uint32_t, iq3s_grid, 512)")[1].split("GGML_TABLE_END")[0]
    words = re.findall(r"0x([0-9a-fA-F]{8})", grid)
    if len(words) != 512:
        raise ValueError("Unexpected IQ3_S grid length")
    magnitudes = {b for word in words for b in bytes.fromhex(word)}
    w = np.array(sorted(magnitudes | {-b for b in magnitudes}), dtype=np.int32)[:, None]
    u = (w + 15) // 2
    a = np.arange(-128, 128, dtype=np.int32)
    if u.min() < 0 or u.max() > 15 or not np.array_equal(w * a, 2 * (u * a) - 15 * a):
        raise ValueError("IQ3_S nibble identity failed")
    print(f"IQ3_S grid, {len(words)} entries, {w.size * a.size:,} signed scalar products verified")


def audit_table(path):
    with path.open("rb") as f:
        magic, version, layers, experts, tokens = struct.unpack("<4sIIIQ8x", f.read(32))
        if magic != b"EXFD" or version != 2 or not (0 < layers <= 128 and 1 < experts <= 512):
            raise ValueError("Expected a version 2 ExFold table")
        record = np.dtype([("scale", "<f2", (experts, experts)),
                           ("loss", "<u2", (experts, experts)), ("norm", "<f4", experts)])
        data = np.fromfile(f, dtype=record, count=layers)
        if len(data) != layers or f.read(1):
            raise ValueError("Table size does not match its header")

    # A source cannot replace itself. Count possible targets before token routing.
    losses = data["loss"][:, ~np.eye(experts, dtype=bool)].reshape(layers, experts, experts - 1)
    best = losses.min(axis=2)
    print(f"ExFold v2, {layers} layers, {experts} experts, {tokens:,} calibration tokens")
    print(f"{losses.size:,} directed non-self pairs, {best.size:,} layer/expert sources")
    for cutoff in (0.90, 0.95, 0.99):
        threshold = int(cutoff * 65535 + 0.5)
        print(f"loss <= {cutoff:.2f}   {np.count_nonzero(losses <= threshold):,} pairs, "
              f"{np.count_nonzero(best <= threshold):,} sources with any target")
    print("Sources with no target at 0.99 by layer group")
    for start in range(0, layers, 5):
        group = best[start:start + 5]
        print(f"  {start:2d}-{start + len(group) - 1:2d}   {np.mean(group > 64880):6.2%}")
    print("These are table counts. Runtime folding also depends on expert co-selection.")
    return layers, experts


def audit_model(path, layers, experts):
    header = (HERE.parent / "ggml/include/ggml.h").read_text(encoding="utf-8")
    types = {int(i): name for name, i in re.findall(r"GGML_TYPE_(\w+)\s*=\s*(\d+),", header)}
    _, _, offset, tensors = parse_gguf(path)
    entries = {name: (dims, t, off) for name, _, dims, t, off in tensors}
    counts = Counter()
    unpacked = []
    packed_size = 0
    with path.open("rb") as f:
        for layer in range(layers):
            prefix = f"blk.{layer}.ffn_"
            meta = prefix + "exps_pack.meta"
            if meta in entries:
                f.seek(offset + entries[meta][2])
                fields = struct.unpack("<12I", f.read(48))
                stride = fields[-1]
                if fields[0] != 0x4B505845 or entries[prefix + "exps_pack.weight"][0] != (stride, experts):
                    raise ValueError(f"Unexpected expert pack at layer {layer}")
                packed_size += stride * experts
                counts.update(fields[1:4])
            else:
                unpacked.append(layer)
                for op in ("up", "gate", "down"):
                    dims, t, _ = entries[prefix + op + "_exps.weight"]
                    if len(dims) != 3 or dims[2] != experts:
                        raise ValueError(f"Unexpected expert shape at layer {layer}")
                    counts[t] += 1
    print(f"GGUF first {layers} layers, {packed_size / 2**30:.3f} GiB packed, unpacked layers {unpacked}")
    for t, count in counts.most_common():
        print(f"  {types.get(t, t)!s:14s} {count:3d} / {3 * layers} routed projections")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=HERE / "calibration/qwen4_exfold.bin")
    parser.add_argument("--model", type=Path, help="Matching Qwen4 GGUF shard 1")
    args = parser.parse_args()
    check_iq3_s_grid()
    shape = audit_table(args.table)
    if args.model:
        audit_model(args.model, *shape)
