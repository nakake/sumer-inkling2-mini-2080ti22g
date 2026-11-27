#!/usr/bin/env python3
"""Offline selective re-quantization of GGUF v3 tensors to sumer-inkling2-mini-2080ti22g's NVFP4 (GGML type 40).

Run: uv run --with numpy tools/requant_nvfp4.py --input in.gguf --output out.gguf --layers 20-23 --targets exps

On-disk NVFP4 (include/inkling/types.hpp block_nvfp4, decoded by src/kernels/gemm_prefill.cu
k_dequant_generic_to_f16 and gemv_quant.cu dot_nvfp4_block): 64 weights per 36-byte block,
d[4] = one UE4M3 scale byte per 16-weight sub-block, then qs[32] = 8 bytes per sub-block where byte j
holds weight j (low nibble) and weight j+8 (high nibble). The engine decodes weight = (scale/2) * T[nib]
with T = {0,1,2,3,4,6,8,12} (bit 3 = sign), i.e. E2M1(nib) * E4M3(scale); scale bytes 0x7F/0xFF decode
to 0 (common.cuh ue4m3_half_to_f32), so the encoder never emits them. Dense weights have no outer
scale; MoE experts get a per-expert F32 .scale tensor (see EXPERT_SCALE_SUFFIXES).

KV metadata is copied as the original raw bytes, so it is bit-identical; only tensor descriptors
(type, offset) and the data section change. Untouched tensors are streamed byte-for-byte.
"""

from __future__ import annotations

import argparse
import hashlib
import mmap
import os
import re
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32  # src/gguf.cpp default when general.alignment is absent

# GGML type ids (include/inkling/types.hpp QuantType)
F32, F16, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, BF16, NVFP4 = 0, 1, 2, 8, 12, 13, 14, 30, 40
TYPE_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
              10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 20: "IQ4_NL",
              23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 30: "BF16",
              39: "MXFP4", 40: "NVFP4"}
# (block elements, block bytes), mirrors quant_block_size / quant_type_bytes
TYPE_LAYOUT = {0: (1, 4), 1: (1, 2), 30: (1, 2), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
               2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36), 20: (32, 18),
               39: (32, 17), 40: (64, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176),
               14: (256, 210), 15: (256, 292), 23: (256, 136)}

NVFP4_BLOCK = 64
NVFP4_BYTES = 36

# GGUF v3 parsing / writing

_SCALAR_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
GGUF_STRING, GGUF_ARRAY = 8, 9


class _Cursor:
    def __init__(self, buf, pos: int = 0):
        self.buf, self.pos = buf, pos

    def unpack(self, fmt: str):
        v = struct.unpack_from(fmt, self.buf, self.pos)
        self.pos += struct.calcsize(fmt)
        return v[0] if len(v) == 1 else v

    def string(self) -> str:
        n = self.unpack("<Q")
        s = bytes(self.buf[self.pos:self.pos + n])
        if len(s) != n:
            raise ValueError("GGUF truncated while reading string")
        self.pos += n
        return s.decode("utf-8")

    def value(self, vt: int):
        if vt in _SCALAR_FMT:
            return self.unpack(_SCALAR_FMT[vt])
        if vt == GGUF_STRING:
            return self.string()
        if vt == GGUF_ARRAY:
            et, n = self.unpack("<I"), self.unpack("<Q")
            if et in _SCALAR_FMT:  # bulk-skip numeric arrays (token score tables are large)
                fmt = _SCALAR_FMT[et]
                sz = struct.calcsize(fmt)
                arr = np.frombuffer(self.buf, np.dtype(fmt), n, self.pos).copy() if n else []  # copy: mmap must stay closable
                self.pos += sz * n
                return list(arr) if n <= 64 else arr
            return [self.value(et) for _ in range(n)]
        raise ValueError(f"unknown GGUF metadata type {vt}")


@dataclass
class TensorInfo:
    name: str
    dims: tuple[int, ...]  # GGUF order: dims[0] = K (contiguous), dims[1] = rows, dims[2] = experts
    type: int
    offset: int  # relative to the data section

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n

    @property
    def n_bytes(self) -> int:
        return tensor_nbytes(self.dims, self.type)

    @property
    def type_name(self) -> str:
        return TYPE_NAMES.get(self.type, f"type{self.type}")


def tensor_nbytes(dims, qtype: int) -> int:
    if qtype not in TYPE_LAYOUT:
        raise ValueError(f"unsupported GGML type {qtype}")
    bs, tb = TYPE_LAYOUT[qtype]
    n = 1
    for d in dims:
        n *= d
    if dims and dims[0] % bs:
        raise ValueError(f"row length {dims[0]} is not a multiple of {TYPE_NAMES.get(qtype)} block {bs}")
    return n // bs * tb


def align_up(v: int, a: int) -> int:
    return (v + a - 1) // a * a


@dataclass
class GGUFFile:
    path: Path
    version: int
    kv_raw: bytes  # the n_kv key/value records exactly as on disk
    kv: dict
    tensors: list[TensorInfo]
    alignment: int
    data_offset: int
    file_size: int
    _mm: mmap.mmap | None = field(default=None, repr=False)

    @classmethod
    def open(cls, path) -> "GGUFFile":
        path = Path(path)
        f = open(path, "rb")
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        f.close()
        c = _Cursor(mm)
        if bytes(mm[:4]) != GGUF_MAGIC:
            raise ValueError(f"not a GGUF file: {path}")
        c.pos = 4
        version = c.unpack("<I")
        if version != 3:
            raise ValueError(f"only GGUF v3 is supported (got v{version})")
        n_tensors, n_kv = c.unpack("<Q"), c.unpack("<Q")
        kv_start = c.pos
        kv = {}
        for _ in range(n_kv):
            key = c.string()
            vt = c.unpack("<I")
            kv[key] = c.value(vt)
        kv_raw = bytes(mm[kv_start:c.pos])
        alignment = int(kv.get("general.alignment", DEFAULT_ALIGNMENT))
        if alignment <= 0 or alignment & (alignment - 1):
            raise ValueError(f"general.alignment must be a power of two (got {alignment})")
        tensors = []
        for _ in range(n_tensors):
            name = c.string()
            nd = c.unpack("<I")
            if nd > 4:
                raise ValueError(f"tensor {name} has {nd} dims")
            dims = tuple(c.unpack("<Q") for _ in range(nd))
            tensors.append(TensorInfo(name, dims, c.unpack("<I"), c.unpack("<Q")))
        data_offset = align_up(c.pos, alignment)
        size = len(mm)
        for t in tensors:
            if data_offset + t.offset + t.n_bytes > size:
                raise ValueError(f"tensor out of bounds: {t.name}")
        return cls(path, version, kv_raw, kv, tensors, alignment, data_offset, size, mm)

    def tensor(self, name: str) -> TensorInfo:
        for t in self.tensors:
            if t.name == name:
                return t
        raise KeyError(name)

    def raw(self, t: TensorInfo, start: int = 0, length: int | None = None) -> memoryview:
        """Zero-copy view of a tensor's bytes (or a byte range of it)."""
        length = t.n_bytes - start if length is None else length
        a = self.data_offset + t.offset + start
        return memoryview(self._mm)[a:a + length]

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None


def encode_tensor_info(name: str, dims, qtype: int, offset: int) -> bytes:
    nb = name.encode("utf-8")
    out = [struct.pack("<Q", len(nb)), nb, struct.pack("<I", len(dims))]
    out += [struct.pack("<Q", d) for d in dims]
    out.append(struct.pack("<IQ", qtype, offset))
    return b"".join(out)


# The engine multiplies each expert's output by blk.<i>.<name>.scale[e] (src/weights.cpp
# upload_weight_tensor -> expert_scales; src/kernels/moe.cu exp_scales), which is how layers 0-19 of
# the unsloth Inkling-2-Mini GGUF store their NVFP4 experts. Only fused gate_up and down qualify: with
# separate gate/up tensors moe.cu applies the gate tensor's scale to both, so per-tensor scales differ.
EXPERT_SCALE_SUFFIXES = ("ffn_gate_up_exps", "ffn_down_exps")


def companion_scale_name(name: str) -> str | None:
    m = _BLK_RE.match(name)
    if m and m.group(3) and m.group(2) in EXPERT_SCALE_SUFFIXES:
        return name[: -len(".weight")] + ".scale"
    return None


@dataclass
class OutTensor:
    name: str
    dims: tuple[int, ...]
    type: int
    src: TensorInfo  # for kind == "scale", the weight tensor it belongs to
    kind: str  # "copy" | "nvfp4" | "scale"
    offset: int = 0

    @property
    def n_bytes(self) -> int:
        return tensor_nbytes(self.dims, self.type)


def plan_output(src: GGUFFile, convert, expert_scale: bool = True) -> list[OutTensor]:
    """Output tensor list in source order; a new per-expert .scale goes right before its weight,
    matching where the source file keeps the existing ones."""
    convert, names = set(convert), {t.name for t in src.tensors}
    out = []
    for t in src.tensors:
        if t.name not in convert:
            out.append(OutTensor(t.name, t.dims, t.type, t, "copy"))
            continue
        sn = companion_scale_name(t.name)
        if expert_scale and len(t.dims) == 3 and sn and sn not in names:
            out.append(OutTensor(sn, (t.dims[2],), F32, t, "scale"))
        out.append(OutTensor(t.name, t.dims, NVFP4, t, "nvfp4"))
    off = 0
    for o in out:
        o.offset = off
        off = align_up(off + o.n_bytes, src.alignment)
    return out


def header_bytes(src: GGUFFile, plan: list[OutTensor]) -> bytes:
    """Header through the padding before the data section; KV records are the source bytes."""
    hdr = [GGUF_MAGIC, struct.pack("<IQQ", 3, len(plan), len(src.kv)), src.kv_raw]
    hdr += [encode_tensor_info(o.name, o.dims, o.type, o.offset) for o in plan]
    h = b"".join(hdr)
    return h + b"\0" * (align_up(len(h), src.alignment) - len(h))


# CPU dequantizers (ggml-quants.c dequantize_row_* semantics), input = whole blocks, output f32

def _f16(b: np.ndarray) -> np.ndarray:
    """(n, 2) little-endian bytes -> (n,) f32."""
    return np.ascontiguousarray(b).view(np.float16).astype(np.float32).reshape(-1)


def dequant_q8_0(raw) -> np.ndarray:
    b = np.frombuffer(raw, np.uint8).reshape(-1, 34)
    d = _f16(b[:, :2]).reshape(-1, 1)
    return (d * b[:, 2:].view(np.int8).astype(np.float32)).reshape(-1)


def dequant_q4_0(raw) -> np.ndarray:
    b = np.frombuffer(raw, np.uint8).reshape(-1, 18)
    d = _f16(b[:, :2]).reshape(-1, 1)
    qs = b[:, 2:]
    q = np.concatenate([qs & 0xF, qs >> 4], axis=1).astype(np.float32) - 8.0
    return (d * q).reshape(-1)


def _k_scale_min(scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """get_scale_min_k4 for all 8 sub-blocks: (n, 12) uint8 -> (n, 8) scales, (n, 8) mins."""
    s = scales.astype(np.uint8)
    sc = np.empty((s.shape[0], 8), np.uint8)
    mn = np.empty((s.shape[0], 8), np.uint8)
    sc[:, :4] = s[:, 0:4] & 63
    mn[:, :4] = s[:, 4:8] & 63
    sc[:, 4:] = (s[:, 8:12] & 0xF) | ((s[:, 0:4] >> 6) << 4)
    mn[:, 4:] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    return sc.astype(np.float32), mn.astype(np.float32)


def dequant_q4_k(raw) -> np.ndarray:
    b = np.frombuffer(raw, np.uint8).reshape(-1, 144)
    d, dmin = _f16(b[:, 0:2]), _f16(b[:, 2:4])
    sc, mn = _k_scale_min(b[:, 4:16])
    qs = b[:, 16:].reshape(-1, 4, 32)  # chunk j: low nibbles -> sub-block 2j, high -> 2j+1
    q = np.stack([qs & 0xF, qs >> 4], axis=2).reshape(-1, 8, 32).astype(np.float32)
    return ((d[:, None] * sc)[..., None] * q - (dmin[:, None] * mn)[..., None]).reshape(-1)


def dequant_q5_k(raw) -> np.ndarray:
    b = np.frombuffer(raw, np.uint8).reshape(-1, 176)
    d, dmin = _f16(b[:, 0:2]), _f16(b[:, 2:4])
    sc, mn = _k_scale_min(b[:, 4:16])
    qh = b[:, 16:48]
    qs = b[:, 48:].reshape(-1, 4, 32)
    lo = np.stack([qs & 0xF, qs >> 4], axis=2).reshape(-1, 8, 32)  # sub-block i uses qh bit i
    hbits = (qh[:, None, :] >> np.arange(8, dtype=np.uint8)[None, :, None]) & 1
    q = (lo + (hbits << 4)).astype(np.float32)
    return ((d[:, None] * sc)[..., None] * q - (dmin[:, None] * mn)[..., None]).reshape(-1)


def dequant_q6_k(raw) -> np.ndarray:
    b = np.frombuffer(raw, np.uint8).reshape(-1, 210)
    ql = b[:, 0:128].reshape(-1, 2, 64)
    qh = b[:, 128:192].reshape(-1, 2, 32)
    sc = b[:, 192:208].view(np.int8).astype(np.float32).reshape(-1, 2, 8)
    d = _f16(b[:, 208:210]).reshape(-1, 1, 1)
    q1 = (ql[:, :, 0:32] & 0xF) | (((qh >> 0) & 3) << 4)
    q2 = (ql[:, :, 32:64] & 0xF) | (((qh >> 2) & 3) << 4)
    q3 = (ql[:, :, 0:32] >> 4) | (((qh >> 4) & 3) << 4)
    q4 = (ql[:, :, 32:64] >> 4) | (((qh >> 6) & 3) << 4)
    q = np.stack([q1, q2, q3, q4], axis=2).astype(np.float32) - 32.0  # (n, 2, 4, 32): y[128n + 32k + l]
    # scale index for element l of group k in half n: is = l // 16, sc[8n + is + 2k]
    s = np.stack([sc[:, :, 0:2], sc[:, :, 2:4], sc[:, :, 4:6], sc[:, :, 6:8]], axis=2)  # (n, 2, 4, 2)
    s = np.repeat(s, 16, axis=3)  # (n, 2, 4, 32)
    return (d[..., None] * s * q).reshape(-1)


def dequant_nvfp4(raw) -> np.ndarray:
    """Engine semantics: ue4m3_half_to_f32(d[s]) * c_kvalues_fp4[nib]."""
    b = np.frombuffer(raw, np.uint8).reshape(-1, NVFP4_BYTES)
    scale = UE4M3_HALF_LUT[b[:, 0:4]]  # (n, 4)
    qs = b[:, 4:].reshape(-1, 4, 8)
    nib = np.concatenate([qs & 0xF, qs >> 4], axis=2)  # (n, 4, 16): value j | value j + 8
    return (scale[..., None] * KVALUES_FP4[nib]).reshape(-1)


def dequant_f32(raw) -> np.ndarray:
    return np.frombuffer(raw, np.float32).astype(np.float32)


def dequant_f16(raw) -> np.ndarray:
    return np.frombuffer(raw, np.float16).astype(np.float32)


def dequant_bf16(raw) -> np.ndarray:
    return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)


DEQUANT = {F32: dequant_f32, F16: dequant_f16, BF16: dequant_bf16, Q4_0: dequant_q4_0, Q8_0: dequant_q8_0,
           Q4_K: dequant_q4_k, Q5_K: dequant_q5_k, Q6_K: dequant_q6_k, NVFP4: dequant_nvfp4}


def dequantize(raw, qtype: int) -> np.ndarray:
    if qtype not in DEQUANT:
        raise ValueError(f"no CPU dequantizer for {TYPE_NAMES.get(qtype, qtype)}")
    return DEQUANT[qtype](raw)


# NVFP4 encoder

def _ue4m3_half(x: int) -> float:
    """host_ue4m3_half_to_fp32 (include/inkling/types.hpp)."""
    if x in (0, 0x7F, 0xFF):
        return 0.0
    e, m = (x >> 3) & 0xF, x & 7
    v = m * 2.0 ** -9 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
    return (-v if x & 0x80 else v) * 0.5


UE4M3_HALF_LUT = np.array([_ue4m3_half(x) for x in range(256)], np.float32)
KVALUES_FP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.float32)
E2M1_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], np.float32)
_E2M1_MID = (E2M1_LEVELS[1:] + E2M1_LEVELS[:-1]) / 2
# Positive scale codes 0x00..0x7E are monotone in value; 0x7F would decode to 0 in the engine.
SCALE_CODES = np.arange(0x7F, dtype=np.int32)
SCALE_VALUES = (UE4M3_HALF_LUT[:0x7F] * 2).astype(np.float32)  # E4M3 value; 0x7E = 448
E4M3_MAX = float(SCALE_VALUES[-1])


def e2m1_index(a: np.ndarray) -> np.ndarray:
    """Round-to-nearest magnitude index 0..7 (|x|/scale, saturating at 6); ties go to the larger level."""
    return np.searchsorted(_E2M1_MID, a, side="right").astype(np.uint8)


def e4m3_nearest_code(v: np.ndarray) -> np.ndarray:
    """Nearest positive UE4M3 code (0..0x7E) to v >= 0, saturating at 448."""
    i = np.clip(np.searchsorted(SCALE_VALUES, v), 1, len(SCALE_VALUES) - 1)
    lo, hi = SCALE_VALUES[i - 1], SCALE_VALUES[i]
    return np.where(v - lo <= hi - v, i - 1, i).astype(np.int32)


def quantize_nvfp4(x: np.ndarray, search: int = 2) -> bytes:
    """f32 values (length % 64 == 0, row-major) -> NVFP4 blocks.

    Per 16-weight sub-block, scale codes around amax/6 (+-search steps of the UE4M3 grid) are each
    tried with RTN onto E2M1, keeping the one with the lowest squared error. With no outer per-tensor
    scale, typical weight magnitudes put amax/6 in the UE4M3 subnormal range where the scale grid is
    coarse, so the search recovers much more than plain amax/6 rounding there.
    """
    x = np.asarray(x, np.float32).reshape(-1, 16)
    ax = np.abs(x)
    amax = ax.max(axis=1)
    c0 = e4m3_nearest_code(amax / 6.0)
    best_code = np.zeros(len(x), np.int32)
    best_err = np.full(len(x), np.inf, np.float32)
    best_idx = np.zeros(x.shape, np.uint8)
    for delta in [0] + [d for k in range(1, search + 1) for d in (-k, k)]:
        code = np.clip(c0 + delta, 1, 0x7E)
        s = SCALE_VALUES[code]
        idx = e2m1_index(ax / s[:, None])
        err = np.square(E2M1_LEVELS[idx] * s[:, None] - ax).sum(axis=1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_code = np.where(better, code, best_code)
        best_idx = np.where(better[:, None], idx, best_idx)
    zero = amax == 0
    best_code[zero] = 0
    best_idx[zero] = 0
    nib = best_idx | np.where((x < 0) & (best_idx > 0), np.uint8(8), np.uint8(0))
    nib = nib.reshape(-1, 4, 16)
    qs = (nib[:, :, :8] | (nib[:, :, 8:] << 4)).reshape(-1, 32)
    out = np.empty((nib.shape[0], NVFP4_BYTES), np.uint8)
    out[:, :4] = best_code.reshape(-1, 4).astype(np.uint8)
    out[:, 4:] = qs
    return out.tobytes()


# Tensor selection

# Aliases -> tensor-name suffixes after "blk.<i>." (without ".weight"), names from the Inkling GGUFs.
# attn_qkv also takes attn_rel / attn_gate / attn_q_rel_gate: src/weights.cpp stacks q/rel/gate/k/v
# into one GEMV only when all five share a type, so converting q/k/v alone would split that GEMV.
TARGET_ALIASES = {
    "exps": ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps"],
    "shared_exps": ["ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_up_shexp"],
    "attn_qkv": ["attn_q", "attn_k", "attn_v", "attn_rel", "attn_gate", "attn_q_rel_gate"],
    "attn_output": ["attn_output"],
    "wo": ["attn_output"],
}
GLOBAL_ALIASES = {"lm_head": "output.weight", "output": "output.weight"}
_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+?)(\.weight)?$")


def parse_layers(spec: str | None) -> set[int] | None:
    if not spec:
        return None
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            lo, hi = int(a), int(b)
            if hi < lo:
                raise ValueError(f"bad layer range {part!r}")
            out.update(range(lo, hi + 1))
        else:
            out.add(int(part))
    return out


def select_tensors(tensors, layers=None, targets=None, regex=None):
    """Names selected by (targets OR regex), with --layers restricting only blk.<i>.* tensors."""
    suffixes, fulls = set(), set()
    for tok in (targets or []):
        tok = tok.strip()
        if not tok:
            continue
        if tok in TARGET_ALIASES:
            suffixes.update(TARGET_ALIASES[tok])
        elif tok in GLOBAL_ALIASES:
            fulls.add(GLOBAL_ALIASES[tok])
        elif "." in tok:
            fulls.add(tok)
        else:
            suffixes.add(tok)
    rx = re.compile(regex) if regex else None
    picked = []
    for t in tensors:
        m = _BLK_RE.match(t.name)
        hit = t.name in fulls or (rx is not None and rx.search(t.name) is not None)
        if m and m.group(3) and m.group(2) in suffixes:
            hit = True
        if not hit:
            continue
        if m and layers is not None and int(m.group(1)) not in layers:
            continue
        picked.append(t)
    return picked


def convertible(t: TensorInfo) -> str | None:
    """None if t can become NVFP4, else the reason it cannot."""
    if t.type == NVFP4:
        return "already NVFP4"
    if t.type not in DEQUANT:
        return f"no CPU dequantizer for {t.type_name}"
    if len(t.dims) < 2:
        return "1-D tensor"
    if t.dims[0] % NVFP4_BLOCK:
        return f"K={t.dims[0]} not a multiple of {NVFP4_BLOCK}"
    return None


# Main-model tensors that src/weights.cpp loads through upload_weight_tensor / stack_weights_vertical,
# whose GEMV/MoE kernels take NVFP4. Anything else (token_embd, the dflash2/dspark drafts whose
# DraftArena::q8_soa throws on non-Q8_0) gets a warning.
_ENGINE_NVFP4_SUFFIXES = {"attn_q", "attn_rel", "attn_gate", "attn_k", "attn_v", "attn_q_rel_gate",
                          "attn_output", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps"}
_DRAFT_ARCHS = {"dflash", "dflash2", "dspark"}


def engine_warning(src: GGUFFile, t: TensorInfo) -> str | None:
    arch = src.kv.get("general.architecture", "")
    if arch in _DRAFT_ARCHS:
        return f"arch {arch}: the draft loader requires Q8_0 (src/draft_weights.cpp q8_soa)"
    m = _BLK_RE.match(t.name)
    if t.name == "output.weight" or (m and m.group(3) and m.group(2) in _ENGINE_NVFP4_SUFFIXES):
        return None
    return "not an NVFP4-capable engine weight slot"


# Conversion (streamed; row chunks or whole experts are processed in worker processes)
CHUNK_ELEMS = 1 << 22  # ~16 MB of f32 per worker task
COPY_CHUNK = 64 << 20

_W_SRC: GGUFFile | None = None


def _worker_init(path: str) -> None:
    global _W_SRC
    _W_SRC = GGUFFile.open(path)


def _row_bytes(t: TensorInfo, qtype: int | None = None) -> int:
    bs, tb = TYPE_LAYOUT[t.type if qtype is None else qtype]
    return t.dims[0] // bs * tb


def _convert_chunk(task):
    """-> (nvfp4 bytes, outer scale or None, stats vector)."""
    name, row0, nrows, search, outer = task
    t = _W_SRC.tensor(name)
    rb = _row_bytes(t)
    x = dequantize(_W_SRC.raw(t, row0 * rb, nrows * rb), t.type)
    s = None
    if outer:
        amax = float(np.abs(x).max()) if x.size else 0.0
        s = np.float32(amax / (6.0 * E4M3_MAX)) if amax > 0 else np.float32(1.0)
        if not np.isfinite(s) or s == 0:
            s = np.float32(1.0)
        q = quantize_nvfp4(x / s, search)
        y = dequant_nvfp4(q) * s
    else:
        q = quantize_nvfp4(x, search)
        y = dequant_nvfp4(q)
    codes = np.frombuffer(q, np.uint8).reshape(-1, NVFP4_BYTES)[:, :4]
    subn = int(((codes > 0) & ((codes >> 3) == 0)).sum())
    x64, y64 = x.astype(np.float64), y.astype(np.float64)
    sat = int((np.abs(x) > 6 * E4M3_MAX * (s if s is not None else 1.0)).sum())
    st = np.array([x64 @ y64, x64 @ x64, y64 @ y64, np.square(x64 - y64).sum(), x.size, sat, codes.size, subn])
    return q, s, st


@dataclass
class Stats:
    dot: float = 0.0
    xx: float = 0.0
    yy: float = 0.0
    se: float = 0.0
    n: int = 0
    saturated: int = 0
    n_sub: int = 0
    subnormal: int = 0

    def add(self, a) -> None:
        self.dot += a[0]
        self.xx += a[1]
        self.yy += a[2]
        self.se += a[3]
        self.n += int(a[4])
        self.saturated += int(a[5])
        if len(a) > 6:
            self.n_sub += int(a[6])
            self.subnormal += int(a[7])

    @property
    def cos(self) -> float:
        if self.xx > 0 and self.yy > 0:
            return float(self.dot / np.sqrt(self.xx * self.yy))
        return 1.0 if self.xx == self.yy else 0.0

    @property
    def rmse(self) -> float:
        return float(np.sqrt(self.se / self.n)) if self.n else 0.0

    @property
    def snr_db(self) -> float:
        return float(10 * np.log10(self.xx / self.se)) if self.se > 0 else float("inf")

    def fmt(self) -> str:
        s = f"cos={self.cos:.6f} rmse={self.rmse:.3e} snr={self.snr_db:.2f}dB"
        if self.n_sub:
            s += f" subnormal_scales={100 * self.subnormal / self.n_sub:.1f}%"
        return s + (f" saturated={self.saturated}" if self.saturated else "")


def _tasks(o: OutTensor, search: int, outer: bool, chunk_elems: int):
    t = o.src
    K, rows = t.dims[0], t.n_elements // t.dims[0]
    if outer:  # one task per expert so its outer scale comes from the whole expert
        M = t.dims[1]
        return [(t.name, e * M, M, search, True) for e in range(t.dims[2])]
    step = max(1, chunk_elems // K)
    return [(t.name, r, min(step, rows - r), search, False) for r in range(0, rows, step)]


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def requantize(src_path, dst_path, names, *, expert_scale: bool = True, search: int = 2,
               jobs: int | None = None, chunk_elems: int = CHUNK_ELEMS, quiet: bool = False) -> dict[str, Stats]:
    """Write dst with `names` converted to NVFP4 (written to dst.partial, renamed on success)."""
    src = GGUFFile.open(src_path)
    for n in names:
        why = convertible(src.tensor(n))
        if why:
            src.close()
            raise ValueError(f"{n}: cannot convert ({why})")
    plan = plan_output(src, names, expert_scale)
    scaled = {o.src.name for o in plan if o.kind == "scale"}
    header = header_bytes(src, plan)
    jobs = jobs or min(8, os.cpu_count() or 1)
    stats: dict[str, Stats] = {}
    tmp = Path(str(dst_path) + ".partial")
    pool = ProcessPoolExecutor(jobs, initializer=_worker_init, initargs=(str(src_path),)) if names else None
    try:
        with open(tmp, "wb") as f:
            f.write(header)
            base, scale_pos = len(header), {}
            for o in plan:
                pos = f.tell() - base
                if pos > o.offset:
                    raise AssertionError("layout overlap")
                f.write(b"\0" * (o.offset - pos))
                if o.kind == "copy":
                    for s in range(0, o.n_bytes, COPY_CHUNK):
                        f.write(src.raw(o.src, s, min(COPY_CHUNK, o.n_bytes - s)))
                elif o.kind == "scale":  # filled in once the weight after it is converted
                    scale_pos[o.src.name] = f.tell()
                    f.write(b"\0" * o.n_bytes)
                else:
                    t0, st, written, scales = time.time(), Stats(), 0, []
                    outer = o.name in scaled
                    for q, s, a in pool.map(_convert_chunk, _tasks(o, search, outer, chunk_elems)):
                        f.write(q)
                        written += len(q)
                        st.add(a)
                        scales.append(s)
                    if written != o.n_bytes:
                        raise AssertionError(f"{o.name}: wrote {written} of {o.n_bytes} bytes")
                    if outer:
                        end = f.tell()
                        f.seek(scale_pos[o.name])
                        f.write(np.array(scales, np.float32).tobytes())
                        f.seek(end)
                    stats[o.name] = st
                    if not quiet:
                        _log(f"  {o.name:40s} {o.src.type_name:>5s}->NVFP4{'+scale' if outer else ''} "
                             f"{st.fmt()} ({time.time() - t0:.1f}s)")
            if plan and f.tell() - base != plan[-1].offset + plan[-1].n_bytes:
                raise AssertionError("data section size mismatch")
        os.replace(tmp, dst_path)
    finally:
        if pool:
            pool.shutdown()
        if tmp.exists():
            tmp.unlink()
        src.close()
    return stats


# Verification
def _bytes_equal(a: GGUFFile, ta: TensorInfo, b: GGUFFile, tb_: TensorInfo) -> bool:
    if ta.n_bytes != tb_.n_bytes:
        return False
    for s in range(0, ta.n_bytes, COPY_CHUNK):
        n = min(COPY_CHUNK, ta.n_bytes - s)
        if a.raw(ta, s, n) != b.raw(tb_, s, n):
            return False
    return True


@dataclass
class VerifyReport:
    kv_identical: bool
    untouched_identical: int
    untouched_total: int
    added_scales: list[str]
    mismatched: list[str]
    alignment_ok: bool
    converted: dict[str, Stats]

    @property
    def ok(self) -> bool:
        return (self.kv_identical and self.alignment_ok and not self.mismatched
                and self.untouched_identical == self.untouched_total)


def verify(src_path, dst_path, chunk_elems: int = CHUNK_ELEMS) -> VerifyReport:
    """Independent re-read: KV bytes equal, untouched tensors byte-identical, offsets aligned, converted
    tensors NVFP4 with the same dims, plus accuracy of NVFP4 (times any added .scale) vs the source."""
    a, b = GGUFFile.open(src_path), GGUFFile.open(dst_path)
    try:
        amap, bmap = {t.name: t for t in a.tensors}, {t.name: t for t in b.tensors}
        mism, same, total, conv, added = [], 0, 0, {}, []
        align_ok = b.data_offset % b.alignment == 0 and all(t.offset % b.alignment == 0 for t in b.tensors)
        for tb_ in b.tensors:
            if tb_.name in amap:
                continue
            owner = tb_.name[: -len(".scale")] + ".weight" if tb_.name.endswith(".scale") else None
            if (owner and companion_scale_name(owner) == tb_.name and owner in bmap and owner in amap
                    and bmap[owner].type == NVFP4 and amap[owner].type != NVFP4
                    and tb_.type == F32 and tb_.dims == (amap[owner].dims[2],)):
                added.append(tb_.name)
            else:
                mism.append(f"{tb_.name} (unexpected new tensor)")
        if [t.name for t in a.tensors] != [t.name for t in b.tensors if t.name not in added]:
            mism.append("<tensor order differs>")
        for ta in a.tensors:
            tb_ = bmap.get(ta.name)
            if tb_ is None or tb_.dims != ta.dims:
                mism.append(ta.name)
                continue
            if tb_.type == ta.type:
                total += 1
                if _bytes_equal(a, ta, b, tb_):
                    same += 1
                else:
                    mism.append(ta.name)
                continue
            if tb_.type != NVFP4:
                mism.append(ta.name)
                continue
            sn = companion_scale_name(ta.name)
            outer = np.frombuffer(bytes(b.raw(bmap[sn])), np.float32) if sn in added else None  # copy: b.close()
            st = Stats()
            rba, rbb = _row_bytes(ta), _row_bytes(ta, NVFP4)
            rows_per_e = ta.dims[1] if len(ta.dims) == 3 else None
            step = max(1, chunk_elems // ta.dims[0])
            if outer is not None:
                step = rows_per_e
            rows = ta.n_elements // ta.dims[0]
            for r in range(0, rows, step):
                n = min(step, rows - r)
                x = dequantize(a.raw(ta, r * rba, n * rba), ta.type).astype(np.float64)
                y = dequant_nvfp4(b.raw(tb_, r * rbb, n * rbb)).astype(np.float64)
                if outer is not None:
                    y *= float(outer[r // rows_per_e])
                st.add([x @ y, x @ x, y @ y, np.square(x - y).sum(), x.size, 0])
            conv[ta.name] = st
        kv_ok = a.kv_raw == b.kv_raw and a.version == b.version
        return VerifyReport(kv_ok, same, total, added, mism, align_ok, conv)
    finally:
        a.close()
        b.close()


# CLI
def plan_table(src: GGUFFile, picked, expert_scale: bool = True):
    """-> ([(tensor, nvfp4 bytes, added scale bytes)], [(tensor, skip reason)], total byte delta)."""
    ok, skipped, delta = [], [], 0
    names = {t.name for t in src.tensors}
    for t in picked:
        why = convertible(t)
        if why:
            skipped.append((t, why))
            continue
        nb = tensor_nbytes(t.dims, NVFP4)
        sn = companion_scale_name(t.name)
        extra = 4 * t.dims[2] if expert_scale and len(t.dims) == 3 and sn and sn not in names else 0
        ok.append((t, nb, extra))
        delta += nb + extra - t.n_bytes
    return ok, skipped, delta


def _gb(n: int) -> str:
    return f"{n / 1e9:+.4f} GB ({n / 2**30:+.4f} GiB)"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", required=True)
    ap.add_argument("--output")
    ap.add_argument("--layers", help="e.g. 20-23 or 0-3,8 (applies to blk.<i>.* tensors only)")
    ap.add_argument("--targets", help="comma list: " + ", ".join(list(TARGET_ALIASES) + list(GLOBAL_ALIASES))
                    + ", a blk suffix (ffn_down_exps) or a full tensor name (output.weight)")
    ap.add_argument("--regex", help="extra selector on full tensor names (re.search)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    ap.add_argument("--verify", action="store_true", help="after writing, re-read both files and check")
    ap.add_argument("--no-expert-scale", action="store_true",
                    help="do not add per-expert F32 .scale tensors for ffn_gate_up_exps / ffn_down_exps")
    ap.add_argument("--search", type=int, default=2, help="UE4M3 scale codes tried on each side of amax/6")
    ap.add_argument("--jobs", type=int, default=None, help="worker processes (default min(8, cpus))")
    args = ap.parse_args(argv)

    if not args.targets and not args.regex:
        ap.error("give --targets and/or --regex")
    expert_scale = not args.no_expert_scale
    src = GGUFFile.open(args.input)
    picked = select_tensors(src.tensors, parse_layers(args.layers),
                            args.targets.split(",") if args.targets else None, args.regex)
    ok, skipped, delta = plan_table(src, picked, expert_scale)
    print(f"{'tensor':40s} {'dims':>20s} {'type':>6s} {'bytes':>15s} -> {'NVFP4 bytes':>15s}")
    for t, nb, extra in ok:
        note = f" (+{extra} B .scale)" if extra else ""
        w = engine_warning(src, t)
        note += f"  WARNING: {w}" if w else ""
        print(f"{t.name:40s} {str(t.dims):>20s} {t.type_name:>6s} {t.n_bytes:>15,d} -> {nb:>15,d}{note}")
    for t, why in skipped:
        print(f"{t.name:40s} {str(t.dims):>20s} {t.type_name:>6s} skipped: {why}")
    src_bytes = sum(t.n_bytes for t, _, _ in ok)
    print(f"converted {len(ok)} tensors, skipped {len(skipped)}; tensor bytes {src_bytes:,d} -> "
          f"{src_bytes + delta:,d}; delta {delta:+,d} B = {_gb(delta)}")
    print(f"expected VRAM change of the loaded weights: {_gb(delta)}")
    src.close()
    if args.dry_run:
        return 0
    if not ok:
        print("nothing to convert", file=sys.stderr)
        return 1
    if not args.output:
        ap.error("--output is required unless --dry-run")
    if Path(args.output).resolve() == Path(args.input).resolve():
        ap.error("--output must differ from --input")
    t0 = time.time()
    requantize(args.input, args.output, [t.name for t, _, _ in ok], expert_scale=expert_scale,
               search=args.search, jobs=args.jobs)
    print(f"wrote {args.output} ({os.path.getsize(args.output):,d} bytes, {time.time() - t0:.1f}s)")
    if args.verify:
        r = verify(args.input, args.output)
        print(f"verify: kv_identical={r.kv_identical} alignment_ok={r.alignment_ok} "
              f"untouched_identical={r.untouched_identical}/{r.untouched_total} "
              f"added_scales={len(r.added_scales)} mismatched={r.mismatched}")
        for n, st in r.converted.items():
            print(f"  {n:40s} {st.fmt()}")
        return 0 if r.ok else 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
