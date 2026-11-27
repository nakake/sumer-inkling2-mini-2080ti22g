#!/usr/bin/env python3
"""Convert a HuggingFace Inkling-2 checkpoint (safetensors) to an sumer-inkling2-mini-2080ti22g GGUF v3 file.

Standard library only (no numpy/torch). Tensor names, metadata keys and dimension order follow
llama.cpp's conversion/inkling2.py, and the result is what src/config.cpp, src/weights.cpp and
src/tokenizer.cpp read:

  --arch inkling2_loop  Mainline layout: per-layer blk.N.loop_msg_query + loop_{q,k,v,ffn}_ctrl_*.
  --arch inkling2       Without loops: flat model. With loops: Unsloth layout (global
                        loop_res_query / loop_kv_res_query, blk.N.loop_{attn,k,v,mlp}_*, logical
                        block_count and num_loops).
  --arch dflash2        DFlash2 block draft (DFlash2DraftModel, e.g. incoai/Inkling-2-Mini-DFlash2).
                        No tokenizer: it drafts with the target's embeddings, LM head and vocab.

Packed routed-expert weights (.w13_weight / .w2_weight) are dequantized to f32 on the fly, per
expert row chunk in the worker pool, using the scheme hf_quant_config.json names for each tensor:

  mxfp8_nearest  F8_E4M3 weights + U8 UE8M0 *_scale per (1, 32) block.
  nvfp4_nearest  U8 E2M1 nibble pairs (low nibble first) + F8_E4M3 *_scale per (1, 16) block, times
                 float32(*_amax[expert]) / float32(*_outer_scale_denominator[0]).

The results match llama.cpp's conversion/inkling2.py bit for bit before --outtype conversion.
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
import multiprocessing as mp
import os
import re
import struct
import sys
import time
from array import array
from pathlib import Path

# GGUF metadata value types
GGUF_U8, GGUF_I8, GGUF_U16, GGUF_I16, GGUF_U32, GGUF_I32, GGUF_F32, GGUF_BOOL, GGUF_STR, GGUF_ARR, GGUF_U64, GGUF_I64, GGUF_F64 = range(13)

# GGML tensor types
GGML_F32, GGML_F16, GGML_Q8_0, GGML_BF16 = 0, 1, 8, 30
GGML_NAMES = {GGML_F32: "F32", GGML_F16: "F16", GGML_Q8_0: "Q8_0", GGML_BF16: "BF16"}
OUTTYPES = {"f32": GGML_F32, "f16": GGML_F16, "bf16": GGML_BF16, "q8_0": GGML_Q8_0}
# llama_ftype values written to general.file_type
FILE_TYPES = {"f32": 0, "f16": 1, "q8_0": 7, "bf16": 32}

QK8_0 = 32
ALIGNMENT = 32
CHUNK_ELEMS = 1 << 20

ST_DTYPE_SIZE = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}
_COMPANION_SUFFIXES = ("_scale", "_amax", "_outer_scale_denominator")
_COMPANION_ENDINGS = tuple("_weight" + s for s in _COMPANION_SUFFIXES)

TOKEN_NORMAL, TOKEN_CONTROL, TOKEN_USER_DEFINED, TOKEN_UNUSED = 1, 3, 4, 5


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------------------------
# Element conversion (little-endian host assumed; checked in main)
# --------------------------------------------------------------------------------------------

def to_f32_bytes(raw: bytes, dtype: str) -> bytes:
    if dtype == "F32":
        return raw
    if dtype == "BF16":
        # bf16 is the high half of an f32: interleave two zero bytes per element (C-speed slicing)
        out = bytearray(len(raw) * 2)
        out[2::4] = raw[0::2]
        out[3::4] = raw[1::2]
        return bytes(out)
    if dtype == "F16":
        n = len(raw) // 2
        return struct.pack(f"<{n}f", *struct.unpack(f"<{n}e", raw))
    if dtype == "F64":
        n = len(raw) // 8
        return struct.pack(f"<{n}f", *struct.unpack(f"<{n}d", raw))
    raise ValueError(f"unsupported source dtype {dtype}")


def _f16_safe(v: float) -> float:
    # ggml maps finite values beyond the fp16 range to +-inf; struct raises OverflowError instead.
    if v != v or abs(v) <= 65504.0:
        return v
    return math.copysign(math.inf, v)


def f32_to_f16_bytes(f32: bytes) -> bytes:
    n = len(f32) // 4
    vals = struct.unpack(f"<{n}f", f32)
    try:
        return struct.pack(f"<{n}e", *vals)
    except OverflowError:
        return struct.pack(f"<{n}e", *map(_f16_safe, vals))


def f32_to_bf16_bytes(f32: bytes) -> bytes:
    a = array("I")
    a.frombytes(f32)
    # Round-to-nearest-even like ggml_compute_fp32_to_bf16; NaNs are kept quiet.
    out = array("H", [((u >> 16) | 64) if (u & 0x7FFFFFFF) > 0x7F800000 else ((u + 0x7FFF + ((u >> 16) & 1)) >> 16)
                      for u in a])
    return out.tobytes()


_Q8_BLOCK = struct.Struct("<e32b")
_F32 = struct.Struct("<f")


def f32_to_q8_0_bytes(f32: bytes) -> bytes:
    """GGML Q8_0: per 32 values one fp16 scale d = amax/127 and int8 q = roundf(x/d) (34 bytes)."""
    a = array("f")
    a.frombytes(f32)
    nb = len(a) // QK8_0
    out = bytearray(nb * 34)
    pack_into = _Q8_BLOCK.pack_into
    zeros = (0,) * QK8_0
    for bi in range(nb):
        blk = a[bi * QK8_0:(bi + 1) * QK8_0]
        amax = max(max(blk), -min(blk))
        if amax == math.inf or amax != amax:
            raise ValueError("non-finite value in tensor; cannot quantize to Q8_0")
        if amax == 0.0:
            pack_into(out, bi * 34, 0.0, *zeros)
            continue
        d = _F32.unpack(_F32.pack(amax / 127.0))[0]  # ggml computes d in float32
        inv = 1.0 / d
        # int() truncates toward zero, so +-0.5 gives roundf()'s half-away-from-zero
        qs = [int(v * inv + 0.5) if v >= 0.0 else int(v * inv - 0.5) for v in blk]
        pack_into(out, bi * 34, _f16_safe(d), *qs)
    return bytes(out)


def convert_f32(f32: bytes, qtype: int) -> bytes:
    if qtype == GGML_F32:
        return f32
    if qtype == GGML_F16:
        return f32_to_f16_bytes(f32)
    if qtype == GGML_BF16:
        return f32_to_bf16_bytes(f32)
    if qtype == GGML_Q8_0:
        return f32_to_q8_0_bytes(f32)
    raise ValueError(qtype)


def convert_raw(raw: bytes, dtype: str, qtype: int) -> bytes:
    if (dtype, qtype) in (("F32", GGML_F32), ("F16", GGML_F16), ("BF16", GGML_BF16)):
        return raw
    return convert_f32(to_f32_bytes(raw, dtype), qtype)


def tensor_nbytes(shape: tuple[int, ...], qtype: int) -> int:
    n = math.prod(shape)
    if qtype == GGML_F32:
        return n * 4
    if qtype in (GGML_F16, GGML_BF16):
        return n * 2
    if qtype == GGML_Q8_0:
        return n // QK8_0 * 34
    raise ValueError(qtype)


# --------------------------------------------------------------------------------------------
# Safetensors
# --------------------------------------------------------------------------------------------

class STEntry:
    __slots__ = ("name", "path", "dtype", "shape", "begin", "end")

    def __init__(self, name, path, dtype, shape, begin, end):
        self.name, self.path, self.dtype, self.shape, self.begin, self.end = name, path, dtype, tuple(shape), begin, end

    @property
    def nelem(self) -> int:
        return math.prod(self.shape)


def read_safetensors_header(path: Path) -> dict[str, STEntry]:
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        if hlen > 512 * 1024 * 1024:
            raise ValueError(f"{path}: implausible safetensors header length {hlen}")
        header = json.loads(f.read(hlen))
    base = 8 + hlen
    size = path.stat().st_size
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        b, e = info["data_offsets"]
        if base + e > size or b > e:
            raise ValueError(f"{path}: tensor {name} data out of bounds")
        out[name] = STEntry(name, str(path), info["dtype"], info["shape"], base + b, base + e)
    return out


def load_checkpoint(model_dir: Path) -> dict[str, STEntry]:
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    elif (model_dir / "model.safetensors").is_file():
        files = ["model.safetensors"]
    else:
        files = sorted(p.name for p in model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {model_dir}")
    entries: dict[str, STEntry] = {}
    for fn in files:
        for name, e in read_safetensors_header(model_dir / fn).items():
            if name in entries:
                raise ValueError(f"tensor {name} appears in more than one shard")
            entries[name] = e
    return entries


_MMAPS: dict[str, mmap.mmap] = {}


def _mm(path: str) -> mmap.mmap:
    m = _MMAPS.get(path)
    if m is None:
        with open(path, "rb") as f:
            m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        _MMAPS[path] = m
    return m


def read_segments(path: str, segments: list[tuple[int, int]]) -> bytes:
    m = _mm(path)
    if len(segments) == 1:
        off, ln = segments[0]
        return m[off:off + ln]
    return b"".join(m[off:off + ln] for off, ln in segments)


def read_entry_f32(e: STEntry) -> array:
    a = array("f")
    a.frombytes(to_f32_bytes(read_segments(e.path, [(e.begin, e.end - e.begin)]), e.dtype))
    return a


def _worker(task):
    # Workers re-open the shard via their own mmap, so only descriptors cross the process boundary.
    kind, payload, dtype, qtype = task
    if kind == "packed":
        return convert_f32(dequant_packed(payload), qtype)
    raw = read_segments(*payload) if kind == "file" else payload
    return convert_raw(raw, dtype, qtype)


# --------------------------------------------------------------------------------------------
# Packed MXFP8 / NVFP4 expert dequantization (conversion/inkling2.py _dequant_expert_chunk)
# --------------------------------------------------------------------------------------------

def _e4m3fn(c: int) -> float:
    if (c & 0x7F) == 0x7F:
        return math.nan
    exp, mant = (c & 0x7F) >> 3, c & 7
    v = math.ldexp(mant, -9) if exp == 0 else math.ldexp(1 + mant / 8, exp - 7)
    return -v if c & 0x80 else v


E4M3FN = [_e4m3fn(c) for c in range(256)]
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _f32(v: float) -> float:
    """Round a double to float32 like a numpy float32 op; OverflowError when the result is inf."""
    return _F32.unpack(_F32.pack(v))[0]


def _pack_or_empty(fmt: struct.Struct, *vals) -> bytes:
    # b"" marks a non-finite result: the joined chunk comes out short and the caller raises.
    try:
        return fmt.pack(*vals)
    except OverflowError:
        return b""


# Per-process lookup tables, from a block-scale byte (and the NVFP4 outer scale) to the f32 bytes of
# every weight byte. The products are exact before the final float32 rounding, so a table gives the
# same bits as numpy's element-wise float32 math in inkling2.py.
_MX_TABLES: dict[int, list[bytes]] = {}
_NV_TABLES: dict[tuple[int, bytes], list[bytes]] = {}
_F32X2 = struct.Struct("<ff")


def _mx_table(sb: int) -> list[bytes]:
    t = _MX_TABLES.get(sb)
    if t is None:
        t = [_pack_or_empty(_F32, math.ldexp(v, sb - 127)) if v == v else b"" for v in E4M3FN]
        _MX_TABLES[sb] = t
    return t


def _nv_table(sb: int, outer: float) -> list[bytes]:
    key = (sb, _F32.pack(outer))  # by bits: -0.0 == 0.0 as a float key but flips every sign
    t = _NV_TABLES.get(key)
    if t is None:
        if len(_NV_TABLES) > 8192:
            _NV_TABLES.clear()
        s = E4M3FN[sb]
        t = [_pack_or_empty(_F32X2, E2M1[b & 15] * s * outer, E2M1[b >> 4] * s * outer) for b in range(256)]
        _NV_TABLES[key] = t
    return t


def _read_f32_at(loc: tuple[str, int]) -> float:
    return _F32.unpack_from(_mm(loc[0]), loc[1])[0]


def dequant_packed(payload) -> bytes:
    """Whole rows of one expert -> little-endian f32 bytes."""
    scheme, name, expert, w_path, w_segs, s_path, s_segs, amax_loc, denom_loc = payload
    w = read_segments(w_path, w_segs)
    s = read_segments(s_path, s_segs)
    parts = []
    if scheme == "nvfp4_nearest":
        if 0x7F in s or 0xFF in s:
            raise ValueError(f"{name}_scale expert {expert}: E4M3FN NaN")
        a, d = _read_f32_at(amax_loc), _read_f32_at(denom_loc)
        if not math.isfinite(a) or a < 0:
            raise ValueError(f"{name}_amax expert {expert}: expected finite nonnegative value, got {a}")
        if not math.isfinite(d) or d <= 0:
            raise ValueError(f"{name}_outer_scale_denominator expert {expert}: expected finite positive value, got {d}")
        try:
            outer = _f32(a / d)  # np.float32(a) / np.float32(d)
        except OverflowError:
            raise ValueError(f"{name} expert {expert}: non-finite dequantized weight") from None
        group = 8  # 16 nibbles
        for g, sb in enumerate(s):
            parts.append(b"".join(map(_nv_table(sb, outer).__getitem__, w[g * group:(g + 1) * group])))
        out = b"".join(parts)
        if len(out) != len(w) * 8:
            raise ValueError(f"{name} expert {expert}: non-finite dequantized weight")
        return out
    if 255 in s:
        raise ValueError(f"{name}_scale expert {expert}: UE8M0 byte 255 is NaN")
    if 0x7F in w or 0xFF in w:
        raise ValueError(f"{name} expert {expert}: E4M3FN NaN")
    group = 32
    for g, sb in enumerate(s):
        parts.append(b"".join(map(_mx_table(sb).__getitem__, w[g * group:(g + 1) * group])))
    out = b"".join(parts)
    if len(out) != len(w) * 4:
        raise ValueError(f"{name} expert {expert}: non-finite dequantized weight")
    return out


# --------------------------------------------------------------------------------------------
# Output tensor plan
# --------------------------------------------------------------------------------------------

class OutTensor:
    """One GGUF tensor. `shape` is row-major (numpy order); GGUF dims are its reverse."""

    def __init__(self, name: str, shape: tuple[int, ...], qtype: int, chunks):
        self.name, self.shape, self.qtype = name, tuple(int(s) for s in shape), qtype
        self.chunks = chunks  # callable -> iterable of worker tasks, each converting whole rows
        self.offset = 0

    @property
    def nbytes(self) -> int:
        return tensor_nbytes(self.shape, self.qtype)


def _row_chunk(shape: tuple[int, ...]) -> int:
    ne0 = shape[-1] if shape else 1
    rows = max(1, CHUNK_ELEMS // max(1, ne0))
    return rows * ne0


def direct_chunks(e: STEntry, qtype: int, nelem: int | None = None):
    """Leading `nelem` elements of a tensor (a prefix == slicing dim 0), in row-aligned chunks."""
    esz = ST_DTYPE_SIZE[e.dtype]
    total = e.nelem if nelem is None else nelem
    step = _row_chunk(e.shape)

    def gen():
        for start in range(0, total, step):
            n = min(step, total - start)
            yield ("file", (e.path, [(e.begin + start * esz, n * esz)]), e.dtype, qtype)
    return gen


def w13_chunks(e: STEntry, qtype: int, n_expert: int):
    """[E, 2*ff, H] with gate/up rows interleaved -> gate rows then up rows per expert."""
    _, rows2, hidden = e.shape
    ff = rows2 // 2
    esz = ST_DTYPE_SIZE[e.dtype]
    row_bytes = hidden * esz
    rows_per_task = max(1, CHUNK_ELEMS // hidden)

    def gen():
        for ex in range(n_expert):
            base = e.begin + ex * rows2 * row_bytes
            for half in (0, 1):
                for r0 in range(0, ff, rows_per_task):
                    segs = [(base + (2 * r + half) * row_bytes, row_bytes) for r in range(r0, min(ff, r0 + rows_per_task))]
                    yield ("file", (e.path, segs), e.dtype, qtype)
    return gen


class PackedExpert:
    """A validated packed .w13_weight / .w2_weight with its companions (logical shape E x rows x cols)."""

    def __init__(self, name, scheme, weight, scale, amax, denom, rows, cols):
        self.name, self.scheme = name, scheme
        self.weight, self.scale, self.amax, self.denom = weight, scale, amax, denom
        self.rows, self.cols = rows, cols


def packed_chunks(p: PackedExpert, qtype: int, n_expert: int, w13: bool):
    """Like w13_chunks/direct_chunks, but each task dequantizes whole rows of one expert."""
    nvfp4 = p.scheme == "nvfp4_nearest"
    rows, cols = p.rows, p.cols
    w_row = cols // 2 if nvfp4 else cols
    s_row = cols // (16 if nvfp4 else 32)
    out_rows = rows // 2 if w13 else rows
    rows_per_task = max(1, CHUNK_ELEMS // cols)

    def gen():
        for ex in range(n_expert):
            w_base = p.weight.begin + ex * rows * w_row
            s_base = p.scale.begin + ex * rows * s_row
            amax_loc = (p.amax.path, p.amax.begin + 4 * ex) if nvfp4 else None
            denom_loc = (p.denom.path, p.denom.begin) if nvfp4 else None
            for half in ((0, 1) if w13 else (0,)):
                for r0 in range(0, out_rows, rows_per_task):
                    r1 = min(out_rows, r0 + rows_per_task)
                    if w13:
                        # the same interleaved source row selects the weight and its scale groups
                        src = [2 * r + half for r in range(r0, r1)]
                        w_segs = [(w_base + r * w_row, w_row) for r in src]
                        s_segs = [(s_base + r * s_row, s_row) for r in src]
                    else:
                        w_segs = [(w_base + r0 * w_row, (r1 - r0) * w_row)]
                        s_segs = [(s_base + r0 * s_row, (r1 - r0) * s_row)]
                    yield ("packed", (p.scheme, p.name, ex, p.weight.path, w_segs, p.scale.path, s_segs,
                                      amax_loc, denom_loc), "F32", qtype)
    return gen


def memory_chunks(values: array, shape: tuple[int, ...], qtype: int):
    step = _row_chunk(shape)
    raw = values.tobytes()

    def gen():
        for start in range(0, len(values), step):
            n = min(step, len(values) - start)
            yield ("mem", raw[start * 4:(start + n) * 4], "F32", qtype)
    return gen


def transpose2d(a: array, rows: int, cols: int) -> array:
    return array("f", [a[r * cols + c] for c in range(cols) for r in range(rows)])


# --------------------------------------------------------------------------------------------
# HF name -> GGUF name
# --------------------------------------------------------------------------------------------

# From llama.cpp gguf-py tensor_mapping.py (inkling2 entries + the generic transformers names
# that Inkling-2 checkpoints use). {bid} is the physical block index.
_GLOBAL_MAP = {
    "model.embed": "token_embd",
    "model.embed_tokens": "token_embd",
    "model.embed_norm": "token_embd_norm",
    "model.embed_tokens.embed_norm": "token_embd_norm",
    "model.norm": "output_norm",
    "model.unembed": "output",
    "lm_head": "output",
    "model.final_input.query": "output_res_query",
    "model.attn_res.output_query": "output_res_query",
}

_LAYER_MAP = {
    "attn_norm": "attn_norm",
    "input_layernorm": "attn_norm",
    "mlp_norm": "ffn_norm",
    "post_attention_layernorm": "ffn_norm",
    "attn.wq_du": "attn_q", "self_attn.q_proj": "attn_q",
    "attn.wk_dv": "attn_k", "self_attn.k_proj": "attn_k",
    "attn.wv_dv": "attn_v", "self_attn.v_proj": "attn_v",
    "attn.wo_ud": "attn_output", "self_attn.o_proj": "attn_output",
    "attn.gate_attn": "attn_gate", "self_attn.gate_proj": "attn_gate",
    "attn.wr_du": "attn_rel", "self_attn.r_proj": "attn_rel",
    "attn.rel_logits_proj.proj": "attn_rel_bias", "self_attn.rel_logits_proj.proj": "attn_rel_bias",
    "attn.q_l2_clip.scale": "attn_q_clip", "self_attn.q_l2_clip.scale": "attn_q_clip",
    "attn.rel_l2_clip.scale": "attn_rel_clip", "self_attn.rel_l2_clip.scale": "attn_rel_clip",
    "attn.attn_sink_proj": "attn_sink_proj", "self_attn.sink_proj": "attn_sink_proj",
    "q_input_norm": "attn_q_inp_norm", "q_input_layernorm": "attn_q_inp_norm",
    "k_input_norm": "attn_k_inp_norm", "k_input_layernorm": "attn_k_inp_norm",
    "v_input_norm": "attn_v_inp_norm", "v_input_layernorm": "attn_v_inp_norm",
    "attn.k_sconv": "attn_k_conv", "self_attn.k_sconv.conv1d": "attn_k_conv",
    "attn.v_sconv": "attn_v_conv", "self_attn.v_sconv.conv1d": "attn_v_conv",
    "attn.k_sconv.weight_proj": "attn_k_conv_proj", "self_attn.k_sconv.weight_proj": "attn_k_conv_proj",
    "attn.v_sconv.weight_proj": "attn_v_conv_proj", "self_attn.v_sconv.weight_proj": "attn_v_conv_proj",
    "attn_sconv": "attn_post_conv", "post_attention_convolution.conv1d": "attn_post_conv",
    "mlp_sconv": "ffn_post_conv", "post_mlp_convolution.conv1d": "ffn_post_conv",
    "attention_input.query": "attn_res_query",
    "mlp_input.query": "ffn_res_query",
    "mlp.gate": "ffn_gate_inp",
    "mlp.gate.e_score_correction_bias": "exp_probs_b",
    "mlp.experts.gate_up_proj": "ffn_gate_up_exps",
    "mlp.experts.down_proj": "ffn_down_exps",
    "mlp.experts.gate_proj": "ffn_gate_exps",
    "mlp.experts.up_proj": "ffn_up_exps",
}
for _ctl, _hf_old, _gg in (("q", "attn", "q"), ("k", "k", "k"), ("v", "v", "v"), ("mlp", "mlp", "ffn")):
    for _part in ("down", "gain", "forget"):
        _LAYER_MAP[f"{_ctl}_controller.{_part}_proj"] = f"loop_{_gg}_ctrl_{_part}"
        _LAYER_MAP[f"controllers.{_hf_old}.{_part}_weight"] = f"loop_{_gg}_ctrl_{_part}"

# Unsloth (--arch inkling2 with loops) names for the controller tensors.
_UNSLOTH_CTRL = {"q": "attn", "k": "k", "v": "v", "ffn": "mlp"}

_QUERY_KINDS = {
    "model.middle_cycle_cross_pass_queries": "q",
    "model.middle_cycle_cross_pass_kv_queries": "kv",
    "model.cross_pass_messages.queries": "q",
    "model.cross_pass_messages.kv_queries": "kv",
}

_SKIP_PATTERNS = ("visual.", "vision_tower.", "mtp.", "markov_head", "nextn_predict")
_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_MLPQ_RE = re.compile(r"^model\.attn_res\.mlp_queries\.(\d+)$")


def normalize_name(name: str) -> str | None:
    if any(p in name for p in _SKIP_PATTERNS):
        return None
    name = name.replace("model.language_model.", "model.").replace("model.llm.", "model.")
    # attn_queries.{i} feeds block i + 1 (block 0 has no attention-input query)
    name = re.sub(r"attn_res\.attn_queries\.(\d+)", lambda m: f"layers.{int(m[1]) + 1}.attention_input.query", name)
    name = name.replace("mlp.gate.bias", "mlp.gate.e_score_correction_bias")
    return name


def map_name(name: str) -> tuple[str, int | None, str] | None:
    """Returns (gguf_name, block_index, transform) or None if unknown."""
    transform = ""
    for static, conv in ((".static_weight", ".conv1d.weight"), (".static_w", ".weight")):
        if name.endswith(static):
            name = name[: -len(static)] + conv
            transform = "flipT"
    if name.endswith(".rel_logits_proj.proj"):
        transform = "T"
    if name.endswith(".w13_weight"):
        name, transform = name[: -len(".w13_weight")] + ".gate_up_proj", "w13"
    elif name.endswith(".w2_weight"):
        name = name[: -len(".w2_weight")] + ".down_proj"

    m = _MLPQ_RE.match(name)
    if m:
        return f"blk.{int(m[1])}.ffn_res_query.weight", int(m[1]), transform

    candidates = [(name, None)]
    for suf in (".weight", ".bias"):
        if name.endswith(suf):
            candidates.append((name[: -len(suf)], suf))
    for base, suf in candidates:
        # a name the table maps without a suffix is a bare parameter (-> .weight); the router's
        # score-correction parameter is the one bare name that becomes a .bias
        out_suf = ".bias" if base.endswith(".e_score_correction_bias") else (suf or ".weight")
        if base in _GLOBAL_MAP:
            return _GLOBAL_MAP[base] + out_suf, None, transform
        lm = _LAYER_RE.match(base)
        if lm and lm[2] in _LAYER_MAP:
            bid = int(lm[1])
            return f"blk.{bid}.{_LAYER_MAP[lm[2]]}{out_suf}", bid, transform
    return None


# --------------------------------------------------------------------------------------------
# Output type policy
# --------------------------------------------------------------------------------------------

_QUANTIZABLE = re.compile(
    r"^(token_embd|output|blk\.\d+\.(attn_q|attn_k|attn_v|attn_gate|attn_rel|attn_output|"
    r"ffn_gate_up_exps|ffn_gate_exps|ffn_up_exps|ffn_down_exps))\.weight$")
# weights.cpp reads these through convert_to_f32_host / upload_f32, which reject quantized data;
# the reference converter also keeps them F32.
_FORCE_F32 = re.compile(
    r"(_norm\.weight|_conv\.weight|_clip\.weight|_res_query\.weight|attn_rel_bias\.weight|"
    r"loop_msg_query\.weight|_ctrl_(down|gain|forget)\.weight|loop_(attn|k|v|mlp)_(down|gain|forget)\.weight|"
    r"ffn_gate_inp\.weight|\.bias)$")


def choose_type(name: str, shape: tuple[int, ...], outtype: str) -> int:
    if len(shape) <= 1 or _FORCE_F32.search(name) or outtype == "f32":
        return GGML_F32
    if outtype == "q8_0":
        if _QUANTIZABLE.match(name) and shape[-1] % QK8_0 == 0:
            return GGML_Q8_0
        return GGML_F16
    return OUTTYPES[outtype]


# --------------------------------------------------------------------------------------------
# Hyperparameters
# --------------------------------------------------------------------------------------------

def load_hparams(model_dir: Path) -> dict:
    cfg = json.loads((model_dir / "config.json").read_text())
    text = cfg.get("text_config")
    if isinstance(text, dict):
        merged = dict(cfg)
        merged.update(text)
        cfg = merged
    return cfg


def hp_get(hp: dict, keys, default, label: str):
    for k in ([keys] if isinstance(keys, str) else keys):
        if k in hp and hp[k] is not None:
            return hp[k]
    log(f"warning: config.json has no {label} ({keys}); using engine default {default!r}")
    return default


def load_quant_config(model_dir: Path) -> dict[str, dict]:
    """hf_quant_config.json parameter groups keyed by normalized .w13_weight / .w2_weight name."""
    path = model_dir / "hf_quant_config.json"
    if not path.is_file():
        return {}
    groups = json.loads(path.read_text()).get("model", {}).get("parameter_groups", [])
    out: dict[str, dict] = {}
    for group in groups:
        for name in group.get("tensors", []):
            norm = normalize_name(name)
            if norm is None or not norm.endswith((".w13_weight", ".w2_weight")):
                continue
            if norm in out:
                raise ValueError(f"duplicate hf_quant_config.json scheme for {norm}")
            out[norm] = group
    return out


def resolve_packed_experts(by_norm: dict[str, STEntry], quant: dict[str, dict], n_expert: int,
                           n_embd: int, n_ff: int) -> tuple[dict[str, PackedExpert], set[str]]:
    """Validates packed expert weights like inkling2.py dequant_model; returns them and the consumed
    companion names. Values (NaN scales, amax, denominator) are checked per chunk in the workers."""
    packed: dict[str, PackedExpert] = {}
    consumed: set[str] = set()
    for name, e in by_norm.items():
        if not name.endswith((".w13_weight", ".w2_weight")):
            continue
        companions = [name + s for s in _COMPANION_SUFFIXES]
        if e.dtype in ST_DTYPE_SIZE:  # every float type here is wider than one byte
            if any(c in by_norm for c in companions):
                raise ValueError(f"floating-point {name} has packed quantization companions")
            continue
        config = quant.get(name, {})
        scheme = config.get("weight_transform")
        if scheme not in ("nvfp4_nearest", "mxfp8_nearest"):
            raise ValueError(f"{name}: missing or unsupported hf_quant_config.json scheme {scheme!r}")
        nvfp4 = scheme == "nvfp4_nearest"
        if nvfp4 and config.get("weight_scale_format") != "amax_denominator":
            raise ValueError(f"{name}: expected NVFP4 amax_denominator scale format")
        required = companions if nvfp4 else companions[:1]
        for c in required:
            if c not in by_norm:
                raise ValueError(f"{name}: missing companion {c}")
        if not nvfp4 and any(c in by_norm for c in companions[1:]):
            raise ValueError(f"{name}: MXFP8 must not have amax or outer_scale_denominator")
        scale = by_norm[companions[0]]
        w_dtype, s_dtype = ("U8", "F8_E4M3") if nvfp4 else ("F8_E4M3", "U8")
        if e.dtype != w_dtype or scale.dtype != s_dtype:
            raise ValueError(f"{name}: expected {w_dtype} weights and {s_dtype} scales, got {e.dtype} and {scale.dtype}")
        w13 = name.endswith(".w13_weight")
        rows, cols = (2 * n_ff, n_embd) if w13 else (n_embd, n_ff)
        shape = (n_expert, rows, cols)
        if min(shape) <= 0 or cols % (16 if nvfp4 else 32) or e.shape != (n_expert, rows, cols // (2 if nvfp4 else 1)):
            raise ValueError(f"{name}: invalid packed shape {e.shape} for logical shape {shape}")
        ss = scale.shape
        if len(ss) != 3 or ss[0] != n_expert or min(ss) <= 0 or rows % ss[1] or cols % ss[2]:
            raise ValueError(f"{name}_scale: shape {ss} does not divide logical shape {shape}")
        block = (rows // ss[1], cols // ss[2])
        if block != (1, 16 if nvfp4 else 32):
            raise ValueError(f"{name}_scale: unsupported stored block shape {block}")
        if list(block) != config.get("weight_block_shape"):
            log(f"warning: {name}: hf_quant_config.json weight_block_shape {config.get('weight_block_shape')} "
                f"conflicts with stored weight/scale shapes {e.shape}/{ss}; using {list(block)}")
        amax = denom = None
        if nvfp4:
            amax, denom = by_norm[companions[1]], by_norm[companions[2]]
            for c, t, expected in ((companions[1], amax, (n_expert,)), (companions[2], denom, (1,))):
                if t.dtype != "F32" or t.shape != expected:
                    raise ValueError(f"{c}: expected F32 {expected}, got {t.dtype} {t.shape}")
        packed[name] = PackedExpert(name, scheme, e, scale, amax, denom, rows, cols)
        consumed.update(required)
    return packed, consumed


class Plan:
    def __init__(self):
        self.kv: list[tuple[str, int, object, int | None]] = []
        self.tensors: list[OutTensor] = []

    def add(self, key: str, vtype: int, value, elem_type: int | None = None):
        self.kv.append((key, vtype, value, elem_type))


def exec_order(n_phys: int, start: int, end: int, passes: int) -> list[int]:
    if passes <= 1:
        return list(range(n_phys))
    return list(range(start)) + list(range(start, end)) * passes + list(range(end, n_phys))


# --------------------------------------------------------------------------------------------
# Tokenizer
# --------------------------------------------------------------------------------------------

def looks_special(tok: str) -> bool:
    return (tok.startswith("<|") and tok.endswith("|>")) or (tok.startswith("<｜") and tok.endswith("｜>"))


def load_tokenizer(model_dir: Path, hp: dict):
    tj_path = model_dir / "tokenizer.json"
    if not tj_path.is_file():
        raise FileNotFoundError(f"{tj_path} is required (sumer-inkling2-mini-2080ti22g reads the vocab from the GGUF)")
    tj = json.loads(tj_path.read_text(encoding="utf-8"))
    model = tj.get("model", {})
    if model.get("type", "BPE") != "BPE":
        raise ValueError(f"tokenizer model type {model.get('type')!r} is not BPE")
    vocab: dict[str, int] = dict(model.get("vocab", {}))
    added = {}
    for at in tj.get("added_tokens", []):
        added[at["id"]] = (at["content"], bool(at.get("special", False)))
        vocab[at["content"]] = at["id"]
    rev = {i: t for t, i in vocab.items()}
    n = hp.get("unpadded_vocab_size") or (max(rev) + 1 if rev else 0)
    tokens, types = [], []
    for i in range(n):
        if i not in rev:
            tokens.append(f"[PAD{i}]")
            types.append(TOKEN_UNUSED)
            continue
        t = rev[i]
        tokens.append(t)
        if i in added:
            types.append(TOKEN_CONTROL if added[i][1] or looks_special(t) else TOKEN_USER_DEFINED)
        else:
            types.append(TOKEN_NORMAL)
    merges = []
    for mg in model.get("merges", []):
        merges.append(mg if isinstance(mg, str) else " ".join(mg))

    tc_path = model_dir / "tokenizer_config.json"
    tc = json.loads(tc_path.read_text(encoding="utf-8")) if tc_path.is_file() else {}
    template = tc.get("chat_template")
    if isinstance(template, list):
        template = next((t["template"] for t in template if t.get("name") == "default"), template[0]["template"])
    jinja = model_dir / "chat_template.jinja"
    if template is None and jinja.is_file():
        template = jinja.read_text(encoding="utf-8")

    eos = hp.get("eos_token_id", 200006)
    if isinstance(eos, list):
        eos = eos[0]
    pad = None
    pt = tc.get("pad_token")
    if isinstance(pt, dict):
        pt = pt.get("content")
    if isinstance(pt, str) and pt in vocab:
        pad = vocab[pt]
    elif hp.get("pad_token_id") is not None:
        pad = hp["pad_token_id"]
    clean = bool(tc.get("clean_up_tokenization_spaces", False))
    return tokens, types, merges, int(eos), pad, template, clean


# --------------------------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------------------------

def is_dflash2(hp: dict) -> bool:
    return "DFlash2DraftModel" in (hp.get("architectures") or []) or isinstance(hp.get("dflash_config"), dict)


def build_plan(args) -> Plan:
    model_dir = Path(args.model_dir)
    hp = load_hparams(model_dir)
    entries = load_checkpoint(model_dir)
    if args.arch == "dflash2" or (args.arch == "auto" and is_dflash2(hp)):
        return build_dflash2_plan(args, model_dir, hp, entries)

    n_layer = args.num_hidden_layers or hp_get(hp, "num_hidden_layers", 24, "num_hidden_layers")
    n_layer_src = hp_get(hp, "num_hidden_layers", n_layer, "num_hidden_layers")
    if n_layer > n_layer_src:
        raise ValueError(f"--num-hidden-layers {n_layer} exceeds the checkpoint's {n_layer_src}")
    n_embd = hp_get(hp, "hidden_size", 2304, "hidden_size")
    n_expert_src = hp_get(hp, ["n_routed_experts", "num_experts", "num_local_experts"], 128, "n_routed_experts")
    n_expert = args.num_experts or n_expert_src
    if n_expert > n_expert_src:
        raise ValueError(f"--num-experts {n_expert} exceeds the checkpoint's {n_expert_src}")
    n_expert_used = args.num_experts_per_tok or hp_get(hp, "num_experts_per_tok", 8, "num_experts_per_tok")
    n_expert_used = min(n_expert_used, n_expert)
    n_ff = hp_get(hp, ["moe_intermediate_size", "intermediate_size"], 1152, "moe_intermediate_size")
    head_dim = hp_get(hp, "head_dim", 128, "head_dim")

    types = hp.get("layer_types")
    if types is None and "local_layer_ids" in hp:
        local = set(hp["local_layer_ids"])
        types = ["hybrid_sliding" if i in local else "hybrid" for i in range(n_layer_src)]
    if types is None:
        log("warning: config.json has no layer_types/local_layer_ids; treating every layer as full attention")
        types = ["hybrid"] * n_layer_src
    if set(types) - {"hybrid", "hybrid_sliding"}:
        raise ValueError(f"invalid layer_types {sorted(set(types))}")
    is_swa = [t == "hybrid_sliding" for t in types[:n_layer]]
    n_head = hp_get(hp, "num_attention_heads", 24, "num_attention_heads")
    n_head_kv = hp_get(hp, "num_key_value_heads", 8, "num_key_value_heads")
    heads = [hp.get("swa_num_attention_heads", n_head) if s else n_head for s in is_swa]
    heads_kv = [hp.get("swa_num_key_value_heads", n_head_kv) if s else n_head_kv for s in is_swa]

    loop = dict(hp.get("loop_config") or {})
    core_start = args.core_start if args.core_start is not None else loop.get("core_start")
    core_end = args.core_end if args.core_end is not None else loop.get("core_end")
    passes = args.num_loops if args.num_loops is not None else loop.get("num_passes", 1)
    gate_rank = loop.get("gate_rank", 64)
    varloop = bool(loop.get("is_varloop", False))
    looped = passes > 1 or (varloop and passes >= 1 and core_start is not None)

    arch = args.arch
    if arch == "auto":
        arch = "inkling2_loop" if looped else "inkling2"
    if looped:
        if core_start is None or core_end is None or not (0 <= core_start < core_end <= n_layer):
            raise ValueError(f"invalid loop core [{core_start}, {core_end}) for {n_layer} layers")
    elif arch == "inkling2_loop":
        raise ValueError("--arch inkling2_loop needs loop_config in config.json or --core-start/--core-end/--num-loops")
    unsloth = arch == "inkling2" and looped
    log(f"arch={arch}{' (unsloth loop layout)' if unsloth else ''} layers={n_layer} "
        f"loop={'[%d,%d) x%d' % (core_start, core_end, passes) if looped else 'none'} experts={n_expert_used}/{n_expert}")

    plan = Plan()
    A = arch
    plan.add("general.architecture", GGUF_STR, arch)
    plan.add("general.type", GGUF_STR, "model")
    plan.add("general.name", GGUF_STR, args.model_name or Path(hp.get("_name_or_path") or model_dir.resolve()).name)
    if looped and unsloth:
        order = exec_order(n_layer, core_start, core_end, passes)
    else:
        order = list(range(n_layer))
    plan.add(f"{A}.block_count", GGUF_U32, len(order))
    plan.add(f"{A}.context_length", GGUF_U32, hp.get("max_position_embeddings", 1048576))
    plan.add(f"{A}.embedding_length", GGUF_U32, n_embd)
    plan.add(f"{A}.feed_forward_length", GGUF_U32, n_ff)
    plan.add(f"{A}.attention.head_count", GGUF_ARR, [heads[i] for i in order], GGUF_I32)
    plan.add(f"{A}.attention.head_count_kv", GGUF_ARR, [heads_kv[i] for i in order], GGUF_I32)
    plan.add(f"{A}.attention.layer_norm_rms_epsilon", GGUF_F32, hp_get(hp, "rms_norm_eps", 1e-6, "rms_norm_eps"))
    plan.add(f"{A}.expert_count", GGUF_U32, n_expert)
    plan.add(f"{A}.expert_used_count", GGUF_U32, n_expert_used)
    plan.add(f"{A}.attention.key_length", GGUF_U32, head_dim)
    plan.add(f"{A}.attention.value_length", GGUF_U32, head_dim)
    if looped and not unsloth:
        plan.add(f"{A}.loop.count", GGUF_U32, passes)
        plan.add(f"{A}.loop.start", GGUF_U32, core_start)
        plan.add(f"{A}.loop.end", GGUF_U32, core_end)
        plan.add(f"{A}.loop.gate_rank", GGUF_U32, gate_rank)
    elif unsloth:
        plan.add(f"{A}.num_loops", GGUF_U32, passes)
        plan.add(f"{A}.loop.core_start", GGUF_U32, core_start)
        plan.add(f"{A}.loop.core_end", GGUF_U32, core_end)
        plan.add(f"{A}.loop.gate_rank", GGUF_U32, gate_rank)
    vocab_padded = hp_get(hp, "vocab_size", 201024, "vocab_size")
    plan.add(f"{A}.vocab_size", GGUF_U32, vocab_padded)
    plan.add(f"{A}.vocab_size_unpadded", GGUF_U32, hp.get("unpadded_vocab_size", vocab_padded))
    plan.add(f"{A}.expert_feed_forward_length", GGUF_U32, n_ff)
    plan.add(f"{A}.attention.key_length_swa", GGUF_U32, hp.get("swa_head_dim", head_dim))
    plan.add(f"{A}.attention.value_length_swa", GGUF_U32, hp.get("swa_head_dim", head_dim))
    plan.add(f"{A}.rope.dimension_count", GGUF_U32, 0)
    plan.add(f"{A}.attention.sliding_window", GGUF_U32,
             args.sliding_window or hp_get(hp, ["sliding_window_size", "sliding_window"], 1024, "sliding_window_size"))
    plan.add(f"{A}.attention.sliding_window_pattern", GGUF_ARR, [is_swa[i] for i in order], GGUF_BOOL)
    plan.add(f"{A}.shortconv.l_cache", GGUF_U32,
             args.shortconv_l_cache or hp_get(hp, ["conv_kernel_size", "sconv_kernel_size"], 4, "conv_kernel_size"))
    plan.add(f"{A}.expert_weights_scale", GGUF_F32, hp_get(hp, "route_scale", 8.0, "route_scale"))
    plan.add(f"{A}.activation.situ_beta", GGUF_F32, hp_get(hp, "mlp_gate_softcap", 4.0, "mlp_gate_softcap"))
    plan.add(f"{A}.activation.situ_linear_beta", GGUF_F32, hp_get(hp, "mlp_up_softcap", 25.0, "mlp_up_softcap"))
    plan.add(f"{A}.attn_res.block_size", GGUF_U32, hp_get(hp, "n_layers_per_attn_res_block", 6, "n_layers_per_attn_res_block"))
    plan.add(f"{A}.final_logit_softcapping", GGUF_F32, hp_get(hp, "final_logit_softcapping", 30.0, "final_logit_softcapping"))
    plan.add(f"{A}.attention.relative_length", GGUF_U32, hp_get(hp, "d_rel", 16, "d_rel"))
    plan.add(f"{A}.attention.relative_extent", GGUF_U32, hp_get(hp, "rel_extent", 1024, "rel_extent"))
    plan.add(f"{A}.attention.qk_clip", GGUF_F32, hp_get(hp, "qk_l2_clip_threshold", 22.6274166, "qk_l2_clip_threshold"))
    plan.add(f"{A}.attention.relative_clip", GGUF_F32, hp_get(hp, "rel_l2_clip_threshold", 8.0, "rel_l2_clip_threshold"))
    plan.add(f"{A}.attention.log_scale_floor", GGUF_U32, hp_get(hp, "log_scaling_n_floor", 8192, "log_scaling_n_floor"))
    plan.add(f"{A}.attention.log_scale_alpha", GGUF_F32, hp_get(hp, "log_scaling_alpha", 0.1, "log_scaling_alpha"))
    if looped and not unsloth:
        plan.add(f"{A}.loop.varying", GGUF_BOOL, varloop)

    tokens, ttypes, merges, eos, pad, template, clean = load_tokenizer(model_dir, hp)
    plan.add("tokenizer.ggml.model", GGUF_STR, "gpt2")
    plan.add("tokenizer.ggml.pre", GGUF_STR, "inkling2")
    plan.add("tokenizer.ggml.tokens", GGUF_ARR, tokens, GGUF_STR)
    plan.add("tokenizer.ggml.token_type", GGUF_ARR, ttypes, GGUF_I32)
    plan.add("tokenizer.ggml.merges", GGUF_ARR, merges, GGUF_STR)
    plan.add("tokenizer.ggml.eos_token_id", GGUF_U32, eos)
    plan.add("tokenizer.ggml.eot_token_id", GGUF_U32, eos)
    if pad is not None:
        plan.add("tokenizer.ggml.padding_token_id", GGUF_U32, pad)
    plan.add("tokenizer.ggml.add_bos_token", GGUF_BOOL, False)
    plan.add("tokenizer.ggml.add_eos_token", GGUF_BOOL, False)
    plan.add("tokenizer.ggml.clean_spaces", GGUF_BOOL, clean)
    if template:
        plan.add("tokenizer.chat_template", GGUF_STR, template)
    if args.outtype == "q8_0":
        plan.add("general.quantization_version", GGUF_U32, 2)
    plan.add("general.file_type", GGUF_U32, FILE_TYPES[args.outtype])

    # ---- tensors ----
    by_norm: dict[str, STEntry] = {}
    for hf_name, e in entries.items():
        norm = normalize_name(hf_name)
        if norm is not None:
            if norm in by_norm and norm.endswith((".w13_weight", ".w2_weight") + _COMPANION_ENDINGS):
                raise ValueError(f"{hf_name} and {by_norm[norm].name} normalize to the same name {norm}")
            by_norm[norm] = e
    packed, consumed = resolve_packed_experts(by_norm, load_quant_config(model_dir), n_expert_src, n_embd, n_ff)

    queries: dict[str, STEntry] = {}
    seen: dict[str, str] = {}
    unknown: list[str] = []
    for hf_name in sorted(entries):
        e = entries[hf_name]
        norm = normalize_name(hf_name)
        if norm is None or norm in consumed:
            continue
        if norm in _QUERY_KINDS:
            queries[_QUERY_KINDS[norm]] = e
            continue
        if norm not in packed and (norm.endswith(_COMPANION_ENDINGS) or e.dtype not in ST_DTYPE_SIZE):
            raise ValueError(f"{hf_name}: unexpected packed tensor or orphan companion (dtype {e.dtype})")
        mapped = map_name(norm)
        if mapped is None:
            unknown.append(hf_name)
            continue
        gname, bid, transform = mapped
        if bid is not None and bid >= n_layer:
            continue
        if gname in seen:
            raise ValueError(f"{hf_name} and {seen[gname]} both map to {gname}")
        seen[gname] = hf_name

        is_loop_tensor = "_ctrl_" in gname
        if is_loop_tensor:
            if not looped or not (core_start <= bid < core_end):
                log(f"note: dropping {hf_name} (layer {bid} is not in a loop core)")
                continue
            if unsloth:
                m = re.match(r"^blk\.(\d+)\.loop_(q|k|v|ffn)_ctrl_(down|gain|forget)\.weight$", gname)
                gname = f"blk.{m[1]}.loop_{_UNSLOTH_CTRL[m[2]]}_{m[3]}.weight"

        if norm in packed:
            p = packed[norm]
            shape = (n_expert, p.rows, p.cols)
            qt = choose_type(gname, shape, args.outtype)
            plan.tensors.append(OutTensor(gname, shape, qt, packed_chunks(p, qt, n_expert, transform == "w13")))
            continue
        shape = e.shape
        expert_slice = n_expert < n_expert_src and re.search(r"(_exps\.weight|ffn_gate_inp\.weight|exp_probs_b\.bias)$", gname)
        if transform == "w13":
            if len(shape) != 3 or shape[1] % 2:
                raise ValueError(f"{hf_name}: expected [E, 2*ff, H], got {shape}")
            shape = (n_expert,) + shape[1:]
            qt = choose_type(gname, shape, args.outtype)
            plan.tensors.append(OutTensor(gname, shape, qt, w13_chunks(e, qt, n_expert)))
            continue
        if transform in ("T", "flipT"):
            if len(shape) != 2:
                raise ValueError(f"{hf_name}: expected 2D, got {shape}")
            a = read_entry_f32(e)
            rows, cols = shape
            if transform == "flipT":  # static taps are [kernel, channels], newest first
                a = array("f", [x for r in range(rows - 1, -1, -1) for x in a[r * cols:(r + 1) * cols]])
            a = transpose2d(a, rows, cols)
            shape = (cols, rows)
            qt = choose_type(gname, shape, args.outtype)
            plan.tensors.append(OutTensor(gname, shape, qt, memory_chunks(a, shape, qt)))
            continue
        if gname.endswith(("_conv.weight",)) and len(shape) == 3 and shape[1] == 1:
            shape = (shape[0], shape[2])  # conv1d [C, 1, K] -> [C, K]
        nelem = None
        if expert_slice:
            shape = (n_expert,) + tuple(shape[1:])
            nelem = math.prod(shape)
        qt = choose_type(gname, shape, args.outtype)
        if qt == GGML_Q8_0 and shape[-1] % QK8_0:
            qt = GGML_F16
        plan.tensors.append(OutTensor(gname, shape, qt, direct_chunks(e, qt, nelem)))

    if unknown and not args.skip_unknown:
        raise ValueError("unmapped tensors (use --skip-unknown to ignore):\n  " + "\n  ".join(unknown[:40]))
    for u in unknown:
        log(f"note: skipping unmapped tensor {u}")

    if looped and queries:
        if set(queries) != {"q", "kv"}:
            raise ValueError("cross-pass queries: need both q and kv tensors")
        q, kv = queries["q"], queries["kv"]
        n_core = core_end - core_start
        q_rows = q.shape[0]
        if q.shape != kv.shape or len(q.shape) != 2 or q_rows < 2 * n_core:
            raise ValueError(f"cross-pass queries {q.shape}/{kv.shape} do not cover loop core of {n_core} layers")
        if unsloth:
            for nm, e in (("loop_res_query.weight", q), ("loop_kv_res_query.weight", kv)):
                shape = (2 * n_core, e.shape[1])
                plan.tensors.append(OutTensor(nm, shape, GGML_F32, direct_chunks(e, GGML_F32, math.prod(shape))))
        else:
            qa, kva = read_entry_f32(q), read_entry_f32(kv)
            H = q.shape[1]
            for i in range(n_core):
                rows = [qa[(2 * i) * H:(2 * i + 1) * H], kva[(2 * i) * H:(2 * i + 1) * H],
                        kva[(2 * i + 1) * H:(2 * i + 2) * H], qa[(2 * i + 1) * H:(2 * i + 2) * H]]
                a = array("f")
                for r in rows:
                    a.extend(r)
                plan.tensors.append(OutTensor(f"blk.{core_start + i}.loop_msg_query.weight", (4, H), GGML_F32,
                                              memory_chunks(a, (4, H), GGML_F32)))
    elif looped:
        log("warning: loop enabled but the checkpoint has no cross-pass query tensors")

    check_required(plan, n_layer, is_swa, looped, core_start, core_end, unsloth)
    return assign_offsets(plan)


def assign_offsets(plan: Plan) -> Plan:
    offset = 0
    for t in plan.tensors:
        t.offset = offset
        offset += (t.nbytes + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
    return plan


# --------------------------------------------------------------------------------------------
# DFlash2 draft (z-lab/dflash DFlash2DraftModel + the checkpoint's sglang_inkling_dflash2.py)
# --------------------------------------------------------------------------------------------

# HF name -> (GGUF name, kind). kind picks the output type in dflash2_type.
_DFLASH2_GLOBAL = {
    "fc.weight": ("fc.weight", "linear"),
    "hidden_norm.weight": ("hidden_norm.weight", "f32"),
    "norm.weight": ("output_norm.weight", "f32"),
    "candidate_selector.hidden_projection.weight": ("selector.hidden_proj.weight", "linear"),
    "candidate_selector.predecessor_codebook": ("selector.pred_codebook", "codebook"),
    "candidate_selector.successor_codebook": ("selector.succ_codebook", "codebook"),
}
_DFLASH2_LAYER = {
    "input_layernorm.weight": ("attn_norm.weight", "f32"),
    "post_attention_layernorm.weight": ("ffn_norm.weight", "f32"),
    "self_attn.q_norm.weight": ("attn_q_norm.weight", "f32"),
    "self_attn.k_norm.weight": ("attn_k_norm.weight", "f32"),
    "self_attn.q_proj.weight": ("attn_q.weight", "linear"),
    "self_attn.k_proj.weight": ("attn_k.weight", "linear"),
    "self_attn.v_proj.weight": ("attn_v.weight", "linear"),
    "self_attn.o_proj.weight": ("attn_output.weight", "linear"),
    "mlp.gate_proj.weight": ("ffn_gate.weight", "linear"),
    "mlp.up_proj.weight": ("ffn_up.weight", "linear"),
    "mlp.down_proj.weight": ("ffn_down.weight", "linear"),
    "attention_conv.base_kernel": ("attn_conv.base_kernel", "f32"),
    "attention_conv.kernel_projection.weight": ("attn_conv.kernel_proj.weight", "linear"),
    "mlp_conv.base_kernel": ("mlp_conv.base_kernel", "f32"),
    "mlp_conv.kernel_projection.weight": ("mlp_conv.kernel_proj.weight", "linear"),
}
_DFLASH2_LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")


def _cfg(d: dict, key: str, where: str = "config.json"):
    if d.get(key) is None:
        raise ValueError(f"{where} has no {key} (required for --arch dflash2)")
    return d[key]


def dflash2_type(kind: str, shape: tuple[int, ...], outtype: str) -> int:
    if kind == "f32" or outtype == "f32":
        return GGML_F32
    if kind == "codebook":
        # Rows are gathered by token id, never matmul'd as a whole, so Q8_0 buys nothing there.
        return GGML_F16 if outtype in ("q8_0", "f16") else OUTTYPES[outtype]
    if outtype == "q8_0" and shape[-1] % QK8_0:
        return GGML_F16
    return OUTTYPES[outtype]


def build_dflash2_plan(args, model_dir: Path, hp: dict, entries: dict[str, STEntry]) -> Plan:
    inkling_only = {"--num-hidden-layers": args.num_hidden_layers, "--core-start": args.core_start,
                    "--core-end": args.core_end, "--num-loops": args.num_loops, "--num-experts": args.num_experts,
                    "--num-experts-per-tok": args.num_experts_per_tok, "--sliding-window": args.sliding_window,
                    "--shortconv-l-cache": args.shortconv_l_cache}
    given = [k for k, v in inkling_only.items() if v is not None]
    if given:
        raise ValueError(f"{', '.join(given)} do not apply to --arch dflash2")
    dc = hp.get("dflash_config")
    if not isinstance(dc, dict):
        raise ValueError("--arch dflash2 needs dflash_config in config.json")
    n_layer = int(_cfg(hp, "num_hidden_layers"))
    n_embd = int(_cfg(hp, "hidden_size"))
    n_ff = int(_cfg(hp, "intermediate_size"))
    n_head = int(_cfg(hp, "num_attention_heads"))
    n_head_kv = int(_cfg(hp, "num_key_value_heads"))
    head_dim = int(_cfg(hp, "head_dim"))
    eps = float(_cfg(hp, "rms_norm_eps"))
    rope = hp.get("rope_parameters") or {}
    if rope.get("rope_type", "default") != "default" or hp.get("rope_scaling"):
        raise ValueError(f"unsupported DFlash2 RoPE scaling {rope or hp.get('rope_scaling')}")
    theta = rope.get("rope_theta", hp.get("rope_theta"))
    if theta is None:
        raise ValueError("config.json has no rope_parameters.rope_theta / rope_theta")
    # One sliding_window value describes every layer, so a full-attention layer cannot be expressed.
    types = hp.get("layer_types") or []
    if not hp.get("use_sliding_window") or set(types) - {"sliding_attention"} or len(types) not in (0, n_layer):
        raise ValueError(f"DFlash2: expected every layer to be sliding_attention, got {types}")
    window = int(_cfg(hp, "sliding_window"))
    block_size = int(_cfg(dc, "block_size", "dflash_config"))
    mask_id = int(_cfg(dc, "mask_token_id", "dflash_config"))
    group = int(_cfg(dc, "conv_group_size", "dflash_config"))
    ksize = int(_cfg(dc, "conv_kernel_size", "dflash_config"))
    target_ids = [int(i) for i in _cfg(dc, "target_layer_ids", "dflash_config")]
    top_k = int(_cfg(dc, "selector_top_k", "dflash_config"))
    rank = int(_cfg(dc, "selector_rank", "dflash_config"))
    softcap = float(_cfg(dc, "final_logit_softcapping", "dflash_config"))
    # sglang's default is before_correction; the engine implements the trained after_correction only.
    mode = dc.get("selector_softcap_mode", "before_correction")
    if mode != "after_correction":
        raise ValueError(f"DFlash2: selector_softcap_mode {mode!r} is not supported (need after_correction)")
    # The patched sglang takes this from the target (text_config.vocab_size), not the draft config.
    valid_vocab = args.valid_vocab_size or dc.get("valid_vocab_size")
    if valid_vocab is None:
        raise ValueError("DFlash2: pass --valid-vocab-size (the target's unpadded vocab, 200058 for Inkling-2-Mini)")
    vocab = int(_cfg(hp, "vocab_size"))
    if not 0 < int(valid_vocab) <= vocab or not 0 <= mask_id < vocab:
        raise ValueError(f"DFlash2: valid_vocab_size {valid_vocab} / mask_token_id {mask_id} outside vocab {vocab}")
    if n_embd % group or n_head % n_head_kv or not target_ids:
        raise ValueError(f"DFlash2: inconsistent hidden_size {n_embd} / conv_group_size {group} / heads "
                         f"{n_head}/{n_head_kv} / target_layer_ids {target_ids}")
    log(f"arch=dflash2 layers={n_layer} hidden={n_embd} block_size={block_size} targets={target_ids} "
        f"selector top{top_k} rank {rank}")

    plan = Plan()
    A = "dflash2"
    plan.add("general.architecture", GGUF_STR, A)
    plan.add("general.type", GGUF_STR, "model")
    plan.add("general.name", GGUF_STR, args.model_name or Path(hp.get("_name_or_path") or model_dir.resolve()).name)
    plan.add(f"{A}.block_count", GGUF_U32, n_layer)
    plan.add(f"{A}.embedding_length", GGUF_U32, n_embd)
    plan.add(f"{A}.feed_forward_length", GGUF_U32, n_ff)
    plan.add(f"{A}.attention.head_count", GGUF_U32, n_head)
    plan.add(f"{A}.attention.head_count_kv", GGUF_U32, n_head_kv)
    plan.add(f"{A}.attention.key_length", GGUF_U32, head_dim)
    plan.add(f"{A}.attention.sliding_window", GGUF_U32, window)
    plan.add(f"{A}.attention.layer_norm_rms_epsilon", GGUF_F32, eps)
    plan.add(f"{A}.rope.freq_base", GGUF_F32, float(theta))
    plan.add(f"{A}.block_size", GGUF_U32, block_size)
    plan.add(f"{A}.mask_token_id", GGUF_U32, mask_id)
    plan.add(f"{A}.conv_group_size", GGUF_U32, group)
    plan.add(f"{A}.conv_kernel_size", GGUF_U32, ksize)
    plan.add(f"{A}.target_layer_ids", GGUF_ARR, target_ids, GGUF_U32)
    plan.add(f"{A}.selector.num_candidates", GGUF_U32, top_k)
    plan.add(f"{A}.selector.rank", GGUF_U32, rank)
    plan.add(f"{A}.selector.softcap", GGUF_F32, softcap)
    plan.add(f"{A}.valid_vocab_size", GGUF_U32, int(valid_vocab))
    if args.outtype == "q8_0":
        plan.add("general.quantization_version", GGUF_U32, 2)
    plan.add("general.file_type", GGUF_U32, FILE_TYPES[args.outtype])

    # Every tensor's shape is fixed by the config, so a wrong one is caught here instead of in the engine.
    n_groups = n_embd // group
    # [prepare/finish stage, tap, channel]; the projection emits per-group taps for both stages.
    conv = {"base_kernel": (2, ksize, n_embd), "kernel_projection.weight": (2 * ksize * n_groups, n_embd)}
    layer_shapes = {
        "input_layernorm.weight": (n_embd,), "post_attention_layernorm.weight": (n_embd,),
        "self_attn.q_norm.weight": (head_dim,), "self_attn.k_norm.weight": (head_dim,),
        "self_attn.q_proj.weight": (n_head * head_dim, n_embd),
        "self_attn.k_proj.weight": (n_head_kv * head_dim, n_embd),
        "self_attn.v_proj.weight": (n_head_kv * head_dim, n_embd),
        "self_attn.o_proj.weight": (n_embd, n_head * head_dim),
        "mlp.gate_proj.weight": (n_ff, n_embd), "mlp.up_proj.weight": (n_ff, n_embd),
        "mlp.down_proj.weight": (n_embd, n_ff),
    }
    for p in ("attention_conv.", "mlp_conv."):
        layer_shapes.update({p + k: v for k, v in conv.items()})
    global_shapes = {
        "fc.weight": (n_embd, len(target_ids) * n_embd), "hidden_norm.weight": (n_embd,), "norm.weight": (n_embd,),
        "candidate_selector.hidden_projection.weight": (rank, n_embd),
        "candidate_selector.predecessor_codebook": (vocab, rank),
        "candidate_selector.successor_codebook": (vocab, rank),
    }

    expected = {k: (v, global_shapes[k]) for k, v in _DFLASH2_GLOBAL.items()}
    for i in range(n_layer):
        for k, (g, kind) in _DFLASH2_LAYER.items():
            expected[f"layers.{i}.{k}"] = ((f"blk.{i}.{g}", kind), layer_shapes[k])
    unknown = [n for n in sorted(entries) if n not in expected]
    if unknown and not args.skip_unknown:
        raise ValueError("unmapped tensors (use --skip-unknown to ignore):\n  " + "\n  ".join(unknown[:40]))
    for u in unknown:
        log(f"note: skipping unmapped tensor {u}")
    missing = [n for n in expected if n not in entries]
    if missing:
        raise ValueError(f"DFlash2: {len(missing)} tensor(s) missing, e.g. {missing[:8]}")

    for hf_name, ((gname, kind), shape) in expected.items():
        e = entries[hf_name]
        if e.shape != shape:
            raise ValueError(f"{hf_name}: expected shape {list(shape)}, got {list(e.shape)}")
        if e.dtype not in ST_DTYPE_SIZE:
            raise ValueError(f"{hf_name}: unsupported dtype {e.dtype}")
        qt = dflash2_type(kind, shape, args.outtype)
        plan.tensors.append(OutTensor(gname, shape, qt, direct_chunks(e, qt)))
    return assign_offsets(plan)


def check_required(plan: Plan, n_layer, is_swa, looped, core_start, core_end, unsloth) -> None:
    """Warn about tensors that weights.cpp dereferences but the checkpoint did not provide."""
    have = {t.name for t in plan.tensors}
    missing = [n for n in ("token_embd.weight", "token_embd_norm.weight", "output_res_query.weight",
                           "output_norm.weight", "output.weight") if n not in have]
    for i in range(n_layer):
        req = ["attn_q", "attn_k", "attn_v", "attn_gate", "attn_rel", "attn_output", "attn_sink_proj",
               "attn_k_conv", "attn_v_conv", "attn_post_conv", "ffn_post_conv", "attn_q_clip", "attn_rel_clip",
               "attn_rel_bias", "ffn_res_query", "ffn_norm", "ffn_gate_inp", "ffn_down_exps"]
        req += ["attn_norm"] if is_swa[i] else ["attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm",
                                                "attn_k_conv_proj", "attn_v_conv_proj"]
        if i > 0:
            req.append("attn_res_query")
        names = [f"blk.{i}.{r}.weight" for r in req]
        if f"blk.{i}.ffn_gate_up_exps.weight" not in have:
            names += [f"blk.{i}.ffn_gate_exps.weight", f"blk.{i}.ffn_up_exps.weight"]
        if looped and core_start <= i < core_end:
            for c in ("q", "k", "v", "ffn"):
                for p in ("down", "gain", "forget"):
                    names.append(f"blk.{i}.loop_{_UNSLOTH_CTRL[c]}_{p}.weight" if unsloth else f"blk.{i}.loop_{c}_ctrl_{p}.weight")
            if not unsloth:
                names.append(f"blk.{i}.loop_msg_query.weight")
        missing += [n for n in names if n not in have]
    if looped and unsloth:
        missing += [n for n in ("loop_res_query.weight", "loop_kv_res_query.weight") if n not in have]
    if missing:
        log(f"warning: {len(missing)} tensor(s) the engine expects are missing, e.g. {missing[:8]}")


# --------------------------------------------------------------------------------------------
# GGUF writing
# --------------------------------------------------------------------------------------------

_SCALAR_FMT = {GGUF_U8: "B", GGUF_I8: "b", GGUF_U16: "H", GGUF_I16: "h", GGUF_U32: "I", GGUF_I32: "i",
               GGUF_F32: "f", GGUF_BOOL: "?", GGUF_U64: "Q", GGUF_I64: "q", GGUF_F64: "d"}


def _gstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gvalue(vtype: int, value, elem_type: int | None) -> bytes:
    if vtype == GGUF_STR:
        return _gstr(value)
    if vtype == GGUF_ARR:
        head = struct.pack("<IQ", elem_type, len(value))
        if elem_type == GGUF_STR:
            return head + b"".join(_gstr(v) for v in value)
        return head + struct.pack(f"<{len(value)}{_SCALAR_FMT[elem_type]}", *value)
    return struct.pack("<" + _SCALAR_FMT[vtype], value)


def header_bytes(plan: Plan) -> bytes:
    parts = [b"GGUF", struct.pack("<IQQ", 3, len(plan.tensors), len(plan.kv))]
    for key, vtype, value, et in plan.kv:
        parts.append(_gstr(key) + struct.pack("<I", vtype) + _gvalue(vtype, value, et))
    for t in plan.tensors:
        dims = tuple(reversed(t.shape))
        parts.append(_gstr(t.name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, t.qtype, t.offset))
    hdr = b"".join(parts)
    return hdr + b"\0" * ((-len(hdr)) % ALIGNMENT)


def write_gguf(plan: Plan, out_path: Path, threads: int) -> None:
    tmp = out_path.with_name(out_path.name + ".part")
    pool = mp.get_context("fork").Pool(threads) if threads > 1 else None
    t0 = time.time()
    total = sum(t.nbytes for t in plan.tensors)
    done = 0
    try:
        with open(tmp, "wb") as f:
            f.write(header_bytes(plan))
            data_start = f.tell()
            for idx, t in enumerate(plan.tensors):
                assert f.tell() - data_start == t.offset, t.name
                tasks = t.chunks()
                results = pool.imap(_worker, tasks) if pool else map(_worker, tasks)
                written = 0
                for chunk in results:
                    f.write(chunk)
                    written += len(chunk)
                if written != t.nbytes:
                    raise RuntimeError(f"{t.name}: wrote {written} bytes, expected {t.nbytes}")
                f.write(b"\0" * ((-written) % ALIGNMENT))
                done += written
                log(f"[{idx + 1:4d}/{len(plan.tensors)}] {t.name:40s} {GGML_NAMES[t.qtype]:5s} "
                    f"{str(tuple(reversed(t.shape))):24s} {done / max(1, total) * 100:5.1f}% {time.time() - t0:7.1f}s")
        os.replace(tmp, out_path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    finally:
        if pool:
            pool.terminate()
            pool.join()


def verify_gguf(path: Path) -> tuple[int, int]:
    """Re-reads the header and checks every tensor's byte range; returns (n_tensors, n_kv)."""
    with open(path, "rb") as f:
        m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        p = 0

        def rd(fmt):
            nonlocal p
            v = struct.unpack_from("<" + fmt, m, p)
            p += struct.calcsize("<" + fmt)
            return v

        def rs():
            (n,) = rd("Q")
            nonlocal p
            s = m[p:p + n].decode("utf-8")
            p += n
            return s

        def skip_val(vt):
            if vt == GGUF_STR:
                rs()
            elif vt == GGUF_ARR:
                et, n = rd("IQ")
                for _ in range(n):
                    skip_val(et)
            else:
                rd(_SCALAR_FMT[vt])

        if m[:4] != b"GGUF":
            raise ValueError("bad magic")
        p = 4
        ver, nt, nkv = rd("IQQ")
        if ver != 3:
            raise ValueError(f"version {ver}")
        for _ in range(nkv):
            rs()
            (vt,) = rd("I")
            skip_val(vt)
        infos = []
        for _ in range(nt):
            name = rs()
            (nd,) = rd("I")
            dims = rd("Q" * nd)
            qt, off = rd("IQ")
            infos.append((name, dims, qt, off))
        data = p + (-p) % ALIGNMENT
        for name, dims, qt, off in infos:
            end = data + off + tensor_nbytes(tuple(reversed(dims)), qt)
            if off % ALIGNMENT or end > len(m):
                raise ValueError(f"tensor {name} out of bounds or misaligned")
        return nt, nkv
    finally:
        m.close()


# --------------------------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", help="HF model directory (config.json, tokenizer.json unless dflash2, *.safetensors)")
    ap.add_argument("--outfile", "-o", help="output .gguf (default: <model_dir>/<name>-<outtype>.gguf)")
    ap.add_argument("--outtype", choices=sorted(OUTTYPES), default="bf16",
                    help="weight type; norms, convs, clips, biases, router and loop tensors stay F32")
    ap.add_argument("--arch", choices=("auto", "inkling2_loop", "inkling2", "dflash2"), default="auto",
                    help="auto: dflash2 for a DFlash2DraftModel config, else inkling2_loop when the config loops, "
                         "else inkling2")
    ap.add_argument("--valid-vocab-size", type=int,
                    help="dflash2: the target's unpadded vocab (default: dflash_config.valid_vocab_size)")
    ap.add_argument("--model-name", help="general.name (default: directory name)")
    ap.add_argument("--num-hidden-layers", type=int, help="keep only the first N physical layers")
    ap.add_argument("--core-start", type=int, help="override loop_config.core_start")
    ap.add_argument("--core-end", type=int, help="override loop_config.core_end")
    ap.add_argument("--num-loops", type=int, help="override loop_config.num_passes (1 disables the loop)")
    ap.add_argument("--num-experts", type=int, help="keep only the first N experts (router rows sliced too)")
    ap.add_argument("--num-experts-per-tok", type=int, help="override expert_used_count")
    ap.add_argument("--sliding-window", type=int, help="override attention.sliding_window")
    ap.add_argument("--shortconv-l-cache", type=int, help="override shortconv.l_cache")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1, help="conversion worker processes")
    ap.add_argument("--skip-unknown", action="store_true", help="ignore tensors with no GGUF mapping")
    ap.add_argument("--dry-run", action="store_true", help="print the plan without writing")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    if sys.byteorder != "little":
        log("error: big-endian hosts are not supported")
        return 1
    args = parse_args(argv)
    try:
        plan = build_plan(args)
    except (ValueError, FileNotFoundError, KeyError) as e:
        log(f"error: {e}")
        return 1
    total = sum(t.nbytes for t in plan.tensors)
    if args.dry_run:
        for key, vtype, value, _ in plan.kv:
            shown = f"[{len(value)} items]" if isinstance(value, list) and len(value) > 8 else repr(value)
            if isinstance(value, str) and len(value) > 80:
                shown = repr(value[:77] + "...")
            print(f"KV  {key} = {shown}")
        for t in plan.tensors:
            print(f"T   {t.name:44s} {GGML_NAMES[t.qtype]:5s} {str(tuple(reversed(t.shape))):26s} {t.nbytes:>14,d}")
        print(f"{len(plan.tensors)} tensors, {len(plan.kv)} KV, {total / 2**30:.3f} GiB tensor data (dry run)")
        return 0
    out = Path(args.outfile) if args.outfile else Path(args.model_dir) / f"{Path(args.model_dir).resolve().name}-{args.outtype}.gguf"
    log(f"writing {out}: {len(plan.tensors)} tensors, {len(plan.kv)} KV, {total / 2**30:.3f} GiB")
    write_gguf(plan, out, max(1, args.threads))
    nt, nkv = verify_gguf(out)
    log(f"done: {out} (GGUF v3, {nt} tensors, {nkv} KV)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
