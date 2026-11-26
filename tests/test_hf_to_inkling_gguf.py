"""tools/hf_to_inkling_gguf.py on tiny synthetic Inkling-2 checkpoints (standard library only).

Run: python3 -m unittest -v tests/test_hf_to_inkling_gguf.py

The expected values come from formulas written here from the format definitions (E4M3FN / E2M1 /
UE8M0 bit layouts, llama.cpp conversion/inkling2.py float32 semantics), not from the converter's
lookup tables, so a table or chunk-addressing bug shows up as a value mismatch.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import random
import struct
import sys
import tempfile
import unittest
from pathlib import Path

_TOOL = Path(__file__).resolve().parent.parent / "tools" / "hf_to_inkling_gguf.py"
_spec = importlib.util.spec_from_file_location("hf_to_inkling_gguf", _TOOL)
conv = importlib.util.module_from_spec(_spec)
# Registered before exec so the fork pool's workers resolve pickled conv._worker by module name.
sys.modules["hf_to_inkling_gguf"] = conv
_spec.loader.exec_module(conv)

E, H, FF = 3, 64, 32  # experts, hidden_size, moe_intermediate_size
W13 = "model.language_model.layers.0.mlp.experts.w13_weight"
W2 = "model.language_model.layers.0.mlp.experts.w2_weight"
ROUTER = "model.language_model.layers.0.mlp.gate.weight"
EMBED = "model.language_model.embed_tokens.weight"
G_W13, G_W2, G_ROUTER = "blk.0.ffn_gate_up_exps.weight", "blk.0.ffn_down_exps.weight", "blk.0.ffn_gate_inp.weight"


def f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", v))[0]


def e4m3fn_ref(c: int) -> float:
    sign = -1.0 if c >> 7 else 1.0
    e, m = (c >> 3) & 0xF, c & 7
    if e == 0xF and m == 7:
        return math.nan
    if e == 0:
        return sign * (m / 8) * 2.0 ** -6
    return sign * (1 + m / 8) * 2.0 ** (e - 7)


def e2m1_ref(n: int) -> float:
    sign = -1.0 if n >> 3 else 1.0
    e, m = (n >> 1) & 3, n & 1
    return sign * (m * 0.5 if e == 0 else (1 + m * 0.5) * 2.0 ** (e - 1))


def logical_shape(name: str) -> tuple[int, int]:
    return (2 * FF, H) if name.endswith("w13_weight") else (H, FF)


# --------------------------------------------------------------------------------------------
# Synthetic checkpoints
# --------------------------------------------------------------------------------------------

def _bytes(rng: random.Random, n: int, allowed) -> bytes:
    return bytes(rng.choice(allowed) for _ in range(n))


def mxfp8_tensors(rng: random.Random) -> dict:
    t = {}
    finite = [c for c in range(256) if c not in (0x7F, 0xFF)]
    for name in (W13, W2):
        rows, cols = logical_shape(name)
        w = bytearray(_bytes(rng, E * rows * cols, finite))
        w[:4] = bytes([0x00, 0x80, 0x01, 0x7E])  # +0, -0, smallest subnormal, 448
        t[name] = ("F8_E4M3", (E, rows, cols), bytes(w))
        t[name + "_scale"] = ("U8", (E, rows, cols // 32), _bytes(rng, E * rows * cols // 32, range(118, 133)))
    return t


def nvfp4_tensors(rng: random.Random) -> dict:
    t = {}
    finite = [c for c in range(256) if (c & 0x7F) != 0x7F]
    for name, amax in ((W13, (1.1, 0.0, 2.75)), (W2, (0.3, 5.5, 1e-3))):
        rows, cols = logical_shape(name)
        w = bytearray(_bytes(rng, E * rows * cols // 2, range(256)))
        w[:2] = bytes([0x80, 0x1F])  # (0.0, -0.0), (-6.0, 0.5): low nibble is the even column
        t[name] = ("U8", (E, rows, cols // 2), bytes(w))
        s = bytearray(_bytes(rng, E * rows * cols // 16, finite))
        s[:2] = bytes([0x01, 0xB8])  # an E4M3FN subnormal and a negative scale
        t[name + "_scale"] = ("F8_E4M3", (E, rows, cols // 16), bytes(s))
        t[name + "_amax"] = ("F32", (E,), struct.pack(f"<{E}f", *amax))
        t[name + "_outer_scale_denominator"] = ("F32", (1,), struct.pack("<f", 6.0 * 448.0 / 3))
    return t


def bf16_tensors(rng: random.Random) -> dict:
    t = {}
    for name in (W13, W2):
        rows, cols = logical_shape(name)
        # finite values only: a NaN payload would not survive the float round trip of the reference
        vals = [struct.pack("<f", rng.uniform(-4, 4))[2:] for _ in range(E * rows * cols)]
        t[name] = ("BF16", (E, rows, cols), b"".join(vals))
    return t


def base_tensors(rng: random.Random) -> dict:
    return {
        ROUTER: ("F32", (E, H), struct.pack(f"<{E * H}f", *(rng.uniform(-1, 1) for _ in range(E * H)))),
        EMBED: ("BF16", (4, H), bytes(rng.randrange(0x30, 0x40) if i % 2 else rng.randrange(256) for i in range(4 * H * 2))),
    }


def quant_config(scheme: str) -> dict:
    group = {"tensors": [W13, W2], "weight_transform": scheme,
             "weight_block_shape": [1, 16] if scheme == "nvfp4_nearest" else [1, 32]}
    if scheme == "nvfp4_nearest":
        group["weight_scale_format"] = "amax_denominator"
    return {"model": {"parameter_groups": [group]}}


def write_safetensors(path: Path, tensors: dict) -> None:
    header, blobs, off = {}, [], 0
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(data)]}
        blobs.append(data)
        off += len(data)
    hj = json.dumps(header).encode()
    hj += b" " * (-len(hj) % 8)
    path.write_bytes(struct.pack("<Q", len(hj)) + hj + b"".join(blobs))


def write_checkpoint(d: Path, tensors: dict, quant: dict | None, layout: str = "inkling2_loop") -> None:
    cfg = {
        "model_type": layout, "hidden_size": H, "moe_intermediate_size": FF, "n_routed_experts": E,
        "num_experts_per_tok": 2, "num_hidden_layers": 2, "head_dim": 16, "num_attention_heads": 4,
        "num_key_value_heads": 2, "layer_types": ["hybrid", "hybrid_sliding"], "vocab_size": 4,
        "unpadded_vocab_size": 4, "eos_token_id": 3,
        "loop_config": {"core_start": 0, "core_end": 1, "num_passes": 2, "gate_rank": 8},
    }
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "tokenizer.json").write_text(json.dumps({"model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "c": 2, "d": 3}, "merges": []}}))
    if quant is not None:
        (d / "hf_quant_config.json").write_text(json.dumps(quant))
    write_safetensors(d / "model.safetensors", tensors)


# --------------------------------------------------------------------------------------------
# Reference dequantization (inkling2.py float32 semantics) and GGUF reading
# --------------------------------------------------------------------------------------------

def ref_logical(scheme: str, tensors: dict, name: str) -> list[float]:
    """Dequantized [E, rows, cols] as row-major float32-valued Python floats."""
    rows, cols = logical_shape(name)
    _, _, w = tensors[name]
    _, _, s = tensors[name + "_scale"]
    out = []
    if scheme == "mxfp8_nearest":
        for i in range(E * rows * cols):
            out.append(f32(e4m3fn_ref(w[i]) * 2.0 ** (s[i // 32] - 127)))
        return out
    amax = struct.unpack(f"<{E}f", tensors[name + "_amax"][2])
    (denom,) = struct.unpack("<f", tensors[name + "_outer_scale_denominator"][2])
    for i in range(E * rows * cols):
        b = w[i // 2]
        nib = b >> 4 if i % 2 else b & 0xF
        outer = f32(amax[i // (rows * cols)] / denom)
        out.append(f32(f32(e2m1_ref(nib) * e4m3fn_ref(s[i // 16])) * outer))
    return out


def ref_bf16_logical(tensors: dict, name: str) -> list[float]:
    raw = tensors[name][2]
    return [struct.unpack("<f", b"\0\0" + raw[i:i + 2])[0] for i in range(0, len(raw), 2)]


def expected_rows(vals: list[float], name: str, n_expert: int) -> list[float]:
    """GGUF order: first n_expert experts; w13 gate rows (even) then up rows (odd) per expert."""
    rows, cols = logical_shape(name)
    out = []
    for e in range(n_expert):
        order = [2 * r + h for h in (0, 1) for r in range(rows // 2)] if name == W13 else range(rows)
        for r in order:
            base = (e * rows + r) * cols
            out.extend(vals[base:base + cols])
    return out


class GGUF:
    def __init__(self, path: Path):
        self.b = path.read_bytes()
        self.p = 0
        assert self.b[:4] == b"GGUF"
        self.p = 4
        ver, nt, nkv = self.rd("<IQQ")
        assert ver == 3
        self.kv = {}
        for _ in range(nkv):
            key = self.rs()
            (vt,) = self.rd("<I")
            self.kv[key] = self.val(vt)
        infos = []
        for _ in range(nt):
            name = self.rs()
            (nd,) = self.rd("<I")
            dims = self.rd(f"<{nd}Q")
            qt, off = self.rd("<IQ")
            infos.append((name, dims, qt, off))
        data = self.p + (-self.p) % 32
        self.tensors = {}
        for name, dims, qt, off in infos:
            n = math.prod(dims)
            size = {0: 4 * n, 1: 2 * n, 30: 2 * n, 8: n // 32 * 34}[qt]
            self.tensors[name] = (dims, qt, self.b[data + off:data + off + size])

    def rd(self, fmt):
        v = struct.unpack_from(fmt, self.b, self.p)
        self.p += struct.calcsize(fmt)
        return v

    def rs(self):
        (n,) = self.rd("<Q")
        s = self.b[self.p:self.p + n].decode()
        self.p += n
        return s

    def val(self, vt):
        if vt == 8:
            return self.rs()
        if vt == 9:
            et, n = self.rd("<IQ")
            return [self.val(et) for _ in range(n)]
        fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[vt]
        return self.rd("<" + fmt)[0]


def bf16_rne(v: float) -> int:
    (u,) = struct.unpack("<I", struct.pack("<f", v))
    lsb = (u >> 16) & 1
    return (u + 0x7FFF + lsb) >> 16 & 0xFFFF


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        # Small chunks so every tensor spans several worker tasks (w13 halves split mid-way).
        self._chunk = conv.CHUNK_ELEMS
        conv.CHUNK_ELEMS = 128

    def tearDown(self):
        conv.CHUNK_ELEMS = self._chunk
        self._tmp.cleanup()

    def run_tool(self, *argv: str) -> int:
        with contextlib.redirect_stderr(io.StringIO()):
            return conv.main([str(self.dir), *argv])

    def convert(self, *argv: str) -> GGUF:
        out = self.dir / "out.gguf"
        self.assertEqual(self.run_tool("-o", str(out), *argv), 0)
        return GGUF(out)

    def plan(self, *argv: str):
        with contextlib.redirect_stderr(io.StringIO()):
            return conv.build_plan(conv.parse_args([str(self.dir), *argv]))

    def assert_values(self, g: GGUF, gname: str, expected: list[float], rows_cols: tuple[int, int], n_expert: int):
        dims, qt, data = g.tensors[gname]
        rows, cols = rows_cols
        self.assertEqual(dims, (cols, rows, n_expert))
        self.assertEqual(len(expected), cols * rows * n_expert)
        self.assert_data(gname, qt, data, expected)

    def assert_data(self, gname: str, qt: int, data: bytes, expected: list[float]):
        if qt == 0:
            self.assertEqual(data, struct.pack(f"<{len(expected)}f", *expected))
        elif qt == 1:
            self.assertEqual(data, struct.pack(f"<{len(expected)}e", *expected))
        elif qt == 30:
            self.assertEqual(data, struct.pack(f"<{len(expected)}H", *map(bf16_rne, expected)))
        elif qt == 8:
            for bi in range(len(expected) // 32):
                blk = expected[bi * 32:(bi + 1) * 32]
                d, *q = struct.unpack_from("<e32b", data, bi * 34)
                d32 = f32(max(abs(x) for x in blk) / 127)
                self.assertEqual(d, struct.unpack("<e", struct.pack("<e", d32))[0])
                for x, qi in zip(blk, q):
                    # q is rounded against the float32 d; only the stored d is rounded to fp16
                    self.assertLessEqual(abs(qi * d32 - x), d32 * (0.5 + 1e-6), (gname, bi))
                    self.assertLessEqual(abs(qi), 127)
        else:
            self.fail(f"unexpected type {qt}")


class MXFP8Test(Base):
    scheme = "mxfp8_nearest"
    make = staticmethod(mxfp8_tensors)

    def _ckpt(self, layout="inkling2_loop", **mut):
        t = base_tensors(random.Random(1))
        t.update(self.make(random.Random(2)))
        t.update(mut)
        write_checkpoint(self.dir, t, quant_config(self.scheme), layout)
        return t

    def _check(self, t, g, n_expert):
        for name, gname in ((W13, G_W13), (W2, G_W2)):
            exp = expected_rows(ref_logical(self.scheme, t, name), name, n_expert)
            self.assert_values(g, gname, exp, logical_shape(name), n_expert)

    def test_outtypes_layouts_threads(self):
        outtypes = ("f32", "f16", "bf16", "q8_0") if self.scheme == "mxfp8_nearest" else ("f32", "q8_0")
        for layout, arch, gguf_arch in (("inkling2_loop", "auto", "inkling2_loop"), ("inkling2", "inkling2", "inkling2")):
            t = self._ckpt(layout)
            for outtype in outtypes:
                for threads in ("1", "2"):
                    with self.subTest(layout=layout, outtype=outtype, threads=threads):
                        g = self.convert("--arch", arch, "--outtype", outtype, "--threads", threads)
                        self.assertEqual(g.kv["general.architecture"], gguf_arch)
                        self.assertEqual(g.kv[f"{gguf_arch}.expert_count"], E)
                        if layout == "inkling2":
                            self.assertEqual(g.kv["inkling2.num_loops"], 2)  # Unsloth layout
                        self._check(t, g, E)
                        want = {"f32": 0, "f16": 1, "bf16": 30, "q8_0": 8}[outtype]
                        self.assertEqual(g.tensors[G_W13][1], want)
                        self.assertEqual(g.tensors[G_W2][1], want)

    def test_num_experts_slicing(self):
        t = self._ckpt()
        for threads in ("1", "2"):
            with self.subTest(threads=threads):
                g = self.convert("--outtype", "f32", "--num-experts", "2", "--threads", threads)
                self.assertEqual(g.kv["inkling2_loop.expert_count"], 2)
                self._check(t, g, 2)
                router = struct.unpack(f"<{E * H}f", t[ROUTER][2])[:2 * H]
                self.assertEqual(g.tensors[G_ROUTER][2], struct.pack(f"<{2 * H}f", *router))

    def test_reference_spot_values(self):
        t = self._ckpt()
        g = self.convert("--outtype", "f32", "--threads", "1")
        first = struct.unpack_from("<4f", g.tensors[G_W13][2])
        s0 = 2.0 ** (t[W13 + "_scale"][2][0] - 127)
        if self.scheme == "mxfp8_nearest":
            # bytes 0x00 0x80 0x01 0x7E: +0, -0, 2^-9, 448 (rows 0 and its gate output row 0 coincide)
            self.assertEqual(struct.pack("<4f", *first), struct.pack("<4f", 0.0, -0.0, 2.0 ** -9 * s0, 448 * s0))
        else:
            # byte 0x80 -> (0.0, -0.0), byte 0x1F -> (-6.0, 0.5); scale 0x01 = 2^-9; outer = f32(f32(1.1)/896)
            outer = f32(f32(1.1) / f32(6.0 * 448.0 / 3))
            want = (0.0, -0.0, f32(f32(-6.0 * 2.0 ** -9) * outer), f32(f32(0.5 * 2.0 ** -9) * outer))
            self.assertEqual(struct.pack("<4f", *first), struct.pack("<4f", *want))


class NVFP4Test(MXFP8Test):
    scheme = "nvfp4_nearest"
    make = staticmethod(nvfp4_tensors)

    def test_zero_amax_keeps_signed_zeros(self):
        t = self._ckpt()
        g = self.convert("--outtype", "f32", "--threads", "1")
        rows, cols = logical_shape(W13)
        n = rows * cols
        got = g.tensors[G_W13][2][4 * n:8 * n]  # expert 1 has amax 0
        exp = expected_rows(ref_logical(self.scheme, t, W13), W13, E)[n:2 * n]
        self.assertTrue(all(v == 0 for v in exp))
        self.assertIn(struct.pack("<f", -0.0), [got[i:i + 4] for i in range(0, len(got), 4)])
        self.assertEqual(got, struct.pack(f"<{n}f", *exp))


class BF16RegressionTest(Base):
    def test_bf16_experts_and_slicing(self):
        t = base_tensors(random.Random(1))
        t.update(bf16_tensors(random.Random(3)))
        write_checkpoint(self.dir, t, None)
        for n_expert in (E, 2):
            for threads in ("1", "2"):
                with self.subTest(n_expert=n_expert, threads=threads):
                    g = self.convert("--outtype", "f32", "--num-experts", str(n_expert), "--threads", threads)
                    for name, gname in ((W13, G_W13), (W2, G_W2)):
                        exp = expected_rows(ref_bf16_logical(t, name), name, n_expert)
                        self.assert_values(g, gname, exp, logical_shape(name), n_expert)


class ValidationTest(Base):
    def _write(self, scheme: str, quant="default", drop=(), **mut):
        t = base_tensors(random.Random(1))
        t.update((mxfp8_tensors if scheme == "mxfp8_nearest" else nvfp4_tensors)(random.Random(2)))
        for k in drop:
            del t[k]
        t.update(mut)
        write_checkpoint(self.dir, t, quant_config(scheme) if quant == "default" else quant)
        return t

    def assert_plan_error(self, pattern: str):
        with self.assertRaisesRegex(ValueError, pattern):
            self.plan()
        self.assertEqual(self.run_tool("--dry-run"), 1)

    def assert_convert_error(self, pattern: str):
        for threads in ("1", "2"):
            with self.subTest(threads=threads), self.assertRaisesRegex(ValueError, pattern):
                self.run_tool("-o", str(self.dir / "bad.gguf"), "--threads", threads, "--outtype", "f32")
            self.assertFalse((self.dir / "bad.gguf").exists())
            self.assertFalse((self.dir / "bad.gguf.part").exists())

    def test_missing_companion(self):
        self._write("mxfp8_nearest", drop=[W2 + "_scale"])
        self.assert_plan_error(r"w2_weight: missing companion .*w2_weight_scale")
        self._write("nvfp4_nearest", drop=[W13 + "_outer_scale_denominator"])
        self.assert_plan_error(r"missing companion .*w13_weight_outer_scale_denominator")

    def test_mxfp8_extra_amax(self):
        self._write("mxfp8_nearest", **{W13 + "_amax": ("F32", (E,), struct.pack(f"<{E}f", 1, 1, 1))})
        self.assert_plan_error("MXFP8 must not have amax")

    def test_mxfp8_nan_weight(self):
        t = mxfp8_tensors(random.Random(2))
        w = bytearray(t[W2][2])
        w[E * H * FF - 1] = 0xFF  # last element of the last expert
        self._write("mxfp8_nearest", **{W2: ("F8_E4M3", t[W2][1], bytes(w))})
        self.assert_convert_error(r"w2_weight expert 2: E4M3FN NaN")

    def test_mxfp8_ue8m0_255(self):
        t = mxfp8_tensors(random.Random(2))
        s = bytearray(t[W13 + "_scale"][2])
        s[-1] = 255
        self._write("mxfp8_nearest", **{W13 + "_scale": ("U8", t[W13 + "_scale"][1], bytes(s))})
        self.assert_convert_error(r"w13_weight_scale expert 2: UE8M0 byte 255 is NaN")

    def test_mxfp8_overflow(self):
        t = mxfp8_tensors(random.Random(2))
        s = bytearray(t[W2 + "_scale"][2])
        s[0] = 254  # 2^127 times any normal E4M3 weight overflows float32
        self._write("mxfp8_nearest", **{W2 + "_scale": ("U8", t[W2 + "_scale"][1], bytes(s))})
        self.assert_convert_error(r"w2_weight expert 0: non-finite dequantized weight")

    def test_nvfp4_nan_scale(self):
        t = nvfp4_tensors(random.Random(2))
        s = bytearray(t[W2 + "_scale"][2])
        s[-1] = 0x7F
        self._write("nvfp4_nearest", **{W2 + "_scale": ("F8_E4M3", t[W2 + "_scale"][1], bytes(s))})
        self.assert_convert_error(r"w2_weight_scale expert 2: E4M3FN NaN")

    def test_nvfp4_negative_amax(self):
        self._write("nvfp4_nearest", **{W13 + "_amax": ("F32", (E,), struct.pack(f"<{E}f", 1.0, -1.0, 1.0))})
        self.assert_convert_error(r"w13_weight_amax expert 1: expected finite nonnegative")

    def test_nvfp4_nan_amax(self):
        self._write("nvfp4_nearest", **{W2 + "_amax": ("F32", (E,), struct.pack(f"<{E}f", 1.0, math.nan, 1.0))})
        self.assert_convert_error(r"w2_weight_amax expert 1: expected finite nonnegative")

    def test_nvfp4_zero_denominator(self):
        self._write("nvfp4_nearest", **{W2 + "_outer_scale_denominator": ("F32", (1,), struct.pack("<f", 0.0))})
        self.assert_convert_error(r"w2_weight_outer_scale_denominator expert 0: expected finite positive")

    def test_num_experts_skips_bad_trailing_expert(self):
        # --num-experts never reads the sliced-off experts, as in inkling2.py's chunk list.
        self._write("nvfp4_nearest", **{W13 + "_amax": ("F32", (E,), struct.pack(f"<{E}f", 1.0, 1.0, -1.0))})
        self.assertEqual(self.run_tool("-o", str(self.dir / "ok.gguf"), "--num-experts", "2", "--threads", "1"), 0)

    def test_invalid_packed_shape(self):
        t = mxfp8_tensors(random.Random(2))
        self._write("mxfp8_nearest", **{W13: ("F8_E4M3", (E, 2 * FF, H // 2), t[W13][2][:E * 2 * FF * H // 2])})
        self.assert_plan_error(r"w13_weight: invalid packed shape \(3, 64, 32\) for logical shape \(3, 64, 64\)")
        t = nvfp4_tensors(random.Random(2))
        self._write("nvfp4_nearest", **{W2: ("U8", (E, H, FF), t[W2][2] * 2)})
        self.assert_plan_error(r"w2_weight: invalid packed shape")

    def test_invalid_scale_shape(self):
        self._write("mxfp8_nearest", **{W13 + "_scale": ("U8", (E, 2 * FF, 4), bytes(E * 2 * FF * 4))})
        self.assert_plan_error(r"w13_weight_scale: unsupported stored block shape \(1, 16\)")
        self._write("nvfp4_nearest", **{W2 + "_scale": ("F8_E4M3", (E, H, 3), bytes(E * H * 3))})
        self.assert_plan_error(r"w2_weight_scale: shape \(3, 64, 3\) does not divide")

    def test_invalid_companion_dtype_or_shape(self):
        self._write("nvfp4_nearest", **{W13 + "_amax": ("F32", (1,), struct.pack("<f", 1.0))})
        self.assert_plan_error(r"w13_weight_amax: expected F32 \(3,\)")
        t = mxfp8_tensors(random.Random(2))
        self._write("mxfp8_nearest", **{W2 + "_scale": ("F8_E4M3",) + t[W2 + "_scale"][1:]})
        self.assert_plan_error(r"expected F8_E4M3 weights and U8 scales, got F8_E4M3 and F8_E4M3")

    def test_orphan_companion(self):
        t = base_tensors(random.Random(1))
        t.update(bf16_tensors(random.Random(3)))
        t["model.layers.1.mlp.experts.w2_weight_scale"] = ("U8", (E, H, 1), bytes(E * H))
        write_checkpoint(self.dir, t, None)
        self.assert_plan_error(r"unexpected packed tensor or orphan companion")

    def test_bf16_with_companion(self):
        t = base_tensors(random.Random(1))
        t.update(bf16_tensors(random.Random(3)))
        t[W13 + "_scale"] = ("U8", (E, 2 * FF, 2), bytes(E * 2 * FF * 2))
        write_checkpoint(self.dir, t, None)
        self.assert_plan_error(r"floating-point .*w13_weight has packed quantization companions")

    def test_unexpected_packed_tensor(self):
        t = base_tensors(random.Random(1))
        t["model.layers.0.self_attn.q_proj.weight"] = ("F8_E4M3", (H, H), bytes(H * H))
        write_checkpoint(self.dir, t, None)
        self.assert_plan_error(r"q_proj.weight: unexpected packed tensor")

    def test_missing_scheme(self):
        self._write("mxfp8_nearest", quant=None)
        self.assert_plan_error(r"missing or unsupported hf_quant_config.json scheme None")
        q = quant_config("mxfp8_nearest")
        q["model"]["parameter_groups"][0]["tensors"] = [W13]
        self._write("mxfp8_nearest", quant=q)
        self.assert_plan_error(r"w2_weight: missing or unsupported")
        q = quant_config("nvfp4_nearest")
        del q["model"]["parameter_groups"][0]["weight_scale_format"]
        self._write("nvfp4_nearest", quant=q)
        self.assert_plan_error(r"expected NVFP4 amax_denominator scale format")

    def test_duplicate_scheme(self):
        q = quant_config("mxfp8_nearest")
        # the second spelling normalizes to the same tensor
        q["model"]["parameter_groups"].append(dict(q["model"]["parameter_groups"][0], tensors=[W2.replace("language_model.", "")]))
        self._write("mxfp8_nearest", quant=q)
        self.assert_plan_error(r"duplicate hf_quant_config.json scheme for model.layers.0.mlp.experts.w2_weight")

    def test_block_shape_mismatch_warns(self):
        q = quant_config("mxfp8_nearest")
        q["model"]["parameter_groups"][0]["weight_block_shape"] = [1, 16]
        self._write("mxfp8_nearest", quant=q)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            conv.build_plan(conv.parse_args([str(self.dir)]))
        self.assertIn("weight_block_shape [1, 16] conflicts", err.getvalue())


# --------------------------------------------------------------------------------------------
# DFlash2 draft
# --------------------------------------------------------------------------------------------

DF_L, DF_NH, DF_NKV, DF_HD, DF_FF, DF_GS, DF_R, DF_V = 2, 4, 2, 16, 96, 16, 32, 8
DF_TARGETS = [1, 3]
DF_LAYER = {  # HF suffix -> (GGUF suffix, row-major shape, expected type per outtype)
    "input_layernorm.weight": ("attn_norm.weight", (H,), "f32"),
    "post_attention_layernorm.weight": ("ffn_norm.weight", (H,), "f32"),
    "self_attn.q_norm.weight": ("attn_q_norm.weight", (DF_HD,), "f32"),
    "self_attn.k_norm.weight": ("attn_k_norm.weight", (DF_HD,), "f32"),
    "self_attn.q_proj.weight": ("attn_q.weight", (DF_NH * DF_HD, H), "linear"),
    "self_attn.k_proj.weight": ("attn_k.weight", (DF_NKV * DF_HD, H), "linear"),
    "self_attn.v_proj.weight": ("attn_v.weight", (DF_NKV * DF_HD, H), "linear"),
    "self_attn.o_proj.weight": ("attn_output.weight", (H, DF_NH * DF_HD), "linear"),
    "mlp.gate_proj.weight": ("ffn_gate.weight", (DF_FF, H), "linear"),
    "mlp.up_proj.weight": ("ffn_up.weight", (DF_FF, H), "linear"),
    "mlp.down_proj.weight": ("ffn_down.weight", (H, DF_FF), "linear"),
    "attention_conv.base_kernel": ("attn_conv.base_kernel", (2, 2, H), "f32"),
    "attention_conv.kernel_projection.weight": ("attn_conv.kernel_proj.weight", (2 * 2 * H // DF_GS, H), "linear"),
    "mlp_conv.base_kernel": ("mlp_conv.base_kernel", (2, 2, H), "f32"),
    "mlp_conv.kernel_projection.weight": ("mlp_conv.kernel_proj.weight", (2 * 2 * H // DF_GS, H), "linear"),
}
DF_GLOBAL = {
    "fc.weight": ("fc.weight", (H, len(DF_TARGETS) * H), "linear"),
    "hidden_norm.weight": ("hidden_norm.weight", (H,), "f32"),
    "norm.weight": ("output_norm.weight", (H,), "f32"),
    "candidate_selector.hidden_projection.weight": ("selector.hidden_proj.weight", (DF_R, H), "linear"),
    "candidate_selector.predecessor_codebook": ("selector.pred_codebook", (DF_V, DF_R), "codebook"),
    "candidate_selector.successor_codebook": ("selector.succ_codebook", (DF_V, DF_R), "codebook"),
}
# kind -> GGML type for each --outtype (written from the schema, not from the converter's policy)
DF_TYPES = {"q8_0": {"f32": 0, "linear": 8, "codebook": 1}, "f16": {"f32": 0, "linear": 1, "codebook": 1},
            "bf16": {"f32": 0, "linear": 30, "codebook": 30}, "f32": {"f32": 0, "linear": 0, "codebook": 0}}


def dflash2_mapping() -> dict:
    m = dict(DF_GLOBAL)
    for i in range(DF_L):
        m.update({f"layers.{i}.{k}": (f"blk.{i}.{g}", s, kind) for k, (g, s, kind) in DF_LAYER.items()})
    return m


def dflash2_config(**dflash) -> dict:
    dc = {"block_size": 8, "conv_group_size": DF_GS, "conv_kernel_size": 2, "final_logit_softcapping": 30.0,
          "mask_token_id": 6, "selector_rank": DF_R, "selector_softcap_mode": "after_correction",
          "selector_top_k": 4, "target_layer_ids": DF_TARGETS, "valid_vocab_size": 7}
    dc.update(dflash)
    return {"architectures": ["DFlash2DraftModel"], "dflash_config": {k: v for k, v in dc.items() if v is not None},
            "head_dim": DF_HD, "hidden_size": H, "intermediate_size": DF_FF, "layer_types": ["sliding_attention"] * DF_L,
            "model_type": "qwen3", "num_attention_heads": DF_NH, "num_hidden_layers": DF_L, "num_key_value_heads": DF_NKV,
            "rms_norm_eps": 1e-6, "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "sliding_window": 2048, "use_sliding_window": True, "vocab_size": DF_V}


class DFlash2Test(Base):
    def _ckpt(self, extra=None, drop=(), **dflash):
        rng = random.Random(7)
        t = {}
        for name, (_, shape, _) in dflash2_mapping().items():
            n = math.prod(shape)
            # BF16 sources: F32/BF16 outputs must keep them bit for bit
            t[name] = ("BF16", shape, b"".join(struct.pack("<f", rng.uniform(-4, 4))[2:] for _ in range(n)))
        for k in drop:
            del t[k]
        t.update(extra or {})
        (self.dir / "config.json").write_text(json.dumps(dflash2_config(**dflash)))
        write_safetensors(self.dir / "model.safetensors", t)
        return t

    def check(self, g: GGUF, t: dict, outtype: str):
        mapping = dflash2_mapping()
        self.assertEqual(set(g.tensors), {gn for gn, _, _ in mapping.values()})
        for hf, (gname, shape, kind) in mapping.items():
            dims, qt, data = g.tensors[gname]
            self.assertEqual(dims, tuple(reversed(shape)), gname)
            self.assertEqual(qt, DF_TYPES[outtype][kind], gname)
            self.assert_data(gname, qt, data, ref_bf16_logical(t, hf))

    def test_q8_0_and_f32_auto_and_explicit(self):
        t = self._ckpt()
        self.assertFalse((self.dir / "tokenizer.json").exists())
        for outtype in ("q8_0", "f32"):
            for arch in ((), ("--arch", "dflash2")):
                for threads in ("1", "2"):
                    with self.subTest(outtype=outtype, arch=arch, threads=threads):
                        g = self.convert("--outtype", outtype, "--threads", threads, *arch)
                        self.check(g, t, outtype)
                        self.assertEqual(g.kv["general.file_type"], {"q8_0": 7, "f32": 0}[outtype])
                        self.assertEqual("general.quantization_version" in g.kv, outtype == "q8_0")

    def test_f16_bf16(self):
        t = self._ckpt()
        for outtype in ("f16", "bf16"):
            with self.subTest(outtype=outtype):
                self.check(self.convert("--outtype", outtype), t, outtype)

    def test_metadata(self):
        self._ckpt()
        g = self.convert("--outtype", "q8_0", "--model-name", "tiny-dflash2")
        self.assertEqual({k: v for k, v in g.kv.items() if k.startswith("dflash2.")}, {
            "dflash2.block_count": DF_L, "dflash2.embedding_length": H, "dflash2.feed_forward_length": DF_FF,
            "dflash2.attention.head_count": DF_NH, "dflash2.attention.head_count_kv": DF_NKV,
            "dflash2.attention.key_length": DF_HD, "dflash2.attention.sliding_window": 2048,
            "dflash2.attention.layer_norm_rms_epsilon": f32(1e-6), "dflash2.rope.freq_base": 10000.0,
            "dflash2.block_size": 8, "dflash2.mask_token_id": 6, "dflash2.conv_group_size": DF_GS,
            "dflash2.conv_kernel_size": 2, "dflash2.target_layer_ids": DF_TARGETS,
            "dflash2.selector.num_candidates": 4, "dflash2.selector.rank": DF_R, "dflash2.selector.softcap": 30.0,
            "dflash2.valid_vocab_size": 7,
        })
        self.assertEqual(g.kv["general.architecture"], "dflash2")
        self.assertEqual(g.kv["general.name"], "tiny-dflash2")
        self.assertFalse([k for k in g.kv if k.startswith("tokenizer.")])
        # GGUF value types: u32 scalars and array, f32 floats
        types = {}
        b = g.b
        p = 24
        for _ in range(len(g.kv)):
            (n,) = struct.unpack_from("<Q", b, p)
            key = b[p + 8:p + 8 + n].decode()
            (vt,) = struct.unpack_from("<I", b, p + 8 + n)
            types[key] = vt if vt != 9 else (9, struct.unpack_from("<I", b, p + 12 + n)[0])
            g.p = p + 12 + n
            g.val(vt)
            p = g.p
        for k, vt in types.items():
            if k.startswith("dflash2."):
                want = 6 if k.endswith(("epsilon", "freq_base", "softcap")) else (9, 4) if k.endswith("layer_ids") else 4
                self.assertEqual(vt, want, k)

    def test_valid_vocab_size_flag(self):
        self._ckpt(valid_vocab_size=None)
        with self.assertRaisesRegex(ValueError, r"pass --valid-vocab-size"):
            self.plan()
        g = self.convert("--outtype", "f32", "--valid-vocab-size", "5")
        self.assertEqual(g.kv["dflash2.valid_vocab_size"], 5)

    def test_errors(self):
        bf16 = lambda shape: ("BF16", shape, bytes(2 * math.prod(shape)))
        cases = [
            (dict(extra={"layers.0.self_attn.extra.weight": bf16((H,))}), r"(?s)unmapped tensors.*layers.0.self_attn.extra"),
            (dict(extra={"layers.2.input_layernorm.weight": bf16((H,))}), r"(?s)unmapped tensors.*layers.2.input_layernorm"),
            (dict(drop=["layers.1.mlp_conv.base_kernel"]), r"1 tensor\(s\) missing.*layers.1.mlp_conv.base_kernel"),
            (dict(extra={"fc.weight": bf16((H, 3 * H))}), r"fc.weight: expected shape \[64, 128\], got \[64, 192\]"),
            (dict(extra={"layers.0.attention_conv.base_kernel": bf16((2, 2, H // 2))}), r"base_kernel: expected shape"),
            (dict(extra={"layers.0.mlp_conv.kernel_projection.weight": bf16((2 * H // DF_GS, H))}),
             r"kernel_projection.weight: expected shape"),
            (dict(extra={"norm.weight": ("F8_E4M3", (H,), bytes(H))}), r"norm.weight: unsupported dtype F8_E4M3"),
            (dict(selector_softcap_mode="before_correction"), r"selector_softcap_mode 'before_correction'"),
            (dict(selector_rank=None), r"dflash_config has no selector_rank"),
        ]
        for kw, pattern in cases:
            with self.subTest(pattern=pattern):
                self._ckpt(**kw)
                with self.assertRaisesRegex(ValueError, pattern):
                    self.plan()
                self.assertEqual(self.run_tool("--dry-run"), 1)
        self._ckpt(extra={"layers.0.self_attn.extra.weight": bf16((H,))})
        self.assertEqual(len(self.plan("--skip-unknown").tensors), len(dflash2_mapping()))
        self._ckpt()
        with self.assertRaisesRegex(ValueError, r"--num-hidden-layers do not apply"):
            self.plan("--num-hidden-layers", "1")


if __name__ == "__main__":
    unittest.main()
