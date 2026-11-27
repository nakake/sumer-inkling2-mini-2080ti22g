"""tools/requant_nvfp4.py: NVFP4 codec, CPU dequantizers, GGUF rewrite, and real-file checks.

Run: uv run --with numpy --with pytest pytest -v tests/test_requant_nvfp4.py
 (or: uv run --with numpy python -m unittest -v tests/test_requant_nvfp4.py)

The references here are literal scalar transcriptions of ggml-quants.c dequantize_row_* and of the
engine's CUDA NVFP4 decode (gemm_prefill.cu k_dequant_generic_to_f16, common.cuh ue4m3_half_to_f32),
so an indexing slip in the vectorized code shows up as a value mismatch.

Real-GGUF tests skip when INKLING_TEST_MODEL_DIR (default: ~/models/Inkling-2-Mini) is absent. The full 17.6 GB rewrite of
the Q4_K_XL model writes ~15.6 GB under a TemporaryDirectory and runs only with INKLING_REQUANT_FULL=1.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import math
import os
import random
import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_TOOL = Path(__file__).resolve().parent.parent / "tools" / "requant_nvfp4.py"
_spec = importlib.util.spec_from_file_location("requant_nvfp4", _TOOL)
rq = importlib.util.module_from_spec(_spec)
sys.modules["requant_nvfp4"] = rq  # worker processes unpickle rq._convert_chunk by module name
_spec.loader.exec_module(rq)

MODELS = Path(os.environ.get("INKLING_TEST_MODEL_DIR", str(Path.home() / "models" / "Inkling-2-Mini")))
MAIN_GGUF = MODELS / "Inkling-2-Mini-UD-Q4_K_XL.gguf"
DFLASH2_GGUF = MODELS / "dflash2-Inkling-2-Mini-Q8_0.gguf"


def f16_bits(v: float) -> bytes:
    return struct.pack("<e", v)


def f16(b: bytes, off: int = 0) -> float:
    return struct.unpack_from("<e", b, off)[0]


def ue4m3_half_cuda(x: int) -> float:
    """common.cuh ue4m3_half_to_f32, bit for bit."""
    e, m = (x >> 3) & 0xF, x & 7
    if e == 0:
        v = float(np.float32(m) * np.float32(0.0009765625))
    else:
        v = struct.unpack("<f", struct.pack("<I", ((e + 119) << 23) | (m << 20)))[0]
    v = -v if x & 0x80 else v
    return 0.0 if (x & 0x7F) == 0x7F else v


KV_FP4 = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]


def nvfp4_ref(raw: bytes) -> list[float]:
    """gemm_prefill.cu k_dequant_generic_to_f16 (NVFP4 branch), per element."""
    out = []
    for blk in range(len(raw) // 36):
        b = raw[blk * 36:(blk + 1) * 36]
        for in_blk in range(64):
            sub, p = in_blk >> 4, in_blk & 15
            byte_idx = sub * 8 + (p & 3) + (4 if p & 4 else 0)
            q = b[4 + byte_idx]
            nib = (q >> 4) if p >= 8 else (q & 0xF)
            out.append(ue4m3_half_cuda(b[sub]) * KV_FP4[nib])
    return out


def q8_0_ref(raw: bytes) -> list[float]:
    out = []
    for i in range(0, len(raw), 34):
        d = f16(raw, i)
        out += [d * struct.unpack_from("<b", raw, i + 2 + j)[0] for j in range(32)]
    return out


def get_scale_min_k4(j: int, q: bytes) -> tuple[int, int]:
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)


def q4_k_ref(raw: bytes) -> list[float]:
    out = []
    for i in range(0, len(raw), 144):
        d, dmin = f16(raw, i), f16(raw, i + 2)
        scales, q = raw[i + 4:i + 16], raw[i + 16:i + 144]
        is_, qo = 0, 0
        for _ in range(0, 256, 64):
            sc, m = get_scale_min_k4(is_, scales)
            d1, m1 = d * sc, dmin * m
            sc, m = get_scale_min_k4(is_ + 1, scales)
            d2, m2 = d * sc, dmin * m
            out += [d1 * (q[qo + l] & 0xF) - m1 for l in range(32)]
            out += [d2 * (q[qo + l] >> 4) - m2 for l in range(32)]
            qo += 32
            is_ += 2
    return out


def q5_k_ref(raw: bytes) -> list[float]:
    out = []
    for i in range(0, len(raw), 176):
        d, dmin = f16(raw, i), f16(raw, i + 2)
        scales, qh, ql = raw[i + 4:i + 16], raw[i + 16:i + 48], raw[i + 48:i + 176]
        is_, qo, u1, u2 = 0, 0, 1, 2
        for _ in range(0, 256, 64):
            sc, m = get_scale_min_k4(is_, scales)
            d1, m1 = d * sc, dmin * m
            sc, m = get_scale_min_k4(is_ + 1, scales)
            d2, m2 = d * sc, dmin * m
            out += [d1 * ((ql[qo + l] & 0xF) + (16 if qh[l] & u1 else 0)) - m1 for l in range(32)]
            out += [d2 * ((ql[qo + l] >> 4) + (16 if qh[l] & u2 else 0)) - m2 for l in range(32)]
            qo += 32
            is_ += 2
            u1 <<= 2
            u2 <<= 2
    return out


def q6_k_ref(raw: bytes) -> list[float]:
    out = []
    for i in range(0, len(raw), 210):
        ql, qh = raw[i:i + 128], raw[i + 128:i + 192]
        sc = struct.unpack_from("<16b", raw, i + 192)
        d = f16(raw, i + 208)
        y = [0.0] * 256
        for n in range(2):
            for l in range(32):
                is_ = l // 16
                L, H, S = 64 * n, 32 * n, 8 * n
                q1 = ((ql[L + l] & 0xF) | (((qh[H + l] >> 0) & 3) << 4)) - 32
                q2 = ((ql[L + l + 32] & 0xF) | (((qh[H + l] >> 2) & 3) << 4)) - 32
                q3 = ((ql[L + l] >> 4) | (((qh[H + l] >> 4) & 3) << 4)) - 32
                q4 = ((ql[L + l + 32] >> 4) | (((qh[H + l] >> 6) & 3) << 4)) - 32
                y[128 * n + l] = d * sc[S + is_] * q1
                y[128 * n + l + 32] = d * sc[S + is_ + 2] * q2
                y[128 * n + l + 64] = d * sc[S + is_ + 4] * q3
                y[128 * n + l + 96] = d * sc[S + is_ + 6] * q4
        out += y
    return out


def rand_blocks(rng: random.Random, qtype: int, nblocks: int) -> bytes:
    """Random but finite blocks: every byte random except the f16 scale fields."""
    _, tb = rq.TYPE_LAYOUT[qtype]
    out = bytearray(rng.randbytes(tb * nblocks))
    f16_fields = {rq.Q8_0: [0], rq.Q4_0: [0], rq.Q4_K: [0, 2], rq.Q5_K: [0, 2], rq.Q6_K: [208]}[qtype]
    for b in range(nblocks):
        for off in f16_fields:
            out[b * tb + off:b * tb + off + 2] = f16_bits(rng.uniform(-0.02, 0.02))
    return bytes(out)


class TestNvfp4Format(unittest.TestCase):
    def test_scale_lut_matches_cuda_and_host_decoders(self):
        for x in range(256):
            want = ue4m3_half_cuda(x)
            self.assertEqual(float(rq.UE4M3_HALF_LUT[x]), want, hex(x))
            self.assertEqual(rq._ue4m3_half(x), want, hex(x))  # host_ue4m3_half_to_fp32 transcription
        self.assertEqual(rq.E4M3_MAX, 448.0)
        self.assertEqual(float(rq.SCALE_VALUES[1]), 2.0 ** -9)  # smallest subnormal
        self.assertTrue(np.all(np.diff(rq.SCALE_VALUES) > 0))

    def test_type_id_and_block_layout(self):
        self.assertEqual(rq.NVFP4, 40)
        self.assertEqual(rq.TYPE_LAYOUT[40], (64, 36))
        self.assertEqual(rq.tensor_nbytes((128, 3), rq.NVFP4), 2 * 3 * 36)
        with self.assertRaises(ValueError):
            rq.tensor_nbytes((96, 2), rq.NVFP4)

    def test_dequant_matches_cuda_reference(self):
        rng = random.Random(1)
        raw = bytearray(rng.randbytes(36 * 9))
        raw[0:4] = bytes([0x7F, 0xFF, 0x00, 0x80])  # zero-decoding scales and negative-zero
        raw[36:40] = bytes([0x01, 0x07, 0x08, 0xFE])  # subnormals, min normal, negative max
        self.assertEqual(rq.dequant_nvfp4(bytes(raw)).tolist(), nvfp4_ref(bytes(raw)))

    def test_e2m1_rtn_table(self):
        mags = np.array([0, 0.24, 0.25, 0.26, 0.5, 0.74, 0.76, 1.0, 1.24, 1.26, 1.5, 1.74, 1.76, 2.49,
                         2.51, 3.49, 3.51, 4.99, 5.01, 6.0, 100.0], np.float32)
        want = [0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7]
        self.assertEqual(rq.e2m1_index(mags).tolist(), want)

    def test_exactly_representable_block_roundtrips(self):
        for code in (0x01, 0x05, 0x08, 0x38, 0x50, 0x7E):  # subnormal, min normal, 1.0, large, max
            s = float(rq.SCALE_VALUES[code])
            levels = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
            vals = np.array([sgn * lv * s for sgn in (1, -1) for lv in levels], np.float32)
            vals[0] = 6 * s  # amax/6 lands exactly on the code
            x = np.tile(vals, 4)
            q = rq.quantize_nvfp4(x)
            self.assertEqual(q[0], code)
            np.testing.assert_array_equal(rq.dequant_nvfp4(q), np.where(x == 0, 0, x))

    def test_nibble_packing_order(self):
        s = 1.0  # code 0x38
        vals = np.zeros(64, np.float32)
        vals[0], vals[8], vals[7], vals[15] = 6 * s, -0.5 * s, 1.0 * s, -6 * s
        vals[16 + 3] = 3 * s
        vals[16 + 0] = 6 * s
        q = rq.quantize_nvfp4(vals)
        self.assertEqual(q[0], 0x38)
        qs = q[4:]
        self.assertEqual(qs[0], 0x7 | (0x9 << 4))  # value 0 low nibble, value 8 high nibble
        self.assertEqual(qs[7], 0x2 | (0xF << 4))  # value 7 / value 15
        self.assertEqual(qs[8 + 3], 0x5)  # sub-block 1, value 3
        np.testing.assert_array_equal(rq.dequant_nvfp4(q), vals)

    def test_zero_block_and_negative_zero(self):
        x = np.zeros(128, np.float32)
        x[64:] = -0.0
        q = rq.quantize_nvfp4(x)
        self.assertEqual(q, bytes(72))
        x[70] = 1e-30  # one tiny value: rounds to zero under every scale
        q = rq.quantize_nvfp4(x)
        self.assertTrue(np.all(rq.dequant_nvfp4(q) == 0))
        self.assertNotIn(0x7F, q[36:40])

    def test_large_magnitudes_saturate_without_nan_codes(self):
        x = np.array([1e6, -1e6, 3000, -2688] + [1.0] * 60, np.float32)
        q = rq.quantize_nvfp4(x)
        self.assertEqual(q[0], 0x7E)
        y = rq.dequant_nvfp4(q)
        self.assertEqual(y[0], 2688.0)
        self.assertEqual(y[1], -2688.0)
        self.assertTrue(np.all(np.isfinite(y)))
        rng = np.random.default_rng(0)
        z = (rng.standard_normal(64 * 512) * np.exp(rng.uniform(-30, 12, 64 * 512))).astype(np.float32)
        codes = np.frombuffer(rq.quantize_nvfp4(z), np.uint8).reshape(-1, 36)[:, :4]
        self.assertFalse(np.isin(codes, [0x7F, 0xFF]).any())
        self.assertFalse((codes & 0x80).any())

    def test_subnormal_scales_and_search_optimality(self):
        rng = np.random.default_rng(2)
        x = (rng.standard_normal(64 * 256) * 3e-3).astype(np.float32)  # amax/6 ~ 2^-9 .. 2^-7
        def sse(search):
            return float(np.square(rq.dequant_nvfp4(rq.quantize_nvfp4(x, search)) - x).sum())
        e0, e2, eall = sse(0), sse(2), sse(127)
        self.assertLessEqual(e2, e0)
        self.assertLessEqual(eall, e2)
        self.assertLess(e2, 1.02 * eall)  # +-2 codes gets within 2% of trying every code
        codes = np.frombuffer(rq.quantize_nvfp4(x), np.uint8).reshape(-1, 36)[:, :4]
        self.assertTrue(((codes >> 3) == 0).any())  # exercised the subnormal range

    def test_gaussian_accuracy(self):
        x = np.random.default_rng(3).standard_normal(64 * 4096).astype(np.float32)
        y = rq.dequant_nvfp4(rq.quantize_nvfp4(x))
        cos = float(x @ y / np.sqrt((x @ x) * (y @ y)))
        self.assertGreater(cos, 0.99)


class TestDequantizers(unittest.TestCase):
    def check(self, qtype, ref, nblocks=6):
        raw = rand_blocks(random.Random(qtype), qtype, nblocks)
        got = rq.dequantize(raw, qtype)
        np.testing.assert_allclose(got, np.array(ref(raw), np.float64), rtol=1e-6, atol=1e-9)

    def test_q8_0(self):
        self.check(rq.Q8_0, q8_0_ref)

    def test_q4_k(self):
        self.check(rq.Q4_K, q4_k_ref)

    def test_q5_k(self):
        self.check(rq.Q5_K, q5_k_ref)

    def test_q6_k(self):
        self.check(rq.Q6_K, q6_k_ref)

    def test_q4_0(self):
        def ref(raw):
            out = []
            for i in range(0, len(raw), 18):
                d, qs = f16(raw, i), raw[i + 2:i + 18]
                out += [d * ((qs[j] & 0xF) - 8) for j in range(16)] + [d * ((qs[j] >> 4) - 8) for j in range(16)]
            return out
        self.check(rq.Q4_0, ref)

    def test_float_types(self):
        vals = [0.0, -1.5, 3.140625, 65504.0, -2.0 ** -14, 1e-3]
        np.testing.assert_array_equal(rq.dequantize(struct.pack("<6f", *vals), rq.F32), np.float32(vals))
        np.testing.assert_array_equal(rq.dequantize(struct.pack("<6e", *vals), rq.F16),
                                      np.array(vals, np.float16).astype(np.float32))
        bf = b"".join(struct.pack("<f", v)[2:] for v in vals)  # truncate to the high half
        want = [struct.unpack("<f", b"\0\0" + struct.pack("<f", v)[2:])[0] for v in vals]
        np.testing.assert_array_equal(rq.dequantize(bf, rq.BF16), np.float32(want))

    def test_unsupported_type_raises(self):
        with self.assertRaises(ValueError):
            rq.dequantize(b"\0" * 136, 23)


# Synthetic GGUF v3 writer, independent of the module's writer.
def _kv_value(vt: int, v) -> bytes:
    scal = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    if vt in scal:
        return struct.pack(scal[vt], v)
    if vt == 8:
        b = v.encode()
        return struct.pack("<Q", len(b)) + b
    et, items = v
    return struct.pack("<IQ", et, len(items)) + b"".join(_kv_value(et, i) for i in items)


def build_gguf(path: Path, kvs: list[tuple[str, int, object]], tensors: list[tuple[str, tuple, int, bytes]],
               alignment: int) -> None:
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for k, vt, v in kvs:
        out += _kv_value(8, k) + struct.pack("<I", vt) + _kv_value(vt, v)
    off, offs = 0, []
    for _, _, _, data in tensors:
        offs.append(off)
        off = (off + len(data) + alignment - 1) // alignment * alignment
    for (name, dims, qt, _), o in zip(tensors, offs):
        out += _kv_value(8, name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        out += struct.pack("<IQ", qt, o)
    out += b"\0" * (-len(out) % alignment)
    base = len(out)
    for (_, _, _, data), o in zip(tensors, offs):
        out += b"\0" * (base + o - len(out)) + data
    path.write_bytes(bytes(out))


ALIGN = 64
SYN_KVS = [
    ("general.architecture", 8, "inkling2_loop"),
    ("general.alignment", 4, ALIGN),
    ("inkling2_loop.block_count", 4, 4),
    ("inkling2_loop.rope.freq_base", 6, 10000.0),
    ("some.bool", 7, True),
    ("some.i64", 11, -5),
    ("some.f64", 12, 2.5),
    ("tokenizer.ggml.tokens", 9, (8, ["<s>", "hello", "wörld", ""])),
    ("tokenizer.ggml.scores", 9, (6, [0.0, -1.0, -2.5, 3.0])),
    ("nested.array", 9, (9, [(4, [1, 2, 3]), (8, ["a", "bc"])])),
]


def synthetic_tensors(rng: random.Random):
    E = 3
    bf16 = (np.random.default_rng(9).standard_normal(640).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    ts = [("token_embd.weight", (128, 5), rq.BF16, bf16.tobytes()),
          ("odd.weight", (7,), rq.F32, struct.pack("<7f", *range(7)))]
    for i in range(4):
        p = f"blk.{i}."
        ts.append((p + "attn_norm.weight", (64,), rq.F32, np.ones(64, np.float32).tobytes()))
        ts.append((p + "attn_q.weight", (256, 4), rq.Q6_K, rand_blocks(rng, rq.Q6_K, 4)))
        ts.append((p + "attn_k.weight", (64, 3), rq.F16,
                   np.random.default_rng(i).standard_normal(192).astype(np.float16).tobytes()))
        ts.append((p + "ffn_gate_up_exps.weight", (128, 8, E), rq.Q8_0, rand_blocks(rng, rq.Q8_0, 4 * 8 * E)))
        ts.append((p + "ffn_down_exps.weight", (256, 4, E), rq.Q4_K, rand_blocks(rng, rq.Q4_K, 4 * E)))
        ts.append((p + "ffn_up_exps.weight", (256, 2, E), rq.Q5_K, rand_blocks(rng, rq.Q5_K, 2 * E)))
    ts.append(("output.weight", (128, 6), rq.Q8_0, rand_blocks(rng, rq.Q8_0, 4 * 6)))
    return ts


def run_cli(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        rc = rq.main(argv)
    return rc, out.getvalue()


class TestSyntheticGGUF(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.src = Path(cls.tmp.name) / "src.gguf"
        cls.tensors = synthetic_tensors(random.Random(7))
        build_gguf(cls.src, SYN_KVS, cls.tensors, ALIGN)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_parser_reads_metadata_and_tensors(self):
        g = rq.GGUFFile.open(self.src)
        try:
            self.assertEqual(g.alignment, ALIGN)
            self.assertEqual(g.kv["tokenizer.ggml.tokens"], ["<s>", "hello", "wörld", ""])
            self.assertEqual(g.kv["nested.array"], [[1, 2, 3], ["a", "bc"]])
            self.assertEqual([t.name for t in g.tensors], [t[0] for t in self.tensors])
            for t, (_, dims, qt, data) in zip(g.tensors, self.tensors):
                self.assertEqual((t.dims, t.type), (dims, qt))
                self.assertEqual(bytes(g.raw(t)), data)
        finally:
            g.close()

    def test_selection(self):
        g = rq.GGUFFile.open(self.src)
        try:
            names = lambda **kw: [t.name for t in rq.select_tensors(g.tensors, **kw)]
            self.assertEqual(names(layers={1, 2}, targets=["exps"]),
                             [f"blk.{i}.{s}.weight" for i in (1, 2)
                              for s in ("ffn_gate_up_exps", "ffn_down_exps", "ffn_up_exps")])
            self.assertEqual(names(layers={0}, targets=["lm_head", "attn_qkv"]),
                             ["blk.0.attn_q.weight", "blk.0.attn_k.weight", "output.weight"])
            self.assertEqual(names(regex=r"blk\.3\.ffn_down"), ["blk.3.ffn_down_exps.weight"])
            self.assertEqual(names(targets=["ffn_down_exps"], layers={0, 3}),
                             ["blk.0.ffn_down_exps.weight", "blk.3.ffn_down_exps.weight"])
            self.assertEqual(rq.parse_layers("20-23"), {20, 21, 22, 23})
            self.assertEqual(rq.parse_layers("1,3-4"), {1, 3, 4})
            self.assertEqual(rq.convertible(g.tensor("blk.0.attn_norm.weight")), "1-D tensor")
        finally:
            g.close()

    def test_dry_run_writes_nothing(self):
        out = Path(self.tmp.name) / "never.gguf"
        rc, text = run_cli(["--input", str(self.src), "--output", str(out), "--layers", "1-2",
                            "--targets", "exps", "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertFalse(out.exists())
        self.assertIn("converted 6 tensors", text)

    def _convert(self, extra):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        dst = Path(tmp.name) / "out.gguf"
        rc, text = run_cli(["--input", str(self.src), "--output", str(dst), "--layers", "1-2",
                            "--targets", "exps", "--verify", "--jobs", "2"] + extra)
        self.assertEqual(rc, 0, text)
        self.assertFalse(Path(str(dst) + ".partial").exists())
        return dst, text

    def _check_layout(self, dst: Path):
        raw = dst.read_bytes()
        n_kv_end = 24  # magic, version, n_tensors, n_kv
        self.assertEqual(raw[:4], b"GGUF")
        g, s = rq.GGUFFile.open(dst), rq.GGUFFile.open(self.src)
        try:
            self.assertEqual(raw[n_kv_end:n_kv_end + len(s.kv_raw)], s.kv_raw)  # KV bytes verbatim
            self.assertEqual(g.data_offset % ALIGN, 0)
            last = max(g.tensors, key=lambda t: t.offset)
            self.assertEqual(len(raw), g.data_offset + last.offset + last.n_bytes)
            prev_end = 0
            for t in g.tensors:
                self.assertEqual(t.offset % ALIGN, 0, t.name)
                self.assertGreaterEqual(t.offset, prev_end)
                self.assertEqual(raw[g.data_offset + prev_end:g.data_offset + t.offset],
                                 b"\0" * (t.offset - prev_end))
                prev_end = t.offset + t.n_bytes
            return {t.name: t for t in g.tensors}, g, s
        except Exception:
            g.close()
            s.close()
            raise

    def test_end_to_end_with_expert_scales(self):
        dst, text = self._convert([])
        self.assertIn("added_scales=4", text)
        out, g, s = self._check_layout(dst)
        try:
            converted = {f"blk.{i}.{n}.weight" for i in (1, 2) for n in ("ffn_gate_up_exps", "ffn_down_exps", "ffn_up_exps")}
            for t in s.tensors:
                o = out[t.name]
                self.assertEqual(o.dims, t.dims)
                if t.name in converted:
                    self.assertEqual(o.type, rq.NVFP4)
                    self.assertEqual(o.n_bytes, t.n_elements // 64 * 36)
                else:
                    self.assertEqual(o.type, t.type)
                    self.assertEqual(bytes(g.raw(o)), bytes(s.raw(t)), t.name)
            names = [t.name for t in g.tensors]
            for i in (1, 2):
                for n in ("ffn_gate_up_exps", "ffn_down_exps"):
                    w, sc = f"blk.{i}.{n}.weight", f"blk.{i}.{n}.scale"
                    self.assertEqual(names.index(sc) + 1, names.index(w))  # right before its weight
                    E = s.tensor(w).dims[2]
                    x = rq.dequantize(bytes(s.raw(s.tensor(w))), s.tensor(w).type).reshape(E, -1)
                    scales = np.frombuffer(bytes(g.raw(out[sc])), np.float32)
                    np.testing.assert_allclose(scales, np.abs(x).max(axis=1) / (6 * 448), rtol=1e-6)
                    y = rq.dequant_nvfp4(bytes(g.raw(out[w]))).reshape(E, -1) * scales[:, None]
                    cos = (x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum())
                    self.assertGreater(cos, 0.98, w)
                self.assertNotIn(f"blk.{i}.ffn_up_exps.scale", names)  # unfused up: no scale (moe.cu)
            self.assertEqual(len(g.tensors), len(s.tensors) + 4)
        finally:
            g.close()
            s.close()
        r = rq.verify(self.src, dst)
        self.assertTrue(r.ok, r)
        self.assertEqual(r.untouched_identical, len(self.tensors) - 6)
        for st in r.converted.values():
            self.assertGreater(st.cos, 0.98)

    def test_end_to_end_without_expert_scales(self):
        dst, _ = self._convert(["--no-expert-scale"])
        out, g, s = self._check_layout(dst)
        try:
            self.assertEqual([t.name for t in g.tensors], [t.name for t in s.tensors])
        finally:
            g.close()
            s.close()
        self.assertTrue(rq.verify(self.src, dst).ok)

    def test_verify_when_last_converted_tensor_has_scale(self):
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d) / "out.gguf"
            rc, text = run_cli(["--input", str(self.src), "--output", str(dst), "--layers", "3",
                                "--targets", "ffn_gate_up_exps", "--verify", "--jobs", "1"])
            self.assertEqual(rc, 0, text)
            self.assertIn("added_scales=1", text)

    def test_verify_detects_corruption(self):
        dst, _ = self._convert([])
        g = rq.GGUFFile.open(dst)
        pos = g.data_offset + g.tensor("blk.0.attn_q.weight").offset + 5
        g.close()
        with open(dst, "r+b") as f:
            f.seek(pos)
            b = f.read(1)
            f.seek(pos)
            f.write(bytes([b[0] ^ 1]))
        r = rq.verify(self.src, dst)
        self.assertFalse(r.ok)
        self.assertEqual(r.mismatched, ["blk.0.attn_q.weight"])

    def test_rejects_unconvertible(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                rq.requantize(self.src, Path(d) / "x.gguf", ["blk.0.attn_norm.weight"])
            self.assertEqual(os.listdir(d), [])


def _real(path: Path):
    return unittest.skipUnless(path.exists(), f"{path} not present")


def q8_exps_delta(layers: int) -> int:
    gu, dn = 2304 * 2304 * 128, 1152 * 2304 * 128
    per = (gu // 64 * 36 - gu // 32 * 34) + (dn // 64 * 36 - dn // 32 * 34) + 2 * 128 * 4
    return layers * per


@_real(MAIN_GGUF)
class TestRealMainModel(unittest.TestCase):
    def test_tensor_inventory(self):
        g = rq.GGUFFile.open(MAIN_GGUF)
        try:
            self.assertEqual(g.alignment, 32)
            self.assertNotIn("general.alignment", g.kv)
            for i in range(24):
                gu, dn = g.tensor(f"blk.{i}.ffn_gate_up_exps.weight"), g.tensor(f"blk.{i}.ffn_down_exps.weight")
                self.assertEqual((gu.dims, dn.dims), ((2304, 2304, 128), (1152, 2304, 128)))
                want = rq.NVFP4 if i < 20 else rq.Q8_0
                self.assertEqual((gu.type, dn.type), (want, want), i)
            self.assertEqual(g.tensor("output.weight").type, rq.Q8_0)
        finally:
            g.close()

    def test_dry_run_layers_20_23_exps(self):
        rc, text = run_cli(["--input", str(MAIN_GGUF), "--layers", "20-23", "--targets", "exps", "--dry-run"])
        self.assertEqual(rc, 0)
        m = re.search(r"delta ([+-][\d,]+) B", text)
        self.assertEqual(int(m.group(1).replace(",", "")), q8_exps_delta(4))  # -2,038,427,648 B
        self.assertIn("converted 8 tensors", text)
        self.assertNotIn("WARNING", text)

    def test_lm_head_and_attention_accuracy_sample(self):
        """In-memory: first 4096 rows of output.weight and a full attn_q, no file written."""
        rq._worker_init(str(MAIN_GGUF))
        for name, rows in (("output.weight", 4096), ("blk.20.attn_q.weight", 3072)):
            _, _, a = rq._convert_chunk((name, 0, rows, 2, False))
            st = rq.Stats()
            st.add(a)
            self.assertGreater(st.cos, 0.995, f"{name}: {st.fmt()}")

    @unittest.skipUnless(os.environ.get("INKLING_REQUANT_FULL") == "1", "set INKLING_REQUANT_FULL=1")
    def test_full_conversion_layers_20_23_exps(self):
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d) / "requant.gguf"
            rc, text = run_cli(["--input", str(MAIN_GGUF), "--output", str(dst), "--layers", "20-23",
                                "--targets", "exps", "--verify"])
            print(text, file=sys.stderr)
            self.assertEqual(rc, 0, text)
            a, b = rq.GGUFFile.open(MAIN_GGUF), rq.GGUFFile.open(dst)
            try:
                tensor_delta = sum(t.n_bytes for t in b.tensors) - sum(t.n_bytes for t in a.tensors)
                header_delta = b.data_offset - a.data_offset  # 8 new .scale descriptors
            finally:
                a.close()
                b.close()
            self.assertEqual(tensor_delta, q8_exps_delta(4))
            self.assertLess(abs(dst.stat().st_size - MAIN_GGUF.stat().st_size - tensor_delta - header_delta), 32 * 16)
            r = rq.verify(MAIN_GGUF, dst)
            self.assertTrue(r.ok)
            self.assertEqual(r.untouched_total, 744 - 8)
            self.assertEqual(r.untouched_identical, 744 - 8)  # includes every layer 0-19 tensor
            self.assertEqual(len(r.added_scales), 8)
            for n, st in r.converted.items():
                self.assertGreater(st.cos, 0.995, f"{n}: {st.fmt()}")


@_real(DFLASH2_GGUF)
class TestRealDflash2(unittest.TestCase):
    def test_has_no_lm_head(self):
        rc, text = run_cli(["--input", str(DFLASH2_GGUF), "--targets", "lm_head", "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertIn("converted 0 tensors", text)

    def test_full_conversion_attention(self):
        """Format round-trip on a real file; the engine's DFlash2 loader itself only takes Q8_0."""
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d) / "dflash2-nvfp4.gguf"
            rc, text = run_cli(["--input", str(DFLASH2_GGUF), "--output", str(dst),
                                "--targets", "attn_qkv,attn_output", "--verify"])
            print(text, file=sys.stderr)
            self.assertEqual(rc, 0, text)
            self.assertIn("WARNING: arch dflash2", text)
            r = rq.verify(DFLASH2_GGUF, dst)
            self.assertTrue(r.ok)
            self.assertEqual(len(r.converted), 20)
            self.assertEqual(r.untouched_identical, 81 - 20)
            self.assertEqual(r.added_scales, [])
            for n, st in r.converted.items():
                self.assertGreater(st.cos, 0.995, f"{n}: {st.fmt()}")


if __name__ == "__main__":
    unittest.main()
