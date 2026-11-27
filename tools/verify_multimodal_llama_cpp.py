#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pillow"]
# ///
"""Multimodal logit comparison of sumer-inkling2-mini-2080ti22g against llama.cpp (libllama + libmtmd), plus a
real-model check of JPEG EXIF Orientation handling.

The llama.cpp side is a small C++ probe embedded below and compiled on first use against the
llama.cpp checkout, because the mtmd / llama parameter structs are passed by value and are not
stable enough to mirror in ctypes. llama.cpp gets the decoded RGB pixels straight through
`mtmd_bitmap_init`, so both engines see identical pixels; for RGBA inputs the script composites
the Inkling 2 checkerboard itself (mtmd's file loader would just drop alpha).

  CUDA_VISIBLE_DEVICES=1 uv run tools/verify_multimodal_llama_cpp.py
Exits non-zero when a check fails: prompt tokens differ, prefill top-1 or cos < --min-cos, decode
top-1 agreement < 95% or mean KL > 1e-2, checkerboard compositing differs, or an EXIF-rotated JPEG
is not read like the upright one. The first prefill token is `<|content_thinking|>` at p ~ 1, so
prefill cos / max_abs only measure the logit tail; the decode steps carry the image-dependent part.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

MODELS = Path(os.environ.get("INKLING_TEST_MODEL_DIR", Path.home() / "models" / "Inkling-2-Mini"))
LLAMA_DIR = Path(os.environ.get("LLAMA_CPP_DIR", Path.home() / "project" / "llama.cpp"))
ENGINE = Path(__file__).resolve().parent.parent / "build" / "sumer-inkling2-mini-2080ti22g"
IMAGE_TOKEN = "<|unused_200054|>"
# Mirrors render_chat_impl + encode_chat_multimodal (src/tokenizer.cpp) for one user message whose
# parts are [image, text] with default ChatFormatOptions (effort 0.9, generation prompt on). mtmd
# inserts `<|content_image|>` (img_beg for inkling2v) in front of the image chunk itself.
CHAT_PREFIX = "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|>"
CHAT_SUFFIX = "<|end_message|><|message_user|><|content_text|>{prompt}<|end_message|><|message_model|>"

PROBE_SRC = r"""
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::string slurp(const char* p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss; ss << f.rdbuf(); return ss.str();
}
static int argmax(const float* v, int n) { int b = 0; for (int i = 1; i < n; ++i) if (v[i] > v[b]) b = i; return b; }

// argv: model mmproj rgb_file w h prefix_file suffix_file forced_csv out_logits n_ctx
int main(int argc, char** argv) {
    if (argc != 11) { std::fprintf(stderr, "bad args\n"); return 2; }
    const std::string rgb = slurp(argv[3]);
    const int w = std::atoi(argv[4]), h = std::atoi(argv[5]);
    if (rgb.size() != size_t(w) * h * 3) { std::fprintf(stderr, "rgb size mismatch\n"); return 2; }
    const bool has_image = w > 0 && h > 0;  // w = h = 0: text-only baseline
    const std::string text = slurp(argv[6]) + (has_image ? mtmd_default_marker() : "") + slurp(argv[7]);
    std::vector<llama_token> forced;
    { std::stringstream ss(argv[8]); std::string t; while (std::getline(ss, t, ',')) if (!t.empty()) forced.push_back(std::atoi(t.c_str())); }

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    auto cp = llama_context_default_params();
    cp.n_ctx = std::atoi(argv[10]);
    cp.n_batch = 2048; cp.n_ubatch = 2048;
    llama_context* lctx = llama_init_from_model(model, cp);
    if (!lctx) return 3;
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    auto mpar = mtmd_context_params_default();
    mpar.use_gpu = true; mpar.print_timings = false; mpar.warmup = false;
    mtmd_context* mctx = mtmd_init_from_file(argv[2], model, mpar);
    if (!mctx) return 4;
    mtmd_bitmap* bmp = has_image ? mtmd_bitmap_init(w, h, reinterpret_cast<const unsigned char*>(rgb.data())) : nullptr;
    mtmd_input_text it{text.c_str(), text.size(), /*add_special=*/false, /*parse_special=*/true};
    mtmd_input_chunks* chunks = mtmd_input_chunks_init();
    const mtmd_bitmap* bmps[1] = {bmp};
    if (mtmd_tokenize(mctx, chunks, &it, bmps, has_image ? 1 : 0) != 0) return 5;

    // Image positions are written as -1 so the caller can splice in the placeholder id.
    std::string toks_json = "[";
    int image_offset = -1, image_tokens = 0, n_total = 0;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
        const mtmd_input_chunk* c = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0; const llama_token* t = mtmd_input_chunk_get_tokens_text(c, &n);
            for (size_t j = 0; j < n; ++j) { toks_json += (n_total ? "," : "") + std::to_string(t[j]); ++n_total; }
        } else {
            image_offset = n_total;
            image_tokens = int(mtmd_input_chunk_get_n_tokens(c));
            for (int j = 0; j < image_tokens; ++j) { toks_json += (n_total ? ",-1" : "-1"); ++n_total; }
        }
    }
    toks_json += "]";

    llama_pos n_past = 0;
    if (mtmd_helper_eval_chunks(mctx, lctx, chunks, 0, 0, 2048, true, &n_past) != 0) return 6;
    std::ofstream out(argv[9], std::ios::binary);
    const float* lg = llama_get_logits_ith(lctx, -1);
    out.write(reinterpret_cast<const char*>(lg), sizeof(float) * n_vocab);
    std::string own = "[" + std::to_string(argmax(lg, n_vocab));
    for (llama_token t : forced) {  // teacher-forced with sumer-inkling2-mini-2080ti22g's greedy tokens
        llama_batch b = llama_batch_get_one(&t, 1);
        if (llama_decode(lctx, b) != 0) return 7;
        lg = llama_get_logits_ith(lctx, -1);
        out.write(reinterpret_cast<const char*>(lg), sizeof(float) * n_vocab);
        own += "," + std::to_string(argmax(lg, n_vocab));
    }
    own += "]";
    std::ofstream txt(std::string(argv[9]) + ".txt", std::ios::binary);  // forced tokens as text
    for (llama_token t : forced) {
        char buf[256];
        const int n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, true);
        if (n > 0) txt.write(buf, n);
    }
    txt.close();
    llama_token ph[4];
    const int nph = llama_tokenize(vocab, "<|unused_200054|>", 17, ph, 4, false, true);
    std::printf("PROBE_JSON {\"n_vocab\":%d,\"tokens\":%s,\"image_offset\":%d,\"image_tokens\":%d,"
                "\"placeholder\":%d,\"argmax\":%s}\n",
                n_vocab, toks_json.c_str(), image_offset, image_tokens, nph == 1 ? ph[0] : -1, own.c_str());
    mtmd_input_chunks_free(chunks); if (bmp) mtmd_bitmap_free(bmp); mtmd_free(mctx);
    llama_free(lctx); llama_model_free(model); llama_backend_free();
    return 0;
}
"""


def build_probe(llama_dir: Path, cache: Path) -> Path:
    tag = hashlib.sha256((PROBE_SRC + str(llama_dir)).encode()).hexdigest()[:12]
    exe = cache / f"mm_probe_{tag}"
    if exe.exists():
        return exe
    cache.mkdir(parents=True, exist_ok=True)
    src = cache / f"mm_probe_{tag}.cpp"
    src.write_text(PROBE_SRC)
    lib = llama_dir / "build/bin"
    cmd = ["g++", "-O2", "-std=c++17", "-Wno-deprecated-declarations", str(src), "-o", str(exe),
           f"-I{llama_dir / 'include'}", f"-I{llama_dir / 'ggml/include'}", f"-I{llama_dir / 'tools/mtmd'}",
           f"-L{lib}", "-lmtmd", "-lllama", f"-Wl,-rpath,{lib}"]
    subprocess.run(cmd, check=True)
    return exe


# ---------------------------------------------------------------- images

def checkerboard_composite(rgba: np.ndarray) -> np.ndarray:
    """Inkling 2 alpha handling, written independently of src/image_decode.cpp from the spec:
    8x8 checkerboard of 204 / 153 behind the image, rounded (c*a + bg*(255-a) + 127) / 255."""
    h, w, _ = rgba.shape
    yy, xx = np.mgrid[0:h, 0:w]
    bg = np.where(((yy >> 3) + (xx >> 3)) & 1, 153, 204).astype(np.int32)[..., None]
    a = rgba[..., 3:4].astype(np.int32)
    return ((rgba[..., :3].astype(np.int32) * a + bg * (255 - a) + 127) // 255).astype(np.uint8)


def make_test_images(d: Path) -> dict[str, Path]:
    out = {}
    im = Image.new("RGB", (320, 320), "white")
    ImageDraw.Draw(im).ellipse((60, 60, 260, 260), fill=(220, 20, 20))
    out["a_320x320_rgb"] = d / "a_320x320.png"
    im.save(out["a_320x320_rgb"])

    im = Image.new("RGB", (333, 217), (245, 240, 220))
    dr = ImageDraw.Draw(im)
    dr.rectangle((30, 40, 150, 180), fill=(20, 60, 200))
    dr.polygon([(200, 190), (320, 190), (260, 30)], fill=(30, 160, 40))
    # Pads to 360x240. Both engines fill with pixel value -1 before normalizing (-1.0078, not black's
    # -1.0; src/image_decode.cpp pad_val, mtmd_image_preprocessor_inkling2v), so no hand-padded twin
    # can reproduce it; the border puts content right against the pad.
    dr.rectangle((0, 0, 332, 216), outline=(0, 0, 0), width=3)
    out["b_333x217_rgb"] = d / "b_333x217.png"
    im.save(out["b_333x217_rgb"])

    rgba = np.zeros((120, 160, 4), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 250, 200, 0
    yy, xx = np.mgrid[0:120, 0:160]
    rgba[..., 3] = np.clip(xx * 255 // 159, 0, 255)  # alpha ramp 0..255 left to right
    disc = (xx - 80) ** 2 + (yy - 60) ** 2 < 35 ** 2
    rgba[disc] = (200, 0, 160, 128)  # semi-transparent magenta disc
    rgba[:20, :40, 3] = 0  # fully transparent corner shows the checkerboard
    out["c_160x120_rgba"] = d / "c_160x120_rgba.png"
    Image.fromarray(rgba, "RGBA").save(out["c_160x120_rgba"])
    return out


def load_rgb(path: Path) -> np.ndarray:
    im = Image.open(path)
    if im.mode == "RGBA":
        return checkerboard_composite(np.asarray(im))
    return np.asarray(im.convert("RGB"))


# ---------------------------------------------------------------- runners

@dataclass
class EngineResult:
    logits: np.ndarray  # [1 + n_decode, vocab]
    n_prompt: int
    vision_log: str
    stdout: str


def run_engine(cfg, images: list[Path], prompt: str, out: Path, n_decode: int, extra=(), raw_tokens=None,
               chat_prompt=True) -> EngineResult:
    cmd = [str(cfg.engine), "--mode", "verify-logits", "--model", str(cfg.model), "--ctx", "4096",
           "--ctrl-dtype", cfg.ctrl_dtype, "--verify-decode", str(n_decode), "--dump-logits", str(out), *extra]
    if images:
        cmd += ["--mmproj", str(cfg.mmproj)]
        for im in images:
            cmd += ["--image", str(im)]
    if raw_tokens is not None:
        cmd += ["--raw-tokens", ",".join(map(str, raw_tokens))]
    else:
        cmd += ["--prompt", prompt] + (["--chat"] if chat_prompt and not images else [])
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"sumer-inkling2-mini-2080ti22g failed ({p.returncode}):\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    n_prompt = int(re.search(r"\[Prefill (\d+) tokens\]", p.stdout).group(1))
    vis = "\n".join(l for l in p.stdout.splitlines() if l.startswith("[Vision]"))
    flat = np.fromfile(out, dtype=np.float32)
    return EngineResult(flat.reshape(1 + n_decode, -1), n_prompt, vis, p.stdout)


def run_llama(cfg, probe: Path, rgb: np.ndarray | None, prompt: str, forced: list[int], work: Path) -> dict:
    h, w = rgb.shape[:2] if rgb is not None else (0, 0)
    (work / "rgb.bin").write_bytes(b"" if rgb is None else np.ascontiguousarray(rgb).tobytes())
    (work / "prefix.txt").write_text(CHAT_PREFIX)
    # Text-only: render_chat_impl's plain user message, `<|message_user|><|content_text|>...`.
    suffix = CHAT_SUFFIX.format(prompt=prompt)
    (work / "suffix.txt").write_text(suffix if rgb is not None else suffix.split("<|message_user|>", 1)[1])
    cmd = [str(probe), str(cfg.llama_model), str(cfg.mmproj), str(work / "rgb.bin"), str(w), str(h),
           str(work / "prefix.txt"), str(work / "suffix.txt"), ",".join(map(str, forced)) or ",",
           str(work / "llama_logits.bin"), "4096"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    m = re.search(r"^PROBE_JSON (.*)$", p.stdout, re.M)
    if p.returncode != 0 or not m:
        raise RuntimeError(f"llama.cpp probe failed ({p.returncode}):\n{p.stdout[-2000:]}\n{p.stderr[-3000:]}")
    res = json.loads(m.group(1))
    res["logits"] = np.fromfile(work / "llama_logits.bin", dtype=np.float32).reshape(-1, res["n_vocab"])
    res["forced_text"] = (work / "llama_logits.bin.txt").read_text(errors="replace")
    return res


# ---------------------------------------------------------------- metrics

def log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = a.astype(np.float64), b.astype(np.float64)
    d = np.abs(a - b)
    la, lb = log_softmax(a), log_softmax(b)
    ta, tb = np.argsort(-a)[:5], np.argsort(-b)[:5]
    return {"cos": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))), "max_abs": float(d.max()),
            "mean_abs": float(d.mean()), "kl": float((np.exp(la) * (la - lb)).sum()),
            "top1": bool(ta[0] == tb[0]), "top5": len(set(ta) & set(tb))}


def fmt(m: dict) -> str:
    return (f"cos={m['cos']:.6f} max_abs={m['max_abs']:.4f} mean_abs={m['mean_abs']:.4f} "
            f"KL={m['kl']:.2e} top1={'Y' if m['top1'] else 'N'} top5={m['top5']}/5")


# ---------------------------------------------------------------- task 1: inkling vs llama.cpp

def verify_tokens(cfg, work: Path, llama_tokens: list[int], placeholder: int, prompt: str, n_mm: int) -> tuple[bool, str]:
    """sumer-inkling2-mini-2080ti22g has no token dump, so prove token identity through it: the inkling-rendered chat
    string (image span as placeholder tokens) and llama.cpp's ids fed via --raw-tokens must prefill to
    bit-identical logits, and the multimodal prompt length must match."""
    ids = [placeholder if t < 0 else t for t in llama_tokens]
    n_img = llama_tokens.count(-1)
    rendered = CHAT_PREFIX + "<|content_image|>" + IMAGE_TOKEN * n_img + CHAT_SUFFIX.format(prompt=prompt)
    r_text = run_engine(cfg, [], rendered, work / "tok_text.bin", 0, chat_prompt=False)
    r_raw = run_engine(cfg, [], "", work / "tok_raw.bin", 0, raw_tokens=ids)
    same = r_text.n_prompt == len(ids) and np.array_equal(r_text.logits, r_raw.logits) and n_mm == len(ids)
    return same, (f"len inkling(mm)={n_mm} inkling(text)={r_text.n_prompt} llama.cpp={len(ids)}, "
                  f"image span [{llama_tokens.index(-1)}, +{n_img}), logits bit-identical="
                  f"{np.array_equal(r_text.logits, r_raw.logits)}")


def compare_case(cfg, probe, work: Path, name: str, image: Path | None, prompt: str, extra=(), check_tokens=True):
    label = image.name if image else "text only"
    print(f"\n=== {name} ({label}{' ' + ' '.join(extra) if extra else ''}) ===", flush=True)
    eng = run_engine(cfg, [image] if image else [], prompt, work / f"{name}_eng.bin", cfg.n_decode, extra)
    greedy = [int(np.argmax(r)) for r in eng.logits]  # greedy[k] = token chosen after step k
    if eng.vision_log:
        print(eng.vision_log)
    lla = run_llama(cfg, probe, load_rgb(image) if image else None, prompt, greedy[:-1], work)
    n_vocab = min(eng.logits.shape[1], lla["n_vocab"])
    tok_ok, tok_msg = (True, "skipped (same prompt as an earlier case)")
    if not image:
        tok_ok, tok_msg = eng.n_prompt == len(lla["tokens"]), f"len inkling={eng.n_prompt} llama.cpp={len(lla['tokens'])}"
    elif check_tokens:
        tok_ok, tok_msg = verify_tokens(cfg, work, lla["tokens"], lla["placeholder"], prompt, eng.n_prompt)
    print(f"tokens: {'MATCH' if tok_ok else 'MISMATCH'} ({tok_msg}); llama.cpp image tokens={lla['image_tokens']}")
    pre = compare(eng.logits[0, :n_vocab], lla["logits"][0, :n_vocab])
    steps = [compare(eng.logits[k, :n_vocab], lla["logits"][k, :n_vocab]) for k in range(1, len(greedy))]
    agree = sum(int(lla["argmax"][k] == greedy[k]) for k in range(len(greedy)))
    print(f"prefill: {fmt(pre)}")
    if steps:
        print(f"decode ({len(steps)} teacher-forced steps): min cos={min(s['cos'] for s in steps):.6f} "
              f"max max_abs={max(s['max_abs'] for s in steps):.4f} mean KL={np.mean([s['kl'] for s in steps]):.2e} "
              f"max KL={max(s['kl'] for s in steps):.2e} top1 {sum(s['top1'] for s in steps)}/{len(steps)} "
              f"mean top5 {np.mean([s['top5'] for s in steps]):.2f}/5")
    print(f"greedy agreement (prefill + decode): {agree}/{len(greedy)}")
    if agree != len(greedy):
        print(f"  inkling={greedy}\n  llama.cpp={lla['argmax']}")
    print(f"  inkling greedy text: {lla['forced_text']!r}")
    row = {"case": name, **pre, "greedy": f"{agree}/{len(greedy)}", "tokens_match": tok_ok,
           # Near-tie flips (a comma vs a period) happen in the text-only baseline too, so the bar is
           # agreement rate and divergence, not every greedy step.
           "decode_ok": not steps or (sum(s["top1"] for s in steps) >= 0.95 * len(steps)
                                      and np.mean([s["kl"] for s in steps]) <= 1e-2),
           "min_decode_cos": min((s["cos"] for s in steps), default=float("nan")),
           "max_decode_kl": max((s["kl"] for s in steps), default=float("nan"))}
    return row, eng, lla


# ---------------------------------------------------------------- task 2: EXIF orientation

def make_exif_images(d: Path) -> dict[str, Path]:
    up = Image.new("RGB", (240, 360), (220, 30, 30))
    dr = ImageDraw.Draw(up)
    dr.rectangle((0, 180, 239, 359), fill=(30, 60, 220))
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 110)
    except OSError:
        font = ImageFont.load_default(size=110)
    dr.text((120, 90), "UP", fill="white", font=font, anchor="mm")
    dr.text((120, 270), "42", fill="white", font=font, anchor="mm")

    def save(img: Image.Image, orientation: int | None, path: Path):
        kw = {"quality": 100, "subsampling": 0}
        if orientation is not None:
            ex = Image.Exif()
            ex[0x0112] = orientation
            kw["exif"] = ex.tobytes()
        img.save(path, "JPEG", **kw)
        return path

    return {
        "exif1_upright": save(up, 1, d / "exif1.jpg"),
        # Orientation 6 = viewer rotates 90 deg CW, so the sensor stored the upright scene rotated CCW.
        "exif6_rot90ccw": save(up.transpose(Image.Transpose.ROTATE_90), 6, d / "exif6.jpg"),
        "exif3_rot180": save(up.transpose(Image.Transpose.ROTATE_180), 3, d / "exif3.jpg"),
        # Control: same sideways pixels with no EXIF tag, i.e. what the model saw before 1ae7270.
        "noexif_sideways": save(up.transpose(Image.Transpose.ROTATE_90), None, d / "sideways_noexif.jpg"),
    }


def run_generate(cfg, image: Path, prompt: str) -> tuple[str, str]:
    cmd = [str(cfg.engine), "--mode", "run", "--model", str(cfg.model), "--mmproj", str(cfg.mmproj), "--ctx", "4096",
           "--ctrl-dtype", "fp16", "--temp", "0", "-n", "64", "--image", str(image), "--prompt", prompt]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"sumer-inkling2-mini-2080ti22g run failed:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    vis = "\n".join(l for l in p.stdout.splitlines() if l.startswith("[Vision] image"))
    m = re.search(r"--- Prompt[^\n]*---\n(.*?)\n+--- Generated", p.stdout, re.S)
    if not m:
        raise RuntimeError(f"unexpected run output:\n{p.stdout[-2000:]}")
    return vis, m.group(1).strip()


def exif_checks(cfg, work: Path) -> bool:
    print("\n=== EXIF Orientation (real model, sumer-inkling2-mini-2080ti22g) ===", flush=True)
    imgs = make_exif_images(work)
    ok = True
    # Pixel-level sanity: PIL's exif_transpose of each file vs the upright JPEG.
    from PIL import ImageOps
    ref_px = np.asarray(Image.open(imgs["exif1_upright"]).convert("RGB"), np.int16)
    for k in ("exif6_rot90ccw", "exif3_rot180"):
        px = np.asarray(ImageOps.exif_transpose(Image.open(imgs[k])).convert("RGB"), np.int16)
        print(f"PIL-transposed {k}: size={px.shape[1]}x{px.shape[0]} max|diff| vs upright={np.abs(px - ref_px).max()}")

    prompt = "Describe the image orientation and colors/text briefly."
    ref = run_engine(cfg, [imgs["exif1_upright"]], prompt, work / "exif1.bin", cfg.n_decode, ("--ctrl-dtype", "fp16"))
    ref_greedy = [int(np.argmax(r)) for r in ref.logits]
    gens = {}
    for k, path in imgs.items():
        vis, text = run_generate(cfg, path, prompt)
        gens[k] = text
        print(f"\n[{k}] {vis}\n  output: {text!r}")
        if k != "exif1_upright":
            r = run_engine(cfg, [path], prompt, work / f"{k}.bin", cfg.n_decode, ("--ctrl-dtype", "fp16"))
            g = [int(np.argmax(x)) for x in r.logits]
            m = compare(ref.logits[0], r.logits[0])
            print(f"  prefill logits vs upright: {fmt(m)}; greedy {sum(a == b for a, b in zip(g, ref_greedy))}/{len(g)}")
            if k != "noexif_sideways":
                # Re-encoding the rotated JPEG moves pixels by up to ~3 levels, so the bar is the noise
                # level (the uncorrected control lands near cos 0.987, top5 3/5), not bit identity.
                ok &= "240x360" in vis and m["top1"] and m["top5"] == 5 and m["cos"] >= 0.999
        else:
            ok &= "240x360" in vis
    for k in ("exif1_upright", "exif6_rot90ccw", "exif3_rot180", "noexif_sideways"):
        t = gens[k]
        upright_read = ("top red" in t or "top half red" in t) and '"UP"' in t and "42" in t and "left half" not in t
        common = len(os.path.commonprefix([t, gens["exif1_upright"]]))
        print(f"{k}: reads as upright (top red + \"UP\" + \"42\") = {upright_read}; "
              f"shares the first {common}/{len(gens['exif1_upright'])} chars with the upright output")
        if k != "noexif_sideways":
            ok &= upright_read
    return ok


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", type=Path, default=ENGINE)
    ap.add_argument("--model", type=Path, default=MODELS / "Inkling-2-Mini-UD-Q4_K_XL.gguf",
                    help="default: $INKLING_TEST_MODEL_DIR (or ~/models/Inkling-2-Mini)/Inkling-2-Mini-UD-Q4_K_XL.gguf")
    ap.add_argument("--llama-model", type=Path, default=None, help="GGUF for llama.cpp (default: --model)")
    ap.add_argument("--mmproj", type=Path, default=MODELS / "mmproj-F16.gguf")
    ap.add_argument("--llama-dir", type=Path, default=LLAMA_DIR,
                    help="llama.cpp checkout with build/bin libs (default: $LLAMA_CPP_DIR or ~/project/llama.cpp)")
    ap.add_argument("--ctrl-dtype", default="f32", choices=["f32", "fp16"])
    ap.add_argument("--n-decode", type=int, default=48,
                    help="teacher-forced decode steps; the first ~20 are the image-independent thinking preamble")
    ap.add_argument("--prompt", default="What is in this image? Answer in one sentence.")
    ap.add_argument("--skip-exif", action="store_true")
    ap.add_argument("--skip-llama", action="store_true")
    ap.add_argument("--min-cos", type=float, default=0.99, help="fail threshold for prefill cosine vs llama.cpp")
    ap.add_argument("--keep", type=Path, default=None, help="keep generated images / dumps in this dir")
    cfg = ap.parse_args()
    cfg.llama_model = cfg.llama_model or cfg.model
    if os.environ.get("CUDA_VISIBLE_DEVICES") is None:
        print("note: CUDA_VISIBLE_DEVICES is unset", file=sys.stderr)

    with tempfile.TemporaryDirectory(prefix="mmverify_") as tmp:
        work = cfg.keep or Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        ok = True
        if not cfg.skip_llama:
            probe = build_probe(cfg.llama_dir, Path.home() / ".cache/inkling-mm-probe")
            imgs = make_test_images(work)
            rows = []
            # Floor of the engine-to-engine difference without any image (quantized GEMM / MoE rounding).
            rows.append(compare_case(cfg, probe, work, "text_only", None, cfg.prompt)[0])
            res = {}
            for name, path in imgs.items():
                row, eng, lla = compare_case(cfg, probe, work, name, path, cfg.prompt)
                rows.append(row)
                res[name] = (eng, lla)
            # Control: how far the image content moves the prefill logits, to read the cosines above against.
            ea, eb = res["a_320x320_rgb"][0].logits[0], res["b_333x217_rgb"][0].logits[0]
            n = min(ea.size, eb.size)
            print(f"\ncontrol inkling(a) vs inkling(b) prefill (different images): {fmt(compare(ea[:n], eb[:n]))}")
            # Compositing cross-check: the RGBA PNG and its Python-composited RGB twin must give inkling
            # bit-identical logits, which pins the checkerboard path to the spec llama.cpp was fed.
            twin = work / "c_160x120_composited.png"
            Image.fromarray(load_rgb(imgs["c_160x120_rgba"])).save(twin)
            r_rgba = np.fromfile(work / "c_160x120_rgba_eng.bin", np.float32)
            r_twin = run_engine(cfg, [twin], cfg.prompt, work / "c_twin.bin", cfg.n_decode).logits.ravel()
            comp_ok = np.array_equal(r_rgba, r_twin)
            print(f"\nRGBA checkerboard vs pre-composited RGB (sumer-inkling2-mini-2080ti22g logits bit-identical): {comp_ok}")
            row, _, _ = compare_case(cfg, probe, work, "a_320x320_rgb+fp16acc", imgs["a_320x320_rgb"], cfg.prompt,
                                  ("--vision-fp16-accum",), check_tokens=False)
            rows.append(row)

            print(f"\n{'case':<24} {'cos':>9} {'max_abs':>8} {'mean_abs':>8} {'KL':>8} top1 top5 {'greedy':>6} "
                  f"tokens min_dec_cos max_dec_KL")
            for r in rows:
                print(f"{r['case']:<24} {r['cos']:9.6f} {r['max_abs']:8.4f} {r['mean_abs']:8.4f} {r['kl']:8.1e} "
                      f"{'Y' if r['top1'] else 'N':>4} {r['top5']}/5 {r['greedy']:>6} {str(r['tokens_match']):>6} "
                      f"{r['min_decode_cos']:11.6f} {r['max_decode_kl']:10.2e}")
            ok &= comp_ok and all(r["tokens_match"] and r["top1"] and r["decode_ok"] and r["cos"] >= cfg.min_cos
                                    for r in rows)
        if not cfg.skip_exif:
            ok &= exif_checks(cfg, work)
    print(f"\nRESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
