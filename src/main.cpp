#include "inkling/config.hpp"
#include "inkling/dflash2.hpp"
#include "inkling/dspark.hpp"
#include "inkling/engine.hpp"
#include "inkling/gguf.hpp"
#include "inkling/image_decode.hpp"
#include "inkling/ngram_eval.hpp"
#include "inkling/openai_api.hpp"
#include "inkling/quality_metrics.hpp"
#include "inkling/sampling.hpp"
#include "inkling/server.hpp"
#include "inkling/tokenizer.hpp"
#include "inkling/vision.hpp"
#include "inkling/weights.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace inkling;

namespace {

ChatMessage user_message(const std::string& text) {
    ChatMessage m;
    m.role = "user";
    m.content = text;
    return m;
}

#ifndef INKLING_ENGINE_VERSION
#define INKLING_ENGINE_VERSION "dev"
#endif

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  -v / --version            Print version and exit\n"
        "  -h / --help               Print this help and exit\n"
        "  --model <path>            Mainline / Unsloth / Custom Inkling 2 GGUF path\n"
        "  --mode <run|bench|bench-batch|verify-logits|compare-models|dspark-eval|ngram-eval|nll|serve>\n"
        "  --host <addr>             HTTP server bind host (default: 127.0.0.1)\n"
        "  --port <int>              HTTP server bind port (default: 8089)\n"
        "  --model2 <path>           Second GGUF for compare-models logit verification\n"
        "  --prompt <text>           Prompt text (or raw tokens with --raw-prompt)\n"
        "  --chat                    Apply Inkling chat template\n"
        "  --raw-tokens <csv>        Comma-separated token IDs instead of text\n"
        "  -n / --max-tokens <int>   Tokens to generate (default: 128)\n"
        "  -p / --n-prompt <int>     Prompt length for bench mode (default: 512)\n"
        "  -r / --reps <int>         Repetitions for bench mode (default: 3)\n"
        "  --ctx <int>               Max context length per sequence (default: 16384; with --max-batch > 1 and\n"
        "                            --no-paged-kv, up to 8 / 16 / 32 slots: f16 4096 / 1024 / 512, int8 8192 /\n"
        "                            4096 / 1024, int4 16384 / 8192 / 4096)\n"
        "  --kv-dtype <f16|int8|int4> K/V cache format (default: f16; int8 = per-32 symmetric, int4 = per-32\n"
        "                            asymmetric; 53%% / 31%% of the f16 bytes)\n"
        "  --chunk <int>             Prefill chunk size (default: 512; 256 with --max-batch >= 16)\n"
        "  --max-batch <int>         Continuous batching: concurrent sequences (slots), 1..32 (default: 1)\n"
        "  --paged-kv / --no-paged-kv  K/V in a pool of 16-token blocks shared by all slots, with GPU-resident\n"
        "                            prefix sharing (default: on with --max-batch > 1, off otherwise)\n"
        "  --kv-pool-mb <int>        Paged K/V pool size (default: 0 = free VRAM after the other buffers - 512 MiB,\n"
        "                            at most what --max-batch x --ctx needs)\n"
        "  --batch <int>             bench-batch: sequences decoded together (default: --max-batch)\n"
        "  --temp <float>            Sampling temperature, 0 = greedy (default: 0.0)\n"
        "  --top-k-sample <int>      Sampler top-k (default: 0)\n"
        "  --top-p <float>           Sampler top-p (default: 1.0)\n"
        "  --min-p <float>           Sampler min-p (default: 0.0)\n"
        "  --seed <uint64>           RNG seed (default: 42)\n"
        "  --ctrl-dtype <f32|fp16>   Loop controller dtype (default: f32)\n"
        "  --router-dtype <f32|fp16> MoE router dtype (default: f32)\n"
        "  --loop-passes <int>       Override n_passes at runtime\n"
        "  --top-k <int>             Override MoE experts used per token\n"
        "  --override-config <json>  JSON config override\n"
        "  --steering-vec <path>     Steering vector (.bin F32 or .npy)\n"
        "  --steering-scale <float>  Steering scale (default: 0.0)\n"
        "  --steering-layer <int>    Logical layer index for steering (default: 24)\n"
        "  --no-cuda-graph           Disable CUDA Graph decode capture\n"
        "  --no-tiled-attn           Prefill attention via per-token k_attn_gqa instead of the tiled kernel\n"
        "  --prefill-fp32-accum      Grouped MoE prefill with strict FP32 accumulation (default: FP16 + flush)\n"
        "  --prefix-cache-slots <n>  serve: host prefix checkpoints kept (default: 4, 0 disables reuse; with paged\n"
        "                            K/V the prefixes stay on the GPU, up to 32, evicted LRU when blocks run out)\n"
        "  --dump-logits <path>      verify-logits: save last-token float32 logits to binary file. nll: write the\n"
        "                            full-vocab reference logit archive (every position of every sequence)\n"
        "  --corpus <path>           nll: .jsonl (one sequence per line: \"text\", \"messages\" [+ \"tools\"] or\n"
        "                            \"tokens\"; optional \"id\" / \"lang\" / \"domain\") or a text file (one sequence)\n"
        "  --compare-logits <path>   nll: compare against a --dump-logits archive (KLD, top-1, paired dNLL, Gate 1)\n"
        "  --quality-json <path>     nll: write the --compare-logits summary and Gate 1 verdict as JSON\n"
        "  --nll-out <path>          nll: write per-sequence and aggregate NLL / PPL as JSON\n"
        "  --logits-dtype <f16|f32>  nll --dump-logits storage (default: f16)\n"
        "  --bootstrap-n <int>       nll --compare-logits paired bootstrap resamples (default: 2000)\n"
        "  --verify-decode <int>     verify-logits: also run N greedy decode steps and append their logits\n"
        "  --quiet                   Minimal output\n"
        "  --draft-model <path>      DSpark or DFlash2 draft GGUF: speculative decoding in run / serve mode\n"
        "                            (greedy: identical tokens; --temp > 0: exact rejection sampling). Works with\n"
        "                            --paged-kv and --max-batch > 1 (serve: one shared draft, used while a single\n"
        "                            request decodes; the auto-sized K/V pool leaves 1.6 GiB for it)\n"
        "  --draft-n <int>           Max drafted tokens per block (default: 3 for DSpark, 7 for DFlash2)\n"
        "  --draft-adaptive          Verify only the confident draft prefix, fall back to plain decode\n"
        "                            when drafting loses (default: on)\n"
        "  --no-draft-adaptive       Always verify all --draft-n drafted tokens\n"
        "  --draft-conf <float>      Adaptive: keep slot i while prod(conf_0..i) >= this (default: 0.45)\n"
        "  --draft-probe <int>       Adaptive: plain-decode steps between drafting probes (default: 8). 0 never\n"
        "                            falls back. The fallback follows acceptance counts, not timing\n"
        "  --draft-lm-nvfp4          DFlash2: shortlist the top-16 candidates with an NVFP4 copy of the LM head\n"
        "                            (+~250 MiB VRAM, built at load), unary logits from the exact Q8_0 rows\n"
        "                            (default: auto, on for --draft-n <= 4; pass --draft-lm-nvfp4 to force on for\n"
        "                            larger D; skipped with a warning when the VRAM is not free)\n"
        "  --no-draft-lm-nvfp4       DFlash2: run the full Q8_0 LM head per block (no extra VRAM)\n"
        "  --dspark-rescore <int>    Top-K approximate Markov rescoring (default: 0 = exact full-vocab head)\n"
        "  --dspark-no-lowrank       rescore 0: run the full LM head per slot instead of the precomputed\n"
        "                            low-rank P = LM . W_ho projection\n"
        "  --dspark-rows <block|d1>  Draft noise-block rows: block_size (default) or draft-n + 1\n"
        "  --dspark-no-graph         Disable the draft / inject CUDA Graphs\n"
        "  --dspark-fuse <0|1|2>     Feature fuse variant (0 softmax rows, 1 softmax cols, 2 linear)\n"
        "  --dspark-markov <0|1>     Markov head (0 off, 1 on)\n"
        "  --dspark-extra <0|1>      Markov joint 4th input (0 dspark feature, 1 anchor embedding)\n"
        "  --dspark-prenorm          RMS-normalize target features before fusing\n"
        "  --dspark-embnorm          Apply target tok_norm to the anchor embedding\n"
        "  --eval-dump <path>        dspark-eval: write one JSON line per draft block\n"
        "  --ngram-dump <path>       ngram-eval: write one JSON line per target step\n"
        "  --mmproj <path>           Vision projector GGUF path (mmproj-F16.gguf)\n"
        "  --image <path>            Input image file for multimodal run / verify-logits (repeatable)\n"
        "  --vision-fp16-accum       Enable FP16 accumulation for ViT block GEMMs (default: FP32)\n"
        "  --api-key <key>           serve: require Authorization: Bearer <key> on HTTP endpoints\n"
        "  --allow-image-urls        serve: fetch http(s):// image URLs (off by default; private, loopback and\n"
        "                            link-local addresses are always refused)\n"
        "  --image-url-timeout <sec> serve: total fetch timeout per image URL, redirects included (1..120, default 15)\n",
        prog);
}

struct CliArgs {
    std::string model;
    std::string model2;
    std::string mode = "run";
    std::string prompt = "Explain the key idea of looped transformer architectures concisely.";
    std::string raw_tokens;
    bool chat = false;
    int max_tokens = 128;
    int n_prompt = 512;
    int reps = 3;
    int max_ctx = 16384;
    int prefill_chunk = 512;
    bool ctx_set = false;
    bool chunk_set = false;
    int max_batch = 1;
    int paged_kv = -1; // -1: on iff max_batch > 1
    int kv_pool_mb = 0;
    int batch = 0;
    KVCacheType kv_type = KVCacheType::F16;
    SamplerParams sampler;
    LoadOptions load_opts;
    int override_passes = -1;
    int override_topk = -1;
    std::string override_json;
    std::string steering_vec;
    float steering_scale = 0.0f;
    int steering_layer = 24;
    bool use_cuda_graph = true;
    bool tiled_attn = true;
    bool prefill_fp32_accum = false;
    int prefix_cache_slots = 4;
    std::string dump_logits;
    std::string corpus;
    std::string compare_logits;
    std::string quality_json;
    std::string nll_out;
    quality::LogitDType logits_dtype = quality::LogitDType::F16;
    int bootstrap_n = 2000;
    int verify_decode = 0;
    bool quiet = false;
    std::string draft_model;
    DSparkOptions dspark;
    bool draft_n_set = false; // --draft-n given: overrides the DFlash2 default too
    DFlash2Options dflash2;
    std::string eval_dump;
    std::string ngram_dump;
    std::string dump_out;
    std::string host = "127.0.0.1";
    int port = 8089;
    std::string mmproj;
    std::vector<std::string> images;
    bool vision_fp16_accum = false;
    std::string api_key;
    inkling::ImageFetchConfig image_fetch;
};

CliArgs parse_args(int argc, char** argv) {
    CliArgs a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + k);
            return argv[++i];
        };
        if (k == "--help" || k == "-h") { print_usage(argv[0]); std::exit(0); }
        else if (k == "--version" || k == "-v") {
            std::printf("sumer-inkling2-mini-2080ti22g %s\n", INKLING_ENGINE_VERSION);
            std::exit(0);
        }
        else if (k == "--model" || k == "-m") a.model = next();
        else if (k == "--model2") a.model2 = next();
        else if (k == "--mode") a.mode = next();
        else if (k == "--prompt") a.prompt = next();
        else if (k == "--raw-tokens") a.raw_tokens = next();
        else if (k == "--chat") a.chat = true;
        else if (k == "-n" || k == "--max-tokens") a.max_tokens = std::stoi(next());
        else if (k == "-p" || k == "--n-prompt") a.n_prompt = std::stoi(next());
        else if (k == "-r" || k == "--reps") a.reps = std::stoi(next());
        else if (k == "--ctx") { a.max_ctx = std::stoi(next()); a.ctx_set = true; }
        else if (k == "--chunk") { a.prefill_chunk = std::stoi(next()); a.chunk_set = true; }
        else if (k == "--max-batch") a.max_batch = std::stoi(next());
        else if (k == "--paged-kv") a.paged_kv = 1;
        else if (k == "--no-paged-kv") a.paged_kv = 0;
        else if (k == "--kv-pool-mb") a.kv_pool_mb = std::stoi(next());
        else if (k == "--kv-dtype") a.kv_type = parse_kv_cache_type(next());
        else if (k == "--batch") a.batch = std::stoi(next());
        else if (k == "--temp") a.sampler.temperature = std::stof(next());
        else if (k == "--top-k-sample") a.sampler.top_k = std::stoi(next());
        else if (k == "--top-p") a.sampler.top_p = std::stof(next());
        else if (k == "--min-p") a.sampler.min_p = std::stof(next());
        else if (k == "--seed") a.sampler.seed = std::stoull(next());
        else if (k == "--ctrl-dtype") {
            std::string d = next();
            a.load_opts.ctrl_dtype = (d == "fp16" || d == "f16") ? ScalarDType::F16 : ScalarDType::F32;
        }
        else if (k == "--router-dtype") {
            std::string d = next();
            a.load_opts.router_dtype = (d == "fp16" || d == "f16") ? ScalarDType::F16 : ScalarDType::F32;
        }
        else if (k == "--loop-passes") a.override_passes = std::stoi(next());
        else if (k == "--top-k") a.override_topk = std::stoi(next());
        else if (k == "--override-config") a.override_json = next();
        else if (k == "--steering-vec") a.steering_vec = next();
        else if (k == "--steering-scale") a.steering_scale = std::stof(next());
        else if (k == "--steering-layer") a.steering_layer = std::stoi(next());
        else if (k == "--no-cuda-graph") a.use_cuda_graph = false;
        else if (k == "--no-tiled-attn") a.tiled_attn = false;
        else if (k == "--prefill-fp32-accum") a.prefill_fp32_accum = true;
        else if (k == "--prefix-cache-slots") a.prefix_cache_slots = std::stoi(next());
        else if (k == "--dump-logits") a.dump_logits = next();
        else if (k == "--corpus") a.corpus = next();
        else if (k == "--compare-logits") a.compare_logits = next();
        else if (k == "--quality-json") a.quality_json = next();
        else if (k == "--nll-out") a.nll_out = next();
        else if (k == "--logits-dtype") a.logits_dtype = quality::parse_logit_dtype(next());
        else if (k == "--bootstrap-n") a.bootstrap_n = std::stoi(next());
        else if (k == "--verify-decode") a.verify_decode = std::stoi(next());
        else if (k == "--quiet") a.quiet = true;
        else if (k == "--draft-model") a.draft_model = next();
        else if (k == "--ngram-dump") a.ngram_dump = next();
        else if (k == "--dump-out") a.dump_out = next();
        else if (k == "--draft-n") { a.dspark.max_draft = std::stoi(next()); a.draft_n_set = true; }
        else if (k == "--dspark-fuse") a.dspark.fuse_mode = std::stoi(next());
        else if (k == "--dspark-markov") a.dspark.markov_mode = std::stoi(next());
        else if (k == "--dspark-extra") a.dspark.joint_extra = std::stoi(next());
        else if (k == "--dspark-prenorm") a.dspark.norm_features = true;
        else if (k == "--dspark-embnorm") a.dspark.embed_norm = true;
        else if (k == "--dspark-no-embnorm") a.dspark.embed_norm = false;
        else if (k == "--dspark-rope") a.dspark.rope_mode = std::stoi(next());
        else if (k == "--dspark-swap") a.dspark.joint_swap = true;
        else if (k == "--dspark-rescore") a.dspark.rescore_k = std::stoi(next());
        else if (k == "--dspark-mhid") a.dspark.markov_hidden = std::stoi(next());
        else if (k == "--dspark-rows") {
            std::string v = next();
            if (v != "block" && v != "d1") throw std::runtime_error("--dspark-rows expects block or d1");
            a.dspark.block_rows = (v == "d1") ? 1 : 0;
        }
        else if (k == "--dspark-no-graph") a.dspark.use_graph = false;
        else if (k == "--eval-dump") a.eval_dump = next();
        else if (k == "--dspark-no-lowrank") a.dspark.lowrank = false;
        else if (k == "--draft-adaptive") a.dspark.adaptive = true;
        else if (k == "--no-draft-adaptive") a.dspark.adaptive = false;
        else if (k == "--draft-conf") a.dspark.conf_threshold = std::stof(next());
        else if (k == "--draft-probe") a.dspark.probe_interval = std::stoi(next());
        else if (k == "--draft-lm-nvfp4") a.dflash2.lm_nvfp4 = 1;
        else if (k == "--no-draft-lm-nvfp4") a.dflash2.lm_nvfp4 = 0;
        else if (k == "--host") a.host = next();
        else if (k == "--port") a.port = std::stoi(next());
        else if (k == "--mmproj") a.mmproj = next();
        else if (k == "--image") a.images.push_back(next());
        else if (k == "--vision-fp16-accum") a.vision_fp16_accum = true;
        else if (k == "--api-key") a.api_key = next();
        else if (k == "--allow-image-urls") a.image_fetch.enabled = true;
        else if (k == "--image-url-timeout") {
            const int t = std::stoi(next());
            if (t < 1 || t > 120) throw std::runtime_error("--image-url-timeout must be in [1, 120] seconds");
            a.image_fetch.timeout_sec = t;
        }
        else throw std::runtime_error("Unknown option: " + k);
    }
    if (a.model.empty()) throw std::runtime_error("--model is required");
    if (!a.images.empty() && a.mmproj.empty()) {
        throw std::runtime_error("--image requires --mmproj <path>");
    }
    if (!a.images.empty() && !a.raw_tokens.empty()) {
        throw std::runtime_error("--image cannot be combined with --raw-tokens");
    }
    if (a.max_batch < 1 || a.max_batch > InklingEngine::kMaxBatch) {
        throw std::runtime_error("--max-batch must be in [1, " + std::to_string(InklingEngine::kMaxBatch) + "]");
    }
    if (!a.quality_json.empty() && a.compare_logits.empty()) {
        throw std::runtime_error("--quality-json requires --compare-logits <ref.bin>");
    }
    if (a.mode == "nll" && !a.dump_logits.empty() && !a.compare_logits.empty()) {
        throw std::runtime_error("--dump-logits and --compare-logits are separate runs (one model per process)");
    }
    if (a.bootstrap_n < 1) throw std::runtime_error("--bootstrap-n must be >= 1");
    if (a.paged_kv < 0) a.paged_kv = a.max_batch > 1 ? 1 : 0;
    if (a.kv_pool_mb < 0) throw std::runtime_error("--kv-pool-mb must be >= 0");
    if (a.max_batch > 1) {
        // K/V scales with slots x context. Measured on the 22 GB 2080 Ti under WSL2: the CUDA context reserves
        // 1.2 GiB and the weights 16.6 GiB, leaving ~4.3 GiB; per slot the K/V is 48 layers x ring x 4 KiB, where a
        // context <= n_swa (1024) needs no SWA slack. 16 x 2048 (264 MiB/slot) would spill to system RAM.
        // Quantized caches scale those defaults by what still fits the same ~4.3 GiB (INT8 0.53x, INT4 0.31x bytes).
        // Paged K/V draws every slot's rows from one pool, so a long sequence can use what short ones leave:
        // the per-slot context stays at the single-sequence default.
        if (!a.ctx_set && a.paged_kv == 0) {
            const int tier = a.max_batch <= 8 ? 0 : a.max_batch <= 16 ? 1 : 2;
            static constexpr int kDefaultCtx[3][3] = {{4096, 1024, 512}, {8192, 4096, 1024}, {16384, 8192, 4096}};
            a.max_ctx = kDefaultCtx[static_cast<int>(a.kv_type)][tier];
        }
        if (!a.chunk_set && a.max_batch >= 16) a.prefill_chunk = 256;
    }
    if (a.batch == 0) a.batch = a.max_batch;
    return a;
}

std::vector<int32_t> parse_csv_tokens(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

int argmax_vec(const std::vector<float>& v) {
    return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
}

void print_top5(const std::vector<float>& logits, const InklingTokenizer& tok) {
    std::vector<int> idx(logits.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    for (int i = 0; i < 5; ++i) {
        int id = idx[i];
        std::string s = tok.decode_token(id);
        for (char& c : s) {
            if (c == '\n') c = ' ';
        }
        std::printf("  top%d: id=%d logit=%.4f text='%s'\n", i + 1, id, logits[id], s.c_str());
    }
}

struct LoadedModel {
    std::unique_ptr<GGUFFile> gguf;
    InklingConfig cfg;
    InklingTokenizer tok;
    InklingWeights weights;
};

LoadedModel load_model(const std::string& path, const CliArgs& a) {
    LoadedModel m;
    auto t0 = std::chrono::steady_clock::now();
    m.gguf = std::make_unique<GGUFFile>(path);
    m.cfg = InklingConfig::from_gguf(*m.gguf);
    if (a.override_passes > 0) m.cfg.n_passes = a.override_passes;
    if (a.override_topk > 0) m.cfg.n_expert_used = a.override_topk;
    if (!a.override_json.empty()) m.cfg.apply_json_override(a.override_json);
    m.cfg.recompute_logical_layers();

    m.tok = InklingTokenizer::from_gguf(*m.gguf);
    m.weights = InklingWeights::load_from_gguf(*m.gguf, m.cfg, a.load_opts);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (!a.quiet) {
        std::printf("[Load] %s (%.1f ms, weights VRAM=%.2f GB)\n",
                    m.cfg.summary().c_str(), ms, m.weights.total_vram_bytes / (1024.0 * 1024.0 * 1024.0));
    }
    return m;
}

EngineOptions make_engine_opts(const CliArgs& a) {
    EngineOptions eo;
    eo.max_context = a.max_ctx;
    eo.prefill_chunk = a.prefill_chunk;
    eo.use_cuda_graph = a.use_cuda_graph;
    eo.tiled_prefill_attn = a.tiled_attn;
    eo.prefill_fp32_accum = a.prefill_fp32_accum;
    eo.max_batch = a.max_batch;
    eo.kv_type = a.kv_type;
    eo.paged_kv = a.paged_kv == 1;
    eo.kv_pool_mb = a.kv_pool_mb;
    if (!a.draft_model.empty()) {
        // The draft (~1.3 GiB: its K/V cache, the low-rank head and workspaces) is loaded after the engine; with
        // max_batch > 1 the scheduler runs it on whichever request decodes alone.
        eo.enable_speculative = true;
        eo.kv_pool_extra_reserve_bytes = size_t(1600) << 20;
    }
    eo.steering_vec_path = a.steering_vec;
    eo.steering_scale = a.steering_scale;
    eo.steering_layer = a.steering_layer;
    return eo;
}

DraftModel* g_draft = nullptr;

void print_ids_digest(const std::vector<int32_t>& ids) {
    uint64_t h = 1469598103934665603ULL;
    for (int32_t v : ids) {
        h ^= static_cast<uint32_t>(v);
        h *= 1099511628211ULL;
    }
    std::printf("[ids] n=%zu fnv1a=%016llx first=", ids.size(), static_cast<unsigned long long>(h));
    for (size_t i = 0; i < std::min<size_t>(ids.size(), 12); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
    std::printf("\n");
}

// Speculative decoding through the shared draft/verify loop (dspark.cpp). Greedy output equals the plain
// decode loop token for token; temperature > 0 samples the target distribution exactly.
int run_speculative(LoadedModel& m, InklingEngine& engine, const CliArgs& args, int32_t first_tok) {
    DraftModel& dsp = *g_draft;
    std::vector<int32_t> gen_ids;
    auto td0 = std::chrono::steady_clock::now();
    DSparkStats st = speculative_generate(engine, dsp, first_tok, args.max_tokens, args.sampler, [&](int32_t t) {
        if (t == m.tok.eos_id() || t == m.tok.eot_id()) return false;
        gen_ids.push_back(t);
        std::string piece = m.tok.decode_token(t);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
        return true;
    });
    auto td1 = std::chrono::steady_clock::now();
    const double tg_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    std::printf("\n\n--- Generated %zu tokens in %.2f ms (%.2f t/s) [speculative] ---\n", gen_ids.size(), tg_ms,
                tg_ms > 0.0 ? (gen_ids.size() * 1000.0 / tg_ms) : 0.0);
    const int64_t all_steps = st.steps + st.decode_steps;
    std::printf("[DSpark] steps=%lld decode_steps=%lld drafted=%lld accepted=%lld mean_accept=%.3f tokens/step=%.3f "
                "draft=%.2f ms/step verify=%.2f ms/step decode=%.2f ms/step\n",
                static_cast<long long>(st.steps), static_cast<long long>(st.decode_steps),
                static_cast<long long>(st.drafted), static_cast<long long>(st.accepted),
                st.steps ? static_cast<double>(st.accepted) / st.steps : 0.0,
                all_steps ? static_cast<double>(gen_ids.size()) / all_steps : 0.0,
                st.draft_calls ? st.draft_ms / st.draft_calls : 0.0,
                st.steps ? st.verify_ms / st.steps : 0.0, st.decode_steps ? st.decode_ms / st.decode_steps : 0.0);
    print_ids_digest(gen_ids);
    return 0;
}

// True when the UTF-8 text holds a code point >= U+3040 (kana, CJK, fullwidth, ...). Malformed sequences are skipped
// byte by byte and a truncated one ends the scan, so a token piece holding only part of a character counts as non-ja.
bool has_ja_codepoint(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        int len = 0;
        uint32_t cp = 0;
        if (c < 0x80) { ++i; continue; }
        if ((c & 0xE0) == 0xC0) { len = 2; cp = c & 0x1Fu; }
        else if ((c & 0xF0) == 0xE0) { len = 3; cp = c & 0x0Fu; }
        else if ((c & 0xF8) == 0xF0) { len = 4; cp = c & 0x07u; }
        else { ++i; continue; }
        if (i + len > s.size()) return false;
        bool ok = true;
        for (int k = 1; k < len; ++k) {
            const unsigned char cc = static_cast<unsigned char>(s[i + k]);
            if ((cc & 0xC0) != 0x80) { ok = false; break; }
            cp = (cp << 6) | (cc & 0x3Fu);
        }
        if (!ok) { ++i; continue; }
        if (cp >= 0x3040) return true;
        i += len;
    }
    return false;
}

// Channel of the chat format a token is generated in (ChannelSplitter's modes, openai_api.cpp): the prompt's
// <|message_model|> opens a header, <|content_thinking|> / <|content_text|> switch to thinking / content, and
// <|message_model|> / <|end_message|> / the tool-invoke tokens leave both ("other"). A prompt without any of these
// (no --chat) stays in content.
struct EvalPhaseTracker {
    enum Phase { Thinking = 0, Content = 1, Other = 2 };
    ChatTokenIds ids;
    Phase phase = Content;
    void feed(int32_t t) {
        if (t == ids.thinking) phase = Thinking;
        else if (t == ids.text) phase = Content;
        else if (t == ids.model || t == ids.end_msg || t == ids.invoke_json || t == ids.invoke_text) phase = Other;
    }
    static const char* name(Phase p) { return p == Thinking ? "thinking" : (p == Content ? "content" : "other"); }
};

struct EvalBucket {
    int64_t n = 0, sum = 0, sum3 = 0;
    int64_t hist[16] = {};
    void add(int a) {
        ++n;
        sum += a;
        sum3 += std::min(a, 3);
        ++hist[a];
    }
    void add(const EvalBucket& o) {
        n += o.n;
        sum += o.sum;
        sum3 += o.sum3;
        for (int i = 0; i < 16; ++i) hist[i] += o.hist[i];
    }
    void print(const char* name, int D) const {
        std::printf("[DSpark eval bucket] %-16s blocks=%lld mean=%.4f mean_d3=%.4f hist:", name, static_cast<long long>(n),
                    n ? static_cast<double>(sum) / n : 0.0, n ? static_cast<double>(sum3) / n : 0.0);
        for (int a = 0; a <= D; ++a) std::printf(" %d:%lld", a, static_cast<long long>(hist[a]));
        std::printf("\n");
    }
};

void json_escape_into(std::string& out, const std::string& s) {
    for (const char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (c == '"' || c == '\\') { out += '\\'; out += ch; }
        else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
        } else {
            out += ch;
        }
    }
}

// Offline draft quality: the target generates greedily; before every target step the draft proposes a
// block from the same context, and each proposal is scored against the tokens the target then produced.
// Block i (anchor gen[i] at position pos[i]) is bucketed by the target token gen[i + 1] it first has to match:
// its phase (the channel gen[i + 1] is generated in) and whether its text holds a code point >= U+3040. The greedy
// target sequence does not depend on the draft options, so --eval-dump files of two option sets pair block by block.
// Works with any draft model (load_draft_model); the --eval-dump lines carry the drafted tokens and their
// confidences before any adaptive cut (DFlash2 parity against the PyTorch reference dumps).
int run_dspark_eval(LoadedModel& m, InklingEngine& engine, const CliArgs& args) {
    const std::unique_ptr<DraftModel> draft =
        load_draft_model(args.draft_model, engine, args.dspark, args.dflash2, args.draft_n_set);
    DraftModel& dsp = *draft;
    std::printf("[DSpark] %s\n", dsp.summary().c_str());
    std::ofstream dump;
    if (!args.eval_dump.empty()) {
        dump.open(args.eval_dump, std::ios::binary | std::ios::trunc);
        if (!dump) throw std::runtime_error("--eval-dump: cannot open " + args.eval_dump);
    }
    engine.set_chunk_callback([&](int pos0, int n) { dsp.inject(pos0, 0, n); });
    const std::string full_prompt = args.chat ? m.tok.format_chat({user_message(args.prompt)}) : args.prompt;
    std::vector<int32_t> prompt_toks = args.raw_tokens.empty() ? m.tok.encode(full_prompt) : parse_csv_tokens(args.raw_tokens);
    std::vector<float> logits;
    engine.reset();
    engine.prefill(prompt_toks, &logits);
    int32_t anchor = argmax_vec(logits);
    std::vector<int32_t> gen{anchor};
    std::vector<std::vector<int32_t>> proposals;
    std::vector<std::vector<float>> confs;
    std::vector<int> block_pos;
    for (int step = 0; step < args.max_tokens; ++step) {
        const int pos = engine.current_pos();
        block_pos.push_back(pos);
        const DraftBlock& blk = dsp.draft_block(anchor, pos);
        proposals.push_back(blk.tokens);
        confs.push_back(blk.conf);
        anchor = engine.decode_step(anchor, args.sampler, nullptr);
        dsp.inject(pos, 0, 1);
        gen.push_back(anchor);
        if (anchor == m.tok.eos_id() || anchor == m.tok.eot_id()) break;
    }
    engine.set_chunk_callback(nullptr);
    std::vector<int32_t> flat;
    for (const auto& pr : proposals) flat.insert(flat.end(), pr.begin(), pr.end());
    std::printf("[DSpark eval] proposals ");
    print_ids_digest(flat);
    std::printf("[DSpark eval] target ");
    print_ids_digest(gen);

    EvalPhaseTracker tracker;
    tracker.ids = ChatTokenIds::from(m.tok);
    for (int32_t t : prompt_toks) tracker.feed(t);
    tracker.feed(gen[0]);
    EvalBucket all, buckets[3][2]; // [phase][ja]
    const int D = dsp.max_draft();
    std::string line;
    for (size_t i = 0; i < proposals.size(); ++i) {
        int a = 0;
        while (a < D && i + 1 + a < gen.size() && proposals[i][a] == gen[i + 1 + a]) ++a;
        const EvalPhaseTracker::Phase ph = tracker.phase; // after gen[0..i]: the channel gen[i + 1] is generated in
        const int32_t tgt = i + 1 < gen.size() ? gen[i + 1] : -1;
        const bool ja = tgt >= 0 && has_ja_codepoint(m.tok.decode_token(tgt));
        all.add(a);
        buckets[ph][ja ? 1 : 0].add(a);
        if (dump.is_open()) {
            line.clear();
            line += "{\"idx\":" + std::to_string(i) + ",\"pos\":" + std::to_string(block_pos[i]) + ",\"bucket\":\"";
            json_escape_into(line, std::string(EvalPhaseTracker::name(ph)) + (ja ? "/ja" : "/non-ja"));
            line += "\",\"phase\":\"" + std::string(EvalPhaseTracker::name(ph)) + "\",\"ja\":" + (ja ? "true" : "false") +
                    ",\"accepted\":" + std::to_string(a) + ",\"accepted_d3\":" + std::to_string(std::min(a, 3)) +
                    ",\"target_tok\":" + std::to_string(tgt) +
                    ",\"draft_tok0\":" + std::to_string(proposals[i].empty() ? -1 : proposals[i][0]) + ",\"drafted\":[";
            for (size_t k = 0; k < proposals[i].size(); ++k) line += (k ? "," : "") + std::to_string(proposals[i][k]);
            line += "],\"conf\":[";
            for (size_t k = 0; k < confs[i].size(); ++k) {
                char buf[24];
                std::snprintf(buf, sizeof(buf), "%s%.6g", k ? "," : "", static_cast<double>(confs[i][k]));
                line += buf;
            }
            line += "]}\n";
            dump << line;
        }
        if (tgt >= 0) tracker.feed(tgt);
    }
    if (dump.is_open()) {
        dump.flush();
        if (!dump) throw std::runtime_error("--eval-dump: write failed for " + args.eval_dump);
    }
    const double mean = all.n ? static_cast<double>(all.sum) / all.n : 0.0;
    std::printf("[DSpark eval] blocks=%zu mean_accepted_drafts=%.3f (tokens/verify=%.3f) hist:", proposals.size(), mean, mean + 1.0);
    for (int a = 0; a <= D; ++a) std::printf(" %d:%lld", a, static_cast<long long>(all.hist[a]));
    std::printf("\n");
    std::printf("[DSpark eval] mean_d3=%.4f (accepted capped at 3)\n", all.n ? static_cast<double>(all.sum3) / all.n : 0.0);
    all.print("all", D);
    buckets[EvalPhaseTracker::Thinking][0].print("thinking/non-ja", D);
    buckets[EvalPhaseTracker::Thinking][1].print("thinking/ja", D);
    buckets[EvalPhaseTracker::Content][0].print("content/non-ja", D);
    buckets[EvalPhaseTracker::Content][1].print("content/ja", D);
    EvalBucket content = buckets[EvalPhaseTracker::Content][0];
    content.add(buckets[EvalPhaseTracker::Content][1]);
    content.print("content", D);
    EvalBucket other = buckets[EvalPhaseTracker::Other][0];
    other.add(buckets[EvalPhaseTracker::Other][1]);
    other.print("other", D);
    if (!args.quiet) {
        for (size_t i = 0; i < std::min<size_t>(proposals.size(), 6); ++i) {
            std::string pr, gt;
            for (int32_t t : proposals[i]) pr += m.tok.decode_token(t);
            for (size_t j = i + 1; j < std::min(gen.size(), i + 1 + D); ++j) gt += m.tok.decode_token(gen[j]);
            for (char& c : pr) if (c == '\n') c = ' ';
            for (char& c : gt) if (c == '\n') c = ' ';
            std::printf("  block %zu: draft='%s' | target='%s'\n", i, pr.c_str(), gt.c_str());
        }
    }
    return 0;
}

// Offline suffix-lookup draft quality: the target generates greedily (the same tokens as `--mode run --temp 0
// -n N`, so [ids] matches), then NgramEval scores every (m, d) prompt-lookup drafter against it.
int run_ngram_eval(LoadedModel& m, InklingEngine& engine, const CliArgs& args) {
    const std::string full_prompt = args.chat ? m.tok.format_chat({user_message(args.prompt)}) : args.prompt;
    std::vector<int32_t> prompt_toks = args.raw_tokens.empty() ? m.tok.encode(full_prompt) : parse_csv_tokens(args.raw_tokens);
    std::vector<float> logits;
    engine.reset();
    engine.prefill(prompt_toks, &logits);
    SamplerParams sp = args.sampler;
    sp.temperature = 0.0f;
    const auto is_end = [&](int32_t t) { return t == m.tok.eos_id() || t == m.tok.eot_id(); };
    std::vector<int32_t> gen{argmax_vec(logits)};
    while (!is_end(gen.back()) && static_cast<int>(gen.size()) < args.max_tokens) {
        gen.push_back(engine.decode_step(gen.back(), sp, nullptr));
    }
    const ChatTokenIds ids = ChatTokenIds::from(m.tok);
    const NgramChannelIds ch{ids.thinking, ids.text, ids.model, ids.end_msg};
    const auto steps = NgramEval::evaluate(prompt_toks, gen, args.chat, ch, [&](int32_t t) { return m.tok.decode_token(t); });
    std::printf("[Ngram eval] prompt=%zu gen=%zu\n", prompt_toks.size(), gen.size());
    NgramEval::print_report(stdout, steps);
    print_ids_digest(std::vector<int32_t>(gen.begin(), gen.end() - (is_end(gen.back()) ? 1 : 0)));
    if (!args.ngram_dump.empty() && !NgramEval::write_jsonl(args.ngram_dump, steps)) {
        throw std::runtime_error("cannot write --ngram-dump " + args.ngram_dump);
    }
    return 0;
}

// Offline draft research (DFlash2 evaluation): the target generates greedily exactly as dspark-eval does (same blocks,
// same [ids]); every position's 4 draft features (inputs of target layers 5 / 23 / 41 = outputs of logical steps
// 4 / 22 / 40, and the final hidden = target layer 48, dspark.cpp feature_steps_) are written to <prefix>.f32 as
// [P + G - 1][4][n_embd] float32, so row t feeds the LM head prediction of seq[t + 1] (seq = prompt + gen).
int run_dump_features(LoadedModel& m, InklingEngine& engine, const CliArgs& args) {
    if (args.dump_out.empty()) throw std::runtime_error("--dump-out <prefix> required for dump-features");
    const int E = engine.config().n_embd;
    const int steps[3] = {4, 22, 40};
    std::vector<float> feats;
    auto grab = [&](int n) {
        const size_t base = feats.size();
        feats.resize(base + static_cast<size_t>(n) * 4 * E);
        std::vector<float> tmp(static_cast<size_t>(n) * E);
        for (int k = 0; k < 4; ++k) {
            const float* src = k < 3 ? engine.layer_output_ptr(steps[k]) : engine.final_hidden_ptr();
            CUDA_CHECK(cudaMemcpyAsync(tmp.data(), src, tmp.size() * sizeof(float), cudaMemcpyDeviceToHost, engine.stream()));
            CUDA_CHECK(cudaStreamSynchronize(engine.stream()));
            for (int r = 0; r < n; ++r)
                std::memcpy(&feats[base + (static_cast<size_t>(r) * 4 + k) * E], &tmp[static_cast<size_t>(r) * E], E * sizeof(float));
        }
    };
    struct TapGuard {
        InklingEngine& e;
        bool prev;
        ~TapGuard() { e.set_final_hidden_tap(prev); e.set_chunk_callback(nullptr); }
    } guard{engine, engine.final_hidden_tap()};
    engine.set_final_hidden_tap(true);
    engine.set_chunk_callback([&](int, int n) { grab(n); });
    const std::string full_prompt = args.chat ? m.tok.format_chat({user_message(args.prompt)}) : args.prompt;
    std::vector<int32_t> prompt_toks = args.raw_tokens.empty() ? m.tok.encode(full_prompt) : parse_csv_tokens(args.raw_tokens);
    std::vector<float> logits;
    engine.reset();
    engine.prefill(prompt_toks, &logits);
    engine.set_chunk_callback(nullptr);
    int32_t anchor = argmax_vec(logits);
    std::vector<int32_t> gen{anchor};
    for (int step = 0; step < args.max_tokens; ++step) {
        anchor = engine.decode_step(anchor, args.sampler, nullptr);
        grab(1);
        gen.push_back(anchor);
        if (anchor == m.tok.eos_id() || anchor == m.tok.eot_id()) break;
    }
    std::printf("[Dump] target ");
    print_ids_digest(gen);
    std::ofstream bin(args.dump_out + ".f32", std::ios::binary | std::ios::trunc);
    bin.write(reinterpret_cast<const char*>(feats.data()), static_cast<std::streamsize>(feats.size() * sizeof(float)));
    EvalPhaseTracker tracker;
    tracker.ids = ChatTokenIds::from(m.tok);
    for (int32_t t : prompt_toks) tracker.feed(t);
    tracker.feed(gen[0]);
    std::string j = "{\"prompt_len\":" + std::to_string(prompt_toks.size()) + ",\"n_embd\":" + std::to_string(E) +
                    ",\"n_rows\":" + std::to_string(feats.size() / (4 * E)) + ",\"feature_layers\":[5,23,41,48]";
    auto arr = [&](const char* name, const std::vector<int32_t>& v) {
        j += std::string(",\"") + name + "\":[";
        for (size_t i = 0; i < v.size(); ++i) j += (i ? "," : "") + std::to_string(v[i]);
        j += "]";
    };
    arr("prompt_tokens", prompt_toks);
    arr("gen_tokens", gen);
    std::string phases = ",\"phase\":[", jas = ",\"ja\":[";
    for (size_t i = 0; i + 1 < gen.size(); ++i) { // block i is bucketed by gen[i + 1], as in dspark-eval
        phases += std::string(i ? "," : "") + "\"" + EvalPhaseTracker::name(tracker.phase) + "\"";
        jas += std::string(i ? "," : "") + (has_ja_codepoint(m.tok.decode_token(gen[i + 1])) ? "true" : "false");
        tracker.feed(gen[i + 1]);
    }
    j += phases + "]" + jas + "]}\n";
    std::ofstream js(args.dump_out + ".json", std::ios::binary | std::ios::trunc);
    js << j;
    if (!bin || !js) throw std::runtime_error("--dump-out: write failed for " + args.dump_out);
    std::printf("[Dump] prompt=%zu gen=%zu rows=%zu -> %s.{f32,json}\n", prompt_toks.size(), gen.size(),
                feats.size() / (4 * E), args.dump_out.c_str());
    return 0;
}

// N sequences: prefill N distinct P-token prompts slot by slot, then G decode_batch steps over all of them.
int run_bench_batch(InklingEngine& engine, const CliArgs& args) {
    const int N = args.batch;
    const int P = args.n_prompt;
    const int G = args.max_tokens;
    if (N < 1 || N > engine.max_batch()) {
        throw std::runtime_error("--batch must be in [1, --max-batch=" + std::to_string(engine.max_batch()) + "]");
    }
    if (P < 1 || P + G + 1 > engine.max_context()) throw std::runtime_error("bench-batch: -p + -n exceeds --ctx");
    const int vocab = engine.config().n_vocab_unpadded;
    auto prompt_for = [&](int s) {
        std::vector<int32_t> t(P);
        // distinct, vocabulary-spread prompts per slot (different routing / K/V per sequence)
        for (int i = 0; i < P; ++i) t[i] = 1000 + static_cast<int32_t>((static_cast<int64_t>(s) * 7919 + i * 104729) % (vocab - 2000));
        return t;
    };
    std::vector<int> slots(N);
    std::iota(slots.begin(), slots.end(), 0);
    std::vector<SamplerParams> samplers(N, args.sampler);
    std::vector<int32_t> toks(N), out;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms_since = [&](auto t0) { return std::chrono::duration<double, std::milli>(now() - t0).count(); };

    // warmup: lazy module loading, cuBLAS handles, (B=1) graph capture
    engine.reset();
    for (int s = 0; s < N; ++s) engine.prefill_slot(s, std::vector<int32_t>(16, 1000 + s));
    for (int i = 0; i < 3; ++i) engine.decode_batch(slots, std::vector<int32_t>(N, 1000), samplers, out);

    double sum_pp = 0, sum_step = 0;
    for (int r = 0; r < args.reps; ++r) {
        engine.reset();
        std::vector<float> lg;
        const auto tp = now();
        for (int s = 0; s < N; ++s) {
            engine.prefill_slot(s, prompt_for(s), &lg);
            toks[s] = static_cast<int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
        }
        const double pp_ms = ms_since(tp);
        const auto td = now();
        for (int g = 0; g < G; ++g) {
            for (int s = 0; s < N; ++s) samplers[s].seed = args.sampler.seed + static_cast<uint64_t>(g) * 1315423911ULL + s;
            engine.decode_batch(slots, toks, samplers, out);
            toks = out;
        }
        const double dec_ms = ms_since(td);
        const double step = dec_ms / G;
        sum_pp += N * P * 1000.0 / pp_ms;
        sum_step += step;
        std::printf("  rep %d: B=%d | pp_total %.2f t/s (%d x %d tokens, %.1f ms) | decode_step %.2f ms/step | "
                    "per_seq %.2f t/s | aggregate %.2f t/s\n",
                    r + 1, N, N * P * 1000.0 / pp_ms, N, P, pp_ms, step, 1000.0 / step, N * 1000.0 / step);
    }
    const double step = sum_step / args.reps;
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    std::printf("[Bench-Batch Avg] B=%d | pp_total %.2f t/s | decode_step %.2f ms/step | per_seq %.2f t/s | "
                "aggregate %.2f t/s | max_batch=%d ctx=%d chunk=%d kv_dtype=%s | device used %.0f MiB\n",
                N, sum_pp / args.reps, step, 1000.0 / step, N * 1000.0 / step, engine.max_batch(),
                engine.max_context(), engine.prefill_chunk(), kv_cache_type_name(engine.kv_type()), (tot - fr) / (1024.0 * 1024.0));
    return 0;
}

int run_compare_models(const CliArgs& args) {
    if (args.model2.empty()) throw std::runtime_error("--model2 required for compare-models");
    std::vector<int32_t> prompt_toks;
    std::vector<float> logits1, logits1_nocg;
    {
        LoadedModel m1 = load_model(args.model, args);
        prompt_toks = args.raw_tokens.empty()
            ? m1.tok.encode(args.chat ? m1.tok.format_chat({user_message(args.prompt)}) : args.prompt)
            : parse_csv_tokens(args.raw_tokens);
        {
            EngineOptions eo = make_engine_opts(args);
            InklingEngine eng(m1.weights, eo);
            eng.prefill(prompt_toks, &logits1);
            if (args.max_tokens > 0) {
                int32_t next_tok = argmax_vec(logits1);
                eng.decode_step(next_tok, args.sampler, &logits1);
            }
        }
        {
            EngineOptions eo = make_engine_opts(args);
            eo.use_cuda_graph = false;
            InklingEngine eng(m1.weights, eo);
            eng.prefill(prompt_toks, &logits1_nocg);
            if (args.max_tokens > 0) {
                int32_t next_tok = argmax_vec(logits1_nocg);
                eng.decode_step(next_tok, args.sampler, &logits1_nocg);
            }
        }
        std::printf("[CUDA Graph ON vs OFF] cos=%.8f top1_match=%d (%d vs %d)\n",
                    cosine_sim(logits1, logits1_nocg),
                    argmax_vec(logits1) == argmax_vec(logits1_nocg) ? 1 : 0,
                    argmax_vec(logits1), argmax_vec(logits1_nocg));
        print_top5(logits1, m1.tok);
    } // m1 destroys and frees all 17.6 GB VRAM cleanly before loading m2

    LoadedModel m2 = load_model(args.model2, args);
    std::vector<float> logits2;
    {
        EngineOptions eo = make_engine_opts(args);
        InklingEngine eng2(m2.weights, eo);
        eng2.prefill(prompt_toks, &logits2);
        if (args.max_tokens > 0) {
            int32_t next_tok = argmax_vec(logits2);
            eng2.decode_step(next_tok, args.sampler, &logits2);
        }
    }
    double max_diff = 0.0;
    for (size_t i = 0; i < logits1.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(static_cast<double>(logits1[i]) - logits2[i]));
    }
    std::printf("[Model1 vs Model2] cos=%.8f max_abs=%.6f top1_match=%d (%d vs %d)\n",
                cosine_sim(logits1, logits2), max_diff,
                argmax_vec(logits1) == argmax_vec(logits2) ? 1 : 0,
                argmax_vec(logits1), argmax_vec(logits2));
    print_top5(logits2, m2.tok);
    return 0;
}

// What main() prepares once for the modes below.
struct ModeContext {
    const CliArgs& args;
    LoadedModel& m;
    const std::unique_ptr<InklingVision>& vision;
    InklingEngine& engine;
};

int run_serve(const ModeContext& c) {
    const auto& [args, m, vision, engine] = c;
    std::string mname = m.cfg.model_name.empty() ? "Inkling-2-Mini" : m.cfg.model_name;
    std::unique_ptr<DraftModel> draft;
    if (!args.draft_model.empty()) {
        draft = load_draft_model(args.draft_model, engine, args.dspark, args.dflash2, args.draft_n_set);
        if (!args.quiet) std::printf("[DSpark] %s\n", draft->summary().c_str());
    }
    if (args.image_fetch.enabled && !vision) {
        std::fprintf(stderr, "[server] --allow-image-urls has no effect without --mmproj\n");
    }
    return inkling::run_http_server(engine, m.tok, mname, args.port, args.host, draft.get(),
                                    args.prefix_cache_slots, vision.get(), args.api_key, args.image_fetch);
}

void prepare_prompt(const ModeContext& c,
                    std::vector<int32_t>& prompt_toks,
                    std::vector<EncodedImage>& enc_imgs,
                    std::vector<EmbedOverride>& ovs) {
    const auto& [args, m, vision, engine] = c;
    if (args.images.empty()) {
        std::string full_prompt = args.chat ? m.tok.format_chat({user_message(args.prompt)}) : args.prompt;
        prompt_toks = args.raw_tokens.empty() ? m.tok.encode(full_prompt) : parse_csv_tokens(args.raw_tokens);
        return;
    }
    std::vector<int> counts;
    counts.reserve(args.images.size());
    enc_imgs.reserve(args.images.size());
    for (size_t i = 0; i < args.images.size(); ++i) {
        DecodedImage di = load_image_file(args.images[i]);
        const int orig_w = di.width, orig_h = di.height;
        if (vision->fit_image_to_limits(di) && !args.quiet) {
            std::printf("[Vision] image #%zu resized %dx%d -> %dx%d to fit %d ViT patches\n",
                        i, orig_w, orig_h, di.width, di.height, InklingVision::kMaxPatches);
        }
        auto te0 = std::chrono::steady_clock::now();
        EncodedImage ei = vision->encode(di);
        double ems = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
        if (!args.quiet) {
            std::printf("[Vision] image #%zu (%dx%d -> %dx%d = %d tokens, %.1f ms)\n",
                        i, di.width, di.height, ei.rows, ei.cols, ei.n_tokens, ems);
        }
        counts.push_back(ei.n_tokens);
        enc_imgs.push_back(std::move(ei));
    }
    ChatMessage cm;
    cm.role = "user";
    cm.content_is_parts = true;
    // Support optional `<image>` placeholders in --prompt; remaining images precede remaining text.
    size_t img_used = 0;
    size_t pos = 0;
    while (img_used < args.images.size()) {
        size_t found = args.prompt.find("<image>", pos);
        if (found == std::string::npos) break;
        if (found > pos) {
            cm.parts.push_back({ChatContentPart::Type::Text, args.prompt.substr(pos, found - pos), -1});
        }
        cm.parts.push_back({ChatContentPart::Type::Image, "", static_cast<int>(img_used++)});
        pos = found + 7;
    }
    while (img_used < args.images.size()) {
        cm.parts.push_back({ChatContentPart::Type::Image, "", static_cast<int>(img_used++)});
    }
    if (pos < args.prompt.size()) {
        cm.parts.push_back({ChatContentPart::Type::Text, args.prompt.substr(pos), -1});
    }
    std::vector<int> offsets;
    m.tok.encode_chat_multimodal({cm}, ChatFormatOptions{}, counts, prompt_toks, offsets);
    for (size_t i = 0; i < enc_imgs.size(); ++i) {
        ovs.push_back({offsets[i], counts[i], enc_imgs[i].embeds.data()});
    }
}

int run_verify_logits(const ModeContext& c) {
    const auto& [args, m, vision, engine] = c;
    std::vector<int32_t> prompt_toks;
    std::vector<EncodedImage> enc_imgs;
    std::vector<EmbedOverride> ovs;
    prepare_prompt(c, prompt_toks, enc_imgs, ovs);
    std::vector<float> logits;
    if (ovs.empty()) engine.prefill(prompt_toks, &logits);
    else engine.prefill_multimodal(prompt_toks, ovs, &logits);
    std::printf("[Prefill %zu tokens] top1=%d ('%s')\n",
                prompt_toks.size(), argmax_vec(logits), m.tok.decode_token(argmax_vec(logits)).c_str());
    print_top5(logits, m.tok);
    std::vector<float> all = logits;
    for (int s = 0; s < args.verify_decode; ++s) {
        std::vector<float> dl;
        engine.decode_step(argmax_vec(s == 0 ? logits : std::vector<float>(all.end() - logits.size(), all.end())),
                           args.sampler, &dl);
        all.insert(all.end(), dl.begin(), dl.end());
    }
    if (!args.dump_logits.empty()) {
        std::ofstream ofs(args.dump_logits, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(all.data()), all.size() * sizeof(float));
        std::printf("Saved %zu float32 logits to %s\n", all.size(), args.dump_logits.c_str());
    }
    return 0;
}

// Teacher-forced mean NLL over the prompt: batched prefill logits, then the first -n tokens again
// through B=1 decode_step (the decode kernels), as a quality metric independent of rounding order.
int run_nll_single(const ModeContext& c) {
    const auto& [args, m, vision, engine] = c;
    std::vector<int32_t> toks = args.raw_tokens.empty() ? m.tok.encode(args.chat ? m.tok.format_chat({user_message(args.prompt)}) : args.prompt)
                                                        : parse_csv_tokens(args.raw_tokens);
    const int nv = m.cfg.n_vocab_unpadded;
    auto nll_of = [&](const float* lg, int target) {
        double mx = -1e30;
        for (int i = 0; i < nv; ++i) mx = std::max(mx, static_cast<double>(lg[i]));
        double se = 0.0;
        for (int i = 0; i < nv; ++i) se += std::exp(static_cast<double>(lg[i]) - mx);
        return (mx + std::log(se)) - lg[target];
    };
    std::vector<float> all;
    engine.reset();
    engine.prefill(toks, nullptr, &all);
    double s_pf = 0.0;
    int top1_pf = 0;
    for (size_t i = 0; i + 1 < toks.size(); ++i) {
        const float* lg = all.data() + i * nv;
        s_pf += nll_of(lg, toks[i + 1]);
        top1_pf += (std::max_element(lg, lg + nv) - lg) == toks[i + 1];
    }
    const int nd = std::min<int>(args.max_tokens, static_cast<int>(toks.size()) - 1);
    engine.reset();
    double s_dc = 0.0;
    std::vector<float> lg;
    for (int i = 0; i < nd; ++i) {
        engine.decode_step(toks[i], args.sampler, &lg);
        s_dc += nll_of(lg.data(), toks[i + 1]);
    }
    std::printf("[NLL] prefill: n=%zu mean_nll=%.6f top1_acc=%.4f | decode: n=%d mean_nll=%.6f\n",
                toks.size() - 1, s_pf / (toks.size() - 1), static_cast<double>(top1_pf) / (toks.size() - 1),
                nd, nd ? s_dc / nd : 0.0);
    return 0;
}

// Q0 quality harness: --mode nll with --corpus / --dump-logits / --compare-logits.

struct EvalSeq {
    std::string id, lang, domain;
    std::vector<int32_t> toks;
};

std::string json_str_field(const Json& j, const char* key, const std::string& fallback) {
    const Json* v = j.get(key);
    return v && v->is_str() ? v->str : fallback;
}

// A "messages" record is rendered exactly as the server renders a request (tools declaration included), without
// a generation prompt: the transcript's last turn is the text being scored.
std::vector<int32_t> tokenize_record(const Json& rec, const InklingTokenizer& tok, const std::string& where) {
    if (const Json* t = rec.get("tokens"); t && t->is_arr()) {
        std::vector<int32_t> out;
        for (const Json& v : t->arr) out.push_back(static_cast<int32_t>(v.num));
        return out;
    }
    if (const Json* t = rec.get("text"); t && t->is_str()) return tok.encode(t->str);
    const Json* msgs = rec.get("messages");
    if (!msgs || !msgs->is_arr()) throw std::runtime_error(where + ": needs \"text\", \"messages\" or \"tokens\"");
    Json req;
    req.type = Json::Type::Object;
    req.keys.push_back("messages");
    req.vals.push_back(*msgs);
    if (const Json* tools = rec.get("tools")) {
        req.keys.push_back("tools");
        req.vals.push_back(*tools);
    }
    ChatRequest cr = parse_chat_request(req);
    cr.fmt.add_generation_prompt = false;
    return tok.encode(tok.format_chat(cr.messages, cr.fmt));
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

// Without --corpus the single sequence is the --prompt / --raw-tokens one, as in the plain NLL mode.
std::vector<EvalSeq> load_eval_sequences(const CliArgs& args, const InklingTokenizer& tok) {
    std::vector<EvalSeq> seqs;
    if (args.corpus.empty()) {
        EvalSeq s{"prompt", "", "", {}};
        s.toks = args.raw_tokens.empty()
                     ? tok.encode(args.chat ? tok.format_chat({user_message(args.prompt)}) : args.prompt)
                     : parse_csv_tokens(args.raw_tokens);
        seqs.push_back(std::move(s));
        return seqs;
    }
    if (!ends_with(args.corpus, ".jsonl")) {
        seqs.push_back({args.corpus, "", "", tok.encode(read_file(args.corpus))});
        return seqs;
    }
    std::ifstream in(args.corpus);
    if (!in) throw std::runtime_error("cannot open " + args.corpus);
    std::string line;
    for (int ln = 1; std::getline(in, line); ++ln) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        const std::string where = args.corpus + ":" + std::to_string(ln);
        const Json rec = parse_json(line);
        EvalSeq s;
        s.id = json_str_field(rec, "id", "line" + std::to_string(ln));
        s.lang = json_str_field(rec, "lang", "");
        s.domain = json_str_field(rec, "domain", "");
        s.toks = tokenize_record(rec, tok, where);
        seqs.push_back(std::move(s));
    }
    if (seqs.empty()) throw std::runtime_error(args.corpus + ": no sequences");
    return seqs;
}

struct NllTally {
    int n = 0;
    double sum_nll = 0.0;
    int top1 = 0;
    void add(const NllTally& o) { n += o.n; sum_nll += o.sum_nll; top1 += o.top1; }
    double mean() const { return n ? sum_nll / n : 0.0; }
    double top1_rate() const { return n ? static_cast<double>(top1) / n : 0.0; }
};

std::string nll_tally_json(const NllTally& t) {
    return "\"n_tokens\":" + std::to_string(t.n) + ",\"mean_nll\":" + quality::json_num(t.mean()) +
           ",\"ppl\":" + quality::json_num(std::exp(t.mean())) + ",\"top1_acc\":" + quality::json_num(t.top1_rate());
}

void write_text_file(const std::string& path, const std::string& body) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << body << "\n";
    if (!out) throw std::runtime_error("write failed: " + path);
}

std::string seq_meta_json(const EvalSeq& s) {
    return "\"id\":" + jstr(s.id) + ",\"lang\":" + jstr(s.lang) + ",\"domain\":" + jstr(s.domain);
}

void write_nll_json(const std::string& path, const std::vector<EvalSeq>& seqs, const std::vector<NllTally>& per) {
    NllTally total;
    std::map<std::string, NllTally> by_lang;
    std::string docs;
    for (size_t d = 0; d < seqs.size(); ++d) {
        total.add(per[d]);
        by_lang[seqs[d].lang].add(per[d]);
        docs += (d ? "," : "") + std::string("{") + seq_meta_json(seqs[d]) + "," + nll_tally_json(per[d]) + "}";
    }
    std::string langs;
    for (const auto& [lang, t] : by_lang) langs += (langs.empty() ? "" : ",") + jstr(lang) + ":{" + nll_tally_json(t) + "}";
    write_text_file(path, "{\"aggregate\":{" + nll_tally_json(total) + "},\"by_lang\":{" + langs + "},\"docs\":[" + docs + "]}");
}

void print_quality_summary(const quality::QualitySummary& s, const quality::GateResult& g,
                           const quality::GateThresholds& t) {
    auto ok = [](bool v) { return v ? "PASS" : "FAIL"; };
    std::printf("[Quality] tokens=%d docs=%d\n", s.n_tokens, s.n_docs);
    std::printf("[Quality] KLD nat: mean=%.6f p50=%.6f p95=%.6f p99=%.6f max=%.6f\n", s.kld.mean, s.kld.p50, s.kld.p95,
                s.kld.p99, s.kld.max);
    std::printf("[Quality] NLL ref=%.6f cand=%.6f delta=%+.6f (%+.4f%%) | PPL ref=%.4f cand=%.4f (%+.4f%%)\n",
                s.mean_nll_ref, s.mean_nll_cand, s.delta_nll_mean, 100.0 * s.delta_nll_rel, s.ppl_ref, s.ppl_cand,
                100.0 * s.ppl_rel);
    std::printf("[Quality] paired dNLL rel CI95 token=[%+.4f%%, %+.4f%%]", 100.0 * s.boot_token.delta_nll_rel_ci95_low,
                100.0 * s.boot_token.delta_nll_rel_ci95_high);
    if (s.boot_doc) {
        std::printf(" doc=[%+.4f%%, %+.4f%%]", 100.0 * s.boot_doc->delta_nll_rel_ci95_low,
                    100.0 * s.boot_doc->delta_nll_rel_ci95_high);
    }
    std::printf(" (%d resamples)\n", s.boot_token.n_resamples);
    std::printf("[Quality] top1 agreement=%.4f%%\n", 100.0 * s.top1_rate);
    std::printf("[Gate1] %s | KLD mean %.6f <= %.3f %s | KLD p99 %.6f <= %.2f %s | dNLL upper95 %+.4f%% <= %+.2f%% %s | "
                "top1 %.4f%% >= %.2f%% %s\n",
                ok(g.pass()), s.kld.mean, t.kld_mean_max, ok(g.kld_mean_ok), s.kld.p99, t.kld_p99_max,
                ok(g.kld_p99_ok), 100.0 * s.delta_nll_rel_upper95(), 100.0 * t.delta_nll_rel_upper95_max,
                ok(g.delta_nll_ok), 100.0 * s.top1_rate, 100.0 * t.top1_rate_min, ok(g.top1_ok));
}

void write_quality_json(const std::string& path, const CliArgs& args, const std::vector<EvalSeq>& seqs,
                        const quality::QualityAccumulator& acc, const quality::QualitySummary& s,
                        const quality::GateResult& g, const quality::GateThresholds& t) {
    const auto rows = acc.doc_rows();
    std::string docs;
    struct LangAgg { int n = 0; double kld = 0.0, nr = 0.0, nc = 0.0; };
    std::map<std::string, LangAgg> by_lang;
    for (size_t d = 0; d < seqs.size() && d < rows.size(); ++d) {
        const auto& r = rows[d];
        const double rel = r.nll_ref > 0.0 ? r.nll_cand / r.nll_ref - 1.0 : 0.0;
        docs += (d ? "," : "") + std::string("{") + seq_meta_json(seqs[d]) + ",\"n_tokens\":" + std::to_string(r.n) +
                ",\"kld_mean\":" + quality::json_num(r.kld_mean) + ",\"mean_nll_ref\":" + quality::json_num(r.nll_ref) +
                ",\"mean_nll_cand\":" + quality::json_num(r.nll_cand) + ",\"delta_nll_rel\":" + quality::json_num(rel) +
                ",\"top1_rate\":" + quality::json_num(r.top1_rate) + "}";
        LangAgg& a = by_lang[seqs[d].lang];
        a.n += r.n;
        a.kld += r.kld_mean * r.n;
        a.nr += r.nll_ref * r.n;
        a.nc += r.nll_cand * r.n;
    }
    std::string langs;
    for (const auto& [lang, a] : by_lang) {
        langs += (langs.empty() ? "" : ",") + jstr(lang) + ":{\"n_tokens\":" + std::to_string(a.n) +
                 ",\"kld_mean\":" + quality::json_num(a.n ? a.kld / a.n : 0.0) +
                 ",\"delta_nll_rel\":" + quality::json_num(a.nr > 0.0 ? a.nc / a.nr - 1.0 : 0.0) + "}";
    }
    write_text_file(path, "{\"reference\":" + jstr(args.compare_logits) + ",\"candidate_model\":" + jstr(args.model) +
                              ",\"summary\":" + quality::summary_json(s, g, t) + ",\"by_lang\":{" + langs +
                              "},\"docs\":[" + docs + "]}");
}

// One prefill per sequence; position i's logits predict toks[i + 1]. Prefill only: the -n decode re-check of the
// single-prompt mode is skipped because the archive compares the path the reference run took.
int run_nll_corpus(const ModeContext& c) {
    const auto& [args, m, vision, engine] = c;
    const std::vector<EvalSeq> seqs = load_eval_sequences(args, m.tok);
    const int nv = m.cfg.n_vocab_unpadded;
    std::vector<std::vector<int32_t>> docs;
    for (const EvalSeq& s : seqs) {
        if (s.toks.size() < 2) throw std::runtime_error("sequence '" + s.id + "' has fewer than 2 tokens");
        if (static_cast<int>(s.toks.size()) > engine.max_context()) {
            throw std::runtime_error("sequence '" + s.id + "' (" + std::to_string(s.toks.size()) +
                                     " tokens) exceeds --ctx " + std::to_string(engine.max_context()));
        }
        docs.push_back(s.toks);
    }
    std::optional<quality::LogitArchiveWriter> writer;
    std::optional<quality::LogitArchiveReader> reader;
    if (!args.dump_logits.empty()) writer.emplace(args.dump_logits, docs, nv, args.logits_dtype);
    if (!args.compare_logits.empty()) {
        reader.emplace(args.compare_logits);
        reader->verify_matches(docs, static_cast<uint32_t>(nv));
    }
    const uint64_t rows = quality::archive_rows(docs);
    std::printf("[NLL] %zu sequences, %llu scored positions, vocab %d%s%s\n", seqs.size(),
                static_cast<unsigned long long>(rows), nv, writer ? ", dumping reference logits" : "",
                reader ? ", comparing against reference" : "");

    quality::QualityAccumulator acc;
    std::vector<NllTally> per(seqs.size());
    std::vector<float> all, ref(static_cast<size_t>(nv));
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t d = 0; d < seqs.size(); ++d) {
        const auto& toks = seqs[d].toks;
        engine.reset();
        engine.prefill(toks, nullptr, &all);
        if (all.size() != toks.size() * static_cast<size_t>(nv)) {
            throw std::runtime_error("prefill returned " + std::to_string(all.size()) + " logits, expected " +
                                     std::to_string(toks.size() * static_cast<size_t>(nv)));
        }
        for (size_t i = 0; i + 1 < toks.size(); ++i) {
            float* lg = all.data() + i * nv;
            const int target = toks[i + 1];
            per[d].n += 1;
            per[d].sum_nll += quality::token_nll(lg, nv, target);
            per[d].top1 += quality::argmax(lg, nv) == target;
            if (writer) writer->write_row(lg);
            if (!reader) continue;
            reader->read_row(ref.data());
            quality::round_through(reader->header().dtype, lg, static_cast<size_t>(nv));
            acc.add(static_cast<int>(d), quality::compare_token(ref.data(), lg, nv, target));
        }
        if (!args.quiet) {
            std::printf("[NLL] seq %zu %s lang=%s domain=%s n=%d mean_nll=%.6f ppl=%.4f top1_acc=%.4f\n", d,
                        seqs[d].id.c_str(), seqs[d].lang.c_str(), seqs[d].domain.c_str(), per[d].n, per[d].mean(),
                        std::exp(per[d].mean()), per[d].top1_rate());
        }
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    NllTally total;
    for (const NllTally& t : per) total.add(t);
    std::printf("[NLL] aggregate: n=%d mean_nll=%.6f ppl=%.4f top1_acc=%.4f (%.1f s)\n", total.n, total.mean(),
                std::exp(total.mean()), total.top1_rate(), secs);
    if (writer) {
        writer->finish();
        std::printf("[NLL] wrote %llu %s rows to %s\n", static_cast<unsigned long long>(writer->rows_written()),
                    args.logits_dtype == quality::LogitDType::F16 ? "f16" : "f32", args.dump_logits.c_str());
    }
    if (!args.nll_out.empty()) write_nll_json(args.nll_out, seqs, per);
    if (!reader) return 0;

    const quality::GateThresholds thr;
    const quality::QualitySummary s = acc.summarize(args.bootstrap_n);
    const quality::GateResult g = quality::evaluate_gate1(s, thr);
    print_quality_summary(s, g, thr);
    if (!args.quality_json.empty()) write_quality_json(args.quality_json, args, seqs, acc, s, g, thr);
    return 0;
}

int run_nll(const ModeContext& c) {
    const CliArgs& a = c.args;
    const bool harness = !a.corpus.empty() || !a.dump_logits.empty() || !a.compare_logits.empty() || !a.nll_out.empty();
    return harness ? run_nll_corpus(c) : run_nll_single(c);
}

int run_bench(InklingEngine& engine, const CliArgs& args) {
    // Warmup once
    engine.reset();
    engine.bench_prefill(std::min(args.n_prompt, 32));
    engine.reset();

    std::vector<double> pp_tps, tg_tps;
    for (int r = 0; r < args.reps; ++r) {
        engine.reset();
        double pms = engine.bench_prefill(args.n_prompt);
        double gms = engine.bench_decode_loop(args.max_tokens, args.sampler);
        double pt = (pms > 0) ? (args.n_prompt * 1000.0 / pms) : 0.0;
        double gt = (gms > 0) ? (args.max_tokens * 1000.0 / gms) : 0.0;
        pp_tps.push_back(pt);
        tg_tps.push_back(gt);
        std::printf("  rep %d: pp%d = %.2f t/s (%.2f ms) | tg%d = %.2f t/s (%.2f ms)\n",
                    r + 1, args.n_prompt, pt, pms, args.max_tokens, gt, gms);
    }
    auto avg = [](const std::vector<double>& v) {
        return std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    };
    std::printf("[Bench Avg] pp%d = %.2f t/s | tg%d = %.2f t/s (cuda_graph=%s)\n",
                args.n_prompt, avg(pp_tps), args.max_tokens, avg(tg_tps),
                args.use_cuda_graph ? "ON" : "OFF");
    return 0;
}

// Default: "run" interactive generation
int run_generate(const ModeContext& c) {
    const auto& [args, m, vision, engine] = c;
    std::vector<int32_t> prompt_toks;
    std::vector<EncodedImage> enc_imgs;
    std::vector<EmbedOverride> ovs;
    prepare_prompt(c, prompt_toks, enc_imgs, ovs);

    std::unique_ptr<DraftModel> draft;
    if (!args.draft_model.empty()) {
        draft = load_draft_model(args.draft_model, engine, args.dspark, args.dflash2, args.draft_n_set);
        if (!args.quiet) std::printf("[DSpark] %s\n", draft->summary().c_str());
        DraftModel* dp = draft.get();
        engine.set_chunk_callback([dp](int pos0, int n) { dp->inject(pos0, 0, n); });
    }
    g_draft = draft.get();

    std::vector<float> logits;
    auto tp0 = std::chrono::steady_clock::now();
    if (ovs.empty()) engine.prefill(prompt_toks, &logits);
    else engine.prefill_multimodal(prompt_toks, ovs, &logits);
    auto tp1 = std::chrono::steady_clock::now();
    double pp_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    int32_t next_tok = argmax_vec(logits);
    std::vector<int32_t> gen_ids;
    std::printf("\n--- Prompt (%zu tokens, prefill %.2f ms = %.2f t/s) ---\n",
                prompt_toks.size(), pp_ms, prompt_toks.size() * 1000.0 / pp_ms);
    std::fflush(stdout);

    if (!args.draft_model.empty()) {
        if (args.sampler.temperature > 0.0f) {
            SparseDist p;
            build_target_dist(logits.data(), static_cast<int>(logits.size()), args.sampler, p);
            std::mt19937_64 rng(args.sampler.seed);
            next_tok = p.sample(std::uniform_real_distribution<double>(0.0, 1.0)(rng));
        }
        return run_speculative(m, engine, args, next_tok);
    }

    auto td0 = std::chrono::steady_clock::now();
    for (int step = 0; step < args.max_tokens; ++step) {
        if (next_tok == m.tok.eos_id() || next_tok == m.tok.eot_id()) break;
        gen_ids.push_back(next_tok);
        std::string piece = m.tok.decode_token(next_tok);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);

        if (step + 1 == args.max_tokens) break;
        SamplerParams sp = args.sampler;
        sp.seed += static_cast<uint64_t>(step) * 1315423911ULL;
        next_tok = engine.decode_step(next_tok, sp, nullptr);
    }
    auto td1 = std::chrono::steady_clock::now();
    double tg_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    std::printf("\n\n--- Generated %zu tokens in %.2f ms (%.2f t/s) ---\n",
                gen_ids.size(), tg_ms,
                tg_ms > 0.0 ? (gen_ids.size() * 1000.0 / tg_ms) : 0.0);
    print_ids_digest(gen_ids);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        CliArgs args = parse_args(argc, argv);

        if (args.mode == "compare-models") return run_compare_models(args);

        LoadedModel m = load_model(args.model, args);
        std::unique_ptr<InklingVision> vision;
        if (!args.mmproj.empty()) {
            auto tv0 = std::chrono::steady_clock::now();
            vision = std::make_unique<InklingVision>(args.mmproj, m.cfg.n_embd, args.vision_fp16_accum);
            double vms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
            if (!args.quiet) {
                std::printf("[Vision] %s (%.1f ms, VRAM=%.1f MiB, accum=%s)\n",
                            vision->config().summary().c_str(), vms, vision->vram_bytes() / (1024.0 * 1024.0),
                            vision->fp16_accum() ? "fp16" : "fp32");
            }
        }
        size_t free0 = 0, total0 = 0;
        cudaMemGetInfo(&free0, &total0);
        InklingEngine engine(m.weights, make_engine_opts(args));
        if (!args.quiet) {
            std::printf("[Engine] max_ctx=%d kv_dtype=%s (%zu B/row) KV=%.2f GB workspace_vram=%.2f GB total_vram=%.2f GB\n",
                        engine.max_context(), kv_cache_type_name(engine.kv_type()), engine.kv_row_bytes(),
                        engine.kv_cache_bytes() / (1024.0 * 1024.0 * 1024.0),
                        engine.vram_workspace_bytes() / (1024.0 * 1024.0 * 1024.0),
                        (m.weights.total_vram_bytes + engine.vram_workspace_bytes()) / (1024.0 * 1024.0 * 1024.0));
            if (engine.is_paged_kv()) {
                const PagedKVStats ps = engine.paged_kv_stats();
                std::printf("[Engine] paged_kv=ON full_blocks=%d swa_blocks=%d (16 tokens each, swa ring %d/slot) "
                            "pool=%.0f MiB\n", ps.full_total, ps.swa_total, engine.paged_swa_ring_blocks(),
                            engine.kv_cache_bytes() / (1024.0 * 1024.0));
            }
            if (engine.max_batch() > 1) {
                size_t free1 = 0, total1 = 0;
                cudaMemGetInfo(&free1, &total1);
                const double mib = 1024.0 * 1024.0;
                std::printf("[Engine] max_batch=%d ctx/slot=%d chunk=%d swa_ring=%d | KV %.0f MiB (%.1f MiB/slot) + "
                            "other workspace %.0f MiB = %.0f MiB | device used %.0f -> %.0f MiB of %.0f MiB\n",
                            engine.max_batch(), engine.max_context(), engine.prefill_chunk(), engine.swa_cache_len(),
                            engine.kv_cache_bytes() / mib, engine.kv_cache_bytes() / mib / engine.max_batch(),
                            (engine.vram_workspace_bytes() - engine.kv_cache_bytes()) / mib,
                            engine.vram_workspace_bytes() / mib, (total0 - free0) / mib, (total1 - free1) / mib,
                            total1 / mib);
            }
        }

        const ModeContext ctx{args, m, vision, engine};
        if (args.mode == "dspark-eval") {
            if (args.draft_model.empty()) throw std::runtime_error("--draft-model required for dspark-eval");
            return run_dspark_eval(m, engine, args);
        }
        if (args.mode == "ngram-eval") return run_ngram_eval(m, engine, args);
        if (args.mode == "dump-features") return run_dump_features(m, engine, args);

        if (args.mode == "serve") return run_serve(ctx);
        if (args.mode == "verify-logits") return run_verify_logits(ctx);
        if (args.mode == "nll") return run_nll(ctx);
        if (args.mode == "bench-batch") return run_bench_batch(engine, args);
        if (args.mode == "bench") return run_bench(engine, args);

        return run_generate(ctx);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
