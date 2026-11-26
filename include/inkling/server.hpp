#pragma once

#include "draft_provider.hpp"
#include "engine.hpp"
#include "image_fetch.hpp"
#include "tokenizer.hpp"
#include "vision.hpp"
#include <string>

namespace inkling {

// OpenAI-compatible HTTP/1.1 + SSE server (POSIX sockets only).
// Endpoints: GET /health, GET /metrics, GET /v1/models, POST /v1/chat/completions, POST /v1/completions, OPTIONS *.
// When `api_key` is non-empty, endpoints other than OPTIONS and GET/HEAD /health require `Authorization: Bearer <key>`.
// Blocks until SIGINT/SIGTERM; returns 0 on clean shutdown, non-zero if the socket could not be bound.
// With engine.max_batch() == 1, generation is serialized by an internal mutex (one KV/conv state). With
// max_batch > 1, a continuous-batching scheduler decodes up to max_batch requests together (one GPU worker
// thread; requests beyond that queue) and /health reports max_batch, active_slots, queued, prefix_cache_slots.
// With a `draft` model (DSpark or DFlash2, load_draft_model), every request decodes speculatively (greedy and temperature > 0, penalties, logprobs and
// TokenPolicy rows processed on the host); with max_batch > 1 the one draft serves whichever request decodes alone
// (the engine needs EngineOptions::enable_speculative). With a `vision` encoder (--mmproj), /v1/chat/completions accepts image_url / input_image /
// image data URIs. prefix_cache_slots > 0 keeps that many host checkpoints of prompt prefixes (see PrefixCheckpoint)
// so requests that share a prefix with an earlier one (multi-turn chat, shared system prompt) skip prefilling it.
// `image_fetch.enabled` (--allow-image-urls) additionally lets image parts reference http(s) URLs, fetched with
// the SSRF guards of fetch_image_url; /health reports the effective state as remote_image_urls.
int run_http_server(InklingEngine& engine,
                    const InklingTokenizer& tokenizer,
                    const std::string& model_name,
                    int port,
                    const std::string& host = "127.0.0.1",
                    DraftModel* draft = nullptr,
                    int prefix_cache_slots = 4,
                    InklingVision* vision = nullptr,
                    const std::string& api_key = "",
                    const ImageFetchConfig& image_fetch = ImageFetchConfig{});

} // namespace inkling
