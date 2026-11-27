#pragma once

// OpenAI chat API pieces the HTTP server composes: request parsing (tools, tool_choice, response_format, stop,
// penalties), the channel splitter that turns generated tokens into reasoning / content / tool_calls, the
// streaming stop-sequence filter, chunked request-body decoding and host-side constrained sampling.

#include "json.hpp"
#include "json_grammar.hpp"
#include "tokenizer.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace inkling {

class RequestError : public std::runtime_error {
public:
    RequestError(int status, const std::string& msg, const std::string& param = "")
        : std::runtime_error(msg), status(status), param(param) {}
    int status;
    std::string param;
};

class TokenPolicy;
struct ImageFetchConfig;

struct GenParams {
    float temperature = 1.0f; // OpenAI default
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    int max_tokens = -1; // -1: fill remaining context up to the server default
    uint64_t seed = 0;
    // The request named its seed: it expects the same output for the same request. DSpark's fallback to plain decode
    // is decided from acceptance counts (SpecGate), so it keeps that without pinning the drafting schedule.
    bool seeded = false;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    std::vector<std::string> stop;
    bool logprobs = false;
    int top_logprobs = 0;
    // Set when this request needs host logits every step (response_format grammar; the policy then also applies
    // the penalties). Requests without one sample on the GPU (CUDA Graph; DSpark unless penalties are set).
    std::shared_ptr<TokenPolicy> policy;
};

// prefix + 16 random hex digits (chatcmpl-, cmpl-, call_)
std::string random_id(const char* prefix);

// Special-token ids of the chat format (-1 when the vocabulary lacks one).
struct ChatTokenIds {
    int32_t thinking = -1, text = -1, model = -1, end_msg = -1, end_sampling = -1;
    int32_t invoke_json = -1, invoke_text = -1;
    int32_t msg_user = -1, msg_system = -1, msg_tool = -1;
    static ChatTokenIds from(const InklingTokenizer& tok);
};

// ---------------------------------------------------------------------------------------------------------------
// Request parsing
// ---------------------------------------------------------------------------------------------------------------

std::optional<double> num_field(const Json& o, const char* key);
bool bool_field(const Json& o, const char* key, bool def);
// Numbers (0.9), numeric strings ("0.9") and levels ("high"); [0, 0.99] like effort_map in the chat template.
double parse_reasoning_effort(const Json& req, double def);
// Sampling, max_tokens, seed, n, stop, presence/frequency penalties.
GenParams parse_gen_params(const Json& req);
// `stop`: null, a string or up to 4 strings; empty strings are dropped.
std::vector<std::string> parse_stop(const Json& req);

// The tool-call args object as the template prints it: top-level keys sorted by code point, values compact in
// their original order (`dictsort` + `tojson(separators)`). `args` must be an object.
std::string render_tool_args(const Json& args);
// tool_declare payload: [{"description","name","parameters","type"}...] with recursively sorted keys.
std::string render_tool_declare(const std::vector<const Json*>& tools);

struct ChatRequest {
    std::vector<ChatMessage> messages;
    std::vector<std::vector<uint8_t>> images; // decoded raw image bytes referenced by ChatContentPart::image_index
    ChatFormatOptions fmt;
    GenParams gp;
    bool stream = false;
    bool include_usage = false;
    bool tools_active = false;          // tools declared and tool_choice != "none"
    bool parallel_tool_calls = true;
    std::shared_ptr<const JsonGrammar> grammar; // response_format json_object / json_schema
};

// Throws RequestError (400) for invalid fields. Does not create the TokenPolicy (see make_token_policy).
// http(s) image URLs are fetched only when `fetch_cfg` is non-null and enabled; otherwise they are rejected.
ChatRequest parse_chat_request(const Json& req, bool vision_enabled = false,
                               const ImageFetchConfig* fetch_cfg = nullptr);

// ---------------------------------------------------------------------------------------------------------------
// Output processing
// ---------------------------------------------------------------------------------------------------------------

struct ToolCallOut {
    int index = 0;
    std::string id;
    std::string name;
    std::string arguments; // compact JSON text of the arguments object
};

// Routes generated tokens into reasoning_content / content / tool_calls using the chat-format special tokens:
//   <|content_thinking|> ... <|end_message|><|message_model|><|content_text|> ... <|end_message|>
//   <|message_model|>NAME<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|>
//   <|content_model_end_sampling|>
// Text between <|message_model|> and a <|content_*|> token is a header (a tool name) and never reaches content;
// only when the turn ends without any channel token is that text the content (a model that skips the format).
class ChannelSplitter {
public:
    explicit ChannelSplitter(const InklingTokenizer& tok, bool parse_tools = true);

    struct Delta {
        std::string reasoning;
        std::string content;
        std::vector<ToolCallOut> tool_calls;
        bool stop = false;
        bool in_content = false;
        bool is_fallback_candidate = false;
    };

    Delta feed(int32_t id);
    Delta finish();
    int tool_call_count() const { return next_index_; }

private:
    enum class Mode { Header, Thinking, Content, ToolJson, ToolText };

    const InklingTokenizer& tok_;
    ChatTokenIds ids_;
    bool parse_tools_;
    Mode mode_ = Mode::Header;
    bool saw_channel_ = false;
    bool finished_ = false;
    std::string header_buf_;  // header text of the current message
    std::string fallback_;    // all text seen while no channel token has arrived
    std::string tool_name_;   // header of the open tool block
    std::string tool_buf_;
    int next_index_ = 0;
    Utf8Stream reasoning_utf8_;
    Utf8Stream content_utf8_;

    void flush_into(Delta& d);
    void close_tool(Delta& d);
};

// Holds back the shortest tail that could still start a stop sequence, so a stop string is never streamed.
class StopFilter {
public:
    explicit StopFilter(std::vector<std::string> stops);
    struct Out {
        std::string text;
        bool matched = false;
    };
    Out push(const std::string& s);
    std::string flush(); // end of generation without a match: release the held tail
    bool active() const { return !stops_.empty(); }
    bool matched() const { return matched_; }

private:
    std::vector<std::string> stops_;
    std::string pending_;
    bool matched_ = false;
};

// Incremental decoder for a `Transfer-Encoding: chunked` request body.
class ChunkedDecoder {
public:
    enum class Status { NeedMore, Done, Error, TooLarge };
    explicit ChunkedDecoder(size_t max_body) : max_body_(max_body) {}
    // Consumes what it can from buf (bytes after the body stay there for the next request).
    Status feed(std::string& buf, std::string& body);

    static constexpr size_t kMaxTrailerBytes = 16 * 1024; // all trailer lines incl. CRLFs; more -> TooLarge

private:
    enum class State { Size, Data, DataEnd, Trailer, Done };
    State state_ = State::Size;
    size_t remaining_ = 0;
    size_t trailer_bytes_ = 0;
    size_t max_body_;
};

// ---------------------------------------------------------------------------------------------------------------
// HTTP request framing (RFC 9112): kept strict because a lenient parser behind a proxy that frames the request
// differently enables request smuggling.
// ---------------------------------------------------------------------------------------------------------------

using HttpHeaders = std::vector<std::pair<std::string, std::string>>; // names lower-cased, values trimmed

// Header field lines after the request line, separated by "\n" or "\r\n". False for a line without ':', an
// empty field name or whitespace inside / before the name (obs-fold continuation lines included).
bool parse_header_fields(const std::string& block, HttpHeaders& out);

struct BodyFraming {
    enum class Kind { None, Length, Chunked };
    Kind kind = Kind::None;
    size_t length = 0;
    int error = 0; // HTTP status to reject the request with (400, 411, 413, 501); 0: framing is valid
};

// Every Content-Length / Transfer-Encoding field counts: Content-Length must be ASCII digits and identical when
// repeated, both together are rejected, and the only supported transfer coding is a lone "chunked".
// `require_length`: a body-less request without either header gets 411 (POST).
BodyFraming body_framing(const HttpHeaders& headers, bool require_length, size_t max_body);

// ---------------------------------------------------------------------------------------------------------------
// Host sampling
// ---------------------------------------------------------------------------------------------------------------

// Host-side sampler over a full logits row (prefill's first token). Semantics mirror SamplerParams
// (temperature <= 0 => greedy; top_k -> tempered softmax -> min_p -> top_p).
int32_t sample_host(const std::vector<float>& logits, const GenParams& p, uint64_t seed);

// Same semantics restricted to `cand` (nullptr: every id < n). Avoids sorting the vocabulary unless top_p needs it.
int32_t sample_candidates(const float* logits, int32_t n, const int32_t* cand, int32_t ncand, const GenParams& p,
                          uint64_t seed);

// Per-request logits processing on host rows: presence / frequency penalties over the generated tokens and the
// response_format grammar. The grammar is gated by channel: header and <|content_thinking|> stay free (only the
// tokens that would end the turn before the JSON answer are blocked), <|content_text|> is masked to the JSON
// grammar and may only close once the root value is complete, after which the turn must end.
class TokenPolicy {
public:
    TokenPolicy(const InklingTokenizer& tok, float presence, float frequency,
                std::shared_ptr<const JsonGrammar> grammar, bool tools_active);

    // logits: one softcapped row (n_vocab_unpadded). Modifies it, samples, records the token, returns it.
    int32_t sample(std::vector<float>& logits, const GenParams& gp, uint64_t seed);
    // t was sampled on the GPU from the unmasked row with the request's sampler. Outside the JSON content (and
    // without penalties) the mask only removes a few ids, so keeping an allowed t is exact rejection sampling and
    // skips the host sampler. Records t and returns true when it is kept; otherwise call sample().
    bool try_accept(int32_t t);
    // sample() split in two for speculative verification, where a row is processed before its token is known.
    // prepare_row applies the penalties and the -inf blocks to `logits` exactly as sample() does, without
    // advancing any state, and returns the ids sampling is restricted to (nullptr: every id). In the JSON content
    // the grammar mask is that restriction and the row itself stays unmasked, as in sample() (so logprobs see the
    // same row). The returned vector stays valid until the next call on this policy.
    const std::vector<int32_t>* prepare_row(float* logits, int32_t n);
    // Records a committed token (sample() and try_accept() already do).
    void record(int32_t t) { accept(t); }

    // Safe to read from another thread while the sampling thread is still running (the batch scheduler's
    // connection thread logs them after a cancel, possibly mid decode_step).
    double mask_ms() const { return static_cast<double>(mask_ns_.load(std::memory_order_relaxed)) * 1e-6; }
    int masked_steps() const { return masked_steps_.load(std::memory_order_relaxed); }

private:
    enum class Phase { Header, Thinking, Content, Tool, Closed };

    const InklingTokenizer& tok_;
    ChatTokenIds ids_;
    float presence_, frequency_;
    std::shared_ptr<const JsonGrammar> grammar_;
    std::shared_ptr<const TokenVocab> vocab_;
    std::optional<JsonMatcher> matcher_;
    bool tools_active_;
    bool tool_called_ = false;
    Phase phase_ = Phase::Header;
    std::vector<int32_t> counts_ids_;    // distinct generated non-special ids
    std::vector<int32_t> counts_;        // indexed by id (lazily sized)
    std::vector<int32_t> allowed_;       // scratch
    std::atomic<int64_t> mask_ns_{0};
    std::atomic<int> masked_steps_{0};

    void accept(int32_t t);
};

// nullptr without a response_format grammar: penalties alone are applied on the GPU (SamplerParams). With a
// grammar the policy also applies the penalties, and the server passes none to the GPU sampler.
std::shared_ptr<TokenPolicy> make_token_policy(const InklingTokenizer& tok, const ChatRequest& req);

} // namespace inkling
