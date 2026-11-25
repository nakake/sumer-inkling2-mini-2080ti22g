#include "inkling/openai_api.hpp"
#include "inkling/image_decode.hpp"
#include "inkling/image_fetch.hpp"
#include "inkling/logprobs.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>

namespace inkling {

namespace {

std::string to_lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

int32_t special_id(const InklingTokenizer& tok, const std::string& s) {
    auto ids = tok.encode(s);
    return (ids.size() == 1 && tok.is_special(ids[0])) ? ids[0] : -1;
}

Json make_obj() {
    Json j;
    j.type = Json::Type::Object;
    return j;
}

Json make_str(const std::string& s) {
    Json j;
    j.type = Json::Type::String;
    j.str = s;
    return j;
}

} // namespace

namespace {

// One seeded engine for ids and default seeds: std::random_device can be a syscall (or throw) per request.
uint64_t random_u64() {
    static std::mutex mu;
    static std::mt19937_64 rng(std::random_device{}());
    std::lock_guard<std::mutex> lk(mu);
    return rng();
}

} // namespace

std::string random_id(const char* prefix) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(random_u64()));
    return std::string(prefix) + buf;
}

ChatTokenIds ChatTokenIds::from(const InklingTokenizer& tok) {
    ChatTokenIds t;
    t.thinking = special_id(tok, "<|content_thinking|>");
    t.text = special_id(tok, "<|content_text|>");
    t.model = special_id(tok, "<|message_model|>");
    t.end_msg = special_id(tok, "<|end_message|>");
    t.end_sampling = special_id(tok, "<|content_model_end_sampling|>");
    t.invoke_json = special_id(tok, "<|content_invoke_tool_json|>");
    t.invoke_text = special_id(tok, "<|content_invoke_tool_text|>");
    t.msg_user = special_id(tok, "<|message_user|>");
    t.msg_system = special_id(tok, "<|message_system|>");
    t.msg_tool = special_id(tok, "<|message_tool|>");
    return t;
}

// ---------------------------------------------------------------------------------------------------------------
// Request parsing
// ---------------------------------------------------------------------------------------------------------------

std::optional<double> num_field(const Json& o, const char* key) {
    const Json* v = o.get(key);
    if (!v || v->is_null()) return std::nullopt;
    if (v->is_str()) {
        char* end = nullptr;
        double d = std::strtod(v->str.c_str(), &end);
        // strtod also reads "nan", "inf" and overflows to inf; none of them is a usable parameter
        if (end != v->str.c_str() && *end == '\0' && std::isfinite(d)) return d;
    } else if (v->is_num() && std::isfinite(v->num)) {
        return v->num;
    }
    throw RequestError(400, std::string("'") + key + "' must be a finite number", key);
}

bool bool_field(const Json& o, const char* key, bool def) {
    const Json* v = o.get(key);
    if (!v || v->is_null()) return def;
    if (v->is_bool()) return v->b;
    throw RequestError(400, std::string("'") + key + "' must be a boolean", key);
}

double parse_reasoning_effort(const Json& req, double def) {
    const Json* v = req.get("reasoning_effort");
    if (!v) {
        if (const Json* r = req.get("reasoning"); r && r->is_obj()) v = r->get("effort");
    }
    if (!v || v->is_null()) return def;
    double e = def;
    if (v->is_num()) {
        e = v->num;
    } else if (v->is_str()) {
        std::string s = to_lower(trim_ws(v->str));
        char* end = nullptr;
        double d = std::strtod(s.c_str(), &end);
        if (!s.empty() && end != s.c_str() && *end == '\0' && std::isfinite(d)) e = d;
        else if (s == "none") e = 0.0;
        else if (s == "minimal") e = 0.1;
        else if (s == "low") e = 0.2;
        else if (s == "medium") e = 0.7;
        else if (s == "high") e = 0.9;
        else if (s == "xhigh" || s == "max") e = 0.99;
        else throw RequestError(400, "unrecognized reasoning_effort: " + v->str, "reasoning_effort");
    } else {
        throw RequestError(400, "'reasoning_effort' must be a number or string", "reasoning_effort");
    }
    if (!(e >= 0.0 && e <= 0.99)) {
        throw RequestError(400, "reasoning_effort must be in [0.0, 0.99]", "reasoning_effort");
    }
    return e;
}

std::vector<std::string> parse_stop(const Json& req) {
    std::vector<std::string> out;
    const Json* s = req.get("stop");
    if (!s || s->is_null()) return out;
    if (s->is_str()) {
        if (!s->str.empty()) out.push_back(s->str);
        return out;
    }
    if (!s->is_arr()) throw RequestError(400, "'stop' must be a string or an array of strings", "stop");
    if (s->arr.size() > 4) throw RequestError(400, "'stop' accepts at most 4 sequences", "stop");
    for (const Json& v : s->arr) {
        if (!v.is_str()) throw RequestError(400, "'stop' must be a string or an array of strings", "stop");
        if (!v.str.empty()) out.push_back(v.str);
    }
    return out;
}

GenParams parse_gen_params(const Json& req) {
    GenParams gp;
    // num_field only returns finite values; the clamps keep every cast below in the target type's range
    // (an out-of-range float -> int / double -> float conversion is undefined behaviour).
    if (auto v = num_field(req, "temperature")) {
        gp.temperature = static_cast<float>(std::clamp(*v, 0.0, static_cast<double>(std::numeric_limits<float>::max())));
    }
    if (auto v = num_field(req, "top_p")) gp.top_p = static_cast<float>(std::clamp(*v, 0.0, 1.0));
    // top_k beyond the vocabulary keeps every token, exactly like INT_MAX does
    if (auto v = num_field(req, "top_k")) {
        gp.top_k = static_cast<int>(std::clamp(*v, 0.0, static_cast<double>(std::numeric_limits<int>::max())));
    }
    if (auto v = num_field(req, "min_p")) gp.min_p = static_cast<float>(std::clamp(*v, 0.0, 1.0));
    std::optional<double> mt = num_field(req, "max_completion_tokens");
    if (!mt) mt = num_field(req, "max_tokens");
    if (mt) {
        if (*mt < 0) throw RequestError(400, "max_tokens must be >= 0", "max_tokens");
        gp.max_tokens = static_cast<int>(std::min(*mt, 1e9));
    }
    if (auto v = num_field(req, "seed")) {
        // [-2^63, 2^63): both bounds are exact doubles, and every double in between fits int64_t
        if (!(*v >= -9223372036854775808.0 && *v < 9223372036854775808.0)) {
            throw RequestError(400, "'seed' must be a 64-bit signed integer", "seed");
        }
        gp.seed = static_cast<uint64_t>(static_cast<int64_t>(*v));
    } else {
        gp.seed = random_u64();
    }
    if (const Json* n = req.get("n"); n && n->is_num() && n->num != 1.0) {
        throw RequestError(400, "only n=1 is supported", "n");
    }
    for (const char* key : {"presence_penalty", "frequency_penalty"}) {
        if (auto v = num_field(req, key)) {
            if (!(*v >= -2.0 && *v <= 2.0)) throw RequestError(400, std::string(key) + " must be in [-2.0, 2.0]", key);
            (key[0] == 'p' ? gp.presence_penalty : gp.frequency_penalty) = static_cast<float>(*v);
        }
    }
    gp.stop = parse_stop(req);
    return gp;
}

std::string render_tool_args(const Json& args) {
    // json.loads keeps the last duplicate; dictsort then orders the keys.
    std::vector<std::pair<std::string, const Json*>> kv;
    for (size_t i = 0; i < args.keys.size(); ++i) {
        auto it = std::find_if(kv.begin(), kv.end(), [&](const auto& p) { return p.first == args.keys[i]; });
        if (it != kv.end()) it->second = &args.vals[i];
        else kv.emplace_back(args.keys[i], &args.vals[i]);
    }
    std::stable_sort(kv.begin(), kv.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::string out = "{";
    for (size_t i = 0; i < kv.size(); ++i) {
        if (i) out.push_back(',');
        out += jstr(kv[i].first) + ":" + json_dump(*kv[i].second, false);
    }
    out.push_back('}');
    return out;
}

std::string render_tool_declare(const std::vector<const Json*>& tools) {
    Json arr;
    arr.type = Json::Type::Array;
    for (const Json* tool : tools) {
        const Json* fn = tool->get("function");
        if (!fn) fn = tool;
        Json spec = make_obj();
        const Json* desc = fn->get("description");
        spec.keys.push_back("description");
        spec.vals.push_back(desc && desc->truthy() ? *desc : make_str(""));
        spec.keys.push_back("name");
        spec.vals.push_back(*fn->get("name"));
        const Json* params = fn->get("parameters");
        spec.keys.push_back("parameters");
        spec.vals.push_back(params && params->truthy() ? *params : make_obj());
        const Json* type = tool->get("type");
        spec.keys.push_back("type");
        spec.vals.push_back(type && type->truthy() ? *type : make_str("function"));
        arr.arr.push_back(std::move(spec));
    }
    return json_dump(arr, true);
}

namespace {

std::string extract_image_uri(const Json& part) {
    auto string_or_url = [](const Json* v) -> std::string {
        if (!v || v->is_null()) return "";
        if (v->is_str()) return v->str;
        if (v->is_obj()) {
            const Json* u = v->get("url");
            if (u && u->is_str()) return u->str;
        }
        throw RequestError(400, "image_url must be a string or an object with a 'url' string", "messages");
    };
    if (const Json* iu = part.get("image_url"); iu && !iu->is_null()) {
        std::string uri = string_or_url(iu);
        if (!uri.empty()) return uri;
    }
    if (const Json* u = part.get("url"); u && u->is_str() && !u->str.empty()) {
        return u->str;
    }
    if (const Json* im = part.get("image"); im && !im->is_null()) {
        std::string uri = string_or_url(im);
        if (!uri.empty()) return uri;
    }
    throw RequestError(400, "image content part must specify 'image_url' (data URI or http(s) URL)", "messages");
}

void parse_content(const Json* c, ChatMessage& cm, std::vector<std::vector<uint8_t>>& images, bool vision_enabled,
                   const ImageFetchConfig* fetch_cfg) {
    if (!c || c->is_null()) {
        cm.content_null = true;
        return;
    }
    if (c->is_str()) {
        cm.content = c->str;
        return;
    }
    if (!c->is_arr()) throw RequestError(400, "message content must be a string, an array of parts or null", "messages");
    cm.content_is_parts = true;
    for (const Json& part : c->arr) {
        if (part.is_str()) {
            cm.content_parts.push_back(part.str);
            ChatContentPart cp;
            cp.type = ChatContentPart::Type::Text;
            cp.text = part.str;
            cm.parts.push_back(std::move(cp));
            continue;
        }
        if (!part.is_obj()) throw RequestError(400, "content parts must be strings or objects", "messages");
        const Json* type = part.get("type");
        const std::string t = type && type->is_str() ? type->str : "";
        if (!type || t == "text" || t == "input_text") {
            const Json* text = part.get("text");
            const std::string s = text && text->is_str() ? text->str : "";
            cm.content_parts.push_back(s);
            ChatContentPart cp;
            cp.type = ChatContentPart::Type::Text;
            cp.text = s;
            cm.parts.push_back(std::move(cp));
        } else if (t == "image" || t == "input_image" || t == "image_url") {
            if (!vision_enabled) {
                throw RequestError(400, "image content parts are not supported (start server with --mmproj)", "messages");
            }
            if (cm.role != "user" && cm.role != "tool") {
                throw RequestError(400, "Image content is only supported for user and tool messages", "messages");
            }
            if (images.size() >= kMaxImagesPerRequest) {
                throw RequestError(400, "too many images in request (max " + std::to_string(kMaxImagesPerRequest) + ")",
                                   "messages");
            }
            const std::string uri = extract_image_uri(part);
            const std::string scheme = to_lower(uri.substr(0, 8));
            const bool remote = scheme.rfind("http://", 0) == 0 || scheme == "https://";
            if (remote && (!fetch_cfg || !fetch_cfg->enabled)) {
                throw RequestError(400,
                                   "http(s) image URLs are disabled on this server; send the image inline as "
                                   "data:image/...;base64,... (or start the server with --allow-image-urls)",
                                   "messages");
            }
            std::vector<uint8_t> decoded;
            try {
                decoded = remote ? fetch_image_url(uri, *fetch_cfg) : parse_image_data_uri(uri, kMaxImageBytes);
            } catch (const std::runtime_error& e) {
                throw RequestError(400, e.what(), "messages");
            }
            const int img_idx = static_cast<int>(images.size());
            images.push_back(std::move(decoded));
            ChatContentPart cp;
            cp.type = ChatContentPart::Type::Image;
            cp.image_index = img_idx;
            cm.parts.push_back(std::move(cp));
        } else if (t == "audio" || t == "input_audio" || t == "audio_url") {
            throw RequestError(400, "Inkling 2 does not accept audio input", "messages");
        } else {
            throw RequestError(400, "unsupported content part type: " + t, "messages");
        }
    }
    for (const auto& p : cm.content_parts) cm.content += p;
}

std::string text_of(const Json* c) {
    if (!c || c->is_null()) return "";
    if (c->is_str()) return c->str;
    if (c->is_arr()) {
        std::string out;
        for (const Json& p : c->arr) {
            if (p.is_str()) out += p.str;
            else if (const Json* t = p.is_obj() ? p.get("text") : nullptr; t && t->is_str()) out += t->str;
        }
        return out;
    }
    throw RequestError(400, "'reasoning_content' must be a string", "messages");
}

ChatToolCall parse_tool_call(const Json& tc) {
    if (!tc.is_obj()) throw RequestError(400, "each tool_calls entry must be an object", "messages");
    const Json* fn = tc.get("function");
    if (!fn || !fn->is_obj()) throw RequestError(400, "tool_calls[].function must be an object", "messages");
    const Json* name = fn->get("name");
    if (!name || !name->is_str() || name->str.empty()) {
        throw RequestError(400, "tool_calls[].function.name must be a non-empty string", "messages");
    }
    ChatToolCall out;
    out.name = name->str;
    if (const Json* id = tc.get("id"); id && id->is_str()) out.id = id->str;
    Json args = make_obj();
    if (const Json* a = fn->get("arguments"); a && !a->is_null()) {
        if (a->is_str()) {
            const std::string t = trim_ws(a->str);
            if (!t.empty()) {
                try {
                    args = parse_json(t);
                } catch (const std::exception&) {
                    throw RequestError(400, "tool_calls[].function.arguments is not valid JSON", "messages");
                }
            }
        } else {
            args = *a;
        }
    }
    if (!args.is_obj()) throw RequestError(400, "tool_calls[].function.arguments must be a JSON object", "messages");
    out.arguments = render_tool_args(args);
    return out;
}

std::vector<ChatMessage> parse_messages(const Json& req, std::vector<std::vector<uint8_t>>& images, bool vision_enabled,
                                        const ImageFetchConfig* fetch_cfg) {
    const Json* msgs = req.get("messages");
    if (!msgs || !msgs->is_arr() || msgs->arr.empty()) {
        throw RequestError(400, "'messages' must be a non-empty array", "messages");
    }
    std::vector<ChatMessage> out;
    for (const auto& m : msgs->arr) {
        if (!m.is_obj()) throw RequestError(400, "each message must be an object", "messages");
        ChatMessage cm;
        const Json* role = m.get("role");
        if (!role || !role->is_str()) throw RequestError(400, "message.role is required", "messages");
        cm.role = role->str == "developer" ? "system" : role->str;
        if (cm.role != "system" && cm.role != "user" && cm.role != "assistant" && cm.role != "tool") {
            throw RequestError(400, "unknown message role: " + role->str, "messages");
        }
        parse_content(m.get("content"), cm, images, vision_enabled, fetch_cfg);
        const Json* rc = m.get("reasoning_content");
        if (!rc) rc = m.get("reasoning");
        cm.reasoning_content = text_of(rc);
        if (const Json* nm = m.get("name"); nm && nm->is_str()) cm.name = nm->str;
        if (const Json* tcs = m.get("tool_calls"); tcs && !tcs->is_null() && cm.role == "assistant") {
            if (!tcs->is_arr()) throw RequestError(400, "'tool_calls' must be an array", "messages");
            for (const Json& tc : tcs->arr) cm.tool_calls.push_back(parse_tool_call(tc));
        }
        if (const Json* id = m.get("tool_call_id"); id && id->is_str()) cm.tool_call_id = id->str;
        out.push_back(std::move(cm));
    }
    return out;
}

std::string tool_name_of(const Json& tool) {
    const Json* fn = tool.get("function");
    if (!fn) fn = &tool;
    const Json* n = fn->get("name");
    return n && n->is_str() ? n->str : "";
}

} // namespace

ChatRequest parse_chat_request(const Json& req, bool vision_enabled, const ImageFetchConfig* fetch_cfg) {
    ChatRequest cr;
    cr.messages = parse_messages(req, cr.images, vision_enabled, fetch_cfg);
    cr.gp = parse_gen_params(req);
    parse_chat_logprobs(req, cr.gp.logprobs, cr.gp.top_logprobs);
    cr.fmt.reasoning_effort = parse_reasoning_effort(req, 0.9);
    cr.stream = bool_field(req, "stream", false);
    if (const Json* so = req.get("stream_options"); so && so->is_obj()) {
        cr.include_usage = bool_field(*so, "include_usage", false);
    }
    cr.parallel_tool_calls = bool_field(req, "parallel_tool_calls", true);

    std::vector<const Json*> tools;
    if (const Json* t = req.get("tools"); t && !t->is_null()) {
        if (!t->is_arr()) throw RequestError(400, "'tools' must be an array", "tools");
        for (const Json& tool : t->arr) {
            if (!tool.is_obj()) throw RequestError(400, "each tool must be an object", "tools");
            const Json* type = tool.get("type");
            if (type && !(type->is_str() && type->str == "function")) {
                throw RequestError(400, "only tools of type \"function\" are supported", "tools");
            }
            const Json* fn = tool.get("function");
            if (fn && !fn->is_obj()) throw RequestError(400, "tools[].function must be an object", "tools");
            if (tool_name_of(tool).empty()) throw RequestError(400, "tools[].function.name must be a non-empty string", "tools");
            if (const Json* p = (fn ? fn : &tool)->get("parameters"); p && !p->is_null() && !p->is_obj()) {
                throw RequestError(400, "tools[].function.parameters must be an object", "tools");
            }
            tools.push_back(&tool);
        }
    }

    std::string choice = "auto";
    std::string forced;
    if (const Json* tc = req.get("tool_choice"); tc && !tc->is_null()) {
        if (tc->is_str()) {
            choice = tc->str;
            if (choice != "auto" && choice != "none" && choice != "required") {
                throw RequestError(400, "tool_choice must be \"auto\", \"none\", \"required\" or a function", "tool_choice");
            }
        } else if (tc->is_obj()) {
            const Json* fn = tc->get("function");
            const Json* name = fn && fn->is_obj() ? fn->get("name") : tc->get("name");
            if (!name || !name->is_str() || name->str.empty()) {
                throw RequestError(400, "tool_choice.function.name must be a non-empty string", "tool_choice");
            }
            forced = name->str;
            choice = "function";
        } else {
            throw RequestError(400, "tool_choice must be a string or an object", "tool_choice");
        }
    }
    if ((choice == "required" || choice == "function") && tools.empty()) {
        throw RequestError(400, "tool_choice \"" + (forced.empty() ? choice : forced) + "\" requires 'tools'", "tool_choice");
    }
    if (!forced.empty()) {
        auto it = std::find_if(tools.begin(), tools.end(), [&](const Json* t) { return tool_name_of(*t) == forced; });
        if (it == tools.end()) throw RequestError(400, "tool_choice names an undeclared tool: " + forced, "tool_choice");
        // Keep all declared tools in tool_declare so the prompt prefix stays identical for the KV Prefix Cache
        // and multi-turn tool call history remains consistent; the trailing system nudge selects the tool.
    }
    if (!tools.empty() && choice != "none") {
        cr.fmt.tools_json = render_tool_declare(tools);
        cr.tools_active = true;
        if (choice == "required") cr.fmt.trailing_system.push_back("You must invoke at least one of the declared tools.");
        if (!forced.empty()) cr.fmt.trailing_system.push_back("You must invoke the tool \"" + forced + "\".");
    }

    if (const Json* rf = req.get("response_format"); rf && !rf->is_null()) {
        const Json* type = rf->is_obj() ? rf->get("type") : nullptr;
        if (!type || !type->is_str()) throw RequestError(400, "response_format.type is required", "response_format");
        if (type->str == "json_object") {
            cr.grammar = JsonGrammar::any_object();
            cr.fmt.trailing_system.push_back(
                "Respond with a single valid JSON object only: no prose, no Markdown code fences.");
        } else if (type->str == "json_schema") {
            const Json* js = rf->get("json_schema");
            if (!js || !js->is_obj()) throw RequestError(400, "response_format.json_schema must be an object", "response_format");
            const Json* schema = js->get("schema");
            try {
                cr.grammar = schema ? JsonGrammar::from_schema(*schema) : JsonGrammar::any_object();
            } catch (const JsonSchemaError& e) {
                throw RequestError(400, std::string("unsupported response_format schema: ") + e.what(), "response_format");
            }
            std::string instr = "Respond with a single JSON value only (no prose, no Markdown code fences)";
            if (schema) instr += " that conforms to this JSON Schema: " + json_dump(*schema);
            else instr += ": a JSON object.";
            cr.fmt.trailing_system.push_back(instr);
        } else if (type->str != "text") {
            throw RequestError(400, "response_format.type must be \"text\", \"json_object\" or \"json_schema\"", "response_format");
        }
    }
    return cr;
}

// ---------------------------------------------------------------------------------------------------------------
// ChannelSplitter
// ---------------------------------------------------------------------------------------------------------------

ChannelSplitter::ChannelSplitter(const InklingTokenizer& tok, bool parse_tools)
    : tok_(tok), ids_(ChatTokenIds::from(tok)), parse_tools_(parse_tools) {}

void ChannelSplitter::flush_into(Delta& d) {
    d.reasoning += reasoning_utf8_.flush();
    d.content += content_utf8_.flush();
}

void ChannelSplitter::close_tool(Delta& d) {
    const Mode m = mode_;
    mode_ = Mode::Header;
    const std::string payload = trim_ws(tool_buf_);
    tool_buf_.clear();
    if (!parse_tools_) return; // tool_choice "none": no tool_calls are reported
    std::string name, args;
    if (m == Mode::ToolJson) {
        try {
            const Json j = parse_json(payload);
            if (j.is_obj()) {
                const Json* nm = j.get("name");
                const bool named = nm && nm->is_str() && !nm->str.empty();
                name = named ? nm->str : tool_name_;
                const Json* a = j.get("args");
                if (!a) a = j.get("arguments");
                if (a && a->is_str()) {
                    try {
                        args = json_dump(parse_json(a->str));
                    } catch (const std::exception&) {
                        args = a->str;
                    }
                } else if (a) {
                    args = json_dump(*a);
                } else {
                    // {"city": ..} under a NAME<|content_invoke_tool_json|> header: the object is the arguments
                    args = (!nm && !tool_name_.empty()) ? json_dump(j) : "{}";
                }
            }
        } catch (const std::exception&) {
            name.clear();
        }
    } else {
        name = tool_name_;
        try {
            args = json_dump(parse_json(payload));
        } catch (const std::exception&) {
            args = "{\"input\":" + jstr(payload) + "}";
        }
    }
    if (name.empty()) {
        // Malformed call: keep the text visible instead of dropping it.
        d.content += content_utf8_.flush();
        d.content += payload;
        return;
    }
    ToolCallOut tc;
    tc.index = next_index_++;
    tc.id = random_id("call_");
    tc.name = name;
    tc.arguments = args;
    d.tool_calls.push_back(std::move(tc));
}

ChannelSplitter::Delta ChannelSplitter::feed(int32_t id) {
    Delta d;
    if (finished_) return d;
    const bool in_tool = mode_ == Mode::ToolJson || mode_ == Mode::ToolText;
    if (id == ids_.end_sampling || id == ids_.msg_user || id == ids_.msg_system || id == ids_.msg_tool) {
        Delta f = finish();
        f.stop = true;
        return f;
    }
    if (id == ids_.thinking || id == ids_.text) {
        if (in_tool) close_tool(d);
        flush_into(d);
        mode_ = id == ids_.thinking ? Mode::Thinking : Mode::Content;
        saw_channel_ = true;
        header_buf_.clear();
        fallback_.clear();
        return d;
    }
    if (id == ids_.invoke_json || id == ids_.invoke_text) {
        if (in_tool) close_tool(d);
        flush_into(d);
        tool_name_ = trim_ws(header_buf_);
        header_buf_.clear();
        tool_buf_.clear();
        saw_channel_ = true;
        fallback_.clear();
        mode_ = id == ids_.invoke_json ? Mode::ToolJson : Mode::ToolText;
        return d;
    }
    if (id == ids_.model || id == ids_.end_msg) {
        if (in_tool) close_tool(d);
        flush_into(d);
        mode_ = Mode::Header;
        header_buf_.clear();
        return d;
    }
    if (tok_.is_special(id)) return d;

    const std::string piece = tok_.decode_token(id);
    switch (mode_) {
        case Mode::Thinking: d.reasoning = reasoning_utf8_.push(piece); break;
        case Mode::Content:
            d.content = content_utf8_.push(piece);
            d.in_content = true;
            break;
        case Mode::ToolJson:
        case Mode::ToolText: tool_buf_ += piece; break;
        case Mode::Header:
            header_buf_ += piece;
            if (!saw_channel_) {
                fallback_ += piece;
                d.is_fallback_candidate = true;
            }
            break;
    }
    return d;
}

ChannelSplitter::Delta ChannelSplitter::finish() {
    Delta d;
    if (finished_) return d;
    finished_ = true;
    if (mode_ == Mode::ToolJson || mode_ == Mode::ToolText) close_tool(d);
    flush_into(d);
    if (!saw_channel_) d.content += fallback_;
    return d;
}

// ---------------------------------------------------------------------------------------------------------------
// StopFilter / ChunkedDecoder
// ---------------------------------------------------------------------------------------------------------------

StopFilter::StopFilter(std::vector<std::string> stops) {
    for (auto& s : stops) {
        if (!s.empty()) stops_.push_back(std::move(s));
    }
}

StopFilter::Out StopFilter::push(const std::string& s) {
    Out out;
    if (matched_) return out;
    if (stops_.empty()) {
        out.text = s;
        return out;
    }
    pending_ += s;
    size_t best = std::string::npos;
    for (const auto& st : stops_) best = std::min(best, pending_.find(st));
    if (best != std::string::npos) {
        out.text = pending_.substr(0, best);
        out.matched = true;
        matched_ = true;
        pending_.clear();
        return out;
    }
    size_t hold = 0;
    for (const auto& st : stops_) {
        for (size_t k = std::min(st.size() - 1, pending_.size()); k > hold; --k) {
            if (pending_.compare(pending_.size() - k, k, st, 0, k) == 0) {
                hold = k;
                break;
            }
        }
    }
    out.text = pending_.substr(0, pending_.size() - hold);
    pending_.erase(0, pending_.size() - hold);
    return out;
}

std::string StopFilter::flush() {
    std::string out;
    out.swap(pending_);
    return out;
}

ChunkedDecoder::Status ChunkedDecoder::feed(std::string& buf, std::string& body) {
    constexpr size_t kMaxLine = 4096;
    while (true) {
        switch (state_) {
            case State::Size: {
                const size_t eol = buf.find("\r\n");
                if (eol == std::string::npos) return buf.size() > kMaxLine ? Status::Error : Status::NeedMore;
                std::string line = buf.substr(0, eol);
                buf.erase(0, eol + 2);
                const size_t semi = line.find(';'); // chunk extensions are ignored
                if (semi != std::string::npos) line.resize(semi);
                line = trim_ws(line);
                if (line.empty() || line.size() > 15) return Status::Error;
                size_t size = 0;
                for (char c : line) {
                    int v;
                    if (c >= '0' && c <= '9') v = c - '0';
                    else if (c >= 'a' && c <= 'f') v = c - 'a' + 10;
                    else if (c >= 'A' && c <= 'F') v = c - 'A' + 10;
                    else return Status::Error;
                    size = size * 16 + static_cast<size_t>(v);
                }
                if (size == 0) {
                    state_ = State::Trailer;
                } else {
                    if (body.size() + size > max_body_) return Status::TooLarge;
                    remaining_ = size;
                    state_ = State::Data;
                }
                break;
            }
            case State::Data: {
                const size_t n = std::min(remaining_, buf.size());
                body.append(buf, 0, n);
                buf.erase(0, n);
                remaining_ -= n;
                if (remaining_ > 0) return Status::NeedMore;
                state_ = State::DataEnd;
                break;
            }
            case State::DataEnd:
                if (buf.size() < 2) return Status::NeedMore;
                if (buf[0] != '\r' || buf[1] != '\n') return Status::Error;
                buf.erase(0, 2);
                state_ = State::Size;
                break;
            case State::Trailer: {
                const size_t eol = buf.find("\r\n");
                if (eol == std::string::npos) return buf.size() > kMaxLine ? Status::Error : Status::NeedMore;
                const bool last = eol == 0;
                // Trailers are discarded, so without a cap a client could stream them forever.
                trailer_bytes_ += eol + 2;
                if (trailer_bytes_ > kMaxTrailerBytes) return Status::TooLarge;
                buf.erase(0, eol + 2);
                if (last) {
                    state_ = State::Done;
                    return Status::Done;
                }
                break;
            }
            case State::Done: return Status::Done;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Host sampling
// ---------------------------------------------------------------------------------------------------------------

int32_t sample_host(const std::vector<float>& logits, const GenParams& p, uint64_t seed) {
    if (logits.empty()) throw std::runtime_error("prefill returned no logits");
    const int32_t n = static_cast<int32_t>(logits.size());
    if (p.temperature <= 0.0f) {
        return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    std::vector<int32_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    int32_t keep = n;
    if (p.top_k > 0 && p.top_k < n) {
        keep = p.top_k;
        std::partial_sort(idx.begin(), idx.begin() + keep, idx.end(),
                          [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    } else {
        std::sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    }
    const float mx = logits[idx[0]];
    std::vector<double> probs(keep);
    double sum = 0.0;
    for (int32_t i = 0; i < keep; ++i) {
        probs[i] = std::exp(static_cast<double>(logits[idx[i]] - mx) / p.temperature);
        sum += probs[i];
    }
    int32_t cut = keep;
    if (p.min_p > 0.0f) {
        const double thr = p.min_p * probs[0];
        for (int32_t i = 1; i < cut; ++i) {
            if (probs[i] < thr) { cut = i; break; }
        }
    }
    if (p.top_p < 1.0f) {
        double acc = 0.0;
        for (int32_t i = 0; i < cut; ++i) {
            acc += probs[i] / sum;
            if (acc >= p.top_p) { cut = i + 1; break; }
        }
    }
    double tot = 0.0;
    for (int32_t i = 0; i < cut; ++i) tot += probs[i];
    std::mt19937_64 rng(seed);
    double r = std::uniform_real_distribution<double>(0.0, tot)(rng);
    for (int32_t i = 0; i < cut; ++i) {
        r -= probs[i];
        if (r <= 0.0) return idx[i];
    }
    return idx[cut - 1];
}

int32_t sample_candidates(const float* logits, int32_t n, const int32_t* cand, int32_t ncand, const GenParams& p,
                          uint64_t seed) {
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    std::vector<int32_t> ids;
    if (cand) {
        ids.reserve(static_cast<size_t>(ncand));
        for (int32_t i = 0; i < ncand; ++i) {
            const int32_t id = cand[i];
            if (id >= 0 && id < n && logits[id] > kNegInf) ids.push_back(id);
        }
    } else {
        ids.reserve(static_cast<size_t>(n));
        for (int32_t id = 0; id < n; ++id) {
            if (logits[id] > kNegInf) ids.push_back(id);
        }
    }
    if (ids.empty()) return cand && ncand > 0 ? cand[0] : 0;
    int32_t best = ids[0];
    for (int32_t id : ids) {
        if (logits[id] > logits[best]) best = id;
    }
    if (p.temperature <= 0.0f) return best;

    auto by_logit = [&](int32_t a, int32_t b) { return logits[a] > logits[b]; };
    if (p.top_k > 0 && static_cast<size_t>(p.top_k) < ids.size()) {
        std::nth_element(ids.begin(), ids.begin() + p.top_k, ids.end(), by_logit);
        ids.resize(static_cast<size_t>(p.top_k));
    }
    const double mx = logits[best];
    const double inv_t = 1.0 / p.temperature;
    std::vector<double> w(ids.size());
    double sum = 0.0; // mass of the top_k set: min_p and top_p cut relative to it (sample_host semantics)
    for (size_t i = 0; i < ids.size(); ++i) {
        w[i] = std::exp((static_cast<double>(logits[ids[i]]) - mx) * inv_t);
        sum += w[i];
    }
    std::vector<size_t> order(ids.size());
    std::iota(order.begin(), order.end(), size_t{0});
    if (p.min_p > 0.0f) {
        const double thr = p.min_p; // the top token has weight 1
        order.erase(std::remove_if(order.begin(), order.end(), [&](size_t i) { return w[i] < thr; }), order.end());
    }
    if (p.top_p < 1.0f) {
        auto by_w = [&](size_t a, size_t b) { return w[a] > w[b]; };
        // Sort a head first; the cut lands inside it unless the distribution is very flat.
        size_t head = std::min<size_t>(order.size(), 1024);
        bool cut_done = false;
        for (int pass = 0; pass < 2 && !cut_done; ++pass) {
            if (head < order.size()) {
                std::nth_element(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(head), order.end(), by_w);
            }
            std::sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(head), by_w);
            double acc = 0.0;
            for (size_t i = 0; i < head; ++i) {
                acc += w[order[i]] / sum;
                if (acc >= p.top_p) {
                    order.resize(i + 1);
                    cut_done = true;
                    break;
                }
            }
            if (head == order.size()) break;
            head = order.size();
        }
    }
    double tot = 0.0;
    for (size_t i : order) tot += w[i];
    std::mt19937_64 rng(seed);
    double r = std::uniform_real_distribution<double>(0.0, tot)(rng);
    for (size_t i : order) {
        r -= w[i];
        if (r <= 0.0) return ids[i];
    }
    return ids[order.back()];
}

// ---------------------------------------------------------------------------------------------------------------
// HTTP request framing
// ---------------------------------------------------------------------------------------------------------------

bool parse_header_fields(const std::string& block, HttpHeaders& out) {
    auto is_ows = [](char c) { return c == ' ' || c == '\t'; };
    size_t pos = 0;
    while (pos < block.size()) {
        size_t eol = block.find('\n', pos);
        if (eol == std::string::npos) eol = block.size();
        std::string line = block.substr(pos, eol - pos);
        pos = eol + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const size_t colon = line.find(':');
        // "Name : v" or a folded " v" line must not be re-read as some other header (RFC 9112 5.1 / 5.2)
        if (colon == std::string::npos || colon == 0) return false;
        for (size_t i = 0; i < colon; ++i) {
            const unsigned char c = static_cast<unsigned char>(line[i]);
            if (c <= 0x20 || c == 0x7F) return false;
        }
        size_t a = colon + 1, b = line.size();
        while (a < b && is_ows(line[a])) ++a;
        while (b > a && is_ows(line[b - 1])) --b;
        out.emplace_back(to_lower(line.substr(0, colon)), line.substr(a, b - a));
    }
    return true;
}

BodyFraming body_framing(const HttpHeaders& headers, bool require_length, size_t max_body) {
    BodyFraming f;
    bool have_len = false, have_te = false, too_large = false;
    size_t len = 0;
    std::vector<std::string> codings;
    for (const auto& [name, value] : headers) {
        if (name == "content-length") {
            // strtoull would also take "+5", " 5", "-0" and wrap on overflow
            if (value.empty() || value.size() > 19 ||
                !std::all_of(value.begin(), value.end(), [](char c) { return c >= '0' && c <= '9'; })) {
                f.error = 400;
                return f;
            }
            const size_t v = static_cast<size_t>(std::stoull(value));
            if (have_len && v != len) {
                f.error = 400;
                return f;
            }
            have_len = true;
            len = v;
            too_large = v > max_body;
        } else if (name == "transfer-encoding") {
            have_te = true;
            size_t p = 0;
            while (p <= value.size()) {
                size_t q = value.find(',', p);
                if (q == std::string::npos) q = value.size();
                std::string c = to_lower(trim_ws(value.substr(p, q - p)));
                if (!c.empty()) codings.push_back(std::move(c));
                p = q + 1;
            }
        }
    }
    if (have_te) {
        if (have_len) f.error = 400;
        else if (codings.empty()) f.error = 400;
        else if (codings.size() != 1 || codings[0] != "chunked") f.error = 501;
        else f.kind = BodyFraming::Kind::Chunked;
        return f;
    }
    if (have_len) {
        if (too_large) {
            f.error = 413;
            return f;
        }
        f.kind = BodyFraming::Kind::Length;
        f.length = len;
        return f;
    }
    if (require_length) f.error = 411;
    return f;
}

// ---------------------------------------------------------------------------------------------------------------
// TokenPolicy
// ---------------------------------------------------------------------------------------------------------------

TokenPolicy::TokenPolicy(const InklingTokenizer& tok, float presence, float frequency,
                         std::shared_ptr<const JsonGrammar> grammar, bool tools_active)
    : tok_(tok), ids_(ChatTokenIds::from(tok)), presence_(presence), frequency_(frequency),
      grammar_(std::move(grammar)), tools_active_(tools_active) {
    if (grammar_) {
        vocab_ = TokenVocab::get(tok);
        matcher_.emplace(grammar_);
    }
}

void TokenPolicy::accept(int32_t t) {
    const bool special = tok_.is_special(t);
    if ((presence_ != 0.0f || frequency_ != 0.0f) && !special && t >= 0) {
        if (counts_.size() <= static_cast<size_t>(t)) counts_.resize(static_cast<size_t>(tok_.vocab_size()) + 1, 0);
        if (counts_[static_cast<size_t>(t)]++ == 0) counts_ids_.push_back(t);
    }
    if (!grammar_) return;
    if (t == ids_.thinking) {
        if (phase_ != Phase::Closed) phase_ = Phase::Thinking;
    } else if (t == ids_.text) {
        if (phase_ != Phase::Closed) phase_ = Phase::Content;
    } else if (t == ids_.invoke_json || t == ids_.invoke_text) {
        phase_ = Phase::Tool;
        tool_called_ = true;
    } else if (t == ids_.end_msg) {
        if (phase_ == Phase::Content) phase_ = Phase::Closed;
        else if (phase_ != Phase::Closed) phase_ = Phase::Header;
    } else if (t == ids_.model) {
        if (phase_ != Phase::Closed) phase_ = Phase::Header;
    } else if (!special && phase_ == Phase::Content) {
        const std::string bytes = tok_.decode_token(t);
        if (!matcher_->advance(bytes)) std::fprintf(stderr, "[server] grammar rejected a sampled token (%d)\n", t);
    }
}

int32_t TokenPolicy::sample(std::vector<float>& logits, const GenParams& gp, uint64_t seed) {
    const int32_t n = static_cast<int32_t>(logits.size());
    for (int32_t id : counts_ids_) {
        if (id < n) logits[id] -= frequency_ * static_cast<float>(counts_[static_cast<size_t>(id)]) + presence_;
    }
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    auto block = [&](int32_t id) {
        if (id >= 0 && id < n) logits[id] = kNegInf;
    };
    auto block_turn_end = [&] {
        block(ids_.end_sampling);
        block(ids_.msg_user);
        block(ids_.msg_system);
        block(ids_.msg_tool);
    };
    int32_t t;
    if (!grammar_) {
        t = sample_candidates(logits.data(), n, nullptr, 0, gp, seed);
    } else {
        switch (phase_) {
            case Phase::Header:
                if (!tools_active_) {
                    // No tools: the next message must open a channel (the answer goes through <|content_text|>).
                    allowed_.clear();
                    for (int32_t id : {ids_.thinking, ids_.text, ids_.model}) {
                        if (id >= 0) allowed_.push_back(id);
                    }
                    t = sample_candidates(logits.data(), n, allowed_.data(), static_cast<int32_t>(allowed_.size()), gp, seed);
                    break;
                }
                if (!tool_called_) block_turn_end();
                t = sample_candidates(logits.data(), n, nullptr, 0, gp, seed);
                break;
            case Phase::Thinking:
                block_turn_end();
                t = sample_candidates(logits.data(), n, nullptr, 0, gp, seed);
                break;
            case Phase::Tool:
                block(ids_.msg_user);
                block(ids_.msg_system);
                block(ids_.msg_tool);
                t = sample_candidates(logits.data(), n, nullptr, 0, gp, seed);
                break;
            case Phase::Content: {
                const auto t0 = std::chrono::steady_clock::now();
                allowed_.clear();
                json_allowed_tokens(*matcher_, *vocab_, allowed_);
                if (matcher_->can_finish()) {
                    if (ids_.end_msg >= 0) allowed_.push_back(ids_.end_msg);
                    if (ids_.end_sampling >= 0) allowed_.push_back(ids_.end_sampling);
                }
                if (allowed_.empty()) {
                    // Unreachable for a dead-end-free grammar; end the turn rather than emit an invalid token.
                    t = ids_.end_sampling;
                } else {
                    t = sample_candidates(logits.data(), n, allowed_.data(), static_cast<int32_t>(allowed_.size()), gp, seed);
                }
                // Single writer (the sampling thread): relaxed load + store is enough, readers only need no tearing.
                const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
                mask_ns_.store(mask_ns_.load(std::memory_order_relaxed) + static_cast<int64_t>(ns), std::memory_order_relaxed);
                masked_steps_.store(masked_steps_.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
                break;
            }
            case Phase::Closed:
            default:
                t = ids_.end_sampling;
                break;
        }
    }
    accept(t);
    return t;
}

bool TokenPolicy::try_accept(int32_t t) {
    if (!grammar_ || presence_ != 0.0f || frequency_ != 0.0f) return false;
    const bool turn_break = t == ids_.msg_user || t == ids_.msg_system || t == ids_.msg_tool;
    const bool turn_end = turn_break || t == ids_.end_sampling;
    bool ok = false;
    switch (phase_) {
        case Phase::Header:
            ok = tools_active_ ? !(turn_end && !tool_called_) : (t == ids_.thinking || t == ids_.text || t == ids_.model);
            break;
        case Phase::Thinking: ok = !turn_end; break;
        case Phase::Tool: ok = !turn_break; break;
        case Phase::Content:
        case Phase::Closed: ok = false; break;
    }
    if (ok) accept(t);
    return ok;
}

std::shared_ptr<TokenPolicy> make_token_policy(const InklingTokenizer& tok, const ChatRequest& req) {
    if (!req.grammar) return nullptr; // penalties alone run on the GPU (SamplerParams)
    return std::make_shared<TokenPolicy>(tok, req.gp.presence_penalty, req.gp.frequency_penalty, req.grammar,
                                         req.tools_active);
}

} // namespace inkling
