// Host-only tests of the OpenAI API layer: chat template rendering (tools), channel splitting / tool-call parsing,
// the JSON (Schema) grammar and its token mask, stop sequences, chunked request bodies and constrained sampling,
// request validation (non-finite numbers, JSON string edge cases) and HTTP body framing.
// No GPU use. The tokenizer-backed tests need the model GGUF (argv[1], else tests/test_paths.hpp); without it they SKIP.

#include "inkling/draft_provider.hpp"
#include "inkling/dspark.hpp"
#include "inkling/gguf.hpp"
#include "inkling/image_decode.hpp"
#include "inkling/json.hpp"
#include "inkling/json_grammar.hpp"
#include "inkling/logprobs.hpp"
#include "inkling/ngram_eval.hpp"
#include "inkling/openai_api.hpp"
#include "inkling/quality_metrics.hpp"
#include "inkling/sampling.hpp"
#include "inkling/server_auth.hpp"
#include "inkling/server_common.hpp"
#include "inkling/server_metrics.hpp"
#include "inkling/tokenizer.hpp"
#include "test_exif_orientation.hpp"
#include "test_image_fetch.hpp"
#include "test_image_resize.hpp"
#include "test_json_grammar_ext.hpp"
#include "test_logprobs.hpp"
#include "test_paged_kv.hpp"
#include "test_paths.hpp"
#include "test_prefix_plan.hpp"
#include "test_server_auth.hpp"
#include "test_server_metrics.hpp"
#include "test_stbi_guard.hpp"

#include <algorithm>
#include <cstring>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <new>
#include <optional>
#include <random>
#include <thread>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include <unistd.h>

using namespace inkling;

namespace {

int g_pass = 0, g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("  FAIL: %s\n", what.c_str());
    }
}

void check_eq(const std::string& got, const std::string& want, const std::string& what) {
    if (got != want) {
        std::printf("  got : %s\n  want: %s\n", got.c_str(), want.c_str());
    }
    check(got == want, what);
}

int expect_status(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const RequestError& e) {
        return e.status;
    }
    return 0;
}

// Expected strings rendered from the GGUF's tokenizer.chat_template with jinja2 (HF tojson semantics), plus the
// generation prompt the server appends.
void test_format_chat(const InklingTokenizer& tok) {
    std::printf("[format_chat]\n");
    const std::string req = R"({
      "messages": [
        {"role":"developer","content":"You are helpful."},
        {"role":"user","content":"What is the weather in Tokyo? Also 2+3?"},
        {"role":"assistant","content":null,"reasoning_content":"Need tools.","tool_calls":[
          {"id":"call_a","type":"function","function":{"name":"get_weather","arguments":"{\"unit\":\"c\",\"city\":\"Tokyo\"}"}},
          {"id":"call_b","type":"function","function":{"name":"calculate","arguments":"{\"expression\":\"2+3\",\"opts\":{\"z\":1,\"a\":[1.5,2,\"x\\n\"]}}"}}]},
        {"role":"tool","tool_call_id":"call_a","content":"{\"temp\":21}"},
        {"role":"tool","tool_call_id":"call_b","content":"5"},
        {"role":"assistant","content":"","tool_calls":[{"id":"call_c","type":"function","function":{"name":"calculate","arguments":""}}]},
        {"role":"tool","name":"calculate","content":"0"}
      ],
      "tools": [
        {"type":"function","function":{"name":"get_weather","description":"Get the current weather for a city","parameters":{"type":"object","properties":{"unit":{"type":"string","enum":["c","f"]},"city":{"type":"string","description":"City name, e.g. 東京"}},"required":["city"]}}},
        {"type":"function","function":{"name":"calculate","parameters":{"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]}}}
      ],
      "reasoning_effort": 0.7
    })";
    ChatRequest cr = parse_chat_request(parse_json(req));
    const std::string want =
        R"(<|message_system|>tool_declare<|content_xml|>[{"description":"Get the current weather for a city","name":"get_weather","parameters":{"properties":{"city":{"description":"City name, e.g. 東京","type":"string"},"unit":{"enum":["c","f"],"type":"string"}},"required":["city"],"type":"object"},"type":"function"},{"description":"","name":"calculate","parameters":{"properties":{"expression":{"type":"string"}},"required":["expression"],"type":"object"},"type":"function"}]<|end_message|>)"
        R"(<|message_system|><|content_text|>You are helpful.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|>)"
        R"(<|message_user|><|content_text|>What is the weather in Tokyo? Also 2+3?<|end_message|>)"
        R"(<|message_model|><|content_thinking|>Need tools.<|end_message|>)"
        R"(<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Tokyo","unit":"c"}}<|end_message|>)"
        R"(<|message_model|>calculate<|content_invoke_tool_json|>{"name":"calculate","args":{"expression":"2+3","opts":{"z":1,"a":[1.5,2,"x\n"]}}}<|end_message|><|content_model_end_sampling|>)"
        R"(<|message_tool|>get_weather<|content_text|>{"temp":21}<|end_message|><|message_tool|>calculate<|content_text|>5<|end_message|>)"
        R"(<|message_model|>calculate<|content_invoke_tool_json|>{"name":"calculate","args":{}}<|end_message|><|content_model_end_sampling|>)"
        R"(<|message_tool|>calculate<|content_text|>0<|end_message|><|message_model|>)";
    check_eq(tok.format_chat(cr.messages, cr.fmt), want, "tools + tool_calls + tool results match the GGUF template");
    check(cr.tools_active, "tools_active with tool_choice auto");

    ChatRequest r0 = parse_chat_request(parse_json(R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":0})"));
    check_eq(tok.format_chat(r0.messages, r0.fmt),
             "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>hi<|end_message|><|message_model|>",
             "reasoning_effort=0 renders as 0");
    ChatRequest rlow = parse_chat_request(parse_json(R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"low"})"));
    check(tok.format_chat(rlow.messages, rlow.fmt).find("Thinking effort level: 0.2<|end_message|>") != std::string::npos,
          "reasoning_effort level names map like effort_map");

    const std::string tools1 =
        R"("tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}},{"type":"function","function":{"name":"calculate"}}])";
    ChatRequest rn = parse_chat_request(parse_json(R"({"messages":[{"role":"user","content":"hi"}],"tool_choice":"none",)" + tools1 + "}"));
    check(rn.fmt.tools_json.empty() && !rn.tools_active, "tool_choice none omits tool_declare");
    check(tok.format_chat(rn.messages, rn.fmt).find("tool_declare") == std::string::npos, "no tool_declare in prompt with none");

    ChatRequest rr = parse_chat_request(parse_json(R"({"messages":[{"role":"user","content":"hi"}],"tool_choice":"required",)" + tools1 + "}"));
    check(tok.format_chat(rr.messages, rr.fmt)
                  .find("<|message_system|><|content_text|>You must invoke at least one of the declared tools.<|end_message|><|message_model|>") !=
              std::string::npos,
          "tool_choice required appends the nudge right before the generation prompt");

    ChatRequest rf = parse_chat_request(parse_json(
        R"({"messages":[{"role":"user","content":"hi"}],"tool_choice":{"type":"function","function":{"name":"calculate"}},)" + tools1 + "}"));
    const std::string pf = tok.format_chat(rf.messages, rf.fmt);
    check(pf.find("\"name\":\"calculate\"") != std::string::npos && pf.find("\"name\":\"get_weather\"") != std::string::npos,
          "named tool_choice preserves all tool declarations");
    check_eq(rf.fmt.tools_json, rr.fmt.tools_json, "named tool_choice keeps identical tools_json prefix for Prefix Cache");
    check(pf.find("You must invoke the tool \"calculate\".") != std::string::npos, "named tool_choice nudge");
    check(expect_status([&] {
              parse_chat_request(parse_json(
                  R"({"messages":[{"role":"user","content":"hi"}],"tool_choice":{"type":"function","function":{"name":"nope"}},)" + tools1 + "}"));
          }) == 400,
          "named tool_choice for an undeclared tool -> 400");
    check(expect_status([&] { parse_chat_request(parse_json(R"({"messages":[{"role":"user","content":"hi"}],"tool_choice":"required"})")); }) == 400,
          "tool_choice required without tools -> 400");
    check(expect_status([&] { parse_chat_request(parse_json(R"({"messages":[{"role":"robot","content":"hi"}]})")); }) == 400,
          "unknown role -> 400");
    check(expect_status([&] {
              parse_chat_request(parse_json(
                  R"({"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"x","type":"function","function":{"name":"f","arguments":"{bad"}}]}]})"));
          }) == 400,
          "malformed tool_calls arguments -> 400");
    check(expect_status([&] { parse_chat_request(parse_json(R"({"messages":[{"role":"user","content":"hi"}],"stop":["a","b","c","d","e"]})")); }) == 400,
          "more than 4 stop sequences -> 400");
    check(expect_status([&] { parse_chat_request(parse_json(R"({"messages":[{"role":"user","content":"hi"}],"stop":7})")); }) == 400,
          "non-string stop -> 400");
    check(expect_status([&] { parse_chat_request(parse_json(R"({"messages":[{"role":"user","content":"hi"}],"presence_penalty":2.5})")); }) == 400,
          "presence_penalty out of range -> 400");
    check(expect_status([&] {
              parse_chat_request(parse_json(R"({"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"xml"}})"));
          }) == 400,
          "unknown response_format type -> 400");
    ChatRequest rpol = parse_chat_request(parse_json(
        R"({"messages":[{"role":"user","content":"hi"}],"user":"u1","store":false,"metadata":{"k":"v"},"service_tier":"auto","parallel_tool_calls":false,"frequency_penalty":0.5,"stop":"END"})"));
    check(!rpol.parallel_tool_calls && rpol.gp.frequency_penalty == 0.5f && rpol.gp.stop.size() == 1, "OpenAI polish fields parse");

    // content forms: null user content emits no text block; parts emit one block each
    ChatRequest rc = parse_chat_request(parse_json(
        R"({"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]},{"role":"user","content":null}],"reasoning_effort":0.9})"));
    check_eq(tok.format_chat(rc.messages, rc.fmt),
             "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>a<|end_message|><|message_user|><|content_text|>b<|end_message|><|message_model|>",
             "content parts and null content follow the template");

    // tojson details: Python float repr, int digits, unicode kept, nested order kept
    Json j = parse_json(R"({"b":{"z":1e2,"a":-0},"a":[0.1,1E-7,12345678901234567890,1.0,"é\u0001"]})");
    check_eq(render_tool_args(j), R"({"a":[0.1,1e-07,12345678901234567890,1.0,"é\u0001"],"b":{"z":100.0,"a":0}})",
             "render_tool_args = dictsort + tojson(separators)");
    check_eq(json_dump(j, true), R"({"a":[0.1,1e-07,12345678901234567890,1.0,"é\u0001"],"b":{"a":0,"z":100.0}})",
             "json_dump sort_keys is recursive");
}

std::vector<int32_t> toks_of(const InklingTokenizer& tok, const std::string& s) { return tok.encode(s); }

struct SplitOut {
    std::string reasoning, content;
    std::vector<ToolCallOut> calls;
    bool stopped = false;
};

SplitOut run_splitter(const InklingTokenizer& tok, const std::string& text, bool tools = true) {
    ChannelSplitter sp(tok, tools);
    SplitOut o;
    for (int32_t id : toks_of(tok, text)) {
        auto d = sp.feed(id);
        o.reasoning += d.reasoning;
        o.content += d.content;
        o.calls.insert(o.calls.end(), d.tool_calls.begin(), d.tool_calls.end());
        if (d.stop) {
            o.stopped = true;
            break;
        }
    }
    auto d = sp.finish();
    o.reasoning += d.reasoning;
    o.content += d.content;
    o.calls.insert(o.calls.end(), d.tool_calls.begin(), d.tool_calls.end());
    return o;
}

void test_splitter(const InklingTokenizer& tok) {
    std::printf("[ChannelSplitter]\n");
    {
        auto o = run_splitter(tok,
                              "<|content_thinking|>I should check the weather.<|end_message|><|message_model|>get_weather"
                              "<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Tokyo\",\"unit\":\"c\"}}"
                              "<|end_message|><|content_model_end_sampling|>");
        check_eq(o.reasoning, "I should check the weather.", "thinking + tool: reasoning");
        check(o.content.empty(), "thinking + tool: no content (no header leak)");
        check(o.calls.size() == 1 && o.calls[0].name == "get_weather" && o.calls[0].index == 0, "thinking + tool: one call");
        if (!o.calls.empty()) {
            check_eq(o.calls[0].arguments, R"({"city":"Tokyo","unit":"c"})", "thinking + tool: arguments string");
            check(o.calls[0].id.rfind("call_", 0) == 0, "tool call id has call_ prefix");
        }
        check(o.stopped, "end_sampling stops");
    }
    {
        auto o = run_splitter(tok,
                              "<|content_thinking|>two calls<|end_message|>"
                              "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>"
                              "<|message_model|>calculate<|content_invoke_tool_json|>{\"name\":\"calculate\",\"args\":{\"expression\":\"2*21\"}}<|end_message|>"
                              "<|content_model_end_sampling|>");
        check(o.calls.size() == 2, "parallel: two calls");
        if (o.calls.size() == 2) {
            check(o.calls[0].index == 0 && o.calls[1].index == 1, "parallel: sequential indices");
            check(o.calls[1].name == "calculate" && o.calls[1].arguments == R"({"expression":"2*21"})", "parallel: second call");
            check(o.calls[0].id != o.calls[1].id, "parallel: distinct ids");
        }
        check(o.content.empty(), "parallel: no content");
    }
    {
        // reasoning_effort=0: the turn starts with the tool name header right after the generation prompt
        auto o = run_splitter(tok, "get_weather<|content_invoke_tool_json|>{\"city\":\"Osaka\"}<|end_message|><|content_model_end_sampling|>");
        check(o.content.empty(), "direct tool call: ZERO header text in content");
        check(o.calls.size() == 1 && o.calls[0].name == "get_weather" && o.calls[0].arguments == R"({"city":"Osaka"})",
              "direct tool call: header names the tool, object is the arguments");
        auto o2 = run_splitter(tok, "calculate<|content_invoke_tool_json|>{\"name\":\"calculate\",\"arguments\":{\"expression\":\"1+1\"}}<|end_message|>");
        check(o2.calls.size() == 1 && o2.calls[0].arguments == R"({"expression":"1+1"})", "\"arguments\" accepted in place of \"args\"");
    }
    {
        auto o = run_splitter(tok, "get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":");
        check(o.calls.empty(), "malformed (truncated) tool JSON: no call");
        check(o.content.find("\"city\":") != std::string::npos, "malformed tool JSON is kept visible as content");
        auto o2 = run_splitter(tok, "<|content_invoke_tool_json|>[1,2]<|end_message|><|content_model_end_sampling|>");
        check(o2.calls.empty() && o2.content == "[1,2]", "unnamed non-object tool JSON falls back to content");
    }
    {
        auto o = run_splitter(tok, "Hello world, no channels here.<|content_model_end_sampling|>");
        check_eq(o.content, "Hello world, no channels here.", "plain text without channel tokens is the content");
        auto o2 = run_splitter(tok, "<|content_thinking|>hmm<|end_message|><|message_model|><|content_text|>こんにちは<|end_message|><|content_model_end_sampling|>");
        check(o2.reasoning == "hmm" && o2.content == "こんにちは", "thinking + text channels");
        auto o3 = run_splitter(tok, "<|content_text|>answer<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"city\":\"x\"}<|end_message|>", false);
        check(o3.content == "answer" && o3.calls.empty(), "parse_tools=false (tool_choice none) reports no tool_calls");
    }
}

void test_grammar(const InklingTokenizer& tok) {
    std::printf("[JsonGrammar]\n");
    auto obj = JsonGrammar::any_object();
    auto valid = [](const std::shared_ptr<const JsonGrammar>& g, const std::string& s) {
        JsonMatcher m(g);
        return m.advance(s) && m.can_finish();
    };
    auto prefix_ok = [](const std::shared_ptr<const JsonGrammar>& g, const std::string& s) {
        JsonMatcher m(g);
        return m.advance(s);
    };
    check(valid(obj, R"({"a": [1, -2.5e3, true, null, "x\"é"], "b": {}})"), "json_object accepts a full object");
    check(valid(obj, "{\n  \"k\": [ ]\n}"), "json_object accepts pretty-printed whitespace");
    check(!prefix_ok(obj, "[1]"), "json_object rejects an array root");
    check(!prefix_ok(obj, "\"s\""), "json_object rejects a string root");
    check(!prefix_ok(obj, R"({"a" 1})"), "missing colon rejected");
    check(!prefix_ok(obj, R"({"a":01})"), "leading zero rejected");
    check(!prefix_ok(obj, R"({"a":1} )"), "nothing (not even whitespace) after the root");
    check(!prefix_ok(obj, "{\"a\":\"x\ny\"}"), "raw control character in string rejected");
    check(!prefix_ok(obj, R"({"a":tru})"), "bad literal rejected");
    check(!valid(obj, R"({"a":1)"), "unclosed object cannot finish");
    check(!prefix_ok(obj, "{" + std::string(60, ' ')), "whitespace runs are capped");

    const char* schema_text = R"({
      "type":"object",
      "properties":{
        "name":{"type":"string"},
        "age":{"type":"integer"},
        "score":{"type":"number"},
        "active":{"type":"boolean"},
        "nickname":{"type":["string","null"]},
        "role":{"enum":["admin","user","guest"]},
        "tags":{"type":"array","items":{"type":"string"}},
        "address":{"$ref":"#/$defs/address"},
        "kind":{"const":"person"}
      },
      "required":["name","age","active","role","address"],
      "additionalProperties":false,
      "$defs":{"address":{"type":"object","properties":{"city":{"type":"string"},"zip":{"anyOf":[{"type":"integer"},{"type":"null"}]}},"required":["city"],"additionalProperties":false}}
    })";
    auto g = JsonGrammar::from_schema(parse_json(schema_text));
    const std::string good =
        R"({"name":"Ann","age":31,"score":9.5,"active":true,"nickname":null,"role":"admin","tags":["a","b"],"address":{"city":"Kyoto","zip":6000000},"kind":"person"})";
    check(valid(g, good), "schema: full valid document");
    check(valid(g, R"({"role":"guest","active":false,"address":{"city":"X"},"age":-3,"name":"B"})"), "schema: any property order");
    check(!prefix_ok(g, R"({"name":"Ann","extra")"), "schema: additionalProperties false rejects unknown key");
    check(!prefix_ok(g, R"({"name":"Ann","name")"), "schema: duplicate key rejected");
    check(!prefix_ok(g, R"({"name":"Ann"})"), "schema: '}' rejected while required keys are missing");
    check(!prefix_ok(g, R"({"age":3.5)"), "schema: integer rejects a fraction");
    check(!prefix_ok(g, R"({"age":"3")"), "schema: integer rejects a string");
    check(!prefix_ok(g, R"({"role":"root")"), "schema: enum rejects other strings");
    check(prefix_ok(g, R"({"role":"user")"), "schema: enum accepts its values");
    check(!prefix_ok(g, R"({"active":1)"), "schema: boolean rejects numbers");
    check(prefix_ok(g, R"({"nickname":"Al")") && prefix_ok(g, R"({"nickname":null)"), "schema: nullable union");
    check(!prefix_ok(g, R"({"nickname":5)"), "schema: nullable string rejects number");
    check(!prefix_ok(g, R"({"tags":[1)"), "schema: array items typed");
    check(!prefix_ok(g, R"({"address":{"street")"), "schema: $ref object is closed too");
    check(prefix_ok(g, R"({"address":{"city":"a","zip":null)") && prefix_ok(g, R"({"address":{"city":"a","zip":12)"),
          "schema: anyOf integer|null via $defs/$ref");
    check(!prefix_ok(g, R"({"kind":"robot")"), "schema: const");
    check(!prefix_ok(g, R"({"name":"a","age":1,"active":true,"role":"user","address":{"city":"c"},"tags":[],"score":1,"nickname":null,"kind":"person",)"),
          "schema: ',' rejected once every property is used (no dead end)");

    // recursive $ref through "#"
    auto tree = JsonGrammar::from_schema(parse_json(
        R"({"type":"object","properties":{"v":{"type":"integer"},"kids":{"type":"array","items":{"$ref":"#"}}},"required":["v"],"additionalProperties":false})"));
    check(valid(tree, R"({"v":1,"kids":[{"v":2},{"v":3,"kids":[]}]})"), "recursive $ref");
    check(!prefix_ok(tree, R"({"v":1,"kids":[{"w")"), "recursive $ref keeps constraints");
    bool threw = false;
    try {
        JsonGrammar::from_schema(parse_json(R"({"type":"object","properties":{"a":{"$ref":"http://x/y"}}})"));
    } catch (const JsonSchemaError&) {
        threw = true;
    }
    check(threw, "remote $ref rejected with JsonSchemaError");

    // Token mask exactness: allowed set == brute-force scan over the whole vocabulary, at several states.
    auto vocab = TokenVocab::get(tok);
    const std::vector<std::pair<std::shared_ptr<const JsonGrammar>, std::string>> states = {
        {obj, ""}, {obj, "{"}, {obj, "{\"ke"}, {obj, "{\"k\":"}, {obj, "{\"k\": 12"}, {obj, "{\"k\":\"abc"},
        {g, "{"}, {g, "{\"ro"}, {g, "{\"role\":"}, {g, "{\"role\":\"ad"}, {g, "{\"age\":4"}, {g, "{\"name\":\"x\",\"tags\":["},
        {g, "{\"name\":\"x\",\"active\":t"}};
    for (const auto& [gr, pre] : states) {
        JsonMatcher m(gr);
        if (!m.advance(pre)) {
            check(false, "state prefix accepted: " + pre);
            continue;
        }
        std::vector<int32_t> allowed;
        const auto t0 = std::chrono::steady_clock::now();
        json_allowed_tokens(m, *vocab, allowed);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::set<int32_t> aset(allowed.begin(), allowed.end());
        int mismatches = 0;
        for (int32_t id = 0; id < vocab->size(); ++id) {
            const bool brute = vocab->length(id) > 0 && m.accepts(vocab->bytes(id), vocab->length(id));
            if (brute != (aset.count(id) > 0)) ++mismatches;
        }
        std::printf("  mask '%s': %zu allowed, %.3f ms\n", pre.c_str(), allowed.size(), ms);
        check(mismatches == 0 && aset.size() == allowed.size(),
              "mask exact at '" + pre + "' (" + std::to_string(allowed.size()) + " allowed, " + std::to_string(ms) + " ms)");
    }

    // Every token of a valid target document is allowed at its step, and the end is allowed at the end.
    for (const auto& [gr, doc] : std::vector<std::pair<std::shared_ptr<const JsonGrammar>, std::string>>{
             {g, good}, {g, "{\n  \"name\": \"山田 太郎\",\n  \"age\": 42,\n  \"active\": false,\n  \"role\": \"user\",\n  \"address\": {\"city\": \"大阪\", \"zip\": null}\n}"},
             {obj, R"({"answer": "yes", "list": [1, 2, 3]})"}}) {
        JsonMatcher m(gr);
        bool ok = true;
        for (int32_t id : tok.encode(doc)) {
            std::vector<int32_t> allowed;
            json_allowed_tokens(m, *vocab, allowed);
            if (std::find(allowed.begin(), allowed.end(), id) == allowed.end()) {
                ok = false;
                break;
            }
            m.advance(tok.decode_token(id));
        }
        std::vector<int32_t> rest;
        json_allowed_tokens(m, *vocab, rest);
        check(ok && m.can_finish() && rest.empty(), "tokenized document is reachable and forces the stop: " + doc.substr(0, 30));
    }
}

void test_policy(const InklingTokenizer& tok) {
    std::printf("[TokenPolicy]\n");
    const ChatTokenIds ids = ChatTokenIds::from(tok);
    ChatRequest cr = parse_chat_request(parse_json(R"({"messages":[{"role":"user","content":"hi"}],
        "response_format":{"type":"json_schema","json_schema":{"name":"t","strict":true,"schema":{"type":"object","properties":{"ok":{"type":"boolean"},"n":{"type":"integer"},"items":{"type":"array","items":{"enum":["x","y"]}}},"required":["ok","n","items"],"additionalProperties":false}}}})"));
    check(!cr.fmt.trailing_system.empty() && cr.fmt.trailing_system.back().find("JSON Schema") != std::string::npos,
          "json_schema appends a schema instruction");
    std::mt19937_64 rng(7);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    const int nv = 200058;
    int complete = 0;
    for (int trial = 0; trial < 6; ++trial) {
        auto pol = make_token_policy(tok, cr);
        GenParams gp;
        gp.temperature = trial % 2 ? 0.0f : 1.0f;
        std::vector<float> logits(nv);
        std::string content;
        bool in_content = false, ended = false, plain_header_sampled = false;
        for (int step = 0; step < 400 && !ended; ++step) {
            for (auto& v : logits) v = nd(rng);
            // Adversarial: make plain text / turn end the model's favourite before the answer
            logits[tok.encode("Sure")[0]] = 50.0f;
            if (ids.end_sampling >= 0) logits[ids.end_sampling] = 45.0f;
            if (step == 3 && ids.thinking >= 0) logits[ids.thinking] = 60.0f;
            const int32_t t = pol->sample(logits, gp, 1000 + static_cast<uint64_t>(step));
            if (t == ids.end_sampling) ended = true;
            else if (t == ids.text) in_content = true;
            else if (t == ids.end_msg && in_content) in_content = false;
            else if (in_content && !tok.is_special(t)) content += tok.decode_token(t);
            else if (!in_content && !tok.is_special(t) && step == 0) plain_header_sampled = true;
        }
        check(!plain_header_sampled, "header: plain text is masked when no tools are declared");
        if (ended) {
            ++complete;
            bool parsed = false;
            try {
                Json j = parse_json(content);
                parsed = j.is_obj() && j.get("ok") && j.get("ok")->is_bool() && j.get("n") && j.get("n")->is_num() &&
                         j.get("n")->str.find_first_of(".eE") == std::string::npos && j.get("items") && j.get("items")->is_arr();
            } catch (const std::exception&) {
            }
            check(parsed, "random-logit constrained run ends with schema-valid JSON: " + content.substr(0, 80));
        }
    }
    check(complete > 0, "at least one random constrained run terminated");

    {
        // prepare_row + record (DSpark's row-by-row verify) == sample(): same token, same processed row, and
        // prepare_row itself advances nothing. With penalties, so the counts path is covered too.
        bool same_tok = true, same_row = true, idempotent = true;
        for (int trial = 0; trial < 4; ++trial) {
            auto a = std::make_shared<TokenPolicy>(tok, 0.4f, 0.3f, cr.grammar, false);
            auto b = std::make_shared<TokenPolicy>(tok, 0.4f, 0.3f, cr.grammar, false);
            GenParams gp;
            gp.temperature = trial % 2 ? 0.0f : 0.8f;
            gp.top_p = trial == 2 ? 0.9f : 1.0f;
            std::vector<float> logits(nv);
            for (int step = 0; step < 400; ++step) {
                for (auto& v : logits) v = nd(rng);
                logits[tok.encode("Sure")[0]] = 50.0f;
                if (ids.end_sampling >= 0) logits[ids.end_sampling] = 45.0f;
                if (step == 3 && ids.thinking >= 0) logits[ids.thinking] = 60.0f;
                const uint64_t seed = 77 + static_cast<uint64_t>(step);
                std::vector<float> ra = logits, rb = logits, rc = logits;
                const int32_t ta = a->sample(ra, gp, seed);
                const std::vector<int32_t>* al = b->prepare_row(rc.data(), nv);
                const std::vector<int32_t> al_copy = al ? *al : std::vector<int32_t>{};
                al = b->prepare_row(rb.data(), nv);
                idempotent = idempotent && std::memcmp(rb.data(), rc.data(), rb.size() * 4) == 0 &&
                             (al ? *al : std::vector<int32_t>{}) == al_copy;
                const int32_t tb = !al ? sample_candidates(rb.data(), nv, nullptr, 0, gp, seed)
                                   : al->size() == 1 ? (*al)[0]
                                   : sample_candidates(rb.data(), nv, al->data(), static_cast<int32_t>(al->size()), gp, seed);
                b->record(tb);
                same_tok = same_tok && ta == tb;
                same_row = same_row && std::memcmp(ra.data(), rb.data(), ra.size() * 4) == 0;
                if (ta != tb || ta == ids.end_sampling) break;
            }
        }
        check(same_tok && same_row, "TokenPolicy prepare_row + record == sample (tokens and processed rows)");
        check(idempotent, "TokenPolicy prepare_row does not advance state");
        // after the JSON answer closes its message, only the end of sampling is left
        auto c = make_token_policy(tok, parse_chat_request(parse_json(
                     R"({"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"}})")));
        c->record(ids.text);
        for (int32_t t : tok.encode("{}")) c->record(t);
        c->record(ids.end_msg);
        std::vector<float> rd(nv, 0.0f);
        const std::vector<int32_t>* ad = c->prepare_row(rd.data(), nv);
        check(ad && ad->size() == 1 && (*ad)[0] == ids.end_sampling, "TokenPolicy prepare_row after the JSON answer: only end_sampling");
    }

    {
        // GPU-sampled fast path: kept only where the mask would allow it
        auto pol = make_token_policy(tok, cr);
        const int32_t plain = tok.encode("Sure")[0];
        check(!pol->try_accept(plain), "try_accept: header plain text rejected (no tools)");
        check(pol->try_accept(ids.thinking), "try_accept: header channel token kept");
        check(!pol->try_accept(ids.end_sampling), "try_accept: thinking cannot end the turn");
        check(pol->try_accept(plain), "try_accept: thinking text kept");
        check(pol->try_accept(ids.end_msg) && pol->try_accept(ids.model) && pol->try_accept(ids.text), "try_accept: back to a text channel");
        check(!pol->try_accept(tok.encode("{")[0]), "try_accept: JSON content always goes through the mask");
        auto pen = std::make_shared<TokenPolicy>(tok, 0.5f, 0.0f, nullptr, false);
        check(!pen->try_accept(plain), "try_accept: penalties always sample on the host");
    }

    {
        // Penalty-only requests sample (and penalize) on the GPU; a grammar keeps the host policy, which then
        // applies the penalties itself.
        const char* msgs = R"("messages":[{"role":"user","content":"hi"}])";
        const auto req = [&](const std::string& extra) { return parse_chat_request(parse_json("{" + std::string(msgs) + extra + "}")); };
        check(make_token_policy(tok, req("")) == nullptr, "make_token_policy: plain request -> no policy");
        check(make_token_policy(tok, req(R"(,"presence_penalty":0.6,"frequency_penalty":0.4)")) == nullptr,
              "make_token_policy: penalty-only request -> no policy (GPU penalties)");
        check(make_token_policy(tok, req(R"(,"frequency_penalty":-1.5)")) == nullptr,
              "make_token_policy: negative frequency penalty alone -> no policy");
        check(make_token_policy(tok, req(R"(,"response_format":{"type":"json_object"})")) != nullptr,
              "make_token_policy: grammar request -> policy");
        auto gpen = make_token_policy(tok, req(R"(,"response_format":{"type":"json_object"},"presence_penalty":0.6,"frequency_penalty":0.4)"));
        check(gpen != nullptr, "make_token_policy: grammar + penalties -> policy");
        check(gpen && !gpen->try_accept(tok.encode("Sure")[0]), "grammar + penalties: every step samples on the host");
    }

    // penalties: the repeated token loses to the runner-up
    auto pen = std::make_shared<TokenPolicy>(tok, 0.0f, 2.0f, nullptr, false);
    GenParams gp;
    gp.temperature = 0.0f;
    std::vector<float> lg(nv, 0.0f);
    lg[100] = 3.0f;
    lg[200] = 2.5f;
    std::vector<float> a = lg;
    check(pen->sample(a, gp, 1) == 100, "penalty: first pick is the argmax");
    std::vector<float> b = lg;
    check(pen->sample(b, gp, 2) == 200, "frequency penalty moves greedy off the repeated token");

    // sample_candidates stays inside the candidate set at any temperature / top_p / top_k / min_p
    std::vector<float> l2(nv);
    for (auto& v : l2) v = nd(rng);
    std::vector<int32_t> cand = {5, 77, 1234, 99999};
    bool inside = true;
    for (int i = 0; i < 200; ++i) {
        GenParams p;
        p.temperature = 0.3f + 0.01f * static_cast<float>(i);
        p.top_p = i % 3 ? 0.9f : 1.0f;
        p.top_k = i % 4 == 0 ? 2 : 0;
        p.min_p = i % 5 == 0 ? 0.05f : 0.0f;
        const int32_t t = sample_candidates(l2.data(), nv, cand.data(), static_cast<int32_t>(cand.size()), p, static_cast<uint64_t>(i));
        inside = inside && std::find(cand.begin(), cand.end(), t) != cand.end();
    }
    check(inside, "sample_candidates never leaves the candidate set");
    GenParams greedy;
    greedy.temperature = 0.0f;
    int32_t best = cand[0];
    for (int32_t c : cand) if (l2[c] > l2[best]) best = c;
    check(sample_candidates(l2.data(), nv, cand.data(), 4, greedy, 0) == best, "greedy picks the best candidate");
}

void test_stop() {
    std::printf("[StopFilter]\n");
    {
        StopFilter f({"STOP"});
        std::string out;
        bool m = false;
        for (const char* piece : {"Hel", "lo S", "TO", "P and more"}) {
            auto o = f.push(piece);
            out += o.text;
            m = m || o.matched;
            if (o.matched) break;
        }
        check(m && out == "Hello ", "stop split across chunks is truncated without leaking");
    }
    {
        StopFilter f({"STOP"});
        auto a = f.push("ST");
        check(a.text.empty(), "possible stop prefix is held back");
        auto b = f.push("AR");
        check(b.text == "STAR" && !b.matched, "false prefix is released");
        auto c = f.push("t S");
        auto d = f.flush();
        check(c.text + d == "t S", "held tail flushed at the end");
    }
    {
        StopFilter f({"\n\n", "END"});
        auto o = f.push("line1\nline2END\n\nx");
        check(o.matched && o.text == "line1\nline2", "earliest of several stop sequences wins");
        check(f.push("more").text.empty(), "nothing after a match");
    }
    {
        StopFilter f({"。"});
        auto o = f.push("こんにちは。さようなら");
        check(o.matched && o.text == "こんにちは", "multi-byte stop sequence");
    }
}

void test_chunked() {
    std::printf("[ChunkedDecoder]\n");
    {
        const std::string wire = "4\r\nWiki\r\n5;ext=1\r\npedia\r\nE\r\n in\r\n\r\nchunks.\r\n0\r\nX-Trailer: 1\r\n\r\nNEXT";
        ChunkedDecoder dec(1 << 20);
        std::string buf, body;
        ChunkedDecoder::Status st = ChunkedDecoder::Status::NeedMore;
        for (char c : wire) { // byte by byte: every split point
            buf.push_back(c);
            st = dec.feed(buf, body);
            if (st != ChunkedDecoder::Status::NeedMore) break;
        }
        check(st == ChunkedDecoder::Status::Done && body == "Wikipedia in\r\n\r\nchunks.", "chunked body decoded byte by byte");
        std::string rest = wire.substr(wire.find("NEXT"));
        check(buf.empty() || buf == rest.substr(0, buf.size()), "bytes after the body stay in the buffer");
    }
    {
        ChunkedDecoder dec(1 << 20);
        std::string buf = "zz\r\nabc\r\n", body;
        check(dec.feed(buf, body) == ChunkedDecoder::Status::Error, "bad chunk size -> error");
    }
    {
        ChunkedDecoder dec(1 << 20);
        std::string buf = "3\r\nabcX\r\n", body;
        check(dec.feed(buf, body) == ChunkedDecoder::Status::Error, "missing CRLF after chunk data -> error");
    }
    {
        ChunkedDecoder dec(8);
        std::string buf = "10\r\n0123456789abcdef\r\n0\r\n\r\n", body;
        check(dec.feed(buf, body) == ChunkedDecoder::Status::TooLarge, "body over the cap -> too large");
    }
    {
        ChunkedDecoder dec(1 << 20);
        std::string buf = "0\r\n\r\n", body;
        check(dec.feed(buf, body) == ChunkedDecoder::Status::Done && body.empty(), "empty chunked body");
    }
}


bool parses(const std::string& text) {
    try {
        parse_json(text);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool schema_throws(const std::string& schema) {
    try {
        JsonGrammar::from_schema(parse_json(schema));
    } catch (const JsonSchemaError&) {
        return true;
    }
    return false;
}

void test_numeric_validation() {
    std::printf("[numeric validation]\n");
    check(!parses(R"({"a":1e500})") && !parses("-1e400"), "JSON number overflowing to inf rejected");
    check(parses("1e-500") && parses("1.7976931348623157e308"), "underflow / DBL_MAX stay valid");
    Json inf;
    inf.type = Json::Type::Number;
    inf.num = std::numeric_limits<double>::infinity();
    Json nan = inf;
    nan.num = std::numeric_limits<double>::quiet_NaN();
    check_eq(json_dump(inf), "null", "programmatic inf dumps as null");
    check_eq(json_dump(nan), "null", "programmatic nan dumps as null");

    auto gen_status = [](const std::string& body) { return expect_status([&] { parse_gen_params(parse_json(body)); }); };
    for (const char* body : {R"({"temperature":"NaN"})", R"({"temperature":"Infinity"})", R"({"top_p":"-inf"})",
                             R"({"min_p":"1e500"})", R"({"max_tokens":"inf"})", R"({"top_k":"nan"})",
                             R"({"presence_penalty":"NaN"})", R"({"seed":"Infinity"})"}) {
        check(gen_status(body) == 400, std::string("non-finite numeric string -> 400: ") + body);
    }
    check(gen_status(R"({"seed":1e19})") == 400, "seed >= 2^63 -> 400");
    check(gen_status(R"({"seed":9223372036854775808})") == 400, "seed == 2^63 -> 400");
    check(gen_status(R"({"seed":-1e19})") == 400, "seed < -2^63 -> 400");
    check(gen_status(R"({"seed":-9223372036854775808})") == 0, "seed == -2^63 accepted");
    check(parse_gen_params(parse_json(R"({"seed":-1})")).seed == ~uint64_t{0}, "negative seed wraps like int64");
    check(parse_gen_params(parse_json(R"({"seed":"42"})")).seed == 42, "numeric string seed");
    check(parse_gen_params(parse_json(R"({"seed":0})")).seeded && !parse_gen_params(parse_json("{}")).seeded,
          "an explicit seed (even 0) is remembered, a default one is not");
    check(parse_gen_params(parse_json(R"({"top_k":1e300})")).top_k == std::numeric_limits<int>::max(), "huge top_k clamps to INT_MAX");
    check(parse_gen_params(parse_json(R"({"top_k":-5})")).top_k == 0, "negative top_k clamps to 0");
    check(std::isfinite(parse_gen_params(parse_json(R"({"temperature":1e300})")).temperature), "huge temperature stays a finite float");
    const uint64_t s1 = parse_gen_params(parse_json("{}")).seed, s2 = parse_gen_params(parse_json("{}")).seed;
    check(s1 != s2, "default seeds differ between requests");

    auto effort_status = [](const std::string& v) {
        return expect_status([&] { parse_reasoning_effort(parse_json(R"({"reasoning_effort":)" + v + "}"), 0.9); });
    };
    check(effort_status(R"("nan")") == 400 && effort_status(R"("inf")") == 400 && effort_status(R"("-Infinity")") == 400,
          "non-finite reasoning_effort strings -> 400");
    check(effort_status(R"("0.5")") == 0 && effort_status(R"("high")") == 0, "valid reasoning_effort strings");
}

void test_json_strings() {
    std::printf("[JSON strings]\n");
    check(!parses("\"a\nb\"") && !parses("\"a\tb\"") && !parses(std::string("\"a\x1f\"")) &&
              !parses(std::string("\"a\0b\"", 5)),
          "unescaped control characters rejected");
    check(!parses("{\"k\ney\":1}"), "unescaped control character in a key rejected");
    check(parses("\"a\\nb\\t\x7f\""), "escaped controls and DEL accepted");
    const std::string fffd = "\xEF\xBF\xBD", grin = "\xF0\x9F\x98\x80";
    auto str = [](const std::string& lit) { return parse_json("\"" + lit + "\"").str; };
    check_eq(str(R"(😀)"), grin, "surrogate pair");
    check_eq(str(R"(\uD800\uD800)"), fffd + fffd, "two high surrogates -> two U+FFFD");
    check_eq(str(R"(\uD800😀)"), fffd + grin, "lone high surrogate, then a valid pair");
    check_eq(str(R"(\uD800\uDBFF􏿿)"), fffd + fffd + "\xF4\x8F\xBF\xBF", "high-surrogate run ends in a pair");
    check_eq(str(R"(\uDFFF)"), fffd, "lone low surrogate");
    check_eq(str(R"(\uDE00\uD83D)"), fffd + fffd, "reversed pair");
    check_eq(str(R"(\uD800A)"), fffd + "A", "high surrogate followed by a BMP escape");
    check_eq(str(R"(\uD800x)"), fffd + "x", "high surrogate followed by a plain char");
    check_eq(str(R"(\uD800)"), fffd, "high surrogate at the end");
    const std::string mixed = str(R"(𐏿\uDC00\uD800𐀀z)");
    bool utf8_ok = true;
    for (size_t i = 0; i < mixed.size();) {
        const size_t n = utf8_seq_len(mixed, i);
        if (n == 0) {
            utf8_ok = false;
            break;
        }
        i += n;
    }
    check(utf8_ok && json_escape(mixed) == mixed, "decoded surrogate soup is valid UTF-8");
}

void test_grammar_schema_edges(const InklingTokenizer& tok) {
    std::printf("[JsonGrammar schema edges]\n");
    auto valid = [](const std::shared_ptr<const JsonGrammar>& g, const std::string& s) {
        JsonMatcher m(g);
        return m.advance(s) && m.can_finish();
    };
    auto prefix_ok = [](const std::shared_ptr<const JsonGrammar>& g, const std::string& s) {
        JsonMatcher m(g);
        return m.advance(s);
    };
    auto nested = JsonGrammar::from_schema(parse_json(R"({"type":"object","allOf":[
        {"allOf":[{"properties":{"a":{"type":"integer"}},"required":["a"]}]},
        {"properties":{"b":{"type":"string"}}}],"additionalProperties":false})"));
    check(valid(nested, R"({"a":1,"b":"x"})"), "nested allOf: merged properties accepted");
    check(!prefix_ok(nested, R"({"a":"x")"), "nested allOf: inner property schema enforced");
    check(!prefix_ok(nested, R"({"b":"x"})"), "nested allOf: inner required enforced");
    check(!prefix_ok(nested, R"({"c")"), "nested allOf: additionalProperties false");

    auto closed = JsonGrammar::from_schema(parse_json(R"({"allOf":[
        {"type":"object","properties":{"a":{}},"additionalProperties":true},{"additionalProperties":false}]})"));
    check(valid(closed, R"({"a":1})") && !prefix_ok(closed, R"({"z")"), "additionalProperties false beats an earlier true");
    auto both = JsonGrammar::from_schema(parse_json(R"({"type":"object","allOf":[
        {"additionalProperties":{"type":"integer"}},{"additionalProperties":{"type":"number"}}]})"));
    check(valid(both, R"({"k":3})") && !prefix_ok(both, R"({"k":3.5)"), "two additionalProperties schemas both apply");

    auto chain = JsonGrammar::from_schema(parse_json(R"({"allOf":[{"$ref":"#/$defs/A"}],"additionalProperties":false,
        "$defs":{"A":{"$ref":"#/$defs/B"},"B":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}}})"));
    check(valid(chain, R"({"x":1})") && !prefix_ok(chain, R"({"x":"s")") && !prefix_ok(chain, R"({"y")"),
          "allOf follows a $ref chain");
    bool cyc_ok = true;
    std::shared_ptr<const JsonGrammar> cyc;
    try {
        cyc = JsonGrammar::from_schema(parse_json(R"({"$ref":"#/$defs/A","$defs":{
            "A":{"type":"object","allOf":[{"$ref":"#/$defs/B"}],"properties":{"a":{"type":"integer"}},"additionalProperties":false},
            "B":{"allOf":[{"$ref":"#/$defs/A"}],"properties":{"b":{"type":"integer"}}}}})"));
    } catch (const std::exception&) {
        cyc_ok = false;
    }
    check(cyc_ok && valid(cyc, R"({"a":1,"b":2})") && !prefix_ok(cyc, R"({"b":"s")"), "allOf cycle merges once and terminates");

    check(schema_throws(R"({"$ref":"#"})"), "direct $ref cycle rejected");
    check(schema_throws(R"({"$ref":"#/$defs/A","$defs":{"A":{"$ref":"#/$defs/B"},"B":{"$ref":"#/$defs/A"}}})"),
          "mutual $ref cycle rejected");
    check(schema_throws(R"({"$ref":"#/$defs/A","$defs":{"A":{"anyOf":[{"$ref":"#/$defs/A"},{"type":"string"}]}}})"),
          "left-recursive anyOf cycle rejected");
    check(schema_throws(R"({"type":"object","properties":{"p":{"$ref":"#/properties/p"}}})"),
          "self-referencing property schema rejected");
    check(!schema_throws(R"({"$ref":"#/$defs/A","$defs":{"A":{"type":"object","properties":{"b":{"$ref":"#/$defs/B"}}},
        "B":{"type":"array","items":{"anyOf":[{"$ref":"#/$defs/A"},{"type":"null"}]}}}})"),
          "recursion through object / array still allowed");

    // A vocab cache keyed by address would hand a tokenizer rebuilt at the same address its predecessor's vocab.
    alignas(InklingTokenizer) unsigned char storage[sizeof(InklingTokenizer)];
    auto* t1 = new (storage) InklingTokenizer(tok);
    const auto v1 = TokenVocab::get(*t1);
    check(v1 == TokenVocab::get(tok) && v1->size() == tok.vocab_size(), "a tokenizer copy shares the vocab");
    t1->~InklingTokenizer();
    auto* t2 = new (storage) InklingTokenizer();
    const auto v2 = TokenVocab::get(*t2);
    check(static_cast<void*>(t2) == static_cast<void*>(t1) && v2 != v1 && v2->size() == 0,
          "tokenizer recreated at the same address gets a fresh vocab");
    check(TokenVocab::get(*t2) == v2, "vocab is cached per instance");
    t2->~InklingTokenizer();
    check(v1->size() == tok.vocab_size(), "the old vocab stays valid for its holders");
}

void test_http_framing() {
    std::printf("[HTTP framing]\n");
    HttpHeaders h;
    check(parse_header_fields("Host: x\r\nContent-Type:  application/json \r\nX-Empty:\r\n", h) && h.size() == 3 &&
              h[0] == std::make_pair(std::string("host"), std::string("x")) && h[1].second == "application/json" &&
              h[2].second.empty(),
          "header fields parsed, names lower-cased, values trimmed");
    for (const char* bad : {"NoColonHere\r\n", "Content-Length : 5\r\n", " Content-Length: 5\r\n",
                            "Host: x\r\n\tfolded\r\n", ": empty-name\r\n", "Bad Name: v\r\n"}) {
        HttpHeaders hb;
        check(!parse_header_fields(bad, hb), std::string("malformed header line rejected: ") + bad);
    }
    auto framing = [](const std::string& block, bool post = true) {
        HttpHeaders hh;
        if (!parse_header_fields(block, hh)) return BodyFraming{BodyFraming::Kind::None, 0, -1};
        return body_framing(hh, post, 1 << 20);
    };
    BodyFraming f = framing("Content-Length: 42\r\n");
    check(f.error == 0 && f.kind == BodyFraming::Kind::Length && f.length == 42, "Content-Length parsed");
    f = framing("Content-Length: 7\r\ncontent-length: 7\r\n");
    check(f.error == 0 && f.length == 7, "identical duplicate Content-Length accepted");
    check(framing("Content-Length: 7\r\nContent-Length: 8\r\n").error == 400, "conflicting Content-Length -> 400");
    for (const char* cl : {"-0", "+5", "5 5", "0x10", "5,5", "5a", "99999999999999999999", "1.0"}) {
        check(framing(std::string("Content-Length: ") + cl + "\r\n").error == 400, std::string("strict Content-Length rejects ") + cl);
    }
    check(framing("Content-Length: 2000000\r\n").error == 413, "Content-Length over the cap -> 413");
    f = framing("Transfer-Encoding: chunked\r\n");
    check(f.error == 0 && f.kind == BodyFraming::Kind::Chunked, "chunked");
    check(framing("Transfer-Encoding: Chunked \r\n").kind == BodyFraming::Kind::Chunked, "chunked is case-insensitive");
    check(framing("Transfer-Encoding: chunked\r\nContent-Length: 5\r\n").error == 400, "TE + CL -> 400");
    check(framing("Content-Length: 5\r\nTransfer-Encoding: chunked\r\n").error == 400, "CL + TE -> 400");
    check(framing("Transfer-Encoding: gzip\r\n").error == 501, "unsupported coding -> 501");
    check(framing("Transfer-Encoding: gzip, chunked\r\n").error == 501, "coding list -> 501");
    check(framing("Transfer-Encoding: chunked\r\nTransfer-Encoding: identity\r\n").error == 501, "second TE field counts");
    check(framing("Transfer-Encoding: xchunked\r\n").error == 501, "no substring match on chunked");
    check(framing("Transfer-Encoding: \r\n").error == 400, "empty Transfer-Encoding -> 400");
    check(framing("Host: x\r\n").error == 411, "POST without a length -> 411");
    f = framing("Host: x\r\n", false);
    check(f.error == 0 && f.kind == BodyFraming::Kind::None, "GET without a body");
}

void test_chunked_trailers() {
    std::printf("[ChunkedDecoder trailers]\n");
    const std::string line = "X-T: " + std::string(1000, 'a') + "\r\n";
    {
        ChunkedDecoder dec(1 << 20);
        std::string buf = "1\r\na\r\n0\r\n", body;
        for (size_t i = 0; i < 10; ++i) buf += line;
        buf += "\r\n";
        check(dec.feed(buf, body) == ChunkedDecoder::Status::Done && body == "a", "trailers under the cap are skipped");
    }
    {
        ChunkedDecoder dec(1 << 20);
        std::string buf = "0\r\n", body;
        ChunkedDecoder::Status st = ChunkedDecoder::Status::NeedMore;
        for (size_t i = 0; i < 100 && st == ChunkedDecoder::Status::NeedMore; ++i) {
            buf += line; // streamed like a client that never ends its trailer section
            st = dec.feed(buf, body);
        }
        check(st == ChunkedDecoder::Status::TooLarge, "endless trailer lines -> too large");
    }
}

std::string encode_base64_test(const std::vector<uint8_t>& in) {
    static const char* kTab = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((in.size() + 2) / 3) * 4);
    for (size_t i = 0; i < in.size(); i += 3) {
        uint32_t v = static_cast<uint32_t>(in[i]) << 16;
        if (i + 1 < in.size()) v |= static_cast<uint32_t>(in[i + 1]) << 8;
        if (i + 2 < in.size()) v |= static_cast<uint32_t>(in[i + 2]);
        out.push_back(kTab[(v >> 18) & 0x3F]);
        out.push_back(kTab[(v >> 12) & 0x3F]);
        out.push_back(i + 1 < in.size() ? kTab[(v >> 6) & 0x3F] : '=');
        out.push_back(i + 2 < in.size() ? kTab[v & 0x3F] : '=');
    }
    return out;
}

std::vector<uint8_t> make_rgba_png(int w, int h, const std::vector<uint8_t>& rgba) {
    auto push_be32 = [](std::vector<uint8_t>& dst, uint32_t v) {
        dst.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
        dst.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
        dst.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
        dst.push_back(static_cast<uint8_t>(v & 0xFF));
    };
    auto crc32_fn = [](const uint8_t* p, size_t n) -> uint32_t {
        uint32_t crc = 0xFFFFFFFFu;
        for (size_t i = 0; i < n; ++i) {
            crc ^= p[i];
            for (int b = 0; b < 8; ++b) crc = (crc >> 1) ^ (0xEDB88320u & (-(crc & 1u)));
        }
        return ~crc;
    };
    auto add_chunk = [&](std::vector<uint8_t>& dst, const char type[4], const std::vector<uint8_t>& data) {
        push_be32(dst, static_cast<uint32_t>(data.size()));
        const size_t tpos = dst.size();
        dst.insert(dst.end(), type, type + 4);
        dst.insert(dst.end(), data.begin(), data.end());
        const uint32_t crc = crc32_fn(dst.data() + tpos, 4 + data.size());
        push_be32(dst, crc);
    };

    std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    std::vector<uint8_t> ihdr;
    push_be32(ihdr, static_cast<uint32_t>(w));
    push_be32(ihdr, static_cast<uint32_t>(h));
    ihdr.push_back(8); ihdr.push_back(6); ihdr.push_back(0); ihdr.push_back(0); ihdr.push_back(0);
    add_chunk(png, "IHDR", ihdr);

    std::vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(h) * (1 + w * 4));
    for (int y = 0; y < h; ++y) {
        raw.push_back(0);
        raw.insert(raw.end(), rgba.begin() + static_cast<ptrdiff_t>(y * w * 4),
                   rgba.begin() + static_cast<ptrdiff_t>((y + 1) * w * 4));
    }
    uint32_t s1 = 1, s2 = 0;
    for (uint8_t v : raw) { s1 = (s1 + v) % 65521u; s2 = (s2 + s1) % 65521u; }
    const uint32_t adler = (s2 << 16) | s1;
    std::vector<uint8_t> zlib = {0x78, 0x01, 0x01};
    const uint16_t len = static_cast<uint16_t>(raw.size());
    const uint16_t nlen = static_cast<uint16_t>(~len);
    zlib.push_back(static_cast<uint8_t>(len & 0xFF));
    zlib.push_back(static_cast<uint8_t>((len >> 8) & 0xFF));
    zlib.push_back(static_cast<uint8_t>(nlen & 0xFF));
    zlib.push_back(static_cast<uint8_t>((nlen >> 8) & 0xFF));
    zlib.insert(zlib.end(), raw.begin(), raw.end());
    push_be32(zlib, adler);
    add_chunk(png, "IDAT", zlib);
    add_chunk(png, "IEND", {});
    return png;
}

float f16_bits_to_f32_test(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            bits = sign | ((exp + 112u) << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

void test_vision_api_and_image_decode(const InklingTokenizer& tok) {
    std::printf("[vision_api & image_decode]\n");

    // 1. Base64 & data URI validation
    {
        const std::vector<uint8_t> sample = {0x00, 0x12, 0x34, 0xAB, 0xFF};
        const std::string b64 = encode_base64_test(sample);
        check(decode_base64(b64) == sample, "base64 roundtrip");
        check(decode_base64(" " + b64.substr(0, 4) + "\n" + b64.substr(4) + "\r\n") == sample, "base64 skips ASCII ws");
        auto throws_rt = [](auto&& fn) {
            try { fn(); return false; } catch (const std::exception&) { return true; }
        };
        check(throws_rt([&] { decode_base64("abc"); }), "bad base64 length rejected");
        check(throws_rt([&] { decode_base64("ab$d"); }), "bad base64 char rejected");
        check(throws_rt([&] { decode_base64("Zg==AAAA"); }), "data after padding rejected");
        check(throws_rt([&] { decode_base64(b64, 3); }), "base64 max_bytes limit enforced");
        check(throws_rt([&] { parse_image_data_uri("https://example.com/a.png"); }), "http URL rejected");
        check(throws_rt([&] { parse_image_data_uri("file:///etc/passwd"); }), "file URL rejected");
        check(throws_rt([&] { parse_image_data_uri("data:text/plain;base64,SGVsbG8="); }), "non-image data URI rejected");
        check(throws_rt([&] { parse_image_data_uri("data:image/png,raw"); }), "non-base64 data URI rejected");
        check(parse_image_data_uri("data:image/png;base64," + b64) == sample, "valid data:image/png;base64 accepted");
    }

    // 2. PNG RGBA decode + Inkling 2 exact 8x8 checkerboard compositing (204 / 153)
    const int w = 10, h = 10;
    std::vector<uint8_t> rgba(w * h * 4, 0);
    // (0, 0): alpha = 0, cell (0/8 + 0/8) % 2 == 0 -> bg 204
    rgba[0] = 50; rgba[1] = 100; rgba[2] = 200; rgba[3] = 0;
    // (8, 0): alpha = 0, cell (0/8 + 8/8) % 2 == 1 -> bg 153
    rgba[(0 * w + 8) * 4 + 3] = 0;
    // (9, 9): alpha = 128, col=(100,20,255), cell (1 + 1) % 2 == 0 -> bg 204
    const size_t p99 = (9 * w + 9) * 4;
    rgba[p99 + 0] = 100; rgba[p99 + 1] = 20; rgba[p99 + 2] = 255; rgba[p99 + 3] = 128;
    // (1, 1): opaque (200, 10, 0, 255)
    const size_t p11 = (1 * w + 1) * 4;
    rgba[p11 + 0] = 200; rgba[p11 + 1] = 10; rgba[p11 + 2] = 0; rgba[p11 + 3] = 255;

    const std::vector<uint8_t> png = make_rgba_png(w, h, rgba);
    const DecodedImage img = decode_image_bytes(png.data(), png.size());
    check(img.width == w && img.height == h && img.rgb.size() == size_t(w * h * 3), "PNG decode dimensions");
    check(img.rgb[0] == 204 && img.rgb[1] == 204 && img.rgb[2] == 204, "checkerboard cell (0,0) transparent -> 204");
    check(img.rgb[(0 * w + 8) * 3] == 153 && img.rgb[(0 * w + 8) * 3 + 1] == 153, "checkerboard cell (8,0) transparent -> 153");
    const uint8_t r99 = static_cast<uint8_t>((100 * 128 + 204 * 127 + 127) / 255);
    const uint8_t g99 = static_cast<uint8_t>((20 * 128 + 204 * 127 + 127) / 255);
    const uint8_t b99 = static_cast<uint8_t>((255 * 128 + 204 * 127 + 127) / 255);
    check(img.rgb[(9 * w + 9) * 3 + 0] == r99 && img.rgb[(9 * w + 9) * 3 + 1] == g99 && img.rgb[(9 * w + 9) * 3 + 2] == b99,
          "semi-transparent alpha compositing matches formula");
    check(img.rgb[(1 * w + 1) * 3 + 0] == 200 && img.rgb[(1 * w + 1) * 3 + 1] == 10 && img.rgb[(1 * w + 1) * 3 + 2] == 0,
          "opaque pixel exact identity");

    // Pre-decode image bomb check (fake PNG IHDR with 50000 x 50000 must fail before OOM)
    {
        std::vector<uint8_t> bomb = png;
        // Patch width/height in IHDR (bytes 16..23) and recompute IHDR CRC
        auto wr_be32 = [&](size_t off, uint32_t v) {
            bomb[off] = static_cast<uint8_t>(v >> 24);
            bomb[off + 1] = static_cast<uint8_t>(v >> 16);
            bomb[off + 2] = static_cast<uint8_t>(v >> 8);
            bomb[off + 3] = static_cast<uint8_t>(v);
        };
        wr_be32(16, 50000);
        wr_be32(20, 50000);
        uint32_t crc = 0xFFFFFFFFu;
        for (size_t i = 12; i < 29; ++i) {
            crc ^= bomb[i];
            for (int b = 0; b < 8; ++b) crc = (crc >> 1) ^ (0xEDB88320u & (-(crc & 1u)));
        }
        wr_be32(29, ~crc);
        bool threw = false;
        try { decode_image_bytes(bomb.data(), bomb.size()); } catch (const std::exception&) { threw = true; }
        check(threw, "oversized image header rejected before allocation");
    }

    // Hash distinguishes different images of identical size
    {
        std::vector<uint8_t> rgba2 = rgba;
        rgba2[p11 + 0] = 201;
        const std::vector<uint8_t> png2 = make_rgba_png(w, h, rgba2);
        const DecodedImage img2 = decode_image_bytes(png2.data(), png2.size());
        check(img.hash0 != img2.hash0 || img.hash1 != img2.hash1, "image hashes differ for distinct pixel content");
    }

    // 3. Patch extraction: padding -1.0f, normalization (x/255 - 0.5)/0.5, CHW order
    {
        const float mean[3] = {0.5f, 0.5f, 0.5f}, stdf[3] = {0.5f, 0.5f, 0.5f};
        const VisionGrid vg = compute_vision_grid(w, h, 20, 2);
        check(vg.rows == 1 && vg.cols == 1 && vg.n_tokens == 1 && vg.hp == 2 && vg.wp == 2 && vg.n_patches == 4,
              "10x10 image -> 1x1 token = 2x2 patches");
        const auto patches = extract_vision_patches_f16(img, 20, 2, mean, stdf);
        check(patches.size() == 4ULL * 3 * 20 * 20, "patch buffer size");
        // Patch 0 pixel (ky=1, kx=1), channel 0 -> R=200
        const float r11 = f16_bits_to_f32_test(patches[0 * 20 * 20 + 1 * 20 + 1]);
        const float want_r11 = (200.0f / 255.0f - 0.5f) / 0.5f;
        check(std::fabs(r11 - want_r11) < 2e-3f, "interior CHW patch R pixel normalized");
        // Patch 0 pixel (ky=15, kx=5) is padded right/bottom (-1.0 on [0, 255] scale -> (-1/255 - 0.5)/0.5)
        const float pad_v = f16_bits_to_f32_test(patches[1 * 20 * 20 + 15 * 20 + 5]);
        const float want_pad = (-1.0f / 255.0f - 0.5f) / 0.5f;
        check(std::fabs(pad_v - want_pad) < 2e-3f, "padded pixel uses -1.0 fill value on [0,255] scale");
    }

    // 4. OpenAI API chat request parsing + encode_chat_multimodal
    {
        const std::string data_uri = "data:image/png;base64," + encode_base64_test(png);
        const std::string req_json =
            R"({"messages":[{"role":"user","content":[)"
            R"({"type":"image_url","image_url":{"url":)" + jstr(data_uri) + R"(}},)"
            R"({"type":"text","text":"say <|unused_200054|> please"})"
            R"(]}]})";
        const Json parsed = parse_json(req_json);
        check(expect_status([&] { parse_chat_request(parsed, false); }) == 400,
              "vision request rejected when vision disabled");
        ChatRequest cr = parse_chat_request(parsed, true);
        check(cr.images.size() == 1 && cr.images[0] == png, "image_url data URI decoded in ChatRequest");
        check_eq(tok.format_chat(cr.messages, cr.fmt),
                 "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
                 "<|message_user|><|content_image|><|unused_200054|><|end_message|>"
                 "<|message_user|><|content_text|>say <|unused_200054|> please<|end_message|><|message_model|>",
                 "format_chat renders image part identically to GGUF template");

        std::vector<int32_t> toks;
        std::vector<int> offsets;
        tok.encode_chat_multimodal(cr.messages, cr.fmt, {7}, toks, offsets);
        check(offsets.size() == 1 && offsets[0] > 0 && offsets[0] + 7 <= static_cast<int>(toks.size()),
              "encode_chat_multimodal records valid image offset");
        int img_tok_run = 0;
        for (int k = 0; k < 7; ++k) {
            if (toks[offsets[0] + k] == tok.image_token_id()) ++img_tok_run;
        }
        check(img_tok_run == 7 && toks[offsets[0] - 1] != tok.image_token_id() &&
                  toks[offsets[0] + 7] != tok.image_token_id(),
              "encode_chat_multimodal emits exact 7 image_token_id placeholders");

        // Role enforcement: system & assistant rejected, tool allowed
        check(expect_status([&] {
                  parse_chat_request(parse_json(
                      R"({"messages":[{"role":"system","content":[{"type":"image_url","image_url":{"url":)" +
                      jstr(data_uri) + R"(}}]}]})"), true);
              }) == 400, "system image rejected");
        check(expect_status([&] {
                  parse_chat_request(parse_json(
                      R"({"messages":[{"role":"assistant","content":[{"type":"image","image":)" +
                      jstr(data_uri) + R"(}]}]})"), true);
              }) == 400, "assistant image rejected");
        ChatRequest tool_cr = parse_chat_request(parse_json(
            R"({"messages":[{"role":"tool","name":"view","content":[{"type":"input_image","image_url":)" +
            jstr(data_uri) + R"(}]}]})"), true);
        check(tool_cr.images.size() == 1, "tool input_image accepted");
        check(expect_status([&] {
                  parse_chat_request(parse_json(
                      R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://x.test/a.png"}}]}]})"),
                      true);
              }) == 400, "non-data URL rejected");
    }
}

// Host prefix checkpoints: the longest restorable prefix wins, and a prompt equal to a checkpoint restores it only
// when the checkpoint holds the first-token logits.
void test_prefix_checkpoint_cache() {
    std::printf("[prefix checkpoint cache]\n");
    auto prompt = [](int n) {
        PromptInput pi;
        for (int i = 0; i < n; ++i) pi.tokens.push_back(100 + i);
        return pi;
    };
    auto checkpoint = [&](int n, int n_logits) {
        PrefixCheckpoint cp;
        cp.tokens = prompt(n).tokens;
        cp.logits.assign(n_logits, 0.25f);
        return cp;
    };
    PrefixCheckpointCache cache(4);
    cache.store(checkpoint(40, 0));
    cache.store(checkpoint(64, 0));
    const PrefixCheckpoint* cp = cache.find(prompt(64));
    check(cp && cp->tokens.size() == 40, "cache: a checkpoint of the whole prompt without logits is not restored");
    cache.store(checkpoint(64, 8));
    cp = cache.find(prompt(64));
    check(cp && cp->tokens.size() == 64 && cp->logits.size() == 8, "cache: the whole prompt with its logits is restored whole");
    cp = cache.find(prompt(90));
    check(cp && cp->tokens.size() == 64, "cache: a longer prompt restores it as a strict prefix");
    cp = cache.find(prompt(50));
    check(cp && cp->tokens.size() == 40, "cache: a shorter prompt restores the longest strict prefix");
    check(!cache.find(prompt(30)), "cache: no prefix of a short prompt");
    check(checkpoint(64, 8).bytes() == 64 * sizeof(int32_t) + 8 * sizeof(float), "cache: bytes() counts the logits row");
}

// An mt19937_64 whose next output is 0, so the next uniform_real_distribution<double>(0, 1) draw is exactly 0.0:
// libstdc++ streams the 312 state words and then the index, and an index below 312 returns the tempered word
// without a twist (tempering maps 0 to 0). Callers check the result, since another library may stream it otherwise.
std::mt19937_64 rng_next_zero() {
    std::ostringstream os;
    for (size_t i = 0; i < std::mt19937_64::state_size; ++i) os << (i == 0 ? 0 : 1) << ' ';
    os << 0;
    std::mt19937_64 r;
    std::istringstream is(os.str());
    is >> r;
    return r;
}

// speculative_accept_token (sampling.cpp): a draft token with p = 0 is never accepted, not even when the uniform
// draw is exactly 0, and every call draws as many uniforms as before the px > 0 guard: one for the accept test when
// q(x) > 0, then one for the residual (or, with an empty residual, the fallback sample of p).
void test_speculative_accept_boundary() {
    std::printf("[speculative accept boundary]\n");
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    SparseDist p, q;
    p.ids = {1, 2, 3};
    p.probs = {0.5f, 0.3f, 0.2f};
    q.ids = {7, 1, 2};
    q.probs = {0.6f, 0.3f, 0.1f}; // 7 has p = 0
    {
        std::mt19937_64 r = rng_next_zero();
        std::mt19937_64 probe = r;
        if (probe() != 0) {
            std::printf("  SKIP: cannot build an mt19937_64 whose next output is 0 on this standard library\n");
        } else {
            std::mt19937_64 u0 = r;
            check(uni(u0) == 0.0, "u == 0 state draws exactly 0.0");
            int32_t out = -1;
            const bool acc = speculative_accept_token(p, q, 7, r, &out);
            check(!acc && out != 7, "p = 0 draft is not accepted at u == 0");
            check(std::find(p.ids.begin(), p.ids.end(), out) != p.ids.end(), "u == 0: the residual sample is in p's support");
        }
    }
    bool never = true, in_support = true, rng_parity = true;
    for (uint64_t seed = 1; seed <= 2000; ++seed) {
        std::mt19937_64 r(seed), ref(seed);
        int32_t out = -1;
        const bool acc = speculative_accept_token(p, q, 7, r, &out);
        never = never && !acc && out != 7;
        in_support = in_support && std::find(p.ids.begin(), p.ids.end(), out) != p.ids.end();
        uni(ref);
        uni(ref);
        rng_parity = rng_parity && r == ref;
    }
    check(never, "p = 0 draft is never accepted (2000 seeds)");
    check(in_support, "rejected p = 0 draft: the output is always in p's support");
    check(rng_parity, "p = 0, q > 0, residual > 0: two uniform draws");

    // empty residual (q covers p and more, unnormalized): the fallback samples p, still two draws
    SparseDist pe, qe;
    pe.ids = {1};
    pe.probs = {1.0f};
    qe.ids = {1, 7};
    qe.probs = {1.0f, 0.5f};
    {
        std::mt19937_64 r(99), ref(99);
        int32_t out = -1;
        const bool acc = speculative_accept_token(pe, qe, 7, r, &out);
        uni(ref);
        uni(ref);
        check(!acc && out == 1, "p = 0, empty residual: falls back to a sample of p");
        check(r == ref, "p = 0, q > 0, empty residual: two uniform draws");
    }
    {
        // q(x) == 0: no accept test, one draw for the residual
        std::mt19937_64 r(7), ref(7);
        int32_t out = -1;
        const bool acc = speculative_accept_token(p, q, 3, r, &out);
        uni(ref);
        check(!acc && out >= 1 && out <= 3, "q(x) = 0: x is not accepted outright");
        check(r == ref, "q(x) = 0: one uniform draw");
    }
    {
        // p(x) >= q(x) > 0: always accepted, one draw
        std::mt19937_64 r(5), ref(5);
        int32_t out = -1;
        const bool acc = speculative_accept_token(p, q, 1, r, &out); // p = 0.5 >= q = 0.3
        uni(ref);
        check(acc && out == 1, "p >= q: accepted");
        check(r == ref, "accepted: one uniform draw");
    }
}

// n-gram (prompt-lookup) draft evaluation: include/inkling/ngram_eval.hpp
NgramMatcher matcher_of(const std::vector<int32_t>& toks) {
    NgramMatcher mt;
    mt.push_batch(toks.data(), static_cast<int>(toks.size()));
    return mt;
}

// Reference: scan every earlier end position, longest match of length >= m, newest wins ties.
NgramMatcher::MatchResult brute_longest_at_least(const std::vector<int32_t>& h, int m, int max_lookback) {
    NgramMatcher::MatchResult best;
    const int cur = static_cast<int>(h.size()) - 1;
    for (int cand = cur - 1; cand >= 0; --cand) {
        int len = 0;
        while (len < max_lookback && cand - len >= 0 && h[cur - len] == h[cand - len]) ++len;
        if (len > best.match_len) {
            best.match_len = len;
            best.match_end = cand;
        }
    }
    if (best.match_len < std::max(m, 2)) return {};
    best.dist = best.avail = cur - best.match_end;
    return best;
}

void test_ngram_matcher() {
    std::printf("[ngram matcher]\n");
    check(NgramMatcher().find_longest().match_len == 0, "ngram: empty history has no match");
    check(matcher_of({7}).find_longest().match_len == 0, "ngram: one token has no match");
    check(matcher_of({1, 2, 3, 4}).find_longest().match_len == 0, "ngram: no repeated 2-gram, no match");

    // older occurrence matches 4 tokens (9 1 2 3), the newer only 3 (5 1 2 3): the longer one wins
    {
        const auto mt = matcher_of({9, 1, 2, 3, 40, 41, 5, 1, 2, 3, 50, 9, 1, 2, 3});
        const auto mr = mt.find_longest();
        check(mr.match_len == 4 && mr.match_end == 3, "ngram: longer older match beats shorter newer match");
        check(mr.dist == 11 && mr.avail == 11, "ngram: avail = cur - match_end");
        int32_t out[16];
        const int k = mt.draft_from(mr, 16, out);
        check(k == 11 && out[0] == 40 && out[1] == 41 && out[2] == 5 && out[10] == 3,
              "ngram: d = 16 drafts the committed continuation, capped by avail");
        check(mt.draft_from(mr, 2, out) == 2 && out[0] == 40 && out[1] == 41, "ngram: draft_from honours max_d");
        check(mt.find_longest(5).match_len == 0, "ngram: k_min above the longest match gives no match");
        check(mt.find_longest(4).match_end == 3, "ngram: k_min equal to the longest match keeps it");
    }
    // two equal-length matches: the most recent position wins
    {
        const auto mr = matcher_of({1, 2, 10, 1, 2, 20, 1, 2}).find_longest();
        check(mr.match_len == 2 && mr.match_end == 4 && mr.avail == 3, "ngram: tie goes to the most recent match");
    }
    // the newest occurrence ends right before cur: one token of continuation, never read past cur
    {
        const auto mt = matcher_of({3, 3, 3});
        const auto mr = mt.find_longest();
        int32_t out[16];
        check(mr.match_len == 2 && mr.match_end == 1 && mr.avail == 1 && mt.draft_from(mr, 16, out) == 1 && out[0] == 3,
              "ngram: adjacent repeat gives avail = 1 (no periodic self-extension)");
    }
    // max_lookback caps the reported length
    {
        std::vector<int32_t> h;
        for (int r = 0; r < 3; ++r) for (int i = 0; i < 20; ++i) h.push_back(100 + i);
        const auto mt = matcher_of(h);
        const auto mr = mt.find_longest(2, 8);
        check(mr.match_len == 8 && mr.match_end == 39, "ngram: max_lookback caps match_len, newest kept");
        check(mt.find_longest(2, 128).match_len == 40, "ngram: full-length periodic match");
    }
    // single global lookup reproduces a per-threshold brute-force search for every m
    {
        std::mt19937 rng(1234);
        bool same = true;
        for (int trial = 0; trial < 200 && same; ++trial) {
            std::vector<int32_t> h;
            const int n = 2 + static_cast<int>(rng() % 60);
            for (int i = 0; i < n; ++i) h.push_back(static_cast<int32_t>(rng() % 4));
            const auto g = matcher_of(h).find_longest(2, 16);
            for (int m : {2, 3, 4, 5, 6, 8}) {
                const auto b = brute_longest_at_least(h, m, 16);
                const auto from_global = g.match_len >= m ? g : NgramMatcher::MatchResult{};
                same = same && b.match_len == from_global.match_len && b.match_end == from_global.match_end &&
                       b.avail == from_global.avail;
            }
        }
        check(same, "ngram: one k_min = 2 lookup equals brute force at every m");
    }
    // the bounded bucket keeps the newest kMaxBuckets positions and still finds the newest match
    {
        std::vector<int32_t> h;
        for (int i = 0; i < 3 * NgramMatcher::kMaxBuckets; ++i) { h.push_back(1); h.push_back(2); h.push_back(1000 + i); }
        h.push_back(1);
        h.push_back(2);
        const auto mr = matcher_of(h).find_longest();
        check(mr.match_len == 2 && mr.match_end == static_cast<int>(h.size()) - 4, "ngram: full ring returns the newest match");
    }
}

void test_ngram_eval_runner() {
    std::printf("[ngram eval runner]\n");
    const NgramChannelIds ch{900, 901, 902, 903};
    // prompt holds "1 2 3 4 5 6"; the answer channel repeats it
    const std::vector<int32_t> prompt{1, 2, 3, 4, 5, 6, 7, 902};
    const std::vector<int32_t> gen{900, 50, 903, 902, 901, 1, 2, 3, 4, 5, 9};
    const auto steps = NgramEval::evaluate(prompt, gen, true, ch, [](int32_t t) {
        return t == 4 ? std::string("\xE3\x81\x82") : std::string("x");
    });
    check(steps.size() == gen.size() - 1, "ngram eval: one step per predicted token");
    check(steps[0].pos == 8 && steps[0].target == 50 && steps[0].rem == 10 && !steps[0].content,
          "ngram eval: step 0 sits after gen[0] and predicts gen[1]");
    check(!steps[3].content && steps[4].content && steps.back().content,
          "ngram eval: content starts after <|content_text|>");
    // step 6: history ends "... 1 2", which occurred in the prompt ending at index 1; draft 3 4 5 6 7 ..
    const auto& s6 = steps[6];
    check(s6.target == 3 && s6.best_len == 2 && s6.avail == static_cast<int>(prompt.size() + 6) - 1,
          "ngram eval: lookup at step 6 matches the prompt 2-gram");
    check(s6.accepted16 == 3, "ngram eval: accepts 3 4 5 and stops at the 9 / 6 mismatch");
    check(s6.accepted(2, 2) == 2 && s6.accepted(2, 16) == 3 && s6.accepted(3, 16) == 0 && s6.drafted(2, 4) == 4,
          "ngram eval: accepted(m, d) = min(accepted16, d) on hits only");
    check(steps[7].ja && !steps[6].ja, "ngram eval: ja flag follows the decoded target token");
    const auto& s9 = steps[9];
    check(s9.rem == 1 && s9.accepted16 <= 1, "ngram eval: acceptance never runs past the end of gen");
    const auto c = NgramEval::aggregate(steps, 2, 4, nullptr);
    int64_t acc = 0;
    for (const auto& s : steps) acc += s.accepted(2, 4);
    check(c.steps == static_cast<int64_t>(steps.size()) && c.accepted == acc && c.hist.size() == 5,
          "ngram eval: aggregate sums the per-step records");
    const auto none = NgramEval::evaluate(prompt, {}, true, ch, nullptr);
    check(none.empty(), "ngram eval: empty generation yields no steps");
    const auto plain = NgramEval::evaluate({}, {5, 5, 5, 5}, false, ch, nullptr);
    check(plain.size() == 3 && plain[0].content && plain[1].best_len == 0 && plain[2].best_len == 2 &&
              plain[2].avail == 1 && plain[2].accepted16 == 1,
          "ngram eval: non-chat steps are content; a run of one token drafts one copy");
}

void test_contains_ja_cjk() {
    std::printf("[contains_ja_cjk]\n");
    check(!contains_ja_cjk("hello, world"), "ja: ASCII is not Japanese");
    check(!contains_ja_cjk(""), "ja: empty string");
    check(contains_ja_cjk("\xE3\x81\x82"), "ja: hiragana U+3042");
    check(contains_ja_cjk("\xE3\x82\xAB"), "ja: katakana U+30AB");
    check(contains_ja_cjk("x\xE6\xBC\xA2"), "ja: kanji U+6F22");
    check(contains_ja_cjk("\xE3\x80\x82"), "ja: ideographic full stop U+3002");
    check(contains_ja_cjk("\xEF\xBC\x81"), "ja: fullwidth exclamation U+FF01");
    check(contains_ja_cjk("\xF0\xA0\x80\x8B"), "ja: CJK Extension B U+2000B");
    check(!contains_ja_cjk("\xF0\x9F\x98\x80"), "ja: emoji U+1F600 is not Japanese");
    check(!contains_ja_cjk("\xC3\xA9\xE2\x82\xAC"), "ja: latin-1 / euro sign are not Japanese");
    check(!contains_ja_cjk("\xE3\x81"), "ja: truncated sequence is ignored");
    check(!contains_ja_cjk("\xE3"), "ja: lone lead byte is ignored");
    check(!contains_ja_cjk("\x81\x82\xFF"), "ja: stray continuation / invalid bytes are ignored");
    check(contains_ja_cjk("\xE3\xE3\x81\x82"), "ja: valid kana after a broken lead byte is still found");
}

// ---- Step 4: DraftProvider / ModelProvider (keep this section last) ----

struct MockDraftModel final : DraftModel {
    DraftBlock blk;
    bool adapt = true;
    float thr = 0.45f;
    int last_pos0 = -1, last_row0 = -1, last_n = -1, last_anchor = -1, last_anchor_pos = -1;
    uint64_t last_seed = 0;
    const SamplerParams* last_sp = nullptr;
    int max_draft() const override { return static_cast<int>(blk.tokens.size()); }
    bool adaptive() const override { return adapt; }
    float conf_threshold() const override { return thr; }
    int probe_interval() const override { return 8; }
    std::string summary() const override { return "mock"; }
    void inject(int pos0, int row0, int n) override { last_pos0 = pos0, last_row0 = row0, last_n = n; }
    const DraftBlock& draft_block(int32_t anchor, int anchor_pos, const SamplerParams* sp, uint64_t seed) override {
        last_anchor = anchor, last_anchor_pos = anchor_pos, last_sp = sp, last_seed = seed;
        return blk;
    }
    void capture_context(int, PinnedBytes&, const std::vector<float>*) override {}
    std::vector<float> extra_feature() override { return {}; }
    void restore_context(int, const PinnedBytes&) override {}
};

// The confidence cut moved from SpecSession::step into ModelProvider::propose: double product, float threshold,
// keep slot i while the product is >= threshold, then the max_d clamp.
void test_model_provider() {
    std::printf("[draft provider: ModelProvider]\n");
    MockDraftModel m;
    ModelProvider mp(m);
    const int K = 2;
    m.blk.K = K;
    m.blk.tokens = {11, 12, 13};
    m.blk.cand_ids = {11, 1, 12, 2, 13, 3};
    m.blk.cand_q = {0.9f, 0.1f, 0.5f, 0.5f, 0.8f, 0.2f};
    auto cut = [&](std::vector<float> conf, int max_d, DraftBlock& out) {
        m.blk.conf = std::move(conf);
        return mp.propose(7, 5, max_d, nullptr, 0, out);
    };
    auto ref_cut = [](const std::vector<float>& conf, float thr) {
        double c = 1.0;
        int d = 0;
        for (float ci : conf) {
            c *= ci;
            if (c < thr) break;
            ++d;
        }
        return d;
    };

    DraftBlock out;
    // double(0.9f) * double(0.5f) is exactly double(0.45f), so slot 1 stays (not < threshold); * 0.8 cuts slot 2.
    const bool ok = cut({0.9f, 0.5f, 0.8f}, 3, out);
    check(ok && out.tokens == std::vector<int32_t>{11, 12} && ref_cut(m.blk.conf, m.thr) == 2,
          "provider: {0.9, 0.5, 0.8} at 0.45 keeps 2, as the double-product loop does");
    check(cut({0.9f, 0.49f, 0.8f}, 3, out) && out.tokens == std::vector<int32_t>{11}, "provider: {0.9, 0.49, 0.8} keeps 1");
    check(out.K == K && out.cand_ids == std::vector<int32_t>{11, 1} && out.cand_q == std::vector<float>{0.9f, 0.1f} &&
              out.conf == std::vector<float>{0.9f},
          "provider: cand_ids / cand_q / conf sliced to [d_eff][K]");
    check(!cut({0.40f, 0.9f, 0.9f}, 3, out) && out.tokens.empty() && out.cand_ids.empty() && out.cand_q.empty() &&
              out.K == K,
          "provider: no confident slot returns false with an empty block");
    check(cut({0.99f, 0.99f, 0.99f}, 1, out) && out.tokens == std::vector<int32_t>{11} && out.cand_ids.size() == 2,
          "provider: max_d clamps a fully confident block");
    check(!cut({0.99f, 0.99f, 0.99f}, 0, out), "provider: max_d 0 proposes nothing");
    check(m.last_anchor == 7 && m.last_anchor_pos == 5, "provider: anchor and position reach draft_block");

    SamplerParams sp;
    sp.temperature = 0.7f;
    mp.propose(3, 9, 3, &sp, 0xABCDu, out);
    check(m.last_sp == &sp && m.last_seed == 0xABCDu, "provider: sampler params and seed reach draft_block");

    m.adapt = false;
    check(cut({0.01f, 0.01f, 0.01f}, 3, out) && out.tokens == std::vector<int32_t>{11, 12, 13} &&
              out.cand_ids.size() == static_cast<size_t>(3 * K),
          "provider: without the adaptive gate conf is ignored");
    check(cut({0.01f, 0.01f, 0.01f}, 2, out) && out.tokens == std::vector<int32_t>{11, 12},
          "provider: without the adaptive gate max_d still clamps");
    check(!mp.adaptive_gate() && mp.probe_interval() == 8 && mp.max_draft() == 3,
          "provider: gate, probe interval and max_draft come from the model");
    m.adapt = true;
    check(mp.adaptive_gate(), "provider: adaptive gate follows the model");

    const int32_t toks[3] = {4, 5, 6};
    mp.observe(10, 2, toks, 3);
    check(m.last_pos0 == 10 && m.last_row0 == 2 && m.last_n == 3, "provider: observe forwards to inject(pos0, row0, n)");
}
} // namespace

// draft_arch (load_draft_model's dispatch) reads only general.architecture: header-only GGUFs written here cover the
// two draft kinds and the refusal; the shipped draft files, when present, resolve to their classes.
void test_draft_arch() {
    std::printf("[draft provider: draft_arch]\n");
    auto write_gguf = [](const std::string& path, const std::string& arch) {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) return false;
        auto u32 = [&](uint32_t v) { std::fwrite(&v, 4, 1, f); };
        auto u64 = [&](uint64_t v) { std::fwrite(&v, 8, 1, f); };
        auto str = [&](const std::string& v) { u64(v.size()); std::fwrite(v.data(), 1, v.size(), f); };
        std::fwrite("GGUF", 1, 4, f);
        u32(3); // version
        u64(0); // tensors
        u64(1); // kv pairs
        str("general.architecture");
        u32(static_cast<uint32_t>(GGUFMetaType::STRING));
        str(arch);
        // the (empty) data section starts at the next 32-byte boundary, which must lie inside the file
        const long pad = (32 - std::ftell(f) % 32) % 32;
        for (long i = 0; i < pad; ++i) std::fputc(0, f);
        return std::fclose(f) == 0;
    };
    const std::string dir = std::filesystem::temp_directory_path().string();
    const std::string base = dir + "/inkling_draft_arch_" + std::to_string(::getpid());
    auto arch_of = [&](const std::string& arch, std::string* err) -> int {
        const std::string path = base + "_" + arch + ".gguf";
        if (!write_gguf(path, arch)) return -2;
        int r = -1;
        try {
            r = draft_arch(path) == DraftArch::DSpark ? 0 : 1;
        } catch (const std::runtime_error& e) {
            if (err) *err = e.what();
        }
        std::remove(path.c_str());
        return r;
    };
    check(arch_of("dflash", nullptr) == 0, "draft_arch: dflash (DSpark checkpoints) -> DSpark");
    check(arch_of("dflash2", nullptr) == 1, "draft_arch: dflash2 -> DFlash2");
    std::string err;
    check(arch_of("inkling2_loop", &err) == -1 && err.find("'inkling2_loop'") != std::string::npos,
          "draft_arch: another architecture throws naming it");
    MockDraftModel m;
    check(m.context_intact(5000, 1 << 20), "DraftModel::context_intact defaults to true (linear caches)");
    const std::string dspark = inkling_test::test_draft_path(), dflash2 = inkling_test::test_dflash2_path();
    if (inkling_test::test_file_exists(dspark)) check(draft_arch(dspark) == DraftArch::DSpark, "draft_arch: shipped DSpark GGUF");
    if (inkling_test::test_file_exists(dflash2)) check(draft_arch(dflash2) == DraftArch::DFlash2, "draft_arch: shipped DFlash2 GGUF");
}

// SpecGate (SpecSession's adaptive fallback) sees only what each drafting step verified and accepted: driven by
// sequences of (d_eff, n), its decisions are a function of them alone.
void test_spec_gate() {
    std::printf("[spec gate: deterministic acceptance gate]\n");
    constexpr int kProbe = 8;
    // Runs a gate over steps; draft(i) gives (d_eff, n) of drafting step i. Returns may_draft per step.
    auto drive = [](int steps, int probe, auto draft, bool jitter = false) {
        SpecGate g;
        std::vector<bool> drafted;
        std::mt19937 jr(3);
        int i = 0;
        for (int s = 0; s < steps; ++s) {
            const bool d = g.may_draft();
            drafted.push_back(d);
            if (d) {
                const auto [d_eff, n] = draft(i++);
                g.record(d_eff, n, probe);
            }
            if (jitter) std::this_thread::sleep_for(std::chrono::microseconds(jr() % 3000));
        }
        return drafted;
    };
    auto count = [](const std::vector<bool>& v) { return static_cast<int>(std::count(v.begin(), v.end(), true)); };

    check(SpecGate::step_cost(0) == 1.26 && SpecGate::step_cost(3) == 1.38 + 0.19 * 3 && SpecGate::step_cost(7) == 1.38 + 0.19 * 7,
          "spec gate: step cost 1.26 without drafts, 1.38 + 0.19 d otherwise");
    {
        SpecGate g;
        g.record(3, 2, kProbe);
        check(g.ew_tokens() == 3.0 && g.ew_cost() == SpecGate::step_cost(3), "spec gate: the first step seeds the EWMAs");
        g.record(7, 0, kProbe);
        check(g.ew_tokens() == 0.85 * 3.0 + 0.15 * 1.0 && g.ew_cost() == 0.85 * SpecGate::step_cost(3) + 0.15 * SpecGate::step_cost(7),
              "spec gate: later steps decay by 0.85");
    }
    // D = 3 with a full rejection every 4th step: tokens stay above 0.9 x cost (1.755), drafting never stops
    const auto dip = drive(200, kProbe, [](int i) { return std::pair{3, i % 4 == 3 ? 0 : 3}; });
    check(count(dip) == 200, "spec gate: a periodic dip above the margin never falls back");
    // D = 7 accepting 2 per step (3 tokens vs 0.9 x 2.71 = 2.44) keeps drafting; 1 per step (2 tokens) does not
    check(count(drive(100, kProbe, [](int) { return std::pair{7, 2}; })) == 100, "spec gate: D=7 accepting 2 keeps drafting");
    check(count(drive(100, kProbe, [](int) { return std::pair{7, 1}; })) < 100, "spec gate: D=7 accepting 1 falls back");

    // Sustained zero acceptance: kProbeSteps drafting steps, then probe_interval plain ones, then a fresh probe.
    for (int d_eff : {3, 0}) {
        const auto v = drive(40, kProbe, [d_eff](int) { return std::pair{d_eff, 0}; });
        std::vector<bool> want;
        while (want.size() < v.size()) {
            for (int k = 0; k < SpecGate::kProbeSteps; ++k) want.push_back(true);
            for (int k = 0; k < kProbe; ++k) want.push_back(false);
        }
        want.resize(v.size());
        check(v == want, std::string("spec gate: zero acceptance at d_eff=") + std::to_string(d_eff) +
                             " drafts 6, waits 8, probes again");
    }
    // Recovery: zero acceptance until the first wait is over, then full acceptance; the wake-up reset means the old
    // zeros do not drag the new probe down, so drafting continues for good.
    {
        const int first_wait_end = SpecGate::kProbeSteps; // drafting steps before the first wait
        const auto v = drive(60, kProbe, [&](int i) { return std::pair{3, i < first_wait_end ? 0 : 3}; });
        const int plain = static_cast<int>(v.size()) - count(v);
        check(plain == kProbe && std::all_of(v.begin() + SpecGate::kProbeSteps + kProbe, v.end(), [](bool b) { return b; }),
              "spec gate: acceptance recovering after the wait keeps drafting");
        // without the reset the EWMA would still carry the zeros: one bad step right after waking up must not trip it
        SpecGate g;
        for (int k = 0; k < SpecGate::kProbeSteps; ++k) g.record(3, 0, kProbe);
        check(g.waiting(), "spec gate: armed after the probe steps");
        while (!g.may_draft()) {}
        g.record(3, 3, kProbe);
        check(g.ew_tokens() == 4.0 && g.ew_cost() == SpecGate::step_cost(3) && !g.waiting(),
              "spec gate: wake-up restarts the EWMAs from the next drafting step");
    }
    // probe_interval 0 (DSparkOptions::probe_interval 0 or SpecOptions::timing_independent) never waits
    check(count(drive(50, 0, [](int) { return std::pair{3, 0}; })) == 50, "spec gate: probe interval 0 never falls back");
    // Same decisions with wall-clock jitter between steps (nothing in the gate reads a clock)
    auto mixed = [](int i) { return std::pair{i % 5 == 0 ? 0 : 3, (i * 7) % 4}; };
    check(drive(60, kProbe, mixed) == drive(60, kProbe, mixed, true), "spec gate: decisions do not depend on timing");
}

// Q0 quality harness: KLD / NLL numerics, the paired bootstrap, Gate 1 and the reference logit archive.
void test_quality_metrics() {
    namespace q = inkling::quality;
    std::printf("[quality metrics]\n");
    const auto finite = [](double v) { return std::isfinite(v); };

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    const int V = 4096;
    std::vector<float> a(V), b(V);
    for (float& x : a) x = nd(rng);
    const q::TokenCompare same = q::compare_token(a.data(), a.data(), V, 17);
    check(same.kld == 0.0 && same.top1_match && same.delta_nll() == 0.0, "identical logits: KLD 0, top-1, dNLL 0");

    // P = softmax(log p), Q = softmax(log q) with p = (0.5, 0.25, 0.25), q = (0.25, 0.5, 0.25):
    // KL = 0.5 ln 2 + 0.25 ln 0.5 = 0.25 ln 2. A constant shift of the logits must not change it.
    const std::vector<float> lp = {std::log(0.5f) + 3.0f, std::log(0.25f) + 3.0f, std::log(0.25f) + 3.0f};
    const std::vector<float> lq = {std::log(0.25f) - 5.0f, std::log(0.5f) - 5.0f, std::log(0.25f) - 5.0f};
    const q::TokenCompare an = q::compare_token(lp.data(), lq.data(), 3, 1);
    check(std::fabs(an.kld - 0.25 * std::log(2.0)) < 1e-6, "analytic KLD 0.25 ln 2");
    check(std::fabs(an.nll_ref - std::log(4.0)) < 1e-6 && std::fabs(an.nll_cand - std::log(2.0)) < 1e-6,
          "analytic target NLL ref ln 4, cand ln 2");
    check(!an.top1_match, "analytic top-1 differs");

    std::vector<double> ls;
    q::log_softmax(lp.data(), 3, ls);
    check(std::fabs(std::exp(ls[0]) + std::exp(ls[1]) + std::exp(ls[2]) - 1.0) < 1e-12, "log_softmax sums to 1");

    std::vector<float> ex(V, 0.0f), ey(V, 0.0f);
    for (int i = 0; i < V; ++i) {
        ex[i] = (i % 2 ? 1e4f : -1e4f);
        ey[i] = (i % 3 ? -1e4f : 1e4f);
    }
    const q::TokenCompare big = q::compare_token(ex.data(), ey.data(), V, 1);
    q::log_softmax(ex.data(), V, ls);
    bool ls_finite = true;
    for (double v : ls) ls_finite &= finite(v);
    check(finite(big.kld) && big.kld >= 0.0 && finite(big.nll_ref) && finite(big.nll_cand) && ls_finite,
          "+-1e4 logits: finite KLD, NLL and log_softmax");
    std::vector<float> masked = a;
    masked[3] = -std::numeric_limits<float>::infinity();
    check(q::compare_token(masked.data(), a.data(), V, 0).kld >= 0.0 &&
              finite(q::compare_token(masked.data(), a.data(), V, 0).kld),
          "-inf reference logit contributes 0, not NaN");

    // F16: exact for representable values, round-to-nearest-even, overflow / subnormal edges.
    check(q::half_to_float(q::float_to_half(1.0f)) == 1.0f && q::half_to_float(q::float_to_half(-2.5f)) == -2.5f,
          "f16 exact values roundtrip");
    check(q::float_to_half(65504.0f) == 0x7bffu && q::float_to_half(65520.0f) == 0x7c00u, "f16 max and overflow");
    check(q::float_to_half(1.0f + 1.0f / 2048.0f) == 0x3c00u && q::float_to_half(1.0f + 3.0f / 2048.0f) == 0x3c02u,
          "f16 ties to even");
    check(q::half_to_float(0x0001u) == std::ldexp(1.0f, -24) && q::float_to_half(std::ldexp(1.0f, -24)) == 0x0001u,
          "f16 smallest subnormal");
    bool all_halves = true;
    for (uint32_t h = 0; h < 0x10000u; ++h) {
        const float f = q::half_to_float(static_cast<uint16_t>(h));
        if (std::isnan(f)) continue;
        all_halves &= q::float_to_half(f) == h;
    }
    check(all_halves, "every non-NaN f16 survives half -> float -> half");

    // Archive: write two docs, read back, check rows and verification.
    const std::string dir = std::filesystem::temp_directory_path() / ("inkq_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    const std::vector<std::vector<int32_t>> docs = {{1, 5, 9, 2}, {7, 3}};
    for (q::LogitDType dt : {q::LogitDType::F16, q::LogitDType::F32}) {
        const std::string path = dir + (dt == q::LogitDType::F16 ? "/ref16.bin" : "/ref32.bin");
        std::vector<std::vector<float>> rows(4, std::vector<float>(V));
        for (auto& r : rows) for (float& x : r) x = nd(rng) * 4.0f;
        {
            q::LogitArchiveWriter w(path, docs, V, dt);
            for (const auto& r : rows) w.write_row(r.data());
            w.finish();
        }
        q::LogitArchiveReader rd(path);
        check(rd.header().n_rows == 4 && rd.header().n_vocab == static_cast<uint32_t>(V) && rd.header().docs == docs,
              "archive header roundtrip");
        bool verified = true;
        try { rd.verify_matches(docs, V); } catch (const std::exception&) { verified = false; }
        check(verified, "archive verifies against the same docs");
        double max_err = 0.0;
        double max_kld = 0.0;
        std::vector<float> back(V);
        for (const auto& r : rows) {
            rd.read_row(back.data());
            std::vector<float> rr = r;
            q::round_through(dt, rr.data(), rr.size());
            for (int i = 0; i < V; ++i) max_err = std::max(max_err, std::fabs(static_cast<double>(back[i]) - r[i]));
            max_kld = std::max(max_kld, q::compare_token(back.data(), rr.data(), V, 0).kld);
        }
        // |x| < 64 here, so the f16 step is <= 2^-4 and the rounding error <= 2^-5.
        check(dt == q::LogitDType::F32 ? max_err == 0.0 : max_err <= 1.0 / 32.0, "archive logits within dtype error");
        check(max_kld == 0.0, "candidate rounded through the archive dtype compares at KLD 0");
        bool past_end = false;
        try { rd.read_row(back.data()); } catch (const std::exception&) { past_end = true; }
        check(past_end, "reading past the last row throws");
    }
    q::LogitArchiveReader rd(dir + "/ref16.bin");
    const auto rejects = [&](const std::vector<std::vector<int32_t>>& d, int v) {
        try { rd.verify_matches(d, v); } catch (const std::exception&) { return true; }
        return false;
    };
    check(rejects({{1, 5, 9, 3}, {7, 3}}, V), "archive rejects a changed token");
    check(rejects({{1, 5, 9, 2}}, V), "archive rejects a missing sequence");
    check(rejects({{1, 5, 9, 2}, {7, 3, 4}}, V), "archive rejects a longer sequence");
    check(rejects(docs, V + 1), "archive rejects a different vocab");
    bool short_rejected = false;
    try {
        q::LogitArchiveWriter w(dir + "/short.bin", docs, V, q::LogitDType::F16);
        w.write_row(a.data());
        w.finish();
    } catch (const std::exception&) { short_rejected = true; }
    check(short_rejected, "writer rejects an archive with missing rows");
    {
        std::ofstream junk(dir + "/junk.bin", std::ios::binary);
        junk << "NOTANARCHIVE";
    }
    bool junk_rejected = false;
    try { q::LogitArchiveReader j(dir + "/junk.bin"); } catch (const std::exception&) { junk_rejected = true; }
    check(junk_rejected, "reader rejects a file without the magic");
    {   // flip one token in the table: the stored hash no longer matches
        std::fstream f(dir + "/ref16.bin", std::ios::binary | std::ios::in | std::ios::out);
        f.seekp(8 + 4 * 4 + 3 * 8 + 2 * 4);
        const int32_t bad = 99;
        f.write(reinterpret_cast<const char*>(&bad), 4);
    }
    bool hash_rejected = false;
    try { q::LogitArchiveReader j(dir + "/ref16.bin"); } catch (const std::exception&) { hash_rejected = true; }
    check(hash_rejected, "reader rejects a corrupted token table (hash)");
    std::filesystem::remove_all(dir);

    // Quantiles: numpy's linear interpolation.
    const q::KldSummary ks = q::summarize_kld({0.0, 1.0, 2.0, 3.0, 4.0});
    check(ks.mean == 2.0 && ks.p50 == 2.0 && std::fabs(ks.p95 - 3.8) < 1e-12 && std::fabs(ks.p99 - 3.96) < 1e-12 &&
              ks.max == 4.0, "KLD summary mean / p50 / p95 / p99 / max");

    // Bootstrap and Gate 1 over a synthetic run: 8 docs, candidate slightly worse.
    q::QualityAccumulator acc;
    std::uniform_real_distribution<double> ud(0.5, 3.0);
    for (int d = 0; d < 8; ++d) {
        for (int i = 0; i < 200; ++i) {
            q::TokenCompare t;
            t.nll_ref = ud(rng);
            t.nll_cand = t.nll_ref * (1.0 + 0.002 * ud(rng));
            t.kld = 0.001 * ud(rng);
            t.top1_match = (i % 100) != 0;
            acc.add(d, t);
        }
    }
    const q::QualitySummary s1 = acc.summarize(500, 11);
    const q::QualitySummary s2 = acc.summarize(500, 11);
    check(s1.boot_doc && s1.boot_doc->delta_nll_rel_ci95_high == s2.boot_doc->delta_nll_rel_ci95_high &&
              s1.boot_token.delta_nll_rel_ci95_low == s2.boot_token.delta_nll_rel_ci95_low,
          "bootstrap is deterministic for a fixed seed");
    const q::QualitySummary s3 = acc.summarize(500, 12);
    check(s3.boot_token.delta_nll_rel_ci95_high != s1.boot_token.delta_nll_rel_ci95_high, "bootstrap seed matters");
    check(s1.boot_token.delta_nll_rel_ci95_low <= s1.delta_nll_rel && s1.delta_nll_rel <= s1.boot_token.delta_nll_rel_ci95_high &&
              s1.boot_doc->delta_nll_rel_ci95_low <= s1.delta_nll_rel &&
              s1.delta_nll_rel <= s1.boot_doc->delta_nll_rel_ci95_high,
          "CI95 brackets the point estimate (token and doc)");
    check(s1.boot_token.ppl_rel_ci95_low <= s1.ppl_rel && s1.ppl_rel <= s1.boot_token.ppl_rel_ci95_high,
          "PPL CI95 brackets the point estimate");
    check(s1.n_docs == 8 && s1.n_tokens == 1600 && std::fabs(s1.top1_rate - 0.99) < 1e-12, "summary counts");
    check(std::fabs(s1.ppl_rel - (s1.ppl_cand / s1.ppl_ref - 1.0)) < 1e-12, "ppl_rel = PPL_cand / PPL_ref - 1");
    const q::GateResult g1 = q::evaluate_gate1(s1);
    check(g1.pass() && g1.kld_mean_ok && g1.kld_p99_ok && g1.delta_nll_ok && g1.top1_ok, "Gate 1 passes a small shift");

    q::QualitySummary f = s1;
    f.kld.mean = 0.0101;
    check(!q::evaluate_gate1(f).pass() && !q::evaluate_gate1(f).kld_mean_ok, "Gate 1 fails on KLD mean");
    f = s1;
    f.kld.p99 = 0.11;
    check(!q::evaluate_gate1(f).kld_p99_ok, "Gate 1 fails on KLD p99");
    f = s1;
    f.top1_rate = 0.984;
    check(!q::evaluate_gate1(f).top1_ok, "Gate 1 fails on top-1");
    f = s1;
    f.boot_doc->delta_nll_rel_ci95_high = 0.0051;
    check(!q::evaluate_gate1(f).delta_nll_ok, "Gate 1 uses the larger (doc) upper bound");
    check(!q::evaluate_gate1(q::QualitySummary{}).pass(), "Gate 1 fails with no tokens");

    q::QualityAccumulator one;
    for (int i = 0; i < 50; ++i) one.add(0, q::TokenCompare{0.0, 1.0, 1.0, true});
    const q::QualitySummary so = one.summarize(100, 1);
    check(!so.boot_doc && so.boot_token.n_units == 50 && so.delta_nll_rel_upper95() == 0.0,
          "single doc: token-level bootstrap only");
    const std::string js = q::summary_json(s1, g1);
    check(js.find("\"gate1\":{\"pass\":true") != std::string::npos && parse_json(js).get("kld") != nullptr,
          "summary JSON parses and carries the verdict");
}

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : inkling_test::test_model_path();
    std::optional<GGUFFile> gguf;
    std::optional<InklingTokenizer> tokenizer;
    if (inkling_test::test_file_exists(path)) {
        gguf.emplace(path);
        tokenizer.emplace(InklingTokenizer::from_gguf(*gguf));
    } else {
        std::printf("no model at %s: tokenizer-backed tests SKIP\n", path.c_str());
    }
    int skipped = 0;
    const auto with_tok = [&](const char* name, const std::function<void(const InklingTokenizer&)>& fn) {
        if (tokenizer) {
            fn(*tokenizer);
        } else {
            ++skipped;
            std::printf("[%s] SKIP (no tokenizer model)\n", name);
        }
    };

    with_tok("format_chat", test_format_chat);
    with_tok("splitter", test_splitter);
    with_tok("grammar", test_grammar);
    with_tok("policy", test_policy);
    test_stop();
    test_chunked();
    test_numeric_validation();
    test_json_strings();
    with_tok("grammar schema edges", test_grammar_schema_edges);
    with_tok("json grammar ext", [](const InklingTokenizer& tok) { test_json_grammar_ext(tok, check); });
    test_http_framing();
    test_chunked_trailers();
    with_tok("vision api and image decode", test_vision_api_and_image_decode);
    std::printf("[jpeg exif orientation]\n");
    test_exif_orientation(check);
    test_image_resize(check);
    test_stbi_guard(check);
    with_tok("image fetch", [](const InklingTokenizer& tok) { test_image_fetch(tok, check); });
    test_server_auth(check);
    test_server_metrics(check);
    with_tok("logprobs", [](const InklingTokenizer& tok) { test_logprobs(tok, check); });
    std::printf("[prefix checkpoint planning]\n");
    test_prefix_plan(check);
    test_prefix_checkpoint_cache();
    test_speculative_accept_boundary();
    std::printf("[paged K/V block manager]\n");
    test_paged_kv(check);

    with_tok("chat logprobs & channel integration", [](const InklingTokenizer& tok) {
        std::printf("[chat logprobs & channel integration]\n");
        const ChatRequest lp_cr = parse_chat_request(parse_json(
            R"({"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":5})"));
        check(lp_cr.gp.logprobs && lp_cr.gp.top_logprobs == 5,
              "parse_chat_request forwards logprobs & top_logprobs");
        check(expect_status([&] {
                  parse_chat_request(parse_json(
                      R"({"messages":[{"role":"user","content":"hi"}],"top_logprobs":2})"));
              }) == 400, "parse_chat_request rejects top_logprobs without logprobs");

        ChannelSplitter cs(tok, true);
        const ChatTokenIds ids = ChatTokenIds::from(tok);
        const auto h_ids = tok.encode("hello");
        check(!h_ids.empty(), "tokenizer encodes hello");
        if (!h_ids.empty()) {
            const auto d0 = cs.feed(ids.thinking);
            check(!d0.in_content && !d0.is_fallback_candidate, "thinking switch is not content");
            const auto d1 = cs.feed(h_ids[0]);
            check(!d1.in_content && !d1.is_fallback_candidate, "token in thinking channel is not content");
            const auto d2 = cs.feed(ids.text);
            check(!d2.in_content, "text channel token itself is control");
            const auto d3 = cs.feed(h_ids[0]);
            check(d3.in_content && !d3.is_fallback_candidate, "token in content channel sets in_content");
        }
    });

    test_ngram_matcher();
    test_ngram_eval_runner();
    test_contains_ja_cjk();
    test_model_provider(); // Step 4 section: keep last
    test_draft_arch();
    test_spec_gate();
    test_quality_metrics();

    std::printf("\ntest_server_api: %d / %d PASS, %d skipped\n", g_pass, g_pass + g_fail, skipped);
    return g_fail == 0 ? 0 : 1;
}
