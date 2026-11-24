// Host-only tests of the OpenAI API layer: chat template rendering (tools), channel splitting / tool-call parsing,
// the JSON (Schema) grammar and its token mask, stop sequences, chunked request bodies and constrained sampling.
// Needs the model GGUF for the real tokenizer: argv[1] or $INKLING_MODEL (no GPU use).

#include "inkling/gguf.hpp"
#include "inkling/json.hpp"
#include "inkling/json_grammar.hpp"
#include "inkling/openai_api.hpp"
#include "inkling/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <vector>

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

} // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("INKLING_MODEL");
    const std::string path = argc > 1 ? argv[1] : (env ? env : "/home/ryota/models/Inkling-2-Mini/Inkling-2-Mini-UD-Q4_K_XL.gguf");
    GGUFFile gguf(path);
    InklingTokenizer tok = InklingTokenizer::from_gguf(gguf);

    test_format_chat(tok);
    test_splitter(tok);
    test_grammar(tok);
    test_policy(tok);
    test_stop();
    test_chunked();

    std::printf("\ntest_server_api: %d / %d PASS\n", g_pass, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
