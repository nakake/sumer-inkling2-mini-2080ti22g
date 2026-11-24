#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace inkling {

// Minimal JSON DOM shared by the HTTP server, the chat template and the structured-output grammar.
struct Json {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    double num = 0.0;
    std::string str;   // String: decoded text; Number: the literal as written (int vs float matters for tojson)
    std::vector<Json> arr;
    // Parallel vectors instead of vector<pair<string, Json>>: Json is incomplete here. Insertion order is kept.
    std::vector<std::string> keys;
    std::vector<Json> vals;

    const Json* get(const std::string& k) const;
    bool is_null() const { return type == Type::Null; }
    bool is_num() const { return type == Type::Number; }
    bool is_str() const { return type == Type::String; }
    bool is_arr() const { return type == Type::Array; }
    bool is_obj() const { return type == Type::Object; }
    bool is_bool() const { return type == Type::Bool; }
    // Python truthiness (Jinja `if x`): null/false/0/""/[]/{} are false.
    bool truthy() const;
};

// Throws std::runtime_error on malformed input (max nesting depth 64).
Json parse_json(const std::string& text);

// Length of a valid UTF-8 sequence starting at s[i], or 0 if invalid. `need_more` is set when the
// bytes are a valid but truncated prefix (used to hold back a split multi-byte char while streaming).
size_t utf8_seq_len(const std::string& s, size_t i, bool* need_more = nullptr);

// JSON string body escaping as Python's json.dumps(ensure_ascii=False) does it (the chat template's tojson);
// invalid UTF-8 is replaced with U+FFFD so every emitted document stays valid.
std::string json_escape(const std::string& s);
inline std::string jstr(const std::string& s) { return "\"" + json_escape(s) + "\""; }

// Compact serialization (separators "," / ":") matching Python json.dumps(ensure_ascii=False): ints keep their
// digits, floats use Python's repr. sort_keys sorts object keys recursively by code point, like
// tojson(sort_keys=true); otherwise insertion order is kept.
std::string json_dump(const Json& v, bool sort_keys = false);

// Byte-level BPE tokens can split a code point across tokens; hold the incomplete tail back.
class Utf8Stream {
public:
    std::string push(const std::string& bytes);
    std::string flush();

private:
    std::string pending_;
};

} // namespace inkling
