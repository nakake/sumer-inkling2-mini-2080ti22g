#pragma once

// JSON Schema bound keywords in the grammar matcher: minLength / maxLength, format, pattern, minItems / maxItems,
// minProperties / maxProperties, minimum / maximum / exclusive*, and their allOf intersection. Besides fixed
// accept / reject cases, random byte walks check that no accepted prefix is a dead end and that every finished
// document satisfies an independent oracle, and token masks are compared with a brute-force vocabulary scan.

#include "inkling/json.hpp"
#include "inkling/json_grammar.hpp"
#include "inkling/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <random>
#include <regex>
#include <set>
#include <string>
#include <vector>

namespace inkling {

namespace json_ext_test {

using G = std::shared_ptr<const JsonGrammar>;
using Check = std::function<void(bool, const std::string&)>;

inline G schema(const std::string& s) { return JsonGrammar::from_schema(parse_json(s)); }

inline bool valid(const G& g, const std::string& s) {
    JsonMatcher m(g);
    return m.advance(s) && m.can_finish();
}

inline bool prefix_ok(const G& g, const std::string& s) {
    JsonMatcher m(g);
    return m.advance(s);
}

inline bool throws(const std::string& s) {
    try {
        schema(s);
    } catch (const JsonSchemaError&) {
        return true;
    }
    return false;
}

inline bool free_string_at(const G& g, const std::string& prefix) {
    JsonMatcher m(g);
    return m.advance(prefix) && m.in_free_string();
}

inline std::vector<uint32_t> code_points(const std::string& s) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < s.size();) {
        const size_t n = std::max<size_t>(utf8_seq_len(s, i), 1);
        const auto b0 = static_cast<uint8_t>(s[i]);
        uint32_t cp = n == 1 ? b0 : n == 2 ? (b0 & 0x1Fu) : n == 3 ? (b0 & 0x0Fu) : (b0 & 0x07u);
        for (size_t k = 1; k < n && i + k < s.size(); ++k) cp = (cp << 6) | (static_cast<uint8_t>(s[i + k]) & 0x3Fu);
        out.push_back(cp);
        i += n;
    }
    return out;
}

inline std::wstring wide(const std::string& s) {
    std::wstring w;
    for (uint32_t cp : code_points(s)) w.push_back(static_cast<wchar_t>(cp));
    return w;
}

// Random walk over accepted bytes (biased toward closing bytes so documents finish). False on a dead end: a prefix
// that accepts no byte and cannot finish.
inline bool walk(const G& g, std::mt19937_64& rng, int steps, std::vector<std::string>& done, std::vector<std::string>* prefixes) {
    JsonMatcher m(g);
    std::string doc;
    for (int i = 0; i < steps; ++i) {
        std::vector<uint8_t> next, closing;
        for (int b = 0; b < 256; ++b) {
            const char ch = static_cast<char>(b);
            if (!m.accepts(&ch, 1)) continue;
            next.push_back(static_cast<uint8_t>(b));
            if (b == '"' || b == '}' || b == ']' || b == ',') closing.push_back(static_cast<uint8_t>(b));
        }
        const bool fin = m.can_finish();
        if (next.empty() && !fin) return false;
        if (fin && (next.empty() || rng() % 3 == 0)) {
            done.push_back(doc);
            return true;
        }
        std::vector<uint8_t> ascii;
        for (uint8_t b : next) {
            if (b >= 0x20 && b < 0x7F) ascii.push_back(b);
        }
        // Mostly printable ASCII so short patterns get typed by chance; the rest keeps UTF-8 and escapes covered.
        const auto& pool = (!closing.empty() && rng() % 3 == 0) ? closing : (!ascii.empty() && rng() % 4 != 0) ? ascii : next;
        const char b = static_cast<char>(pool[rng() % pool.size()]);
        m.advance(&b, 1);
        doc.push_back(b);
        if (prefixes && rng() % 24 == 0) prefixes->push_back(doc);
    }
    return true;
}

// Walks `runs` times; every finished document must parse and satisfy `oracle`.
inline void fuzz(const Check& check, const std::string& name, const G& g, const std::function<bool(const Json&)>& oracle,
                 std::vector<std::pair<G, std::string>>& mask_states, int runs = 80) {
    std::mt19937_64 rng(std::hash<std::string>{}(name));
    std::vector<std::string> done, prefixes;
    int dead = 0;
    for (int r = 0; r < runs; ++r) {
        if (!walk(g, rng, 160, done, &prefixes)) ++dead;
    }
    int bad = 0;
    std::string first_bad;
    for (const std::string& d : done) {
        bool ok = false;
        try {
            ok = oracle(parse_json(d));
        } catch (const std::exception&) {
        }
        if (!ok && bad++ == 0) first_bad = d;
    }
    check(dead == 0, "fuzz " + name + ": no dead end in " + std::to_string(runs) + " random walks");
    check(bad == 0 && !done.empty(), "fuzz " + name + ": " + std::to_string(done.size()) + " finished documents satisfy the oracle" +
                                         (bad ? " (first bad: " + first_bad + ")" : ""));
    for (size_t i = 0; i < prefixes.size() && i < 3; ++i) mask_states.push_back({g, prefixes[i]});
}

inline long long int_of(const Json& j) { return std::strtoll(j.str.c_str(), nullptr, 10); }
inline bool is_int_text(const Json& j) { return j.is_num() && j.str.find_first_of(".eE") == std::string::npos; }

inline bool date_ok(const std::string& s) {
    static const std::regex re(R"(^(\d{4})-(\d{2})-(\d{2})$)");
    std::smatch m;
    if (!std::regex_match(s, m, re)) return false;
    const int mo = std::stoi(m[2]), d = std::stoi(m[3]);
    static const int days[] = {31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    return mo >= 1 && mo <= 12 && d >= 1 && d <= days[mo - 1];
}

inline bool time_ok(const std::string& s) {
    static const std::regex re(R"(^(\d{2}):(\d{2}):(\d{2})(\.\d+)?(Z|[+-](\d{2}):(\d{2}))$)");
    std::smatch m;
    if (!std::regex_match(s, m, re)) return false;
    if (std::stoi(m[1]) > 23 || std::stoi(m[2]) > 59 || std::stoi(m[3]) > 59) return false;
    if (m[6].matched && (std::stoi(m[6]) > 23 || std::stoi(m[7]) > 59)) return false;
    return true;
}

inline bool ipv4_ok(const std::string& s) {
    static const std::regex re(R"(^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$)");
    std::smatch m;
    if (!std::regex_match(s, m, re)) return false;
    for (int i = 1; i <= 4; ++i) {
        const std::string o = m[i];
        if ((o.size() > 1 && o[0] == '0') || std::stoi(o) > 255) return false;
    }
    return true;
}

} // namespace json_ext_test

inline void test_json_grammar_ext(const InklingTokenizer& tok, const json_ext_test::Check& check) {
    using namespace json_ext_test;
    std::printf("[JsonGrammar schema bounds]\n");
    std::vector<std::pair<G, std::string>> mask_states;

    // --- string length (code points) ---
    {
        auto g = schema(R"({"type":"string","minLength":2,"maxLength":4})");
        check(!valid(g, R"("")") && !prefix_ok(g, R"(""")") && !valid(g, R"("a")") && !prefix_ok(g, R"("a")"),
              "minLength: closing quote rejected below the minimum");
        check(valid(g, R"("ab")") && valid(g, R"("abcd")"), "length 2 and 4 accepted");
        check(!prefix_ok(g, R"("abcde)"), "maxLength: fifth character rejected");
        check(prefix_ok(g, R"("abcd)") && !prefix_ok(g, R"("abcd\n)") && !prefix_ok(g, R"("abcd\)"),
              "maxLength: no escape may start once the string is full");
        check(valid(g, "\"日本語\"") && valid(g, "\"日本語x\"") && !prefix_ok(g, "\"日本語xy"),
              "UTF-8 Japanese counts one per code point");
        check(valid(g, "\"😀😀\"") && !prefix_ok(g, "\"😀😀😀😀😀"), "4-byte emoji counts one");
        check(valid(g, R"("é\n")") && valid(g, R"("\"\\\/\b")") && !prefix_ok(g, R"("\t\t\t\t\t)"),
              "single-character escapes and \\u count one each");
        check(valid(g, R"("😀x")") && !valid(g, R"("😀")") , "surrogate pair counts one");
        check(!prefix_ok(g, R"("\udc00)") && !prefix_ok(g, R"("\ud83dx)") && !prefix_ok(g, R"("\ud83dA)"),
              "lone or broken surrogates rejected in a bounded string");
        check(!prefix_ok(g, "\"\xC0\xAF") && !prefix_ok(g, "\"\xE0\x80") && !prefix_ok(g, "\"\xED\xA0") && !prefix_ok(g, "\"\x80"),
              "invalid / overlong / surrogate UTF-8 rejected in a bounded string");
        check(prefix_ok(g, "\"ab\xE6\x97") && !prefix_ok(g, "\"abcd\xE6"), "a partial UTF-8 sequence needs room for its code point");
        check(!free_string_at(g, "\"a") && free_string_at(schema(R"({"type":"string"})"), "\"a") &&
                  free_string_at(schema(R"({"type":"string","minLength":0})"), "\"a"),
              "in_free_string: false when bounded, true for plain strings");
        auto zero = schema(R"({"type":"string","maxLength":0})");
        check(valid(zero, R"("")") && !prefix_ok(zero, R"("a)"), "maxLength 0 allows only the empty string");
        check(throws(R"({"type":"string","minLength":-1})") && throws(R"({"type":"string","maxLength":1.5})") &&
                  throws(R"({"type":"string","minLength":"3"})") && throws(R"({"type":"string","minLength":3,"maxLength":2})"),
              "invalid minLength / maxLength throw JsonSchemaError");
        check(!throws(R"({"type":"string","minLength":2.0})"), "an integral number like 2.0 is a valid count");
        fuzz(check, "string len 2..4", g, [](const Json& j) {
            const size_t n = code_points(j.str).size();
            return j.is_str() && n >= 2 && n <= 4;
        }, mask_states);
    }

    // --- array length ---
    {
        auto g = schema(R"({"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":3})");
        check(!prefix_ok(g, "[]") && !prefix_ok(g, "[1]") && valid(g, "[1,2]") && valid(g, "[1, 2, 3]"), "minItems / maxItems bounds");
        check(!prefix_ok(g, "[1,2,3,") && !prefix_ok(g, "[1,2,3 ,"), "',' rejected once maxItems is reached");
        auto none = schema(R"({"type":"array","maxItems":0})");
        check(valid(none, "[]") && !prefix_ok(none, "[1") && !prefix_ok(none, "[ \"") , "maxItems 0 allows only []");
        check(throws(R"({"type":"array","minItems":3,"maxItems":2})") && throws(R"({"type":"array","minItems":-2})"),
              "contradictory / negative item counts throw");
        fuzz(check, "array 2..3", g, [](const Json& j) { return j.is_arr() && j.arr.size() >= 2 && j.arr.size() <= 3; }, mask_states);
    }

    // --- object property count ---
    {
        auto g = schema(R"({"type":"object","additionalProperties":{"type":"boolean"},"minProperties":1,"maxProperties":2})");
        check(!prefix_ok(g, "{}") && valid(g, R"({"a":true})") && valid(g, R"({"a":true,"b":false})"), "minProperties / maxProperties");
        check(!prefix_ok(g, R"({"a":true,"b":false,)"), "',' rejected at maxProperties");
        auto req = schema(R"({"type":"object","properties":{"a":{"type":"boolean"},"b":{"type":"boolean"},"c":{"type":"boolean"}},"required":["a","b"],"additionalProperties":{"type":"null"},"maxProperties":2})");
        check(!prefix_ok(req, R"({"c")") && !prefix_ok(req, R"({"a":true,"c")") && !prefix_ok(req, R"({"x")"),
              "no room for optional / extra keys while required ones are missing");
        check(valid(req, R"({"b":true,"a":false})"), "required keys fill maxProperties");
        check(!free_string_at(req, R"({")") && free_string_at(g, R"({")"), "object key: free only while undeclared keys fit");
        auto closed = schema(R"({"type":"object","properties":{"x":{},"y":{},"z":{}},"additionalProperties":false,"minProperties":2})");
        check(!prefix_ok(closed, R"({"x":1})") && valid(closed, R"({"x":1,"z":2})"), "minProperties with closed properties");
        check(throws(R"({"type":"object","minProperties":3,"maxProperties":2})") &&
                  throws(R"({"type":"object","required":["a","b"],"maxProperties":1})") &&
                  throws(R"({"type":"object","properties":{"a":{}},"additionalProperties":false,"minProperties":2})"),
              "contradictory property counts throw");
        fuzz(check, "object 1..2", g, [](const Json& j) { return j.is_obj() && j.keys.size() >= 1 && j.keys.size() <= 2; }, mask_states, 60);
        fuzz(check, "object required+max", req, [](const Json& j) {
            return j.is_obj() && j.keys.size() == 2 && j.get("a") && j.get("b");
        }, mask_states, 60);
    }

    // --- numeric bounds ---
    {
        auto g = schema(R"({"type":"integer","minimum":5,"maximum":10})");
        check(!prefix_ok(g, "4") && !prefix_ok(g, "-") && !prefix_ok(g, "0") && prefix_ok(g, "1") && !valid(g, "1"),
              "integer [5,10]: prefixes that cannot reach the range are rejected");
        check(valid(g, "5") && valid(g, "10") && !prefix_ok(g, "11") && !prefix_ok(g, "100"), "integer [5,10] ends");
        auto zero = schema(R"({"type":"integer","exclusiveMinimum":-1,"exclusiveMaximum":1})");
        check(valid(zero, "0") && valid(zero, "-0") && !prefix_ok(zero, "1") && !prefix_ok(zero, "-1"), "integer (-1,1) is {0}");
        auto pin = schema(R"({"type":"integer","minimum":0,"maximum":0})");
        check(valid(pin, "0") && !prefix_ok(pin, "1") && !prefix_ok(pin, "0.") , "integer [0,0]");
        auto neg = schema(R"({"type":"integer","minimum":-20,"maximum":-10})");
        check(valid(neg, "-15") && valid(neg, "-20") && valid(neg, "-10") && !prefix_ok(neg, "-9") && !prefix_ok(neg, "-21") &&
                  !prefix_ok(neg, "-200") && !prefix_ok(neg, "5") && !valid(neg, "-1"),
              "negative integer range");
        check(valid(schema(R"({"type":"integer","minimum":1e3})"), "1000") && !valid(schema(R"({"type":"integer","minimum":1e3})"), "999"),
              "bound written with an exponent");
        check(valid(schema(R"({"type":"integer","minimum":0.5,"maximum":2.5})"), "2") &&
                  !valid(schema(R"({"type":"integer","minimum":0.5,"maximum":2.5})"), "0"),
              "fractional bounds on an integer round inward");
        auto num = schema(R"({"type":"number","exclusiveMinimum":0,"maximum":1})");
        check(prefix_ok(num, "0") && !valid(num, "0") && valid(num, "0.000001") && valid(num, "1") && valid(num, "1.00") &&
                  !prefix_ok(num, "1.5") && !prefix_ok(num, "-") && !prefix_ok(num, "2") && !prefix_ok(num, "1e") && !prefix_ok(num, "0.0e"),
              "number (0,1]: exact decimal prefixes, no exponent");
        auto sym = schema(R"({"type":"number","exclusiveMinimum":-1,"exclusiveMaximum":1})");
        check(valid(sym, "-0.5") && valid(sym, "0.999999999999999") && !prefix_ok(sym, "-1") && !prefix_ok(sym, "1") &&
                  valid(sym, "-0.999") && valid(sym, "0"),
              "number (-1,1)");
        auto point = schema(R"({"type":"number","minimum":2.5,"maximum":2.5})");
        check(valid(point, "2.5") && valid(point, "2.50") && !valid(point, "2") && !prefix_ok(point, "3") && !prefix_ok(point, "2.6"),
              "number [2.5,2.5]");
        auto dec = schema(R"({"type":"number","minimum":-1.25,"maximum":3.75})");
        check(valid(dec, "-1.25") && !prefix_ok(dec, "-1.26") && valid(dec, "3.75") && !prefix_ok(dec, "3.76") && valid(dec, "-0"),
              "decimal bounds are exact");
        check(valid(schema(R"({"type":"number"})"), "1.5e3") && valid(schema(R"({"type":"integer"})"), "-123"),
              "unbounded numbers keep exponents and signs");
        check(throws(R"({"type":"number","minimum":"1"})") && throws(R"({"type":"number","exclusiveMinimum":true})") &&
                  throws(R"({"type":"integer","minimum":0.2,"maximum":0.8})") &&
                  throws(R"({"type":"number","exclusiveMinimum":1,"exclusiveMaximum":1})") &&
                  throws(R"({"type":"number","minimum":3,"maximum":2})") && throws(R"({"type":"integer","minimum":1e30})"),
              "non-numeric / empty numeric bounds throw");
        fuzz(check, "integer [-20,-10]", neg, [](const Json& j) {
            return is_int_text(j) && int_of(j) >= -20 && int_of(j) <= -10;
        }, mask_states);
        fuzz(check, "integer [5,10]", g, [](const Json& j) { return is_int_text(j) && int_of(j) >= 5 && int_of(j) <= 10; }, mask_states);
        fuzz(check, "number (-1,1)", sym, [](const Json& j) {
            return j.is_num() && j.str.find_first_of("eE") == std::string::npos && std::strtod(j.str.c_str(), nullptr) > -1 &&
                   std::strtod(j.str.c_str(), nullptr) < 1;
        }, mask_states);
        fuzz(check, "number [-1.25,3.75]", dec, [](const Json& j) {
            const double v = std::strtod(j.str.c_str(), nullptr);
            return j.is_num() && v >= -1.25 && v <= 3.75;
        }, mask_states);
    }

    // --- formats ---
    {
        auto date = schema(R"({"type":"string","format":"date"})");
        check(valid(date, R"("2024-02-29")") && valid(date, R"("2024-12-31")") && valid(date, R"("1999-04-30")"), "date: valid days");
        check(!prefix_ok(date, R"("2024-02-3)") && !prefix_ok(date, R"("2024-04-31)") && !prefix_ok(date, R"("2024-13)") &&
                  !prefix_ok(date, R"("2024-00)") && !valid(date, R"("2024-1-01")") && !prefix_ok(date, R"("2024-01-01x)"),
              "date: invalid month / day rejected at the first wrong byte");
        auto time = schema(R"({"type":"string","format":"time"})");
        check(valid(time, R"("23:59:59Z")") && valid(time, R"("12:00:00.123+09:00")") && !prefix_ok(time, R"("24)") &&
                  !valid(time, R"("12:00:00")") && !prefix_ok(time, R"("12:60)"),
              "time");
        auto dt = schema(R"({"type":"string","format":"date-time"})");
        check(valid(dt, R"("2024-01-01T00:00:00Z")") && !prefix_ok(dt, R"("2024-01-01 )"), "date-time");
        auto uuid = schema(R"({"type":"string","format":"uuid"})");
        check(valid(uuid, R"("123e4567-e89b-12d3-A456-426614174000")") && !prefix_ok(uuid, R"("123g)") &&
                  !prefix_ok(uuid, R"("123e4567e)"),
              "uuid");
        auto email = schema(R"({"type":"string","format":"email"})");
        check(valid(email, R"("a.b+c@example.co.jp")") && !valid(email, R"("a@b")") && !prefix_ok(email, R"("@)") &&
                  !prefix_ok(email, R"("a@-)"),
              "email");
        auto ipv4 = schema(R"({"type":"string","format":"ipv4"})");
        check(valid(ipv4, R"("192.168.0.1")") && valid(ipv4, R"("255.255.255.255")") && !prefix_ok(ipv4, R"("256)") &&
                  !prefix_ok(ipv4, R"("01)") && !valid(ipv4, R"("1.2.3")"),
              "ipv4");
        auto uri = schema(R"({"type":"string","format":"uri"})");
        check(valid(uri, R"("https://example.com/a?b=1#c")") && !valid(uri, R"("example.com")") && !prefix_ok(uri, R"("1http)") &&
                  !prefix_ok(uri, R"("http:// )"),
              "uri");
        check(free_string_at(schema(R"({"type":"string","format":"color"})"), "\"x") && !free_string_at(date, "\"2"),
              "unknown format ignored (annotation)");
        check(valid(schema(R"({"type":"string","format":"date","maxLength":10})"), R"("2024-01-31")") &&
                  throws(R"({"type":"string","format":"date","maxLength":9})"),
              "format with a length bound that excludes every date throws");
        fuzz(check, "format date", date, [](const Json& j) { return j.is_str() && date_ok(j.str); }, mask_states);
        fuzz(check, "format time", time, [](const Json& j) { return j.is_str() && time_ok(j.str); }, mask_states);
        fuzz(check, "format ipv4", ipv4, [](const Json& j) { return j.is_str() && ipv4_ok(j.str); }, mask_states);
        fuzz(check, "format uuid", uuid, [](const Json& j) {
            static const std::regex re("^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$");
            return j.is_str() && std::regex_match(j.str, re);
        }, mask_states);
        fuzz(check, "format email", email, [](const Json& j) {
            const size_t at = j.str.find('@');
            return j.is_str() && at != std::string::npos && at > 0 && j.str.find('.', at) != std::string::npos;
        }, mask_states, 40);
    }

    // --- pattern ---
    {
        auto abc = schema(R"({"type":"string","pattern":"^[a-c]+$"})");
        check(valid(abc, R"("abcab")") && !prefix_ok(abc, R"("abd)") && !valid(abc, R"("")"), "anchored character class");
        auto foo = schema(R"({"type":"string","pattern":"foo"})");
        auto digit_letter = schema(R"({"type":"string","pattern":"\\d[a-z]"})");
        check(valid(foo, R"("xxfooyy")") && valid(foo, R"("foo")") && !valid(foo, R"("fo")") && prefix_ok(foo, R"("zzz)"),
              "unanchored pattern matches anywhere");
        auto phone = schema(R"({"type":"string","pattern":"^\\d{3}-\\d{4}$"})");
        check(valid(phone, R"("123-4567")") && !prefix_ok(phone, R"("12a)") && !prefix_ok(phone, R"("123-45678)"), "\\d and {m}");
        auto pets = schema(R"({"type":"string","pattern":"^(cat|dog)s?$"})");
        check(valid(pets, R"("cats")") && valid(pets, R"("dog")") && !prefix_ok(pets, R"("cow)") && !prefix_ok(pets, R"("catss)"),
              "alternation, group, ?");
        auto quant = schema(R"({"type":"string","pattern":"^a{2,}b{1,3}(?:xy)*[^0-9]$"})");
        check(valid(quant, R"("aabbbxyxyz")") && !prefix_ok(quant, R"("ab)") && !prefix_ok(quant, R"("aabbbbb)") &&
                  !valid(quant, R"("aab9")"),
              "{m,}, {m,n}, (?:)*, negated class");
        auto esc = schema(R"({"type":"string","pattern":"^\\w+\\.\\s\\D$"})");
        check(valid(esc, R"("a_1. x")") && !prefix_ok(esc, R"("a-)") && !valid(esc, R"("a. 1")"), "\\w \\. \\s \\D");
        auto nl = schema(R"({"type":"string","pattern":"^a\\nb$"})");
        check(valid(nl, R"("a\nb")") && valid(nl, R"("a\u000ab")") && !prefix_ok(nl, R"("ab)"), "pattern matched on decoded escapes");
        auto kana = schema(R"({"type":"string","pattern":"^[ぁ-ん]+$","maxLength":3})");
        check(valid(kana, "\"あいう\"") && valid(kana, R"("あ")") && !prefix_ok(kana, "\"ア") && !prefix_ok(kana, "\"あいうえ"),
              "non-ASCII class with maxLength");
        auto emoji = schema(R"({"type":"string","pattern":"^😀$"})");
        check(valid(emoji, "\"😀\"") && valid(emoji, R"("😀")") && !prefix_ok(emoji, R"("😁)") &&
                  !prefix_ok(emoji, R"("\ud83e)"),
              "supplementary code point via UTF-8 or a surrogate pair");
        auto even = schema(R"({"type":"string","pattern":"^(ab)*$","minLength":1,"maxLength":3})");
        check(valid(even, R"("ab")") && !prefix_ok(even, R"("aba)") && !valid(even, R"("")"),
              "pattern + length: only lengths the pattern can reach");
        auto even_min = schema(R"({"type":"string","pattern":"^(ab)*$","minLength":3})");
        check(!valid(even_min, R"("ab")") && valid(even_min, R"("abab")"), "pattern + minLength parity");
        check(throws(R"({"type":"string","pattern":"(ab"})") && throws(R"({"type":"string","pattern":"[a-"})") &&
                  throws(R"({"type":"string","pattern":"a{3,2}"})") && throws(R"({"type":"string","pattern":"*a"})") &&
                  throws(R"({"type":"string","pattern":"a**"})") && throws(R"j({"type":"string","pattern":"a)"})j") &&
                  throws(R"({"type":"string","pattern":"\\q"})") && throws(R"({"type":"string","pattern":5})"),
              "malformed patterns throw");
        check(throws(R"({"type":"string","pattern":"^[]$"})") && throws(R"({"type":"string","pattern":"^a$","maxLength":0})") &&
                  throws(R"({"type":"string","format":"date","pattern":"^x"})"),
              "unsatisfiable pattern / combinations throw");
        check(free_string_at(schema(R"({"type":"string","pattern":"(?=a)b"})"), "\"z") &&
                  free_string_at(schema(R"({"type":"string","pattern":"(a)\\1"})"), "\"z") &&
                  free_string_at(schema(R"({"type":"string","pattern":"\\bfoo"})"), "\"z") &&
                  free_string_at(schema(R"({"type":"string","pattern":"^a{5000}$"})"), "\"z"),
              "unsupported features / oversized patterns are ignored, not crashed on");
        fuzz(check, "pattern alt", pets, [](const Json& j) { return j.str == "cat" || j.str == "cats" || j.str == "dog" || j.str == "dogs"; },
             mask_states, 40);
        const auto regex_oracle = [](const std::string& re) {
            return [w = std::wregex(wide(re), std::regex::ECMAScript)](const Json& j) { return j.is_str() && std::regex_search(wide(j.str), w); };
        };
        fuzz(check, "pattern unanchored", digit_letter, regex_oracle("\\d[a-z]"), mask_states);
        fuzz(check, "pattern quantifiers", quant, regex_oracle("^a{2,}b{1,3}(?:xy)*[^0-9]$"), mask_states);
        auto mixed = schema(R"({"type":"string","pattern":"^(?:[a-c]|[ぁ-ん]){2,5}z?$","minLength":3})");
        fuzz(check, "pattern + minLength", mixed, [&](const Json& j) {
            return regex_oracle("^(?:[a-c]|[ぁ-ん]){2,5}z?$")(j) && code_points(j.str).size() >= 3;
        }, mask_states);
    }

    // --- allOf intersection and untyped bounds ---
    {
        auto s = schema(R"({"allOf":[{"type":"string","minLength":2},{"maxLength":4},{"pattern":"^a"},{"minLength":3}]})");
        check(!valid(s, R"("ab")") && valid(s, R"("abc")") && !prefix_ok(s, R"("b)") && !prefix_ok(s, R"("abcde)"),
              "allOf: string bounds intersect (tightest minLength wins)");
        auto n = schema(R"({"allOf":[{"type":"integer","minimum":0},{"maximum":10},{"minimum":5},{"exclusiveMaximum":9}]})");
        check(valid(n, "5") && valid(n, "8") && !valid(n, "4") && !prefix_ok(n, "9"), "allOf: numeric bounds intersect");
        auto a = schema(R"({"allOf":[{"type":"array","minItems":1},{"maxItems":2},{"minItems":2}]})");
        check(!prefix_ok(a, "[1]") && valid(a, "[1,2]") && !prefix_ok(a, "[1,2,"), "allOf: item counts intersect");
        auto o = schema(R"({"allOf":[{"type":"object","maxProperties":3},{"maxProperties":1}]})");
        check(valid(o, R"({"a":1})") && !prefix_ok(o, R"({"a":1,)"), "allOf: property counts intersect");
        auto f = schema(R"({"allOf":[{"type":"string","format":"date"},{"pattern":"^2024"}]})");
        check(valid(f, R"("2024-05-01")") && !prefix_ok(f, R"("2023)"), "allOf: format and pattern intersect");
        check(throws(R"({"allOf":[{"type":"string","minLength":5},{"maxLength":3}]})") &&
                  throws(R"({"allOf":[{"type":"number","minimum":5},{"maximum":3}]})"),
              "allOf: contradictory bounds throw");
        auto untyped = schema(R"({"minLength":2,"minimum":3})");
        check(!valid(untyped, R"("a")") && valid(untyped, R"("ab")") && valid(untyped, "3") && !valid(untyped, "2") &&
                  valid(untyped, "true") && valid(untyped, "[]"),
              "untyped schema: each bound applies to its own type");
        auto nullable = schema(R"({"type":["integer","null"],"minimum":0})");
        check(valid(nullable, "null") && valid(nullable, "7") && valid(nullable, "-0") && !prefix_ok(nullable, "-1"), "type array with bounds");
        auto doc = schema(R"({"type":"object","properties":{
            "name":{"type":"string","minLength":1,"maxLength":8},
            "tags":{"type":"array","items":{"type":"string","pattern":"^[a-z]+$"},"maxItems":2},
            "age":{"type":"integer","minimum":0,"maximum":150},
            "when":{"type":"string","format":"date"}},
            "required":["name","age"],"additionalProperties":false})");
        check(valid(doc, R"({"name":"Ann","tags":["x","yz"],"age":42,"when":"2024-01-02"})") &&
                  !prefix_ok(doc, R"({"name":"Ann","age":151)") && !prefix_ok(doc, R"({"tags":["X)"),
              "nested bounds in a realistic schema");
        fuzz(check, "nested document", doc, [](const Json& j) {
            if (!j.is_obj() || !j.get("name") || !j.get("age")) return false;
            const size_t n = code_points(j.get("name")->str).size();
            if (n < 1 || n > 8 || int_of(*j.get("age")) < 0 || int_of(*j.get("age")) > 150) return false;
            if (const Json* t = j.get("tags")) {
                if (t->arr.size() > 2) return false;
                for (const Json& e : t->arr) {
                    if (e.str.empty() || e.str.find_first_not_of("abcdefghijklmnopqrstuvwxyz") != std::string::npos) return false;
                }
            }
            if (const Json* w = j.get("when")) return date_ok(w->str);
            return true;
        }, mask_states, 60);
        mask_states.push_back({doc, R"({"name":"Ab)"});
        mask_states.push_back({doc, R"({"name":"Abcdefgh)"});
        mask_states.push_back({doc, R"({"age":1)"});
        mask_states.push_back({doc, R"({"when":"2024-0)"});
        mask_states.push_back({doc, R"({"tags":["ab)"});
        mask_states.push_back({doc, R"({"tags":["ab","c"])"});
    }

    // --- token masks: exact against a full vocabulary scan, and fast ---
    {
        auto vocab = TokenVocab::get(tok);
        auto wide_open = schema(R"({"type":"object","properties":{"s":{"type":"string","maxLength":1000},
            "p":{"type":"string","pattern":"x"},"q":{"type":"string","pattern":"^[a-zA-Z ]*$","minLength":5}}})");
        for (const char* pre : {R"({"s":")", R"({"s":"abc)", "{\"s\":\"\xE6\x97", R"({"s":"\u30)", R"({"s":"\ud83d)", R"({"p":"aaa)",
                                R"({"p":"x)", R"({"q":"ab)", R"({"q":"abcdef)"}) {
            mask_states.push_back({wide_open, pre});
        }
        auto num = schema(R"({"type":"number","minimum":-3.5,"maximum":12.25})");
        for (const char* pre : {"", "-", "-3", "1", "12", "12.", "12.2", "0.", "-0"}) mask_states.push_back({num, pre});
        auto mixed_union = schema(R"({"anyOf":[{"type":"string","maxLength":2},{"type":"string","pattern":"^[0-9]+$"},{"type":"string"}]})");
        mask_states.push_back({mixed_union, "\"1"});
        auto two_specs = schema(R"({"anyOf":[{"type":"string","maxLength":2},{"type":"string","pattern":"^[0-9]+$"}]})");
        mask_states.push_back({two_specs, "\"1"});
        mask_states.push_back({two_specs, "\"12"});
        auto full = schema(R"({"type":"string","maxLength":3})");
        mask_states.push_back({full, "\"abc"});
        mask_states.push_back({full, "\"\xE6\x97\xA5\xE6"});
        int exact = 0;
        double worst = 0, total = 0;
        std::string worst_at;
        for (const auto& [gr, pre] : mask_states) {
            JsonMatcher m(gr);
            if (!m.advance(pre)) {
                check(false, "mask state prefix accepted: " + pre);
                continue;
            }
            std::vector<int32_t> allowed;
            const auto t0 = std::chrono::steady_clock::now();
            json_allowed_tokens(m, *vocab, allowed);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            total += ms;
            if (ms > worst) {
                worst = ms;
                worst_at = pre;
            }
            std::set<int32_t> aset(allowed.begin(), allowed.end());
            int mismatches = 0;
            for (int32_t id = 0; id < vocab->size(); ++id) {
                const bool brute = vocab->length(id) > 0 && m.accepts(vocab->bytes(id), vocab->length(id));
                if (brute != (aset.count(id) > 0)) ++mismatches;
            }
            if (mismatches == 0 && aset.size() == allowed.size()) ++exact;
            else check(false, "mask exact at '" + pre + "' (" + std::to_string(mismatches) + " mismatches)");
        }
        std::printf("  %d mask states exact; mean %.3f ms, worst %.3f ms at '%s'\n", exact, total / static_cast<double>(mask_states.size()),
                    worst, worst_at.c_str());
        check(exact == static_cast<int>(mask_states.size()), "token masks exact at all " + std::to_string(mask_states.size()) + " bounded states");
        // ASan instrumentation alone pushes the worst mask past the bound (~30 ms); a sanitizer run should only
        // fail on sanitizer findings and wrong results.
#ifndef __SANITIZE_ADDRESS__
        check(worst < 25.0, "token mask latency bounded (worst " + std::to_string(worst) + " ms)");
#endif

        // Every token of a tokenized valid document is allowed at its step, and the mask forces the stop at the end.
        auto doc = schema(R"({"type":"object","properties":{"title":{"type":"string","minLength":3,"maxLength":40},
            "date":{"type":"string","format":"date"},"code":{"type":"string","pattern":"^[A-Z]{3}-\\d{2}$"},
            "score":{"type":"number","minimum":0,"maximum":100},"n":{"type":"integer","exclusiveMinimum":0},
            "tags":{"type":"array","items":{"type":"string"},"minItems":1,"maxItems":3}},
            "required":["title","date","code","score","n","tags"],"additionalProperties":false,"maxProperties":6})");
        for (const std::string& text : {std::string(R"({"title":"東京の天気 😀","date":"2025-11-30","code":"ABC-12","score":99.5,"n":3,"tags":["a","b"]})"),
                                       std::string("{\n  \"tags\": [\"x\"],\n  \"n\": 1,\n  \"score\": 0,\n  \"code\": \"XYZ-00\",\n  \"date\": \"2024-02-29\",\n  \"title\": \"abc\"\n}")}) {
            JsonMatcher m(doc);
            bool ok = true;
            for (int32_t id : tok.encode(text)) {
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
            check(ok && m.can_finish() && rest.empty(), "bounded document is reachable token by token: " + text.substr(0, 24));
        }
    }
}

} // namespace inkling
