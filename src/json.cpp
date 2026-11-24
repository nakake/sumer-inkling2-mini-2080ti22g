#include "inkling/json.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace inkling {

const Json* Json::get(const std::string& k) const {
    if (type != Type::Object) return nullptr;
    // Last duplicate wins, as in Python's dict.
    for (size_t i = keys.size(); i-- > 0;) {
        if (keys[i] == k) return &vals[i];
    }
    return nullptr;
}

bool Json::truthy() const {
    switch (type) {
        case Type::Null: return false;
        case Type::Bool: return b;
        case Type::Number: return num != 0.0;
        case Type::String: return !str.empty();
        case Type::Array: return !arr.empty();
        case Type::Object: return !keys.empty();
    }
    return false;
}

namespace {

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}

    Json parse() {
        Json v = value(0);
        ws();
        if (p_ != s_.size()) fail("trailing characters");
        return v;
    }

private:
    const std::string& s_;
    size_t p_ = 0;

    [[noreturn]] void fail(const std::string& what) const {
        throw std::runtime_error("JSON parse error at offset " + std::to_string(p_) + ": " + what);
    }
    void ws() {
        while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\n' || s_[p_] == '\r')) ++p_;
    }
    bool consume(const char* lit) {
        size_t n = std::strlen(lit);
        if (s_.compare(p_, n, lit) == 0) {
            p_ += n;
            return true;
        }
        return false;
    }

    Json value(int depth) {
        if (depth > 64) fail("nesting too deep");
        ws();
        if (p_ >= s_.size()) fail("unexpected end");
        Json v;
        char c = s_[p_];
        if (c == '{') {
            v.type = Json::Type::Object;
            ++p_;
            ws();
            if (p_ < s_.size() && s_[p_] == '}') {
                ++p_;
                return v;
            }
            while (true) {
                ws();
                if (p_ >= s_.size() || s_[p_] != '"') fail("expected object key");
                v.keys.push_back(string_lit());
                ws();
                if (p_ >= s_.size() || s_[p_] != ':') fail("expected ':'");
                ++p_;
                v.vals.push_back(value(depth + 1));
                ws();
                if (p_ < s_.size() && s_[p_] == ',') { ++p_; continue; }
                if (p_ < s_.size() && s_[p_] == '}') { ++p_; break; }
                fail("expected ',' or '}'");
            }
        } else if (c == '[') {
            v.type = Json::Type::Array;
            ++p_;
            ws();
            if (p_ < s_.size() && s_[p_] == ']') {
                ++p_;
                return v;
            }
            while (true) {
                v.arr.push_back(value(depth + 1));
                ws();
                if (p_ < s_.size() && s_[p_] == ',') { ++p_; continue; }
                if (p_ < s_.size() && s_[p_] == ']') { ++p_; break; }
                fail("expected ',' or ']'");
            }
        } else if (c == '"') {
            v.type = Json::Type::String;
            v.str = string_lit();
        } else if (consume("true")) {
            v.type = Json::Type::Bool;
            v.b = true;
        } else if (consume("false")) {
            v.type = Json::Type::Bool;
            v.b = false;
        } else if (consume("null")) {
            v.type = Json::Type::Null;
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            v.type = Json::Type::Number;
            v.str = number_lit();
            v.num = std::strtod(v.str.c_str(), nullptr);
            // 1e500 overflows to inf, which no JSON writer (nor python_float_repr) can echo back
            if (!std::isfinite(v.num)) fail("number out of range");
        } else {
            fail("unexpected character");
        }
        return v;
    }

    // RFC 8259 number grammar: -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
    std::string number_lit() {
        const size_t start = p_;
        auto digit = [&] { return p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9'; };
        if (s_[p_] == '-') ++p_;
        if (!digit()) fail("bad number");
        if (s_[p_] == '0') {
            ++p_;
        } else {
            while (digit()) ++p_;
        }
        if (p_ < s_.size() && s_[p_] == '.') {
            ++p_;
            if (!digit()) fail("bad number");
            while (digit()) ++p_;
        }
        if (p_ < s_.size() && (s_[p_] == 'e' || s_[p_] == 'E')) {
            ++p_;
            if (p_ < s_.size() && (s_[p_] == '+' || s_[p_] == '-')) ++p_;
            if (!digit()) fail("bad number");
            while (digit()) ++p_;
        }
        return s_.substr(start, p_ - start);
    }

    static void put_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    uint32_t hex4() {
        if (p_ + 4 > s_.size()) fail("short \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char h = s_[p_++];
            v <<= 4;
            if (h >= '0' && h <= '9') v |= static_cast<uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') v |= static_cast<uint32_t>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') v |= static_cast<uint32_t>(h - 'A' + 10);
            else fail("bad hex digit");
        }
        return v;
    }

    std::string string_lit() {
        ++p_; // opening quote
        std::string out;
        while (true) {
            if (p_ >= s_.size()) fail("unterminated string");
            char c = s_[p_++];
            if (c == '"') break;
            if (static_cast<unsigned char>(c) < 0x20) fail("unescaped control character in string");
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (p_ >= s_.size()) fail("bad escape");
            char e = s_[p_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    // Unpaired surrogates become U+FFFD: a surrogate code point must never reach put_utf8, whose
                    // output would be invalid UTF-8. A high surrogate followed by another high one retries the
                    // pairing with the second.
                    uint32_t cp = hex4();
                    while (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (!(p_ + 6 <= s_.size() && s_[p_] == '\\' && s_[p_ + 1] == 'u')) {
                            cp = 0xFFFD;
                            break;
                        }
                        p_ += 2;
                        const uint32_t lo = hex4();
                        if (lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            break;
                        }
                        put_utf8(out, 0xFFFD);
                        cp = lo;
                    }
                    if (cp >= 0xDC00 && cp <= 0xDFFF) cp = 0xFFFD;
                    put_utf8(out, cp);
                    break;
                }
                default: fail("bad escape");
            }
        }
        return out;
    }
};

// Python repr(float): shortest round-trip digits, fixed notation for 1e-4 <= |v| < 1e16, else d[.ddd]e+XX.
std::string python_float_repr(double v) {
    // The parser rejects non-finite numbers; a programmatic inf/nan would print "inf" (no 'e' to find) and
    // Python's "Infinity" is not JSON either.
    if (!std::isfinite(v)) return "null";
    if (v == 0.0) return std::signbit(v) ? "-0.0" : "0.0";
    char buf[64];
    int prec = 1;
    for (; prec <= 17; ++prec) {
        std::snprintf(buf, sizeof(buf), "%.*e", prec - 1, v);
        if (std::strtod(buf, nullptr) == v) break;
    }
    std::string s(buf);
    const bool neg = s[0] == '-';
    if (neg) s.erase(0, 1);
    const size_t epos = s.find('e');
    const int exp = std::atoi(s.c_str() + epos + 1);
    std::string digits;
    for (size_t i = 0; i < epos; ++i) {
        if (s[i] != '.') digits.push_back(s[i]);
    }
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
    std::string out;
    if (exp >= -4 && exp < 16) {
        if (exp < 0) {
            out = "0." + std::string(static_cast<size_t>(-exp - 1), '0') + digits;
        } else if (static_cast<int>(digits.size()) <= exp + 1) {
            out = digits + std::string(static_cast<size_t>(exp + 1 - static_cast<int>(digits.size())), '0') + ".0";
        } else {
            out = digits.substr(0, static_cast<size_t>(exp + 1)) + "." + digits.substr(static_cast<size_t>(exp + 1));
        }
    } else {
        out = digits.substr(0, 1);
        if (digits.size() > 1) out += "." + digits.substr(1);
        char eb[16];
        std::snprintf(eb, sizeof(eb), "e%c%02d", exp < 0 ? '-' : '+', exp < 0 ? -exp : exp);
        out += eb;
    }
    return neg ? "-" + out : out;
}

std::string dump_number(const Json& v) {
    const std::string& raw = v.str;
    if (raw.empty()) return python_float_repr(v.num); // built programmatically
    if (raw.find_first_of(".eE") != std::string::npos) return python_float_repr(v.num);
    // Python int: "-0" -> "0"
    if (raw == "-0") return "0";
    return raw;
}

void dump_into(const Json& v, bool sort_keys, std::string& out) {
    switch (v.type) {
        case Json::Type::Null: out += "null"; return;
        case Json::Type::Bool: out += v.b ? "true" : "false"; return;
        case Json::Type::Number: out += dump_number(v); return;
        case Json::Type::String: out += jstr(v.str); return;
        case Json::Type::Array:
            out.push_back('[');
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out.push_back(',');
                dump_into(v.arr[i], sort_keys, out);
            }
            out.push_back(']');
            return;
        case Json::Type::Object: {
            std::vector<size_t> order(v.keys.size());
            std::iota(order.begin(), order.end(), size_t{0});
            if (sort_keys) {
                // UTF-8 byte order is code point order; stable keeps duplicate keys in insertion order.
                std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return v.keys[a] < v.keys[b]; });
            }
            out.push_back('{');
            bool first = true;
            for (size_t i : order) {
                if (!first) out.push_back(',');
                first = false;
                out += jstr(v.keys[i]);
                out.push_back(':');
                dump_into(v.vals[i], sort_keys, out);
            }
            out.push_back('}');
            return;
        }
    }
}

} // namespace

Json parse_json(const std::string& text) { return JsonParser(text).parse(); }

size_t utf8_seq_len(const std::string& s, size_t i, bool* need_more) {
    if (need_more) *need_more = false;
    unsigned char c = static_cast<unsigned char>(s[i]);
    size_t len = 0;
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0 && c >= 0xC2) len = 2;
    else if ((c & 0xF0) == 0xE0) len = 3;
    else if ((c & 0xF8) == 0xF0 && c <= 0xF4) len = 4;
    else return 0;
    for (size_t k = 1; k < len; ++k) {
        if (i + k >= s.size()) {
            if (need_more) *need_more = true;
            return 0;
        }
        if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) return 0;
    }
    return len;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c >= 0x80) {
            size_t len = utf8_seq_len(s, i);
            if (len == 0) {
                out += "\\ufffd";
                ++i;
            } else {
                out.append(s, i, len);
                i += len;
            }
            continue;
        }
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
        ++i;
    }
    return out;
}

std::string json_dump(const Json& v, bool sort_keys) {
    std::string out;
    dump_into(v, sort_keys, out);
    return out;
}

std::string Utf8Stream::push(const std::string& bytes) {
    pending_ += bytes;
    size_t cut = pending_.size();
    // Only the last <=3 bytes can be an incomplete sequence.
    size_t start = pending_.size() > 3 ? pending_.size() - 3 : 0;
    for (size_t i = start; i < pending_.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(pending_[i]);
        if (c >= 0xC0) {
            bool need_more = false;
            utf8_seq_len(pending_, i, &need_more);
            if (need_more) {
                cut = i;
                break;
            }
        }
    }
    std::string out = pending_.substr(0, cut);
    pending_.erase(0, cut);
    return out;
}

std::string Utf8Stream::flush() {
    std::string out;
    out.swap(pending_);
    return out;
}

} // namespace inkling
