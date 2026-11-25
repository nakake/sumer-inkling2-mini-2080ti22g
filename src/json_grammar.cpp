#include "inkling/json_grammar.hpp"

#include <algorithm>
#include <climits>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string_view>

namespace inkling {

using Node = JsonGrammar::Node;
using Kind = JsonGrammar::Kind;
using StringDfa = JsonGrammar::StringDfa;
using StringSpec = JsonGrammar::StringSpec;

namespace {

using i128 = __int128;
using u128 = unsigned __int128;

constexpr int kMaxIntDigits = 18;
constexpr int kMaxFracDigits = 15;
constexpr int kMaxExpDigits = 3;

constexpr i128 pow10i(int e) {
    i128 r = 1;
    while (e-- > 0) r *= 10;
    return r;
}
// Bounded numbers are compared as integer counts of 1e-15 (kMaxFracDigits) units.
constexpr i128 kScale = pow10i(kMaxFracDigits);
constexpr i128 kMaxNumber = pow10i(kMaxIntDigits + kMaxFracDigits) - 1;
constexpr i128 kMaxInteger = (pow10i(kMaxIntDigits) - 1) * kScale;
constexpr i128 kHuge = pow10i(36); // schema bounds saturate here, far outside every representable value

i128 from_scaled(JsonGrammar::Scaled s) {
    return static_cast<i128>((static_cast<u128>(static_cast<uint64_t>(s.hi)) << 64) | s.lo);
}

JsonGrammar::Scaled to_scaled(i128 v) {
    const auto u = static_cast<u128>(v);
    return {static_cast<int64_t>(static_cast<uint64_t>(u >> 64)), static_cast<uint64_t>(u)};
}

struct ParsedNumber {
    i128 v = 0;      // truncated toward zero, in 1e-15 units
    bool exact = true;
    bool neg = false;
};

// Exact decimal reading of a JSON number literal (Json keeps the text), so 0.1 is 1e14 units, not a double.
ParsedNumber parse_scaled(const std::string& t) {
    ParsedNumber r;
    size_t i = 0;
    if (i < t.size() && t[i] == '-') {
        r.neg = true;
        ++i;
    }
    std::string digits;
    long exp = 0;
    for (; i < t.size() && t[i] >= '0' && t[i] <= '9'; ++i) digits.push_back(t[i]);
    if (i < t.size() && t[i] == '.') {
        for (++i; i < t.size() && t[i] >= '0' && t[i] <= '9'; ++i) {
            digits.push_back(t[i]);
            --exp;
        }
    }
    if (i < t.size() && (t[i] == 'e' || t[i] == 'E')) {
        ++i;
        bool eneg = false;
        if (i < t.size() && (t[i] == '+' || t[i] == '-')) eneg = t[i++] == '-';
        long e = 0;
        for (; i < t.size() && t[i] >= '0' && t[i] <= '9'; ++i) e = std::min(e * 10 + (t[i] - '0'), 100000L);
        exp += eneg ? -e : e;
    }
    const size_t nz = digits.find_first_not_of('0');
    digits = nz == std::string::npos ? std::string() : digits.substr(nz);
    if (digits.empty()) return r;
    const long k = exp + kMaxFracDigits; // value = digits * 10^k units
    if (k < 0) {
        const long keep = static_cast<long>(digits.size()) + k;
        if (keep <= 0) {
            r.exact = false;
            digits.clear();
        } else {
            if (digits.find_first_not_of('0', static_cast<size_t>(keep)) != std::string::npos) r.exact = false;
            digits.resize(static_cast<size_t>(keep));
        }
    } else {
        if (static_cast<long>(digits.size()) + k > 36) {
            r.v = r.neg ? -kHuge : kHuge;
            return r;
        }
        digits.append(static_cast<size_t>(k), '0');
    }
    if (digits.size() > 36) {
        r.v = r.neg ? -kHuge : kHuge;
        return r;
    }
    for (char ch : digits) r.v = r.v * 10 + (ch - '0');
    if (r.neg) r.v = -r.v;
    return r;
}

i128 ceil_of(const ParsedNumber& p) { return (!p.exact && !p.neg) ? p.v + 1 : p.v; }
i128 floor_of(const ParsedNumber& p) { return (!p.exact && p.neg) ? p.v - 1 : p.v; }

i128 floor_div(i128 a, i128 b) {
    i128 q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
}

// Whether state q of the spec's automaton, having produced cnt code points, can still end within the length bounds.
bool len_ok(const StringSpec& sp, int32_t q, int32_t cnt) {
    if (sp.max_len >= 0 && cnt > sp.max_len) return false;
    if (sp.reach_cap < 0) return true;
    const int32_t a = std::max(0, sp.min_len - cnt);
    const int32_t b = sp.max_len < 0 ? sp.reach_cap : std::min(sp.max_len - cnt, sp.reach_cap);
    if (a > b) return false;
    const uint64_t* row = sp.reach.data() + static_cast<size_t>(q) * static_cast<size_t>(sp.reach_words);
    for (int32_t w = a / 64; w <= b / 64; ++w) {
        uint64_t bits = row[w];
        if (w == a / 64) bits &= ~uint64_t{0} << (a % 64);
        if (w == b / 64 && b % 64 != 63) bits &= (uint64_t{1} << (b % 64 + 1)) - 1;
        if (bits) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------------------------------------------
// Regular expressions (pattern / format) -> code point DFA
// ---------------------------------------------------------------------------------------------------------------

namespace rx {

using Ranges = std::vector<std::pair<uint32_t, uint32_t>>; // sorted, disjoint, inclusive
constexpr uint32_t kMaxCp = 0x10FFFF;
constexpr int32_t kMaxDfaStates = 2048;
constexpr int32_t kMaxNfaStates = 50000;
constexpr int32_t kMaxRepeat = 1000;

// A valid regex this compiler does not implement (or one too large): the pattern is ignored, not rejected.
struct Unsupported {};

[[noreturn]] void malformed(const std::string& why) { throw JsonSchemaError("malformed pattern: " + why); }

// Sorts, merges and drops the surrogate block: JSON strings here never decode to a lone surrogate.
Ranges norm(Ranges r) {
    Ranges cut;
    for (auto [a, b] : r) {
        b = std::min(b, kMaxCp);
        if (a > b) continue;
        if (a < 0xD800 && b >= 0xD800) {
            cut.push_back({a, 0xD7FF});
            if (b > 0xDFFF) cut.push_back({0xE000, b});
        } else if (a >= 0xD800 && a <= 0xDFFF) {
            if (b > 0xDFFF) cut.push_back({0xE000, b});
        } else {
            cut.push_back({a, b});
        }
    }
    std::sort(cut.begin(), cut.end());
    Ranges out;
    for (const auto& r2 : cut) {
        if (!out.empty() && r2.first <= out.back().second + 1) out.back().second = std::max(out.back().second, r2.second);
        else out.push_back(r2);
    }
    return out;
}

Ranges complement(const Ranges& r) {
    Ranges out;
    uint32_t next = 0;
    for (auto [a, b] : r) {
        if (a > next) out.push_back({next, a - 1});
        next = b + 1;
    }
    if (next <= kMaxCp) out.push_back({next, kMaxCp});
    return norm(out);
}

Ranges one(uint32_t c) { return norm({{c, c}}); }
Ranges digit_set() { return {{'0', '9'}}; }
Ranges word_set() { return norm({{'0', '9'}, {'A', 'Z'}, {'_', '_'}, {'a', 'z'}}); }
Ranges space_set() { // ECMA-262 WhiteSpace + LineTerminator
    return norm({{0x09, 0x0D}, {0x20, 0x20}, {0xA0, 0xA0}, {0x1680, 0x1680}, {0x2000, 0x200A}, {0x2028, 0x2029},
                 {0x202F, 0x202F}, {0x205F, 0x205F}, {0x3000, 0x3000}, {0xFEFF, 0xFEFF}});
}

struct Ast {
    enum T : uint8_t { Empty, Set, Cat, Alt, Rep, Bol, Eol } t = Empty;
    Ranges set;
    std::vector<int32_t> kids;
    int32_t min = 0, max = 0; // Rep; max -1: unbounded
};

int hexval(uint32_t c) {
    if (c >= '0' && c <= '9') return static_cast<int>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<int>(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return static_cast<int>(c - 'A' + 10);
    return -1;
}

// ECMA-262 (u-mode-like) syntax subset. Capture groups are plain groups: only the language matters here.
class Parser {
public:
    Parser(const std::string& pat, std::vector<Ast>& out) : a_(out) {
        for (size_t i = 0; i < pat.size();) {
            bool need_more = false;
            const size_t n = utf8_seq_len(pat, i, &need_more);
            if (n == 0) malformed("invalid UTF-8");
            const auto b0 = static_cast<uint8_t>(pat[i]);
            uint32_t cp = n == 1 ? b0 : n == 2 ? (b0 & 0x1Fu) : n == 3 ? (b0 & 0x0Fu) : (b0 & 0x07u);
            for (size_t k = 1; k < n; ++k) cp = (cp << 6) | (static_cast<uint8_t>(pat[i + k]) & 0x3Fu);
            cps_.push_back(cp);
            i += n;
        }
    }

    int32_t parse() {
        const int32_t r = alt(0);
        if (more()) malformed("unmatched ')'");
        return r;
    }

private:
    std::vector<Ast>& a_;
    std::vector<uint32_t> cps_;
    size_t i_ = 0;

    bool more() const { return i_ < cps_.size(); }
    uint32_t peek() const { return cps_[i_]; }

    int32_t add(Ast n) {
        a_.push_back(std::move(n));
        return static_cast<int32_t>(a_.size()) - 1;
    }

    int32_t set(Ranges r) {
        Ast n;
        n.t = Ast::Set;
        n.set = norm(std::move(r));
        return add(std::move(n));
    }

    int32_t alt(int depth) {
        if (depth > 64) throw Unsupported{};
        std::vector<int32_t> k{cat(depth)};
        while (more() && peek() == '|') {
            ++i_;
            k.push_back(cat(depth));
        }
        if (k.size() == 1) return k[0];
        Ast n;
        n.t = Ast::Alt;
        n.kids = std::move(k);
        return add(std::move(n));
    }

    int32_t cat(int depth) {
        std::vector<int32_t> k;
        while (more() && peek() != '|' && peek() != ')') k.push_back(repeat(depth));
        if (k.empty()) return add(Ast{});
        if (k.size() == 1) return k[0];
        Ast n;
        n.t = Ast::Cat;
        n.kids = std::move(k);
        return add(std::move(n));
    }

    // {m}, {m,}, {m,n} at i_ (without consuming). Anything else starting with '{' is a literal brace (Annex B).
    bool brace_at(size_t i, int32_t* lo, int32_t* hi, size_t* end) const {
        if (i >= cps_.size() || cps_[i] != '{') return false;
        size_t j = i + 1;
        auto num = [&](int32_t& v) {
            const size_t s = j;
            long x = 0;
            while (j < cps_.size() && cps_[j] >= '0' && cps_[j] <= '9') x = std::min(x * 10 + static_cast<long>(cps_[j++] - '0'), 1000000L);
            v = static_cast<int32_t>(x);
            return j > s;
        };
        int32_t a = 0, b = 0;
        if (!num(a)) return false;
        b = a;
        if (j < cps_.size() && cps_[j] == ',') {
            ++j;
            if (!num(b)) b = -1;
        }
        if (j >= cps_.size() || cps_[j] != '}') return false;
        if (lo) *lo = a;
        if (hi) *hi = b;
        if (end) *end = j + 1;
        return true;
    }

    bool quantifier_at(size_t i) const {
        if (i >= cps_.size()) return false;
        const uint32_t c = cps_[i];
        return c == '*' || c == '+' || c == '?' || brace_at(i, nullptr, nullptr, nullptr);
    }

    int32_t repeat(int depth) {
        const int32_t at = atom(depth);
        if (!more()) return at;
        int32_t lo = 0, hi = 0;
        const uint32_t c = peek();
        if (c == '*') { lo = 0; hi = -1; ++i_; }
        else if (c == '+') { lo = 1; hi = -1; ++i_; }
        else if (c == '?') { lo = 0; hi = 1; ++i_; }
        else if (size_t end = 0; brace_at(i_, &lo, &hi, &end)) {
            if (hi >= 0 && hi < lo) malformed("numbers out of order in {} quantifier");
            i_ = end;
        } else {
            return at;
        }
        if (a_[static_cast<size_t>(at)].t == Ast::Bol || a_[static_cast<size_t>(at)].t == Ast::Eol) malformed("nothing to repeat");
        if (more() && peek() == '?') ++i_; // lazy: same language
        if (quantifier_at(i_)) malformed("nothing to repeat");
        if (lo > kMaxRepeat || hi > kMaxRepeat) throw Unsupported{};
        Ast n;
        n.t = Ast::Rep;
        n.kids = {at};
        n.min = lo;
        n.max = hi;
        return add(std::move(n));
    }

    int32_t atom(int depth) {
        const uint32_t c = cps_[i_++];
        switch (c) {
            case '(': {
                if (more() && peek() == '?') {
                    ++i_;
                    if (!more()) malformed("bad group");
                    const uint32_t d = cps_[i_++];
                    if (d == ':') {
                    } else if (d == '<' && more() && peek() != '=' && peek() != '!') {
                        while (more() && peek() != '>') ++i_;
                        if (!more()) malformed("bad group name");
                        ++i_;
                    } else if (d == '=' || d == '!' || d == '<') {
                        throw Unsupported{}; // lookaround
                    } else {
                        malformed("bad group");
                    }
                }
                const int32_t r = alt(depth + 1);
                if (!more() || peek() != ')') malformed("missing ')'");
                ++i_;
                return r;
            }
            case '[': return set(cls());
            case '.': return set(complement(norm({{'\n', '\n'}, {'\r', '\r'}, {0x2028, 0x2029}})));
            case '^': {
                Ast n;
                n.t = Ast::Bol;
                return add(std::move(n));
            }
            case '$': {
                Ast n;
                n.t = Ast::Eol;
                return add(std::move(n));
            }
            case '\\': return set(escape(false));
            case '*':
            case '+':
            case '?': malformed("nothing to repeat");
            case '{':
                if (brace_at(i_ - 1, nullptr, nullptr, nullptr)) malformed("nothing to repeat");
                return set(one('{'));
            default: return set(one(c));
        }
    }

    uint32_t hex_n(int n) {
        uint32_t v = 0;
        for (int k = 0; k < n; ++k) {
            if (!more() || hexval(peek()) < 0) malformed("bad hex escape");
            v = v * 16 + static_cast<uint32_t>(hexval(cps_[i_++]));
        }
        return v;
    }

    Ranges escape(bool in_class) {
        if (!more()) malformed("trailing backslash");
        const uint32_t c = cps_[i_++];
        switch (c) {
            case 'd': return digit_set();
            case 'D': return complement(digit_set());
            case 'w': return word_set();
            case 'W': return complement(word_set());
            case 's': return space_set();
            case 'S': return complement(space_set());
            case 'n': return one('\n');
            case 't': return one('\t');
            case 'r': return one('\r');
            case 'f': return one('\f');
            case 'v': return one('\v');
            case '0':
                if (more() && peek() >= '0' && peek() <= '9') throw Unsupported{}; // legacy octal
                return one(0);
            case 'x': return one(hex_n(2));
            case 'u': {
                uint32_t v = 0;
                if (more() && peek() == '{') {
                    ++i_;
                    int n = 0;
                    while (more() && peek() != '}') {
                        if (hexval(peek()) < 0 || ++n > 6) malformed("bad \\u{} escape");
                        v = v * 16 + static_cast<uint32_t>(hexval(cps_[i_++]));
                    }
                    if (!more() || n == 0 || v > kMaxCp) malformed("bad \\u{} escape");
                    ++i_;
                    return one(v);
                }
                v = hex_n(4);
                if (v >= 0xD800 && v <= 0xDBFF && i_ + 5 < cps_.size() && cps_[i_] == '\\' && cps_[i_ + 1] == 'u') {
                    const size_t save = i_;
                    i_ += 2;
                    bool ok = true;
                    uint32_t lo = 0;
                    for (int k = 0; k < 4; ++k) {
                        if (!more() || hexval(peek()) < 0) { ok = false; break; }
                        lo = lo * 16 + static_cast<uint32_t>(hexval(cps_[i_++]));
                    }
                    if (ok && lo >= 0xDC00 && lo <= 0xDFFF) return one(0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00));
                    i_ = save;
                }
                return one(v); // a lone surrogate normalizes to the empty set
            }
            case 'c':
                if (more() && ((peek() >= 'a' && peek() <= 'z') || (peek() >= 'A' && peek() <= 'Z'))) return one(cps_[i_++] % 32);
                malformed("bad \\c escape");
            case 'b':
                if (in_class) return one(8);
                throw Unsupported{}; // word boundary
            case 'B':
            case 'k':
            case 'p':
            case 'P': throw Unsupported{};
            default:
                if (c >= '1' && c <= '9') throw Unsupported{}; // backreference
                if (c < 128 && ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))) {
                    malformed(std::string("unknown escape \\") + static_cast<char>(c));
                }
                return one(c);
        }
    }

    // One class member: a single code point (*single set) or a class escape.
    Ranges class_atom(bool* single, uint32_t* cp) {
        const uint32_t c = cps_[i_++];
        Ranges r = c == '\\' ? escape(true) : one(c);
        *single = r.size() == 1 && r[0].first == r[0].second;
        *cp = *single ? r[0].first : 0;
        return r;
    }

    Ranges cls() {
        bool neg = false;
        if (more() && peek() == '^') {
            neg = true;
            ++i_;
        }
        Ranges r;
        while (true) {
            if (!more()) malformed("unterminated character class");
            if (peek() == ']') {
                ++i_;
                break;
            }
            bool s1 = false;
            uint32_t lo = 0;
            Ranges a = class_atom(&s1, &lo);
            if (more() && peek() == '-' && i_ + 1 < cps_.size() && cps_[i_ + 1] != ']') {
                ++i_;
                bool s2 = false;
                uint32_t hi = 0;
                class_atom(&s2, &hi);
                if (!s1 || !s2) malformed("class escape in a range");
                if (hi < lo) malformed("range out of order in character class");
                r.push_back({lo, hi});
            } else {
                r.insert(r.end(), a.begin(), a.end());
            }
        }
        r = norm(std::move(r));
        return neg ? complement(r) : r;
    }
};

struct Nfa {
    struct St {
        std::vector<int32_t> eps, bol, eol;
        int32_t set = -1, next = -1;
    };
    std::vector<St> st;
    std::vector<Ranges> sets;

    int32_t add() {
        if (static_cast<int32_t>(st.size()) >= kMaxNfaStates) throw Unsupported{};
        st.emplace_back();
        return static_cast<int32_t>(st.size()) - 1;
    }
    int32_t add_set(Ranges r) {
        sets.push_back(std::move(r));
        return static_cast<int32_t>(sets.size()) - 1;
    }
};

std::pair<int32_t, int32_t> emit(const std::vector<Ast>& a, int32_t i, Nfa& n) {
    const Ast& x = a[static_cast<size_t>(i)];
    switch (x.t) {
        case Ast::Empty: {
            const int32_t s = n.add();
            return {s, s};
        }
        case Ast::Set: {
            const int32_t s = n.add(), e = n.add();
            n.st[static_cast<size_t>(s)].set = n.add_set(x.set);
            n.st[static_cast<size_t>(s)].next = e;
            return {s, e};
        }
        case Ast::Bol:
        case Ast::Eol: {
            const int32_t s = n.add(), e = n.add();
            (x.t == Ast::Bol ? n.st[static_cast<size_t>(s)].bol : n.st[static_cast<size_t>(s)].eol).push_back(e);
            return {s, e};
        }
        case Ast::Cat: {
            auto [s, e] = emit(a, x.kids[0], n);
            for (size_t k = 1; k < x.kids.size(); ++k) {
                auto [s2, e2] = emit(a, x.kids[k], n);
                n.st[static_cast<size_t>(e)].eps.push_back(s2);
                e = e2;
            }
            return {s, e};
        }
        case Ast::Alt: {
            const int32_t s = n.add(), e = n.add();
            for (int32_t k : x.kids) {
                auto [ks, ke] = emit(a, k, n);
                n.st[static_cast<size_t>(s)].eps.push_back(ks);
                n.st[static_cast<size_t>(ke)].eps.push_back(e);
            }
            return {s, e};
        }
        case Ast::Rep: {
            const int32_t s = n.add();
            int32_t e = s;
            for (int32_t k = 0; k < x.min; ++k) {
                auto [ks, ke] = emit(a, x.kids[0], n);
                n.st[static_cast<size_t>(e)].eps.push_back(ks);
                e = ke;
            }
            if (x.max < 0) {
                const int32_t l = n.add();
                n.st[static_cast<size_t>(e)].eps.push_back(l);
                auto [ks, ke] = emit(a, x.kids[0], n);
                n.st[static_cast<size_t>(l)].eps.push_back(ks);
                n.st[static_cast<size_t>(ke)].eps.push_back(l);
                return {s, l};
            }
            const int32_t end = n.add();
            for (int32_t k = x.min; k < x.max; ++k) {
                n.st[static_cast<size_t>(e)].eps.push_back(end);
                auto [ks, ke] = emit(a, x.kids[0], n);
                n.st[static_cast<size_t>(e)].eps.push_back(ks);
                e = ke;
            }
            n.st[static_cast<size_t>(e)].eps.push_back(end);
            return {s, end};
        }
    }
    return {-1, -1};
}

struct RawDfa {
    std::vector<std::vector<StringDfa::Edge>> edges;
    std::vector<uint8_t> accept;
};

// Subset construction over the code point classes the NFA's sets induce. A '^' edge is only taken before any input
// (the start state's closure) and a '$' edge only when deciding acceptance, which is ECMA-262 without the m flag.
RawDfa determinize(const Nfa& n, int32_t start, int32_t fin) {
    std::vector<uint32_t> bounds{0};
    for (const Ranges& r : n.sets) {
        for (auto [a, b] : r) {
            bounds.push_back(a);
            if (b < kMaxCp) bounds.push_back(b + 1);
        }
    }
    std::sort(bounds.begin(), bounds.end());
    bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());
    const auto cls = [&](uint32_t cp) {
        return static_cast<int32_t>(std::upper_bound(bounds.begin(), bounds.end(), cp) - bounds.begin()) - 1;
    };
    std::vector<std::vector<std::pair<int32_t, int32_t>>> set_cls(n.sets.size());
    for (size_t i = 0; i < n.sets.size(); ++i) {
        for (auto [a, b] : n.sets[i]) set_cls[i].push_back({cls(a), cls(b)});
    }
    std::vector<uint32_t> mark(n.st.size(), 0);
    uint32_t stamp = 0;
    std::vector<int32_t> stack;
    // Keeps only the states that matter afterwards: ones that consume input, take a '$' edge, or finish.
    const auto closure = [&](const std::vector<int32_t>& seeds, bool bol, bool eol, bool* has_fin) {
        ++stamp;
        std::vector<int32_t> out;
        stack.assign(seeds.begin(), seeds.end());
        while (!stack.empty()) {
            const int32_t s = stack.back();
            stack.pop_back();
            if (mark[static_cast<size_t>(s)] == stamp) continue;
            mark[static_cast<size_t>(s)] = stamp;
            const Nfa::St& x = n.st[static_cast<size_t>(s)];
            if (s == fin && has_fin) *has_fin = true;
            if (x.set >= 0 || !x.eol.empty() || s == fin) out.push_back(s);
            stack.insert(stack.end(), x.eps.begin(), x.eps.end());
            if (bol) stack.insert(stack.end(), x.bol.begin(), x.bol.end());
            if (eol) stack.insert(stack.end(), x.eol.begin(), x.eol.end());
        }
        std::sort(out.begin(), out.end());
        return out;
    };
    RawDfa r;
    std::map<std::vector<int32_t>, int32_t> ids;
    std::vector<std::vector<int32_t>> sets;
    const auto intern = [&](std::vector<int32_t> key) {
        auto it = ids.find(key);
        if (it != ids.end()) return it->second;
        if (static_cast<int32_t>(sets.size()) >= kMaxDfaStates) throw Unsupported{};
        const auto id = static_cast<int32_t>(sets.size());
        ids.emplace(key, id);
        sets.push_back(std::move(key));
        return id;
    };
    // The start state is never shared: only it may still take '^' edges when accepting.
    sets.push_back(closure({start}, true, false, nullptr));
    std::vector<std::vector<int32_t>> bucket(bounds.size());
    std::vector<int32_t> touched;
    for (size_t d = 0; d < sets.size(); ++d) {
        const std::vector<int32_t> cur = sets[d];
        bool acc = false;
        closure(cur, d == 0, true, &acc);
        r.accept.push_back(acc ? 1 : 0);
        touched.clear();
        for (int32_t s : cur) {
            const Nfa::St& x = n.st[static_cast<size_t>(s)];
            if (x.set < 0) continue;
            for (auto [cf, cl] : set_cls[static_cast<size_t>(x.set)]) {
                for (int32_t c = cf; c <= cl; ++c) {
                    if (bucket[static_cast<size_t>(c)].empty()) touched.push_back(c);
                    bucket[static_cast<size_t>(c)].push_back(x.next);
                }
            }
        }
        std::sort(touched.begin(), touched.end());
        std::vector<StringDfa::Edge> edges;
        for (int32_t c : touched) {
            std::vector<int32_t>& b = bucket[static_cast<size_t>(c)];
            const int32_t to = intern(closure(b, false, false, nullptr));
            b.clear();
            const uint32_t lo = bounds[static_cast<size_t>(c)];
            const uint32_t hi = static_cast<size_t>(c) + 1 < bounds.size() ? bounds[static_cast<size_t>(c) + 1] - 1 : kMaxCp;
            if (!edges.empty() && edges.back().to == to && edges.back().hi + 1 == lo) edges.back().hi = hi;
            else edges.push_back({lo, hi, to});
        }
        r.edges.push_back(std::move(edges));
    }
    return r;
}

// Drops states that cannot reach acceptance and renumbers from the start; nullopt when nothing is accepted.
std::optional<StringDfa> finalize(const RawDfa& r) {
    const size_t n = r.accept.size();
    std::vector<std::vector<int32_t>> rev(n);
    for (size_t s = 0; s < n; ++s) {
        for (const auto& e : r.edges[s]) rev[static_cast<size_t>(e.to)].push_back(static_cast<int32_t>(s));
    }
    std::vector<uint8_t> live(n, 0);
    std::vector<int32_t> q;
    for (size_t s = 0; s < n; ++s) {
        if (r.accept[s]) {
            live[s] = 1;
            q.push_back(static_cast<int32_t>(s));
        }
    }
    while (!q.empty()) {
        const int32_t s = q.back();
        q.pop_back();
        for (int32_t p : rev[static_cast<size_t>(s)]) {
            if (!live[static_cast<size_t>(p)]) {
                live[static_cast<size_t>(p)] = 1;
                q.push_back(p);
            }
        }
    }
    if (n == 0 || !live[0]) return std::nullopt;
    std::vector<int32_t> id(n, -1), order{0};
    id[0] = 0;
    for (size_t k = 0; k < order.size(); ++k) {
        for (const auto& e : r.edges[static_cast<size_t>(order[k])]) {
            if (live[static_cast<size_t>(e.to)] && id[static_cast<size_t>(e.to)] < 0) {
                id[static_cast<size_t>(e.to)] = static_cast<int32_t>(order.size());
                order.push_back(e.to);
            }
        }
    }
    StringDfa d;
    d.first.push_back(0);
    for (int32_t old : order) {
        for (const auto& e : r.edges[static_cast<size_t>(old)]) {
            if (live[static_cast<size_t>(e.to)]) d.edges.push_back({e.lo, e.hi, id[static_cast<size_t>(e.to)]});
        }
        d.first.push_back(static_cast<uint32_t>(d.edges.size()));
        d.accept.push_back(r.accept[static_cast<size_t>(old)]);
    }
    // Complete states take every code point; total ones only ever reach complete states.
    std::vector<std::vector<int32_t>> back(order.size());
    std::vector<int32_t> stack;
    d.total.assign(order.size(), 1);
    for (size_t st = 0; st < order.size(); ++st) {
        uint64_t covered = 0;
        for (uint32_t k = d.first[st]; k < d.first[st + 1]; ++k) {
            covered += d.edges[k].hi - d.edges[k].lo + 1;
            back[static_cast<size_t>(d.edges[k].to)].push_back(static_cast<int32_t>(st));
        }
        if (covered != rx::kMaxCp + 1 - 0x800) {
            d.total[st] = 0;
            stack.push_back(static_cast<int32_t>(st));
        }
    }
    while (!stack.empty()) {
        const int32_t st = stack.back();
        stack.pop_back();
        for (int32_t p : back[static_cast<size_t>(st)]) {
            if (d.total[static_cast<size_t>(p)]) {
                d.total[static_cast<size_t>(p)] = 0;
                stack.push_back(p);
            }
        }
    }
    d.ascii.assign(order.size() * 128, -1);
    for (size_t s = 0; s < order.size(); ++s) {
        for (uint32_t k = d.first[s]; k < d.first[s + 1]; ++k) {
            const auto& e = d.edges[k];
            for (uint32_t c = e.lo; c <= std::min<uint32_t>(e.hi, 127); ++c) d.ascii[s * 128 + c] = e.to;
        }
    }
    return d;
}

// nullopt: unsupported (the caller ignores the pattern). Throws JsonSchemaError for malformed syntax or a pattern
// no string matches.
std::optional<StringDfa> compile_pattern(const std::string& pattern) {
    try {
        std::vector<Ast> ast;
        Parser p(pattern, ast);
        const int32_t root = p.parse();
        Nfa n;
        const Ranges any = complement({});
        // Unanchored search: [^]* (pattern) [^]*, with ^ / $ as assertions inside.
        const int32_t pre = n.add(), post = n.add(), fin = n.add();
        auto [bs, be] = emit(ast, root, n);
        const int32_t any_set = n.add_set(any);
        n.st[static_cast<size_t>(pre)].set = any_set;
        n.st[static_cast<size_t>(pre)].next = pre;
        n.st[static_cast<size_t>(pre)].eps.push_back(bs);
        n.st[static_cast<size_t>(be)].eps.push_back(post);
        n.st[static_cast<size_t>(post)].set = any_set;
        n.st[static_cast<size_t>(post)].next = post;
        n.st[static_cast<size_t>(post)].eps.push_back(fin);
        auto d = finalize(determinize(n, pre, fin));
        if (!d) throw JsonSchemaError("pattern matches no string: " + pattern);
        return d;
    } catch (const Unsupported&) {
        return std::nullopt;
    }
}

std::optional<StringDfa> intersect(const StringDfa& a, const StringDfa& b) {
    RawDfa r;
    std::map<std::pair<int32_t, int32_t>, int32_t> ids;
    std::vector<std::pair<int32_t, int32_t>> order{{0, 0}};
    ids[{0, 0}] = 0;
    for (size_t k = 0; k < order.size(); ++k) {
        const auto [p, q] = order[k];
        std::vector<StringDfa::Edge> edges;
        uint32_t i = a.first[static_cast<size_t>(p)], j = b.first[static_cast<size_t>(q)];
        const uint32_t ie = a.first[static_cast<size_t>(p) + 1], je = b.first[static_cast<size_t>(q) + 1];
        while (i < ie && j < je) {
            const auto& ea = a.edges[i];
            const auto& eb = b.edges[j];
            const uint32_t lo = std::max(ea.lo, eb.lo), hi = std::min(ea.hi, eb.hi);
            if (lo <= hi) {
                auto [it, fresh] = ids.try_emplace({ea.to, eb.to}, static_cast<int32_t>(order.size()));
                if (fresh) {
                    if (static_cast<int32_t>(order.size()) >= kMaxDfaStates) throw Unsupported{};
                    order.push_back({ea.to, eb.to});
                }
                edges.push_back({lo, hi, it->second});
            }
            if (ea.hi < eb.hi) ++i;
            else ++j;
        }
        r.edges.push_back(std::move(edges));
        r.accept.push_back(a.accept[static_cast<size_t>(p)] && b.accept[static_cast<size_t>(q)]);
    }
    return finalize(r);
}

// Practical, strict subsets of the RFC grammars (no leap-year or leap-second rules).
const char* format_pattern(const std::string& f) {
#define INKLING_DATE R"(\d{4}-(?:(?:0[13578]|1[02])-(?:0[1-9]|[12]\d|3[01])|(?:0[469]|11)-(?:0[1-9]|[12]\d|30)|02-(?:0[1-9]|[12]\d)))"
#define INKLING_TIME R"((?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d(?:\.\d+)?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d))"
    static const std::map<std::string, const char*> formats = {
        {"date", "^" INKLING_DATE "$"},
        {"time", "^" INKLING_TIME "$"},
        {"date-time", "^" INKLING_DATE "T" INKLING_TIME "$"},
        {"uuid", R"(^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$)"},
        {"email", R"(^[A-Za-z0-9!#$%&'*+/=?^_{|}~-]+(?:\.[A-Za-z0-9!#$%&'*+/=?^_{|}~-]+)*@(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+[A-Za-z]{2,}$)"},
        {"ipv4", R"(^(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)$)"},
        {"uri", R"(^[A-Za-z][A-Za-z0-9+.\-]*://[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+$)"},
    };
#undef INKLING_DATE
#undef INKLING_TIME
    auto it = formats.find(f);
    return it == formats.end() ? nullptr : it->second;
}

} // namespace rx

// With a dfa and length bounds, a state's reachable completion lengths are bits of a row. Rows stop at
// min_len + states (or max_len): any longer accepted path repeats a state, so removing cycles (each at most `states`
// long) walks it down into [min_len, min_len + states] without leaving the window. The test is therefore exact.
void build_reach(StringSpec& sp) {
    const int32_t n = sp.dfa.states();
    long cap = static_cast<long>(sp.min_len) + n;
    if (sp.max_len >= 0) cap = std::min<long>(cap, sp.max_len);
    if (static_cast<long>(n) * (cap + 1) > (64L << 20)) {
        throw JsonSchemaError("pattern / format combined with minLength / maxLength is too large to compile");
    }
    sp.reach_cap = static_cast<int32_t>(cap);
    sp.reach_words = static_cast<int32_t>((cap + 1 + 63) / 64);
    sp.reach.assign(static_cast<size_t>(n) * static_cast<size_t>(sp.reach_words), 0);
    const auto bit = [&](int32_t s, long l) -> bool {
        return (sp.reach[static_cast<size_t>(s) * static_cast<size_t>(sp.reach_words) + static_cast<size_t>(l / 64)] >> (l % 64)) & 1;
    };
    for (int32_t s = 0; s < n; ++s) {
        if (sp.dfa.accept[static_cast<size_t>(s)]) sp.reach[static_cast<size_t>(s) * static_cast<size_t>(sp.reach_words)] |= 1;
    }
    // Shortest distance to acceptance per state (breadth-first over reversed edges).
    std::vector<int32_t> dist(static_cast<size_t>(n), -1);
    std::vector<std::vector<int32_t>> back(static_cast<size_t>(n));
    std::vector<int32_t> queue;
    for (int32_t s = 0; s < n; ++s) {
        for (uint32_t k = sp.dfa.first[static_cast<size_t>(s)]; k < sp.dfa.first[static_cast<size_t>(s) + 1]; ++k) {
            back[static_cast<size_t>(sp.dfa.edges[k].to)].push_back(s);
        }
        if (sp.dfa.accept[static_cast<size_t>(s)]) {
            dist[static_cast<size_t>(s)] = 0;
            queue.push_back(s);
        }
    }
    for (size_t k = 0; k < queue.size(); ++k) {
        for (int32_t p : back[static_cast<size_t>(queue[k])]) {
            if (dist[static_cast<size_t>(p)] < 0) {
                dist[static_cast<size_t>(p)] = dist[static_cast<size_t>(queue[k])] + 1;
                queue.push_back(p);
            }
        }
    }
    sp.max_minrem = *std::max_element(dist.begin(), dist.end());
    for (long l = 1; l <= cap; ++l) {
        for (int32_t s = 0; s < n; ++s) {
            for (uint32_t k = sp.dfa.first[static_cast<size_t>(s)]; k < sp.dfa.first[static_cast<size_t>(s) + 1]; ++k) {
                if (bit(sp.dfa.edges[k].to, l - 1)) {
                    sp.reach[static_cast<size_t>(s) * static_cast<size_t>(sp.reach_words) + static_cast<size_t>(l / 64)] |= uint64_t{1} << (l % 64);
                    break;
                }
            }
        }
    }
}

const char* const kBoundKeywords[] = {"minLength", "maxLength", "pattern", "format", "minItems", "maxItems",
                                      "minProperties", "maxProperties", "minimum", "maximum", "exclusiveMinimum",
                                      "exclusiveMaximum"};

bool is_bound_keyword(const std::string& k) {
    for (const char* b : kBoundKeywords) {
        if (k == b) return true;
    }
    return false;
}

} // namespace

JsonGrammar::JsonGrammar() {
    nodes_.resize(7);
    nodes_[kAny].kind = Kind::Union;
    nodes_[kAny].alts = {kAnyObject, kAnyArray, kString, kNumber, kBool, kNull};
    nodes_[kAnyObject].kind = Kind::Object;
    nodes_[kAnyObject].additional = kAny;
    nodes_[kAnyArray].kind = Kind::Array;
    nodes_[kAnyArray].items = kAny;
    nodes_[kString].kind = Kind::String;
    nodes_[kNumber].kind = Kind::Number;
    nodes_[kBool].kind = Kind::Literal;
    nodes_[kBool].literals = {"false", "true"};
    nodes_[kNull].kind = Kind::Literal;
    nodes_[kNull].literals = {"null"};
}

std::shared_ptr<const JsonGrammar> JsonGrammar::any_object() {
    auto g = std::shared_ptr<JsonGrammar>(new JsonGrammar());
    g->root_ = kAnyObject;
    return g;
}

class SchemaCompiler {
public:
    SchemaCompiler(JsonGrammar& g, const Json& root) : g_(g), root_(root) {}

    int32_t compile(const Json& s, int depth) {
        if (depth > 64) throw JsonSchemaError("schema nesting too deep");
        if (s.is_bool()) {
            if (s.b) return JsonGrammar::kAny;
            throw JsonSchemaError("schema `false` accepts no value");
        }
        if (!s.is_obj()) throw JsonSchemaError("a schema must be an object or a boolean");
        if (const Json* r = s.get("$ref")) {
            if (!r->is_str()) throw JsonSchemaError("$ref must be a string");
            auto it = refs_.find(r->str);
            if (it != refs_.end()) return it->second;
            const Json* target = resolve(r->str);
            // Placeholder first so recursive references resolve to this node.
            const int32_t idx = add(Node{});
            refs_[r->str] = idx;
            const int32_t body = compile(*target, depth + 1);
            g_.nodes_[idx].kind = Kind::Union;
            g_.nodes_[idx].alts = {body};
            return idx;
        }
        if (const Json* c = s.get("const")) return literal_node({*c});
        if (const Json* e = s.get("enum")) {
            if (!e->is_arr() || e->arr.empty()) throw JsonSchemaError("enum must be a non-empty array");
            return literal_node(e->arr);
        }
        for (const char* key : {"anyOf", "oneOf"}) {
            if (const Json* a = s.get(key)) {
                if (!a->is_arr() || a->arr.empty()) throw JsonSchemaError(std::string(key) + " must be a non-empty array");
                Node u;
                u.kind = Kind::Union;
                for (const Json& sub : a->arr) u.alts.push_back(compile(sub, depth + 1));
                return add(std::move(u));
            }
        }
        if (const Json* a = s.get("allOf")) {
            if (!a->is_arr() || a->arr.empty()) throw JsonSchemaError("allOf must be a non-empty array");
            return compile(merge_all_of(s), depth + 1);
        }
        const Json* type = s.get("type");
        if (!type) {
            if (s.get("properties") || s.get("required") || s.get("additionalProperties")) return typed(s, "object", depth);
            if (s.get("items")) return typed(s, "array", depth);
            bool bounded = false;
            for (const char* k : kBoundKeywords) bounded = bounded || !values(s, k).empty();
            if (!bounded) return JsonGrammar::kAny;
            // Each bound keyword constrains only its own type; every other type stays acceptable.
            Node u;
            u.kind = Kind::Union;
            for (const char* t : {"object", "array", "string", "number", "boolean", "null"}) u.alts.push_back(typed(s, t, depth));
            return add(std::move(u));
        }
        if (type->is_str()) return typed(s, type->str, depth);
        if (type->is_arr() && !type->arr.empty()) {
            Node u;
            u.kind = Kind::Union;
            for (const Json& t : type->arr) {
                if (!t.is_str()) throw JsonSchemaError("type entries must be strings");
                u.alts.push_back(typed(s, t.str, depth));
            }
            if (u.alts.size() == 1) return u.alts[0];
            return add(std::move(u));
        }
        throw JsonSchemaError("type must be a string or a non-empty array of strings");
    }

private:
    JsonGrammar& g_;
    const Json& root_;
    std::map<std::string, int32_t> refs_;
    std::vector<std::unique_ptr<Json>> merged_; // allOf results stay alive for compile()'s references
    // Bound keywords of a merged allOf schema: every occurrence, so they intersect instead of first-wins.
    std::map<const Json*, std::map<std::string, std::vector<const Json*>>> merged_bounds_;

    int32_t add(Node n) {
        g_.nodes_.push_back(std::move(n));
        return static_cast<int32_t>(g_.nodes_.size()) - 1;
    }

    std::vector<const Json*> values(const Json& s, const std::string& kw) const {
        auto it = merged_bounds_.find(&s);
        if (it != merged_bounds_.end()) {
            auto k = it->second.find(kw);
            return k == it->second.end() ? std::vector<const Json*>{} : k->second;
        }
        if (const Json* v = s.get(kw)) return {v};
        return {};
    }

    int32_t literal_node(const std::vector<Json>& values) {
        Node n;
        n.kind = Kind::Literal;
        for (const Json& v : values) n.literals.push_back(json_dump(v));
        std::sort(n.literals.begin(), n.literals.end());
        n.literals.erase(std::unique(n.literals.begin(), n.literals.end()), n.literals.end());
        return add(std::move(n));
    }

    const Json* resolve(const std::string& ref) {
        if (ref == "#") return &root_;
        if (ref.rfind("#/", 0) != 0) throw JsonSchemaError("only local $ref (#/...) is supported: " + ref);
        const Json* cur = &root_;
        size_t p = 2;
        while (p <= ref.size()) {
            size_t q = ref.find('/', p);
            if (q == std::string::npos) q = ref.size();
            std::string part;
            for (size_t i = p; i < q; ++i) {
                if (ref[i] == '~' && i + 1 < q && (ref[i + 1] == '0' || ref[i + 1] == '1')) {
                    part.push_back(ref[i + 1] == '0' ? '~' : '/');
                    ++i;
                } else {
                    part.push_back(ref[i]);
                }
            }
            if (cur->is_obj()) {
                cur = cur->get(part);
            } else if (cur->is_arr()) {
                char* end = nullptr;
                const unsigned long k = std::strtoul(part.c_str(), &end, 10);
                cur = (end != part.c_str() && *end == '\0' && k < cur->arr.size()) ? &cur->arr[k] : nullptr;
            } else {
                cur = nullptr;
            }
            if (!cur) throw JsonSchemaError("unresolvable $ref: " + ref);
            p = q + 1;
        }
        return cur;
    }

    // Flattens s and everything its allOf reaches (nested allOf, $ref chains) into one schema: properties and
    // required are unioned, additionalProperties takes the most restrictive value, bound keywords (minLength,
    // pattern, minimum, ...) all apply, other keywords first wins.
    const Json& merge_all_of(const Json& s) {
        auto out = std::make_unique<Json>();
        out->type = Json::Type::Object;
        Json props;
        props.type = Json::Type::Object;
        Json req;
        req.type = Json::Type::Array;
        bool no_additional = false, any_additional = false;
        std::vector<const Json*> additional_schemas;
        std::map<std::string, std::vector<const Json*>> bounds;
        std::set<const Json*> seen;
        std::function<void(const Json&, int)> absorb = [&](const Json& sub, int depth) {
            if (depth > 64) throw JsonSchemaError("allOf / $ref nesting too deep");
            if (!sub.is_obj()) throw JsonSchemaError("allOf entries must be objects");
            // A schema reached twice (shared $ref, or an allOf cycle) adds nothing new the second time.
            if (!seen.insert(&sub).second) return;
            for (size_t i = 0; i < sub.keys.size(); ++i) {
                const std::string& k = sub.keys[i];
                const Json& v = sub.vals[i];
                if (k == "allOf" || k == "$ref") continue;
                if (k == "properties" && v.is_obj()) {
                    for (size_t j = 0; j < v.keys.size(); ++j) {
                        props.keys.push_back(v.keys[j]);
                        props.vals.push_back(v.vals[j]);
                    }
                } else if (k == "required" && v.is_arr()) {
                    for (const Json& r : v.arr) req.arr.push_back(r);
                } else if (k == "additionalProperties") {
                    if (v.is_bool()) (v.b ? any_additional : no_additional) = true;
                    else additional_schemas.push_back(&v);
                } else if (is_bound_keyword(k)) {
                    bounds[k].push_back(&v);
                } else if (!out->get(k)) {
                    out->keys.push_back(k);
                    out->vals.push_back(v);
                }
            }
            if (const Json* r = sub.get("$ref")) {
                if (!r->is_str()) throw JsonSchemaError("$ref must be a string");
                absorb(*resolve(r->str), depth + 1);
            }
            if (const Json* a = sub.get("allOf")) {
                if (!a->is_arr() || a->arr.empty()) throw JsonSchemaError("allOf must be a non-empty array");
                for (const Json& e : a->arr) absorb(e, depth + 1);
            }
        };
        absorb(s, 0);
        if (!props.keys.empty()) {
            out->keys.push_back("properties");
            out->vals.push_back(props);
        }
        if (!req.arr.empty()) {
            out->keys.push_back("required");
            out->vals.push_back(req);
        }
        Json additional;
        if (no_additional) {
            additional.type = Json::Type::Bool;
            additional.b = false;
        } else if (additional_schemas.size() == 1) {
            additional = *additional_schemas[0];
        } else if (additional_schemas.size() > 1) {
            additional.type = Json::Type::Object;
            Json all;
            all.type = Json::Type::Array;
            for (const Json* a : additional_schemas) all.arr.push_back(*a);
            additional.keys.push_back("allOf");
            additional.vals.push_back(std::move(all));
        } else if (any_additional) {
            additional.type = Json::Type::Bool;
            additional.b = true;
        }
        if (!additional.is_null()) {
            out->keys.push_back("additionalProperties");
            out->vals.push_back(std::move(additional));
        }
        merged_bounds_[out.get()] = std::move(bounds);
        merged_.push_back(std::move(out));
        return *merged_.back();
    }

    // Non-negative integer keyword (minLength, maxItems, ...); with several (allOf) the tightest wins. -1: absent.
    int32_t count_keyword(const Json& s, const char* kw, bool lower) const {
        int32_t out = -1;
        for (const Json* v : values(s, kw)) {
            if (!v->is_num()) throw JsonSchemaError(std::string(kw) + " must be a non-negative integer");
            const ParsedNumber p = parse_scaled(v->str);
            if (!p.exact || p.v < 0 || p.v % kScale != 0) throw JsonSchemaError(std::string(kw) + " must be a non-negative integer");
            const auto c = static_cast<int32_t>(std::min<i128>(p.v / kScale, INT32_MAX));
            out = out < 0 ? c : (lower ? std::max(out, c) : std::min(out, c));
        }
        return out;
    }

    void count_bounds(const Json& s, const char* min_kw, const char* max_kw, Node& n) const {
        const int32_t lo = count_keyword(s, min_kw, true), hi = count_keyword(s, max_kw, false);
        n.min_count = std::max(lo, 0);
        n.max_count = hi;
        if (hi >= 0 && n.min_count > hi) throw JsonSchemaError(std::string(min_kw) + " exceeds " + max_kw);
    }

    void number_bounds(const Json& s, bool integer, Node& n) const {
        i128 lo = -kHuge, hi = kHuge;
        bool any = false;
        const auto each = [&](const char* kw, const std::function<void(const ParsedNumber&)>& f) {
            for (const Json* v : values(s, kw)) {
                if (!v->is_num()) throw JsonSchemaError(std::string(kw) + " must be a number");
                f(parse_scaled(v->str));
                any = true;
            }
        };
        // Bounds between two representable values round inward; an exact exclusive bound moves one unit.
        each("minimum", [&](const ParsedNumber& p) { lo = std::max(lo, ceil_of(p)); });
        each("exclusiveMinimum", [&](const ParsedNumber& p) { lo = std::max(lo, p.exact ? p.v + 1 : ceil_of(p)); });
        each("maximum", [&](const ParsedNumber& p) { hi = std::min(hi, floor_of(p)); });
        each("exclusiveMaximum", [&](const ParsedNumber& p) { hi = std::min(hi, p.exact ? p.v - 1 : floor_of(p)); });
        if (!any) return;
        if (integer) {
            lo = -floor_div(-lo, kScale) * kScale;
            hi = floor_div(hi, kScale) * kScale;
        }
        const i128 cap = integer ? kMaxInteger : kMaxNumber;
        lo = std::max(lo, -cap);
        hi = std::min(hi, cap);
        if (lo > hi) throw JsonSchemaError("minimum / maximum leave no representable value");
        n.bounded = true;
        n.num_lo = to_scaled(lo);
        n.num_hi = to_scaled(hi);
    }

    int32_t string_node(const Json& s) {
        StringSpec sp;
        sp.min_len = std::max(count_keyword(s, "minLength", true), 0);
        sp.max_len = count_keyword(s, "maxLength", false);
        if (sp.max_len >= 0 && sp.min_len > sp.max_len) throw JsonSchemaError("minLength exceeds maxLength");
        std::optional<StringDfa> dfa;
        const auto meet = [&](std::optional<StringDfa> d, const std::string& what) {
            if (!d) return;
            if (dfa) {
                std::optional<StringDfa> both;
                try {
                    both = rx::intersect(*dfa, *d);
                } catch (const rx::Unsupported&) {
                    return; // too large together: keep the earlier constraint only
                }
                if (!both) throw JsonSchemaError("format / pattern constraints match no common string (" + what + ")");
                dfa = std::move(both);
            } else {
                dfa = std::move(d);
            }
        };
        for (const Json* f : values(s, "format")) {
            if (!f->is_str()) throw JsonSchemaError("format must be a string");
            if (const char* re = rx::format_pattern(f->str)) meet(rx::compile_pattern(re), f->str);
        }
        for (const Json* p : values(s, "pattern")) {
            if (!p->is_str()) throw JsonSchemaError("pattern must be a string");
            meet(rx::compile_pattern(p->str), p->str);
        }
        if (sp.min_len == 0 && sp.max_len < 0 && !dfa) return JsonGrammar::kString;
        if (dfa) {
            sp.any_text = false;
            sp.dfa = std::move(*dfa);
            if (sp.min_len > 0 || sp.max_len >= 0) build_reach(sp);
        }
        if (!len_ok(sp, 0, 0)) throw JsonSchemaError("minLength / maxLength leave no string matching the pattern / format");
        g_.strings_.push_back(std::move(sp));
        Node n;
        n.kind = Kind::String;
        n.str = static_cast<int32_t>(g_.strings_.size()) - 1;
        return add(std::move(n));
    }

    int32_t typed(const Json& s, const std::string& t, int depth) {
        if (t == "string") return string_node(s);
        if (t == "boolean") return JsonGrammar::kBool;
        if (t == "null") return JsonGrammar::kNull;
        if (t == "number" || t == "integer") {
            Node n;
            n.kind = t == "integer" ? Kind::Integer : Kind::Number;
            number_bounds(s, t == "integer", n);
            if (t == "number" && !n.bounded) return JsonGrammar::kNumber;
            return add(std::move(n));
        }
        if (t == "array") {
            Node n;
            n.kind = Kind::Array;
            count_bounds(s, "minItems", "maxItems", n);
            const Json* items = s.get("items");
            n.items = items ? compile(*items, depth + 1) : JsonGrammar::kAny;
            return add(std::move(n));
        }
        if (t == "object") return object_node(s, depth);
        throw JsonSchemaError("unsupported type: " + t);
    }

    int32_t object_node(const Json& s, int depth) {
        std::vector<std::pair<std::string, int32_t>> props; // (quoted key, node)
        std::vector<std::string> names;
        if (const Json* p = s.get("properties")) {
            if (!p->is_obj()) throw JsonSchemaError("properties must be an object");
            for (size_t i = 0; i < p->keys.size(); ++i) {
                if (std::find(names.begin(), names.end(), p->keys[i]) != names.end()) continue;
                names.push_back(p->keys[i]);
                props.emplace_back(jstr(p->keys[i]), compile(p->vals[i], depth + 1));
            }
        }
        int32_t additional = JsonGrammar::kAny;
        if (const Json* a = s.get("additionalProperties")) {
            if (a->is_bool()) additional = a->b ? JsonGrammar::kAny : -1;
            else additional = compile(*a, depth + 1);
        }
        std::vector<std::string> required;
        if (const Json* r = s.get("required")) {
            if (!r->is_arr()) throw JsonSchemaError("required must be an array");
            for (const Json& k : r->arr) {
                if (!k.is_str()) throw JsonSchemaError("required entries must be strings");
                required.push_back(k.str);
                // A required key without a declared schema takes the additionalProperties schema.
                if (std::find(names.begin(), names.end(), k.str) == names.end()) {
                    names.push_back(k.str);
                    props.emplace_back(jstr(k.str), additional >= 0 ? additional : JsonGrammar::kAny);
                }
            }
        }
        if (props.size() > 64) throw JsonSchemaError("objects with more than 64 properties are not supported");
        std::sort(props.begin(), props.end());
        Node n;
        n.kind = Kind::Object;
        n.additional = additional;
        for (size_t i = 0; i < props.size(); ++i) {
            n.qkeys.push_back(props[i].first);
            n.prop_nodes.push_back(props[i].second);
            for (const std::string& r : required) {
                if (jstr(r) == props[i].first) n.required |= uint64_t{1} << i;
            }
        }
        count_bounds(s, "minProperties", "maxProperties", n);
        const int required_count = __builtin_popcountll(n.required);
        if (n.max_count >= 0 && required_count > n.max_count) throw JsonSchemaError("more required properties than maxProperties");
        if (additional < 0 && n.min_count > static_cast<int32_t>(n.qkeys.size())) {
            throw JsonSchemaError("minProperties exceeds the properties additionalProperties:false allows");
        }
        return add(std::move(n));
    }
};

std::shared_ptr<const JsonGrammar> JsonGrammar::from_schema(const Json& schema) {
    auto g = std::shared_ptr<JsonGrammar>(new JsonGrammar());
    SchemaCompiler c(*g, schema);
    g->root_ = c.compile(schema, 0);
    // Union edges ($ref placeholders, anyOf / oneOf, type arrays) consume no input, so a cycle made only of them
    // ({"$ref":"#"}, A -> B -> A) is recursion that never reaches a value: the matcher would accept nothing there.
    // Recursion through an object property or array items is fine.
    const auto& nodes = g->nodes_;
    std::vector<uint8_t> state(nodes.size(), 0); // 0 unvisited, 1 on the DFS path, 2 done
    std::function<void(int32_t)> visit = [&](int32_t i) {
        const auto u = static_cast<size_t>(i);
        if (state[u] == 2) return;
        if (state[u] == 1) throw JsonSchemaError("schema recursion that never reaches an object or array (unguarded $ref cycle)");
        state[u] = 1;
        if (nodes[u].kind == Kind::Union) {
            for (int32_t a : nodes[u].alts) visit(a);
        }
        state[u] = 2;
    };
    for (size_t i = 0; i < nodes.size(); ++i) visit(static_cast<int32_t>(i));
    return g;
}

// ---------------------------------------------------------------------------------------------------------------
// Matcher
// ---------------------------------------------------------------------------------------------------------------

namespace {

enum class FK : uint8_t { Root, Value, Object, Array, String, CString, Number, Literal };

// Object sub-states
constexpr uint8_t kOBeforeKeyOrEnd = 0, kOKey = 1, kOAfterKey = 2, kOAfterValue = 3, kOBeforeKey = 4;
// Array sub-states
constexpr uint8_t kABeforeValueOrEnd = 0, kAAfterValue = 1, kABeforeValue = 2;
// Number sub-states (complete: Zero, Int, Frac, Exp)
constexpr uint8_t kNSign = 0, kNZero = 1, kNInt = 2, kNDot = 3, kNFrac = 4, kNE = 5, kNESign = 6, kNExp = 7;
// Constrained string sub-states: between code points, inside a UTF-8 sequence, after '\\', inside \uXXXX, and the
// low half of a surrogate pair (expecting '\\', 'u', then hex).
constexpr uint8_t kCPlain = 0, kCUtf8 = 1, kCEsc = 2, kCHex = 3, kCPairBs = 4, kCPairU = 5, kCPairHex = 6;

constexpr int kMaxDepth = 48;
constexpr int kMaxThreads = 16;
constexpr int kMaxWs = 40;        // consecutive whitespace bytes between tokens (pretty-printing needs some)

// Plain data, compared with memcmp: the explicit flag byte keeps every byte defined. Kept at 32 bytes because whole
// stacks are copied per byte and per thread; kinds reuse fields as noted.
struct Frame {
    FK kind;
    uint8_t sub;
    uint8_t aux;  // String / key: 0 plain, 1 after '\\', 2..5 hex digits left + 1. Number: digit count.
                  // CString: UTF-8 continuation bytes / hex digits left.
    uint8_t flag; // Number: negative
    int32_t node;
    int32_t lo, hi; // Literal: candidate range sharing the consumed prefix. Object: key candidate range packed in lo
                    // (lo | hi << 16), keys closed in hi. Array: items started in lo. CString: DFA state in lo, code
                    // points in hi. Bounded number: fraction digits' value, low / high 32 bits.
    int32_t pos;    // Literal / key: bytes consumed. CString: bits of the partial code point / \u value.
    int32_t prop;   // Object: property of the key just closed (-1: additional). CString: UTF-8 sequence length, or
                    // the high surrogate of a pair.
    uint64_t seen;  // Object: properties present. Bounded number: integer digits' value.
};
static_assert(sizeof(Frame) == 32, "Frame must stay padding-free");

uint64_t frac_of(const Frame& f) { return static_cast<uint64_t>(static_cast<uint32_t>(f.lo)) | (static_cast<uint64_t>(static_cast<uint32_t>(f.hi)) << 32); }
void set_frac(Frame& f, uint64_t v) {
    f.lo = static_cast<int32_t>(static_cast<uint32_t>(v));
    f.hi = static_cast<int32_t>(static_cast<uint32_t>(v >> 32));
}
int32_t key_lo(const Frame& f) { return f.lo & 0xFFFF; }
int32_t key_hi(const Frame& f) { return f.lo >> 16; }
void set_key_range(Frame& f, int32_t lo, int32_t hi) { f.lo = lo | (hi << 16); }

struct Stack {
    int16_t depth;
    uint16_t ws;
    Frame f[kMaxDepth];
};

void copy_stack(Stack& dst, const Stack& src) {
    dst.depth = src.depth;
    dst.ws = src.ws;
    std::memcpy(dst.f, src.f, sizeof(Frame) * static_cast<size_t>(src.depth));
}

bool same_stack(const Stack& a, const Stack& b) {
    return a.depth == b.depth && a.ws == b.ws && std::memcmp(a.f, b.f, sizeof(Frame) * static_cast<size_t>(a.depth)) == 0;
}

Frame make_frame(FK kind, int32_t node) {
    Frame f;
    std::memset(&f, 0, sizeof(f));
    f.kind = kind;
    f.node = node;
    f.prop = -1;
    return f;
}

struct ThreadSet {
    std::vector<Stack> s;
    int n = 0;
    ThreadSet() : s(kMaxThreads) {}
};

bool is_ws(uint8_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
bool is_digit(uint8_t c) { return c >= '0' && c <= '9'; }
bool is_hex(uint8_t c) { return is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }

// Narrows [lo, hi) of sorted strings sharing a pos-byte prefix to those whose byte at pos is c.
void narrow(const std::vector<std::string>& v, int32_t& lo, int32_t& hi, int32_t pos, uint8_t c) {
    auto key = [&](int32_t i) -> int { return static_cast<int32_t>(v[i].size()) > pos ? static_cast<uint8_t>(v[i][pos]) : -1; };
    int32_t a = lo, b = hi;
    while (a < b) { // lower bound
        int32_t m = (a + b) / 2;
        if (key(m) < c) a = m + 1; else b = m;
    }
    int32_t e = a, f = hi;
    while (e < f) { // upper bound
        int32_t m = (e + f) / 2;
        if (key(m) <= c) e = m + 1; else f = m;
    }
    lo = a;
    hi = e;
}

constexpr i128 kPow10[] = {pow10i(0),  pow10i(1),  pow10i(2),  pow10i(3),  pow10i(4),  pow10i(5),  pow10i(6),
                           pow10i(7),  pow10i(8),  pow10i(9),  pow10i(10), pow10i(11), pow10i(12), pow10i(13),
                           pow10i(14), pow10i(15), pow10i(16), pow10i(17), pow10i(18)};

// The Frame fields a constrained string uses, small enough to copy per trie node.
struct CStr {
    int32_t lo, hi, pos, prop;
    uint8_t sub, aux;
    explicit CStr(const Frame& f) : lo(f.lo), hi(f.hi), pos(f.pos), prop(f.prop), sub(f.sub), aux(f.aux) {}
};

// Code points the constrained string's pending character (UTF-8 sequence or escape) can still turn into.
struct CpRange {
    uint32_t lo, hi;
};

template <class S>
int pending_ranges(const S& f, CpRange out[3]) {
    const auto pair_range = [](uint32_t h1, uint32_t h2) {
        return CpRange{0x10000 + ((h1 - 0xD800) << 10), 0x10000 + ((h2 - 0xD800) << 10) + 0x3FF};
    };
    const auto pos = static_cast<uint32_t>(f.pos);
    switch (f.sub) {
        case kCUtf8: {
            static constexpr uint32_t kMin[5] = {0, 0, 0x80, 0x800, 0x10000};
            static constexpr uint32_t kMax[5] = {0, 0, 0x7FF, 0xFFFF, 0x10FFFF};
            const uint32_t shift = 6u * f.aux;
            const uint32_t lo = std::max(pos << shift, kMin[f.prop]);
            const uint32_t hi = std::min((pos << shift) + ((1u << shift) - 1), kMax[f.prop]);
            if (lo > hi) return 0;
            return (out[0] = {lo, hi}, 1);
        }
        case kCEsc: return (out[0] = {0, rx::kMaxCp}, 1);
        case kCHex: {
            const uint32_t shift = 4u * f.aux;
            const uint32_t lo = pos << shift, hi = lo + ((1u << shift) - 1);
            int n = 0;
            if (lo <= 0xD7FF) out[n++] = {lo, std::min(hi, 0xD7FFu)};
            if (hi >= 0xD800 && lo <= 0xDBFF) out[n++] = pair_range(std::max(lo, 0xD800u), std::min(hi, 0xDBFFu));
            if (hi >= 0xE000) out[n++] = {std::max(lo, 0xE000u), hi};
            return n;
        }
        case kCPairBs:
        case kCPairU: {
            const auto h = static_cast<uint32_t>(f.prop);
            return (out[0] = pair_range(h, h), 1);
        }
        case kCPairHex: {
            const uint32_t shift = 4u * f.aux;
            const uint32_t lo = std::max(pos << shift, 0xDC00u), hi = std::min((pos << shift) + ((1u << shift) - 1), 0xDFFFu);
            if (lo > hi) return 0;
            const uint32_t base = 0x10000 + ((static_cast<uint32_t>(f.prop) - 0xD800) << 10);
            return (out[0] = {base + lo - 0xDC00, base + hi - 0xDC00}, 1);
        }
    }
    return 0;
}

// Some code point in [a, b] leads (from DFA state q, after cnt code points) to a state that can still finish.
bool cs_can_take(const StringSpec& sp, int32_t q, int32_t cnt, uint32_t a, uint32_t b) {
    if (sp.any_text) {
        if (!len_ok(sp, 0, cnt + 1)) return false;
        return a <= b && !(a >= 0xD800 && b <= 0xDFFF);
    }
    const StringDfa& d = sp.dfa;
    const auto* e = d.edges.data();
    uint32_t i = d.first[static_cast<size_t>(q)], j = d.first[static_cast<size_t>(q) + 1];
    while (i < j) { // first edge with hi >= a
        const uint32_t m = (i + j) / 2;
        if (e[m].hi < a) i = m + 1; else j = m;
    }
    for (; i < d.first[static_cast<size_t>(q) + 1] && e[i].lo <= b; ++i) {
        if (len_ok(sp, e[i].to, cnt + 1)) return true;
    }
    return false;
}

template <class S>
bool cs_pending_ok(const StringSpec& sp, const S& f) {
    CpRange r[3];
    const int n = pending_ranges(f, r);
    for (int k = 0; k < n; ++k) {
        if (cs_can_take(sp, f.lo, f.hi, r[k].lo, r[k].hi)) return true;
    }
    return false;
}

template <class S>
bool cs_commit(const StringSpec& sp, S& f, uint32_t cp) {
    int32_t to = 0;
    if (cp >= 0xD800 && cp <= 0xDFFF) return false;
    if (!sp.any_text) {
        const StringDfa& d = sp.dfa;
        if (cp < 128) {
            to = d.ascii[static_cast<size_t>(f.lo) * 128 + cp];
        } else {
            to = -1;
            const auto* e = d.edges.data();
            uint32_t i = d.first[static_cast<size_t>(f.lo)], j = d.first[static_cast<size_t>(f.lo) + 1];
            while (i < j) {
                const uint32_t m = (i + j) / 2;
                if (e[m].hi < cp) i = m + 1; else j = m;
            }
            if (i < d.first[static_cast<size_t>(f.lo) + 1] && e[i].lo <= cp) to = e[i].to;
        }
        if (to < 0) return false;
    }
    if (!len_ok(sp, to, f.hi + 1)) return false;
    f.lo = to;
    ++f.hi;
    f.sub = kCPlain;
    f.aux = 0;
    f.pos = 0;
    f.prop = 0;
    return true;
}

// One byte of constrained string content other than the closing quote. Every accepted byte keeps a completion
// that satisfies the pattern / format and the length bounds.
// S is a Frame, or the CStr copy of its string fields the token trie walk uses.
template <class S>
bool cs_byte(const StringSpec& sp, S& f, uint8_t c) {
    switch (f.sub) {
        case kCPlain:
            if (c < 0x20 || c == '"') return false;
            if (c == '\\') {
                f.sub = kCEsc;
                return cs_pending_ok(sp, f);
            }
            if (c < 0x80) return cs_commit(sp, f, c);
            if (c >= 0xC2 && c <= 0xDF) { f.prop = 2; f.aux = 1; f.pos = c & 0x1F; }
            else if (c >= 0xE0 && c <= 0xEF) { f.prop = 3; f.aux = 2; f.pos = c & 0x0F; }
            else if (c >= 0xF0 && c <= 0xF4) { f.prop = 4; f.aux = 3; f.pos = c & 0x07; }
            else return false;
            f.sub = kCUtf8;
            return cs_pending_ok(sp, f);
        case kCUtf8:
            if (c < 0x80 || c > 0xBF) return false;
            f.pos = (f.pos << 6) | (c & 0x3F);
            if (--f.aux == 0) {
                static constexpr uint32_t kMin[5] = {0, 0, 0x80, 0x800, 0x10000};
                const auto cp = static_cast<uint32_t>(f.pos);
                if (cp < kMin[f.prop] || cp > rx::kMaxCp) return false;
                return cs_commit(sp, f, cp);
            }
            return cs_pending_ok(sp, f);
        case kCEsc: {
            uint32_t cp = 0;
            switch (c) {
                case '"': cp = '"'; break;
                case '\\': cp = '\\'; break;
                case '/': cp = '/'; break;
                case 'b': cp = 0x08; break;
                case 'f': cp = 0x0C; break;
                case 'n': cp = 0x0A; break;
                case 'r': cp = 0x0D; break;
                case 't': cp = 0x09; break;
                case 'u':
                    f.sub = kCHex;
                    f.aux = 4;
                    f.pos = 0;
                    return true; // same reachable set as after '\\'
                default: return false;
            }
            return cs_commit(sp, f, cp);
        }
        case kCHex:
        case kCPairHex: {
            if (!is_hex(c)) return false;
            f.pos = f.pos * 16 + static_cast<int32_t>(rx::hexval(c));
            if (--f.aux > 0) return cs_pending_ok(sp, f);
            const auto v = static_cast<uint32_t>(f.pos);
            if (f.sub == kCPairHex) {
                if (v < 0xDC00 || v > 0xDFFF) return false;
                return cs_commit(sp, f, 0x10000 + ((static_cast<uint32_t>(f.prop) - 0xD800) << 10) + (v - 0xDC00));
            }
            if (v >= 0xD800 && v <= 0xDBFF) {
                f.sub = kCPairBs;
                f.prop = static_cast<int32_t>(v);
                f.pos = 0;
                return cs_pending_ok(sp, f);
            }
            return cs_commit(sp, f, v);
        }
        case kCPairBs:
            if (c != '\\') return false;
            f.sub = kCPairU;
            return true;
        case kCPairU:
            if (c != 'u') return false;
            f.sub = kCPairHex;
            f.aux = 4;
            f.pos = 0;
            return true;
    }
    return false;
}

// No plain token can make the length bounds bite from here: the count is past minLength, and even the longest token
// leaves every state room to reach acceptance under maxLength. Plain-token results then depend on the DFA state only.
bool length_slack(const StringSpec& sp, int32_t cnt, size_t max_token) {
    if (sp.reach_cap < 0 && sp.max_len < 0) return true;
    if (cnt < sp.min_len) return false;
    if (sp.max_len < 0) return true;
    return static_cast<int64_t>(sp.max_len) - cnt - static_cast<int64_t>(max_token) >= (sp.any_text ? 0 : sp.max_minrem);
}

// Accepting, and every code point loops back here: the rest of the string is free text.
bool universal_state(const StringDfa& d, int32_t q) {
    const uint32_t i = d.first[static_cast<size_t>(q)];
    if (!d.accept[static_cast<size_t>(q)] || d.first[static_cast<size_t>(q) + 1] - i != 2) return false;
    const auto& a = d.edges[i];
    const auto& b = d.edges[i + 1];
    return a.lo == 0 && a.hi == 0xD7FF && a.to == q && b.lo == 0xE000 && b.hi == rx::kMaxCp && b.to == q;
}

} // namespace

struct JsonMatcher::Impl {
    std::shared_ptr<const JsonGrammar> g;
    ThreadSet cur;
    mutable ThreadSet tmp[2];

    const Node& node(int32_t i) const { return g->nodes()[static_cast<size_t>(i)]; }
    const StringSpec& spec(int32_t ni) const { return g->strings()[static_cast<size_t>(node(ni).str)]; }

    // Values a bounded-number frame can still complete to, tested against [num_lo, num_hi]. Positive magnitudes
    // are computed and mirrored for a leading '-'.
    bool num_feasible(const Node& n, const Frame& f) const {
        const bool integer = n.kind == Kind::Integer;
        const i128 lo = from_scaled(n.num_lo), hi = from_scaled(n.num_hi);
        const auto hit = [&](i128 a, i128 b) {
            if (f.flag) {
                const i128 t = -b;
                b = -a;
                a = t;
            }
            return a <= hi && b >= lo;
        };
        const auto v = static_cast<i128>(f.seen);
        switch (f.sub) {
            case kNSign: return hit(0, integer ? kMaxInteger : kMaxNumber);
            case kNZero: return hit(0, integer ? 0 : kScale - 1);
            case kNInt:
                // More integer digits (j of them), then for number any fraction: [v·10^j, (v+1)·10^j).
                for (int j = 0; f.aux + j <= kMaxIntDigits; ++j) {
                    const i128 a = v * kPow10[j] * kScale, b = (v + 1) * kPow10[j] * kScale;
                    if (hit(a, integer ? b - kScale : b - 1)) return true;
                }
                return false;
            case kNDot: return hit(v * kScale, v * kScale + kScale - 1);
            case kNFrac: {
                const i128 unit = kPow10[kMaxFracDigits - f.aux];
                const i128 base = v * kScale + static_cast<i128>(frac_of(f)) * unit;
                return hit(base, base + unit - 1);
            }
        }
        return false;
    }

    bool num_in_range(const Node& n, const Frame& f) const {
        if (!n.bounded) return true;
        i128 v = static_cast<i128>(f.seen) * kScale;
        if (f.sub == kNZero) v = 0;
        else if (f.sub == kNFrac) v += static_cast<i128>(frac_of(f)) * kPow10[kMaxFracDigits - f.aux];
        if (f.flag) v = -v;
        return v >= from_scaled(n.num_lo) && v <= from_scaled(n.num_hi);
    }

    bool num_start(int32_t ni, uint8_t c, Frame& f) const {
        const Node& n = node(ni);
        f = make_frame(FK::Number, ni);
        if (c == '-') { f.sub = kNSign; f.flag = 1; }
        else if (c == '0') f.sub = kNZero;
        else if (is_digit(c)) { f.sub = kNInt; f.aux = 1; f.seen = c - '0'; }
        else return false;
        return !n.bounded || num_feasible(n, f);
    }

    // Out of line so can_start() stays small enough to inline into the union loop.
    [[gnu::noinline]] bool bounded_can_start(int32_t ni, uint8_t c) const {
        Frame f;
        return num_start(ni, c, f);
    }

    // First-byte test for a non-union node, inlined into the union loops below (they run for every candidate
    // token at a value position).
    [[gnu::always_inline]] bool leaf_can_start(const Node& n, int32_t ni, uint8_t c) const {
        switch (n.kind) {
            case Kind::Object: return c == '{';
            case Kind::Array: return c == '[';
            case Kind::String: return c == '"';
            case Kind::Number:
            case Kind::Integer:
                return n.bounded ? bounded_can_start(ni, c) : (c == '-' || is_digit(c));
            case Kind::Literal: {
                int32_t lo = 0, hi = static_cast<int32_t>(n.literals.size());
                narrow(n.literals, lo, hi, 0, c);
                return lo < hi;
            }
            case Kind::Union: break;
        }
        return false;
    }

    bool can_start(int32_t ni, uint8_t c, int guard) const {
        const Node& n = node(ni);
        if (n.kind != Kind::Union) return leaf_can_start(n, ni, c);
        if (guard > 16) return false;
        for (int32_t a : n.alts) {
            const Node& an = node(a);
            if (an.kind != Kind::Union ? leaf_can_start(an, a, c) : can_start(a, c, guard + 1)) return true;
        }
        return false;
    }

    bool push(Stack& st, const Frame& f) const {
        if (st.depth >= kMaxDepth) return false;
        st.f[st.depth++] = f;
        return true;
    }

    // Starts a value of node ni with its first byte c on top of st. Union alternatives other than the first that
    // can start with c become extra threads in out.
    bool start_value(Stack& st, int32_t ni, uint8_t c, ThreadSet& out, int guard) const {
        const Node& n = node(ni);
        st.ws = 0;
        switch (n.kind) {
            case Kind::Object: {
                if (c != '{') return false;
                Frame f = make_frame(FK::Object, ni);
                f.sub = kOBeforeKeyOrEnd;
                return push(st, f);
            }
            case Kind::Array: {
                if (c != '[') return false;
                Frame f = make_frame(FK::Array, ni);
                f.sub = kABeforeValueOrEnd;
                return push(st, f);
            }
            case Kind::String:
                if (c != '"') return false;
                if (n.str >= 0) {
                    Frame f = make_frame(FK::CString, ni);
                    f.prop = 0;
                    return push(st, f);
                }
                return push(st, make_frame(FK::String, ni));
            case Kind::Number:
            case Kind::Integer: {
                Frame f;
                if (!num_start(ni, c, f)) return false;
                return push(st, f);
            }
            case Kind::Literal: {
                Frame f = make_frame(FK::Literal, ni);
                f.lo = 0;
                f.hi = static_cast<int32_t>(n.literals.size());
                narrow(n.literals, f.lo, f.hi, 0, c);
                if (f.lo >= f.hi) return false;
                f.pos = 1;
                // A single fully matched candidate (a quoted string, or a 1-byte literal with no longer rival) is done.
                if (f.hi - f.lo == 1 && static_cast<int32_t>(n.literals[f.lo].size()) == f.pos) return true;
                return push(st, f);
            }
            case Kind::Union: {
                if (guard > 16) return false;
                int32_t first = -1;
                for (int32_t a : n.alts) {
                    const Node& an = node(a);
                    if (!(an.kind != Kind::Union ? leaf_can_start(an, a, c) : can_start(a, c, guard + 1))) continue;
                    if (first < 0) {
                        first = a;
                        continue;
                    }
                    if (out.n >= kMaxThreads) break; // sound either way: only valid continuations are kept
                    Stack& fork = out.s[static_cast<size_t>(out.n)];
                    copy_stack(fork, st);
                    if (start_value(fork, a, c, out, guard + 1)) ++out.n;
                }
                if (first < 0) return false;
                return start_value(st, first, c, out, guard + 1);
            }
        }
        return false;
    }

    static bool bump_ws(Stack& st) {
        if (st.ws >= kMaxWs) return false;
        ++st.ws;
        return true;
    }

    static bool string_byte(Frame& f, uint8_t c) {
        if (f.aux == 0) {
            if (c == '\\') f.aux = 1;
            else if (c < 0x20) return false;
            return true;
        }
        if (f.aux == 1) {
            if (c == 'u') { f.aux = 5; return true; }
            if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't') {
                f.aux = 0;
                return true;
            }
            return false;
        }
        if (!is_hex(c)) return false;
        f.aux = f.aux == 2 ? 0 : static_cast<uint8_t>(f.aux - 1);
        return true;
    }

    // Which keys may still be written: declared ones in the mask, undeclared ones when `additional` says so. Once
    // maxProperties leaves no room beyond the missing required keys, only those remain.
    struct KeyRoom {
        uint64_t mask;
        bool additional;
        bool any;
    };
    KeyRoom key_room(const Node& n, const Frame& f) const {
        const uint64_t missing = n.required & ~f.seen;
        const int64_t slack = n.max_count < 0 ? INT64_MAX
                                              : static_cast<int64_t>(n.max_count) - f.hi - __builtin_popcountll(missing);
        KeyRoom r;
        const uint64_t all = n.qkeys.size() >= 64 ? ~uint64_t{0} : (uint64_t{1} << n.qkeys.size()) - 1;
        r.mask = slack >= 1 ? (all & ~f.seen) : missing;
        r.additional = slack >= 1 && n.additional >= 0;
        r.any = r.additional || r.mask != 0;
        return r;
    }

    static bool cand_in(uint64_t mask, int32_t lo, int32_t hi) {
        for (int32_t i = lo; i < hi; ++i) {
            if (mask & (uint64_t{1} << i)) return true;
        }
        return false;
    }

    enum class R { Consumed, Pop, Invalid };

    R number_byte(Frame& f, uint8_t c, bool integer) const {
        const bool d = is_digit(c);
        switch (f.sub) {
            case kNSign:
                if (c == '0') { f.sub = kNZero; return R::Consumed; }
                if (d) { f.sub = kNInt; f.aux = 1; return R::Consumed; }
                return R::Invalid;
            case kNZero:
            case kNInt:
                if (d && f.sub == kNInt) {
                    if (f.aux >= kMaxIntDigits) return R::Invalid;
                    ++f.aux;
                    return R::Consumed;
                }
                if (d) return R::Invalid; // leading zero
                if (!integer && c == '.') { f.sub = kNDot; f.aux = 0; return R::Consumed; }
                if (!integer && (c == 'e' || c == 'E')) { f.sub = kNE; f.aux = 0; return R::Consumed; }
                return R::Pop;
            case kNDot:
                if (d) { f.sub = kNFrac; f.aux = 1; return R::Consumed; }
                return R::Invalid;
            case kNFrac:
                if (d) {
                    if (f.aux >= kMaxFracDigits) return R::Invalid;
                    ++f.aux;
                    return R::Consumed;
                }
                if (c == 'e' || c == 'E') { f.sub = kNE; f.aux = 0; return R::Consumed; }
                return R::Pop;
            case kNE:
                if (c == '+' || c == '-') { f.sub = kNESign; return R::Consumed; }
                if (d) { f.sub = kNExp; f.aux = 1; return R::Consumed; }
                return R::Invalid;
            case kNESign:
                if (d) { f.sub = kNExp; f.aux = 1; return R::Consumed; }
                return R::Invalid;
            case kNExp:
                if (d) {
                    if (f.aux >= kMaxExpDigits) return R::Invalid;
                    ++f.aux;
                    return R::Consumed;
                }
                return R::Pop;
        }
        return R::Invalid;
    }

    // Bounded numbers take no exponent, and every digit must keep some completion inside the bounds.
    [[gnu::noinline]] R bounded_number_byte(const Node& n, Frame& f, uint8_t c) const {
        const bool integer = n.kind == Kind::Integer;
        const bool d = is_digit(c);
        Frame t = f;
        switch (f.sub) {
            case kNSign:
                if (!d) return R::Invalid;
                t.sub = c == '0' ? kNZero : kNInt;
                t.aux = 1;
                t.seen = static_cast<uint64_t>(c - '0');
                break;
            case kNZero:
            case kNInt:
                if (d) {
                    if (f.sub == kNZero || f.aux >= kMaxIntDigits) return R::Invalid;
                    ++t.aux;
                    t.seen = f.seen * 10 + static_cast<uint64_t>(c - '0');
                    break;
                }
                if (!integer && c == '.') {
                    t.sub = kNDot;
                    t.aux = 0;
                    set_frac(t, 0);
                    break;
                }
                return num_in_range(n, f) ? R::Pop : R::Invalid;
            case kNDot:
                if (!d) return R::Invalid;
                t.sub = kNFrac;
                t.aux = 1;
                set_frac(t, static_cast<uint64_t>(c - '0'));
                break;
            case kNFrac:
                if (d) {
                    if (f.aux >= kMaxFracDigits) return R::Invalid;
                    ++t.aux;
                    set_frac(t, frac_of(f) * 10 + static_cast<uint64_t>(c - '0'));
                    break;
                }
                return num_in_range(n, f) ? R::Pop : R::Invalid;
            default: return R::Invalid;
        }
        if (!num_feasible(n, t)) return R::Invalid;
        f = t;
        return R::Consumed;
    }

    static bool number_complete(const Frame& f) {
        return f.sub == kNZero || f.sub == kNInt || f.sub == kNFrac || f.sub == kNExp;
    }

    bool literal_complete(const Frame& f) const {
        return static_cast<int32_t>(node(f.node).literals[static_cast<size_t>(f.lo)].size()) == f.pos;
    }

    // Feeds one byte to one thread (forks from union starts go to out). false: the thread dies.
    bool feed(Stack& st, uint8_t c, ThreadSet& out) const {
        const bool ws = is_ws(c);
        while (st.depth > 0) {
            Frame& f = st.f[st.depth - 1];
            switch (f.kind) {
                case FK::Root:
                    if (f.sub != 0) return false; // nothing after the root value, not even whitespace
                    if (ws) return bump_ws(st);
                    f.sub = 1;
                    return start_value(st, g->root(), c, out, 0);
                case FK::Value: {
                    if (ws) return bump_ws(st);
                    const int32_t ni = f.node;
                    --st.depth;
                    return start_value(st, ni, c, out, 0);
                }
                case FK::String:
                    st.ws = 0;
                    if (f.aux == 0 && c == '"') {
                        --st.depth;
                        return true;
                    }
                    return string_byte(f, c);
                case FK::CString:
                    return feed_cstring(st, f, c);
                case FK::Number: {
                    const Node& n = node(f.node);
                    const R r = n.bounded ? bounded_number_byte(n, f, c) : number_byte(f, c, n.kind == Kind::Integer);
                    if (r == R::Invalid) return false;
                    if (r == R::Consumed) {
                        st.ws = 0;
                        return true;
                    }
                    --st.depth; // complete number ended by a delimiter: the parent sees c
                    continue;
                }
                case FK::Literal: {
                    const Node& n = node(f.node);
                    int32_t lo = f.lo, hi = f.hi;
                    narrow(n.literals, lo, hi, f.pos, c);
                    if (lo < hi) {
                        f.lo = lo;
                        f.hi = hi;
                        ++f.pos;
                        st.ws = 0;
                        if (hi - lo == 1 && literal_complete(f)) --st.depth;
                        return true;
                    }
                    if (!literal_complete(f)) return false;
                    --st.depth;
                    continue;
                }
                case FK::Array: {
                    const Node& n = node(f.node);
                    const bool room = n.max_count < 0 || f.lo < n.max_count;
                    if (f.sub == kAAfterValue) {
                        if (ws) return bump_ws(st);
                        st.ws = 0;
                        if (c == ',' && room) { f.sub = kABeforeValue; return true; }
                        if (c == ']' && f.lo >= n.min_count) { --st.depth; return true; }
                        return false;
                    }
                    if (ws) return bump_ws(st);
                    if (c == ']' && f.sub == kABeforeValueOrEnd) {
                        if (n.min_count > 0) return false;
                        st.ws = 0;
                        --st.depth;
                        return true;
                    }
                    if (!room) return false;
                    f.sub = kAAfterValue;
                    ++f.lo;
                    return start_value(st, n.items, c, out, 0);
                }
                case FK::Object:
                    return feed_object(st, f, c, ws);
            }
        }
        return false;
    }

    // Out of line, like bounded_number_byte: keeps feed() as tight as it was for schemas without bounds.
    [[gnu::noinline]] bool feed_cstring(Stack& st, Frame& f, uint8_t c) const {
        st.ws = 0;
        const StringSpec& sp = spec(f.node);
        if (f.sub == kCPlain && c == '"') {
            if (f.hi < sp.min_len || (!sp.any_text && !sp.dfa.accept[static_cast<size_t>(f.lo)])) return false;
            --st.depth;
            return true;
        }
        return cs_byte(sp, f, c);
    }

    bool feed_object(Stack& st, Frame& f, uint8_t c, bool ws) const {
        const Node& n = node(f.node);
        const bool closable = (n.required & ~f.seen) == 0 && f.hi >= n.min_count;
        switch (f.sub) {
            case kOBeforeKeyOrEnd:
            case kOBeforeKey:
                if (ws) return bump_ws(st);
                st.ws = 0;
                if (c == '"' && key_room(n, f).any) {
                    f.sub = kOKey;
                    f.aux = 0;
                    set_key_range(f, 0, static_cast<int32_t>(n.qkeys.size()));
                    f.pos = 1; // every quoted key starts with '"'
                    return true;
                }
                if (c == '}' && f.sub == kOBeforeKeyOrEnd && closable) {
                    --st.depth;
                    return true;
                }
                return false;
            case kOKey: {
                st.ws = 0;
                const KeyRoom room = key_room(n, f);
                if (f.aux == 0 && c == '"') {
                    int32_t lo = key_lo(f), hi = key_hi(f);
                    if (lo < hi) narrow(n.qkeys, lo, hi, f.pos, c);
                    int32_t prop = -1;
                    if (lo < hi && static_cast<int32_t>(n.qkeys[static_cast<size_t>(lo)].size()) == f.pos + 1) prop = lo;
                    if (prop >= 0) {
                        if (!(room.mask & (uint64_t{1} << prop))) return false; // duplicate, or no room for it
                    } else if (!room.additional) {
                        return false;
                    }
                    f.prop = prop;
                    f.sub = kOAfterKey;
                    f.aux = 0;
                    f.lo = f.pos = 0;
                    return true;
                }
                if (!string_byte(f, c)) return false;
                int32_t lo = key_lo(f), hi = key_hi(f);
                if (lo < hi) narrow(n.qkeys, lo, hi, f.pos, c);
                set_key_range(f, lo, hi);
                ++f.pos;
                if (!room.additional && !cand_in(room.mask, lo, hi)) return false;
                return true;
            }
            case kOAfterKey: {
                if (ws) return bump_ws(st);
                if (c != ':') return false;
                st.ws = 0;
                int32_t vn = n.additional;
                if (f.prop >= 0) {
                    f.seen |= uint64_t{1} << f.prop;
                    vn = n.prop_nodes[static_cast<size_t>(f.prop)];
                }
                ++f.hi;
                f.sub = kOAfterValue;
                f.prop = -1;
                return push(st, make_frame(FK::Value, vn));
            }
            case kOAfterValue:
                if (ws) return bump_ws(st);
                st.ws = 0;
                if (c == ',' && key_room(n, f).any) {
                    f.sub = kOBeforeKey;
                    return true;
                }
                if (c == '}' && closable) {
                    --st.depth;
                    return true;
                }
                return false;
        }
        return false;
    }

    // Runs bytes over `in`; the survivors end up in the returned set (one of tmp), nullptr when none survive.
    const ThreadSet* run(const ThreadSet& in, const char* p, size_t n) const {
        const ThreadSet* src = &in;
        int which = 0;
        for (size_t i = 0; i < n; ++i) {
            ThreadSet& dst = tmp[which];
            which ^= 1;
            dst.n = 0;
            const uint8_t c = static_cast<uint8_t>(p[i]);
            for (int t = 0; t < src->n; ++t) {
                if (dst.n >= kMaxThreads) break;
                const int k = dst.n++;
                copy_stack(dst.s[static_cast<size_t>(k)], src->s[static_cast<size_t>(t)]);
                if (!feed(dst.s[static_cast<size_t>(k)], c, dst)) {
                    // forks appended after k are valid; move the last survivor into the dead slot
                    --dst.n;
                    if (k != dst.n) copy_stack(dst.s[static_cast<size_t>(k)], dst.s[static_cast<size_t>(dst.n)]);
                }
            }
            if (dst.n == 0) return nullptr;
            for (int a = 0; a < dst.n; ++a) { // drop duplicates (identical alternatives)
                for (int b = a + 1; b < dst.n;) {
                    if (same_stack(dst.s[static_cast<size_t>(a)], dst.s[static_cast<size_t>(b)])) {
                        --dst.n;
                        if (b != dst.n) copy_stack(dst.s[static_cast<size_t>(b)], dst.s[static_cast<size_t>(dst.n)]);
                    } else {
                        ++b;
                    }
                }
            }
            src = &dst;
        }
        return src;
    }

    bool thread_can_finish(const Stack& s) const {
        for (int d = s.depth - 1; d >= 0; --d) {
            const Frame& f = s.f[d];
            if (f.kind == FK::Root) return f.sub == 1;
            if (f.kind == FK::Number && number_complete(f) && num_in_range(node(f.node), f)) continue;
            if (f.kind == FK::Literal && literal_complete(f)) continue;
            return false;
        }
        return false;
    }

    // Plain tokens (no '"', '\\' or control bytes) never leave the string, so each one's fate depends only on the
    // string frame. Walking their byte trie shares common prefixes and skips the whole subtree of a rejected one.
    template <class Emit>
    void cstring_plain_tokens(const Frame& start, const TokenVocab& v, std::vector<CStr>& path, Emit&& emit) const {
        const StringSpec& sp = spec(start.node);
        const size_t nodes = v.trie_byte_.size();
        path.assign(1, CStr(start));
        for (size_t i = 1; i < nodes;) {
            const size_t d = v.trie_depth_[i];
            if (path.size() <= d) path.resize(d + 1, path[0]);
            path[d] = path[d - 1];
            if (!cs_byte(sp, path[d], v.trie_byte_[i])) {
                i = static_cast<size_t>(v.trie_end_[i]);
                continue;
            }
            for (int32_t k = v.trie_tok_[i]; k < v.trie_tok_[i + 1]; ++k) emit(v.plain_sorted_[static_cast<size_t>(k)]);
            ++i;
        }
    }

    // Plain-token results per DFA state of strings without length bounds, where nothing else changes them. Few
    // states recur within one string (a class loop, an unanchored search), so a handful of entries suffices.
    struct MaskMemo {
        const TokenVocab* vocab;
        int32_t str, q;
        std::vector<int32_t> ids;
    };
    static constexpr size_t kMaxMemo = 8;
    mutable std::vector<MaskMemo> memo;
    mutable size_t memo_next = 0;

    const std::vector<int32_t>* memo_find(const TokenVocab& v, int32_t str, int32_t q) const {
        for (const MaskMemo& e : memo) {
            if (e.vocab == &v && e.str == str && e.q == q) return &e.ids;
        }
        return nullptr;
    }

    void memo_put(const TokenVocab& v, int32_t str, int32_t q, std::vector<int32_t> ids) const {
        MaskMemo e{&v, str, q, std::move(ids)};
        if (memo.size() < kMaxMemo) {
            memo.push_back(std::move(e));
        } else {
            memo[memo_next] = std::move(e);
            memo_next = (memo_next + 1) % kMaxMemo;
        }
    }
};

JsonMatcher::JsonMatcher(std::shared_ptr<const JsonGrammar> g) : impl_(std::make_unique<Impl>()) {
    impl_->g = std::move(g);
    Stack& s = impl_->cur.s[0];
    s.depth = 0;
    s.ws = 0;
    s.f[s.depth++] = make_frame(FK::Root, impl_->g->root());
    impl_->cur.n = 1;
}

JsonMatcher::JsonMatcher(const JsonMatcher& o) : impl_(std::make_unique<Impl>()) {
    impl_->g = o.impl_->g;
    impl_->cur.n = o.impl_->cur.n;
    for (int i = 0; i < o.impl_->cur.n; ++i) copy_stack(impl_->cur.s[static_cast<size_t>(i)], o.impl_->cur.s[static_cast<size_t>(i)]);
}

JsonMatcher& JsonMatcher::operator=(const JsonMatcher& o) {
    if (this != &o) {
        impl_->g = o.impl_->g;
        impl_->memo.clear(); // keyed by the old grammar's string specs
        impl_->cur.n = o.impl_->cur.n;
        for (int i = 0; i < o.impl_->cur.n; ++i) copy_stack(impl_->cur.s[static_cast<size_t>(i)], o.impl_->cur.s[static_cast<size_t>(i)]);
    }
    return *this;
}

JsonMatcher::~JsonMatcher() = default;

bool JsonMatcher::advance(const char* p, size_t n) {
    if (n == 0) return true;
    const ThreadSet* r = impl_->run(impl_->cur, p, n);
    if (!r) return false;
    impl_->cur.n = r->n;
    for (int i = 0; i < r->n; ++i) copy_stack(impl_->cur.s[static_cast<size_t>(i)], r->s[static_cast<size_t>(i)]);
    return true;
}

bool JsonMatcher::accepts(const char* p, size_t n) const {
    if (n == 0) return true;
    return impl_->run(impl_->cur, p, n) != nullptr;
}

bool JsonMatcher::can_finish() const {
    for (int i = 0; i < impl_->cur.n; ++i) {
        if (impl_->thread_can_finish(impl_->cur.s[static_cast<size_t>(i)])) return true;
    }
    return false;
}

bool JsonMatcher::in_free_string() const {
    if (impl_->cur.n == 0) return false;
    for (int i = 0; i < impl_->cur.n; ++i) {
        const Stack& s = impl_->cur.s[static_cast<size_t>(i)];
        const Frame& f = s.f[s.depth - 1];
        if (f.kind == FK::String && f.aux == 0) continue;
        if (f.kind == FK::Object && f.sub == kOKey && f.aux == 0 && impl_->key_room(impl_->node(f.node), f).additional) continue;
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Token masking
// ---------------------------------------------------------------------------------------------------------------

std::shared_ptr<const TokenVocab> TokenVocab::get(const InklingTokenizer& tok) {
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (tok.token_vocab_) return std::static_pointer_cast<const TokenVocab>(tok.token_vocab_);
    auto v = std::make_shared<TokenVocab>();
    const int32_t n = tok.vocab_size();
    v->offsets_.reserve(static_cast<size_t>(n) + 1);
    v->offsets_.push_back(0);
    for (int32_t id = 0; id < n; ++id) {
        if (!tok.is_special(id)) {
            const std::string b = tok.decode_token(id);
            if (!b.empty()) {
                v->blob_ += b;
                v->by_first_[static_cast<uint8_t>(b[0])].push_back(id);
                const bool plain = std::none_of(b.begin(), b.end(), [](char ch) {
                    const auto u = static_cast<uint8_t>(ch);
                    return u == '"' || u == '\\' || u < 0x20;
                });
                (plain ? v->plain_ : v->nonplain_).push_back(id);
            }
        }
        v->offsets_.push_back(static_cast<uint32_t>(v->blob_.size()));
    }
    const auto view = [&](int32_t id) { return std::string_view(v->bytes(id), v->length(id)); };
    v->plain_sorted_ = v->plain_;
    std::sort(v->plain_sorted_.begin(), v->plain_sorted_.end(), [&](int32_t a, int32_t b) { return view(a) < view(b); });
    // Sorted insertion creates trie nodes in preorder; path[d] is the open node at depth d.
    v->trie_byte_.push_back(0);
    v->trie_depth_.push_back(0);
    v->trie_end_.push_back(0);
    std::vector<int32_t> owner; // token index -> node it ends at
    std::vector<int32_t> path{0};
    std::string_view prev;
    for (int32_t id : v->plain_sorted_) {
        const std::string_view t = view(id);
        size_t l = 0;
        while (l < prev.size() && l < t.size() && prev[l] == t[l]) ++l;
        while (path.size() > l + 1) {
            v->trie_end_[static_cast<size_t>(path.back())] = static_cast<int32_t>(v->trie_byte_.size());
            path.pop_back();
        }
        for (size_t k = l; k < t.size(); ++k) {
            path.push_back(static_cast<int32_t>(v->trie_byte_.size()));
            v->trie_byte_.push_back(static_cast<uint8_t>(t[k]));
            v->trie_depth_.push_back(static_cast<uint16_t>(k + 1));
            v->trie_end_.push_back(0);
        }
        owner.push_back(path.back());
        prev = t;
    }
    for (int32_t node : path) v->trie_end_[static_cast<size_t>(node)] = static_cast<int32_t>(v->trie_byte_.size());
    v->trie_tok_.assign(v->trie_byte_.size() + 1, 0);
    for (int32_t node : owner) ++v->trie_tok_[static_cast<size_t>(node) + 1];
    for (size_t i = 1; i < v->trie_tok_.size(); ++i) v->trie_tok_[i] += v->trie_tok_[i - 1];
    StringSpec any;
    for (int32_t id : v->plain_) {
        v->max_plain_len_ = std::max(v->max_plain_len_, v->length(id));
        Frame f = make_frame(FK::CString, 0);
        f.prop = 0;
        bool ok = true;
        for (size_t k = 0; k < v->length(id) && ok; ++k) ok = cs_byte(any, f, static_cast<uint8_t>(v->bytes(id)[k]));
        if (!ok) continue;
        v->plain_utf8_.push_back(id);
        v->plain_utf8_cps_.push_back(static_cast<uint16_t>(f.hi + (f.sub != kCPlain ? 1 : 0)));
    }
    tok.token_vocab_ = v;
    return v;
}

void json_allowed_tokens(const JsonMatcher& m, const TokenVocab& vocab, std::vector<int32_t>& allowed) {
    if (m.in_free_string()) {
        allowed.insert(allowed.end(), vocab.plain_.begin(), vocab.plain_.end());
        for (int32_t id : vocab.nonplain_) {
            if (m.accepts(vocab.bytes(id), vocab.length(id))) allowed.push_back(id);
        }
        return;
    }
    const JsonMatcher::Impl& im = *m.impl_;
    // Every thread inside string content: plain tokens stay there, so they are decided per thread without the
    // byte-level run (a free-string thread alone admits all of them).
    bool all_string = im.cur.n > 0, any_free = false;
    for (int i = 0; i < im.cur.n && all_string; ++i) {
        const Frame& f = im.cur.s[static_cast<size_t>(i)].f[im.cur.s[static_cast<size_t>(i)].depth - 1];
        if (f.kind == FK::String && f.aux == 0) any_free = true;
        else all_string = f.kind == FK::CString;
    }
    if (all_string && any_free) {
        allowed.insert(allowed.end(), vocab.plain_.begin(), vocab.plain_.end());
        for (int32_t id : vocab.nonplain_) {
            if (m.accepts(vocab.bytes(id), vocab.length(id))) allowed.push_back(id);
        }
        return;
    }
    if (all_string) {
        thread_local std::vector<CStr> path;
        const size_t base = allowed.size();
        for (int i = 0; i < im.cur.n; ++i) {
            const Stack& s = im.cur.s[static_cast<size_t>(i)];
            const Frame& f = s.f[s.depth - 1];
            const StringSpec& sp = im.spec(f.node);
            const bool slack = f.sub == kCPlain && length_slack(sp, f.hi, vocab.max_plain_len_);
            if (f.sub == kCPlain && (sp.any_text || universal_state(sp.dfa, f.lo) || (slack && sp.dfa.total[static_cast<size_t>(f.lo)]))) {
                // Every code point keeps the string alive: a plain token is allowed iff it is valid UTF-8 and fits.
                const int64_t room = sp.max_len < 0 ? INT64_MAX : static_cast<int64_t>(sp.max_len) - f.hi;
                for (size_t k = 0; k < vocab.plain_utf8_.size(); ++k) {
                    if (vocab.plain_utf8_cps_[k] <= room) allowed.push_back(vocab.plain_utf8_[k]);
                }
                continue;
            }
            const int32_t str = im.node(f.node).str;
            if (slack) {
                if (const std::vector<int32_t>* hit = im.memo_find(vocab, str, f.lo)) {
                    allowed.insert(allowed.end(), hit->begin(), hit->end());
                    continue;
                }
                std::vector<int32_t> ids;
                im.cstring_plain_tokens(f, vocab, path, [&](int32_t id) { ids.push_back(id); });
                allowed.insert(allowed.end(), ids.begin(), ids.end());
                im.memo_put(vocab, str, f.lo, std::move(ids));
                continue;
            }
            im.cstring_plain_tokens(f, vocab, path, [&](int32_t id) { allowed.push_back(id); });
        }
        if (im.cur.n > 1) { // threads may share tokens
            std::sort(allowed.begin() + static_cast<std::ptrdiff_t>(base), allowed.end());
            allowed.erase(std::unique(allowed.begin() + static_cast<std::ptrdiff_t>(base), allowed.end()), allowed.end());
        }
        for (int32_t id : vocab.nonplain_) {
            if (m.accepts(vocab.bytes(id), vocab.length(id))) allowed.push_back(id);
        }
        return;
    }
    for (int b = 0; b < 256; ++b) {
        const auto& group = vocab.by_first_[static_cast<size_t>(b)];
        if (group.empty()) continue;
        const char ch = static_cast<char>(b);
        if (!m.accepts(&ch, 1)) continue;
        for (int32_t id : group) {
            const size_t len = vocab.length(id);
            if (len == 1 || m.accepts(vocab.bytes(id), len)) allowed.push_back(id);
        }
    }
}

} // namespace inkling
