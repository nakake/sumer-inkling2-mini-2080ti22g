#include "inkling/json_grammar.hpp"

#include <algorithm>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <mutex>

namespace inkling {

using Node = JsonGrammar::Node;
using Kind = JsonGrammar::Kind;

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
            return JsonGrammar::kAny;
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

    int32_t add(Node n) {
        g_.nodes_.push_back(std::move(n));
        return static_cast<int32_t>(g_.nodes_.size()) - 1;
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
    // required are unioned, additionalProperties takes the most restrictive value, other keywords first wins.
    const Json& merge_all_of(const Json& s) {
        auto out = std::make_unique<Json>();
        out->type = Json::Type::Object;
        Json props;
        props.type = Json::Type::Object;
        Json req;
        req.type = Json::Type::Array;
        bool no_additional = false, any_additional = false;
        std::vector<const Json*> additional_schemas;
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
        merged_.push_back(std::move(out));
        return *merged_.back();
    }

    int32_t typed(const Json& s, const std::string& t, int depth) {
        if (t == "string") return JsonGrammar::kString;
        if (t == "number") return JsonGrammar::kNumber;
        if (t == "boolean") return JsonGrammar::kBool;
        if (t == "null") return JsonGrammar::kNull;
        if (t == "integer") {
            Node n;
            n.kind = Kind::Integer;
            return add(std::move(n));
        }
        if (t == "array") {
            Node n;
            n.kind = Kind::Array;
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

enum class FK : uint8_t { Root, Value, Object, Array, String, Number, Literal };

// Object sub-states
constexpr uint8_t kOBeforeKeyOrEnd = 0, kOKey = 1, kOAfterKey = 2, kOAfterValue = 3, kOBeforeKey = 4;
// Array sub-states
constexpr uint8_t kABeforeValueOrEnd = 0, kAAfterValue = 1, kABeforeValue = 2;
// Number sub-states (complete: Zero, Int, Frac, Exp)
constexpr uint8_t kNSign = 0, kNZero = 1, kNInt = 2, kNDot = 3, kNFrac = 4, kNE = 5, kNESign = 6, kNExp = 7;

constexpr int kMaxDepth = 48;
constexpr int kMaxThreads = 16;
constexpr int kMaxWs = 40;        // consecutive whitespace bytes between tokens (pretty-printing needs some)
constexpr int kMaxIntDigits = 18;
constexpr int kMaxFracDigits = 15;
constexpr int kMaxExpDigits = 3;

// Plain data, compared with memcmp: the explicit pad byte keeps every byte defined.
struct Frame {
    FK kind;
    uint8_t sub;
    uint8_t aux;  // String / key: 0 plain, 1 after '\\', 2..5 hex digits left + 1. Number: digit count.
    uint8_t pad;
    int32_t node;
    int32_t lo, hi; // Literal / key: range of candidates sharing the consumed prefix
    int32_t pos;    // Literal / key: bytes consumed
    int32_t prop;   // Object: property of the key just closed (-1: additional)
    uint64_t seen;  // Object: properties present
};
static_assert(sizeof(Frame) == 32, "Frame must stay padding-free");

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

} // namespace

struct JsonMatcher::Impl {
    std::shared_ptr<const JsonGrammar> g;
    ThreadSet cur;
    mutable ThreadSet tmp[2];

    const Node& node(int32_t i) const { return g->nodes()[static_cast<size_t>(i)]; }

    bool can_start(int32_t ni, uint8_t c, int guard) const {
        const Node& n = node(ni);
        switch (n.kind) {
            case Kind::Object: return c == '{';
            case Kind::Array: return c == '[';
            case Kind::String: return c == '"';
            case Kind::Number:
            case Kind::Integer: return c == '-' || is_digit(c);
            case Kind::Literal: {
                int32_t lo = 0, hi = static_cast<int32_t>(n.literals.size());
                narrow(n.literals, lo, hi, 0, c);
                return lo < hi;
            }
            case Kind::Union:
                if (guard > 16) return false;
                for (int32_t a : n.alts) {
                    if (can_start(a, c, guard + 1)) return true;
                }
                return false;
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
                return push(st, make_frame(FK::String, ni));
            case Kind::Number:
            case Kind::Integer: {
                Frame f = make_frame(FK::Number, ni);
                if (c == '-') f.sub = kNSign;
                else if (c == '0') f.sub = kNZero;
                else if (is_digit(c)) { f.sub = kNInt; f.aux = 1; }
                else return false;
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
                    if (!can_start(a, c, guard + 1)) continue;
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

    bool unseen_in(const Frame& f, int32_t lo, int32_t hi) const {
        for (int32_t i = lo; i < hi; ++i) {
            if (!(f.seen & (uint64_t{1} << i))) return true;
        }
        return false;
    }

    bool key_possible(const Node& n, const Frame& f) const {
        return n.additional >= 0 || unseen_in(f, 0, static_cast<int32_t>(n.qkeys.size()));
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
                case FK::Number: {
                    const R r = number_byte(f, c, node(f.node).kind == Kind::Integer);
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
                    if (f.sub == kAAfterValue) {
                        if (ws) return bump_ws(st);
                        st.ws = 0;
                        if (c == ',') { f.sub = kABeforeValue; return true; }
                        if (c == ']') { --st.depth; return true; }
                        return false;
                    }
                    if (ws) return bump_ws(st);
                    if (c == ']' && f.sub == kABeforeValueOrEnd) {
                        st.ws = 0;
                        --st.depth;
                        return true;
                    }
                    f.sub = kAAfterValue;
                    return start_value(st, n.items, c, out, 0);
                }
                case FK::Object:
                    return feed_object(st, f, c, ws);
            }
        }
        return false;
    }

    bool feed_object(Stack& st, Frame& f, uint8_t c, bool ws) const {
        const Node& n = node(f.node);
        const bool restricted = n.additional < 0;
        const bool required_ok = (n.required & ~f.seen) == 0;
        switch (f.sub) {
            case kOBeforeKeyOrEnd:
            case kOBeforeKey:
                if (ws) return bump_ws(st);
                st.ws = 0;
                if (c == '"' && key_possible(n, f)) {
                    f.sub = kOKey;
                    f.aux = 0;
                    f.lo = 0;
                    f.hi = static_cast<int32_t>(n.qkeys.size());
                    f.pos = 1; // every quoted key starts with '"'
                    return true;
                }
                if (c == '}' && f.sub == kOBeforeKeyOrEnd && required_ok) {
                    --st.depth;
                    return true;
                }
                return false;
            case kOKey: {
                st.ws = 0;
                if (f.aux == 0 && c == '"') {
                    int32_t lo = f.lo, hi = f.hi;
                    if (lo < hi) narrow(n.qkeys, lo, hi, f.pos, c);
                    int32_t prop = -1;
                    if (lo < hi && static_cast<int32_t>(n.qkeys[static_cast<size_t>(lo)].size()) == f.pos + 1) prop = lo;
                    if (prop >= 0) {
                        if (f.seen & (uint64_t{1} << prop)) return false; // duplicate key
                    } else if (restricted) {
                        return false;
                    }
                    f.prop = prop;
                    f.sub = kOAfterKey;
                    f.aux = 0;
                    f.lo = f.hi = f.pos = 0;
                    return true;
                }
                if (!string_byte(f, c)) return false;
                if (f.lo < f.hi) narrow(n.qkeys, f.lo, f.hi, f.pos, c);
                ++f.pos;
                if (restricted && !unseen_in(f, f.lo, f.hi)) return false;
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
                f.sub = kOAfterValue;
                f.prop = -1;
                return push(st, make_frame(FK::Value, vn));
            }
            case kOAfterValue:
                if (ws) return bump_ws(st);
                st.ws = 0;
                if (c == ',' && key_possible(n, f)) {
                    f.sub = kOBeforeKey;
                    return true;
                }
                if (c == '}' && required_ok) {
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
            if (f.kind == FK::Number && number_complete(f)) continue;
            if (f.kind == FK::Literal && literal_complete(f)) continue;
            return false;
        }
        return false;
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
        if (f.kind == FK::Object && f.sub == kOKey && f.aux == 0 && impl_->node(f.node).additional >= 0) continue;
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
