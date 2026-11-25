#pragma once

#include "json.hpp"
#include "tokenizer.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace inkling {

class JsonSchemaError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// A JSON (Schema) grammar compiled for byte-level matching. Supported keywords: type (incl. union arrays),
// properties, required, additionalProperties (bool or schema), items, enum, const, anyOf / oneOf, allOf (flattened
// through nested allOf and $ref; properties / required unioned, the most restrictive additionalProperties wins, and
// the bound keywords below intersected), local $ref ("#", "#/$defs/..", "#/definitions/.."), recursion through $ref
// inside an object or array. enum / const values must be produced in compact form (json_dump of the schema value)
// and take precedence over every other keyword of their schema.
//
// Enforced bounds (a schema without "type" that uses them applies each to its own type only, as JSON Schema does):
//  - string: minLength / maxLength in code points (a \uXXXX surrogate pair is one), format (date, time, date-time,
//    uuid, email, ipv4, uri; other names are annotations and ignored) and pattern (ECMA-262 subset, unanchored unless
//    ^ / $ say otherwise, matched against the decoded string). Constrained strings must be valid UTF-8 and may not
//    hold lone \u surrogates. A pattern that is valid but uses an unsupported feature (backreferences, lookaround,
//    \b, \p{..}) or compiles to more than 2048 DFA states is ignored rather than rejected; malformed ones throw.
//  - array: minItems / maxItems.  object: minProperties / maxProperties.
//  - integer / number: minimum, maximum, exclusiveMinimum, exclusiveMaximum (numeric, draft 6+). A bounded value is
//    written as a plain decimal without exponent, at most 18 integer and 15 fraction digits, so it is compared
//    exactly as an integer count of 1e-15 units; bounds finer than that are rounded inward.
// Immutable once built, so requests share it freely.
class JsonGrammar {
public:
    // response_format {"type":"json_object"}: any JSON object at the root.
    static std::shared_ptr<const JsonGrammar> any_object();
    // Throws JsonSchemaError for unsupported or contradictory schemas, and for $ref recursion that never passes
    // through an object or array ({"$ref":"#"}, A -> B -> A).
    static std::shared_ptr<const JsonGrammar> from_schema(const Json& schema);

    enum class Kind : uint8_t { Object, Array, String, Number, Integer, Literal, Union };
    // Two's complement 128-bit value split for the header (it is also compiled by nvcc): hi << 64 | lo.
    struct Scaled {
        int64_t hi = 0;
        uint64_t lo = 0;
    };
    // Deterministic automaton over Unicode code points (surrogates excluded); state 0 starts. Every state can still
    // reach an accepting one, so a missing edge is the only way to fail.
    struct StringDfa {
        struct Edge {
            uint32_t lo, hi; // inclusive code point range
            int32_t to;
        };
        std::vector<uint32_t> first; // [states + 1]: state s owns edges[first[s] .. first[s + 1]), sorted by lo
        std::vector<Edge> edges;
        std::vector<uint8_t> accept;
        std::vector<int32_t> ascii;  // [states * 128]: target per ASCII code point, -1 none
        std::vector<uint8_t> total;  // every state reachable from here (itself included) takes every code point
        int32_t states() const { return static_cast<int32_t>(accept.size()); }
    };
    struct StringSpec {
        int32_t min_len = 0, max_len = -1; // code points; -1: unbounded
        bool any_text = true;              // no format / pattern: dfa is unused
        StringDfa dfa;
        // With both a dfa and a length bound: bit L of state s's row says an accepting state is exactly L code
        // points away. Rows stop at reach_cap (see json_grammar.cpp for why that bound is exact).
        int32_t reach_cap = -1;            // -1: no rows, length is checked against max_len alone
        int32_t reach_words = 0;
        int32_t max_minrem = 0;            // longest of the states' shortest distances to acceptance
        std::vector<uint64_t> reach;
    };
    struct Node {
        Kind kind = Kind::Union;
        // Object: properties sorted by their JSON-quoted name ("\"name\"", escaped like json_escape)
        std::vector<std::string> qkeys;
        std::vector<int32_t> prop_nodes;
        uint64_t required = 0;      // bit i: qkeys[i] is required
        int32_t additional = -1;    // node for undeclared keys, -1: none allowed
        int32_t items = -1;         // Array
        std::vector<std::string> literals; // Literal: compact JSON texts, sorted and unique
        std::vector<int32_t> alts;  // Union
        int32_t min_count = 0, max_count = -1; // Array: items, Object: properties; -1: unbounded
        int32_t str = -1;           // String: index into strings(), -1: any string
        bool bounded = false;       // Number / Integer: value in [num_lo, num_hi], in 1e-15 units
        Scaled num_lo, num_hi;
    };

    const std::vector<Node>& nodes() const { return nodes_; }
    const std::vector<StringSpec>& strings() const { return strings_; }
    int32_t root() const { return root_; }

    // Built-in nodes every grammar starts with.
    static constexpr int32_t kAny = 0, kAnyObject = 1, kAnyArray = 2, kString = 3, kNumber = 4, kBool = 5, kNull = 6;

private:
    friend class SchemaCompiler;
    JsonGrammar();
    std::vector<Node> nodes_;
    std::vector<StringSpec> strings_;
    int32_t root_ = kAny;
};

class TokenVocab;

// Incremental matcher over UTF-8 bytes: a set of pushdown stacks (one per live union alternative). Every
// accepted prefix can still be completed to a value of the grammar (no dead ends), whitespace runs between
// tokens are capped and nothing (not even whitespace) is accepted after a closed root value, so constrained
// decoding always terminates in a clean stop.
class JsonMatcher {
public:
    explicit JsonMatcher(std::shared_ptr<const JsonGrammar> g);
    JsonMatcher(const JsonMatcher&);
    JsonMatcher& operator=(const JsonMatcher&);
    ~JsonMatcher();

    // All-or-nothing: on false the state is unchanged.
    bool advance(const char* p, size_t n);
    bool advance(const std::string& s) { return advance(s.data(), s.size()); }
    // Would these bytes be accepted? (no state change)
    bool accepts(const char* p, size_t n) const;
    bool accepts(const std::string& s) const { return accepts(s.data(), s.size()); }
    // The bytes so far form a complete root value (the output may end here).
    bool can_finish() const;
    // Every live thread is inside unrestricted string content (outside an escape): any byte >= 0x20 other than
    // '"' and '\\' is accepted there, which lets the token mask skip simulating plain tokens. False inside a string
    // with a length bound, format or pattern.
    bool in_free_string() const;

    struct Impl;

private:
    friend void json_allowed_tokens(const JsonMatcher& m, const TokenVocab& vocab, std::vector<int32_t>& allowed);
    std::unique_ptr<Impl> impl_;
};

// Per-vocabulary byte cache for token masking, built once per tokenizer.
class TokenVocab {
public:
    static std::shared_ptr<const TokenVocab> get(const InklingTokenizer& tok);

    int32_t size() const { return static_cast<int32_t>(offsets_.size()) - 1; }
    const char* bytes(int32_t id) const { return blob_.data() + offsets_[id]; }
    size_t length(int32_t id) const { return offsets_[id + 1] - offsets_[id]; }

    std::vector<uint32_t> offsets_;   // [size + 1]; special tokens have length 0
    std::string blob_;
    std::vector<int32_t> plain_;      // ids without '"', '\\' or control bytes (valid anywhere inside a free string)
    std::vector<int32_t> nonplain_;   // other non-special, non-empty ids
    // Byte trie of plain_ in preorder (node 0 is the root): a node's subtree is [i, trie_end_[i]), its tokens are
    // plain_sorted_[trie_tok_[i] .. trie_tok_[i + 1]).
    std::vector<int32_t> plain_sorted_;
    std::vector<uint8_t> trie_byte_;
    std::vector<uint16_t> trie_depth_;
    std::vector<int32_t> trie_end_;
    std::vector<int32_t> trie_tok_;     // [nodes + 1]
    // Plain ids that are valid UTF-8 from a character boundary (possibly ending inside a sequence), with the code
    // points each one starts: inside a length-only bounded string these are the plain tokens that fit.
    std::vector<int32_t> plain_utf8_;
    std::vector<uint16_t> plain_utf8_cps_;
    size_t max_plain_len_ = 0;
    std::array<std::vector<int32_t>, 256> by_first_; // non-special, non-empty ids grouped by first byte
};

// Appends every non-special token id whose bytes the matcher accepts. Exact: no invalid token is ever listed
// and no valid one is missed (single-byte first-byte filter, then full simulation of the survivors). Inside a
// bounded string, plain tokens are decided on the string state alone: by length when the pattern cannot fail, else
// by walking the token trie (memoized per DFA state while the length bounds cannot bite).
void json_allowed_tokens(const JsonMatcher& m, const TokenVocab& vocab, std::vector<int32_t>& allowed);

} // namespace inkling
