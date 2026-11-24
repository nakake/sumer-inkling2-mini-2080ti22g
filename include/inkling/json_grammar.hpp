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
// through nested allOf and $ref; properties / required unioned, the most restrictive additionalProperties wins),
// local $ref ("#", "#/$defs/..", "#/definitions/.."), recursion through $ref inside an object or array. Other keywords
// (pattern, minLength, format, ...) are not enforced. enum / const values must be produced in compact form
// (json_dump of the schema value). Immutable once built, so requests share it freely.
class JsonGrammar {
public:
    // response_format {"type":"json_object"}: any JSON object at the root.
    static std::shared_ptr<const JsonGrammar> any_object();
    // Throws JsonSchemaError for unsupported or contradictory schemas, and for $ref recursion that never passes
    // through an object or array ({"$ref":"#"}, A -> B -> A).
    static std::shared_ptr<const JsonGrammar> from_schema(const Json& schema);

    enum class Kind : uint8_t { Object, Array, String, Number, Integer, Literal, Union };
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
    };

    const std::vector<Node>& nodes() const { return nodes_; }
    int32_t root() const { return root_; }

    // Built-in nodes every grammar starts with.
    static constexpr int32_t kAny = 0, kAnyObject = 1, kAnyArray = 2, kString = 3, kNumber = 4, kBool = 5, kNull = 6;

private:
    friend class SchemaCompiler;
    JsonGrammar();
    std::vector<Node> nodes_;
    int32_t root_ = kAny;
};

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
    // '"' and '\\' is accepted there, which lets the token mask skip simulating plain tokens.
    bool in_free_string() const;

    struct Impl;

private:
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
    std::array<std::vector<int32_t>, 256> by_first_; // non-special, non-empty ids grouped by first byte
};

// Appends every non-special token id whose bytes the matcher accepts. Exact: no invalid token is ever listed
// and no valid one is missed (single-byte first-byte filter, then full simulation of the survivors).
void json_allowed_tokens(const JsonMatcher& m, const TokenVocab& vocab, std::vector<int32_t>& allowed);

} // namespace inkling
