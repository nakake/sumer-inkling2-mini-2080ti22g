#pragma once
// API-key (Bearer) authentication helpers and the post-SSE-begin error guard for the HTTP server.

#include "openai_api.hpp"

#include <cctype>
#include <cstdint>
#include <cstring>
#include <exception>
#include <string>
#include <utility>

namespace inkling {

// Runtime depends only on max(a.size(), b.size()), not on where the first mismatch is, so the API key cannot be
// recovered byte by byte from response timing. volatile keeps the compiler from turning the loop into memcmp.
inline bool constant_time_equals(const std::string& a, const std::string& b) {
    const size_t n = a.size() > b.size() ? a.size() : b.size();
    volatile uint8_t acc = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t x = i < a.size() ? static_cast<uint8_t>(a[i]) : 0;
        const uint8_t y = i < b.size() ? static_cast<uint8_t>(b[i]) : 0;
        acc = static_cast<uint8_t>(acc | (x ^ y));
    }
    const size_t len_diff = a.size() ^ b.size();
    return (len_diff == 0) & (acc == 0);
}

// Header names are lower-cased by parse_header_fields. Two Authorization headers are rejected rather than picking
// one: proxies and the server could otherwise disagree on which credential was checked.
inline bool check_bearer_auth(const HttpHeaders& headers, const std::string& expected_key) {
    if (expected_key.empty()) return true;
    const std::string* value = nullptr;
    int count = 0;
    for (const auto& [name, v] : headers) {
        if (name == "authorization") {
            ++count;
            value = &v;
        }
    }
    if (count != 1) return false;

    const std::string& s = *value;
    static constexpr char kScheme[] = "bearer";
    const size_t scheme_len = sizeof(kScheme) - 1;
    if (s.size() <= scheme_len) return false;
    for (size_t i = 0; i < scheme_len; ++i) {
        if (std::tolower(static_cast<unsigned char>(s[i])) != kScheme[i]) return false;
    }
    if (s[scheme_len] != ' ') return false;

    size_t begin = scheme_len;
    while (begin < s.size() && (s[begin] == ' ' || s[begin] == '\t')) ++begin;
    size_t end = s.size();
    while (end > begin && (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\r')) --end;
    if (begin == end) return false;
    const std::string token = s.substr(begin, end - begin);
    if (token.find_first_of(" \t") != std::string::npos) return false;
    return constant_time_equals(token, expected_key);
}

// CORS preflight carries no credentials, and health probes from load balancers usually cannot send them.
inline bool is_auth_exempt_request(const std::string& method, const std::string& path) {
    if (method == "OPTIONS") return true;
    return (method == "GET" || method == "HEAD") && (path == "/health" || path == "/v1/health");
}

struct SseGuardResult {
    bool streamed = false;
    bool close_conn = false;
    std::string error_msg;
};

// Once the "HTTP/1.1 200" SSE header is on the wire, an exception reaching serve_connection would make it write a
// second "HTTP/1.1 500" response into the event stream. This runs the streaming body, reports any failure through
// on_error(message, is_request_error, param) (e.g. as an SSE error event) and never lets an exception escape;
// close_conn tells the caller the stream is in an unknown state and the connection must be dropped.
template <typename Fn, typename OnError>
inline SseGuardResult run_after_sse_begin(bool& sse_started, Fn&& body, OnError&& on_error) {
    sse_started = true;
    try {
        body();
        return {true, false, std::string()};
    } catch (const RequestError& e) {
        try {
            on_error(std::string(e.what()), true, e.param);
        } catch (...) {
        }
        return {true, true, std::string(e.what())};
    } catch (const std::exception& e) {
        try {
            on_error(std::string(e.what()), false, std::string());
        } catch (...) {
        }
        return {true, true, std::string(e.what())};
    } catch (...) {
        try {
            on_error(std::string("unknown streaming error"), false, std::string());
        } catch (...) {
        }
        return {true, true, std::string("unknown streaming error")};
    }
}

} // namespace inkling
