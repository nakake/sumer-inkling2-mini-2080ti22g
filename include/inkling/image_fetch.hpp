#pragma once

// Opt-in fetcher for http(s):// image URLs (`--allow-image-urls`). A URL in a request makes the server open an
// outbound connection, so every hop is SSRF-checked: the host is resolved once, every resolved address must be
// public, and the socket connects to that exact address (no second lookup a rebinding DNS server could change).

#include "image_decode.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

struct sockaddr;

namespace inkling {

struct ImageFetchConfig {
    bool enabled = false;                // off: http(s) image URLs are rejected with 400
    int timeout_sec = 15;                // whole fetch, redirects included (DNS, connect, TLS, headers, body)
    int max_redirects = 5;
    size_t max_bytes = kMaxImageBytes;   // body cap
    // Test-only: lets the unit tests fetch from a loopback server. Never set from the CLI.
    bool allow_private_ips = false;
};

class ImageFetchError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct FetchUrl {
    bool https = false;
    std::string host;   // lower-cased; IPv6 literals without brackets
    bool host_is_ip = false;
    uint16_t port = 0;  // explicit or the scheme default
    std::string target; // origin-form request target: path + query, never empty, fragment dropped
};

constexpr size_t kMaxFetchUrlBytes = 8192;
constexpr size_t kMaxFetchHeaderBytes = 16 * 1024;

// http/https only (case-insensitive). Throws ImageFetchError for any other scheme, userinfo, bytes <= 0x20,
// 0x7F, non-ASCII or '\', an empty / malformed host, a port outside 1..65535 and URLs over kMaxFetchUrlBytes.
FetchUrl parse_fetch_url(const std::string& url);
// Resolves a Location header (absolute, scheme-relative, absolute-path or relative) against `base`.
std::string resolve_redirect_url(const FetchUrl& base, const std::string& location);

// False for loopback, private, link-local (cloud metadata), CGNAT, documentation, benchmark, multicast,
// reserved and unspecified ranges; IPv4-mapped / NAT64 / 6to4 IPv6 addresses are judged by the embedded IPv4.
bool is_public_ipv4(uint32_t addr_host_order);
bool is_public_ipv6(const uint8_t addr[16]);
bool is_public_ip(const sockaddr* sa); // AF_INET / AF_INET6 only; other families are not public

// Downloads the image bytes (status 200, image-like Content-Type) following up to cfg.max_redirects redirects.
// Throws ImageFetchError with a client-presentable message on any failure.
std::vector<uint8_t> fetch_image_url(const std::string& url, const ImageFetchConfig& cfg);

} // namespace inkling
