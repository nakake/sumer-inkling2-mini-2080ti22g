#pragma once

#include "inkling/image_decode.hpp"
#include "inkling/image_fetch.hpp"
#include "inkling/json.hpp"
#include "inkling/openai_api.hpp"
#include "inkling/tokenizer.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace inkling {
namespace image_fetch_test {

using Check = std::function<void(bool, const std::string&)>;

// 3x2 RGB PNG: each row red, green, blue.
inline std::string tiny_png() {
    static const uint8_t b[] = {
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00,
        0x00, 0x03, 0x00, 0x00, 0x00, 0x02, 0x08, 0x02, 0x00, 0x00, 0x00, 0x12, 0x16, 0xF1, 0x4D, 0x00, 0x00, 0x00,
        0x10, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0xF8, 0xCF, 0xC0, 0xC0, 0x00, 0xC1, 0x70, 0x16, 0x00, 0x3B,
        0xD8, 0x05, 0xFB, 0xDE, 0x10, 0x37, 0x65, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60,
        0x82};
    return std::string(reinterpret_cast<const char*>(b), sizeof(b));
}

// Single-threaded HTTP/1.0-style server on 127.0.0.1:<ephemeral>: one connection at a time, the handler maps the
// request path to the raw response bytes; the response "STALL" holds the connection open without answering.
class MockServer {
public:
    using Handler = std::function<std::string(const std::string& path)>;

    explicit MockServer(Handler h) : handler_(std::move(h)) {
        lfd_ = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        int one = 1;
        ::setsockopt(lfd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        a.sin_port = 0;
        ok_ = ::bind(lfd_, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0 && ::listen(lfd_, 16) == 0;
        socklen_t len = sizeof(a);
        ::getsockname(lfd_, reinterpret_cast<sockaddr*>(&a), &len);
        port_ = ntohs(a.sin_port);
        th_ = std::thread([this] { loop(); });
    }
    ~MockServer() {
        stop_ = true;
        th_.join();
        ::close(lfd_);
    }
    bool ok() const { return ok_; }
    int port() const { return port_; }
    int accepts() const { return accepts_.load(); }
    std::string last_request() const { return last_request_; } // read only after the fetch returned
    std::string url(const std::string& path) const { return "http://127.0.0.1:" + std::to_string(port_) + path; }

private:
    Handler handler_;
    int lfd_ = -1;
    int port_ = 0;
    bool ok_ = false;
    std::atomic<bool> stop_{false};
    std::atomic<int> accepts_{0};
    std::string last_request_;
    std::thread th_;

    void loop() {
        while (!stop_) {
            pollfd p{lfd_, POLLIN, 0};
            if (::poll(&p, 1, 20) <= 0) continue;
            const int c = ::accept(lfd_, nullptr, nullptr);
            if (c < 0) continue;
            ++accepts_;
            serve(c);
            ::close(c);
        }
    }

    void serve(int c) {
        std::string req;
        char buf[4096];
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (req.find("\r\n\r\n") == std::string::npos && std::chrono::steady_clock::now() < until && !stop_) {
            pollfd p{c, POLLIN, 0};
            if (::poll(&p, 1, 20) <= 0) continue;
            const ssize_t n = ::recv(c, buf, sizeof(buf), 0);
            if (n <= 0) return;
            req.append(buf, static_cast<size_t>(n));
        }
        last_request_ = req;
        const size_t sp1 = req.find(' ');
        const size_t sp2 = sp1 == std::string::npos ? sp1 : req.find(' ', sp1 + 1);
        const std::string path = sp2 == std::string::npos ? "" : req.substr(sp1 + 1, sp2 - sp1 - 1);
        const std::string resp = handler_(path);
        if (resp == "STALL") {
            while (!stop_) std::this_thread::sleep_for(std::chrono::milliseconds(20));
            return;
        }
        size_t off = 0;
        while (off < resp.size()) {
            const ssize_t n = ::send(c, resp.data() + off, resp.size() - off, MSG_NOSIGNAL);
            if (n <= 0) return; // the client gave up (size cap)
            off += static_cast<size_t>(n);
        }
    }
};

inline std::string ok_response(const std::string& body, const std::string& ct = "image/png") {
    std::string h = "HTTP/1.1 200 OK\r\n";
    if (!ct.empty()) h += "Content-Type: " + ct + "\r\n";
    return h + "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
}

inline std::string chunked_response(const std::string& body, size_t piece = 20) {
    std::string r = "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nTransfer-Encoding: chunked\r\n\r\n";
    for (size_t i = 0; i < body.size(); i += piece) {
        const std::string part = body.substr(i, piece);
        char hex[32];
        std::snprintf(hex, sizeof(hex), "%zx\r\n", part.size());
        r += hex + part + "\r\n";
    }
    return r + "0\r\n\r\n";
}

inline std::string redirect_response(int code, const std::string& location) {
    return "HTTP/1.1 " + std::to_string(code) + " Moved\r\nLocation: " + location +
           "\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
}

inline sockaddr_in6 v6(const char* s) {
    sockaddr_in6 a{};
    a.sin6_family = AF_INET6;
    ::inet_pton(AF_INET6, s, &a.sin6_addr);
    return a;
}

inline sockaddr_in v4(const char* s) {
    sockaddr_in a{};
    a.sin_family = AF_INET;
    ::inet_pton(AF_INET, s, &a.sin_addr);
    return a;
}

// Empty string when the fetch succeeded, else the error message.
inline std::string fetch_error(const std::string& url, const ImageFetchConfig& cfg,
                               std::vector<uint8_t>* out = nullptr) {
    try {
        std::vector<uint8_t> b = fetch_image_url(url, cfg);
        if (out) *out = std::move(b);
        return "";
    } catch (const ImageFetchError& e) {
        return e.what()[0] ? e.what() : "?";
    }
}

inline bool contains(const std::string& s, const char* needle) { return s.find(needle) != std::string::npos; }

inline void test_url_parsing(const Check& check) {
    auto rejects = [](const std::string& u) {
        try {
            parse_fetch_url(u);
            return false;
        } catch (const ImageFetchError&) {
            return true;
        }
    };
    const FetchUrl a = parse_fetch_url("http://Example.COM/a/b.png?x=1#frag");
    check(!a.https && a.host == "example.com" && a.port == 80 && a.target == "/a/b.png?x=1" && !a.host_is_ip,
          "fetch url: http default port, lower-cased host, fragment dropped");
    const FetchUrl b = parse_fetch_url("HTTPS://cdn.example.com:8443");
    check(b.https && b.port == 8443 && b.target == "/", "fetch url: https explicit port, empty path -> /");
    check(parse_fetch_url("https://example.com?q").target == "/?q", "fetch url: query without path");
    check(parse_fetch_url("https://example.com/").port == 443, "fetch url: https default port 443");
    const FetchUrl c = parse_fetch_url("http://[::1]:8080/x");
    check(c.host == "::1" && c.host_is_ip && c.port == 8080 && c.target == "/x", "fetch url: IPv6 literal + port");
    check(parse_fetch_url("http://[2606:4700::1111]/").host == "2606:4700::1111", "fetch url: IPv6 literal no port");
    check(parse_fetch_url("http://93.184.216.34/i.png").host_is_ip, "fetch url: IPv4 literal");
    check(parse_fetch_url("http://h:65535/").port == 65535, "fetch url: port 65535");
    for (const char* bad : {"file:///etc/passwd", "ftp://example.com/a.png", "gopher://example.com/",
                            "data:image/png;base64,AAAA", "//example.com/a.png", "example.com/a.png",
                            "javascript:alert(1)", "httpx://example.com/"}) {
        check(rejects(bad), std::string("fetch url: rejects scheme ") + bad);
    }
    for (const char* bad : {"http://user:pass@example.com/", "http://user@example.com/", "http://a@127.0.0.1/"}) {
        check(rejects(bad), std::string("fetch url: rejects credentials ") + bad);
    }
    check(rejects("http://example.com/a\r\nHost: evil"), "fetch url: rejects CRLF");
    check(rejects("http://example.com/a b.png"), "fetch url: rejects space");
    check(rejects("http://example.com/a\tb"), "fetch url: rejects tab");
    check(rejects(std::string("http://example.com/a\0b", 22)), "fetch url: rejects NUL");
    check(rejects("http://exa\xC3\xA9mple.com/"), "fetch url: rejects non-ASCII");
    check(rejects("http://example.com\\@evil.com/"), "fetch url: rejects backslash");
    check(rejects("http:///a.png") && rejects("http://:80/") && rejects("https://"), "fetch url: rejects empty host");
    check(rejects("http://example.com:0/"), "fetch url: rejects port 0");
    check(rejects("http://example.com:65536/") && rejects("http://example.com:99999999/"), "fetch url: rejects port > 65535");
    check(rejects("http://example.com:/") && rejects("http://example.com:8a/") && rejects("http://example.com:-1/"),
          "fetch url: rejects malformed port");
    check(rejects("http://::1/") && rejects("http://[::1/") && rejects("http://[::1]x/") && rejects("http://[zz]/") &&
              rejects("http://[fe80::1%25eth0]/"),
          "fetch url: rejects malformed IPv6 host");
    check(rejects("http://exa%6dple.com/"), "fetch url: rejects percent-encoded host");
    std::string longu = "http://example.com/" + std::string(kMaxFetchUrlBytes, 'a');
    check(rejects(longu), "fetch url: rejects URL over 8192 bytes");
    check(!rejects("http://example.com/" + std::string(kMaxFetchUrlBytes - 19, 'a')), "fetch url: accepts 8192 bytes");

    const FetchUrl base = parse_fetch_url("http://h.test:8080/dir/sub/img.png?q=1");
    check(resolve_redirect_url(base, "https://other.test/x.png") == "https://other.test/x.png", "redirect: absolute");
    check(resolve_redirect_url(base, "//cdn.test/x") == "http://cdn.test/x", "redirect: scheme-relative");
    check(resolve_redirect_url(base, "/root.png") == "http://h.test:8080/root.png", "redirect: absolute path");
    check(resolve_redirect_url(base, "next.png") == "http://h.test:8080/dir/sub/next.png", "redirect: relative path");
    check(resolve_redirect_url(base, "../up.png") == "http://h.test:8080/dir/up.png", "redirect: ../ segment");
    check(resolve_redirect_url(base, "./a/../b/.?k=/../x") == "http://h.test:8080/dir/sub/b/?k=/../x",
          "redirect: dot segments removed from the path only");
    check(resolve_redirect_url(base, "/../../etc/x") == "http://h.test:8080/etc/x", "redirect: .. clamps at root");
    check(resolve_redirect_url(base, "?r=2") == "http://h.test:8080/dir/sub/img.png?r=2", "redirect: query only");
    check(resolve_redirect_url(parse_fetch_url("http://[::1]:81/a"), "/b") == "http://[::1]:81/b",
          "redirect: IPv6 origin keeps brackets");
    check(resolve_redirect_url(base, "file:///etc/passwd") == "file:///etc/passwd" &&
              rejects(resolve_redirect_url(base, "file:///etc/passwd")),
          "redirect: file: target is passed through to (and rejected by) the URL parser");
}

inline void test_ip_classifier(const Check& check) {
    for (const char* ip : {"0.0.0.0", "0.1.2.3", "10.0.0.1", "10.255.255.255", "100.64.0.1", "100.127.255.255",
                           "127.0.0.1", "127.255.255.254", "169.254.169.254", "169.254.0.1", "172.16.0.1",
                           "172.20.1.1", "172.31.255.255", "192.0.0.1", "192.0.2.1", "192.88.99.1", "192.168.0.1",
                           "192.168.255.255", "198.18.0.1", "198.19.255.255", "198.51.100.7", "203.0.113.9",
                           "224.0.0.1", "239.255.255.250", "240.0.0.1", "255.255.255.255"}) {
        const sockaddr_in a = v4(ip);
        check(!is_public_ip(reinterpret_cast<const sockaddr*>(&a)), std::string("ssrf: blocks ") + ip);
    }
    for (const char* ip : {"1.1.1.1", "8.8.8.8", "93.184.216.34", "172.15.255.255", "172.32.0.1", "100.63.255.255",
                           "100.128.0.1", "198.17.255.255", "198.20.0.1", "223.255.255.255", "11.0.0.1"}) {
        const sockaddr_in a = v4(ip);
        check(is_public_ip(reinterpret_cast<const sockaddr*>(&a)), std::string("ssrf: allows ") + ip);
    }
    for (const char* ip : {"::", "::1", "::127.0.0.1", "::ffff:127.0.0.1", "::ffff:169.254.169.254", "::ffff:10.1.2.3",
                           "::ffff:192.168.1.1", "64:ff9b::10.0.0.1", "64:ff9b::127.0.0.1", "64:ff9b:1::1",
                           "fc00::1", "fd12::1", "fdff:ffff::1", "fe80::1", "febf::1", "fec0::1", "ff02::1",
                           "ff05::2", "2001:db8::1", "2001:db8:ffff::1", "100::1", "100::ffff:1",
                           "2002:7f00:1::1", "2002:a9fe:a9fe::1", "2001::1", "4000::1", "8000::1"}) {
        const sockaddr_in6 a = v6(ip);
        check(!is_public_ip(reinterpret_cast<const sockaddr*>(&a)), std::string("ssrf: blocks ") + ip);
    }
    for (const char* ip : {"2606:4700::1111", "2001:4860:4860::8888", "::ffff:8.8.8.8", "64:ff9b::1.1.1.1",
                           "2002:0808:0808::1", "2a00:1450::1"}) {
        const sockaddr_in6 a = v6(ip);
        check(is_public_ip(reinterpret_cast<const sockaddr*>(&a)), std::string("ssrf: allows ") + ip);
    }
    sockaddr un{};
    un.sa_family = AF_UNIX;
    check(!is_public_ip(&un) && !is_public_ip(nullptr), "ssrf: non-IP families are not public");
}

inline void test_loopback_fetches(const Check& check) {
    const std::string png = tiny_png();
    int port = 0;
    MockServer srv([&](const std::string& path) -> std::string {
        if (path == "/img.png") return ok_response(png);
        if (path == "/octet") return ok_response(png, "application/octet-stream");
        if (path == "/noct") return ok_response(png, "");
        if (path == "/chunked.png") return chunked_response(png);
        if (path == "/eof.png") return "HTTP/1.1 200 OK\r\nContent-Type: image/png; charset=binary\r\n\r\n" + png;
        if (path == "/early-hints") {
            return "HTTP/1.1 103 Early Hints\r\nLink: </x>\r\n\r\n" + ok_response(png);
        }
        if (path == "/abs") return redirect_response(302, "http://127.0.0.1:" + std::to_string(port) + "/img.png");
        if (path == "/dir/rel") return redirect_response(302, "../img.png");
        if (path == "/rel") return redirect_response(301, "img.png");
        if (path == "/s303") return redirect_response(303, "/chunked.png");
        if (path == "/s307") return redirect_response(307, "/img.png");
        if (path == "/s308") return redirect_response(308, "/img.png");
        if (path.size() >= 3 && path.compare(0, 2, "/c") == 0) { // /cN: N more redirects, then the image
            const int n = std::atoi(path.c_str() + 2);
            return n == 0 ? ok_response(png) : redirect_response(302, "/c" + std::to_string(n - 1));
        }
        if (path == "/loop") return redirect_response(302, "/loop");
        if (path == "/file") return redirect_response(302, "file:///etc/passwd");
        if (path == "/gopher") return redirect_response(302, "gopher://127.0.0.1/");
        if (path == "/noloc") return "HTTP/1.1 302 Found\r\nContent-Length: 0\r\n\r\n";
        if (path == "/404") return "HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\nContent-Length: 3\r\n\r\nno!";
        if (path == "/500") return "HTTP/1.1 500 Oops\r\nContent-Length: 0\r\n\r\n";
        if (path == "/html") return ok_response("<html>hi</html>", "text/html; charset=utf-8");
        if (path == "/json") return ok_response("{}", "application/json");
        if (path == "/text") return ok_response("hello", "text/plain");
        if (path == "/empty") return ok_response("");
        if (path == "/bigcl") return "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: 100000\r\n\r\n";
        if (path == "/bigstream") return "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\n\r\n" + std::string(4096, 'x');
        if (path == "/bigchunk") return chunked_response(std::string(4096, 'x'), 512);
        if (path == "/truncated") return "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: 500\r\n\r\nabc";
        if (path == "/badchunk") return "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\nabc\r\n0\r\n\r\n";
        if (path == "/gzip") return "HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nContent-Length: 3\r\n\r\nabc";
        if (path == "/both") {
            return "HTTP/1.1 200 OK\r\nContent-Length: 3\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n";
        }
        if (path == "/hugeheaders") return "HTTP/1.1 200 OK\r\nX-Pad: " + std::string(20000, 'a') + "\r\n\r\n";
        if (path == "/garbage") return "SSH-2.0-OpenSSH\r\n\r\n";
        if (path == "/stall") return "STALL";
        return "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n";
    });
    port = srv.port();
    check(srv.ok() && port > 0, "mock server listens on 127.0.0.1");
    if (!srv.ok()) return;

    // Production defaults: loopback is refused before any connection is opened.
    ImageFetchConfig prod;
    prod.enabled = true;
    std::string err = fetch_error(srv.url("/img.png"), prod);
    check(contains(err, "SSRF") && srv.accepts() == 0, "ssrf: 127.0.0.1 blocked before connecting");
    err = fetch_error("http://localhost:" + std::to_string(port) + "/img.png", prod);
    check(contains(err, "SSRF") && srv.accepts() == 0, "ssrf: localhost blocked before connecting");
    err = fetch_error("http://[::1]:" + std::to_string(port) + "/img.png", prod);
    check(contains(err, "SSRF"), "ssrf: [::1] blocked");
    err = fetch_error("http://169.254.169.254/latest/meta-data/", prod);
    check(contains(err, "SSRF"), "ssrf: cloud metadata address blocked");
    err = fetch_error("http://2130706433:" + std::to_string(port) + "/img.png", prod);
    check(!err.empty() && srv.accepts() == 0, "ssrf: decimal-encoded loopback never connects");

    ImageFetchConfig cfg; // test-only: loopback allowed
    cfg.enabled = true;
    cfg.allow_private_ips = true;
    cfg.timeout_sec = 5;

    std::vector<uint8_t> got;
    check(fetch_error(srv.url("/img.png"), cfg, &got).empty() && std::string(got.begin(), got.end()) == png,
          "fetch: Content-Length body");
    const std::string req = srv.last_request();
    const std::string host_line = "\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\n";
    check(contains(req, "GET /img.png HTTP/1.1\r\n") && contains(req, host_line.c_str()) &&
              contains(req, "\r\nConnection: close\r\n") && contains(req, "\r\nAccept: image/*\r\n") &&
              contains(req, "\r\nUser-Agent: sumer-inkling2-mini-2080ti22g\r\n"),
          "fetch: request line and headers");
    got.clear();
    check(fetch_error(srv.url("/chunked.png"), cfg, &got).empty() && std::string(got.begin(), got.end()) == png,
          "fetch: chunked body");
    got.clear();
    check(fetch_error(srv.url("/eof.png"), cfg, &got).empty() && std::string(got.begin(), got.end()) == png,
          "fetch: EOF-delimited body");
    check(fetch_error(srv.url("/octet"), cfg).empty(), "fetch: application/octet-stream accepted");
    check(fetch_error(srv.url("/noct"), cfg).empty(), "fetch: missing Content-Type accepted");
    check(fetch_error(srv.url("/early-hints"), cfg).empty(), "fetch: interim 103 skipped");

    got.clear();
    check(fetch_error(srv.url("/abs"), cfg, &got).empty() && got.size() == png.size(), "redirect: absolute 302");
    check(fetch_error(srv.url("/rel"), cfg).empty(), "redirect: relative 301");
    check(fetch_error(srv.url("/dir/rel"), cfg).empty(), "redirect: ../ relative");
    check(fetch_error(srv.url("/s303"), cfg).empty() && fetch_error(srv.url("/s307"), cfg).empty() &&
              fetch_error(srv.url("/s308"), cfg).empty(),
          "redirect: 303 / 307 / 308");
    check(fetch_error(srv.url("/c5"), cfg).empty(), "redirect: exactly 5 hops allowed");
    err = fetch_error(srv.url("/c6"), cfg);
    check(contains(err, "redirects"), "redirect: 6 hops rejected");
    check(contains(fetch_error(srv.url("/loop"), cfg), "redirects"), "redirect: loop rejected");
    check(contains(fetch_error(srv.url("/file"), cfg), "scheme"), "redirect: file:// target rejected");
    check(contains(fetch_error(srv.url("/gopher"), cfg), "scheme"), "redirect: gopher:// target rejected");
    check(contains(fetch_error(srv.url("/noloc"), cfg), "Location"), "redirect: missing Location rejected");

    check(contains(fetch_error(srv.url("/404"), cfg), "HTTP 404"), "fetch: 404 rejected");
    check(contains(fetch_error(srv.url("/500"), cfg), "HTTP 500"), "fetch: 500 rejected");
    check(contains(fetch_error(srv.url("/html"), cfg), "text/html"), "fetch: text/html rejected");
    check(contains(fetch_error(srv.url("/json"), cfg), "application/json"), "fetch: application/json rejected");
    check(contains(fetch_error(srv.url("/text"), cfg), "text/plain"), "fetch: text/plain rejected");
    check(contains(fetch_error(srv.url("/empty"), cfg), "empty"), "fetch: empty body rejected");
    check(contains(fetch_error(srv.url("/truncated"), cfg), "truncated"), "fetch: short Content-Length body rejected");
    check(contains(fetch_error(srv.url("/badchunk"), cfg), "chunked"), "fetch: malformed chunked body rejected");
    check(contains(fetch_error(srv.url("/gzip"), cfg), "Content-Encoding"), "fetch: gzip body rejected");
    check(contains(fetch_error(srv.url("/both"), cfg), "both"), "fetch: Content-Length + chunked rejected");
    check(contains(fetch_error(srv.url("/hugeheaders"), cfg), "headers are too large"), "fetch: 16 KiB header cap");
    check(contains(fetch_error(srv.url("/garbage"), cfg), "malformed"), "fetch: non-HTTP response rejected");

    ImageFetchConfig small = cfg;
    small.max_bytes = 1024;
    check(fetch_error(srv.url("/img.png"), small).empty(), "size cap: small image passes");
    check(contains(fetch_error(srv.url("/bigcl"), small), "limit"), "size cap: Content-Length over max rejected early");
    check(contains(fetch_error(srv.url("/bigstream"), small), "limit"), "size cap: streamed body over max rejected");
    check(contains(fetch_error(srv.url("/bigchunk"), small), "limit"), "size cap: chunked body over max rejected");

    ImageFetchConfig quick = cfg;
    quick.timeout_sec = 1;
    const auto t0 = std::chrono::steady_clock::now();
    err = fetch_error(srv.url("/stall"), quick);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    check(contains(err, "timed out") && secs >= 0.9 && secs < 3.0, "timeout: stalled server aborted at the deadline");
}

inline void test_chat_request_integration(const InklingTokenizer& tok, const Check& check) {
    auto status_of = [](const std::function<void()>& fn, std::string* msg = nullptr) {
        try {
            fn();
        } catch (const RequestError& e) {
            if (msg) *msg = e.what();
            return e.status;
        }
        return 0;
    };
    auto req_for = [](const std::string& url) {
        return parse_json(R"({"messages":[{"role":"user","content":[{"type":"text","text":"what is this?"},)"
                          R"({"type":"image_url","image_url":{"url":")" + url + R"("}}]}]})");
    };
    const Json remote = req_for("https://example.com/a.png");
    std::string msg;
    check(status_of([&] { parse_chat_request(remote, true); }, &msg) == 400 && contains(msg, "data:image/") &&
              contains(msg, "--allow-image-urls"),
          "chat: https URL rejected (400) without fetch config");
    ImageFetchConfig off;
    check(status_of([&] { parse_chat_request(remote, true, &off); }) == 400, "chat: https URL rejected when disabled");
    check(status_of([&] { parse_chat_request(req_for("HTTP://example.com/a.png"), true, &off); }) == 400,
          "chat: upper-case HTTP URL rejected when disabled");
    check(status_of([&] { parse_chat_request(req_for("file:///etc/passwd"), true); }) == 400,
          "chat: file URL rejected");

    const std::string png = tiny_png();
    MockServer srv([&](const std::string& path) -> std::string {
        if (path == "/img.png") return ok_response(png);
        return "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n";
    });
    ImageFetchConfig on;
    on.enabled = true;
    msg.clear();
    check(status_of([&] { parse_chat_request(req_for(srv.url("/img.png")), true, &on); }, &msg) == 400 &&
              contains(msg, "SSRF") && srv.accepts() == 0,
          "chat: enabled fetch still refuses loopback (400, SSRF)");
    on.allow_private_ips = true;
    ChatRequest cr;
    check(status_of([&] { cr = parse_chat_request(req_for(srv.url("/img.png")), true, &on); }) == 0 &&
              cr.images.size() == 1,
          "chat: fetched image attached to the request");
    if (cr.images.size() == 1) {
        bool decoded = false;
        try {
            const DecodedImage img = decode_image_bytes(cr.images[0].data(), cr.images[0].size());
            decoded = img.width == 3 && img.height == 2 && img.rgb.size() == 18 && img.rgb[0] == 255 &&
                      img.rgb[4] == 255 && img.rgb[8] == 255;
        } catch (const std::exception&) {
        }
        check(decoded, "chat: fetched PNG decodes via decode_image_bytes");
    }
    check(!cr.messages.empty() && cr.messages[0].parts.size() == 2 &&
              cr.messages[0].parts[1].type == ChatContentPart::Type::Image,
          "chat: image part recorded");
    check(status_of([&] { parse_chat_request(req_for(srv.url("/missing.png")), true, &on); }) == 400,
          "chat: fetch error mapped to 400");
    check(status_of([&] { parse_chat_request(req_for(srv.url("/img.png")), false, &on); }) == 400,
          "chat: remote URL still needs vision enabled");
    (void)tok;
}

} // namespace image_fetch_test

inline void test_image_fetch(const InklingTokenizer& tok, const std::function<void(bool, const std::string&)>& check) {
    std::printf("[image url fetch & ssrf]\n");
    image_fetch_test::test_url_parsing(check);
    image_fetch_test::test_ip_classifier(check);
    image_fetch_test::test_loopback_fetches(check);
    image_fetch_test::test_chat_request_integration(tok, check);
}

} // namespace inkling
