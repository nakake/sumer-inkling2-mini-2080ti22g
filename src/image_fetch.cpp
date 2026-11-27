#include "inkling/image_fetch.hpp"

#include "inkling/openai_api.hpp" // ChunkedDecoder, parse_header_fields

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>

#ifdef INKLING_HAVE_OPENSSL
#include <openssl/err.h>
#include <openssl/ssl.h>
#include <openssl/x509v3.h>
#endif

namespace inkling {

namespace {

using Clock = std::chrono::steady_clock;

char lower_c(char c) { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c; }

std::string lower(std::string s) {
    for (char& c : s) c = lower_c(c);
    return s;
}

bool istarts_with(const std::string& s, const char* prefix) {
    const size_t n = std::strlen(prefix);
    if (s.size() < n) return false;
    for (size_t i = 0; i < n; ++i) {
        if (lower_c(s[i]) != prefix[i]) return false;
    }
    return true;
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t')) --b;
    return s.substr(a, b - a);
}

bool is_digits(const std::string& s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
}

bool host_char_ok(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '-' ||
           c == '_';
}

uint16_t default_port(bool https) { return https ? 443 : 80; }

std::string host_header(const FetchUrl& u) {
    std::string h = u.host.find(':') != std::string::npos ? "[" + u.host + "]" : u.host;
    if (u.port != default_port(u.https)) h += ":" + std::to_string(u.port);
    return h;
}

std::string origin_of(const FetchUrl& u) { return std::string(u.https ? "https://" : "http://") + host_header(u); }

bool in_v4(uint32_t a, uint32_t net, int bits) {
    const uint32_t mask = bits == 0 ? 0u : (~0u << (32 - bits));
    return (a & mask) == net;
}

uint32_t be32_at(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

[[noreturn]] void timed_out() { throw ImageFetchError("image URL fetch timed out"); }

// Waits for `events` on fd until the deadline; false on timeout.
bool wait_fd(int fd, short events, Clock::time_point deadline) {
    while (true) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (left <= 0) return false;
        pollfd p{fd, events, 0};
        const int r = ::poll(&p, 1, static_cast<int>(std::min<long long>(left + 1, 60'000)));
        if (r > 0) return true;
        if (r < 0 && errno != EINTR) throw ImageFetchError("image URL fetch failed: poll error");
    }
}

struct Addr {
    sockaddr_storage ss{};
    socklen_t len = 0;
};

// getaddrinfo cannot be cancelled, so a slow resolver runs on a detached thread that owns its result through
// shared state; on timeout the caller gives up and the thread finishes on its own.
std::vector<Addr> resolve_host(const FetchUrl& u, Clock::time_point deadline) {
    struct State {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        int rc = 0;
        std::vector<Addr> out;
    };
    auto run = [](const std::string& host, const std::string& port, bool numeric, State& st) {
        addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        hints.ai_flags = numeric ? AI_NUMERICHOST : 0;
        addrinfo* res = nullptr;
        const int rc = ::getaddrinfo(host.c_str(), port.c_str(), &hints, &res);
        std::vector<Addr> out;
        for (addrinfo* p = res; rc == 0 && p; p = p->ai_next) {
            if ((p->ai_family != AF_INET && p->ai_family != AF_INET6) || p->ai_addrlen > sizeof(sockaddr_storage)) continue;
            Addr a;
            std::memcpy(&a.ss, p->ai_addr, p->ai_addrlen);
            a.len = p->ai_addrlen;
            out.push_back(a);
        }
        if (res) ::freeaddrinfo(res);
        std::lock_guard<std::mutex> lk(st.mu);
        st.rc = rc;
        st.out = std::move(out);
        st.done = true;
        st.cv.notify_all();
    };
    auto st = std::make_shared<State>();
    const std::string port = std::to_string(u.port);
    if (u.host_is_ip) {
        run(u.host, port, true, *st);
    } else {
        std::thread([st, host = u.host, port, run] { run(host, port, false, *st); }).detach();
    }
    std::unique_lock<std::mutex> lk(st->mu);
    if (!st->cv.wait_until(lk, deadline, [&] { return st->done; })) timed_out();
    if (st->rc != 0 || st->out.empty()) throw ImageFetchError("could not resolve image URL host '" + u.host + "'");
    return st->out;
}

int connect_any(const std::vector<Addr>& addrs, Clock::time_point deadline) {
    const Clock::time_point cdl = std::min(deadline, Clock::now() + std::chrono::seconds(5));
    for (const Addr& a : addrs) {
        const int fd = ::socket(a.ss.ss_family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (fd < 0) continue;
        if (::connect(fd, reinterpret_cast<const sockaddr*>(&a.ss), a.len) == 0) return fd;
        if (errno == EINPROGRESS) {
            if (!wait_fd(fd, POLLOUT, cdl)) {
                ::close(fd);
                if (cdl >= deadline) timed_out();
                throw ImageFetchError("timed out connecting to image URL host");
            }
            int err = 0;
            socklen_t el = sizeof(err);
            if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &el) == 0 && err == 0) return fd;
        }
        ::close(fd);
    }
    throw ImageFetchError("could not connect to image URL host");
}

class Conn {
public:
    enum class Read { Data, Eof, UncleanEof };

    explicit Conn(int fd) : fd_(fd) {}
    Conn(const Conn&) = delete;
    Conn& operator=(const Conn&) = delete;
    ~Conn() {
#ifdef INKLING_HAVE_OPENSSL
        if (ssl_) SSL_free(ssl_);
#endif
        ::close(fd_);
    }

    void start_tls(const FetchUrl& u, Clock::time_point deadline);
    void write_all(const std::string& s, Clock::time_point deadline);
    Read read_some(std::string& out, Clock::time_point deadline);

private:
    int fd_;
#ifdef INKLING_HAVE_OPENSSL
    SSL* ssl_ = nullptr;
    // Drives a non-blocking SSL call: true when it should be retried after the socket became ready.
    bool ssl_wait(int ret, Clock::time_point deadline, int& err);
#endif
};

#ifdef INKLING_HAVE_OPENSSL

SSL_CTX* tls_ctx() {
    static SSL_CTX* ctx = [] {
        SSL_CTX* c = SSL_CTX_new(TLS_client_method());
        if (!c) return c;
        SSL_CTX_set_min_proto_version(c, TLS1_2_VERSION);
        SSL_CTX_set_verify(c, SSL_VERIFY_PEER, nullptr);
        SSL_CTX_set_default_verify_paths(c);
        return c;
    }();
    return ctx;
}

bool Conn::ssl_wait(int ret, Clock::time_point deadline, int& err) {
    err = SSL_get_error(ssl_, ret);
    if (err == SSL_ERROR_WANT_READ || err == SSL_ERROR_WANT_WRITE) {
        if (!wait_fd(fd_, err == SSL_ERROR_WANT_READ ? POLLIN : POLLOUT, deadline)) timed_out();
        return true;
    }
    return false;
}

void Conn::start_tls(const FetchUrl& u, Clock::time_point deadline) {
    SSL_CTX* ctx = tls_ctx();
    if (!ctx || !(ssl_ = SSL_new(ctx))) throw ImageFetchError("TLS is unavailable for image URL fetch");
    SSL_set_fd(ssl_, fd_);
    X509_VERIFY_PARAM* param = SSL_get0_param(ssl_);
    X509_VERIFY_PARAM_set_hostflags(param, X509_CHECK_FLAG_NO_PARTIAL_WILDCARDS);
    const bool ok = u.host_is_ip ? X509_VERIFY_PARAM_set1_ip_asc(param, u.host.c_str()) == 1
                                 : (SSL_set_tlsext_host_name(ssl_, u.host.c_str()) == 1 &&
                                    SSL_set1_host(ssl_, u.host.c_str()) == 1);
    if (!ok) throw ImageFetchError("TLS setup failed for image URL host");
    while (true) {
        ERR_clear_error();
        const int r = SSL_connect(ssl_);
        if (r == 1) break;
        int err = 0;
        if (ssl_wait(r, deadline, err)) continue;
        const long vr = SSL_get_verify_result(ssl_);
        std::string why = vr != X509_V_OK ? X509_verify_cert_error_string(vr) : "handshake error";
        throw ImageFetchError("TLS handshake with image URL host failed: " + why);
    }
}

#else

void Conn::start_tls(const FetchUrl&, Clock::time_point) {
    throw ImageFetchError("https image URLs are not supported (built without OpenSSL)");
}

#endif

void Conn::write_all(const std::string& s, Clock::time_point deadline) {
    size_t off = 0;
    while (off < s.size()) {
#ifdef INKLING_HAVE_OPENSSL
        if (ssl_) {
            ERR_clear_error();
            const int r = SSL_write(ssl_, s.data() + off, static_cast<int>(s.size() - off));
            if (r > 0) {
                off += static_cast<size_t>(r);
                continue;
            }
            int err = 0;
            if (ssl_wait(r, deadline, err)) continue;
            throw ImageFetchError("image URL fetch failed: TLS write error");
        }
#endif
        const ssize_t n = ::send(fd_, s.data() + off, s.size() - off, MSG_NOSIGNAL);
        if (n > 0) {
            off += static_cast<size_t>(n);
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (!wait_fd(fd_, POLLOUT, deadline)) timed_out();
        } else if (!(n < 0 && errno == EINTR)) {
            throw ImageFetchError("image URL fetch failed: connection error while sending request");
        }
    }
}

Conn::Read Conn::read_some(std::string& out, Clock::time_point deadline) {
    char tmp[64 * 1024];
    while (true) {
#ifdef INKLING_HAVE_OPENSSL
        if (ssl_) {
            ERR_clear_error();
            const int r = SSL_read(ssl_, tmp, sizeof(tmp));
            if (r > 0) {
                out.append(tmp, static_cast<size_t>(r));
                return Read::Data;
            }
            int err = 0;
            if (ssl_wait(r, deadline, err)) continue;
            if (err == SSL_ERROR_ZERO_RETURN) return Read::Eof;
            // A peer that closes TCP without close_notify (SSL_ERROR_SYSCALL, or SSL_ERROR_SSL "unexpected eof"
            // in OpenSSL 3) is only acceptable when the body framing already proves completeness.
            if (err == SSL_ERROR_SYSCALL || err == SSL_ERROR_SSL) return Read::UncleanEof;
            throw ImageFetchError("image URL fetch failed: TLS read error");
        }
#endif
        const ssize_t n = ::recv(fd_, tmp, sizeof(tmp), 0);
        if (n > 0) {
            out.append(tmp, static_cast<size_t>(n));
            return Read::Data;
        }
        if (n == 0) return Read::Eof;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            if (!wait_fd(fd_, POLLIN, deadline)) timed_out();
        } else if (errno != EINTR) {
            throw ImageFetchError("image URL fetch failed: connection error while reading response");
        }
    }
}

// Position just past the blank line ending the header block (CRLF or bare LF), or npos.
size_t header_block_end(const std::string& buf, size_t& block_len) {
    const size_t crlf = buf.find("\r\n\r\n");
    const size_t lf = buf.find("\n\n");
    if (crlf == std::string::npos && lf == std::string::npos) return std::string::npos;
    if (lf == std::string::npos || (crlf != std::string::npos && crlf < lf)) {
        block_len = crlf;
        return crlf + 4;
    }
    block_len = lf;
    return lf + 2;
}

// Status code of "HTTP/1.x NNN reason", or -1.
int parse_status_line(const std::string& line) {
    if (line.size() < 12 || line.compare(0, 7, "HTTP/1.") != 0 || line[7] < '0' || line[7] > '9' || line[8] != ' ') {
        return -1;
    }
    for (int i = 9; i < 12; ++i) {
        if (line[i] < '0' || line[i] > '9') return -1;
    }
    if (line.size() > 12 && line[12] != ' ') return -1;
    return std::stoi(line.substr(9, 3));
}

// Value of a header that must not appear with differing values; `present` is false when absent.
std::string single_header(const HttpHeaders& hh, const char* name, bool& present) {
    present = false;
    std::string v;
    for (const auto& [k, val] : hh) {
        if (k != name) continue;
        if (present && val != v) throw ImageFetchError(std::string("image URL response has conflicting ") + name + " headers");
        v = val;
        present = true;
    }
    return v;
}

bool is_redirect(int status) {
    return status == 301 || status == 302 || status == 303 || status == 307 || status == 308;
}

struct HopResult {
    std::string location; // non-empty: redirect
    std::vector<uint8_t> body;
};

HopResult fetch_hop(const FetchUrl& u, const ImageFetchConfig& cfg, Clock::time_point deadline) {
    const std::vector<Addr> addrs = resolve_host(u, deadline);
    if (!cfg.allow_private_ips) {
        for (const Addr& a : addrs) {
            if (!is_public_ip(reinterpret_cast<const sockaddr*>(&a.ss))) {
                throw ImageFetchError("image URL host resolves to a non-public address (blocked to prevent SSRF)");
            }
        }
    }
    Conn c(connect_any(addrs, deadline));
    if (u.https) c.start_tls(u, deadline);
    c.write_all("GET " + u.target + " HTTP/1.1\r\nHost: " + host_header(u) +
                    "\r\nUser-Agent: sumer-inkling2-mini-2080ti22g\r\nAccept: image/*\r\nAccept-Encoding: identity\r\n"
                    "Connection: close\r\n\r\n",
                deadline);

    std::string buf;
    size_t header_bytes = 0;
    int status = 0;
    HttpHeaders hh;
    Conn::Read last = Conn::Read::Data;
    while (true) { // interim 1xx responses (e.g. 103 Early Hints) precede the final one
        size_t block_len = 0, end = 0;
        while ((end = header_block_end(buf, block_len)) == std::string::npos) {
            if (header_bytes + buf.size() > kMaxFetchHeaderBytes) {
                throw ImageFetchError("image URL response headers are too large");
            }
            if (c.read_some(buf, deadline) != Conn::Read::Data) {
                throw ImageFetchError("image URL connection closed before the response headers");
            }
        }
        header_bytes += end;
        if (header_bytes > kMaxFetchHeaderBytes) throw ImageFetchError("image URL response headers are too large");
        const std::string block = buf.substr(0, block_len);
        buf.erase(0, end);
        const size_t eol = block.find('\n');
        std::string first = block.substr(0, eol);
        if (!first.empty() && first.back() == '\r') first.pop_back();
        status = parse_status_line(first);
        hh.clear();
        if (status < 0 || !parse_header_fields(eol == std::string::npos ? "" : block.substr(eol + 1), hh)) {
            throw ImageFetchError("image URL returned a malformed HTTP response");
        }
        if (status >= 200) break;
        if (status == 101) throw ImageFetchError("image URL returned HTTP 101");
    }

    bool present = false;
    if (is_redirect(status)) {
        std::string loc = single_header(hh, "location", present);
        if (!present || loc.empty()) throw ImageFetchError("image URL redirect has no Location header");
        return {std::move(loc), {}};
    }
    if (status != 200) throw ImageFetchError("image URL returned HTTP " + std::to_string(status));

    const std::string ct = single_header(hh, "content-type", present);
    const std::string mt = lower(trim(ct.substr(0, ct.find(';'))));
    if (!mt.empty() && mt.rfind("image/", 0) != 0 && mt != "application/octet-stream" && mt != "binary/octet-stream") {
        throw ImageFetchError("image URL returned non-image Content-Type '" + mt + "'");
    }
    const std::string ce = lower(trim(single_header(hh, "content-encoding", present)));
    if (!ce.empty() && ce != "identity") {
        throw ImageFetchError("image URL returned unsupported Content-Encoding '" + ce + "'");
    }
    bool chunked = false, has_len = false;
    const std::string te = lower(trim(single_header(hh, "transfer-encoding", chunked)));
    if (chunked && te != "chunked") throw ImageFetchError("image URL returned unsupported Transfer-Encoding");
    const std::string cl = single_header(hh, "content-length", has_len);
    if (chunked && has_len) throw ImageFetchError("image URL response has both Content-Length and Transfer-Encoding");

    std::string body;
    const std::string too_large =
        "image URL body exceeds the " + std::to_string(cfg.max_bytes) + "-byte limit";
    if (chunked) {
        ChunkedDecoder dec(cfg.max_bytes);
        while (true) {
            const ChunkedDecoder::Status st = dec.feed(buf, body);
            if (st == ChunkedDecoder::Status::Done) break;
            if (st == ChunkedDecoder::Status::Error) throw ImageFetchError("image URL returned a malformed chunked body");
            if (st == ChunkedDecoder::Status::TooLarge) throw ImageFetchError(too_large);
            if (c.read_some(buf, deadline) != Conn::Read::Data) throw ImageFetchError("image URL body was truncated");
        }
    } else if (has_len) {
        if (!is_digits(cl) || cl.size() > 19) throw ImageFetchError("image URL returned an invalid Content-Length");
        const unsigned long long len = std::stoull(cl);
        if (len > cfg.max_bytes) throw ImageFetchError(too_large);
        while (buf.size() < len) {
            if (c.read_some(buf, deadline) != Conn::Read::Data) throw ImageFetchError("image URL body was truncated");
        }
        buf.resize(static_cast<size_t>(len));
        body = std::move(buf);
    } else {
        // The check sits before each read because the header read may already have pulled in the whole body.
        while (true) {
            if (buf.size() > cfg.max_bytes) throw ImageFetchError(too_large);
            if ((last = c.read_some(buf, deadline)) != Conn::Read::Data) break;
        }
        if (last == Conn::Read::UncleanEof) {
            throw ImageFetchError("image URL TLS connection closed without close_notify (body may be truncated)");
        }
        body = std::move(buf);
    }
    if (body.empty()) throw ImageFetchError("image URL returned an empty body");
    return {"", std::vector<uint8_t>(body.begin(), body.end())};
}

} // namespace

FetchUrl parse_fetch_url(const std::string& url) {
    if (url.size() > kMaxFetchUrlBytes) {
        throw ImageFetchError("image URL is too long (max " + std::to_string(kMaxFetchUrlBytes) + " bytes)");
    }
    for (const char ch : url) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (c <= 0x20 || c >= 0x7F || c == '\\') {
            throw ImageFetchError("image URL contains whitespace, control, backslash or non-ASCII characters");
        }
    }
    FetchUrl u;
    size_t pos = 0;
    if (istarts_with(url, "http://")) {
        pos = 7;
    } else if (istarts_with(url, "https://")) {
        u.https = true;
        pos = 8;
    } else {
        throw ImageFetchError("image URL scheme must be http or https");
    }
    const size_t auth_end = url.find_first_of("/?#", pos);
    const std::string authority = url.substr(pos, auth_end == std::string::npos ? std::string::npos : auth_end - pos);
    std::string rest = auth_end == std::string::npos ? "" : url.substr(auth_end);
    if (authority.find('@') != std::string::npos) throw ImageFetchError("image URL must not contain credentials");

    std::string port_str;
    bool has_port = false;
    if (!authority.empty() && authority[0] == '[') {
        const size_t close = authority.find(']');
        if (close == std::string::npos) throw ImageFetchError("image URL has a malformed IPv6 host");
        u.host = authority.substr(1, close - 1);
        const std::string after = authority.substr(close + 1);
        if (!after.empty()) {
            if (after[0] != ':') throw ImageFetchError("image URL has a malformed IPv6 host");
            has_port = true;
            port_str = after.substr(1);
        }
        in6_addr a6{};
        if (u.host.empty() || ::inet_pton(AF_INET6, u.host.c_str(), &a6) != 1) {
            throw ImageFetchError("image URL has an invalid IPv6 host");
        }
        u.host_is_ip = true;
    } else {
        const size_t colon = authority.find(':');
        if (colon != std::string::npos && authority.find(':', colon + 1) != std::string::npos) {
            throw ImageFetchError("image URL has a malformed host (IPv6 literals need brackets)");
        }
        u.host = authority.substr(0, colon);
        if (colon != std::string::npos) {
            has_port = true;
            port_str = authority.substr(colon + 1);
        }
        if (u.host.size() > 253 || !std::all_of(u.host.begin(), u.host.end(), host_char_ok)) {
            throw ImageFetchError("image URL has an invalid host");
        }
        in_addr a4{};
        u.host_is_ip = ::inet_pton(AF_INET, u.host.c_str(), &a4) == 1;
    }
    if (u.host.empty()) throw ImageFetchError("image URL has an empty host");
    u.host = lower(u.host);
    if (has_port) {
        if (!is_digits(port_str) || port_str.size() > 5) throw ImageFetchError("image URL has an invalid port");
        const int p = std::stoi(port_str);
        if (p < 1 || p > 65535) throw ImageFetchError("image URL port must be in 1..65535");
        u.port = static_cast<uint16_t>(p);
    } else {
        u.port = default_port(u.https);
    }
    if (const size_t hash = rest.find('#'); hash != std::string::npos) rest.resize(hash);
    if (rest.empty() || rest[0] == '?') rest = "/" + rest;
    u.target = std::move(rest);
    return u;
}

namespace {

// RFC 3986 5.2.4 on the path part of an origin-form target; the query is left alone.
std::string remove_dot_segments(const std::string& target) {
    const size_t q = target.find('?');
    const std::string path = target.substr(0, q);
    std::vector<std::string> out;
    size_t pos = 1; // path starts with '/'
    bool trailing_slash = false;
    while (pos <= path.size()) {
        size_t next = path.find('/', pos);
        if (next == std::string::npos) next = path.size();
        const std::string seg = path.substr(pos, next - pos);
        trailing_slash = seg == "." || seg == "..";
        if (seg == "..") {
            if (!out.empty()) out.pop_back();
        } else if (seg != ".") {
            out.push_back(seg);
        }
        pos = next + 1;
    }
    std::string r;
    for (const std::string& seg : out) r += "/" + seg;
    if (r.empty() || trailing_slash) r += "/";
    return r + (q == std::string::npos ? "" : target.substr(q));
}

} // namespace

std::string resolve_redirect_url(const FetchUrl& base, const std::string& location) {
    if (location.empty()) throw ImageFetchError("image URL redirect has an empty Location");
    const auto is_alpha = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); };
    if (is_alpha(location[0])) { // absolute URI: scheme ":" ...
        size_t i = 1;
        while (i < location.size() &&
               (is_alpha(location[i]) || (location[i] >= '0' && location[i] <= '9') || location[i] == '+' ||
                location[i] == '-' || location[i] == '.')) {
            ++i;
        }
        if (i < location.size() && location[i] == ':') return location;
    }
    if (location.rfind("//", 0) == 0) return std::string(base.https ? "https:" : "http:") + location;
    const std::string origin = origin_of(base);
    if (location[0] == '/') return origin + remove_dot_segments(location);
    const std::string path = base.target.substr(0, base.target.find('?'));
    if (location[0] == '?') return origin + path + location;
    if (location[0] == '#') return origin + base.target;
    return origin + remove_dot_segments(path.substr(0, path.rfind('/') + 1) + location);
}

bool is_public_ipv4(uint32_t a) {
    static const struct {
        uint32_t net;
        int bits;
    } kBlocked[] = {
        {0x00000000u, 8},  // 0.0.0.0/8 "this network"
        {0x0A000000u, 8},  // 10.0.0.0/8
        {0x64400000u, 10}, // 100.64.0.0/10 CGNAT
        {0x7F000000u, 8},  // 127.0.0.0/8 loopback
        {0xA9FE0000u, 16}, // 169.254.0.0/16 link-local, cloud metadata
        {0xAC100000u, 12}, // 172.16.0.0/12
        {0xC0000000u, 24}, // 192.0.0.0/24 IETF protocol assignments
        {0xC0000200u, 24}, // 192.0.2.0/24 TEST-NET-1
        {0xC0586300u, 24}, // 192.88.99.0/24 deprecated 6to4 relay anycast
        {0xC0A80000u, 16}, // 192.168.0.0/16
        {0xC6120000u, 15}, // 198.18.0.0/15 benchmarking
        {0xC6336400u, 24}, // 198.51.100.0/24 TEST-NET-2
        {0xCB007100u, 24}, // 203.0.113.0/24 TEST-NET-3
        {0xE0000000u, 4},  // 224.0.0.0/4 multicast
        {0xF0000000u, 4},  // 240.0.0.0/4 reserved + broadcast
    };
    for (const auto& b : kBlocked) {
        if (in_v4(a, b.net, b.bits)) return false;
    }
    return true;
}

bool is_public_ipv6(const uint8_t a[16]) {
    const auto zero = [&](int from, int to) {
        for (int i = from; i < to; ++i) {
            if (a[i] != 0) return false;
        }
        return true;
    };
    if (zero(0, 12)) return false; // ::/96: unspecified, loopback, deprecated IPv4-compatible
    if (zero(0, 10) && a[10] == 0xFF && a[11] == 0xFF) return is_public_ipv4(be32_at(a + 12)); // ::ffff:0:0/96
    if (a[0] == 0x00 && a[1] == 0x64 && a[2] == 0xFF && a[3] == 0x9B) {
        if (zero(4, 12)) return is_public_ipv4(be32_at(a + 12)); // 64:ff9b::/96 NAT64
        return false;                                            // 64:ff9b:1::/48 local-use NAT64 and the rest
    }
    if (a[0] == 0x01 && a[1] == 0x00 && zero(2, 8)) return false;                    // 100::/64 discard
    if (a[0] == 0x20 && a[1] == 0x01 && a[2] == 0x0D && a[3] == 0xB8) return false; // 2001:db8::/32 documentation
    if (a[0] == 0x20 && a[1] == 0x01 && a[2] == 0x00 && a[3] == 0x00) return false; // 2001::/32 Teredo tunnels
    if (a[0] == 0x20 && a[1] == 0x02) return is_public_ipv4(be32_at(a + 2));        // 2002::/16 6to4
    if ((a[0] & 0xFE) == 0xFC) return false;                                         // fc00::/7 ULA
    if (a[0] == 0xFE && (a[1] & 0x80) == 0x80) return false; // fe80::/10 link-local, fec0::/10 site-local
    if (a[0] == 0xFF) return false;                          // ff00::/8 multicast
    return (a[0] & 0xE0) == 0x20;                            // only 2000::/3 is global unicast
}

bool is_public_ip(const sockaddr* sa) {
    if (!sa) return false;
    if (sa->sa_family == AF_INET) {
        const auto* in = reinterpret_cast<const sockaddr_in*>(sa);
        return is_public_ipv4(ntohl(in->sin_addr.s_addr));
    }
    if (sa->sa_family == AF_INET6) {
        const auto* in6 = reinterpret_cast<const sockaddr_in6*>(sa);
        return is_public_ipv6(in6->sin6_addr.s6_addr);
    }
    return false;
}

std::vector<uint8_t> fetch_image_url(const std::string& url, const ImageFetchConfig& cfg) {
    const auto deadline = Clock::now() + std::chrono::seconds(std::max(1, cfg.timeout_sec));
    std::string cur = url;
    for (int redirects = 0;; ++redirects) {
        const FetchUrl u = parse_fetch_url(cur);
        HopResult r = fetch_hop(u, cfg, deadline);
        if (r.location.empty()) return std::move(r.body);
        if (redirects >= cfg.max_redirects) {
            throw ImageFetchError("image URL exceeded " + std::to_string(cfg.max_redirects) + " redirects");
        }
        cur = resolve_redirect_url(u, r.location);
    }
}

} // namespace inkling
