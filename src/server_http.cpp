#include "inkling/server_http.hpp"

#include "inkling/json.hpp"
#include "inkling/server_common.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <optional>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>

namespace inkling {

namespace {

constexpr size_t kMaxHeaderBytes = 64 * 1024;
constexpr size_t kMaxBodyBytes = 64 * 1024 * 1024;
constexpr int kIdleTimeoutMs = 30000;    // keep-alive wait for the first byte of the next request
constexpr int kHeaderTimeoutMs = 30000;  // whole header block, from its first byte (a slow drip cannot reset it)
constexpr int kBodyTimeoutMs = 120000;   // whole body, from the end of the headers

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

enum class ReadResult { Ok, Closed, Timeout, Stopped, Error };

using Clock = std::chrono::steady_clock;

// poll() in short ticks so a blocked reader notices shutdown without SO_RCVTIMEO. The deadline is absolute: a
// caller looping over recv_more keeps one budget for the whole header block / body however slowly bytes arrive.
ReadResult recv_more(int fd, std::string& buf, Clock::time_point deadline) {
    while (true) {
        if (g_stop.load()) return ReadResult::Stopped;
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (left <= 0) return ReadResult::Timeout;
        pollfd pfd{fd, POLLIN, 0};
        int r = ::poll(&pfd, 1, static_cast<int>(std::min<long long>(left, kPollTickMs)));
        if (r < 0) {
            if (errno == EINTR) continue;
            return ReadResult::Error;
        }
        if (r == 0) continue;
        char tmp[16384];
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN) continue;
            return ReadResult::Error;
        }
        if (n == 0) return ReadResult::Closed;
        buf.append(tmp, static_cast<size_t>(n));
        return ReadResult::Ok;
    }
}

} // namespace

std::string to_lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool send_all(int fd, const char* data, size_t len) {
    while (len > 0) {
        ssize_t n = ::send(fd, data, len, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        data += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool send_all(int fd, const std::string& s) { return send_all(fd, s.data(), s.size()); }

const char* status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        default: return "Unknown";
    }
}

const char* kCorsHeaders =
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
    "Access-Control-Allow-Headers: Content-Type, Authorization, OpenAI-Organization, OpenAI-Project\r\n"
    "Access-Control-Max-Age: 86400\r\n";

bool send_response(int fd,
                   int code,
                   const std::string& content_type,
                   const std::string& body,
                   bool keep_alive,
                   const std::string& extra_headers) {
    std::ostringstream os;
    os << "HTTP/1.1 " << code << " " << status_text(code) << "\r\n"
       << kCorsHeaders
       << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n"
       << "Content-Length: " << body.size() << "\r\n";
    if (!content_type.empty()) os << "Content-Type: " << content_type << "\r\n";
    if (!extra_headers.empty()) os << extra_headers;
    os << "\r\n";
    std::string head = os.str();
    return send_all(fd, head) && send_all(fd, body);
}

std::string error_json(const std::string& message, const std::string& type,
                       const std::string& param) {
    return "{\"error\":{\"message\":" + jstr(message) + ",\"type\":" + jstr(type) +
           ",\"param\":" + (param.empty() ? std::string("null") : jstr(param)) + ",\"code\":null}}";
}

bool read_request(int fd, std::string& buf, HttpRequest& req, int& err_status) {
    err_status = 0;
    size_t hdr_end;
    // Idle keep-alive connections close silently; once a request has started, its header block shares one budget.
    const Clock::time_point idle_deadline = Clock::now() + std::chrono::milliseconds(kIdleTimeoutMs);
    std::optional<Clock::time_point> header_deadline;
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        if (buf.size() > kMaxHeaderBytes) {
            err_status = 431;
            return false;
        }
        if (!buf.empty() && !header_deadline) header_deadline = Clock::now() + std::chrono::milliseconds(kHeaderTimeoutMs);
        ReadResult rr = recv_more(fd, buf, header_deadline ? *header_deadline : idle_deadline);
        if (rr != ReadResult::Ok) {
            if (rr == ReadResult::Timeout && !buf.empty()) err_status = 408;
            return false;
        }
    }
    const std::string head = buf.substr(0, hdr_end);
    const size_t line_end = std::min(head.find('\n'), head.size());
    {
        std::istringstream ls(trim(head.substr(0, line_end)));
        std::string target;
        ls >> req.method >> target >> req.version;
        if (req.method.empty() || target.empty() || req.version.rfind("HTTP/1.", 0) != 0) {
            err_status = 400;
            return false;
        }
        size_t q = target.find('?');
        req.path = q == std::string::npos ? target : target.substr(0, q);
        if (req.path.size() > 1 && req.path.back() == '/') req.path.pop_back();
    }
    if (!parse_header_fields(head.substr(std::min(line_end + 1, head.size())), req.headers)) {
        err_status = 400;
        return false;
    }
    buf.erase(0, hdr_end + 4);

    const BodyFraming framing = body_framing(req.headers, req.method == "POST", kMaxBodyBytes);
    if (framing.error) {
        err_status = framing.error;
        return false;
    }
    const Clock::time_point body_deadline = Clock::now() + std::chrono::milliseconds(kBodyTimeoutMs);
    const bool expect_continue = to_lower(req.header("expect")) == "100-continue";
    if (framing.kind == BodyFraming::Kind::Chunked) {
        if (expect_continue && buf.empty()) {
            if (!send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n")) return false;
        }
        ChunkedDecoder dec(kMaxBodyBytes);
        while (true) {
            const ChunkedDecoder::Status st = dec.feed(buf, req.body);
            if (st == ChunkedDecoder::Status::Done) return true;
            if (st == ChunkedDecoder::Status::Error || st == ChunkedDecoder::Status::TooLarge) {
                err_status = st == ChunkedDecoder::Status::Error ? 400 : 413;
                return false;
            }
            ReadResult rr = recv_more(fd, buf, body_deadline);
            if (rr != ReadResult::Ok) {
                if (rr == ReadResult::Timeout) err_status = 408;
                return false;
            }
        }
    }
    const size_t content_len = framing.length; // 0 for BodyFraming::Kind::None
    if (content_len > 0 && expect_continue && buf.size() < content_len) {
        if (!send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n")) return false;
    }
    while (buf.size() < content_len) {
        ReadResult rr = recv_more(fd, buf, body_deadline);
        if (rr != ReadResult::Ok) {
            if (rr == ReadResult::Timeout) err_status = 408;
            return false;
        }
    }
    req.body = buf.substr(0, content_len);
    buf.erase(0, content_len);
    return true;
}

} // namespace inkling
