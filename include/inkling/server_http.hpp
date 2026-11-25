#pragma once

// HTTP/1.1 plumbing of the OpenAI server (server.cpp): request reading, plain and SSE responses on a socket.

#include "openai_api.hpp"

#include <cstddef>
#include <cstdio>
#include <string>

namespace inkling {

struct HttpRequest {
    std::string method;
    std::string path;
    std::string version;
    HttpHeaders headers; // names lower-cased
    std::string body;

    std::string header(const std::string& name) const {
        for (const auto& [k, v] : headers) {
            if (k == name) return v;
        }
        return "";
    }
};

std::string to_lower(std::string s);

bool send_all(int fd, const char* data, size_t len);
bool send_all(int fd, const std::string& s);

const char* status_text(int code);

extern const char* kCorsHeaders;

bool send_response(int fd,
                   int code,
                   const std::string& content_type,
                   const std::string& body,
                   bool keep_alive,
                   const std::string& extra_headers = "");

std::string error_json(const std::string& message, const std::string& type = "invalid_request_error",
                       const std::string& param = "");

// Server-Sent Events over chunked transfer encoding.
class SseWriter {
public:
    explicit SseWriter(int fd) : fd_(fd) {}

    bool begin(bool keep_alive) {
        std::string head = std::string("HTTP/1.1 200 OK\r\n") + kCorsHeaders +
                           "Content-Type: text/event-stream\r\n"
                           "Cache-Control: no-cache\r\n"
                           "X-Accel-Buffering: no\r\n"
                           "Connection: " + (keep_alive ? "keep-alive" : "close") + "\r\n"
                           "Transfer-Encoding: chunked\r\n\r\n";
        ok_ = send_all(fd_, head);
        return ok_;
    }
    bool event(const std::string& data) {
        if (!ok_) return false;
        std::string payload = "data: " + data + "\n\n";
        char sz[32];
        std::snprintf(sz, sizeof(sz), "%zx\r\n", payload.size());
        ok_ = send_all(fd_, std::string(sz) + payload + "\r\n");
        return ok_;
    }
    bool end() {
        if (!ok_) return false;
        event("[DONE]");
        ok_ = ok_ && send_all(fd_, "0\r\n\r\n");
        return ok_;
    }
    bool ok() const { return ok_; }

private:
    int fd_;
    bool ok_ = true;
};

// Returns false when the connection must be closed.
bool read_request(int fd, std::string& buf, HttpRequest& req, int& err_status);

} // namespace inkling
