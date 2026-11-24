#pragma once
// Host-only tests of inkling/server_auth.hpp (Bearer auth, auth-exempt routes, the post-SSE-begin error guard).

#include "inkling/server_auth.hpp"

#include <sys/socket.h>
#include <unistd.h>

#include <functional>
#include <stdexcept>
#include <string>

namespace inkling {

inline void test_server_auth(const std::function<void(bool, const std::string&)>& check) {
    // constant_time_equals
    check(constant_time_equals("sk-abc123", "sk-abc123"), "cte: identical");
    check(constant_time_equals("", ""), "cte: both empty");
    check(!constant_time_equals("sk-abc123", "sk-abc122"), "cte: single-bit difference at end");
    check(!constant_time_equals("Ak-abc123", "@k-abc123"), "cte: single-bit difference at start");
    check(!constant_time_equals("sk-abc", "sk-abc123"), "cte: a is prefix of b");
    check(!constant_time_equals("sk-abc123", "sk-abc"), "cte: b is prefix of a");
    check(!constant_time_equals("", "x"), "cte: empty vs non-empty");
    check(!constant_time_equals("x", ""), "cte: non-empty vs empty");
    check(!constant_time_equals(std::string("a\0", 2), "a"), "cte: trailing NUL is a length difference");

    // check_bearer_auth
    const std::string key = "sk-secret-42";
    auto auth = [](const std::string& v) { return HttpHeaders{{"host", "x"}, {"authorization", v}}; };
    check(check_bearer_auth(HttpHeaders{}, ""), "auth: empty expected key allows no header");
    check(check_bearer_auth(auth("Basic Zm9v"), ""), "auth: empty expected key allows anything");
    check(check_bearer_auth(auth("Bearer sk-secret-42"), key), "auth: exact match");
    check(check_bearer_auth(auth("bearer sk-secret-42"), key), "auth: lower-case scheme");
    check(check_bearer_auth(auth("BEARER sk-secret-42"), key), "auth: upper-case scheme");
    check(check_bearer_auth(auth("BeArEr sk-secret-42"), key), "auth: mixed-case scheme");
    check(check_bearer_auth(auth("Bearer   sk-secret-42"), key), "auth: several spaces after scheme");
    check(check_bearer_auth(auth("Bearer \tsk-secret-42"), key), "auth: space then tab after scheme");
    check(check_bearer_auth(auth("Bearer sk-secret-42 \t\r"), key), "auth: trailing whitespace trimmed");
    check(!check_bearer_auth(HttpHeaders{{"host", "x"}}, key), "auth: missing header");
    check(!check_bearer_auth(auth("Bearer sk-wrong-key"), key), "auth: wrong key");
    check(!check_bearer_auth(auth("Bearer sk-secret-4"), key), "auth: token is prefix of key");
    check(!check_bearer_auth(auth("Bearer sk-secret-420"), key), "auth: key is prefix of token");
    check(!check_bearer_auth(auth("Bearer xsk-secret-42"), key), "auth: extra leading byte");
    check(!check_bearer_auth(auth("Bearer sk-secret-43"), key), "auth: same length, last byte differs");
    check(!check_bearer_auth(auth("Bearer sk"), key), "auth: much shorter token");
    check(!check_bearer_auth(auth("Basic sk-secret-42"), key), "auth: Basic scheme rejected");
    check(!check_bearer_auth(auth("sk-secret-42"), key), "auth: bare token without scheme");
    check(!check_bearer_auth(auth("Bearersk-secret-42"), key), "auth: no space after scheme");
    check(!check_bearer_auth(auth("Bearer\tsk-secret-42"), key), "auth: tab only after scheme");
    check(!check_bearer_auth(auth("Bearer "), key), "auth: empty token after 'Bearer '");
    check(!check_bearer_auth(auth("Bearer"), key), "auth: scheme only");
    check(!check_bearer_auth(auth("Bearer    \t "), key), "auth: whitespace-only token");
    check(!check_bearer_auth(auth(""), key), "auth: empty header value");
    check(!check_bearer_auth(auth("Bearer sk-secret 42"), key), "auth: space inside token");
    check(!check_bearer_auth(auth("Bearer sk-secret\t-42"), key), "auth: tab inside token");
    check(!check_bearer_auth(auth("Bearer sk-secret-42 extra"), key), "auth: trailing extra word");
    check(!check_bearer_auth(HttpHeaders{{"authorization", "Bearer sk-secret-42"},
                                         {"authorization", "Bearer sk-secret-42"}},
                             key),
          "auth: duplicate identical authorization headers rejected");
    check(!check_bearer_auth(HttpHeaders{{"authorization", "Bearer sk-wrong"},
                                         {"authorization", "Bearer sk-secret-42"}},
                             key),
          "auth: duplicate authorization headers (second valid) rejected");
    check(!check_bearer_auth(HttpHeaders{{"x-authorization", "Bearer sk-secret-42"}}, key),
          "auth: other header name not accepted");

    // is_auth_exempt_request
    check(is_auth_exempt_request("OPTIONS", "/v1/chat/completions"), "exempt: OPTIONS");
    check(is_auth_exempt_request("OPTIONS", "*"), "exempt: OPTIONS *");
    check(is_auth_exempt_request("GET", "/health"), "exempt: GET /health");
    check(is_auth_exempt_request("HEAD", "/health"), "exempt: HEAD /health");
    check(is_auth_exempt_request("GET", "/v1/health"), "exempt: GET /v1/health");
    check(is_auth_exempt_request("HEAD", "/v1/health"), "exempt: HEAD /v1/health");
    check(!is_auth_exempt_request("POST", "/health"), "exempt: POST /health not exempt");
    check(!is_auth_exempt_request("GET", "/metrics"), "exempt: GET /metrics not exempt");
    check(!is_auth_exempt_request("POST", "/v1/chat/completions"), "exempt: POST chat not exempt");
    check(!is_auth_exempt_request("GET", "/v1/models"), "exempt: GET /v1/models not exempt");
    check(!is_auth_exempt_request("GET", "/health/"), "exempt: GET /health/ not exempt");
    check(!is_auth_exempt_request("get", "/health"), "exempt: method is case-sensitive");

    // run_after_sse_begin
    {
        bool started = false, body_ran = false, err_called = false;
        auto r = run_after_sse_begin(
            started, [&] { body_ran = started; }, [&](const std::string&, bool, const std::string&) { err_called = true; });
        check(started, "sse: normal sets sse_started");
        check(body_ran, "sse: sse_started is true before body runs");
        check(r.streamed && !r.close_conn && r.error_msg.empty(), "sse: normal result {true,false,\"\"}");
        check(!err_called, "sse: normal does not call on_error");
    }
    {
        bool started = false, got_req = false;
        std::string got_msg, got_param;
        auto r = run_after_sse_begin(
            started, [] { throw RequestError(400, "bad tool call", "tools[0]"); },
            [&](const std::string& m, bool is_req, const std::string& p) {
                got_msg = m;
                got_req = is_req;
                got_param = p;
            });
        check(started, "sse: RequestError sets sse_started");
        check(r.streamed && r.close_conn, "sse: RequestError -> close_conn");
        check(r.error_msg == "bad tool call", "sse: RequestError message in result");
        check(got_msg == "bad tool call" && got_req && got_param == "tools[0]",
              "sse: RequestError message/flag/param passed to on_error");
    }
    {
        bool started = false, got_req = true;
        std::string got_msg, got_param = "unset";
        auto r = run_after_sse_begin(
            started, [] { throw std::runtime_error("decode failed"); },
            [&](const std::string& m, bool is_req, const std::string& p) {
                got_msg = m;
                got_req = is_req;
                got_param = p;
            });
        check(r.streamed && r.close_conn && r.error_msg == "decode failed", "sse: runtime_error result");
        check(got_msg == "decode failed" && !got_req && got_param.empty(),
              "sse: runtime_error passed to on_error with is_request_error=false");
    }
    {
        bool started = false;
        std::string got_msg;
        auto r = run_after_sse_begin(
            started, [] { throw 42; }, [&](const std::string& m, bool, const std::string&) { got_msg = m; });
        check(r.streamed && r.close_conn && r.error_msg == "unknown streaming error", "sse: non-std exception result");
        check(got_msg == "unknown streaming error", "sse: non-std exception reported to on_error");
    }
    {
        bool started = false, escaped = false;
        SseGuardResult r1, r2, r3;
        auto throwing_on_error = [](const std::string&, bool, const std::string&) {
            throw std::runtime_error("socket write failed");
        };
        try {
            r1 = run_after_sse_begin(started, [] { throw RequestError(400, "e1", "p"); }, throwing_on_error);
            r2 = run_after_sse_begin(started, [] { throw std::logic_error("e2"); }, throwing_on_error);
            r3 = run_after_sse_begin(started, [] { throw 1; }, [](const std::string&, bool, const std::string&) {
                throw 2;
            });
        } catch (...) {
            escaped = true;
        }
        check(!escaped, "sse: exception thrown inside on_error does not escape");
        check(r1.close_conn && r1.error_msg == "e1", "sse: on_error throws (RequestError) -> result kept");
        check(r2.close_conn && r2.error_msg == "e2", "sse: on_error throws (std::exception) -> result kept");
        check(r3.close_conn && r3.error_msg == "unknown streaming error", "sse: on_error throws (unknown) -> result kept");
    }
    {
        // Wire-level check: after the 200 SSE header, a failing body must not produce a second status line.
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
            check(false, "sse wire: socketpair failed");
        } else {
            auto send_all = [&](const std::string& s) {
                size_t off = 0;
                while (off < s.size()) {
                    const ssize_t w = ::write(sv[0], s.data() + off, s.size() - off);
                    if (w <= 0) throw std::runtime_error("write failed");
                    off += static_cast<size_t>(w);
                }
            };
            bool started = false, escaped = false;
            SseGuardResult r;
            try {
                send_all("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\r\n");
                r = run_after_sse_begin(
                    started,
                    [&] {
                        send_all("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n");
                        throw std::runtime_error("CUDA error mid-stream");
                    },
                    [&](const std::string& m, bool, const std::string&) {
                        send_all("data: {\"error\":{\"message\":\"" + m + "\"}}\n\n");
                    });
            } catch (...) {
                escaped = true;
            }
            // What serve_connection would do on an escaped exception; must not be reached.
            if (escaped) send_all("HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\n");
            ::close(sv[0]);

            std::string got;
            char buf[512];
            ssize_t n;
            while ((n = ::read(sv[1], buf, sizeof buf)) > 0) got.append(buf, static_cast<size_t>(n));
            ::close(sv[1]);

            auto count = [&](const std::string& needle) {
                int c = 0;
                for (size_t p = got.find(needle); p != std::string::npos; p = got.find(needle, p + 1)) ++c;
                return c;
            };
            check(!escaped, "sse wire: no exception escapes after SSE begin");
            check(r.streamed && r.close_conn, "sse wire: result asks to close the connection");
            check(got.rfind("HTTP/1.1 200 OK\r\n", 0) == 0, "sse wire: stream starts with HTTP/1.1 200");
            check(count("HTTP/1.1 200") == 1, "sse wire: HTTP/1.1 200 seen exactly once");
            check(count("HTTP/1.1 500") == 0, "sse wire: HTTP/1.1 500 never seen");
            check(count("HTTP/1.1") == 1, "sse wire: exactly one status line");
            check(got.find("CUDA error mid-stream") != std::string::npos, "sse wire: error delivered as SSE event");
        }
    }
}

} // namespace inkling
