// hub.cpp - nibbler-hub: one address for several models. A registry (JSON) names each model's server program (a
// nibbler built for that model's sizes, src/model/geometry.h), its arguments, environment and port. The hub starts
// the model a request names (the "model" field of a JSON body, or an alias), stops the one before it, and passes the
// request through to it, streamed. One model runs at a time: the machine's memory holds one. A switch waits until
// the running requests of the old model have finished; requests that arrive meanwhile wait for the switch.
//
//   nibbler-hub <registry.json>
//
// Routes of its own: GET /health (200 when a model is ready, 503 while none is or one is starting),
// GET /v1/models (every model of the registry, "loaded" or "unloaded"), GET /hub/status, POST /hub/load
// {"model": "<id>"}, POST /hub/unload. Everything else goes to the model: the one the body names, else the one
// running, else the registry's default. Linux only for now (process control: fork/exec, signals).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "src/json/json.h"
#include "src/json/writer.h"
#include "src/net/http.h"

#ifdef _WIN32
int main() {
    std::fputs("nibbler-hub: not available on Windows yet\n", stderr);
    return 1;
}
#else

#include <curl/curl.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace {

using Clock = std::chrono::steady_clock;
namespace json = fp4::json;
namespace net = fp4::net;

// ------------------------------------------------------------------------------------------------ registry

struct Model {
    std::string id;
    std::vector<std::string> aliases;
    std::string exe;
    std::vector<std::string> args;
    std::vector<std::pair<std::string, std::string>> env;
    uint16_t port = 0;
    std::string log;   // the child's stdout and stderr, appended; empty: the hub's own
};

struct Registry {
    std::string address = "127.0.0.1";
    uint16_t port = 8018;
    std::string api_key;
    std::string default_id;
    bool preload = true;
    int start_timeout_s = 600;
    int stop_timeout_s = 30;
    int idle_unload_s = 0;   // > 0: a model nobody asked for this long is stopped
    bool reject_unknown = false;   // a name not in the registry: 404 (true) or the running model, as nibbler does
    std::vector<Model> models;

    const Model* find(std::string_view name) const {
        for (const Model& m : models) {
            if (m.id == name) return &m;
            for (const std::string& a : m.aliases)
                if (a == name) return &m;
        }
        return nullptr;
    }
};

std::string str(const json::Value* v, std::string_view def = {}) {
    return v && v->is_string() ? std::string(v->as_string()) : std::string(def);
}

bool load_registry(const char* path, Registry& r, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return err = std::string("cannot read ") + path, false;
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    json::Document doc;
    if (!doc.parse(text)) return err = std::string(path) + ": not valid JSON", false;
    const json::Value& root = doc.root();
    if (!root.is_object()) return err = std::string(path) + ": not an object", false;
    r.address = str(root.find("listen"), r.address);
    if (const auto* p = root.find("port"); p && p->is_int64()) r.port = static_cast<uint16_t>(p->as_int64());
    r.api_key = str(root.find("api_key"));
    r.default_id = str(root.find("default"));
    if (const auto* p = root.find("preload"); p && p->is_bool()) r.preload = p->as_bool();
    if (const auto* p = root.find("start_timeout_s"); p && p->is_int64()) r.start_timeout_s = static_cast<int>(p->as_int64());
    if (const auto* p = root.find("stop_timeout_s"); p && p->is_int64()) r.stop_timeout_s = static_cast<int>(p->as_int64());
    if (const auto* p = root.find("unknown_model"); p && p->is_string()) {
        if (p->as_string() == "reject") r.reject_unknown = true;
        else if (p->as_string() != "current") return err = std::string(path) + ": \"unknown_model\" is \"current\" or \"reject\"", false;
    }
    if (const auto* p = root.find("idle_unload_s"); p && p->is_int64()) r.idle_unload_s = static_cast<int>(p->as_int64());
    const json::Value* ms = root.find("models");
    if (!ms || !ms->is_array() || ms->size() == 0) return err = std::string(path) + ": \"models\" must be a non-empty array", false;
    for (const json::Value& m : ms->items()) {
        Model x;
        x.id = str(m.find("id"));
        x.exe = str(m.find("exe"));
        x.log = str(m.find("log"));
        if (const auto* p = m.find("port"); p && p->is_int64()) x.port = static_cast<uint16_t>(p->as_int64());
        if (const auto* a = m.find("aliases"))
            for (const json::Value& s : a->items()) x.aliases.emplace_back(s.as_string());
        if (const auto* a = m.find("args"))
            for (const json::Value& s : a->items()) x.args.emplace_back(s.as_string());
        if (const auto* e = m.find("env"))
            for (const json::Member& kv : e->members()) x.env.emplace_back(std::string(kv.key), std::string(kv.value.as_string()));
        if (x.id.empty() || x.exe.empty() || x.port == 0)
            return err = std::string(path) + ": every model needs \"id\", \"exe\" and \"port\"", false;
        if (x.port == r.port) return err = x.id + ": its port is the hub's own", false;
        r.models.push_back(std::move(x));
    }
    for (size_t i = 0; i < r.models.size(); ++i)
        for (size_t j = 0; j < i; ++j) {
            if (r.models[i].port == r.models[j].port) return err = r.models[i].id + " and " + r.models[j].id + ": the same port", false;
            if (r.find(r.models[i].id) != &r.models[i]) return err = r.models[i].id + ": the name is taken", false;
        }
    if (r.default_id.empty()) r.default_id = r.models.front().id;
    if (!r.find(r.default_id)) return err = "default \"" + r.default_id + "\" is not in the registry", false;
    return true;
}

// ------------------------------------------------------------------------------------------------ http client

struct Got {
    long status = 0;
    std::string body;
};

size_t append_cb(char* p, size_t s, size_t n, void* u) {
    static_cast<std::string*>(u)->append(p, s * n);
    return s * n;
}

Got http_get(uint16_t port, const char* path, long timeout_ms) {
    Got g;
    CURL* c = curl_easy_init();
    if (!c) return g;
    const std::string url = "http://127.0.0.1:" + std::to_string(port) + path;
    curl_easy_setopt(c, CURLOPT_URL, url.c_str());
    curl_easy_setopt(c, CURLOPT_TIMEOUT_MS, timeout_ms);
    curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, append_cb);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, &g.body);
    if (curl_easy_perform(c) == CURLE_OK) curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &g.status);
    curl_easy_cleanup(c);
    return g;
}

// ------------------------------------------------------------------------------------------------ the child

void log_line(const std::string& s) {
    std::printf("nibbler-hub: %s\n", s.c_str());
    std::fflush(stdout);
}

pid_t spawn(const Model& m) {
    std::vector<std::string> envs;
    for (char** e = environ; *e; ++e) {
        std::string_view kv(*e);
        const std::string_view key = kv.substr(0, kv.find('='));
        bool replaced = false;
        for (const auto& [k, v] : m.env) replaced |= key == k;
        if (!replaced) envs.emplace_back(kv);
    }
    for (const auto& [k, v] : m.env) envs.push_back(k + "=" + v);
    std::vector<char*> envp, argv;
    for (std::string& s : envs) envp.push_back(s.data());
    envp.push_back(nullptr);
    std::vector<std::string> args{m.exe};
    args.insert(args.end(), m.args.begin(), m.args.end());
    for (std::string& s : args) argv.push_back(s.data());
    argv.push_back(nullptr);
    int fd = -1;
    if (!m.log.empty()) {
        fd = ::open(m.log.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
        if (fd < 0) log_line(m.id + ": cannot open the log " + m.log + " (" + std::strerror(errno) + "), output goes to the hub's");
    }
    const pid_t pid = fork();
    if (pid == 0) {
        sigset_t none;
        sigemptyset(&none);
        sigprocmask(SIG_SETMASK, &none, nullptr);   // the hub blocks its stop signals; the child must not inherit that
        setpgid(0, 0);
        if (fd >= 0) {
            dup2(fd, 1);
            dup2(fd, 2);
        }
        execve(m.exe.c_str(), argv.data(), envp.data());
        std::fprintf(stderr, "nibbler-hub: exec %s: %s\n", m.exe.c_str(), std::strerror(errno));
        _exit(127);
    }
    if (fd >= 0) ::close(fd);
    return pid;
}

// Stops the child: SIGTERM to its process group, then SIGKILL after timeout_s. True when it is gone.
bool stop_child(pid_t pid, int timeout_s) {
    if (pid <= 0) return true;
    ::kill(-pid, SIGTERM);
    ::kill(pid, SIGTERM);
    const auto until = Clock::now() + std::chrono::seconds(timeout_s);
    while (Clock::now() < until) {
        int st = 0;
        const pid_t r = waitpid(pid, &st, WNOHANG);
        if (r == pid || (r < 0 && errno == ECHILD)) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    ::kill(-pid, SIGKILL);
    ::kill(pid, SIGKILL);
    int st = 0;
    waitpid(pid, &st, 0);
    return true;
}

// ------------------------------------------------------------------------------------------------ the switch

enum class State { none, starting, ready, failed };
const char* state_name(State s) {
    switch (s) {
        case State::none: return "none";
        case State::starting: return "starting";
        case State::ready: return "ready";
        case State::failed: return "failed";
    }
    return "?";
}

class Hub {
public:
    explicit Hub(const Registry& r) : reg_(r) {}

    // Makes `m` the running model and counts one request on it; false (with why) if it cannot start. Blocks while
    // another switch runs or while requests of the old model are still running.
    bool acquire(const Model* m, std::string& why) {
        std::unique_lock lk(mu_);
        ++waiting_[m];
        for (;;) {
            if (cur_ == m && state_ == State::ready && !switching_) {
                --waiting_[m];
                ++active_;
                last_use_ = Clock::now();
                return true;
            }
            if (!switching_ && (cur_ != m || state_ != State::ready)) {
                // The switch: wait for the old model's requests, unless others still want the running one first and
                // it is ready (they go first, so a switch never starves them, and nobody waits on a switch forever).
                if (cur_ && cur_ != m && state_ == State::ready && waiting_[cur_] > 0) {
                    cv_.wait(lk);
                    continue;
                }
                switching_ = true;
                cv_.wait(lk, [&] { return active_ == 0; });
                const bool ok = switch_to(m, lk, why);
                switching_ = false;
                cv_.notify_all();
                if (!ok) {
                    --waiting_[m];
                    return false;
                }
                continue;
            }
            cv_.wait(lk);
        }
    }

    void release() {
        std::lock_guard lk(mu_);
        --active_;
        last_use_ = Clock::now();
        cv_.notify_all();
    }

    bool load(const Model* m, std::string& why) {
        if (!acquire(m, why)) return false;
        release();
        return true;
    }

    void unload() {
        std::unique_lock lk(mu_);
        cv_.wait(lk, [&] { return !switching_; });
        switching_ = true;
        cv_.wait(lk, [&] { return active_ == 0; });
        stop_current(lk);
        switching_ = false;
        cv_.notify_all();
    }

    // Stops an idle model (idle_unload_s); called once a second.
    void tick() {
        if (reg_.idle_unload_s <= 0) return;
        std::unique_lock lk(mu_);
        if (cur_ && state_ == State::ready && !switching_ && active_ == 0 &&
            Clock::now() - last_use_ > std::chrono::seconds(reg_.idle_unload_s)) {
            bool waiting = false;
            for (auto& [mm, n] : waiting_) waiting |= n > 0;
            if (waiting) return;
            log_line(cur_->id + ": idle for " + std::to_string(reg_.idle_unload_s) + " s, stopping it");
            switching_ = true;
            stop_current(lk);
            switching_ = false;
            cv_.notify_all();
        }
    }

    // A child that died on its own (out of memory, a crash): forget it, the next request starts it again.
    void reap() {
        std::lock_guard lk(mu_);
        if (pid_ <= 0 || switching_) return;
        int st = 0;
        if (waitpid(pid_, &st, WNOHANG) == pid_) {
            error_ = cur_->id + ": the server process ended on its own (" +
                     (WIFSIGNALED(st) ? "signal " + std::to_string(WTERMSIG(st)) : "exit " + std::to_string(WEXITSTATUS(st))) +
                     "); the next request starts it again";
            log_line(error_);
            pid_ = -1;
            state_ = State::failed;
            cv_.notify_all();
        }
    }

    // Stops whatever runs or starts; a start in progress gives up.
    void shutdown() {
        stopping_ = true;
        std::unique_lock lk(mu_);
        if (switching_) {
            const pid_t pid = pid_;
            lk.unlock();
            if (pid > 0) stop_child(pid, reg_.stop_timeout_s);
            lk.lock();
            cv_.wait(lk, [&] { return !switching_; });
        }
        stop_current(lk);
    }

    struct Status {
        const Model* cur;
        State state;
        int active;
        bool switching;
        std::string error;
    };
    Status status() {
        std::lock_guard lk(mu_);
        return {cur_, state_, active_, switching_, error_};
    }

private:
    void stop_current(std::unique_lock<std::mutex>& lk) {
        if (pid_ > 0) {
            const pid_t pid = pid_;
            const std::string id = cur_ ? cur_->id : "?";
            lk.unlock();
            log_line(id + ": stopping (pid " + std::to_string(pid) + ")");
            const auto t = Clock::now();
            stop_child(pid, reg_.stop_timeout_s);
            log_line(id + ": stopped in " + std::to_string(std::chrono::duration<double>(Clock::now() - t).count()).substr(0, 4) + " s");
            lk.lock();
        }
        pid_ = -1;
        cur_ = nullptr;
        state_ = State::none;
    }

    bool switch_to(const Model* m, std::unique_lock<std::mutex>& lk, std::string& why) {
        stop_current(lk);
        cur_ = m;
        state_ = State::starting;
        error_.clear();
        lk.unlock();
        if (http_get(m->port, "/health", 300).status != 0) {
            why = m->id + ": port " + std::to_string(m->port) + " is already taken by another program";
            lk.lock();
            state_ = State::failed;
            error_ = why;
            return false;
        }
        log_line(m->id + ": starting " + m->exe);
        const auto t0 = Clock::now();
        const pid_t pid = spawn(*m);
        lk.lock();
        pid_ = pid;   // shutdown() may stop it while it starts
        lk.unlock();
        bool ok = false;
        while (pid > 0 && !stopping_.load() && Clock::now() - t0 < std::chrono::seconds(reg_.start_timeout_s)) {
            int st = 0;
            if (waitpid(pid, &st, WNOHANG) == pid) {
                why = m->id + ": the server process ended during its start (" +
                      (WIFSIGNALED(st) ? "signal " + std::to_string(WTERMSIG(st)) : "exit " + std::to_string(WEXITSTATUS(st))) +
                      ")" + (m->log.empty() ? "" : ", see " + m->log);
                break;
            }
            if (http_get(m->port, "/health", 1000).status == 200) {
                ok = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
        }
        if (!ok && why.empty())
            why = stopping_.load() ? m->id + ": the hub is stopping" : m->id + ": not ready after " + std::to_string(reg_.start_timeout_s) + " s";
        if (!ok && pid > 0) stop_child(pid, reg_.stop_timeout_s);
        lk.lock();
        if (!ok) {
            pid_ = -1;
            state_ = State::failed;
            error_ = why;
            log_line(why);
            return false;
        }
        pid_ = pid;
        state_ = State::ready;
        last_use_ = Clock::now();
        log_line(m->id + ": ready in " + std::to_string(std::chrono::duration<double>(Clock::now() - t0).count()).substr(0, 5) + " s");
        return true;
    }

    const Registry& reg_;
    std::mutex mu_;
    std::condition_variable cv_;
    const Model* cur_ = nullptr;
    State state_ = State::none;
    pid_t pid_ = -1;
    int active_ = 0;
    bool switching_ = false;
    std::map<const Model*, int> waiting_;
    Clock::time_point last_use_ = Clock::now();
    std::string error_;
    std::atomic<bool> stopping_{false};
};

// ------------------------------------------------------------------------------------------------ proxy

struct Pass {
    net::Response* res;
    long status = 0;
    std::string content_type = "application/octet-stream";
    std::vector<std::pair<std::string, std::string>> headers;
    bool begun = false;
    bool failed = false;
};

size_t header_cb(char* p, size_t s, size_t n, void* u) {
    auto* x = static_cast<Pass*>(u);
    std::string_view line(p, s * n);
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.remove_suffix(1);
    if (line.starts_with("HTTP/")) {   // a new response (also after a 100 Continue)
        x->headers.clear();
        const size_t sp = line.find(' ');
        x->status = sp == std::string_view::npos ? 0 : std::atol(std::string(line.substr(sp + 1, 3)).c_str());
        return s * n;
    }
    const size_t c = line.find(':');
    if (c == std::string_view::npos) return s * n;
    std::string name(line.substr(0, c));
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    std::string_view v = line.substr(c + 1);
    while (!v.empty() && v.front() == ' ') v.remove_prefix(1);
    if (name == "content-type") x->content_type = v;
    else if (name != "content-length" && name != "transfer-encoding" && name != "connection" && name != "keep-alive" &&
             name != "date" && name != "server")
        x->headers.emplace_back(std::move(name), std::string(v));
    return s * n;
}

size_t body_cb(char* p, size_t s, size_t n, void* u) {
    auto* x = static_cast<Pass*>(u);
    if (!x->begun) {
        for (const auto& [k, v] : x->headers) x->res->header(k, v);
        if (!x->res->begin(static_cast<int>(x->status ? x->status : 502), x->content_type)) return 0;
        x->begun = true;
    }
    if (!x->res->write(std::string_view(p, s * n))) {
        x->failed = true;
        return 0;   // the client is gone: curl stops, the model sees its connection close and cancels
    }
    return s * n;
}

int progress_cb(void* u, curl_off_t, curl_off_t, curl_off_t, curl_off_t) {
    return static_cast<Pass*>(u)->res->cancelled() ? 1 : 0;
}

void send_json(net::Response& res, int status, const std::string& body) { res.send(status, "application/json", body); }

std::string jstr(std::string_view s) {
    std::string out(json::escape_bound(s.size()) + 2, '\0');
    out[0] = '"';
    char* e = json::escape(out.data() + 1, s);
    *e++ = '"';
    out.resize(static_cast<size_t>(e - out.data()));
    return out;
}

const char* method_name(net::Method m) {
    switch (m) {
        case net::Method::kGet: return "GET";
        case net::Method::kHead: return "HEAD";
        case net::Method::kPost: return "POST";
        case net::Method::kPut: return "PUT";
        case net::Method::kDelete: return "DELETE";
        case net::Method::kOptions: return "OPTIONS";
        case net::Method::kPatch: return "PATCH";
    }
    return "GET";
}

void forward(net::Request& req, net::Response& res, const Model& m) {
    CURL* c = curl_easy_init();
    if (!c) return send_json(res, 500, R"({"error": {"message": "nibbler-hub: curl_easy_init failed"}})");
    Pass x{&res};
    const std::string url = "http://127.0.0.1:" + std::to_string(m.port) + std::string(req.target);
    curl_slist* hs = nullptr;
    for (const net::Header& h : req.headers) {
        if (h.name == "host" || h.name == "content-length" || h.name == "connection" || h.name == "transfer-encoding" ||
            h.name == "expect" || h.name == "keep-alive")
            continue;
        hs = curl_slist_append(hs, (std::string(h.name) + ": " + std::string(h.value)).c_str());
    }
    hs = curl_slist_append(hs, "Expect:");
    curl_easy_setopt(c, CURLOPT_URL, url.c_str());
    curl_easy_setopt(c, CURLOPT_CUSTOMREQUEST, method_name(req.method));
    if (req.method == net::Method::kHead) curl_easy_setopt(c, CURLOPT_NOBODY, 1L);
    if (!req.body.empty() || req.method == net::Method::kPost || req.method == net::Method::kPut || req.method == net::Method::kPatch) {
        curl_easy_setopt(c, CURLOPT_POSTFIELDS, req.body.data());
        curl_easy_setopt(c, CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(req.body.size()));
    }
    curl_easy_setopt(c, CURLOPT_HTTPHEADER, hs);
    curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(c, CURLOPT_TCP_NODELAY, 1L);
    curl_easy_setopt(c, CURLOPT_BUFFERSIZE, 16384L);
    curl_easy_setopt(c, CURLOPT_HEADERFUNCTION, header_cb);
    curl_easy_setopt(c, CURLOPT_HEADERDATA, &x);
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, body_cb);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, &x);
    curl_easy_setopt(c, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(c, CURLOPT_XFERINFOFUNCTION, progress_cb);
    curl_easy_setopt(c, CURLOPT_XFERINFODATA, &x);
    const CURLcode rc = curl_easy_perform(c);
    if (rc == CURLE_OK && !x.begun) {   // a response without a body
        for (const auto& [k, v] : x.headers) res.header(k, v);
        res.send(static_cast<int>(x.status ? x.status : 502), x.content_type, "");
    } else if (rc != CURLE_OK && !x.begun && !x.failed && !res.cancelled()) {
        send_json(res, 502, "{\"error\": {\"message\": " + jstr(m.id + ": " + curl_easy_strerror(rc)) + "}}");
    } else if (rc != CURLE_OK && x.begun && !x.failed) {
        res.abort();   // the model's answer broke off: the client must see it incomplete
    }
    curl_slist_free_all(hs);
    curl_easy_cleanup(c);
}

// The model a request names: the "model" member of a JSON body; empty when there is none.
std::string named_model(const net::Request& req) {
    if (req.body.empty()) return {};
    const std::string_view ct = req.header("content-type");
    if (ct.data() && ct.find("json") == std::string_view::npos) return {};
    json::Document doc;
    if (!doc.parse(std::string_view(req.body.data(), req.body.size()))) return {};
    const json::Value* m = doc.root().find("model");
    return m && m->is_string() ? std::string(m->as_string()) : std::string();
}

std::string model_not_found(const Registry& r, const std::string& name) {
    std::string ids;
    for (const Model& m : r.models) ids += (ids.empty() ? "" : ", ") + m.id;
    return "{\"error\": {\"type\": \"invalid_request_error\", \"code\": \"model_not_found\", \"message\": " +
           jstr("model " + name + " is not in the hub's registry (" + ids + ")") + "}}";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fputs("usage: nibbler-hub <registry.json>\n", stderr);
        return 2;
    }
    Registry reg;
    std::string err;
    if (!load_registry(argv[1], reg, err)) {
        std::fprintf(stderr, "nibbler-hub: %s\n", err.c_str());
        return 1;
    }
    curl_global_init(CURL_GLOBAL_DEFAULT);
    sigset_t stop;
    sigemptyset(&stop);
    sigaddset(&stop, SIGTERM);
    sigaddset(&stop, SIGINT);
    pthread_sigmask(SIG_BLOCK, &stop, nullptr);   // every thread after this one inherits it; sigwait below takes them
    signal(SIGPIPE, SIG_IGN);

    Hub hub(reg);
    net::Config nc;
    nc.address = reg.address;
    nc.port = reg.port;
    nc.api_key = reg.api_key;
    nc.write_timeout_ms = 600'000;   // a client may read a long answer slowly
    nc.idle_timeout_ms = 600'000;
    net::Server server(nc);

    server.route(net::Method::kGet, "/health", [&](net::Request&, net::Response& res) {
        const auto s = hub.status();
        std::string b = std::string("{\"status\": ") + (s.state == State::ready ? "\"ok\"" : "\"unavailable\"") +
                        ", \"service\": \"nibbler-hub\", \"model\": " + (s.cur ? jstr(s.cur->id) : "null") +
                        ", \"state\": \"" + state_name(s.state) + "\"}";
        send_json(res, s.state == State::ready ? 200 : 503, b);
    });
    auto models = [&](net::Request&, net::Response& res) {
        const auto s = hub.status();
        std::string b = "{\"object\": \"list\", \"data\": [";
        for (size_t i = 0; i < reg.models.size(); ++i) {
            const Model& m = reg.models[i];
            const bool on = s.cur == &m && s.state == State::ready;
            b += std::string(i ? ", " : "") + "{\"id\": " + jstr(m.id) + ", \"object\": \"model\", \"owned_by\": \"nibbler-hub\"" +
                 ", \"status\": {\"value\": \"" + (on ? "loaded" : s.cur == &m && s.state == State::starting ? "loading" : "unloaded") + "\"}}";
        }
        send_json(res, 200, b + "]}");
    };
    server.route(net::Method::kGet, "/v1/models", models);
    server.route(net::Method::kGet, "/models", models);
    server.route(net::Method::kGet, "/hub/status", [&](net::Request&, net::Response& res) {
        const auto s = hub.status();
        std::string b = "{\"model\": " + (s.cur ? jstr(s.cur->id) : std::string("null")) + ", \"state\": \"" + state_name(s.state) +
                        "\", \"active\": " + std::to_string(s.active) + ", \"switching\": " + (s.switching ? "true" : "false") +
                        ", \"error\": " + (s.error.empty() ? "null" : jstr(s.error)) + ", \"default\": " + jstr(reg.default_id) + "}";
        send_json(res, 200, b);
    });
    server.route(net::Method::kPost, "/hub/load", [&](net::Request& req, net::Response& res) {
        const std::string name = named_model(req);
        const Model* m = reg.find(name.empty() ? reg.default_id : name);
        if (!m) return send_json(res, 404, model_not_found(reg, name));
        std::string why;
        if (!hub.load(m, why)) return send_json(res, 503, "{\"error\": {\"message\": " + jstr(why) + "}}");
        send_json(res, 200, "{\"model\": " + jstr(m->id) + ", \"state\": \"ready\"}");
    });
    server.route(net::Method::kPost, "/hub/unload", [&](net::Request&, net::Response& res) {
        hub.unload();
        send_json(res, 200, R"({"model": null, "state": "none"})");
    });
    auto pass = [&](net::Request& req, net::Response& res) {
        const std::string name = named_model(req);
        const Model* m = nullptr;
        if (!name.empty()) m = reg.find(name);
        if (!name.empty() && !m && reg.reject_unknown) return send_json(res, 404, model_not_found(reg, name));
        if (!m) {
            const auto s = hub.status();
            m = s.cur ? s.cur : reg.find(reg.default_id);
        }
        std::string why;
        if (!hub.acquire(m, why)) return send_json(res, 503, "{\"error\": {\"message\": " + jstr(why) + "}}");
        forward(req, res, *m);
        hub.release();
    };
    for (net::Method mt : {net::Method::kGet, net::Method::kPost, net::Method::kPut, net::Method::kDelete, net::Method::kPatch})
        server.route(mt, "/*", pass);

    if (!server.start()) {
        std::fprintf(stderr, "nibbler-hub: %s\n", server.error());
        return 1;
    }
    log_line("listening on http://" + reg.address + ":" + std::to_string(server.port()) + ", " +
             std::to_string(reg.models.size()) + " models, default " + reg.default_id);

    std::atomic<bool> quit{false};
    std::thread house([&] {
        while (!quit.load()) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            hub.reap();
            hub.tick();
        }
    });
    std::thread pre;
    if (reg.preload)
        pre = std::thread([&] {
            std::string why;
            hub.load(reg.find(reg.default_id), why);
        });
    int sig = 0;
    sigwait(&stop, &sig);
    log_line(std::string("stopping (") + (sig == SIGTERM ? "SIGTERM" : "SIGINT") + ")");
    quit = true;
    house.join();
    server.stop(2000);
    hub.shutdown();
    if (pre.joinable()) pre.join();
    curl_global_cleanup();
    return 0;
}

#endif
