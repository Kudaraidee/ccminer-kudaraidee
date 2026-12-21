// Linux, standard Stratum V1. Each GPU owns its connection and nonce cursor.
// Keep all secondary jobs, responses and difficulty changes out of g_work.
#include "dual_tuning.hpp"
#include "dual_ratio.hpp"
#include "dual_active.hpp"
#include <condition_variable>
#include <mutex>
#include <cerrno>
namespace dual {
static std::string algo, url, user, password = "x", host, port;
static void report_pools(const char *primary)
{
    std::string endpoint(primary);
    size_t scheme = endpoint.find("://");
    size_t begin = scheme == std::string::npos ? 0 : scheme + 3;
    size_t end = endpoint.find_first_of("/?#", begin);
    if (end != std::string::npos) endpoint.resize(end);
    size_t at = endpoint.rfind('@');
    if (at != std::string::npos) endpoint.erase(begin, at + 1 - begin);
    applog(LOG_BLUE, "[verthash] Starting on %s", endpoint.c_str());
    applog(LOG_BLUE, "[sha3t] Starting on stratum+tcp://%s:%s", host.c_str(), port.c_str());
}
static bool automatic;
static bool lock_ratio = false;
static std::atomic<int> duty(100);
static std::atomic<bool> ready(false);
static std::atomic<bool> stopping(false);
static pthread_t threads[MAX_GPUS];
static int started;
static std::atomic<bool> paused[MAX_GPUS] = {};
// Serialize pause/resume notifications per GPU: Session::run waits on the
// condition variable while the primary is cooled, set_paused notifies it.
static std::mutex pause_mutex[MAX_GPUS];
static std::condition_variable pause_cv[MAX_GPUS];
// Thermal-pause window flag for fused auto tune: ccminer.cpp sets it via
// dual::mark_cooling() while the primary is cooled; each 5 s window holds
// once and consumes it.
static std::atomic<bool> cooling(false);
inline void mark_cooling() { cooling.store(true); }
// Pause or resume one GPU's fused SHA3t thread. Cheap atomic no-change check
// avoids taking the mutex when nothing changes; on resume the waiting
// Session::run is notified so the first fused batch does not miss SHA3t.
inline void set_paused(int thr_id, bool value)
{
    if (paused[thr_id].load() == value) return;
    std::lock_guard<std::mutex> lock(pause_mutex[thr_id]);
    paused[thr_id].store(value);
    if (!value) pause_cv[thr_id].notify_all();
}
static unsigned batch = 1u << 20;

static std::atomic<uint64_t> vh_count(0), sha_count(0);
// SHA hashes counted on this primary host thread since the previous paired
// batch: fused_count() accumulates them here and dual_primary_batch()
// consumes and clears the total on every call.
thread_local unsigned fused_tls_sha = 0;
// Set by ccminer.cpp while the primary is NVML-thermally throttled
// (delay_ms != 0): the single-GPU fused ratio tuner skips these batches so
// SHA3t is not starved during throttling.
static thread_local bool thermal_limited = false;
extern "C" void fused_count(unsigned n) { sha_count += n; fused_tls_sha += n; }
static std::atomic<unsigned> va(0), vt(0), sa(0), st(0), launch(0);
// Serialize pool replies so every GPU prints the session counters in order.
static std::mutex share_lock;
static double published_vh_hs = 0, published_sha_hs = 0;
static void report_share(bool secondary, bool ok, double diff,
                         const char *reason = nullptr, const char *suffix = "")
{
    std::lock_guard<std::mutex> lock(share_lock);
    auto &accepted = secondary ? sa : va;
    auto &total = secondary ? st : vt;
    if (ok) ++accepted;
    ++total;
    unsigned a = accepted.load(), r = total.load() - a;
    char extra[96] = {};
    if (opt_showdiff) {
        if (diff > 0)
            snprintf(extra, sizeof(extra), diff < 0.000001 ? "  diff %.6g" : "  diff %.6f", diff);
        else
            snprintf(extra, sizeof(extra), "  diff n/a");
    }
    bool colors = use_colors && !use_syslog;
    applog(ok ? LOG_NOTICE : LOG_WARNING,
           "[%-8s] %s%s%s  A:%-2u R:%u%s%s%s%s",
           secondary ? "SHA3t" : "Verthash",
           colors ? (ok ? CL_GRN : CL_RED) : "", ok ? "ACCEPTED" : "REJECTED",
           colors ? CL_N : "", a, r, extra, suffix,
           reason && !ok ? "  reason " : "", reason && !ok ? reason : "");
}

static bool fixed_duty;
static std::atomic<unsigned> ceiling(1u << 20);

// Cumulative counters let the final report include partial windows. The
// primary clock starts after the dataset and self-test, even if SHA3t ran early.
using Clock = std::chrono::steady_clock;
struct Sample {
    Clock::time_point at;
    uint64_t vh, sha;
};
static Sample start_sample{}, previous{};
static bool measuring;

static Sample snapshot()
{
    return {Clock::now(), vh_count.load(), sha_count.load()};
}

extern "C" void dual_primary_begin()
{
    std::lock_guard<std::mutex> lock(share_lock);
    if (measuring) return;
    start_sample = snapshot();
    measuring = true;
}

static void report_window(double vh, double sha, double seconds, int d)
{
    std::lock_guard<std::mutex> lock(share_lock);
    char label[48], debug[96] = {};
    if (opt_n_threads == 1)
        snprintf(label, sizeof(label), "GPU #%d", device_map[0]);
    else
        snprintf(label, sizeof(label), "Total");
    if (opt_debug)
        snprintf(debug, sizeof(debug), " | duty %d%% batch %u dt %.6f", d, launch.load(), seconds);
    applog(LOG_NOTICE, "[dual] %s: Verthash %.2f kH/s A:%u R:%u | SHA3t %.2f MH/s A:%u R:%u%s",
           label, vh, va.load(), vt.load() - va.load(), sha, sa.load(), st.load() - sa.load(), debug);
}

static void report_summary(Sample end)
{
    std::lock_guard<std::mutex> lock(share_lock);
    double seconds = std::chrono::duration<double>(end.at - start_sample.at).count();
    applog(LOG_NOTICE, "================ Dual Mining Summary ================");
    for (int i = 0; i < opt_n_threads; ++i) {
        int id = device_map[i];
        applog(LOG_INFO, "GPU #%d: %s", id, device_name[id] ? device_name[id] : "unknown");
    }
    if (!measuring || seconds <= 0) {
        applog(LOG_INFO, "Uptime: 00:00:00 (waiting for Verthash)");
    } else {
        unsigned t = (unsigned)seconds;
        applog(LOG_INFO, "Uptime: %02u:%02u:%02u", t / 3600, (t / 60) % 60, t % 60);
    }
    double vh = 0, sha = 0;
    if (measuring && seconds > 0) {
        vh = (end.vh - start_sample.vh) / seconds / 1000;
        sha = (end.sha - start_sample.sha) / seconds / 1e6;
    }
    applog(LOG_INFO, "Algorithm   Avg Hashrate   Accepted   Rejected");
    applog(LOG_INFO, "Verthash    %7.2f kH/s   %8u   %8u", vh, va.load(), vt.load() - va.load());
    applog(LOG_INFO, "SHA3t       %7.2f MH/s   %8u   %8u", sha, sa.load(), st.load() - sa.load());
    applog(LOG_NOTICE, "=====================================================");
}

extern "C" void dual_primary_batch(int gpu, uint32_t hashes, bool tuned, double elapsed = 0.0)
{
    vh_count += hashes;
    // Consume the SHA count accumulated on this thread since the previous
    // paired batch and start the next cycle from zero.
    unsigned tls_sha = fused_tls_sha;
    fused_tls_sha = 0;
    if (gpu || !tuned || stopping) return;
    static double baseline;
    Sample now = snapshot();

    // Single-GPU fused auto tuning from completed paired batches. Elapsed is
    // real batch time, so short cool/resume cycles keep their samples instead
    // of being discarded by the five-second wall window; that tuner is skipped
    // for this path and preserved for multi-GPU and elapsed == 0 callers.
    const bool active_tuner = elapsed > 0.0 && dual_ratio && automatic && opt_n_threads == 1 && !lock_ratio;
    if (active_tuner) {
        static dualtune::ActiveWindow window;
        double primary_khs = 0.0, secondary_mhs = 0.0;
        if (!thermal_limited && window.add(hashes, tls_sha, elapsed, 1u, primary_khs, secondary_mhs)) {
            unsigned before = fused_effective_ratio();
            if (!before) {
                // configure() seeds this; guard the window if it was bypassed.
                before = dual_ratio < 41u ? dual_ratio : 41u;
                fused_set_effective_ratio(before);
            }
            unsigned after = (unsigned)dualtune::tuneFusedRatio(
                (int)before, (int)dual_ratio, primary_khs, secondary_mhs);
            if (after != before) fused_set_effective_ratio(after);
            if (!opt_quiet)
                applog(LOG_NOTICE,
                       "[dual] fused ratio %u -> %u (Verthash %.2f kH/s GPU, SHA3t %.2f MH/s GPU)",
                       before, after, primary_khs, secondary_mhs);
        }
    }

    if (previous.at == Clock::time_point()) {
        previous = now;
        return;
    }
    double seconds = std::chrono::duration<double>(now.at - previous.at).count();
    if (seconds < dualtune::kDutyIntervalSeconds) return;
    double vh = (now.vh - previous.vh) / seconds / 1000;
    double sha = (now.sha - previous.sha) / seconds / 1e6;
    previous = now;
    {
        std::lock_guard<std::mutex> guard(share_lock);
        published_vh_hs = vh * 1000.0;
        published_sha_hs = sha * 1e6;
    }
    int d = duty.load();
    if (!opt_quiet) report_window(vh, sha, seconds, d);
    if (!automatic || active_tuner || lock_ratio) return;
    if (dual_ratio) {
        // Fused auto tune: dual_ratio is the immutable mode and ceiling; tune
        // the effective ratio inside [1, dual_ratio] instead of duty. Hold on
        // windows without SHA3t work or during a thermal pause.
        bool hold = cooling.exchange(false) || sha == 0;
        if (!hold) {
            unsigned before = fused_effective_ratio();
            if (!before) {
                // configure() seeds this; guard the window if it was bypassed.
                before = dual_ratio < 41u ? dual_ratio : 41u;
                fused_set_effective_ratio(before);
            }
            unsigned after = (unsigned)dualtune::tuneFusedRatio(
                (int)before, (int)dual_ratio, vh / opt_n_threads, sha / opt_n_threads);
            if (after != before) {
                fused_set_effective_ratio(after);
                applog(LOG_NOTICE,
                       "[dual] fused ratio %u -> %u (Verthash %.2f kH/s GPU, SHA3t %.2f MH/s GPU)",
                       before, after, vh / opt_n_threads, sha / opt_n_threads);
            }
        }
        return;
    }
    if (!baseline) {
        baseline = vh;
        // Begin at a conservative size while the GPU warms up.
        ceiling = batch < (1u << 19) ? batch : (1u << 19);
        duty = 65;
        ready = true;
    } else if (sha > 0) {
        double floor = baseline * .95;
        if (floor < 206 && baseline >= 206) floor = 206;
        ceiling = dualtune::batchLimit(ceiling, batch, vh, sha, floor, baseline);
        duty = dualtune::nextDuty(d, vh, sha, floor);
    }
}

static bool configure()
{
    if (algo.empty() && url.empty() && user.empty() && !automatic && !dual_requested) return true;
    const std::string prefix = "stratum+tcp://";
    size_t split = url.rfind(':');
    if ((dual_ratio && (fixed_duty || dual_blocks_per_sm)) || (automatic && fixed_duty) || algo != "sha3t" || opt_algo != ALGO_VERTHASH || user.empty() ||
        url.compare(0, prefix.size(), prefix) || split <= prefix.size() ||
        split == std::string::npos || opt_benchmark || opt_api_control || num_pools != 1 ||
        (lock_ratio && !(automatic && dual_ratio)))
        return false;
    host = url.substr(prefix.size(), split - prefix.size());
    port = url.substr(split + 1);
    if (port.empty() || port.size() > 5 || port.find_first_not_of("0123456789") != std::string::npos ||
        !atoi(port.c_str()) || atoi(port.c_str()) > 65535 || host.find_first_of("/@ :") != std::string::npos)
        return false;
    dual_stream_mode = true;
    ceiling = batch;
    if (dual_ratio && automatic) {
        // Fused auto tune: start the effective ratio at min(N, 41) and let the
        // SHA3t stream start immediately. The tuner moves the effective ratio;
        // dual_ratio stays the immutable mode and ceiling.
        fused_set_effective_ratio(lock_ratio ? dual_ratio : (dual_ratio < 41u ? dual_ratio : 41u));
        ready = true;
    } else
        ready = !automatic;
    return true;
}

static std::string str(json_t *array, size_t i)
{
    const char *v = json_string_value(json_array_get(array, i));
    return v ? v : "";
}

static bool valid_hex(const std::string &s)
{
    return !(s.size() & 1) && s.find_first_not_of("0123456789abcdefABCDEF") == std::string::npos;
}

struct Session {
    int fd = -1, gpu, size = 0, id = 3;
    bool authorized = false, active = false;
    // Record difficulty before the next nonce or job overwrites w.
    // A new session starts a fresh request ID space on reconnect.
    std::map<int, double> pending;
    bool received_diff = false;
    double diff = 1, job_diff = 1;
    std::string buffer, extra, nonce2, job, ntime;
    json_t *params = nullptr;
    struct work w = {};
    ~Session() { if (fd >= 0) close(fd); json_decref(params); }

    bool send_request(int seq, const char *method, json_t *args)
    {
        json_t *obj = json_pack("{s:i,s:s,s:o}", "id", seq, "method", method, "params", args);
        if (!obj) return false;
        char *raw = json_dumps(obj, JSON_COMPACT);
        json_decref(obj);
        if (!raw) return false;
        std::string line(raw);
        free(raw);
        line += '\n';
        for (size_t pos = 0; pos < line.size();) {
            ssize_t n = send(fd, line.data() + pos, line.size() - pos, MSG_NOSIGNAL);
            if (n <= 0) return false;
            pos += n;
        }
        return true;
    }

    bool header()
    {
        std::string coin = str(params, 2) + extra + nonce2 + str(params, 3);
        std::string prev = str(params, 1), version = str(params, 5), bits = str(params, 6);
        job = str(params, 0);
        ntime = str(params, 7);
        json_t *branches = json_array_get(params, 4);
        if (!size || job.empty() || coin.empty() || !valid_hex(coin) || !json_is_array(branches) ||
            prev.size() != 64 || version.size() != 8 || bits.size() != 8 || ntime.size() != 8 ||
            !valid_hex(prev + version + bits + ntime)) return false;
        std::vector<unsigned char> bytes(coin.size()/2);
        unsigned char root[64];
        if (!hex2bin(bytes.data(), coin.c_str(), bytes.size())) return false;
        sha256d(root, bytes.data(), bytes.size());
        for (size_t i = 0; i < json_array_size(branches); ++i) {
            std::string branch = str(branches, i);
            if (branch.size() != 64 || !valid_hex(branch) || !hex2bin(root+32, branch.c_str(), 32)) return false;
            sha256d(root, root, 64);
        }
        memset(&w, 0, sizeof(w));
        hex2bin(w.data, version.c_str(), 4);
        hex2bin(w.data+1, prev.c_str(), 32);
        for (int i = 0; i < 8; ++i) w.data[9+i] = be32dec(root + 4*i);
        hex2bin(w.data+17, ntime.c_str(), 4);
        hex2bin(w.data+18, bits.c_str(), 4);
        work_set_target(&w, job_diff);
        active = true;
        return true;
    }

    bool message(json_t *msg)
    {
        json_t *p = json_object_get(msg, "params"), *r = json_object_get(msg, "result");
        const char *method = json_string_value(json_object_get(msg, "method"));
        if (!method) {
            int seq = json_integer_value(json_object_get(msg, "id"));
            if (seq == 1) {
                extra = str(r, 1);
                size = json_integer_value(json_array_get(r, 2));
                if (!valid_hex(extra) || size < 1 || size > 32) return false;
                return send_request(2, "mining.authorize", json_pack("[s,s]", user.c_str(), password.c_str()));
            }
            if (seq == 2) { authorized = json_is_true(r); return authorized; }
            auto reply = pending.find(seq);
            if (reply != pending.end()) {
                json_t *error = json_object_get(msg, "error");
                const char *why = json_string_value(error);
                if (!why) why = json_string_value(json_array_get(error, 1));
                if (!why) why = json_string_value(json_object_get(error, "message"));
                if (!why) why = json_string_value(json_object_get(error, "msg"));
                report_share(true, json_is_true(r) && (!error || json_is_null(error)),
                             reply->second, why);
                pending.erase(reply);
            }
        } else if (!strcmp(method, "mining.set_difficulty")) {
            double next = json_number_value(json_array_get(p, 0));
            if (!(next >= 1e-9 && next <= 1e60)) return false;
            if (!received_diff || next != diff)
                applog(LOG_WARNING, "[sha3t] Stratum difficulty set to %.12g", next);
            received_diff = true;
            diff = next;
            return true;
        } else if (!strcmp(method, "mining.notify")) {
            if (!size || json_array_size(p) < 9 || !json_is_string(json_array_get(p,2)) || !json_is_string(json_array_get(p,3))) return false;
            json_decref(params);
            params = json_incref(p);
            job_diff = diff;
            nonce2.assign(size * 2, '0');
            return header();
        } else if (!strcmp(method, "mining.set_extranonce")) {
            extra = str(p, 0);
            size = json_integer_value(json_array_get(p, 1));
            active = false;
            return valid_hex(extra) && size > 0 && size <= 32;
        }
        return true;
    }

    bool mine()
    {
        using namespace std::chrono;
        auto start = steady_clock::now();
        unsigned long done = 0;
        unsigned batch = current;
        if (UINT32_MAX - w.data[19] < batch) {
            size_t i = nonce2.find_last_not_of('f');
            if (i == std::string::npos) return false;
            nonce2[i] = "0123456789abcdef"[1 + (nonce2[i] <= '9' ? nonce2[i]-'0' : nonce2[i]-'a'+10)];
            nonce2.replace(i+1, std::string::npos, nonce2.size()-i-1, '0');
            if (!header()) return false;
        }
        unsigned end = w.data[19] + batch;
        int found = scanhash_sha3t(gpu, &w, end, &done);
        w.data[19] = end - batch + done;
        if (!dual_ratio) sha_count += done;
        launch = done;
        auto finished = steady_clock::now();
        double ms = duration<double, std::milli>(finished-start).count();
        // Low-priority work can wait for an entire primary launch. In that
        // case amortize queue latency instead of shrinking to tiny launches.
        unsigned cap = ceiling.load();
        unsigned target = ms > 12 ? cap :
            dualtune::adaptLaunchBatch(batch, ms, cap);
        current = ((3 * batch + target + 512) / 1024) * 256;
        if (current > cap) current = cap;
        for (int n = 0; n < found; ++n) {
            char hex[9];
            snprintf(hex, sizeof(hex), "%08x", swab32(w.nonces[n]));
            if (pending.size() >= 1024) return false;
            int seq = id++;
            if (!send_request(seq, "mining.submit", json_pack("[s,s,s,s,s]", user.c_str(),
                job.c_str(), nonce2.c_str(), ntime.c_str(), hex))) return false;
            pending.emplace(seq, w.sharediff[n]);
        }
        int d = duty.load();
        next = finished + (finished - start) * (100-d) / d;
        return true;
    }

    unsigned current = ceiling.load();
    std::chrono::steady_clock::time_point next;
    void run()
    {
        addrinfo hints = {}, *addresses = nullptr;
        hints.ai_socktype = SOCK_STREAM;
        if (getaddrinfo(host.c_str(), port.c_str(), &hints, &addresses)) return;
        for (auto a = addresses; a; a = a->ai_next) {
            fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
            if (fd < 0) continue;
            timeval timeout = {5, 0};
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
            if (!connect(fd, a->ai_addr, a->ai_addrlen)) break;
            close(fd);
            fd = -1;
        }
        freeaddrinfo(addresses);
        if (fd < 0 || !send_request(1, "mining.subscribe", json_pack("[s]", "ccminer/dual"))) return;
        time_t last = time(NULL);

        while (!stopping && time(NULL) - last < 180) {
            pollfd f = {fd, POLLIN, 0};
            bool paused = dual::paused[gpu];
            if (paused) {
                // Wait efficiently for resume instead of re-polling every 50 ms:
                // wake immediately when the primary unpauses or stops, or after
                // the timeout so Stratum is still serviced while paused. The
                // mutex is released while waiting and no GPU work is issued.
                std::unique_lock<std::mutex> lock(dual::pause_mutex[gpu]);
                dual::pause_cv[gpu].wait_for(lock, std::chrono::milliseconds(50),
                    [&] { return !dual::paused[gpu].load() || stopping.load(); });
                // Recheck after the wait: timeout or spurious wakeup may leave
                // us paused, in which case only service Stratum nonblockingly.
                paused = dual::paused[gpu];
            }
            bool scan = authorized && active && !paused &&
                        std::chrono::steady_clock::now() >= next;
            // Nonblocking poll while paused so Stratum replies are still
            // serviced; normal timeouts apply once mining resumes.
            int rc = poll(&f, 1, paused ? 0 : (scan ? 0 : active && authorized ? 1 : 200));
            if (rc < 0) {
                if (errno == EINTR) continue;
                if (!stopping) gpulog(LOG_WARNING, gpu, "[sha3t] poll error %d", errno);
                return;
            }
            if (!rc) {
                if (scan && !mine()) return;
                continue;
            }
            char buf[4096];
            ssize_t n = recv(fd, buf, sizeof(buf), MSG_DONTWAIT);
            if (n < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                if (!stopping) gpulog(LOG_WARNING, gpu, "[sha3t] recv error %d", errno);
                return;
            }
            if (n == 0) {
                if (!stopping) gpulog(LOG_WARNING, gpu, "[sha3t] remote EOF");
                return;
            }
            last = time(NULL);
            buffer.append(buf, n);
            if (buffer.size() > 1048576) return;
            size_t end;
            while ((end = buffer.find('\n')) != std::string::npos) {
                json_error_t error;
                json_t *msg = JSON_LOADS(buffer.substr(0, end).c_str(), &error);
                buffer.erase(0, end+1);
                bool ok = msg && message(msg);
                json_decref(msg);
                if (!ok) return;
            }
        }
        if (!stopping) gpulog(LOG_WARNING, gpu, "[sha3t] idle timeout");
    }
};

static void *worker(void *arg)
{
    sigset_t blocked;
    sigemptyset(&blocked);
    sigaddset(&blocked, SIGINT);
    sigaddset(&blocked, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &blocked, nullptr);
    int gpu = (intptr_t)arg;
    while (!ready && !stopping) usleep(100000);
    while (!stopping) {
        Session s;
        s.gpu = gpu;
        s.run();
        if (!stopping) gpulog(LOG_WARNING, gpu, "[sha3t] disconnected, retrying in 5s");
        for (int i = 0; i < 50 && !stopping; ++i) usleep(100000);
    }
    free_sha3t(gpu);
    return nullptr;
}
}
