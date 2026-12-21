// Build from the repository root with g++ -std=c++11 tests/dual_stratum.cpp -ljansson -lcrypto -pthread
#include <atomic>
#include <map>
#include <mutex>
#include <cstdarg>
#include <chrono>
#include <vector>
#include <string>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <signal.h>
#include <cassert>
#include <cstring>
#include <jansson.h>
#include <openssl/sha.h>
#include <arpa/inet.h>
#define JSON_LOADS(s,e) json_loads(s,0,e)
#define MAX_GPUS 8
#define ALGO_VERTHASH 1
#define gpulog(...) ((void)0)
bool opt_showdiff = true, use_syslog = false, use_colors = false;
enum { LOG_NOTICE, LOG_WARNING, LOG_RAW, LOG_BLUE, LOG_INFO };
#define CL_GRN ""
#define CL_RED ""
#define CL_N ""
static std::string last_line, previous_line, transcript;
static unsigned lines;
void applog(int level, const char *fmt, ...) {
    assert(level != LOG_RAW); // The normal logger supplies the full timestamp.
    if (strstr(fmt, "Starting on")) assert(level == LOG_BLUE);
    if (strstr(fmt, "Stratum difficulty set")) assert(level == LOG_WARNING);
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    previous_line = last_line;
    ++lines;
    last_line = buf;
    transcript += last_line + "\n";
    puts(buf);
}
bool dual_requested, dual_stream_mode, opt_benchmark, opt_api_control;
int opt_algo = 1, num_pools = 1, opt_n_threads = 1;
bool opt_debug = false, opt_quiet = false;
short device_map[MAX_GPUS] = {2};
const char *device_name[MAX_GPUS] = {nullptr, nullptr, "Test GPU"};
struct work { uint32_t data[32], nonces[2]; double diff, sharediff[2]; };
void work_set_target(work *w, double d) { w->diff = d; }
void free_sha3t(int) {}
int scanhash_sha3t(int, work *w, unsigned, unsigned long *done) {
    *done = 256;
    w->nonces[0] = 0x12345678;
    w->nonces[1] = 0x11223344;
    w->sharediff[0] = 0.004721;
    w->sharediff[1] = 0.001312;
    return 2;
}
uint32_t swab32(uint32_t x) { return __builtin_bswap32(x); }
uint32_t be32dec(const unsigned char *b) { uint32_t v; memcpy(&v,b,4); return ntohl(v); }
bool hex2bin(void *out, const char *s, size_t n) {
    for (size_t i=0; i<n; ++i)
        if (sscanf(s+2*i,"%2hhx",(unsigned char*)out+i)!=1) return false;
    return true;
}
void sha256d(unsigned char *out, const unsigned char *in, int len) {
    unsigned char first[32];
    SHA256(in, len, first);
    SHA256(first, 32, out);
}
unsigned dual_ratio = 0, dual_blocks_per_sm = 0;
#include "../core/dual_sha3t.hpp"

int main() {
    using namespace dual;
    algo="sha3t"; user="test"; url="stratum+tcp://localhost:3339";
    assert(configure() && dual_stream_mode);
    report_pools("stratum+tcp://user:secret@localhost:6144/?token=secret");
    assert(previous_line == "[verthash] Starting on stratum+tcp://localhost:6144");
    assert(last_line == "[sha3t] Starting on stratum+tcp://localhost:3339");
    Session s;
    int pair[2];
    assert(!socketpair(AF_UNIX,SOCK_STREAM,0,pair));
    s.fd=pair[0]; s.gpu=0;
    auto feed=[&](const char *raw) {
        json_t *j=json_loads(raw,0,nullptr); assert(j);
        bool ok=s.message(j); json_decref(j); return ok;
    };
    assert(feed(R"({"id":1,"result":[[],"abcd",4]})"));
    char data[1024]={};
    assert(read(pair[1], data, 1023)>0 && strstr(data,"mining.authorize"));
    assert(feed(R"({"id":2,"result":true})") && s.authorized);
    assert(feed(R"({"method":"mining.set_difficulty","params":[0.01]})"));
    assert(last_line == "[sha3t] Stratum difficulty set to 0.01");
    unsigned count = lines;
    assert(feed(R"({"method":"mining.set_difficulty","params":[0.01]})"));
    assert(lines == count);
    assert(feed(R"({"method":"mining.notify","params":["job","0000000000000000000000000000000000000000000000000000000000000000","01","02",[],"20000000","1d00ffff","66991122",true]})"));
    assert(s.w.data[0]==0x20 && s.w.data[17]==0x22119966 && s.w.diff==0.01);
    assert(feed(R"({"method":"mining.set_difficulty","params":[1]})"));
    assert(s.w.diff==0.01 && s.mine());
    memset(data,0,sizeof(data));
    assert(read(pair[1],data,1023)>0 && strstr(data,R"(["test","job","00000000","66991122","78563412"])"));
    s.w.sharediff[0] = s.w.sharediff[1] = 9;
    assert(feed(R"({"id":4,"result":true})"));
    assert(last_line == "[SHA3t   ] ACCEPTED  A:1  R:0  diff 0.001312");
    assert(feed(R"({"id":4,"result":true})") && sa == 1 && st == 1);
    assert(feed(R"({"id":3,"result":true})") && sa == 2 && st == 2);
    assert(last_line.find("[SHA3t   ] ACCEPTED  A:2  R:0  diff 0.004721") != std::string::npos);
    assert(s.mine());
    assert(feed(R"({"id":5,"result":false,"error":[21,"stale",null]})"));
    assert(last_line.find("REJECTED  A:2  R:1  diff 0.004721  reason stale") != std::string::npos);
    report_share(false, true, 0.001312);
    assert(last_line.find("[Verthash] ACCEPTED  A:1  R:0  diff 0.001312") != std::string::npos);
    report_share(false, false, 0);
    assert(last_line.find("diff n/a") != std::string::npos);
    assert(!feed(R"({"method":"mining.notify","params":[]})"));
    assert(!feed(R"({"method":"mining.set_difficulty","params":[0]})"));
    assert(s.diff == 1 && last_line.find("diff n/a") != std::string::npos);
    close(pair[1]);
    report_window(209.33, 8.58, 5.1, 100);
    assert(last_line == "[dual] GPU #2: Verthash 209.33 kH/s A:1 R:1 | SHA3t 8.58 MH/s A:2 R:1");
    opt_debug = true;
    launch = 2048;
    report_window(210, 8.61, 5.123, 100);
    assert(last_line.find("duty 100% batch 2048 dt 5.123") != std::string::npos);
    report_summary(snapshot());
    assert(transcript.find("waiting for Verthash") != std::string::npos);
    sha_count = 123456789; // work before the primary passed its self-test
    dual_primary_begin();
    auto start = start_sample;
    dual_primary_batch(0, 209330, true);
    fused_count(8580000);
    dual_primary_begin();
    assert(start_sample.at == start.at);
    Sample end = snapshot();
    end.at = start.at + std::chrono::seconds(1);
    transcript.clear();
    report_summary(end);
    assert(transcript.find("GPU #2: Test GPU") != std::string::npos);
    assert(transcript.find("Uptime: 00:00:01") != std::string::npos);
    assert(transcript.find("209.33 kH/s") != std::string::npos);
    assert(transcript.find("8.58 MH/s") != std::string::npos);
    assert(transcript.find("         2          1") != std::string::npos);

    // Precise debug dt: six decimal places (microseconds)
    report_window(211, 8.62, 5.123456, 65);
    assert(last_line.find("duty 65% batch 2048 dt 5.123456") != std::string::npos);

    assert(vh_count.load() == 209330);

    // Summary with measuring but zero elapsed time reports zero rates
    Sample zero_end = start_sample;
    transcript.clear();
    report_summary(zero_end);
    assert(transcript.find("Uptime: 00:00:00") != std::string::npos);
    assert(transcript.find("0.00 kH/s") != std::string::npos);
    assert(transcript.find("0.00 MH/s") != std::string::npos);

    // dualtune::tuneFusedRatio(current_ratio, max_ratio, vh_kH/s, sha_MH/s)
    assert(dualtune::tuneFusedRatio(41, 44, 205, 8.4) == 40);
    assert(dualtune::tuneFusedRatio(41, 44, 210, 10.1) == 40);
    assert(dualtune::tuneFusedRatio(41, 44, 207, 7.9) == 42);
    assert(dualtune::tuneFusedRatio(41, 44, 206, 7.9) == 41);
    // lower and upper bound clamping
    assert(dualtune::tuneFusedRatio(44, 44, 210, 7.5) == 44);
    assert(dualtune::tuneFusedRatio(1, 44, 205, 10.1) == 1);

    ::dual_ratio = 44;
    automatic = true;
    assert(configure() && ready && fused_effective_ratio() == 41);
    opt_quiet = true;
    previous = {Clock::now() - std::chrono::seconds(6), vh_count.load(), sha_count.load()};
    fused_count(50000000);
    dual_primary_batch(0, 1000000, true);
    assert(fused_effective_ratio() == 40);   // 41 -> 40 decrease
    assert(published_vh_hs > 0);
    assert(published_sha_hs > 0);
    // after mark_cooling() the ratio still holds at 40
    mark_cooling();
    previous = {Clock::now() - std::chrono::seconds(6), vh_count.load(), sha_count.load()};
    fused_count(50000000);
    dual_primary_batch(0, 1000000, true);
    assert(fused_effective_ratio() == 40);   // holds during cooling
    // zero secondary rate holds the ratio
    previous = {Clock::now() - std::chrono::seconds(6), vh_count.load(), sha_count.load()};
    dual_primary_batch(0, 1000000, true);
    assert(fused_effective_ratio() == 40);   // holds with zero secondary rate

    // New 4-arg single-GPU active tuner API, deterministic.
    opt_n_threads = 1;
    opt_quiet = true;
    assert(fused_effective_ratio() == 40);   // existing effective ratio is 40
    for (int burst = 0; burst < 4; ++burst) {
        mark_cooling();
        set_paused(0, true);  assert(paused[0]);
        set_paused(0, false); assert(!paused[0]);
        fused_count(8000000);
        dual_primary_batch(0, 200000, true, 1.0);
        assert(fused_effective_ratio() == 40);   // holds at 40 within first 5 active seconds
    }
    // One unpaired primary batch (no fused_count), elapsed 1s: ratio still 40.
    dual_primary_batch(0, 200000, true, 1.0);
    assert(fused_effective_ratio() == 40);   // holds with no paired SHA3t work
    // Paired burst: 8M secondary + 200k primary over 1s must decrease to 39.
    fused_count(8000000);
    dual_primary_batch(0, 200000, true, 1.0);
    assert(fused_effective_ratio() == 39);   // 40 -> 39
    // No immediate second decrease within the next second.
    fused_count(8000000);
    dual_primary_batch(0, 200000, true, 1.0);
    assert(fused_effective_ratio() == 39);   // cooldown window holds at 39
    // Thermally limited batches are skipped by the single-GPU tuner so SHA3t
    // is not starved during throttling: the ratio stays at 39 while limited,
    // then decreases to 38 once the limit clears.
    thermal_limited = true;
    fused_count(39000000);
    dual_primary_batch(0, 1000000, true, 5.0);
    assert(fused_effective_ratio() == 39);   // stays 39 during thermal limit
    thermal_limited = false;
    fused_count(39000000);
    dual_primary_batch(0, 1000000, true, 5.0);
    assert(fused_effective_ratio() == 38);   // 39 -> 38 after thermal limit clears

    // dual::lock_ratio: fixed fused ratio with thermal control retained.
    dual::lock_ratio = true;
    automatic = false;
    ::dual_ratio = 0;
    // Locked configure is rejected without automatic and without dual_ratio.
    assert(!configure());                 // automatic == false, dual_ratio == 0
    automatic = true;
    assert(!configure());                 // automatic == true, dual_ratio == 0
    ::dual_ratio = 41;
    assert(configure() && fused_effective_ratio() == 41);  // locked at exactly 41
    // Slow paired batches unthrottled over 5 s: legacy wall-time branch
    // (previous 6 s ago) publishes rates and the locked ratio holds at 41.
    previous = {Clock::now() - std::chrono::seconds(6),
                vh_count.load(), sha_count.load()};
    fused_count(4000000);
    dual_primary_batch(0, 500000, true, 5.0);
    assert(fused_effective_ratio() == 41);   // locked ratio unchanged
    assert(published_vh_hs > 0);
    assert(published_sha_hs > 0);
}
