// Standalone host regression test. Link with mercahash_cpu.cpp.
#include "mercahash.h"
#include "cuda/mercahash_tune.h"
#include <cassert>
#include <cstring>
#include <vector>
#ifdef NDEBUG
#error This test requires assertions
#endif

int main(int argc, char **argv)
{
    static const char *const vectors[] = {
        "eb53364febf3cbe079be98c554f125ee3b78cc64d162fb831f4364f0f8b26dd8",
        "98c21c199742ff142100cc795857156909d73ac8fa81012a2803158dc0927b63",
        "306b4fd4000c5605e57f48395daf1e176c8cc92fd72a14440a9d028f4de93d62",
        "1328a9db2db6212d474953c5c5a5e20d91a04179d77c60c460ede9b61015243c",
        "2c3584c45afe5c1d9da5960519512a72fa8c2b12e2fef818ee4a11d9ce1b212d",
        "61660fe9341245f077278ebbf6ccd9f590848fc7ccd0d542fb546dc4944f575e",
        "921ed70fbd12e3cd51f03e34bfed923cc96e874ad22b05379c6ae14c610c8ede"
    };
    std::vector<unsigned long long> scratch(1 << 21);
    for (unsigned k = 0; k < 7; ++k) {
        unsigned char header[80], digest[32];
        for (unsigned j = 0; j < 80; ++j)
            header[j] = k == 0 ? 0 : k == 1 ? j : k == 2 ? 255 : (j * 37 + 11) & 255;
        if (k >= 4) {
            memset(header + 76, 0, 4);
            header[76] = k - 3;
        }
        mercahash_cpu_hash(digest, header, scratch.data());
        char hex[65];
        for (unsigned j = 0; j < 32; ++j) sprintf(hex + 2 * j, "%02x", digest[j]);
        assert(!strcmp(hex, vectors[k]));
    }
    puts("7 CPU vectors passed");

    using namespace mh_tune;
    for (unsigned cap : {8u, 23u, 64u, 120u}) {
        GpuTuneState t;
        t.record(1, 1, cap);
        t.record(8, 0, cap);
        assert(!t.samples);
        const unsigned winner = cap < 16 ? 8 : 16;
        for (unsigned i = 0; !t.ready; ++i) {
            assert(i < 36 && t.batch() <= cap);
            bool fast = t.batch_done ? t.config_idx == 2 : t.batch() == winner;
            t.record(t.batch(), t.batch() * (fast ? 1.0 : 2.0), cap);
        }
        assert(t.batch() == winner && t.config().bind_threads == 128 && t.config_idx == 2);
        if (argc == 2) {
            GpuTuneState restored;
            assert(t.save(argv[1], 6, 1, 6, cap));
            assert(!restored.load(argv[1], 8, 6, 6, cap));
            assert(!restored.load(argv[1], 6, 1, 6, cap + 1));
            assert(restored.load(argv[1], 6, 1, 6, cap));
            assert(restored.ready && restored.batch() == winner && restored.config_idx == 2);
        }
    }
    puts("Batch and kernel tuning passed");
}
