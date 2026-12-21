#include "../cuda/fused_index.hpp"
#include <cassert>
#include <vector>

int main() {
    assert(fused::secondary_lane(127) == -1);
    assert(fused::secondary_lane(128) == 0);
    assert(fused::secondary_lane(159) == 31);
    assert(fused::secondary_lane(160) == -1);
    for (unsigned blocks : {1u, 16u, 1024u, 2048u}) {
        for (unsigned count : {0u, 1u, 31u, 32u, 33u, 640u, 655359u, 1310720u}) {
            std::vector<unsigned char> seen(count);
            for (unsigned b = 0; b < blocks; ++b)
                for (int t = 128; t < 160; ++t)
                    for (unsigned n = fused::first(b,t); n < count; n += fused::stride(blocks))
                        assert(++seen[n] == 1);
            for (auto n : seen) assert(n == 1);
        }
    }
}
