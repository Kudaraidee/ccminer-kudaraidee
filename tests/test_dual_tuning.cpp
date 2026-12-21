#include "../core/dual_tuning.hpp"

#include <initializer_list>
#include <iostream>
#include <string>

namespace {

int gPassed = 0;
int gFailed = 0;

void check(bool condition, const char* name) {
    if (condition) {
        ++gPassed;
    } else {
        ++gFailed;
        std::cout << "FAIL: " << name << "\n";
    }
}

void testBatch() {
    check(dualtune::adaptLaunchBatch(2560, 10.0, 4096) == 1280, "batch halves");
    check(dualtune::adaptLaunchBatch(256, 2.0, 4096) == 768, "batch grows");
    check(dualtune::adaptLaunchBatch(1280, 5.0, 4096) == 1280, "batch steady");
    check(dualtune::adaptLaunchBatch(2560, 1.0, 512) == 512, "batch user cap");
    check(dualtune::adaptLaunchBatch(256, 0.0, 4096) == 4096, "batch zero duration");

    for (int cap = 256; cap <= 4096; cap += 256) {
        for (int batch = 256; batch <= 4096; batch += 256) {
            for (double ms : {0.1, 1.0, 5.0, 20.0, 100.0}) {
                int next = dualtune::adaptLaunchBatch(batch, ms, cap);
                check(next >= 256 && next <= cap && next % 256 == 0, "batch invariants");
            }
        }
    }
}

}

int main() {
    testBatch();
    using dualtune::batchLimit;
    check(batchLimit(65536, 65536, 190, 9, 206, 216) < 65536, "reduce batch on primary loss");
    check(batchLimit(65536, 65536, 215, 4, 206, 216) == 65536, "honor batch limit");
    check(batchLimit(256, 65536, 190, 9, 206, 216) == 256, "minimum batch");
    using dualtune::nextDuty;
    check(nextDuty(65, 204, 7, 206) == 60, "protect primary");
    check(nextDuty(65, 207, 7, 206) == 70, "increase secondary");
    check(nextDuty(65, 207, 9, 206) == 65, "both on target");
    check(nextDuty(5, 180, 5, 206) == 5, "lower bound");
    check(nextDuty(100, 210, 7, 206) == 100, "upper bound");
    std::cout << gPassed << " passed, " << gFailed << " failed\n";
    return gFailed != 0;
}
