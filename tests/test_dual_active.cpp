#include "../core/dual_active.hpp"

#include <cstdio>

namespace {

int gPassed = 0;
int gFailed = 0;

void check(bool condition, const char* name) {
    if (condition) {
        ++gPassed;
    } else {
        ++gFailed;
        std::printf("FAIL: %s\n", name);
    }
}

} // namespace

int main() {
    using dualtune::ActiveWindow;

    ActiveWindow window;
    double primary_khs = -1.0, secondary_mhs = -1.0;

    // Invalid input must neither accumulate nor fire.
    check(!window.add(1000, 1000000u, 0.0, 1u, primary_khs, secondary_mhs), "zero elapsed");
    check(!window.add(1000, 1000000u, 1.0, 0u, primary_khs, secondary_mhs), "zero workers");
    check(!window.add(0u, 0u, 5.0, 1u, primary_khs, secondary_mhs), "zero primary and secondary");

    // Five 1 s paired batches complete the five-second active window.
    for (int i = 0; i < 4; ++i)
        check(!window.add(1000, 1000000u, 1.0, 1u, primary_khs, secondary_mhs), "partial window");
    check(window.add(1000, 1000000u, 1.0, 1u, primary_khs, secondary_mhs), "window complete");
    check(primary_khs == 1.0, "primary rate");
    check(secondary_mhs == 1.0, "secondary rate");

    // Window reset: a fresh window does not fire immediately.
    check(!window.add(1000, 1000000u, 1.0, 1u, primary_khs, secondary_mhs), "reset partial");
    primary_khs = secondary_mhs = -1.0;
    for (int i = 0; i < 3; ++i)
        window.add(1000, 1000000u, 1.0, 1u, primary_khs, secondary_mhs);
    check(window.add(1000, 1000000u, 1.0, 1u, primary_khs, secondary_mhs), "second window complete");
    check(primary_khs == 1.0, "second window primary rate");

    // Uneven elapsed times accumulate toward the same five-second window.
    ActiveWindow uneven;
    check(!uneven.add(2000, 2000000u, 0.5, 1u, primary_khs, secondary_mhs), "uneven partial");
    check(!uneven.add(3000, 3000000u, 1.5, 1u, primary_khs, secondary_mhs), "uneven partial");
    check(!uneven.add(4000, 4000000u, 1.0, 1u, primary_khs, secondary_mhs), "uneven partial");
    check(!uneven.add(1000, 1000000u, 1.0, 1u, primary_khs, secondary_mhs), "uneven partial");
    check(uneven.add(5000, 5000000u, 2.0, 1u, primary_khs, secondary_mhs), "uneven complete");
    check(primary_khs == 2.5, "uneven primary rate");
    check(secondary_mhs == 2.5, "uneven secondary rate");

    std::printf("%d passed, %d failed\n", gPassed, gFailed);
    return gFailed != 0;
}
