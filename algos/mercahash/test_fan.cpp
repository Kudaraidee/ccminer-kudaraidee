// Host-only test. No fan speed commands are sent to physical GPUs.
#include <cassert>
#include <cstdio>
#include "core/gpu/nvml.h"
#include "mercahash_fan.h"
#include "fan_client.h"
#ifdef NDEBUG
#error This test requires assertions
#endif

static unsigned speeds[2], writes, resets;
static int manual = -1, denied = -1, reset_error = -1;

static nvmlReturn_t count_fans(nvmlDevice_t, unsigned *n)
{
    *n = 2;
    return NVML_SUCCESS;
}
static nvmlReturn_t policy(nvmlDevice_t, unsigned i, unsigned *mode)
{
    *mode = int(i) == manual;
    return NVML_SUCCESS;
}
static nvmlReturn_t set_fan(nvmlDevice_t, unsigned i, unsigned value)
{
    if (int(i) == denied) return NVML_ERROR_NO_PERMISSION;
    assert(i < 2 && value <= 100 && value >= 50);
    speeds[i] = value;
    ++writes;
    return NVML_SUCCESS;
}
static nvmlReturn_t reset_fan(nvmlDevice_t, unsigned i)
{
    if (int(i) == reset_error) return NVML_ERROR_UNKNOWN;
    assert(i < 2);
    speeds[i] = 0;
    ++resets;
    return NVML_SUCCESS;
}

static bool enable_failed, set_failed, xmanual, mismatch, wrong_gpu, reset_denied;
static unsigned xtarget;
static nvmlReturn_t get_uuid(nvmlDevice_t, char *uuid, unsigned len)
{
    snprintf(uuid, len, "GPU-test");
    return NVML_SUCCESS;
}
static bool fake_x(mh_fan::XFan::Op op, unsigned value, const char *expected, char *, size_t)
{
    using X = mh_fan::XFan;
    switch (op) {
        case X::UUID: return !wrong_gpu && !strcmp(expected, "GPU-test");
        case X::MODE: return !strcmp(expected, xmanual ? "1" : "0");
        case X::ENABLE: if (enable_failed) return false; xmanual = true; return true;
        case X::SET: if (set_failed) return false; assert(xmanual); xtarget = value; return true;
        case X::SPEED: return !mismatch && unsigned(atoi(expected)) == xtarget;
        case X::AUTO: if (!reset_denied) xmanual = false; return !reset_denied;
    }
    return false;
}

int main()
{
    assert(mh_fan::fan_index(nullptr, 1) == 0);
    assert(mh_fan::fan_index(nullptr, 0) == -1);
    assert(mh_fan::fan_index(nullptr, 2) == -1);
    assert(mh_fan::fan_index("1", 2) == 1);
    assert(mh_fan::fan_index("2", 2) == -1);
    assert(mh_fan::fan_index("1x", 2) == -1);
    assert(mh_fan::fan_index("4294967296", 2) == -1);
    char bytes[16] = {}, uuid[41];
    assert(!mh_fan::format_uuid(bytes, uuid));
    for (int i = 0; i < 16; ++i) bytes[i] = char(17*i);
    assert(mh_fan::format_uuid(bytes, uuid));
    assert(!strcmp(uuid, "GPU-00112233-4455-6677-8899-aabbccddeeff"));

    mh_fan::Driver api;
    api.count = count_fans;
    api.policy = policy;
    api.set = set_fan;
    api.reset = reset_fan;
    mh_fan::Fans card;
    assert(card.update(api, 0) == NVML_SUCCESS && !writes);
    manual = 1;
    assert(card.update(api, 72) == NVML_ERROR_IN_USE && !writes);
    manual = -1;
    assert(card.update(api, 65) == NVML_SUCCESS && speeds[0] == 100 && speeds[1] == 100);
    assert(card.update(api, 73) == NVML_SUCCESS && card.target == 100);
    assert(card.update(api, 74) == NVML_SUCCESS && card.target == 100);
    assert(card.update(api, 70) == NVML_SUCCESS && card.target == 100 && writes == 2);
    assert(card.update(api, 70) == NVML_SUCCESS && card.target == 100);
    assert(card.update(api, 0) == NVML_SUCCESS && !card.owned && resets == 2);
    denied = 1;
    assert(card.update(api, 70) == NVML_ERROR_NO_PERMISSION && card.owned == 1);
    assert(card.release(api) == NVML_SUCCESS && !card.owned && resets == 3);
    denied = -1;
    assert(card.update(api, 78) == NVML_SUCCESS && card.owned == 3);
    reset_error = 0;
    assert(card.release(api) == NVML_ERROR_UNKNOWN && card.owned == 1);
    reset_error = -1;
    assert(card.release(api) == NVML_SUCCESS && !card.owned && resets == 5);
    assert(card.release(api) == NVML_SUCCESS && resets == 5);
    nvml_handle handle{};
    handle.nvmlDeviceGetUUID = get_uuid;
    handle.nvml_gpucount = 2;
    card.x.run = fake_x;
    assert(!card.x.select(&handle, nullptr, 1));
    handle.nvml_gpucount = 1;
    assert(!card.x.select(&handle, nullptr, 2));
    wrong_gpu = true;
    assert(!card.x.select(&handle, nullptr, 1));
    wrong_gpu = false;
    assert(card.x.select(&handle, nullptr, 1));
    xmanual = true;
    assert(card.update(api, 76) == NVML_ERROR_IN_USE && !card.owned);
    xmanual = false;
    enable_failed = true;
    assert(card.update(api, 76) == NVML_ERROR_UNKNOWN);
    assert(strstr(card.x.failure, "enable GPUFanControlState"));
    assert(card.release(api) == NVML_SUCCESS && !xmanual);
    enable_failed = false;
    set_failed = true;
    assert(card.update(api, 76) == NVML_ERROR_UNKNOWN);
    assert(strstr(card.x.failure, "set GPUTargetFanSpeed"));
    assert(card.release(api) == NVML_SUCCESS && !xmanual);
    set_failed = false;
    assert(card.update(api, 73) == NVML_SUCCESS && xtarget == 100 && card.owned);
    assert(card.release(api) == NVML_SUCCESS && !xmanual);
    mismatch = true;
    assert(card.update(api, 78) == NVML_ERROR_UNKNOWN);
    assert(strstr(card.x.failure, "read GPUTargetFanSpeed"));
    reset_denied = true;
    assert(card.release(api) == NVML_ERROR_UNKNOWN && card.owned);
    reset_denied = false;
    assert(card.release(api) == NVML_SUCCESS && !card.owned && !xmanual);
    mh_fan::Fans cold;
    assert(cold.update(api, 42) == NVML_SUCCESS && cold.target == 100);
    assert(cold.update(api, 0) == NVML_SUCCESS && !cold.owned);
    assert(cold.update(api, 42) == NVML_SUCCESS && cold.target == 100);
    assert(cold.update(api, 42) == NVML_SUCCESS && cold.owned);
    assert(cold.release(api) == NVML_SUCCESS && !cold.owned);
    puts("X fan identity, ownership, target readback and reset checks passed");
    puts("Full speed, manual ownership, permissions, sensor loss and reset checks passed");
}
