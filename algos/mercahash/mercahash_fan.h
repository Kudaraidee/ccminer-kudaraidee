#pragma once

// Included after core/gpu/nvml.h. Resolve optional driver APIs at runtime,
// independently of the CUDA toolkit version used to compile the miner.
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
#include <sys/wait.h>
#include <cerrno>

namespace mh_fan {
struct Driver {
    nvmlReturn_t (*count)(nvmlDevice_t, unsigned *) = nullptr;
    nvmlReturn_t (*policy)(nvmlDevice_t, unsigned, unsigned *) = nullptr;
    nvmlReturn_t (*set)(nvmlDevice_t, unsigned, unsigned) = nullptr;
    nvmlReturn_t (*reset)(nvmlDevice_t, unsigned) = nullptr;

    bool load(void *lib)
    {
        count = reinterpret_cast<decltype(count)>(dlsym(lib, "nvmlDeviceGetNumFans"));
        policy = reinterpret_cast<decltype(policy)>(dlsym(lib, "nvmlDeviceGetFanControlPolicy_v2"));
        set = reinterpret_cast<decltype(set)>(dlsym(lib, "nvmlDeviceSetFanSpeed_v2"));
        reset = reinterpret_cast<decltype(reset)>(dlsym(lib, "nvmlDeviceSetDefaultFanSpeed_v2"));
        return count && policy && set && reset;
    }
};

// The X fallback is deliberately restricted to one physical GPU and one fan.
// Only fixed attribute names and a bounded integer enter the command line.
struct XFan {
    enum Op { UUID, MODE, SPEED, ENABLE, SET, AUTO };
    using Run = bool (*)(Op, unsigned, const char *, char *, size_t);
    char failure[384] = {};
    bool check(Op op, unsigned value, const char *expected)
    {
        static const char *names[] = {"GPUUUID", "read GPUFanControlState", "read GPUTargetFanSpeed",
                                      "enable GPUFanControlState", "set GPUTargetFanSpeed", "restore GPUFanControlState"};
        char detail[288] = {};
        if (run(op, value, expected, detail, sizeof(detail))) return true;
        snprintf(failure, sizeof(failure), "%s: %s", names[op], *detail ? detail : "failed");
        return false;
    }
    static bool command(Op op, unsigned value, const char *expected, char *detail, size_t len)
    {
        const char *args[] = {
            "-q '[gpu:0]/GPUUUID'", "-q '[gpu:0]/GPUFanControlState'",
            "-q '[fan:0]/GPUTargetFanSpeed'", "-a '[gpu:0]/GPUFanControlState=1'",
            "-a '[fan:0]/GPUTargetFanSpeed=%u'", "-a '[gpu:0]/GPUFanControlState=0'"
        };
        char cmd[256], attr[96];
        if (op == SET) snprintf(attr, sizeof(attr), "-a '[fan:0]/GPUTargetFanSpeed=%u'", value);
        else snprintf(attr, sizeof(attr), "%s", args[op]);
        snprintf(cmd, sizeof(cmd), "/usr/bin/timeout -k 1s 2s /usr/bin/nvidia-settings -t %s 2>&1", attr);
        FILE *pipe = popen(cmd, "r");
        if (!pipe) {
            snprintf(detail, len, "cannot start command: %s", strerror(errno));
            return false;
        }
        char line[256], output[192] = {};
        bool matched = !expected, error = false;
        while (fgets(line, sizeof(line), pipe)) {
            line[strcspn(line, "\r\n")] = 0;
            char *text = line + strspn(line, " \t");
            if (!*text) continue;
            const bool is_error = strstr(text, "ERROR") != nullptr;
            if (!*output || (is_error && !error))
                snprintf(output, sizeof(output), "%.191s", text);
            error |= is_error;
            if (expected && !strcmp(text, expected)) matched = true;
        }
        const int status = pclose(pipe);
        if (status == 0 && matched && !error) return true;
        if (status < 0 || !WIFEXITED(status))
            snprintf(detail, len, "command interrupted");
        else if (WEXITSTATUS(status) == 124 || WEXITSTATUS(status) == 137)
            snprintf(detail, len, "command timed out");
        else if (status || error)
            snprintf(detail, len, "exit %d, %s", WEXITSTATUS(status), *output ? output : "no diagnostic");
        else
            snprintf(detail, len, "expected %s, got %s", expected, *output ? output : "no value");
        return false;
    }

    Run run = command;
    char uuid[NVML_DEVICE_UUID_BUFFER_SIZE] = {};
    bool selected = false;
    bool select(nvml_handle *handle, nvmlDevice_t dev, unsigned fans)
    {
        if (!handle || handle->nvml_gpucount != 1 || fans != 1 || !handle->nvmlDeviceGetUUID)
            return false;
        if (handle->nvmlDeviceGetUUID(dev, uuid, sizeof(uuid)) != NVML_SUCCESS ||
            strncmp(uuid, "GPU-", 4) || !check(UUID, 0, uuid)) return false;
        selected = true;
        return true;
    }

    nvmlReturn_t apply(unsigned percent, unsigned &owned)
    {
        if (percent < 50 || percent > 100) return NVML_ERROR_INVALID_ARGUMENT;
        if (!owned) {
            if (!check(MODE, 0, "0")) return NVML_ERROR_IN_USE;
            // The driver can change state even if the client times out.
            owned = 1;
            if (!check(ENABLE, 0, nullptr) || !check(MODE, 0, "1"))
                return NVML_ERROR_UNKNOWN;
        }
        char expected[16];
        snprintf(expected, sizeof(expected), "%u", percent);
        if (!check(SET, percent, nullptr) || !check(SPEED, 0, expected))
            return NVML_ERROR_UNKNOWN;
        return NVML_SUCCESS;
    }
};

struct Fans {
    XFan x;
    nvmlDevice_t device = nullptr;
    unsigned count = 0, owned = 0, target = 0;
    bool disabled = false;
    long long lower_after = 0;

    static unsigned curve(unsigned temp)
    {
        if (temp >= 74) return 100;
        if (temp <= 55) return 50;
        return 50 + 2 * (temp - 55);
    }

    // Keep failed resets marked so subsequent polls and shutdown retry them.
    nvmlReturn_t release(const Driver &api)
    {
        if (x.selected && owned) {
            x.check(XFan::AUTO, 0, nullptr);
            if (!x.check(XFan::MODE, 0, "0")) return NVML_ERROR_UNKNOWN;
            owned = target = 0;
        }
        nvmlReturn_t error = NVML_SUCCESS;
        for (unsigned i = 0; i < count; ++i) {
            if (!(owned & (1u << i))) continue;
            const auto rc = api.reset(device, i);
            if (rc == NVML_SUCCESS) owned &= ~(1u << i);
            else error = rc;
        }
        if (!owned) target = 0;
        return error;
    }

    nvmlReturn_t update(const Driver &api, unsigned temp, long long now_ms)
    {
        if (disabled || !temp || temp >= 150 || temp < 50)
            return release(api);
        const unsigned requested = curve(temp);
        if (!owned && !x.selected) {
            unsigned n = 0;
            auto rc = api.count(device, &n);
            if (rc != NVML_SUCCESS) return rc;
            if (!n || n > 32) return NVML_ERROR_NOT_SUPPORTED;
            count = n;
            // NVML_FAN_POLICY_TEMPERATURE_CONTINOUS_SW = 0. Refuse to
            // replace manual control, including on just one fan of a board.
            for (unsigned i = 0; i < count; ++i) {
                unsigned policy = 0;
                rc = api.policy(device, i, &policy);
                if (rc != NVML_SUCCESS) return rc;
                if (policy != 0) return NVML_ERROR_IN_USE;
            }
        }
        // Respond to rising heat immediately. A brief cooling pause must
        // not drop fan speed right before the next mining batch.
        if (requested >= target) lower_after = now_ms + 5000;
        if (requested == target || (requested < target && now_ms < lower_after))
            return NVML_SUCCESS;
        const unsigned next = requested < target && target - requested > 5 ? target - 5 : requested;
        if (x.selected) {
            const auto rc = x.apply(next, owned);
            if (rc != NVML_SUCCESS) return rc;
        } else {
            for (unsigned i = 0; i < count; ++i) {
                const auto rc = api.set(device, i, next);
                if (rc != NVML_SUCCESS) return rc;
                owned |= 1u << i;
            }
        }
        target = next;
        lower_after = now_ms + 5000;
        return NVML_SUCCESS;
    }
};
} // namespace mh_fan
