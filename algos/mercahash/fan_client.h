#pragma once

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <cstddef>
#include <cstdio>
#include <cctype>
#include <cstring>
#include <climits>

namespace mh_fan {
// A missing selector is unambiguous only for one visible CUDA device.
inline int fan_index(const char *selector, int count)
{
    if (!selector) return count == 1 ? 0 : -1;
    if (!*selector) return -1;
    int index = 0;
    for (; *selector; ++selector) {
        int digit = *selector - '0';
        if (digit < 0 || digit > 9 || index > (INT_MAX - digit) / 10) return -1;
        index = index * 10 + digit;
    }
    return index < count ? index : -1;
}

inline bool format_uuid(const char (&bytes)[16], char (&out)[41])
{
    static const char hex[] = "0123456789abcdef";
    std::memcpy(out, "GPU-", 4);
    int pos = 4;
    bool nonzero = false;
    for (int i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) out[pos++] = '-';
        const unsigned char value = bytes[i];
        nonzero |= value != 0;
        out[pos++] = hex[value >> 4];
        out[pos++] = hex[value & 15];
    }
    out[pos] = 0;
    return nonzero;
}

// Linux abstract sockets leave no file behind. Authenticate the helper before
// sending the fixed full-speed heartbeat. The miner never chooses a fan percentage.
struct Client {
    int fd = -1;
    long long retry = 0;
    bool warned = false;

    void disconnect()
    {
        if (fd >= 0) close(fd);
        fd = -1;
    }

    bool connect_to(const char *uuid)
    {
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        int n = snprintf(addr.sun_path + 1, sizeof(addr.sun_path) - 1, "ccminer.merca.%s", uuid);
        if (n <= 0 || size_t(n) >= sizeof(addr.sun_path) - 1) return false;
        for (int i = 1; i <= n; ++i)
            addr.sun_path[i] = char(std::tolower((unsigned char)addr.sun_path[i]));
        fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
        if (fd < 0) return false;
        ucred peer{};
        socklen_t len = sizeof(peer);
        if (connect(fd, reinterpret_cast<sockaddr *>(&addr), offsetof(sockaddr_un, sun_path) + 1 + n) ||
            getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &peer, &len) || len != sizeof(peer) || peer.uid != 0) {
            disconnect();
            return false;
        }
        return true;
    }

    bool pulse()
    {
        if (fd >= 0 && send(fd, "T", 1, MSG_NOSIGNAL) == 1) return true;
        disconnect();
        return false;
    }
};
} // namespace mh_fan
