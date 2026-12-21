#pragma once
#include <atomic>

// ::dual_ratio (--dual-fused N) is defined in dual_fused.hpp. It selects fused
// mode and is the immutable ceiling; the auto tuner never writes it.
extern unsigned dual_ratio;

namespace dual {

// Effective SHA3t nonce cap per Verthash nonce. One program-wide atomic shared
// by the 5 s tuner window and fused_take / status readers (function-local
// static in an inline header function is safe across translation units in
// C++11). Zero falls back to ::dual_ratio, so fixed/duty-only mode is
// unchanged.
inline std::atomic<unsigned>& fused_ratio_atomic()
{
    static std::atomic<unsigned> r{0};
    return r;
}

inline unsigned fused_effective_ratio()
{
    unsigned r = fused_ratio_atomic().load(std::memory_order_relaxed);
    return r ? r : dual_ratio;
}

inline void fused_set_effective_ratio(unsigned r)
{
    fused_ratio_atomic().store(r, std::memory_order_relaxed);
}

} // namespace dual
