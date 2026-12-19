// Copyright (c) 2026 The Mercatura Core developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or https://opensource.org/license/mit/.

#include "mercahash.h"

#include <crypto/mercahash.h>
#include <span>

/* CPU oracle for MercaHash V2 consensus verification.
 * Matches the frozen mercahash_v2.cpp exactly: buffer sizes checked in release,
 * InitialState/Initial-domain, Fill/Bind/Mix/Final stages, all permanent vectors.
 *
 * Entry point used by ccminer: output = HashV2(header, scratchpad)
 * compared as LE 8-word 256-bit integer <= work->target[7..0].
 */

extern "C" {

/* Compute MercaHash V2: 80-byte header + 16 MiB scratchpad -> 32-byte output.
 * Output bytes are Core's uint256 as-is (little-endian number):
 * compare as 8 LE words, word 7 most significant.
 */
void mercahash_v2_hash(void* output, const void* input80, void* scratchpad)
{
    static_assert(mercahash::V2_SCRATCHPAD_BYTES == 16 * 1024 * 1024);
    std::span<const unsigned char> header{static_cast<const unsigned char*>(input80), 80};
    std::span<unsigned char> spa{static_cast<unsigned char*>(scratchpad), mercahash::V2_SCRATCHPAD_BYTES};
    std::span<unsigned char> out{static_cast<unsigned char*>(output), 32};

    // Note: HashV2 already performs the full V2 workflow (InitialState + Fill + Bind + Mix + Finalize)
    // and checks buffer sizes in release builds.
    mercahash::HashV2(header, spa, out);
}

} // extern "C"
